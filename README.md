# emeans-tpu

A complete, end-to-end JAX/XLA implementation of **e-means** (*"e-means: outperforming k-means in one-tenth the epochs"*, Bessa et al., 2026 — [arXiv:2611.09501](https://arxiv.org/abs/2611.09501)), engineered for **Google Cloud TPUs (v5e, v6e / Trillium, single-chip and multi-chip pods)** as well as **consumer CUDA GPUs and CPUs**.

---

## Key Features

- **~10× faster convergence than Lloyd k-means**: Mini-batch exponential moving average (EMA) centroid updates with cosine-scheduled step decay ($\alpha_0 \to 0.1\alpha_0$), zero-hyperparameter-sweep scaling laws (Equations 6 & 7), dead-cluster donor splitting, and closing-mean / slow-EMA finalizations.
- **TPU-first JAX/XLA Architecture**:
  - **MXU-accelerated reduced-precision assignment**: Automatic BF16 distance search with FP32 accumulation on TPU/GPU (`d > 3`), plus explicit `fp32`, `bf16`, `fp16`, and `int8` modes (`CastQuantizer`, `Int8Quantizer`). Centroid norms and dot products are always computed from the same cast operands (Appendix J.1), while EMA state $(N_j, S_j)$ and closing means remain in FP32.
  - **Flash-KMeans Tiled Assignment**: `tiled_assign` processes queries and centroids in bounded tiles inside `lax.fori_loop`, never materializing the full $(B \times k)$ distance matrix in HBM/VRAM.
  - **Optional Mosaic Pallas TPU Kernel**: VMEM-tiled `pallas_assign_tpu` (`assignment_backend="pallas"`) for TPU v5e (128×128 MXU) and v6e (256×256 MXU).
  - **Static-Shape Zero-Recompilation Execution**: Remainder batches and fractional epochs use fixed-size padded buffers with `valid_mask`, compiling once per run without host-device synchronization.
  - **Lockstep PRNG Dead-Cluster Revival**: Static-shape Gumbel-top-k donor splitting (`revive_dead_clusters`) every 5 batches without dynamic shapes or host roundtrips.
- **Single-TPU & Multi-TPU Scaling (`jax.shard_map`)**:
  - `DistributedEmeans` (replicated centroids, data-parallel batches, ICI `lax.psum` reductions).
  - `ShardedEmeans` (centroids sharded across all TPU chips/hosts for millions of clusters, `lax.pmin` winner reduction, and chunked cross-shard revival).
  - `IVFEmeans` (`IndexIVFFlat` approximate nearest-centroid search for extreme $k$).
- **Dual Finalization**: Supports `last_epoch_mean` (minimizes train MSE), `slow_ema` (regularized for out-of-sample test MSE), or tracking both simultaneously in one training run.
- **Consumer Laptop & Reference Parity**: Seamless execution on CPU (JAX CPU or `NumpyEmeans` with Faiss/BLAS) and consumer NVIDIA GPUs (JAX CUDA), plus scikit-learn-style `fit` / `predict` / `fit_predict` / `score` methods.

---

## Installation

### From source (editable or standard)
```bash
git clone https://github.com/your-org/emeans-tpu.git
cd emeans-tpu
pip install -e .
```

### Target-specific extras
```bash
# Google Cloud TPU VM (v5e, v6e, pods)
pip install "emeans-tpu[tpu]"

# NVIDIA CUDA GPU
pip install "emeans-tpu[cuda]"

# Optional CPU Faiss acceleration & visualization tools
pip install "emeans-tpu[faiss,viz]"
```

---

## Quick Start

### 1. Single Device (TPU, GPU, or CPU)
```python
import numpy as np
from emeans_tpu import Emeans, evaluate_mse, generate_synthetic_dataset

x = generate_synthetic_dataset("gaussian_mixture", n=50_000, d=128, k=256, seed=0)

em = Emeans(d=128, k=256, nepochs=5, seed=42, verbose=True)
centroids, labels = em.train(x)

distances, new_labels = em.assign(x[:1000])
print("MSE:", evaluate_mse(x, np.asarray(centroids)))
print("Recipe:", em.recipe)
```

### 2. Multi-TPU Replicated (`v5litepod-8`, `v6e-8`, or multi-host pods)
```python
import jax
from emeans_tpu import DistributedEmeans, create_device_mesh

mesh = create_device_mesh(jax.devices())
em = DistributedEmeans(d=1024, k=16_384, nepochs=3, mesh=mesh, verbose=True)
centroids, labels = em.train(x)
```

### 3. Multi-TPU Centroid-Sharded + IVF (Extreme $k$)
```python
from emeans_tpu import ShardedEmeans, IVFEmeans

# Shard centroids across all 8 TPU chips (k must be divisible by num_devices)
em_sharded = ShardedEmeans(d=1024, k=65_536, nepochs=3, verbose=True)
centroids, labels = em_sharded.train(x)

# Approximate IVF assignment for very large k
em_ivf = IVFEmeans(d=128, k=32_768, nepochs=3, nlist=256, nprobe=8)
centroids, labels = em_ivf.train(x)
```

### 4. Streaming Out-of-Core Data
When your dataset lives on SSD/GCS and does not fit in HBM/VRAM:
```python
import numpy as np
from emeans_tpu import Emeans, epoch_seed

em = Emeans(d=128, k=1024, nepochs=5)
em.begin(len(x_memmap), init_centroids)
B = em.recipe["batch_size"]

for epoch, rows in enumerate(em.recipe["epoch_rows"]):
    order = np.random.RandomState(epoch_seed(em.seed, epoch)).permutation(len(x_memmap))
    for start in range(0, rows, B):
        batch = x_memmap[order[start : min(start + B, rows)]]
        stats = em.accumulate(batch)
        em.update(stats)
    em.end_epoch()

centroids = em.finalize()
```

---

## Scaling Laws & Hyperparameters

By default, only `d` and `k` are required. Batch size $B$ and peak EMA step $\alpha_0$ are computed automatically:

| Law | Formula | Notes |
|---|---|---|
| Throughput Batch ($d > 16$) | $B = 0.035134 \, k^{0.134749} \, n^{0.876473} \, T^{0.813344}$ | Rounded to nearest power of 2, capped at $\approx n/2$ |
| Quality Batch ($d \le 16$) | $B = 0.00439175 \, k^{0.134749} \, n^{0.876473} \, T^{0.813344}$ | $8\times$ smaller batch for low-dimensional data |
| Peak EMA Step ($\alpha_0$) | $\alpha_0 = 0.8244 \, k^{-0.4617} \, B^{0.9003} \, n^{-0.4498} \, T^{-0.1057}$ | Clamped to $[10^{-4}, 1.0]$; cosine-annealed to $0.1\alpha_0$ |

- **Low dimensions**: For $d \le 16$, `batch_law="auto"` picks `"quality"`; for $d \le 2$, dead-cluster revival is disabled by default (`unused_threshold=0.0`); for $d \le 3$, `precision="auto"` stays in FP32.
- **Spherical mode**: Pass `spherical=True` with L2-normalized inputs to optimize cosine similarity.

---

## Running on Google Cloud TPU (`v5litepod-8` / `v6e`)

```bash
# 1. Create a spot TPU v5e-8 VM in europe-west4-b
gcloud compute tpus tpu-vm create emeans-v5e \
  --zone=europe-west4-b \
  --accelerator-type=v5litepod-8 \
  --version=v2-alpha-tpuv5-lite \
  --spot

# 2. SSH and install
gcloud compute tpus tpu-vm ssh emeans-v5e --zone=europe-west4-b
git clone <your-repo-url> emeans-tpu && cd emeans-tpu
pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
pip install -e ".[viz,dev]"

# 3. Verify all 8 TPU chips & run full pytest suite (including @pytest.mark.tpu)
python -c "import jax; print(jax.devices())"
pytest -v

# 4. Run multi-TPU examples & visualization benchmark
python examples/04_multi_tpu_replicated.py
python examples/05_multi_tpu_sharded_and_ivf.py
python examples/06_benchmark_and_visualize.py --n 200000 --d 128 --k 2048 --out results/
```

---

## Repository Layout

```text
emeans-tpu/
├── pyproject.toml
├── LICENSE
├── README.md
├── src/emeans_tpu/
│   ├── __init__.py
│   ├── scaling_laws.py   # Equations 5, 6, 7, recipe resolution, EmeansConfig
│   ├── precision.py      # BF16/FP16/INT8 resolution, CastQuantizer, Int8Quantizer, spherical norm
│   ├── kernels.py        # Flash-KMeans tiled XLA assignment, segment_sum stats, EMA & static revival
│   ├── pallas_tpu.py     # Mosaic Pallas VMEM-tiled TPU kernel
│   ├── ivf.py            # JAX-native IndexIVFFlat approximate assignment
│   ├── distributed.py    # jax.shard_map replicated & centroid-sharded SPMD engines
│   ├── datasets.py       # Appendix D.2 synthetic datasets, evaluate_mse, Lloyd baseline
│   └── emeans.py         # Emeans, DistributedEmeans, ShardedEmeans, IVFEmeans, NumpyEmeans
├── examples/             # 01_quickstart through 06_benchmark_and_visualize
└── tests/                # Comprehensive pytest unit, equivalence, SPMD, IVF & Pallas tests
```

---

## Citation

If you use `emeans-tpu` in your research, please cite the original e-means paper:

```bibtex
@misc{bessa2026emeans,
  title  = {{e-means}: outperforming {k-means} (in one-tenth the epochs)},
  author = {Bessa, Swann and Mazar{\'e}, Pierre-Emmanuel and Szilvasy, Gergely and
            Touvron, Hugo and Picard, David and Douze, Matthijs and J{\'e}gou, Herv{\'e}},
  year   = {2026},
  note   = {Preprint},
  url    = {https://arxiv.org/abs/2611.09501}
}
```
