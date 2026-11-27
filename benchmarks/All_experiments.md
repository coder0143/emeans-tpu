# Comprehensive Experiments & Benchmark Report (`emeans-tpu`)

This document records **every benchmark, scaling run, hardware stress test, correctness parity check, and downstream application** executed during the development and evaluation of `emeans-tpu`, reproducing and extending *"e-means: outperforming k-means (in one-tenth the epochs)"* ([Bessa et al., 2026 — arXiv:2611.09501](https://arxiv.org/abs/2611.09501)).

All quantitative results reported here are **directly measured** on the testbeds described below (with external H100 GPU baselines cited verbatim from Tables 4 and 21 and Figure 1/README of the reference paper).

---

## Table of Contents
1. [Hardware & Software Testbeds](#1-hardware--software-testbeds)
2. [Compiler, Precision & Kernel Parity Verification](#2-compiler-precision--kernel-parity-verification)
3. [Experiment 1: 1M-Vector Paper Convergence & Speedups](#3-experiment-1-1m-vector-paper-convergence--speedups)
4. [Experiment 2: Multi-TPU SPMD Scaling, Slow-EMA & Spherical Clustering](#4-experiment-2-multi-tpu-spmd-scaling-slow-ema--spherical-clustering)
5. [Experiment 3: Downstream Applications (IVF-Flat ANNS & Vector Compression)](#5-downstream-applications-ivf-flat-anns--vector-compression)
6. [Experiment 4: Direct Comparison vs. Published H100 & Consumer GPU Speedups](#6-experiment-4-direct-comparison-vs-published-h100--consumer-gpu-speedups)
7. [Experiment 5: TPU v4-8 Ceiling Stress Tests (200M HBM, 524K Codebook & 1B Streaming)](#7-experiment-5-tpu-v4-8-ceiling-stress-tests-200m-hbm-524k-codebook--1b-streaming)
8. [Summary of Unit & Integration Tests](#8-summary-of-unit--integration-tests)

---

## 1. Hardware & Software Testbeds

| Testbed | Compute & Memory | Software Stack | Role |
|---|---|---|---|
| **Google Cloud TPU `v4-8`** (`v4-node-1`, `us-central2-b`, `tpu-ubuntu2204-base`) | `4` JAX `TpuDevice` chips (`8` TensorCores), `30.75 GiB` usable HBM/chip (`123.0 GiB` total HBM), `275 BF16 TFLOP/s` per chip (`1.1 PFLOP/s` aggregate); `240` host vCPUs (AMD EPYC 7B12), `400 GiB` RAM (`395 GiB` available), `87 GiB` free disk | Python `3.10.6`, `jax==0.6.2`, `libtpu==0.0.17`, `faiss-cpu`, `pytest==9.2.0` | Primary paper reproduction, SPMD scaling, applications, 200M HBM & 1B streaming |
| **Consumer Laptop GPU / CPU** (Local coding workstation) | NVIDIA RTX 3050 (`4 GiB` VRAM), `16 GiB` system RAM | Python `3.12.0`, PyTorch `2.10 + cu130`, JAX `0.12.1` (CUDA), Flax `0.12.12`, `faiss-gpu 1.16.0`, `pytest==9.0.2`, `ruff==0.11.10` | Consumer GPU vs. `Faiss-GPU`, CUDA/CPU correctness & parity tests |
| **Reference Paper Baseline** (Meta FAIR, arXiv:2611.09501) | NVIDIA H100 `80 GB` (1× H100 for `1M–100M`, 8× H100 for `1B`, multi-node H100 for `10B`); Intel Xeon Platinum 8462Y+ (`64` cores) for CPU runs | PyTorch + SM90 CuTe BF16 kernels vs. `Flash-KMeans` (FP16), `cuML`, `Faiss-GPU` | Published state-of-the-art GPU comparison baselines |

> **Important TPU Host Caveat (`240`-vCPU VMs):** On `tpu-ubuntu2204-base` VMs with `240` logical cores, OpenBLAS can segfault (`NUM_THREADS > 128`) during CPU Faiss/NumPy calls unless thread counts are capped:
> ```bash
> export OPENBLAS_NUM_THREADS=64 OMP_NUM_THREADS=64
> ```

---

## 2. Compiler, Precision & Kernel Parity Verification

During initial validation on Cloud TPU `v4-8`, three critical TPU/XLA behaviors were discovered, fixed, and verified:

| Verification Check | Issue Discovered | Fix Applied | Measured Before → After |
|---|---|---|---|
| **TPU FP32 Matrix Precision** ([kernels.py](../src/emeans_tpu/kernels.py), [pallas_tpu.py](../src/emeans_tpu/pallas_tpu.py)) | `jax.lax.dot_general` on TPU truncates `float32` operands to `bfloat16` on the MXU by default | Set `precision=jax.lax.Precision.HIGHEST` when `assignment_dtype == jnp.float32` | Spherical FP32 max diff vs. `NumpyEmeans`: `0.6113` → **`5.96e-08`** |
| **Native Mosaic TPU Pallas (`interpret=False`)** ([pallas_tpu.py](../src/emeans_tpu/pallas_tpu.py)) | Mosaic `KernelType.TC` rejects 1D VMEM/HBM tiles and lacks `jnp.argmin` | Switched to `(bm, 128)` / `(8, bk)` 2D tiles, `int32` `iota`, and FP32 cross-lane `jnp.min` | Native TPU Pallas vs. XLA `tiled_assign`: **`max_d_diff = 0.0`** |
| **Epoch Loop Fusion & SPMD Compilation Caching** ([distributed.py](../src/emeans_tpu/distributed.py), [emeans.py](../src/emeans_tpu/emeans.py)) | Rebuilding `shard_map` per call incurred `~4s` recompile overhead; redundant `device_put` added latency | Added `@lru_cache` on `_cached_replicated_epoch_fn` & `_cached_sharded_epoch_fn`, `jit_train_epoch`, on-TPU permutation (`n > 16,384`), and pre-sharded skip logic | `200K × 128D, k=4,096, 3 ep` on `v4-8`: Rep `3.517s` → **`0.0684s`**; Sharded `4.208s` → **`0.0730s`** |

---

## 3. Experiment 1: 1M-Vector Paper Convergence & Speedups

Reproduces Section 4 and Appendix D.2 of the paper on **`n = 1,000,000`, `d = 128`, `k = 4,096`** across three synthetic distributions (`Gaussian Mixture`, `Zipf Gaussian Mixture`, `Stretched Gaussian 1/i`), evaluated against a `10,000`-vector held-out test set (`pre-staged` HBM arrays on `v4-node-1`).
Full raw metrics are archived in [`results/tpu_v4_benchmark_summary.json`](results/tpu_v4_benchmark_summary.json).

![TPU v4-8 1M Vector Convergence](../figures/tpu_v4_convergence_1m.png)

### 3.1 Gaussian Mixture (`n=1,000,000, d=128, k=4,096`)

| Method | Epochs ($T$) | Auto Batch ($B$) | Wall Time (s) | Train MSE (`100K` slice) | Test MSE (`10K` held-out) | Notes |
|---|---:|---:|---:|---:|---:|---|
| `e-means` | `0.5` | `8,192` | **`0.0607`** | `54.7569` | **`55.2775`** | **Beats `TPU-Lloyd@25` & `Faiss-CPU@25` (`2.27×` / `937.5×` faster)** |
| `e-means` | `1` | `16,384` | `0.0639` | `52.5540` | `53.0694` | `−4.48%` test MSE vs. Lloyd@25 |
| `e-means` | `2` | `32,768` | `0.0856` | `50.1064` | `50.8489` | `−8.47%` test MSE vs. Lloyd@25 |
| `e-means` | `3` | `65,536` | `0.0896` | `49.6221` | `50.0497` | `−9.91%` test MSE vs. Lloyd@25 |
| `e-means` | `5` | `65,536` | `0.1265` | `48.1201` | `48.4897` | `−12.72%` test MSE vs. Lloyd@25 |
| `e-means` | `8` | `131,072` | `0.1874` | `47.4813` | `47.8206` | `−13.92%` test MSE vs. Lloyd@25 |
| **`e-means` (best)** | **`12`** | **`131,072`** | **`0.2593`** | **`46.5270`** | **`46.9742`** | **`−15.45%` lower test MSE than `TPU-Lloyd@25`** |
| `e-means` | `25` | `262,144` | `0.5160` | `47.7529` | `48.2217` | `−13.20%` test MSE vs. Lloyd@25 |
| `TPU-Lloyd` | `1` | `1,000,000` | `0.0059` | `69.9213` | `70.4678` | Full-batch BF16 `tiled_assign` on 4 chips |
| `TPU-Lloyd` | `3` | `1,000,000` | `0.0171` | `56.5560` | `56.8047` | — |
| `TPU-Lloyd` | `5` | `1,000,000` | `0.0295` | `55.4252` | `55.6822` | — |
| `TPU-Lloyd` | `10` | `1,000,000` | `0.0568` | `55.3105` | `55.5556` | — |
| `TPU-Lloyd` | `15` | `1,000,000` | `0.0827` | `55.3071` | `55.5569` | — |
| `TPU-Lloyd@25` | `25` | `1,000,000` | `0.1377` | `55.3071` | `55.5569` | TPU reference baseline |
| `Faiss-CPU@25` (64t) | `25` | `1,000,000` | `56.9075` | — | `55.5268` | 64 OpenMP threads on EPYC 7B12 |
| `Sculley MiniBatch` | `5` | `32,768` | `0.0749` | — | `57.5740` | Stalls at higher distortion |

### 3.2 Zipf Gaussian Mixture (`n=1,000,000, d=128, k=4,096`)

| Method | Epochs ($T$) | Auto Batch ($B$) | Wall Time (s) | Train MSE | Test MSE | Notes |
|---|---:|---:|---:|---:|---:|---|
| `e-means` | `0.5` | `8,192` | `0.0601` | `50.7078` | `51.2276` | — |
| **`e-means` (match)** | **`1`** | **`16,384`** | **`0.0685`** | **`49.5798`** | **`50.0736`** | **Beats `TPU-Lloyd@25` & `Faiss-CPU@25` (`2.03×` / `1,031.4×` faster)** |
| `e-means` | `2` | `32,768` | `0.0865` | `48.3640` | `48.9944` | — |
| `e-means` | `3` | `65,536` | `0.0915` | `48.2678` | `48.9688` | — |
| `e-means` | `5` | `65,536` | `0.1297` | `48.0611` | `48.8030` | — |
| `e-means` | `8` | `131,072` | `0.1857` | `47.9612` | `48.7059` | — |
| **`e-means` (best)** | **`12`** | **`131,072`** | **`0.2618`** | **`47.7340`** | **`48.4404`** | **`−3.40%` lower test MSE than `TPU-Lloyd@25`** |
| `e-means` | `25` | `262,144` | `0.5219` | `48.4168` | `49.2150` | — |
| `TPU-Lloyd@25` | `25` | `1,000,000` | `0.1393` | `49.4789` | `50.1455` | Converges cleanly on imbalanced Zipf |
| `Faiss-CPU@25` (64t) | `25` | `1,000,000` | `70.6320` | — | `50.1397` | — |
| `Sculley MiniBatch` | `5` | `32,768` | `0.0747` | — | `51.3669` | Stalls above `TPU-Lloyd@3` |

### 3.3 Stretched Gaussian $1/i$ (`n=1,000,000, d=128, k=4,096`)

| Method | Epochs ($T$) | Auto Batch ($B$) | Wall Time (s) | Train MSE | Test MSE | Notes |
|---|---:|---:|---:|---:|---:|---|
| `e-means` | `0.5` | `8,192` | `0.0584` | `71.6201` | `72.3806` | — |
| `e-means` | `1` | `16,384` | `0.0641` | `71.0625` | `71.9357` | — |
| `e-means` | `2` | `32,768` | `0.0854` | `70.4963` | `71.7122` | — |
| **`e-means` (match)** | **`3`** | **`65,536`** | **`0.0907`** | **`70.3367`** | **`71.6860`** | **Beats `TPU-Lloyd@25` (`1.53×` / `702.1×` faster)** |
| `e-means` | `5` | `65,536` | `0.1291` | `70.1526` | `71.6427` | — |
| **`e-means` (best)** | **`8`** | **`131,072`** | **`0.1859`** | **`70.0841`** | **`71.6031`** | Lowest held-out MSE (`71.6031`) |
| `e-means` | `12` | `131,072` | `0.2616` | `70.0061` | `71.6557` | — |
| `e-means` | `25` | `262,144` | `0.5165` | `70.0115` | `71.6094` | — |
| `TPU-Lloyd@25` | `25` | `1,000,000` | `0.1392` | `70.3623` | `71.6947` | — |
| `Faiss-CPU@25` (64t) | `25` | `1,000,000` | `63.6879` | — | `71.6871` | — |
| `Sculley MiniBatch` | `5` | `32,768` | `0.0749` | — | `72.6367` | — |

### 3.4 Reproduction (Experiment 1–3 Suite)

```bash
export OPENBLAS_NUM_THREADS=64 OMP_NUM_THREADS=64
python3 benchmarks/reproduce_paper_tpu.py --suite all --out benchmarks/results --figures figures
```

Minimal standalone reproduction for any distribution:

```python
import time, numpy as np, jax
from jax.sharding import NamedSharding, PartitionSpec as P
from emeans_tpu import DistributedEmeans, create_device_mesh, evaluate_mse, generate_synthetic_dataset

mesh = create_device_mesh(jax.devices())
x_all = generate_synthetic_dataset("gaussian_mixture", n=1_010_000, d=128, k=4_096, seed=42)
x_train, x_test = x_all[:1_000_000], x_all[1_000_000:]
x_tpu = jax.device_put(x_train, NamedSharding(mesh, P("devices", None)))
x_tpu.block_until_ready()

# Warmup XLA compilation once
np.asarray(DistributedEmeans(128, 4_096, nepochs=0.5, seed=99, mesh=mesh, capture_assignments=False).train(x_tpu)[0])

t0 = time.perf_counter()
em = DistributedEmeans(128, 4_096, nepochs=0.5, seed=42, mesh=mesh, capture_assignments=False)
centroids, _ = em.train(x_tpu)
centroids.block_until_ready()
print(f"Time: {time.perf_counter()-t0:.4f}s | Test MSE: {evaluate_mse(x_test, np.asarray(centroids)):.4f}")
```

---

## 4. Experiment 2: Multi-TPU SPMD Scaling, Slow-EMA & Spherical Clustering

Evaluated `1-chip XLA` (`Emeans`) vs. `4-chip Replicated` (`DistributedEmeans`, ICI `lax.psum`) vs. `4-chip Centroid-Sharded` (`ShardedEmeans`, `lax.pmin` winner selection + chunked cross-shard revival), plus dual finalization and spherical mode.

![Multi-TPU SPMD Scaling and Dual Finalization](../figures/tpu_v4_multi_chip_scaling.png)

### 4.1 Multi-Chip Scaling (`T = 3` Epochs, Gaussian Mixture)

| Configuration | 1-Chip XLA Time (s) | 1-Chip Test MSE | 4-Chip Replicated Time (s) | 4-Chip Replicated Test MSE | 4-Chip Sharded Time (s) | 4-Chip Sharded Test MSE | Best Speedup vs. 1-Chip |
|---|---:|---:|---:|---:|---:|---:|---:|
| `n=500,000, d=512, k=16,384` | `0.3921` | `233.4793` | `0.2489` | `233.8569` | **`0.2448`** | `233.8421` | **`1.60×`** (Sharded) |
| `n=1,000,000, d=1024, k=16,384` | `1.1186` | `442.4635` | **`1.0611`** | `444.3907` | `1.1302` | `444.7666` | **`1.05×`** (Replicated) |
| `n=1,000,000, d=128, k=32,768` | `0.5951` | `54.6633` | `0.2859` | `54.7003` | **`0.2710`** | `54.7271` | **`2.20×`** (Sharded) |

### 4.2 Dual Finalization (`last_epoch_mean` vs. `slow_ema`) & Spherical Clustering

| Experiment | Config | Metric | Observed Value |
|---|---|---|---|
| **Dual Finalization (`n/k = 32`)** | `n=262,144, d=128, k=8,192` | `last_epoch_mean` Train / Test MSE | `106.0462` / `115.3160` |
| **Dual Finalization (`n/k = 32`)** | `n=262,144, d=128, k=8,192` | `slow_ema` Train / Test MSE | `107.6505` / **`114.4386`** (**`−0.76%` Test MSE**) |
| **Spherical 4-Chip Clustering** | `n=500,000, d=512, k=8,192, T=3, spherical=True` | Training Time / Test Cosine MSE | **`0.3571s`** / `0.43818` |

### 4.3 Reproduction Code

```python
import jax, numpy as np
from emeans_tpu import DistributedEmeans, ShardedEmeans, create_device_mesh, evaluate_mse, generate_synthetic_dataset

mesh = create_device_mesh(jax.devices())
x = generate_synthetic_dataset("gaussian_mixture", n=1_010_000, d=128, k=32_768, seed=11)
x_tr, x_te = x[:1_000_000], x[1_000_000:]

# Sharded centroids across all 4 TPU v4 chips
em = ShardedEmeans(d=128, k=32_768, nepochs=3, seed=42, mesh=mesh, capture_assignments=False)
centroids, _ = em.train(x_tr)
print("Sharded Test MSE:", evaluate_mse(x_te, np.asarray(centroids)))

# Dual finalization (track_slow_ema=True produces slow_ema_centroids alongside centroids)
x_reg = generate_synthetic_dataset("gaussian_mixture", n=272_144, d=128, k=8_192, seed=19)
em_reg = DistributedEmeans(128, 8_192, nepochs=3, finalization="last_epoch_mean", track_slow_ema=True, mesh=mesh)
c_last, _ = em_reg.train(x_reg[:262_144])
print("Last-epoch Test MSE:", evaluate_mse(x_reg[262_144:], np.asarray(c_last)))
print("Slow-EMA   Test MSE:", evaluate_mse(x_reg[262_144:], np.asarray(em_reg.slow_ema_centroids)))
```

---

## 5. Downstream Applications: IVF-Flat ANNS & Vector Compression

### 5.1 Application 1: IVF-Flat Approximate Nearest Neighbor Search (`Recall@10`)

Measured with `faiss.IndexIVFFlat(d=128, K=4,096)` at **`nprobe = 16`** (`0.39%` list selectivity) over `1,000,000` database vectors and `2,000` held-out queries against brute-force `IndexFlatL2` ground truth.

![IVF-Flat Recall@10 vs Epochs and Build Time](../figures/tpu_v4_anns_recall.png)

| Index Coarse Quantizer | Epochs ($T$) | Centroid Train Time (s) | `Recall@10` (`nprobe=16`) |
|---|---:|---:|---:|
| **`e-means` IVF** | `0.5` | `0.0572` | **`0.99965`** |
| **`e-means` IVF** | **`1`** | **`0.0665`** | **`1.00000`** |
| `e-means` IVF | `2` | `0.0885` | `1.00000` |
| `e-means` IVF | `3` | `0.0926` | `1.00000` |
| `e-means` IVF | `5` | `0.1309` | `1.00000` |
| `e-means` IVF | `8` | `0.1918` | `1.00000` |
| `TPU-Lloyd` IVF | `1` | `0.0059` | `0.97310` |
| `TPU-Lloyd` IVF | `3` | `0.0183` | `0.99905` |
| `TPU-Lloyd` IVF | `5` | `0.0278` | `1.00000` |
| `TPU-Lloyd` IVF | `10` | `0.0553` | `0.99995` |
| `TPU-Lloyd` IVF | `25` | `0.1377` | `0.99995` |

Reproduce ANNS curve only:
```bash
OPENBLAS_NUM_THREADS=64 OMP_NUM_THREADS=64 python3 benchmarks/reproduce_paper_tpu.py --suite anns --out benchmarks/results --figures figures
```

### 5.2 Application 2: High-Ratio Vector Quantization / Codebook Compression

Using `n = 500,000`, `d = 128` FP32 vectors (`256 MB` raw → `16,384` clusters = `14-bit` / `uint16` indices + FP32 codebook):
- **Codebook Training Time (`T=3`, `DistributedEmeans`)**: **`0.1743s`**
- **Full Dataset Encoding Time (`em.assign(x)`)**: **`1.5614s`** (**`320,232 vectors/s`**)
- **Compression Ratio**: **`27.27×`** (`(500,000 * 2 + 16,384 * 128 * 4)` vs. `256,000,000` bytes)
- **Reconstruction MSE / SNR**: **`51.1013`** / **`3.990 dB`**

---

## 6. Experiment 4: Direct Comparison vs. Published H100 & Consumer GPU Speedups

We benchmarked `TPU v4-8` at the **exact dataset scales evaluated on NVIDIA H100 80GB GPUs in Table 4 of Bessa et al. (2026)** (`n = 1M, k = 16,384` and `n = 10M, k = 65,536`, Gaussian Mixture, `T = 2.0`), plus a consumer laptop **NVIDIA RTX 3050 (4GB)** run (`n = 100K, d = 128, k = 1,024`).

![TPU v4-8 vs RTX 3050 vs Paper H100 Comparison](../figures/tpu_vs_h100_gpu_comparison.png)

### 6.1 Cross-Accelerator Speedup & Quality Matrix

| Accelerator & Backend | Scale `(n, d, k)` | Baseline Compared Against | `e-means` Config / Time | Baseline Time (`@25 it`) | Speedup vs. Baseline | Test MSE Delta |
|---|---|---|---|---:|---:|---:|
| **1× H100 80GB** (Paper, SM90 CuTe BF16) | `1M, k=16,384` (`DEEP*` / `DINO10B` / `SPACEV` / `SimSearch`) | `Flash-KMeans@25` (FP16) | `1.4–2.4 ep` (~`0.036s` on `DEEP*`) | ~`0.48s` (`DEEP*`) | **`9.5×–12.9×`** (`13.6×` `DEEP*`) | `< 0%` (beats Lloyd@25) |
| **1× H100 80GB** (Paper, SM90 CuTe BF16) | `10M, k=65,536` | `Flash-KMeans@25` (FP16) | `1.4–2.0 ep` | — | **`19.2×–27.8×`** | `< 0%` (beats Lloyd@25) |
| **1× H100 80GB** (Paper, SM90 CuTe BF16) | `100M, k=262,144` | `Flash-KMeans@25` (FP16) | `1.4–2.6 ep` | — | **`19.9×–35.9×`** | `< 0%` (beats Lloyd@25) |
| **8× H100 80GB** (Paper, SM90 CuTe BF16) | `1B, k=1,048,576` | `Flash-KMeans@25` (FP16) | `1.4–2.0 ep` | — | **`21.2×–45.5×`** | `< 0%` (beats Lloyd@25) |
| **32×8 H100 → 1×8 H100 IVF** (Paper, `DINO10B`) | `10B × 1024D, k=16.7M` | Multi-node exact `Lloyd@25` | `2.5–3 ep` (`779` exact / `23.2` IVF GPU-hrs) | `6,784` GPU-hrs | **`8.7×` exact / `292×` IVF** | `−0.014%` / `−0.033%` |
| **TPU v4-8** (`emeans-tpu`, 4 chips, XLA BF16) | `1M × 96D, k=16,384` (DEEP-like) | `TPU-Lloyd@25` (XLA BF16) | `T=2.0, B=32,768` (`0.4315s`) | `0.4681s` | **`1.08×`** | **`−3.28%`** (`39.26` vs `40.59`) |
| **TPU v4-8** (`emeans-tpu`, 4 chips, XLA BF16) | `1M × 128D, k=16,384` (SIFT-like) | `TPU-Lloyd@25` (XLA BF16) | `T=2.0, B=32,768` (`0.2675s`) | `0.9111s` | **`3.41×`** | **`−5.69%`** (`53.72` vs `56.96`) |
| **TPU v4-8** (`emeans-tpu`, 4 chips, XLA BF16) | `1M × 1024D, k=16,384` (DINO-like) | `TPU-Lloyd@25` (XLA BF16) | `T=2.0, B=32,768` (`0.5307s`) | `1.7215s` | **`3.24×`** | **`−12.76%`** (`460.15` vs `527.44`) |
| **TPU v4-8** (`emeans-tpu`, 4 chips, XLA BF16) | `10M × 128D, k=65,536` | `TPU-Lloyd@25` (XLA BF16) | `T=2.0, B=524,288` (`2.8982s`) | `16.5844s` | **`5.72×`** | **`−7.91%`** (`51.21` vs `55.61`) |
| **RTX 3050 4GB** (Laptop, JAX CUDA) | `100K × 128D, k=1,024` | `Faiss-GPU@25` (warmed FP32) | `T=2.0, B=4,096` (`0.0327s`) | `0.2862s` | **`8.76×`** | **`−11.37%`** (`51.16` vs `57.72`) |

### 6.2 Reproduction Scripts (TPU Table-4 Scales & Laptop RTX 3050)

**TPU Table-4 Scales (`v4-8`):**
```python
import time, numpy as np, jax
from jax.sharding import NamedSharding, PartitionSpec as P
from emeans_tpu import DistributedEmeans, create_device_mesh, evaluate_mse, generate_synthetic_dataset
from benchmarks.reproduce_paper_tpu import tpu_lloyd_kmeans

mesh = create_device_mesh(jax.devices())
for n, d, k, ep in [(1_000_000, 128, 16_384, 2.0), (10_000_000, 128, 65_536, 2.0)]:
    x_all = generate_synthetic_dataset("gaussian_mixture", n=n + 10_000, d=d, k=k, seed=7)
    x_tr, x_te = x_all[:n], x_all[n:]
    del x_all
    x_tpu = jax.device_put(x_tr, NamedSharding(mesh, P("devices", None)))
    x_tpu.block_until_ready()
    np.asarray(DistributedEmeans(d, k, nepochs=ep, seed=99, mesh=mesh, capture_assignments=False).train(x_tpu)[0])

    t0 = time.perf_counter()
    em = DistributedEmeans(d, k, nepochs=ep, seed=42, mesh=mesh, capture_assignments=False)
    c_em, _ = em.train(x_tpu)
    c_em.block_until_ready()
    em_dt = time.perf_counter() - t0
    c_ll, ll_dt = tpu_lloyd_kmeans(x_tr, k, niter=25, seed=42, precision="bf16", mesh=mesh)
    print(f"n={n:,} k={k:,}: e-means {em_dt:.3f}s vs Lloyd@25 {ll_dt:.3f}s ({ll_dt/em_dt:.2f}x)")
```

**Laptop RTX 3050 (CUDA) vs. Warmed `Faiss-GPU`:**
```python
# Run with: XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=src python3 ...
import time, numpy as np, jax, faiss
from emeans_tpu import Emeans, evaluate_mse, generate_synthetic_dataset

x_all = generate_synthetic_dataset("gaussian_mixture", n=105_000, d=128, k=1_024, seed=7)
x_tr, x_te = x_all[:100_000], x_all[100_000:]
x_gpu = jax.device_put(x_tr)
x_gpu.block_until_ready()

np.asarray(Emeans(128, 1_024, nepochs=2, seed=99, capture_assignments=False).train(x_gpu)[0])
t0 = time.perf_counter()
em = Emeans(128, 1_024, nepochs=2, seed=42, capture_assignments=False)
c_em, _ = em.train(x_gpu)
c_em.block_until_ready()
em_dt = time.perf_counter() - t0

km = faiss.Kmeans(128, 1_024, niter=25, verbose=False, seed=99, gpu=True, max_points_per_centroid=1000)
km.train(x_tr)  # Warmup StandardGpuResources
t1 = time.perf_counter()
km.seed = 42
km.train(x_tr)
print(f"RTX 3050: e-means={em_dt:.4f}s (MSE={evaluate_mse(x_te, np.asarray(c_em)):.2f}) | Faiss-GPU@25={time.perf_counter()-t1:.4f}s (MSE={evaluate_mse(x_te, km.centroids):.2f})")
```

---

## 7. Experiment 5: TPU `v4-8` Ceiling Stress Tests (`200M` HBM, `524K` Codebook & `1B` Streaming)

To establish the practical compute and memory envelope of a single `v4-8` node (`123.0 GiB` usable HBM across `4` chips, `395 GiB` free host RAM), three extreme-scale experiments were executed:

![TPU v4-8 Scaling From 1M to 1-Billion Vectors](../figures/tpu_v4_billion_scale_breakdown.png)

### 7.1 Observed Limits

| Stress Test | Workload | Observed Runtime & Throughput | Peak Memory / Hardware Notes |
|---|---|---|---|
| **Max Resident Dataset (`DistributedEmeans`)** | `200,000,000 × 128D` BF16 (`48.8 GiB` in HBM), `k=32,768, T=2, B=4,194,304` | `8.78s` on-TPU generation; `90.024s` cold (incl. JIT); **`80.264s` post-JIT** (`4.98M vec·ep/s`) | `12,208 MiB/chip` data + **`12,733 MiB/chip` peak HBM** (`40.4%` of `31,485 MiB` chip limit → `~400M × 128D` BF16 max resident ceiling) |
| **Extreme Codebook Sharding (`ShardedEmeans`)** | `4,000,000 × 128D` BF16, **`k=524,288`** (`131,072` centroids/chip), `T=2` | **`5.693s`** post-JIT | Cross-shard `lax.pmin` + chunked dead-cluster revival across `4` chips |
| **True 1-Billion Streaming (`1B × 128D`)** | **`1,000,000,000 × 128D` BF16** (`256 GB` total streamed in `20 × 50M` host→TPU chunks), `k=16,384, T=1.0, B=1,048,576` | **`42.32s` total** (**`23.63M vec/s`**): `22.22s` H2D PCIe (`52.5%`) + **`20.08s` TPU compute (`47.5%`)** (`6.95s` compile warmup) | Uses `12.80 GB` pinned chunk buffer in host RAM; sustains **`~209 TFLOP/s` BF16** end-to-end across argmin + `segment_sum` + EMA |

### 7.2 Billion-Scale Reproduction (`examples/07_billion_scale_streaming_tpu.py`)

```bash
# Full 1-billion-vector pass on Cloud TPU (v4-8 / v5e-8 / v6e-8):
python3 examples/07_billion_scale_streaming_tpu.py \
    --n 1000000000 --d 128 --k 16384 --nepochs 1.0 --chunk-rows 50000000

# Local laptop/CPU quick smoke check:
python3 examples/07_billion_scale_streaming_tpu.py --quick
```

---

## 8. Summary of Unit & Integration Tests

| Environment | Command | Final Verified Status | Notes on Skips |
|---|---|---|---|
| **Cloud TPU `v4-8`** (`v4-node-1`) | `OPENBLAS_NUM_THREADS=64 OMP_NUM_THREADS=64 python3 -m pytest -v` | **`26 passed, 3 skipped`** in `139.93s` | Skips: `torch` (`test_emeans_core.py:163`), CUDA GPU (`test_emeans_core.py:188`), local Meta FAIR ref repo (`test_equivalence_vs_reference.py:15`). All 3 Pallas TPU tests & SPMD tests passed. |
| **Local Workstation** (`RTX 3050` CUDA + CPU) | `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -v` | **`28 passed, 1 skipped`** in `91.10s` | Skips only `@pytest.mark.tpu` (`tests/test_pallas_tpu.py:45: requires Google Cloud TPU hardware`). |
| **Static Lint Check** | `ruff check src tests examples benchmarks` | **`All checks passed!`** (`0` errors) | Run cleanly across package, tests, examples, and benchmarks. |
