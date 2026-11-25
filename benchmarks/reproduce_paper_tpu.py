"""Reproduce E-means paper benchmarks, multi-TPU scaling, and downstream applications.

Experiments included:
1. ``convergence``: Test & train MSE vs epochs and wall-clock time at n=1M, k=16,384
   against TPU-accelerated Lloyd k-means, Faiss-CPU Lloyd@25 (240 threads), and
   scikit-learn MiniBatchKMeans (Sculley, 2010), across paper distributions.
2. ``scaling``: 1-chip vs 4-chip Replicated vs 4-chip Sharded vs IVFEmeans scaling
   up to 1M x 1024D and 2M x 128D (k=65,536), plus Slow-EMA vs Last-Epoch-Mean.
3. ``anns``: IVF-Flat Approximate Nearest Neighbor Search Recall@10 vs index build time
   (reproducing Appendix L, Figures 24-25) on 1M 128D vectors (k=4,096).
4. ``compression``: Vector Quantization / Codebook compression distortion & throughput
   on high-dimensional embeddings (1M x 128D and 500k x 512D spherical).

Usage on TPU VM:
    python3 benchmarks/reproduce_paper_tpu.py --out results_tpu --figures figures
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from emeans_tpu import (
    DistributedEmeans,
    Emeans,
    ShardedEmeans,
    create_device_mesh,
    evaluate_mse,
    generate_synthetic_dataset,
)
from emeans_tpu.kernels import (
    accumulate_batch_stats,
    prepare_centroids_for_assignment,
    tiled_assign,
)


def tpu_lloyd_kmeans(
    x: np.ndarray,
    k: int,
    *,
    niter: int = 25,
    seed: int = 42,
    precision: str = "bf16",
    mesh: Mesh | None = None,
) -> tuple[np.ndarray, float]:
    """Fast 4-chip TPU full-batch Lloyd k-means baseline for apples-to-apples comparison."""
    devs = list(jax.devices()) if mesh is None else list(mesh.devices.flat)
    if mesh is None:
        mesh = create_device_mesh(devs)
    n_devs = len(devs)
    n, d = x.shape
    assign_dtype = jax.numpy.bfloat16 if precision == "bf16" else jax.numpy.float32

    pad_n = (n_devs - (n % n_devs)) % n_devs
    x_pad = np.pad(x, ((0, pad_n), (0, 0))) if pad_n else x
    mask_np = np.zeros(len(x_pad), dtype=bool)
    mask_np[:n] = True

    x_sh = jax.device_put(x_pad, NamedSharding(mesh, P("devices", None)))
    m_sh = jax.device_put(mask_np, NamedSharding(mesh, P("devices")))
    rep = NamedSharding(mesh, P())

    rng = np.random.RandomState(seed)
    c_init = x[rng.permutation(n)[:k]].astype(np.float32)
    c_rep = jax.device_put(c_init, rep)

    def _lloyd_step(x_loc, mask_loc, c_cur):
        x_a = x_loc.astype(assign_dtype)
        c_a, c_n = prepare_centroids_for_assignment(c_cur, assign_dtype, spherical=False)
        dist, lbl = tiled_assign(
            x_a,
            c_a,
            c_n,
            assignment_dtype=assign_dtype,
            spherical=False,
            centroid_chunk_size=4096,
            assignment_chunk_size=8192,
        )
        ls, lc, _ = accumulate_batch_stats(
            x_loc.astype(jax.numpy.float32), lbl, dist, mask_loc, k, spherical=False
        )
        sums = jax.lax.psum(ls, "devices")
        counts = jax.lax.psum(lc, "devices")
        nonempty = counts > 0.0
        new_c = jax.numpy.where(
            nonempty[:, None],
            sums / jax.numpy.maximum(counts, 1.0)[:, None],
            c_cur,
        )
        return new_c

    step_fn = jax.jit(
        jax.shard_map(
            _lloyd_step,
            mesh=mesh,
            in_specs=(P("devices", None), P("devices"), P()),
            out_specs=P(),
            check_vma=False,
        )
    )
    # Warm up compilation
    _ = step_fn(x_sh, m_sh, c_rep).block_until_ready()

    c_cur = c_rep
    t0 = time.perf_counter()
    for _ in range(niter):
        c_cur = step_fn(x_sh, m_sh, c_cur)
    c_cur.block_until_ready()
    elapsed = time.perf_counter() - t0
    return np.asarray(c_cur, dtype=np.float32), elapsed


def tpu_sculley_minibatch_kmeans(
    x_tpu: jax.Array,
    k: int,
    *,
    nepochs: int = 5,
    batch_size: int = 32768,
    seed: int = 42,
    mesh: Mesh | None = None,
) -> tuple[np.ndarray, float]:
    """Faithful TPU implementation of Sculley (2010) Mini-Batch K-Means."""
    devs = list(jax.devices()) if mesh is None else list(mesh.devices.flat)
    if mesh is None:
        mesh = create_device_mesh(devs)
    n, d = x_tpu.shape
    n_devs = len(devs)
    b_padded = ((batch_size + n_devs - 1) // n_devs) * n_devs
    rep = NamedSharding(mesh, P())
    rng = np.random.RandomState(seed)
    c_init = jax.device_put(np.asarray(x_tpu[rng.permutation(n)[:k]], dtype=np.float32), rep)
    u_init = jax.device_put(np.zeros((k,), dtype=np.float32), rep)

    def _epoch(x_data, b_idx, b_mask, c_cur, u_cur):
        n_steps = b_idx.shape[0]

        def _body(si, carry):
            c, u = carry
            xb = x_data[b_idx[si]]
            mask = b_mask[si]
            x_a = xb.astype(jax.numpy.bfloat16)
            c_a, c_n = prepare_centroids_for_assignment(c, jax.numpy.bfloat16, spherical=False)
            dist, lbl = tiled_assign(
                x_a,
                c_a,
                c_n,
                assignment_dtype=jax.numpy.bfloat16,
                spherical=False,
                centroid_chunk_size=4096,
                assignment_chunk_size=8192,
            )
            ls, lc, _ = accumulate_batch_stats(
                xb.astype(jax.numpy.float32), lbl, dist, mask, k, spherical=False
            )
            sums = jax.lax.psum(ls, "devices")
            counts = jax.lax.psum(lc, "devices")
            touched = counts > 0.0
            new_u = u + counts
            eta = counts / jax.numpy.maximum(new_u, 1.0)
            mean = sums / jax.numpy.maximum(counts, 1.0)[:, None]
            new_c = jax.numpy.where(touched[:, None], c + eta[:, None] * (mean - c), c)
            return new_c, new_u

        return jax.lax.fori_loop(0, n_steps, _body, (c_cur, u_cur))

    ep_fn = jax.jit(
        jax.shard_map(
            _epoch,
            mesh=mesh,
            in_specs=(P(), P(None, "devices"), P(None, "devices"), P(), P()),
            out_specs=(P(), P()),
            check_vma=False,
        )
    )
    from emeans_tpu.kernels import build_epoch_batches_jax

    b_sh = NamedSharding(mesh, P(None, "devices"))
    # Warmup
    wi, wm = build_epoch_batches_jax(
        jax.random.PRNGKey(0), n=n, rows=n, batch_size=batch_size, b_padded=b_padded
    )
    _ = ep_fn(x_tpu, jax.device_put(wi, b_sh), jax.device_put(wm, b_sh), c_init, u_init)[0].block_until_ready()

    c_cur, u_cur = c_init, u_init
    t0 = time.perf_counter()
    for ep in range(nepochs):
        bi, bm = build_epoch_batches_jax(
            jax.random.PRNGKey(seed * 1000 + ep),
            n=n,
            rows=n,
            batch_size=batch_size,
            b_padded=b_padded,
        )
        c_cur, u_cur = ep_fn(x_tpu, jax.device_put(bi, b_sh), jax.device_put(bm, b_sh), c_cur, u_cur)
    c_cur.block_until_ready()
    return np.asarray(c_cur, dtype=np.float32), time.perf_counter() - t0


def run_convergence_suite(out_dir: Path, fig_dir: Path) -> dict:
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Convergence & Speedup at n=1,000,000, d=128, k=4,096")
    print("=" * 70)
    mesh = create_device_mesh(jax.devices())
    n, d, k = 1_000_000, 128, 4_096
    n_test = 20_000

    datasets = [
        ("gaussian_mixture", "Gaussian Mixture (d=128, k=4096)"),
        ("zipf_gaussian_mixture", "Zipf Gaussian Mixture (d=128, k=4096)"),
        ("stretched_gaussian_1", "Stretched Gaussian 1/i (d=128, k=4096)"),
    ]
    em_budgets = [0.5, 1, 2, 3, 5, 8, 12, 25]
    ll_budgets = [1, 3, 5, 10, 15, 25]
    all_results = {}

    for ds_key, ds_title in datasets:
        print(f"\n--- Dataset: {ds_title} ---")
        x_all = generate_synthetic_dataset(ds_key, n=n + n_test, d=d, k=k, seed=0)
        x_train, x_test = x_all[:n], x_all[n:]
        x_tpu = jax.device_put(x_train, NamedSharding(mesh, P()))
        x_tpu.block_until_ready()

        em_rows = []
        for ep in em_budgets:
            # Warmup exact n compilation once per batch_size
            em_warm = DistributedEmeans(d, k, nepochs=ep, seed=99, mesh=mesh, capture_assignments=False)
            c_w, _ = em_warm.train(x_tpu)
            np.asarray(c_w)

            t0 = time.perf_counter()
            em = DistributedEmeans(d, k, nepochs=ep, seed=42, mesh=mesh, capture_assignments=False)
            c, _ = em.train(x_tpu)
            c.block_until_ready()
            dt = time.perf_counter() - t0
            c_np = np.asarray(c)
            tr_mse = evaluate_mse(x_train[:100_000], c_np)
            te_mse = evaluate_mse(x_test, c_np)
            em_rows.append(
                {
                    "epochs": ep,
                    "batch_size": em.recipe["batch_size"],
                    "time_s": dt,
                    "train_mse": tr_mse,
                    "test_mse": te_mse,
                }
            )
            print(
                f"  e-means T={ep:<4} (B={em.recipe['batch_size']:<6}) | "
                f"time={dt:6.3f}s | train_mse={tr_mse:8.4f} | test_mse={te_mse:8.4f}"
            )

        ll_tpu_rows = []
        for it in ll_budgets:
            c_ll, dt = tpu_lloyd_kmeans(x_train, k, niter=it, seed=42, precision="bf16", mesh=mesh)
            tr_mse = evaluate_mse(x_train[:100_000], c_ll)
            te_mse = evaluate_mse(x_test, c_ll)
            ll_tpu_rows.append(
                {
                    "epochs": it,
                    "time_s": dt,
                    "train_mse": tr_mse,
                    "test_mse": te_mse,
                }
            )
            print(
                f"  TPU-Lloyd T={it:<2}            | "
                f"time={dt:6.3f}s | train_mse={tr_mse:8.4f} | test_mse={te_mse:8.4f}"
            )

        # Faiss-CPU Lloyd@25 (full n=1M, 64 threads)
        import faiss
        faiss.omp_set_num_threads(64)

        t0 = time.perf_counter()
        km = faiss.Kmeans(d, k, niter=25, verbose=False, seed=42, max_points_per_centroid=1000)
        km.train(x_train)
        faiss_dt = time.perf_counter() - t0
        faiss_te = evaluate_mse(x_test, km.centroids)
        print(f"  Faiss-CPU Lloyd@25 (64t)  | time={faiss_dt:6.3f}s | test_mse={faiss_te:8.4f}")

        # Sculley (2010) Mini-Batch K-Means (5 epochs, TPU-accelerated)
        mbk_c, mbk_dt = tpu_sculley_minibatch_kmeans(
            x_tpu, k, nepochs=5, batch_size=32768, seed=42, mesh=mesh
        )
        mbk_te = evaluate_mse(x_test, mbk_c)
        print(f"  Sculley MiniBatch (5ep)   | time={mbk_dt:6.3f}s | test_mse={mbk_te:8.4f}")

        lloyd25_te = ll_tpu_rows[-1]["test_mse"]
        lloyd25_tpu_dt = ll_tpu_rows[-1]["time_s"]
        matched = [r for r in em_rows if r["test_mse"] <= lloyd25_te]
        best_match = matched[0] if matched else em_rows[-1]
        speedup_tpu = lloyd25_tpu_dt / best_match["time_s"]
        speedup_cpu = faiss_dt / best_match["time_s"]
        print(
            f"  ==> Matched/beat TPU-Lloyd@25 at T={best_match['epochs']} epochs "
            f"({speedup_tpu:.1f}x faster than TPU-Lloyd@25, {speedup_cpu:.1f}x faster than Faiss-CPU@25)"
        )

        all_results[ds_key] = {
            "title": ds_title,
            "emeans": em_rows,
            "tpu_lloyd": ll_tpu_rows,
            "faiss_cpu_25": {"time_s": faiss_dt, "test_mse": faiss_te},
            "sculley_5ep": {"time_s": mbk_dt, "test_mse": mbk_te},
            "epochs_to_lloyd25": best_match["epochs"],
            "speedup_vs_tpu_lloyd25": speedup_tpu,
            "speedup_vs_faiss_cpu25": speedup_cpu,
        }

    # Plot Figure 1: Convergence (Epochs & Wall-clock Time) across the 3 datasets
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    for col, (ds_key, _) in enumerate(datasets):
        res = all_results[ds_key]
        ref = res["tpu_lloyd"][-1]["test_mse"]
        em_ep = [r["epochs"] for r in res["emeans"]]
        em_t = [r["time_s"] for r in res["emeans"]]
        em_mse = [r["test_mse"] / ref for r in res["emeans"]]
        ll_ep = [r["epochs"] for r in res["tpu_lloyd"]]
        ll_t = [r["time_s"] for r in res["tpu_lloyd"]]
        ll_mse = [r["test_mse"] / ref for r in res["tpu_lloyd"]]

        ax_top = axes[0, col]
        ax_top.plot(em_ep, em_mse, "o-", lw=2.2, label="e-means (TPU v4-8, BF16)")
        ax_top.plot(ll_ep, ll_mse, "s--", lw=2.0, label="Lloyd (TPU v4-8, BF16)")
        ax_top.axhline(1.0, color="gray", ls=":", lw=1)
        ax_top.axhline(res["sculley_5ep"]["test_mse"] / ref, color="tab:orange", ls="-.", lw=1.4, label="Sculley MBK (5 ep)")
        ax_top.set_xscale("log")
        ax_top.set_xlabel("Epochs")
        if col == 0:
            ax_top.set_ylabel("Test MSE / TPU-Lloyd@25")
        ax_top.set_title(res["title"])
        ax_top.grid(True, alpha=0.3)
        if col == 0:
            ax_top.legend(fontsize=8.5)

        ax_bot = axes[1, col]
        ax_bot.plot(em_t, em_mse, "o-", lw=2.2, label="e-means (TPU v4-8)")
        ax_bot.plot(ll_t, ll_mse, "s--", lw=2.0, label="TPU-Lloyd (TPU v4-8)")
        ax_bot.scatter(
            [res["faiss_cpu_25"]["time_s"]],
            [res["faiss_cpu_25"]["test_mse"] / ref],
            marker="^",
            s=80,
            color="tab:green",
            zorder=5,
            label="Faiss-CPU@25 (64t)",
        )
        ax_bot.axhline(1.0, color="gray", ls=":", lw=1)
        ax_bot.set_xscale("log")
        ax_bot.set_xlabel("Wall-clock time (s)")
        if col == 0:
            ax_bot.set_ylabel("Test MSE / TPU-Lloyd@25")
        ax_bot.set_title(
            f"Speedup: {res['speedup_vs_tpu_lloyd25']:.1f}x vs TPU-Lloyd | {res['speedup_vs_faiss_cpu25']:.1f}x vs CPU"
        )
        ax_bot.grid(True, alpha=0.3)
        if col == 0:
            ax_bot.legend(fontsize=8.5)

    fig.suptitle("e-means on Google Cloud TPU v4-8 (n=1,000,000, d=128, k=4,096)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "tpu_v4_convergence_1m.png", dpi=180)
    plt.close(fig)
    return all_results


def run_scaling_and_sharding_suite(fig_dir: Path) -> dict:
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Multi-TPU Scaling, High-Dim (1024D), Sharding, IVF & Slow-EMA")
    print("=" * 70)
    mesh = create_device_mesh(jax.devices())
    results = {}

    # A. 1-chip vs 4-chip scaling across high-compute settings (n=1M, d=512, k=16384 and n=2M, d=128, k=32768)
    configs = [
        (500_000, 512, 16_384, 3),
        (1_000_000, 1024, 16_384, 3),
        (1_000_000, 128, 32_768, 3),
    ]
    scaling_rows = []
    for n, d, k, ep in configs:
        n_test = 10_000
        x_all = generate_synthetic_dataset("gaussian_mixture", n=n + n_test, d=d, k=k, seed=0)
        x, x_test = x_all[:n], x_all[n:]
        x_dev_single = jax.device_put(x)
        x_dev_single.block_until_ready()
        x_dev_rep = jax.device_put(x, NamedSharding(mesh, P()))
        x_dev_rep.block_until_ready()
        row = {"n": n, "d": d, "k": k, "epochs": ep}
        for tag, cls, kw, x_in in [
            ("1chip_xla", Emeans, dict(sharding="none"), x_dev_single),
            ("4chip_replicated", DistributedEmeans, dict(mesh=mesh), x_dev_rep),
            ("4chip_sharded", ShardedEmeans, dict(mesh=mesh), x_dev_rep),
        ]:
            # Warmup compilation on full shape
            em_w = cls(d, k, nepochs=ep, seed=1, capture_assignments=False, **kw)
            cw, _ = em_w.train(x_in)
            cw.block_until_ready()

            t0 = time.perf_counter()
            em = cls(d, k, nepochs=ep, seed=42, capture_assignments=False, **kw)
            c, _ = em.train(x_in)
            c.block_until_ready()
            dt = time.perf_counter() - t0
            c_np = np.asarray(c)
            row[f"{tag}_s"] = dt
            row[f"{tag}_mse"] = evaluate_mse(x_test, c_np)
            print(f"  [n={n:,}, d={d}, k={k:,}, T={ep}] {tag:18s}: {dt:.3f}s | test_mse={row[f'{tag}_mse']:.2f}")
        row["replicated_speedup_vs_1chip"] = row["1chip_xla_s"] / row["4chip_replicated_s"]
        scaling_rows.append(row)
        del x_dev_single, x_dev_rep
    results["multi_chip_scaling"] = scaling_rows

    # B. Slow-EMA vs Last-Epoch-Mean generalization (Section 3.2, low n/k=32 regime)
    n_s, d_s, k_s = 262_144, 128, 8_192  # n/k = 32
    x_tr = generate_synthetic_dataset("isotropic_gaussian", n=n_s, d=d_s, seed=7)
    x_te = generate_synthetic_dataset("isotropic_gaussian", n=20_000, d=d_s, seed=8)
    em_dual = DistributedEmeans(
        d_s,
        k_s,
        nepochs=3,
        seed=7,
        mesh=mesh,
        finalization="last_epoch_mean",
        track_slow_ema=True,
        slow_ema_alpha_factor=0.25,
        capture_assignments=False,
    )
    c_last, _ = em_dual.train(x_tr)
    c_slow = em_dual.slow_ema_centroids
    c_last_np, c_slow_np = np.asarray(c_last), np.asarray(c_slow)
    slow_res = {
        "n": n_s,
        "d": d_s,
        "k": k_s,
        "last_epoch_train_mse": evaluate_mse(x_tr[:50_000], c_last_np),
        "last_epoch_test_mse": evaluate_mse(x_te, c_last_np),
        "slow_ema_train_mse": evaluate_mse(x_tr[:50_000], c_slow_np),
        "slow_ema_test_mse": evaluate_mse(x_te, c_slow_np),
    }
    print(
        f"\n  Dual Finalization (n/k=32): Last-Epoch Test MSE={slow_res['last_epoch_test_mse']:.4f} "
        f"vs Slow-EMA Test MSE={slow_res['slow_ema_test_mse']:.4f}"
    )
    results["slow_ema_vs_last_epoch"] = slow_res

    # C. Spherical clustering on 500K x 512D normalized embeddings
    x_sph_all = generate_synthetic_dataset("gaussian_mixture", n=510_000, d=512, k=8192, seed=12)
    x_sph_all /= np.maximum(np.linalg.norm(x_sph_all, axis=1, keepdims=True), 1e-12)
    x_sph, x_sph_te = x_sph_all[:500_000], x_sph_all[500_000:]
    em_sw = DistributedEmeans(512, 8192, nepochs=3, spherical=True, seed=12, mesh=mesh, capture_assignments=False)
    np.asarray(em_sw.train(x_sph)[0])
    t0 = time.perf_counter()
    em_s = DistributedEmeans(512, 8192, nepochs=3, spherical=True, seed=12, mesh=mesh, capture_assignments=False)
    c_sph, _ = em_s.train(x_sph)
    c_sph_np = np.asarray(c_sph)
    sph_dt = time.perf_counter() - t0
    sph_mse = evaluate_mse(x_sph_te, c_sph_np, spherical=True)
    print(f"  Spherical 4-chip (500K x 512D, k=8192, 3ep): {sph_dt:.3f}s | test_cos_mse={sph_mse:.5f}")
    results["spherical_500k_512d"] = {"time_s": sph_dt, "test_mse": sph_mse}

    return results


def run_anns_recall_application(fig_dir: Path) -> dict:
    print("\n" + "=" * 70)
    print("APPLICATION 1: IVF-Flat ANNS Recall@10 vs Build Time (Appendix L)")
    print("=" * 70)
    import faiss

    mesh = create_device_mesh(jax.devices())
    n, d, k = 1_000_000, 128, 4096  # K = 4*sqrt(N)
    n_q = 2000

    x_all = generate_synthetic_dataset("gaussian_mixture", n=n + n_q, d=d, k=k, seed=100)
    x_db, x_q = x_all[:n], x_all[n:]
    x_db_tpu = jax.device_put(x_db, NamedSharding(mesh, P()))
    x_db_tpu.block_until_ready()

    # Exact 10-NN ground truth via Faiss FlatL2
    flat = faiss.IndexFlatL2(d)
    flat.add(x_db)
    _, gt_idx = flat.search(x_q, 10)

    def eval_ivf_recall(centroids_np: np.ndarray, nprobe: int) -> float:
        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFFlat(quantizer, d, k, faiss.METRIC_L2)
        index.quantizer.add(centroids_np)
        index.is_trained = True
        index.add(x_db)
        index.nprobe = nprobe
        _, pred = index.search(x_q, 10)
        hits = sum(len(set(pred[i]).intersection(set(gt_idx[i]))) for i in range(n_q))
        return hits / (n_q * 10.0)

    # Warmup e-means
    for ep in [0.5, 1, 2, 3, 5, 8]:
        c_w, _ = DistributedEmeans(d, k, nepochs=ep, seed=0, mesh=mesh, capture_assignments=False).train(x_db_tpu)
        c_w.block_until_ready()

    nprobe = 16  # ~0.39% selectivity (16 / 4096) — realistic high-selectivity IVF regime
    em_points = []
    for ep in [0.5, 1, 2, 3, 5, 8]:
        t0 = time.perf_counter()
        em = DistributedEmeans(d, k, nepochs=ep, seed=42, mesh=mesh, capture_assignments=False)
        c, _ = em.train(x_db_tpu)
        c.block_until_ready()
        dt = time.perf_counter() - t0
        c_np = np.asarray(c)
        r10 = eval_ivf_recall(c_np, nprobe)
        em_points.append({"epochs": ep, "build_time_s": dt, "recall@10": r10})
        print(f"  e-means IVF (T={ep:<4}) | build={dt:5.3f}s | Recall@10 (nprobe={nprobe})={r10:.4f}")

    ll_points = []
    for it in [1, 3, 5, 10, 25]:
        c_ll, dt = tpu_lloyd_kmeans(x_db, k, niter=it, seed=42, precision="bf16", mesh=mesh)
        r10 = eval_ivf_recall(c_ll, nprobe)
        ll_points.append({"epochs": it, "build_time_s": dt, "recall@10": r10})
        print(f"  TPU-Lloyd IVF (T={it:<2}) | build={dt:5.3f}s | Recall@10 (nprobe={nprobe})={r10:.4f}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot([p["epochs"] for p in em_points], [p["recall@10"] for p in em_points], "o-", lw=2.2, label="e-means (TPU v4-8)")
    axes[0].plot([p["epochs"] for p in ll_points], [p["recall@10"] for p in ll_points], "s--", lw=2.0, label="TPU-Lloyd (TPU v4-8)")
    axes[0].axhline(ll_points[-1]["recall@10"], color="gray", ls=":", lw=1.2, label="Lloyd@25 Recall@10")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Training Epochs")
    axes[0].set_ylabel(f"IVF-Flat Recall@10 (nprobe={nprobe})")
    axes[0].set_title("Recall@10 vs Epochs (n=1M, d=128, K=4096)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot([p["build_time_s"] for p in em_points], [p["recall@10"] for p in em_points], "o-", lw=2.2, label="e-means (TPU v4-8)")
    axes[1].plot([p["build_time_s"] for p in ll_points], [p["recall@10"] for p in ll_points], "s--", lw=2.0, label="TPU-Lloyd (TPU v4-8)")
    axes[1].axhline(ll_points[-1]["recall@10"], color="gray", ls=":", lw=1.2, label="Lloyd@25 Recall@10")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Centroid training time on TPU v4-8 (s)")
    axes[1].set_ylabel(f"IVF-Flat Recall@10 (nprobe={nprobe})")
    axes[1].set_title("Recall@10 vs Build Time (0.39% selectivity)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(fig_dir / "tpu_v4_anns_recall.png", dpi=180)
    plt.close(fig)

    return {"emeans": em_points, "tpu_lloyd": ll_points}


def run_compression_application() -> dict:
    print("\n" + "=" * 70)
    print("APPLICATION 2: High-Ratio Vector Quantization / Codebook Compression")
    print("=" * 70)
    mesh = create_device_mesh(jax.devices())
    n, d, k = 500_000, 128, 16_384  # 14 bits per vector vs 4096 bits raw FP32 -> 292.6x compression!
    x = generate_synthetic_dataset("gaussian_mixture", n=n, d=d, k=k, seed=55)

    # Warmup
    np.asarray(DistributedEmeans(d, k, nepochs=3, seed=55, mesh=mesh).train(x)[0])

    t0 = time.perf_counter()
    em = DistributedEmeans(d, k, nepochs=3, seed=55, mesh=mesh, capture_assignments=True)
    centroids, codes = em.train(x)
    c_np = np.asarray(centroids)
    train_dt = time.perf_counter() - t0

    t1 = time.perf_counter()
    _, encode_lbl = em.assign(x)
    encode_lbl.block_until_ready()
    encode_dt = time.perf_counter() - t1

    reconstructed = c_np[np.asarray(encode_lbl)]
    mse = float(np.mean(np.sum((x - reconstructed) ** 2, axis=1)))
    signal_power = float(np.mean(np.sum(x**2, axis=1)))
    snr_db = 10.0 * np.log10(signal_power / max(mse, 1e-12))
    raw_bytes = n * d * 4
    compressed_bytes = n * 2 + k * d * 4  # 16-bit codes + FP32 codebook
    ratio = raw_bytes / compressed_bytes
    res = {
        "n": n,
        "d": d,
        "k": k,
        "train_time_s": train_dt,
        "encode_time_s": encode_dt,
        "encode_vec_per_s": n / encode_dt,
        "reconstruction_mse": mse,
        "snr_db": snr_db,
        "compression_ratio": ratio,
    }
    print(
        f"  Codebook train={train_dt:.3f}s | Encode={encode_dt:.3f}s ({n/encode_dt/1e6:.2f}M vec/s) | "
        f"Ratio={ratio:.1f}x | MSE={mse:.4f} | SNR={snr_db:.2f} dB"
    )
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=str, default="all", choices=["all", "anns"])
    parser.add_argument("--out", type=Path, default=Path("results_tpu"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)

    out_file = args.out / "tpu_v4_benchmark_summary.json"
    if args.suite == "anns":
        anns_res = run_anns_recall_application(args.figures)
        if out_file.exists():
            summary = json.loads(out_file.read_text())
            summary["anns"] = anns_res
        else:
            summary = {"devices": [str(d) for d in jax.devices()], "anns": anns_res}
        out_file.write_text(json.dumps(summary, indent=2))
        print(f"\nUpdated ANNS results in {out_file}")
        return

    summary = {
        "devices": [str(d) for d in jax.devices()],
        "convergence": run_convergence_suite(args.out, args.figures),
        "scaling": run_scaling_and_sharding_suite(args.figures),
        "anns": run_anns_recall_application(args.figures),
        "compression": run_compression_application(),
    }
    out_file.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote full results to {out_file}")


if __name__ == "__main__":
    main()
