"""Benchmark and visualize E-means vs Lloyd k-means across epoch budgets.

Generates publication-style convergence plots (Test MSE vs epochs and wall-clock time)
suitable for running on both local laptops and Cloud TPU v5e-8 / v6e-8 instances.

Usage:
    python examples/06_benchmark_and_visualize.py --n 10000 --d 64 --k 128 --out results/
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import jax
import numpy as np

from emeans_tpu import (
    Emeans,
    evaluate_mse,
    generate_synthetic_dataset,
    lloyd_kmeans_reference,
)


def run_benchmark(n: int, d: int, k: int, dataset: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Platform: {jax.devices()[0].platform} x {len(jax.devices())} | Dataset: {dataset} ({n}x{d}, k={k})")

    x_train = generate_synthetic_dataset(dataset, n=n, d=d, k=k, seed=0)
    x_test = generate_synthetic_dataset(dataset, n=min(2000, max(500, n // 5)), d=d, k=k, seed=1)

    # Warm up XLA compilation once before timing.
    _ = Emeans(d, k, nepochs=1, seed=0).train(x_train[: min(n, max(k, 1024))])

    emeans_epochs = [0.5, 1, 2, 3, 5, 8, 12]
    em_times, em_train_mses, em_test_mses = [], [], []
    for ep in emeans_epochs:
        em = Emeans(d, k, nepochs=ep, seed=42)
        t0 = time.perf_counter()
        c, _ = em.train(x_train)
        # Ensure async device work finishes before recording wall-clock time.
        c_np = np.asarray(c)
        elapsed = time.perf_counter() - t0
        em_times.append(elapsed)
        em_train_mses.append(evaluate_mse(x_train, c_np))
        em_test_mses.append(evaluate_mse(x_test, c_np))
        print(f"  e-means T={ep:<4} -> time={elapsed:.3f}s | train_mse={em_train_mses[-1]:.4f} | test_mse={em_test_mses[-1]:.4f}")

    lloyd_iters = [1, 3, 5, 10, 15, 25]
    ll_times, ll_train_mses, ll_test_mses = [], [], []
    for it in lloyd_iters:
        t0 = time.perf_counter()
        c_ll, _, _ = lloyd_kmeans_reference(x_train, k, niter=it, seed=42)
        elapsed = time.perf_counter() - t0
        ll_times.append(elapsed)
        ll_train_mses.append(evaluate_mse(x_train, c_ll))
        ll_test_mses.append(evaluate_mse(x_test, c_ll))
        print(f"  Lloyd   T={it:<4} -> time={elapsed:.3f}s | train_mse={ll_train_mses[-1]:.4f} | test_mse={ll_test_mses[-1]:.4f}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot generation.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    lloyd25_test = ll_test_mses[-1]

    # Left: Normalized Test MSE vs Epochs
    axes[0].plot(emeans_epochs, np.array(em_test_mses) / lloyd25_test, "o-", label="e-means (JAX/XLA)", lw=2)
    axes[0].plot(lloyd_iters, np.array(ll_test_mses) / lloyd25_test, "s--", label="Lloyd k-means", lw=2)
    axes[0].axhline(1.0, color="gray", ls=":", lw=1, label="Lloyd@25 baseline")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Epochs (passes over dataset)")
    axes[0].set_ylabel("Test MSE / Lloyd@25")
    axes[0].set_title(f"{dataset} (n={n}, d={d}, k={k})")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Right: Normalized Test MSE vs Wall-Clock Time
    axes[1].plot(em_times, np.array(em_test_mses) / lloyd25_test, "o-", label="e-means (JAX/XLA)", lw=2)
    axes[1].plot(ll_times, np.array(ll_test_mses) / lloyd25_test, "s--", label="Lloyd k-means", lw=2)
    axes[1].axhline(1.0, color="gray", ls=":", lw=1)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Wall-clock time (s)")
    axes[1].set_ylabel("Test MSE / Lloyd@25")
    axes[1].set_title(f"Speed-Quality Tradeoff ({jax.devices()[0].platform} x {len(jax.devices())})")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    plot_path = out_dir / f"emeans_benchmark_{dataset}_n{n}_k{k}.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"\nSaved benchmark figure to {plot_path}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark and visualize e-means vs Lloyd k-means.")
    parser.add_argument("--n", type=int, default=8192)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--dataset", type=str, default="gaussian_mixture")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    run_benchmark(args.n, args.d, args.k, args.dataset, args.out)


if __name__ == "__main__":
    main()
