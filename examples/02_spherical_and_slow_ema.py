"""Spherical (cosine) clustering and Slow-EMA vs Last-Epoch-Mean finalization."""

import numpy as np

from emeans_tpu import Emeans, evaluate_mse, generate_synthetic_dataset


def main():
    # Normalize vectors to unit norm for spherical / cosine clustering.
    x_train = generate_synthetic_dataset("gaussian_mixture", n=10_000, d=48, k=64, seed=10)
    x_test = generate_synthetic_dataset("gaussian_mixture", n=2_000, d=48, k=64, seed=11)
    x_train /= np.linalg.norm(x_train, axis=1, keepdims=True)
    x_test /= np.linalg.norm(x_test, axis=1, keepdims=True)

    # Track BOTH last-epoch-mean (train-optimized) and slow-EMA (test-optimized) in one run!
    em = Emeans(
        d=48,
        k=64,
        nepochs=3,
        spherical=True,
        finalization="last_epoch_mean",
        track_slow_ema=True,
        slow_ema_alpha_factor=0.25,
        seed=42,
    )
    centroids_train, _ = em.train(x_train)
    centroids_slow = em.slow_ema_centroids

    print("Spherical norm check (mean L2 norm):", float(np.linalg.norm(centroids_train, axis=1).mean()))
    print(
        "Last-epoch-mean  -> Train MSE:",
        f"{evaluate_mse(x_train, np.asarray(centroids_train), spherical=True):.5f}",
        "Test MSE:",
        f"{evaluate_mse(x_test, np.asarray(centroids_train), spherical=True):.5f}",
    )
    print(
        "Slow-EMA         -> Train MSE:",
        f"{evaluate_mse(x_train, np.asarray(centroids_slow), spherical=True):.5f}",
        "Test MSE:",
        f"{evaluate_mse(x_test, np.asarray(centroids_slow), spherical=True):.5f}",
    )

    # In spherical mode, assign() returns cosine similarities (higher is closer).
    sims, labels = em.assign(x_test[:5])
    print("Top-5 test cosine similarities:", np.round(np.asarray(sims), 4))
    print("Top-5 test labels:", np.asarray(labels))


if __name__ == "__main__":
    main()
