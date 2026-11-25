"""Quickstart example: E-means on CPU, GPU, or single/multi-TPU."""

import jax
import numpy as np

from emeans_tpu import Emeans, NumpyEmeans, evaluate_mse, generate_synthetic_dataset


def main():
    print(f"JAX devices: {jax.devices()}")

    # Generate 20,000 vectors in 64D from a 64-cluster Gaussian mixture.
    x_train = generate_synthetic_dataset("gaussian_mixture", n=20_000, d=64, k=64, seed=0)
    x_test = generate_synthetic_dataset("gaussian_mixture", n=2_000, d=64, k=64, seed=1)

    # 1. JAX/XLA E-means (auto-selects BF16 on TPU/GPU for d > 3, FP32 on CPU).
    em = Emeans(d=64, k=64, nepochs=5, seed=42, verbose=True)
    centroids, labels = em.train(x_train)

    print("\nResolved recipe:")
    for key in ("batch_size", "alpha0", "batch_law", "precision", "sharding", "device_count"):
        print(f"  {key}: {em.recipe[key]}")

    train_mse = evaluate_mse(x_train, np.asarray(centroids))
    test_mse = evaluate_mse(x_test, np.asarray(centroids))
    print(f"\nTrain MSE: {train_mse:.4f}, Test MSE: {test_mse:.4f}")

    # Assign new vectors to their nearest centroids.
    distances, pred_labels = em.assign(x_test)
    print(f"Assigned {len(pred_labels)} test points; mean sq dist = {float(distances.mean()):.4f}")

    # 2. CPU NumPy/Faiss reference.
    nem = NumpyEmeans(d=64, k=64, nepochs=5, seed=42)
    np_centroids, _ = nem.train(x_train)
    print(f"NumpyEmeans Test MSE: {evaluate_mse(x_test, np_centroids):.4f}")


if __name__ == "__main__":
    main()
