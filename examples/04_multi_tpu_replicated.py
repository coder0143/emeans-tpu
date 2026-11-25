"""Multi-TPU / multi-device data-parallel E-means with replicated centroids.

On a Cloud TPU v5e-8 or v6e-8 VM:
    python examples/04_multi_tpu_replicated.py

To simulate 8 TPU chips locally on CPU:
    JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=8" \\
        python examples/04_multi_tpu_replicated.py
"""

import time

import jax
import numpy as np

from emeans_tpu import (
    DistributedEmeans,
    create_device_mesh,
    evaluate_mse,
    generate_synthetic_dataset,
)


def main():
    devices = jax.devices()
    print(f"Running DistributedEmeans across {len(devices)} device(s): {devices[0].platform}")
    mesh = create_device_mesh(devices)

    n, d, k = 32_768, 128, 256
    x = generate_synthetic_dataset("gaussian_mixture", n=n, d=d, k=k, seed=0)

    em = DistributedEmeans(
        d=d,
        k=k,
        nepochs=5,
        seed=0,
        mesh=mesh,
        verbose=True,
    )
    t0 = time.perf_counter()
    centroids, labels = em.train(x)
    elapsed = time.perf_counter() - t0

    print(
        f"\nCompleted in {elapsed:.3f}s | sharding={em.recipe['sharding']} | "
        f"devices={em.recipe['device_count']} | precision={em.recipe['precision']}"
    )
    print(f"Final MSE: {evaluate_mse(x, np.asarray(centroids)):.4f}, labels shape: {labels.shape}")


if __name__ == "__main__":
    main()
