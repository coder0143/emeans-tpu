"""Centroid-sharded multi-TPU E-means and IVF approximate assignment for large k.

On a Cloud TPU v5e-8 or v6e-8 VM:
    python examples/05_multi_tpu_sharded_and_ivf.py

To simulate 4 devices locally on CPU:
    JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=4" \\
        python examples/05_multi_tpu_sharded_and_ivf.py
"""

import jax
import numpy as np

from emeans_tpu import (
    IVFEmeans,
    ShardedEmeans,
    create_device_mesh,
    evaluate_mse,
    generate_synthetic_dataset,
)


def main():
    devices = jax.devices()
    mesh = create_device_mesh(devices)
    n, d, k = 16_384, 64, 512
    x = generate_synthetic_dataset("gaussian_mixture", n=n, d=d, k=k, seed=3)

    # 1. Centroid-sharded E-means: each device owns k // num_devices centroids.
    print(f"=== ShardedEmeans across {len(devices)} device(s) ===")
    em_sharded = ShardedEmeans(d=d, k=k, nepochs=4, seed=3, mesh=mesh, verbose=True)
    c_sh, _ = em_sharded.train(x)
    print(f"ShardedEmeans MSE: {evaluate_mse(x, np.asarray(c_sh)):.4f}")

    # 2. IVF approximate assignment E-means (Section 3.4, for very large k).
    print("\n=== IVFEmeans (nlist=32, nprobe=4) ===")
    em_ivf = IVFEmeans(d=d, k=k, nepochs=4, nlist=32, nprobe=4, seed=3, verbose=True)
    c_ivf, _ = em_ivf.train(x)
    print(f"IVFEmeans MSE: {evaluate_mse(x, np.asarray(c_ivf)):.4f}")


if __name__ == "__main__":
    main()
