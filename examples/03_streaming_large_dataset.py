"""Out-of-core / streaming E-means using begin / accumulate / update / end_epoch / finalize.

Use this pattern when your dataset lives on host RAM, SSD, or GCS and does not
fit in device HBM/VRAM all at once.
"""

import numpy as np

from emeans_tpu import Emeans, epoch_seed, evaluate_mse, generate_synthetic_dataset


def main():
    n, d, k = 16_384, 64, 64
    # Simulate an out-of-core host/memmap dataset.
    x_host = generate_synthetic_dataset("gaussian_mixture", n=n, d=d, k=k, seed=7)

    em = Emeans(d=d, k=k, nepochs=4, seed=7, verbose=True)
    rng = np.random.default_rng(7)
    init_centroids = x_host[rng.choice(n, k, replace=False)]

    # 1. Initialize model state and recipe.
    em.begin(n, init_centroids)
    batch_size = em.recipe["batch_size"]
    subchunk = max(1, batch_size // 2)  # Demonstrate gradient/batch accumulation across sub-chunks.

    # 2. Stream shuffled batches from host/disk each epoch.
    for epoch, rows in enumerate(em.recipe["epoch_rows"]):
        order = np.random.RandomState(epoch_seed(em.seed, epoch)).permutation(n)
        for start in range(0, rows, batch_size):
            end = min(start + batch_size, rows)
            batch_idx = order[start:end]
            # Accumulate in smaller chunks to bound device memory.
            for c_start in range(0, len(batch_idx), subchunk):
                c_end = min(c_start + subchunk, len(batch_idx))
                stats = em.accumulate(x_host[batch_idx[c_start:c_end]])
            em.update(stats)
        em.end_epoch()

    # 3. Finalize closing means.
    centroids = em.finalize()
    print(f"\nStreaming final Train MSE: {evaluate_mse(x_host, np.asarray(centroids)):.4f}")


if __name__ == "__main__":
    main()
