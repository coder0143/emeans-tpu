"""Synthetic benchmark datasets (Appendix D.2) and clustering evaluation utilities."""

from __future__ import annotations

import numpy as np


def generate_synthetic_dataset(
    name: str,
    n: int,
    d: int,
    *,
    k: int | None = None,
    seed: int = 0,
    dtype: str = "float32",
) -> np.ndarray:
    """Generate one of the seven synthetic datasets from Appendix D.2.

    All datasets are normalized to have unit average per-coordinate variance.

    Supported ``name`` values:
    - ``"uniform_cube"``: ``x ~ U(-sqrt(3), sqrt(3))^d``
    - ``"isotropic_gaussian"``: ``x ~ N(0, I_d)``
    - ``"stretched_gaussian_0.5"``: variances ``lambda_i ~ i^{-1/2}``
    - ``"stretched_gaussian_1"``: variances ``lambda_i ~ i^{-1}``
    - ``"stretched_gaussian_2"``: variances ``lambda_i ~ i^{-2}``
    - ``"gaussian_mixture"``: ``k`` clusters with ``sigma_mu^2 = 2/3, sigma_w^2 = 1/3``
    - ``"zipf_gaussian_mixture"``: same with cluster probabilities proportional to ``1/g``
    """
    rng = np.random.default_rng(seed)
    n, d = int(n), int(d)

    if name == "uniform_cube":
        bound = np.sqrt(3.0)
        return rng.uniform(-bound, bound, size=(n, d)).astype(dtype)

    if name == "isotropic_gaussian":
        return rng.standard_normal(size=(n, d)).astype(dtype)

    if name.startswith("stretched_gaussian_"):
        a = float(name.split("_")[-1])
        idx = np.arange(1, d + 1, dtype=np.float64)
        weights = idx ** (-a)
        lambdas = d * weights / weights.sum()
        std = np.sqrt(lambdas).astype(np.float32)
        z = rng.standard_normal(size=(n, d)).astype(np.float32)
        return (z * std[None, :]).astype(dtype)

    if name in ("gaussian_mixture", "zipf_gaussian_mixture"):
        if k is None:
            raise ValueError(f"k must be provided for {name!r}")
        k = int(k)
        sigma_mu = np.sqrt(2.0 / 3.0)
        sigma_w = np.sqrt(1.0 / 3.0)
        centers = (rng.standard_normal(size=(k, d)) * sigma_mu).astype(np.float32)
        if name == "zipf_gaussian_mixture":
            probs = 1.0 / np.arange(1, k + 1, dtype=np.float64)
            probs /= probs.sum()
            assignments = rng.choice(k, size=n, replace=True, p=probs)
        else:
            assignments = rng.integers(0, k, size=n)
        noise = (rng.standard_normal(size=(n, d)) * sigma_w).astype(np.float32)
        return (centers[assignments] + noise).astype(dtype)

    raise ValueError(f"unknown synthetic dataset {name!r}")


def evaluate_mse(
    x: np.ndarray,
    centroids: np.ndarray,
    *,
    spherical: bool = False,
    chunk_size: int = 8192,
) -> float:
    """Compute exact FP64 Mean Squared Error (or 2 - 2*cos in spherical mode)."""
    c64 = np.asarray(centroids, dtype=np.float64)
    c_norms = np.einsum("ij,ij->i", c64, c64)
    total_sse = 0.0
    n = len(x)
    for begin in range(0, n, chunk_size):
        end = min(begin + chunk_size, n)
        xb = np.asarray(x[begin:end], dtype=np.float64)
        dots = xb @ c64.T
        if spherical:
            best_sim = np.max(dots, axis=1)
            total_sse += float(np.sum(2.0 - 2.0 * best_sim))
        else:
            x_norms = np.einsum("ij,ij->i", xb, xb)
            sq_dists = x_norms[:, None] + c_norms[None, :] - 2.0 * dots
            best = np.maximum(np.min(sq_dists, axis=1), 0.0)
            total_sse += float(np.sum(best))
    return total_sse / max(1, n)


def lloyd_kmeans_reference(
    x: np.ndarray,
    k: int,
    *,
    niter: int = 25,
    seed: int = 1234,
    spherical: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Reference full-batch Lloyd k-means baseline (uses Faiss if available, else NumPy)."""
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x32.shape
    rng = np.random.RandomState(seed)
    centroids = x32[rng.permutation(n)[:k]].copy()
    if spherical:
        norms = np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
        centroids /= norms

    try:
        import faiss  # type: ignore

        use_faiss = True
    except ImportError:
        faiss = None
        use_faiss = False

    history: list[float] = []
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(niter):
        if use_faiss:
            if spherical:
                sims, lbls = faiss.knn(x32, centroids, 1, metric=faiss.METRIC_INNER_PRODUCT)
                obj = float(np.sum(2.0 - 2.0 * sims.ravel(), dtype=np.float64))
            else:
                dists, lbls = faiss.knn(x32, centroids, 1)
                obj = float(np.sum(dists.ravel(), dtype=np.float64))
            labels = lbls.ravel()
        else:
            c_norms = np.einsum("ij,ij->i", centroids, centroids)
            obj = 0.0
            for begin in range(0, n, 8192):
                end = min(begin + 8192, n)
                xb = x32[begin:end]
                dots = xb @ centroids.T
                if spherical:
                    idx = np.argmax(dots, axis=1)
                    obj += float(np.sum(2.0 - 2.0 * dots[np.arange(len(xb)), idx], dtype=np.float64))
                else:
                    x_norms = np.einsum("ij,ij->i", xb, xb)
                    sq = np.maximum(x_norms[:, None] + c_norms[None, :] - 2.0 * dots, 0.0)
                    idx = np.argmin(sq, axis=1)
                    obj += float(np.sum(sq[np.arange(len(xb)), idx], dtype=np.float64))
                labels[begin:end] = idx
        history.append(obj / max(1, n))

        counts = np.bincount(labels, minlength=k).astype(np.float32)
        sums = np.zeros((k, d), dtype=np.float32)
        np.add.at(sums, labels, x32)
        nonempty = counts > 0
        centroids[nonempty] = sums[nonempty] / counts[nonempty, None]
        if spherical:
            norms = np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
            centroids /= norms
    return centroids, labels, history
