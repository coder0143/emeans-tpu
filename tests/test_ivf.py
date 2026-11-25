"""Tests for IndexIVFFlat and IVFEmeans approximate assignment."""

import jax.numpy as jnp
import numpy as np

from emeans_tpu import Emeans, IndexIVFFlat, IVFEmeans, evaluate_mse, generate_synthetic_dataset


def test_index_ivf_flat_exact_recall_when_probing_all():
    rng = np.random.default_rng(0)
    centroids = rng.standard_normal((256, 32)).astype(np.float32)
    queries = rng.standard_normal((128, 32)).astype(np.float32)

    ivf = IndexIVFFlat.train_coarse(
        centroids, nlist=16, nprobe=16, seed=0, assignment_dtype=jnp.float32
    )
    ivf.add(centroids)
    d_ivf, l_ivf = ivf.search_1nn(jnp.asarray(queries))

    em = Emeans(32, 256, precision="fp32")
    em.centroids = jnp.asarray(centroids)
    em._assignment_dtype = jnp.float32
    em._platform = "cpu"
    d_ex, l_ex = em.assign(queries)

    assert np.array_equal(np.asarray(l_ivf), np.asarray(l_ex))
    np.testing.assert_allclose(np.asarray(d_ivf), np.asarray(d_ex), atol=1e-4)


def test_ivf_emeans_convergence():
    x = generate_synthetic_dataset("gaussian_mixture", n=2048, d=24, k=64, seed=4)
    em_ivf = IVFEmeans(24, 64, nepochs=4, nlist=16, nprobe=4, seed=4, precision="fp32")
    c_ivf, lbl = em_ivf.train(x)
    assert c_ivf.shape == (64, 24)
    assert lbl.shape == (2048,)
    assert "index_factory" in em_ivf.recipe

    em_exact = Emeans(24, 64, nepochs=4, seed=4, precision="fp32")
    c_ex, _ = em_exact.train(x)
    mse_ivf = evaluate_mse(x, np.asarray(c_ivf))
    mse_ex = evaluate_mse(x, np.asarray(c_ex))
    assert mse_ivf <= mse_ex * 1.15
