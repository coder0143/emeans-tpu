"""Core functional and convergence tests for Emeans and NumpyEmeans."""

import jax
import numpy as np
import pytest

from emeans_tpu import (
    CastQuantizer,
    Emeans,
    Int8Quantizer,
    NumpyEmeans,
    evaluate_mse,
    generate_synthetic_dataset,
    lloyd_kmeans_reference,
)


def test_emeans_beats_or_matches_lloyd_on_gaussian_mixture():
    x = generate_synthetic_dataset("gaussian_mixture", n=4096, d=32, k=32, seed=42)
    em = Emeans(32, 32, nepochs=5, seed=7, precision="fp32")
    centroids, labels = em.train(x)
    assert centroids.shape == (32, 32)
    assert labels.shape == (4096,)
    assert np.all((labels >= 0) & (labels < 32))

    mse_em = evaluate_mse(x, np.asarray(centroids))
    c_lloyd, _, _ = lloyd_kmeans_reference(x, 32, niter=10, seed=7)
    mse_lloyd = evaluate_mse(x, c_lloyd)
    assert mse_em <= mse_lloyd * 1.05


def test_emeans_precision_modes_and_quantizers():
    x = generate_synthetic_dataset("isotropic_gaussian", n=1024, d=32, seed=3)
    for prec in ("auto", "fp32", "bf16"):
        em = Emeans(32, 16, nepochs=3, seed=11, precision=prec)
        c, lbl = em.train(x)
        assert c.shape == (16, 32)
        assert lbl.shape == (1024,)
        d_q, l_q = em.assign(x[:128])
        assert d_q.shape == (128,)
        assert l_q.shape == (128,)

    # Centered BF16 CastQuantizer
    x_shifted = x + 500.0
    cq = CastQuantizer(32, "bf16", center=True).train(x_shifted)
    em_cq = Emeans(32, 16, nepochs=3, seed=11, quantizer=cq)
    c_cq, _ = em_cq.train(x_shifted)
    assert float(np.mean(c_cq)) > 400.0

    # Int8Quantizer
    iq = Int8Quantizer(32).train(x)
    codes = iq.compute_codes(x)
    em_iq = Emeans(32, 16, nepochs=3, seed=11, quantizer=iq)
    c_iq, _ = em_iq.train(codes)
    mse_iq = evaluate_mse(x, np.asarray(c_iq))
    assert np.isfinite(mse_iq) and mse_iq < 40.0


def test_spherical_emeans_and_unit_norms():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((1024, 24)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)

    em = Emeans(24, 16, nepochs=4, spherical=True, seed=5, precision="fp32")
    centroids, labels = em.train(x)
    norms = np.linalg.norm(np.asarray(centroids), axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    sims, pred = em.assign(x[:64])
    assert np.all(np.asarray(sims) <= 1.0 + 1e-5)
    assert np.all((np.asarray(pred) >= 0) & (np.asarray(pred) < 16))

    # NumpyEmeans spherical parity
    nem = NumpyEmeans(24, 16, nepochs=4, spherical=True, seed=5)
    nc, _ = nem.train(x)
    np.testing.assert_allclose(np.asarray(centroids), nc, atol=1e-4)


def test_slow_ema_and_finalization_modes():
    x = generate_synthetic_dataset("isotropic_gaussian", n=1500, d=24, seed=9)
    x_test = generate_synthetic_dataset("isotropic_gaussian", n=500, d=24, seed=10)

    em = Emeans(
        24,
        32,
        nepochs=3,
        seed=9,
        finalization="last_epoch_mean",
        track_slow_ema=True,
        slow_ema_alpha_factor=0.25,
    )
    c_train, _ = em.train(x)
    assert em.slow_ema_centroids is not None
    assert em.last_epoch_centroids is not None
    assert not np.allclose(np.asarray(c_train), np.asarray(em.slow_ema_centroids))

    em_slow = Emeans(
        24,
        32,
        nepochs=3,
        seed=9,
        finalization="slow_ema",
        slow_ema_halflife=10.0,
    )
    c_slow, _ = em_slow.train(x)
    assert np.isfinite(evaluate_mse(x_test, np.asarray(c_slow)))

    em_none = Emeans(24, 32, nepochs=3, seed=9, finalization="none")
    c_none, _ = em_none.train(x)
    assert c_none.shape == (32, 24)


def test_fractional_epochs_max_points_and_edge_cases():
    x = generate_synthetic_dataset("uniform_cube", n=600, d=12, seed=12)

    # Fractional nepochs < 1 and > 1
    em_sub = Emeans(12, 8, nepochs=0.5, seed=12)
    c_sub, lbl_sub = em_sub.train(x)
    assert c_sub.shape == (8, 12)
    assert np.sum(lbl_sub >= 0) == 300
    assert np.sum(lbl_sub == -1) == 300

    em_frac = Emeans(12, 8, nepochs=2.5, seed=12)
    c_frac, lbl_frac = em_frac.train(x)
    assert c_frac.shape == (8, 12)
    assert np.all(lbl_frac >= 0)

    # max_points_per_centroid
    em_cap = Emeans(12, 8, nepochs=3, max_points_per_centroid=25, seed=12)
    _, lbl_cap = em_cap.train(x)
    assert np.sum(lbl_cap >= 0) == 200
    assert np.sum(lbl_cap == -1) == 400

    # n == k exact edge case (with revival disabled so exact points stay put)
    x_exact = x[:8]
    em_eq = Emeans(12, 8, nepochs=2, seed=12, precision="fp32", unused_threshold=0)
    c_eq, _ = em_eq.train(x_exact)
    np.testing.assert_allclose(np.asarray(c_eq), x_exact, atol=1e-5)

    # d == 2 turns revival off by default
    x2 = generate_synthetic_dataset("isotropic_gaussian", n=500, d=2, seed=12)
    em_2d = Emeans(2, 16, nepochs=3, seed=12)
    em_2d.train(x2)
    assert em_2d.recipe["batch_law"] == "quality"
    assert em_2d.recipe["unused_threshold"] == 0.0
    assert em_2d.n_splits == 0


def test_dead_cluster_revival_triggers():
    # Force many dead clusters via duplicated initial centroids and small dataset.
    rng = np.random.default_rng(7)
    x = rng.standard_normal((512, 16)).astype(np.float32)
    init = np.repeat(x[:1], 16, axis=0)
    # Perturb slightly only 1 cluster far away so 15 start dead or tied.
    init[1:] += 1000.0
    em = Emeans(16, 16, nepochs=5, batch_size=32, seed=7, precision="fp32")
    centroids, _ = em.train(x, init_centroids=init)
    assert em.n_splits > 0
    assert np.all(np.linalg.norm(np.asarray(centroids), axis=1) < 50.0)


def test_sklearn_api_and_torch_tensor_input():
    torch = pytest.importorskip("torch")
    x_np = generate_synthetic_dataset("isotropic_gaussian", n=300, d=16, seed=1)
    x_t = torch.from_numpy(x_np)
    em = Emeans(16, 8, nepochs=2, seed=1)
    lbl = em.fit_predict(x_t)
    assert lbl.shape == (300,)
    pred = em.predict(x_t[:20])
    assert pred.shape == (20,)
    sc = em.score(x_t[:20])
    assert sc < 0.0


def test_tiled_centroid_chunking_matches_untiled():
    x = generate_synthetic_dataset("isotropic_gaussian", n=400, d=20, seed=4)
    em1 = Emeans(20, 64, nepochs=3, seed=4, precision="fp32", centroid_chunk_size=1024, assignment_chunk_size=1024)
    em2 = Emeans(20, 64, nepochs=3, seed=4, precision="fp32", centroid_chunk_size=16, assignment_chunk_size=64)
    c1, _ = em1.train(x)
    c2, _ = em2.train(x)
    np.testing.assert_allclose(np.asarray(c1), np.asarray(c2), atol=1e-5)


@pytest.mark.gpu
def test_cuda_gpu_execution_if_available():
    gpus = [d for d in jax.devices() if d.platform == "gpu"]
    if not gpus:
        pytest.skip("no CUDA GPU device detected in JAX")
    x = generate_synthetic_dataset("gaussian_mixture", n=1024, d=32, k=16, seed=8)
    em = Emeans(32, 16, nepochs=3, seed=8, precision="auto")
    c, lbl = em.train(x)
    assert em.recipe["precision"] == "bfloat16"
    assert c.shape == (16, 32)
    assert lbl.shape == (1024,)
