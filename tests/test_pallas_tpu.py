"""Tests for the Pallas TPU assignment kernel (interpret mode locally, native on TPU)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from emeans_tpu.kernels import jit_assign_batch
from emeans_tpu.pallas_tpu import pallas_assign_tpu


@pytest.mark.parametrize("spherical", [False, True])
def test_pallas_assign_interpret_matches_xla(spherical):
    rng = np.random.default_rng(11)
    x = rng.standard_normal((140, 48)).astype(np.float32)
    c = rng.standard_normal((160, 48)).astype(np.float32)
    if spherical:
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        c /= np.linalg.norm(c, axis=1, keepdims=True)

    d_xla, l_xla = jit_assign_batch(
        jnp.asarray(x),
        jnp.asarray(c),
        assignment_dtype=jnp.float32,
        spherical=spherical,
    )
    d_pal, l_pal = pallas_assign_tpu(
        jnp.asarray(x),
        jnp.asarray(c),
        assignment_dtype=jnp.float32,
        spherical=spherical,
        interpret=True,
    )
    if spherical:
        d_pal = -0.5 * d_pal

    assert np.array_equal(np.asarray(l_xla), np.asarray(l_pal))
    np.testing.assert_allclose(np.asarray(d_xla), np.asarray(d_pal), atol=1e-4)


@pytest.mark.tpu
def test_native_tpu_pallas_and_multi_chip():
    devs = jax.devices()
    if devs[0].platform != "tpu":
        pytest.skip("requires Google Cloud TPU hardware")
    from emeans_tpu import Emeans, generate_synthetic_dataset

    rng = np.random.default_rng(11)
    x_q = rng.standard_normal((300, 128)).astype(np.float32)
    c_q = rng.standard_normal((260, 128)).astype(np.float32)
    d_xla, l_xla = jit_assign_batch(
        jnp.asarray(x_q), jnp.asarray(c_q), assignment_dtype=jnp.bfloat16
    )
    d_pal, l_pal = pallas_assign_tpu(
        jnp.asarray(x_q), jnp.asarray(c_q), assignment_dtype=jnp.bfloat16, interpret=False
    )
    assert np.array_equal(np.asarray(l_xla), np.asarray(l_pal))
    np.testing.assert_allclose(np.asarray(d_xla), np.asarray(d_pal), atol=1e-4)

    x = generate_synthetic_dataset("gaussian_mixture", n=8192, d=128, k=128, seed=0)
    em = Emeans(128, 128, nepochs=5, seed=0, assignment_backend="pallas")
    c, lbl = em.train(x)
    d_pred, l_pred = em.assign(x[:256])
    assert c.shape == (128, 128)
    assert lbl.shape == (8192,)
    assert d_pred.shape == (256,)
    assert l_pred.shape == (256,)
