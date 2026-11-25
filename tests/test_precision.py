"""Tests for reduced-precision resolution, quantizers, normalization, and split separation."""

import jax.numpy as jnp
import numpy as np
import pytest

from emeans_tpu.precision import (
    CastQuantizer,
    Int8Quantizer,
    normalize_rows_jax,
    normalize_rows_numpy,
    resolve_assignment_dtype,
    separate_splits_jax,
)


def test_resolve_assignment_dtype():
    assert resolve_assignment_dtype("auto", jnp.float32, "tpu", 64) == jnp.bfloat16
    assert resolve_assignment_dtype("auto", jnp.float32, "gpu", 64) == jnp.bfloat16
    assert resolve_assignment_dtype("auto", jnp.float32, "tpu", 3) == jnp.float32
    assert resolve_assignment_dtype("auto", jnp.float32, "cpu", 64) == jnp.float32
    assert resolve_assignment_dtype("fp32", jnp.float32, "tpu", 64) == jnp.float32
    assert resolve_assignment_dtype("fp16", jnp.float32, "tpu", 64) == jnp.bfloat16
    assert resolve_assignment_dtype("int8", jnp.float32, "tpu", 64) == jnp.int8
    with pytest.raises(ValueError):
        resolve_assignment_dtype("fp64", jnp.float32, "cpu", 16)


def test_normalize_rows_zero_preserving():
    x = np.array([[3.0, 4.0], [0.0, 0.0], [1e20, 1e20]], dtype=np.float32)
    yn = normalize_rows_numpy(x)
    yj = np.asarray(normalize_rows_jax(jnp.asarray(x)))
    np.testing.assert_allclose(yn[0], [0.6, 0.8], atol=1e-6)
    np.testing.assert_allclose(yn[1], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(yn[2]), 1.0, atol=1e-5)
    np.testing.assert_allclose(yn, yj, atol=1e-6)


def test_cast_quantizer_centered():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((256, 16)) + 1000.0).astype(np.float32)
    q = CastQuantizer(16, "bf16", center=True).train(x)
    q.validate(x)
    codes = q.compute_codes(x)
    assert codes.dtype == jnp.bfloat16
    decoded = np.asarray(q.decode(codes))
    np.testing.assert_allclose(decoded, x, atol=0.05)


def test_int8_quantizer_roundtrip():
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((512, 32)) * 2.0 + 5.0).astype(np.float32)
    q = Int8Quantizer(32).train(x)
    q.validate(x)
    codes = q.compute_codes(x)
    assert codes.dtype == jnp.int8
    decoded = np.asarray(q.decode(codes))
    mse = float(np.mean((decoded - x) ** 2))
    assert mse < 1e-2


def test_separate_splits_jax_prevents_collapse():
    donor = jnp.array([[100.0, 100.0, 100.0, 100.0]], dtype=jnp.float32)
    child = jnp.array([[100.0, 100.0, 100.0, 100.0]], dtype=jnp.float32)
    sep = separate_splits_jax(donor, child, jnp.bfloat16)
    assert not bool(jnp.all(donor.astype(jnp.bfloat16) == sep.astype(jnp.bfloat16)))
