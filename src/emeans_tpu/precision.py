"""Precision management, quantization codecs, spherical normalization, and split separation.

Implements reduced-precision distance search (BF16, FP16, INT8) while preserving
FP32 accumulation for centroid EMA state (Section 4.3, Appendix J.1 & J.2).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

_ENCODE_CHUNK_ELEMENTS = 8 * 1024 * 1024
_INT8_TARGET_PEAK = 112.0


def normalize_rows_jax(x: jax.Array) -> jax.Array:
    """Zero-preserving, overflow-safe L2 normalization along axis=1 (spherical mode)."""
    x32 = x.astype(jnp.float32)
    maximum = jnp.max(jnp.abs(x32), axis=1, keepdims=True)
    scaled = jnp.where(maximum > 0.0, x32 / jnp.where(maximum > 0.0, maximum, 1.0), 0.0)
    norm = jnp.sqrt(jnp.sum(scaled * scaled, axis=1, keepdims=True))
    return jnp.where(norm > 0.0, scaled / jnp.where(norm > 0.0, norm, 1.0), 0.0)


def normalize_rows_numpy(x: np.ndarray) -> np.ndarray:
    """Bounded, zero-preserving L2 row normalization for NumPy arrays."""
    out = np.empty_like(x, dtype=np.float32)
    itemsize = max(4, x.itemsize)
    rows = max(1, (1 << 25) // (max(1, x.shape[1]) * itemsize))
    for begin in range(0, len(x), rows):
        values = np.asarray(x[begin : begin + rows], dtype=np.float32)
        maximum = np.max(np.abs(values), axis=1, keepdims=True)
        work = np.divide(values, np.where(maximum > 0, maximum, 1.0))
        norm = np.sqrt(np.einsum("ij,ij->i", work, work))[:, None]
        np.divide(work, np.where(norm > 0, norm, 1.0), out=out[begin : begin + rows])
    return out


def resolve_assignment_dtype(
    precision: str,
    input_dtype: jnp.dtype | np.dtype,
    platform: str,
    d: int,
) -> jnp.dtype:
    """Resolve the dtype used for nearest-centroid distance search.

    Matches the paper's recommendations:
    - On TPU and CUDA GPUs, FP32 inputs default to BF16 for distance search when d > 3
      (TPU MXUs and modern GPUs execute BF16 matmuls with FP32 accumulation at peak speed).
    - For d <= 3 or on CPU, FP32 is kept by default to avoid low-dimension rounding issues.
    - Explicit ``'fp32'``, ``'bf16'``, ``'fp16'``, or ``'int8'`` overrides ``'auto'``.
    """
    dt = jnp.dtype(input_dtype)
    p = precision.lower()
    if p == "auto":
        if dt == jnp.dtype(jnp.bfloat16):
            return jnp.dtype(jnp.bfloat16)
        if dt == jnp.dtype(jnp.float16):
            return jnp.dtype(jnp.float16)
        if dt in (jnp.dtype(jnp.int8), jnp.dtype(jnp.uint8)):
            return jnp.dtype(jnp.int8)
        # Input is FP32 (or FP64 cast to FP32).
        if platform in ("tpu", "gpu", "cuda") and d > 3:
            return jnp.dtype(jnp.bfloat16)
        return jnp.dtype(jnp.float32)
    mapping = {
        "fp32": jnp.dtype(jnp.float32),
        "float32": jnp.dtype(jnp.float32),
        "bf16": jnp.dtype(jnp.bfloat16),
        "bfloat16": jnp.dtype(jnp.bfloat16),
        "fp16": jnp.dtype(jnp.float16),
        "float16": jnp.dtype(jnp.float16),
        "int8": jnp.dtype(jnp.int8),
    }
    if p not in mapping:
        raise ValueError(
            f"unsupported precision {precision!r}; expected 'auto', 'fp32', 'bf16', 'fp16', or 'int8'"
        )
    resolved = mapping[p]
    if platform == "tpu" and resolved == jnp.dtype(jnp.float16):
        # TPU MXUs natively accelerate BF16 and INT8, not FP16.
        return jnp.dtype(jnp.bfloat16)
    return resolved


def separate_splits_jax(
    donor: jax.Array,
    child: jax.Array,
    assignment_dtype: jnp.dtype,
) -> jax.Array:
    """Ensure split child centroids differ from donors in ``assignment_dtype`` (coord 0).

    Mirrors ``torch_backend._separate_splits`` with static shapes and zero host syncs.
    """
    dtype = jnp.dtype(assignment_dtype)
    if dtype == jnp.int8:
        donor_q = jnp.round(donor).clip(-128, 127).astype(jnp.int16)
        child_q = jnp.round(child).clip(-128, 127).astype(jnp.int16)
        collapsed = jnp.all(donor_q == child_q, axis=1)
        v = child_q[:, 0]
        neighbor = jnp.where(v < 127, v + 1, v - 1).astype(jnp.float32)
        new_c0 = jnp.where(collapsed, neighbor, child[:, 0])
        return child.at[:, 0].set(new_c0)

    donor_q = donor.astype(dtype)
    child_q = child.astype(dtype)
    collapsed = jnp.all(donor_q == child_q, axis=1)
    val = child_q[:, 0]
    inf_pos = jnp.full_like(val, jnp.inf)
    inf_neg = jnp.full_like(val, -jnp.inf)
    neighbor = jnp.nextafter(val, inf_pos)
    inward = jnp.nextafter(val, inf_neg)
    neighbor = jnp.where(jnp.isfinite(neighbor), neighbor, inward).astype(jnp.float32)
    new_c0 = jnp.where(collapsed, neighbor, child[:, 0])
    return child.at[:, 0].set(new_c0)


class CastQuantizer:
    """Stateless or centered FP16/BF16 cast quantizer for JAX arrays."""

    def __init__(self, d: int, dtype: str | jnp.dtype = "bf16", *, center: bool = False):
        self.d = int(d)
        if self.d < 1:
            raise ValueError("d must be positive")
        if isinstance(dtype, str):
            dtype_map = {"bf16": jnp.bfloat16, "bfloat16": jnp.bfloat16, "fp16": jnp.float16, "float16": jnp.float16}
            if dtype.lower() not in dtype_map:
                raise ValueError("dtype must be bf16 or fp16")
            self.dtype = dtype_map[dtype.lower()]
        else:
            self.dtype = jnp.dtype(dtype)
            if self.dtype not in (jnp.bfloat16, jnp.float16):
                raise ValueError("dtype must be bfloat16 or float16")
        self.center = bool(center)
        self.shift: np.ndarray | None = None
        self.is_trained: bool = not self.center

    def train(self, sample: np.ndarray | jax.Array | None = None) -> CastQuantizer:
        """Fit per-coordinate FP32 center when ``center=True``."""
        if not self.center:
            return self
        if sample is None or len(sample) == 0:
            raise ValueError("sample must not be empty when center=True")
        arr = np.asarray(sample, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.d:
            raise ValueError(f"sample must have shape (n, {self.d})")
        self.shift = arr.mean(axis=0).astype(np.float32)
        self.is_trained = True
        return self

    def compute_codes(self, x: np.ndarray | jax.Array) -> jax.Array:
        """Encode rows into ``self.dtype``."""
        if self.center and not self.is_trained:
            raise RuntimeError("centered CastQuantizer must be trained first")
        arr = jnp.asarray(x, dtype=jnp.float32)
        if self.center:
            arr = arr - jnp.asarray(self.shift, dtype=jnp.float32)
        return arr.astype(self.dtype)

    def decode(self, codes: np.ndarray | jax.Array) -> jax.Array:
        """Decode ``self.dtype`` codes back to FP32 coordinates."""
        if self.center and not self.is_trained:
            raise RuntimeError("centered CastQuantizer must be trained first")
        arr = jnp.asarray(codes, dtype=jnp.float32)
        if self.center:
            arr = arr + jnp.asarray(self.shift, dtype=jnp.float32)
        return arr

    def validate(self, x: np.ndarray | jax.Array) -> None:
        """Check finiteness and range representability."""
        arr = np.asarray(x, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("x must be finite")
        fmax = float(jnp.finfo(self.dtype).max)
        if self.center and self.shift is not None:
            arr = arr - self.shift
        if np.abs(arr).max() > fmax:
            raise ValueError(f"x exceeds representable range for {self.dtype} (max={fmax})")


class Int8Quantizer:
    """Affine per-coordinate shift + global power-of-two scale INT8 quantizer.

    Preserves Euclidean geometry before rounding using one global power-of-two scale
    (Appendix J.1 & ``quantizer_int8.py``).
    """

    def __init__(self, d: int):
        self.d = int(d)
        if self.d < 1:
            raise ValueError("d must be positive")
        self.dtype = jnp.int8
        self.is_trained: bool = False
        self.shift: np.ndarray | None = None
        self.scale: float | None = None
        self.bias: np.ndarray | None = None
        self.exponent: int | None = None

    def train(self, sample: np.ndarray | jax.Array) -> Int8Quantizer:
        """Fit per-coordinate shift and global power-of-two scale on a finite sample."""
        arr = np.asarray(sample, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.d or len(arr) == 0:
            raise ValueError(f"sample must be a non-empty (n, {self.d}) array")
        if not np.isfinite(arr).all():
            raise ValueError("sample must be finite")
        shift = arr.mean(axis=0, dtype=np.float64).astype(np.float32)
        peak = float(np.abs(arr - shift).max())
        exponent = 0 if peak == 0.0 else math.floor(math.log2(_INT8_TARGET_PEAK / peak))
        if exponent > 127:
            raise ValueError("quantizer scale exceeds FP32 range")
        scale = float(2.0**exponent)
        bias = -(shift * scale)
        if not np.isfinite(bias).all():
            raise ValueError("quantizer bias must be finite")
        self.shift = shift
        self.scale = scale
        self.bias = bias
        self.exponent = exponent
        self.is_trained = True
        return self

    def compute_codes(self, x: np.ndarray | jax.Array) -> jax.Array:
        """Quantize floating rows to signed INT8 codes."""
        if not self.is_trained:
            raise RuntimeError("Int8Quantizer must be trained before compute_codes")
        arr = jnp.asarray(x, dtype=jnp.float32)
        scaled = arr * self.scale + jnp.asarray(self.bias, dtype=jnp.float32)
        return jnp.clip(jnp.round(scaled), -128.0, 127.0).astype(jnp.int8)

    def decode(self, codes: np.ndarray | jax.Array) -> jax.Array:
        """Decode INT8 codes (or FP32 scaled coordinates) back to source units."""
        if not self.is_trained:
            raise RuntimeError("Int8Quantizer must be trained before decode")
        arr = jnp.asarray(codes, dtype=jnp.float32)
        return arr * (2.0 ** (-self.exponent)) + jnp.asarray(self.shift, dtype=jnp.float32)

    def validate(self, x: np.ndarray | jax.Array) -> None:
        """Check finiteness under transform."""
        arr = np.asarray(x, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("x must be finite")
