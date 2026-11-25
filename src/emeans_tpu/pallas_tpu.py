"""Optional Mosaic Pallas TPU kernel for VMEM-tiled nearest-centroid assignment.

Fuses distance matrix multiplication and argmin reduction inside TPU VMEM/MXU
without materializing the ``(B, k)`` distance matrix in HBM, targeting TPU v5e
(128x128 MXU) and TPU v6e/Trillium (256x256 MXU).

Can be tested locally on CPU via ``interpret=True`` (``pltpu.InterpretParams()``).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .kernels import prepare_centroids_for_assignment


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def is_pallas_tpu_supported(device_platform: str, d: int, k: int) -> bool:
    """Check whether Pallas TPU assignment can run natively on the active platform."""
    return device_platform == "tpu" and d >= 1 and k >= 1


def _pallas_assign_kernel(
    x_ref,
    c_ref,
    c_norm_ref,
    best_dist_out_ref,
    best_idx_out_ref,
    best_dist_scratch,
    best_idx_scratch,
    *,
    num_k_blocks: int,
    bk: int,
):
    """Pallas TPU kernel iterating over centroid tiles in VMEM."""
    bm = x_ref.shape[0]
    k_tile_idx = pl.program_id(1)

    @pl.when(k_tile_idx == 0)
    def _init_scratch():
        best_dist_scratch[...] = jnp.full((bm,), jnp.inf, dtype=jnp.float32)
        best_idx_scratch[...] = jnp.zeros((bm,), dtype=jnp.int32)

    x_tile = x_ref[...]
    c_tile = c_ref[...]
    c_norm_tile = c_norm_ref[...]

    # MXU BF16/FP32 matmul accumulating in FP32.
    dots = jax.lax.dot_general(
        x_tile,
        c_tile,
        dimension_numbers=(((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    scores = c_norm_tile[None, :] - 2.0 * dots
    tile_best_score = jnp.min(scores, axis=1)
    tile_best_local = jnp.argmin(scores, axis=1).astype(jnp.int32)
    tile_best_idx = tile_best_local + k_tile_idx * bk

    prev_score = best_dist_scratch[...]
    prev_idx = best_idx_scratch[...]
    better = tile_best_score < prev_score
    next_score = jnp.where(better, tile_best_score, prev_score)
    next_idx = jnp.where(better, tile_best_idx, prev_idx)
    best_dist_scratch[...] = next_score
    best_idx_scratch[...] = next_idx

    @pl.when(k_tile_idx == num_k_blocks - 1)
    def _write_outputs():
        best_dist_out_ref[...] = next_score
        best_idx_out_ref[...] = next_idx


@partial(
    jax.jit,
    static_argnames=(
        "assignment_dtype",
        "spherical",
        "bm",
        "bk",
        "interpret",
    ),
)
def pallas_assign_tpu(
    x: jax.Array,
    centroids_fp32: jax.Array,
    *,
    assignment_dtype: jnp.dtype = jnp.bfloat16,
    spherical: bool = False,
    bm: int = 128,
    bk: int = 128,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Assign rows in ``x`` to nearest centroids using a VMEM-tiled Pallas TPU kernel.

    Inputs are automatically padded along ``n``, ``k``, and ``d`` to TPU Mosaic
    tile multiples (128 along ``d``, ``bm`` along ``n``, ``bk`` along ``k``) and
    sliced back to ``(n,)`` cleanly.
    """
    n, d = x.shape
    k = centroids_fp32.shape[0]
    dtype = jnp.dtype(assignment_dtype)
    if dtype not in (jnp.bfloat16, jnp.float32):
        dtype = jnp.bfloat16

    c_rep, c_norm = prepare_centroids_for_assignment(
        centroids_fp32, dtype, spherical=spherical
    )
    x_rep = x.astype(dtype)

    d_pad = _align_up(d, 128)
    n_pad = _align_up(n, bm)
    k_pad = _align_up(k, bk)

    if n_pad != n or d_pad != d:
        x_in = jnp.pad(x_rep, ((0, n_pad - n), (0, d_pad - d)))
    else:
        x_in = x_rep

    if k_pad != k or d_pad != d:
        c_in = jnp.pad(c_rep, ((0, k_pad - k), (0, d_pad - d)))
        c_norm_in = jnp.pad(c_norm, ((0, k_pad - k),), constant_values=jnp.inf)
    else:
        c_in = c_rep
        c_norm_in = c_norm

    num_q_blocks = n_pad // bm
    num_k_blocks = k_pad // bk

    interpret_param = pltpu.InterpretParams() if interpret else False

    best_score, best_idx = pl.pallas_call(
        partial(_pallas_assign_kernel, num_k_blocks=num_k_blocks, bk=bk),
        out_shape=(
            jax.ShapeDtypeStruct((n_pad,), jnp.float32),
            jax.ShapeDtypeStruct((n_pad,), jnp.int32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(num_q_blocks, num_k_blocks),
            in_specs=[
                pl.BlockSpec((bm, d_pad), lambda i, j: (i, 0)),
                pl.BlockSpec((bk, d_pad), lambda i, j: (j, 0)),
                pl.BlockSpec((bk,), lambda i, j: (j,)),
            ],
            out_specs=[
                pl.BlockSpec((bm,), lambda i, j: (i,)),
                pl.BlockSpec((bm,), lambda i, j: (i,)),
            ],
            scratch_shapes=[
                pltpu.VMEM((bm,), jnp.float32),
                pltpu.VMEM((bm,), jnp.int32),
            ],
        ),
        interpret=interpret_param,
    )(x_in, c_in, c_norm_in)

    best_score = best_score[:n]
    best_idx = best_idx[:n]
    if spherical:
        return best_score, best_idx
    x_f32 = x_rep.astype(jnp.float32)
    x_norm = jnp.sum(x_f32 * x_f32, axis=1, dtype=jnp.float32)
    return jnp.maximum(best_score + x_norm, 0.0), best_idx
