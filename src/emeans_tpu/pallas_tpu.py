"""Mosaic Pallas TPU kernel for VMEM-tiled nearest-centroid assignment.

Fuses distance matrix multiplication and argmin reduction inside TPU VMEM/MXU
without materializing the ``(B, k)`` distance matrix in HBM, targeting TPU v4,
v5e (128x128 MXU), and v6e/Trillium (256x256 MXU).

Can be tested locally on CPU/GPU via ``interpret=True`` (``pltpu.InterpretParams()``).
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
    return device_platform == "tpu" and 1 <= d <= 4096 and k >= 1


def _pallas_assign_kernel(
    x_ref,
    c_ref,
    cn_ref,
    best_dist_out_ref,
    best_idx_out_ref,
    best_dist_scratch,
    best_idx_scratch,
    *,
    num_k_blocks: int,
    bk: int,
):
    """Pallas TPU kernel iterating over centroid tiles in VMEM.

    Uses 2D ``(bm, 128)`` and ``(8, bk)`` VMEM tiles compatible with Mosaic TPU
    DMA/register constraints, and FP32 cross-lane min reduction for ``argmin``.
    """
    bm = x_ref.shape[0]
    k_tile_idx = pl.program_id(1)

    @pl.when(k_tile_idx == 0)
    def _init_scratch():
        best_dist_scratch[...] = jnp.full((bm, 128), jnp.inf, dtype=jnp.float32)
        best_idx_scratch[...] = jnp.zeros((bm, 128), dtype=jnp.int32)

    x_tile = x_ref[...]
    c_tile = c_ref[...]
    c_norm_tile = cn_ref[0:1, :]  # (1, bk)

    matmul_prec = (
        jax.lax.Precision.HIGHEST
        if x_tile.dtype == jnp.float32
        else jax.lax.Precision.DEFAULT
    )
    dots = jax.lax.dot_general(
        x_tile,
        c_tile,
        dimension_numbers=(((1,), (1,)), ((), ())),
        precision=matmul_prec,
        preferred_element_type=jnp.float32,
    )
    scores = c_norm_tile - 2.0 * dots

    tile_best_score = jnp.min(scores, axis=1, keepdims=True)
    # Mosaic TPU iota requires int32, and cross-lane min requires fp32/bf16.
    idx_grid = jnp.broadcast_to(
        jnp.arange(bk, dtype=jnp.int32).astype(jnp.float32)[None, :],
        (bm, bk),
    )
    tile_best_local = jnp.min(
        jnp.where(scores == tile_best_score, idx_grid, float(bk)),
        axis=1,
        keepdims=True,
    ).astype(jnp.int32)
    tile_best_idx = tile_best_local + k_tile_idx * bk

    bscore_128 = jnp.broadcast_to(tile_best_score, (bm, 128))
    bidx_128 = jnp.broadcast_to(tile_best_idx, (bm, 128))

    prev_score = best_dist_scratch[...]
    prev_idx = best_idx_scratch[...]
    better = bscore_128 < prev_score
    next_score = jnp.where(better, bscore_128, prev_score)
    next_idx = jnp.where(better, bidx_128, prev_idx)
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

    x_in = (
        jnp.pad(x_rep, ((0, n_pad - n), (0, d_pad - d)))
        if (n_pad != n or d_pad != d)
        else x_rep
    )
    c_in = (
        jnp.pad(c_rep, ((0, k_pad - k), (0, d_pad - d)))
        if (k_pad != k or d_pad != d)
        else c_rep
    )
    c_norm_1d = (
        jnp.pad(c_norm, ((0, k_pad - k),), constant_values=jnp.inf)
        if k_pad != k
        else c_norm
    )
    c_norm_2d = jnp.broadcast_to(c_norm_1d[None, :], (8, k_pad))

    num_q_blocks = n_pad // bm
    num_k_blocks = k_pad // bk
    interpret_param = pltpu.InterpretParams() if interpret else False

    best_score_2d, best_idx_2d = pl.pallas_call(
        partial(_pallas_assign_kernel, num_k_blocks=num_k_blocks, bk=bk),
        out_shape=(
            jax.ShapeDtypeStruct((n_pad, 128), jnp.float32),
            jax.ShapeDtypeStruct((n_pad, 128), jnp.int32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(num_q_blocks, num_k_blocks),
            in_specs=[
                pl.BlockSpec((bm, d_pad), lambda i, j: (i, 0)),
                pl.BlockSpec((bk, d_pad), lambda i, j: (j, 0)),
                pl.BlockSpec((8, bk), lambda i, j: (0, j)),
            ],
            out_specs=[
                pl.BlockSpec((bm, 128), lambda i, j: (i, 0)),
                pl.BlockSpec((bm, 128), lambda i, j: (i, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((bm, 128), jnp.float32),
                pltpu.VMEM((bm, 128), jnp.int32),
            ],
        ),
        interpret=interpret_param,
    )(x_in, c_in, c_norm_2d)

    best_score = best_score_2d[:n, 0]
    best_idx = best_idx_2d[:n, 0]
    if spherical:
        return best_score, best_idx
    x_f32 = x_rep.astype(jnp.float32)
    x_norm = jnp.sum(x_f32 * x_f32, axis=1, dtype=jnp.float32)
    return jnp.maximum(best_score + x_norm, 0.0), best_idx
