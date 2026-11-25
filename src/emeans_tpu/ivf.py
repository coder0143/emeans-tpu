"""JAX-native IVF-Flat approximate nearest-centroid index for TPU, GPU, and CPU.

Implements the coarse-bucketed big-batch ANNS assignment described in Section 3.4
and Appendix M.2 of Bessa et al. (2026) for scaling to millions of clusters.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .kernels import prepare_centroids_for_assignment, tiled_assign


@partial(jax.jit, static_argnames=("nlist", "assignment_dtype", "centroid_chunk_size"))
def _assign_to_coarse(
    x: jax.Array,
    coarse_rep: jax.Array,
    coarse_norm: jax.Array,
    *,
    nlist: int,
    assignment_dtype: jnp.dtype,
    centroid_chunk_size: int = 4096,
) -> jax.Array:
    _, labels = tiled_assign(
        x,
        coarse_rep,
        coarse_norm,
        assignment_dtype=assignment_dtype,
        spherical=False,
        centroid_chunk_size=centroid_chunk_size,
        assignment_chunk_size=8192,
    )
    return labels


@partial(jax.jit, static_argnames=("nprobe", "assignment_dtype"))
def _route_topk(
    x: jax.Array,
    coarse_rep: jax.Array,
    routing_norms: jax.Array,
    *,
    nprobe: int,
    assignment_dtype: jnp.dtype,
) -> jax.Array:
    x_rep = x.astype(assignment_dtype)
    dots = jax.lax.dot_general(
        x_rep,
        coarse_rep,
        dimension_numbers=(((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    scores = routing_norms[None, :] - 2.0 * dots
    _, topk_idx = jax.lax.top_k(-scores, nprobe)
    return topk_idx.astype(jnp.int32)


def _next_pow2_bucket(n: int, min_size: int = 32) -> int:
    if n <= min_size:
        return min_size
    return 1 << (n - 1).bit_length()


@partial(jax.jit, static_argnames=("assignment_dtype",))
def _bucket_assign_padded(
    xq: jax.Array,
    cb: jax.Array,
    nb: jax.Array,
    *,
    assignment_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    return tiled_assign(
        xq,
        cb,
        nb,
        assignment_dtype=assignment_dtype,
        spherical=False,
        centroid_chunk_size=4096,
        assignment_chunk_size=xq.shape[0],
    )


class IndexIVFFlat:
    """JAX/XLA IVF-Flat index for approximate 1-NN centroid assignment.

    Partitions centroids into ``nlist`` inverted lists defined by coarse
    meta-centroids, and probes only the ``nprobe`` closest non-empty buckets
    for each query batch.
    """

    def __init__(
        self,
        coarse_centroids: jax.Array | np.ndarray,
        *,
        nprobe: int = 4,
        assignment_dtype: jnp.dtype = jnp.bfloat16,
        query_chunk: int = 2048,
        bucket_chunk: int = 256,
    ):
        coarse = jnp.asarray(coarse_centroids, dtype=jnp.float32)
        if coarse.ndim != 2 or coarse.shape[0] == 0:
            raise ValueError("coarse_centroids must be a non-empty 2D array")
        self.nlist, self.d = int(coarse.shape[0]), int(coarse.shape[1])
        self.nprobe = int(nprobe)
        if not (1 <= self.nprobe <= self.nlist):
            raise ValueError(f"require 1 <= nprobe <= nlist ({self.nlist}), got {self.nprobe}")
        self.assignment_dtype = jnp.dtype(assignment_dtype)
        self.query_chunk = int(query_chunk)
        self.bucket_chunk = int(bucket_chunk)

        self.coarse_centroids = coarse
        self.coarse_rep, self.coarse_norms = prepare_centroids_for_assignment(
            coarse, self.assignment_dtype, spherical=False
        )
        self._routing_nonempty: jax.Array | None = None
        self._routing_norms: jax.Array | None = None

        self.order: np.ndarray | None = None
        self.xb_lims: np.ndarray | None = None
        self.list_sizes: jax.Array | None = None
        self.vectors_rep: jax.Array | None = None
        self.vectors_norm: jax.Array | None = None

    @classmethod
    def train_coarse(
        cls,
        sample: jax.Array | np.ndarray,
        nlist: int,
        *,
        niter: int = 10,
        nprobe: int = 4,
        seed: int = 1234,
        assignment_dtype: jnp.dtype = jnp.bfloat16,
    ) -> IndexIVFFlat:
        """Train ``nlist`` coarse meta-centroids using mini Lloyd iterations."""
        data = jnp.asarray(sample, dtype=jnp.float32)
        n = int(data.shape[0])
        if n < nlist:
            raise ValueError(f"need at least nlist={nlist} sample vectors, got {n}")
        rng = np.random.RandomState(seed)
        init_idx = rng.permutation(n)[:nlist]
        coarse = data[init_idx]
        for _ in range(niter):
            c_rep, c_norm = prepare_centroids_for_assignment(
                coarse, assignment_dtype, spherical=False
            )
            labels = _assign_to_coarse(
                data,
                c_rep,
                c_norm,
                nlist=nlist,
                assignment_dtype=assignment_dtype,
            )
            counts = jax.ops.segment_sum(
                jnp.ones((n,), dtype=jnp.float32), labels, num_segments=nlist
            )
            sums = jax.ops.segment_sum(data, labels, num_segments=nlist)
            coarse = jnp.where(
                (counts > 0.0)[:, None],
                sums / jnp.maximum(counts, 1.0)[:, None],
                coarse,
            )
        return cls(coarse, nprobe=nprobe, assignment_dtype=assignment_dtype)

    def set_routing_nonempty(self, nonempty: jax.Array | np.ndarray) -> None:
        """Restrict coarse routing to buckets flagged True in ``nonempty``."""
        mask = jnp.asarray(nonempty, dtype=jnp.bool_)
        if mask.shape != (self.nlist,):
            raise ValueError(f"nonempty must have shape ({self.nlist},)")
        self._routing_nonempty = mask
        self._routing_norms = jnp.where(mask, self.coarse_norms, jnp.inf)

    def add(self, centroids_fp32: jax.Array) -> None:
        """Index ``centroids_fp32`` into the ``nlist`` coarse inverted lists."""
        c_fp32 = jnp.asarray(centroids_fp32, dtype=jnp.float32)
        list_nos = _assign_to_coarse(
            c_fp32,
            self.coarse_rep,
            self.coarse_norms,
            nlist=self.nlist,
            assignment_dtype=self.assignment_dtype,
        )
        list_nos_np = np.asarray(list_nos, dtype=np.int64)
        order_np = np.argsort(list_nos_np, kind="stable").astype(np.int32)
        counts_np = np.bincount(list_nos_np, minlength=self.nlist).astype(np.int64)
        lims_np = np.zeros(self.nlist + 1, dtype=np.int64)
        np.cumsum(counts_np, out=lims_np[1:])

        self.order = order_np
        self.xb_lims = lims_np
        self.list_sizes = jnp.asarray(counts_np, dtype=jnp.int32)
        self.set_routing_nonempty(counts_np > 0)

        ordered = c_fp32[jnp.asarray(order_np)]
        self.vectors_rep, self.vectors_norm = prepare_centroids_for_assignment(
            ordered, self.assignment_dtype, spherical=False
        )

    def route(self, x: jax.Array) -> jax.Array:
        """Return ``(len(x), nprobe)`` nearest non-empty coarse bucket IDs."""
        if self._routing_norms is None:
            raise RuntimeError("call add() or set_routing_nonempty() before route()")
        nq = int(x.shape[0])
        if nq <= self.query_chunk:
            return _route_topk(
                x,
                self.coarse_rep,
                self._routing_norms,
                nprobe=self.nprobe,
                assignment_dtype=self.assignment_dtype,
            )
        parts = []
        for begin in range(0, nq, self.query_chunk):
            end = min(begin + self.query_chunk, nq)
            parts.append(
                _route_topk(
                    x[begin:end],
                    self.coarse_rep,
                    self._routing_norms,
                    nprobe=self.nprobe,
                    assignment_dtype=self.assignment_dtype,
                )
            )
        return jnp.concatenate(parts, axis=0)

    def search_1nn(
        self,
        x: jax.Array,
        coarse_idx: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Search approximate 1-NN centroid for each row in ``x``.

        Returns ``(distances, labels)`` in FP32 and INT32 respectively.
        Note: returned distances are squared L2 distances ``||x - c||^2``.
        """
        if self.vectors_rep is None or self.xb_lims is None or self.order is None:
            raise RuntimeError("call add() before search_1nn()")
        x_f32 = jnp.asarray(x, dtype=jnp.float32)
        nq = int(x_f32.shape[0])
        if nq == 0:
            return jnp.empty((0,), dtype=jnp.float32), jnp.empty((0,), dtype=jnp.int32)

        idx = self.route(x_f32) if coarse_idx is None else jnp.asarray(coarse_idx, dtype=jnp.int32)
        idx_np = np.asarray(idx, dtype=np.int64)
        flat_lists = idx_np.ravel()
        q_row_ids = np.repeat(np.arange(nq, dtype=np.int32), self.nprobe)

        q_order = np.argsort(flat_lists, kind="stable")
        sorted_lists = flat_lists[q_order]
        sorted_qrows = q_row_ids[q_order]
        q_counts = np.bincount(sorted_lists, minlength=self.nlist)
        q_lims = np.zeros(self.nlist + 1, dtype=np.int64)
        np.cumsum(q_counts, out=q_lims[1:])

        x_rep = x_f32.astype(self.assignment_dtype)
        x_norm_np = np.asarray(
            jnp.sum(x_rep.astype(jnp.float32) ** 2, axis=1), dtype=np.float32
        )

        best_score = np.full((nq,), np.inf, dtype=np.float32)
        best_label = np.full((nq,), -1, dtype=np.int32)

        nb_all = self.xb_lims[1:] - self.xb_lims[:-1]
        active_lists = np.nonzero((nb_all > 0) & (q_counts > 0))[0]

        # Process active lists in similarly sized padded batches for clean XLA reuse.
        # Group into chunks bounded by self.bucket_chunk lists.
        for g_start in range(0, len(active_lists), self.bucket_chunk):
            group = active_lists[g_start : g_start + self.bucket_chunk]
            # Further group into sub-batches where max_q * max_b stays bounded.
            for list_id in group:
                qs, qe = int(q_lims[list_id]), int(q_lims[list_id + 1])
                bs, be = int(self.xb_lims[list_id]), int(self.xb_lims[list_id + 1])
                q_rows = sorted_qrows[qs:qe]
                for qb in range(0, len(q_rows), self.query_chunk):
                    sub_q = q_rows[qb : qb + self.query_chunk]
                    xq = x_rep[jnp.asarray(sub_q)]
                    cb = self.vectors_rep[bs:be]
                    nb = self.vectors_norm[bs:be]
                    q_len, c_len = int(xq.shape[0]), int(cb.shape[0])
                    q_cap = _next_pow2_bucket(q_len)
                    c_cap = _next_pow2_bucket(c_len)
                    if q_cap != q_len:
                        xq = jnp.pad(xq, ((0, q_cap - q_len), (0, 0)))
                    if c_cap != c_len:
                        cb = jnp.pad(cb, ((0, c_cap - c_len), (0, 0)))
                        nb = jnp.pad(nb, ((0, c_cap - c_len),), constant_values=jnp.inf)
                    d_sub, l_sub = _bucket_assign_padded(
                        xq, cb, nb, assignment_dtype=self.assignment_dtype
                    )
                    d_np = np.asarray(d_sub[:q_len], dtype=np.float32)
                    l_global = self.order[bs + np.asarray(l_sub[:q_len], dtype=np.int64)]
                    prev = best_score[sub_q]
                    better = (d_np < prev) | ((d_np == prev) & (l_global < best_label[sub_q]))
                    best_score[sub_q] = np.where(better, d_np, prev)
                    best_label[sub_q] = np.where(better, l_global, best_label[sub_q])

        # Any unrouted query (if all probed buckets were empty) falls back gracefully.
        best_score = np.where(np.isfinite(best_score), best_score, x_norm_np)
        return jnp.asarray(best_score, dtype=jnp.float32), jnp.asarray(best_label, dtype=jnp.int32)
