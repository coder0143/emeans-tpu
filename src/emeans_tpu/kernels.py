"""Tiled XLA Flash-KMeans assignment, accumulation, EMA update, and revival kernels.

All kernels maintain static tensor shapes to guarantee single-compilation execution
on Google TPUs (v5e/v6e), CUDA GPUs, and CPUs without host-device synchronization.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from .precision import normalize_rows_jax, separate_splits_jax


def prepare_centroids_for_assignment(
    centroids_fp32: jax.Array,
    assignment_dtype: jnp.dtype,
    *,
    spherical: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Cast centroids to ``assignment_dtype`` and compute norms from cast operands.

    Per Appendix J.1 (Eq. 9-11), centroid squared norms MUST be computed from the
    cast centroids so that ``||c_hat||^2 - 2 x_hat^T c_hat`` remains a true shifted
    squared distance in the represented precision.
    """
    effective = normalize_rows_jax(centroids_fp32) if spherical else centroids_fp32
    dtype = jnp.dtype(assignment_dtype)
    if dtype == jnp.int8:
        c_rep = jnp.clip(jnp.round(effective), -128.0, 127.0).astype(jnp.int8)
    else:
        c_rep = effective.astype(dtype)

    if spherical:
        c_norm = jnp.zeros((centroids_fp32.shape[0],), dtype=jnp.float32)
    elif dtype == jnp.int8:
        c_i32 = c_rep.astype(jnp.int32)
        c_norm = jnp.sum(c_i32 * c_i32, axis=1, dtype=jnp.int32).astype(jnp.float32)
    else:
        c_f32 = c_rep.astype(jnp.float32)
        c_norm = jnp.sum(c_f32 * c_f32, axis=1, dtype=jnp.float32)
    return c_rep, c_norm


def _score_block(
    x_rep: jax.Array,
    c_block: jax.Array,
    c_norm_block: jax.Array,
    *,
    assignment_dtype: jnp.dtype,
) -> jax.Array:
    """Compute ``||c_hat||^2 - 2 x_hat^T c_hat`` for one query/centroid tile."""
    dtype = jnp.dtype(assignment_dtype)
    if dtype == jnp.int8:
        dots = jax.lax.dot_general(
            x_rep,
            c_block,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.int32,
        ).astype(jnp.float32)
    else:
        matmul_prec = (
            jax.lax.Precision.HIGHEST
            if dtype == jnp.float32
            else jax.lax.Precision.DEFAULT
        )
        dots = jax.lax.dot_general(
            x_rep,
            c_block,
            dimension_numbers=(((1,), (1,)), ((), ())),
            precision=matmul_prec,
            preferred_element_type=jnp.float32,
        )
    return c_norm_block[None, :] - 2.0 * dots


def tiled_assign(
    x: jax.Array,
    centroids_rep: jax.Array,
    centroid_norm: jax.Array,
    *,
    assignment_dtype: jnp.dtype,
    spherical: bool = False,
    centroid_chunk_size: int = 4096,
    assignment_chunk_size: int = 8192,
) -> tuple[jax.Array, jax.Array]:
    """Flash-KMeans style tiled nearest-centroid assignment without (B, k) materialization.

    Processes queries in tiles of ``assignment_chunk_size`` and centroids in tiles
    of ``centroid_chunk_size`` inside ``lax.fori_loop``, keeping only running
    ``(best_score, best_label)`` per query vector.

    Returns:
        ``(distances, labels)`` where ``distances`` has shape ``(n,)`` FP32
        (squared L2 distance in Euclidean mode, or ``-2 * inner_product`` in
        spherical mode to match ``TorchBackend.assign``) and ``labels`` has shape
        ``(n,)`` INT32.
    """
    n, d = x.shape
    k = centroids_rep.shape[0]
    dtype = jnp.dtype(assignment_dtype)

    if dtype == jnp.int8:
        x_rep = x if x.dtype == jnp.int8 else jnp.clip(jnp.round(x), -128.0, 127.0).astype(jnp.int8)
    else:
        x_rep = x if x.dtype == dtype else x.astype(dtype)

    c_block = min(int(centroid_chunk_size), max(1, k))
    q_block = min(int(assignment_chunk_size), max(1, n))

    # Pad centroids to a multiple of c_block with +inf norms so padded slots never win.
    c_rem = k % c_block
    c_pad = (c_block - c_rem) % c_block
    if c_pad:
        centroids_padded = jnp.pad(centroids_rep, ((0, c_pad), (0, 0)))
        norm_padded = jnp.pad(centroid_norm, ((0, c_pad),), constant_values=jnp.inf)
    else:
        centroids_padded = centroids_rep
        norm_padded = centroid_norm
    n_c_blocks = centroids_padded.shape[0] // c_block

    def assign_q_tile(xq: jax.Array) -> tuple[jax.Array, jax.Array]:
        qb = xq.shape[0]
        if n_c_blocks == 1:
            scores = _score_block(
                xq, centroids_padded, norm_padded, assignment_dtype=dtype
            )
            best_score = jnp.min(scores, axis=1)
            best_label = jnp.argmin(scores, axis=1).astype(jnp.int32)
        else:
            init_score = jnp.full((qb,), jnp.inf, dtype=jnp.float32)
            init_label = jnp.zeros((qb,), dtype=jnp.int32)

            def body(bi, state):
                cur_score, cur_label = state
                start = bi * c_block
                cb = jax.lax.dynamic_slice(centroids_padded, (start, 0), (c_block, d))
                nb = jax.lax.dynamic_slice(norm_padded, (start,), (c_block,))
                scores = _score_block(xq, cb, nb, assignment_dtype=dtype)
                b_score = jnp.min(scores, axis=1)
                b_idx = jnp.argmin(scores, axis=1).astype(jnp.int32) + start
                better = b_score < cur_score
                return (
                    jnp.where(better, b_score, cur_score),
                    jnp.where(better, b_idx, cur_label),
                )

            best_score, best_label = jax.lax.fori_loop(
                0, n_c_blocks, body, (init_score, init_label)
            )

        if spherical:
            return best_score, best_label
        if dtype == jnp.int8:
            xq_i32 = xq.astype(jnp.int32)
            x_norm = jnp.sum(xq_i32 * xq_i32, axis=1, dtype=jnp.int32).astype(jnp.float32)
        else:
            xq_f32 = xq.astype(jnp.float32)
            x_norm = jnp.sum(xq_f32 * xq_f32, axis=1, dtype=jnp.float32)
        return jnp.maximum(best_score + x_norm, 0.0), best_label

    if n <= q_block:
        return assign_q_tile(x_rep)

    q_rem = n % q_block
    q_pad = (q_block - q_rem) % q_block
    x_padded = jnp.pad(x_rep, ((0, q_pad), (0, 0))) if q_pad else x_rep
    n_q_blocks = x_padded.shape[0] // q_block

    out_dist = jnp.empty((x_padded.shape[0],), dtype=jnp.float32)
    out_lbl = jnp.empty((x_padded.shape[0],), dtype=jnp.int32)

    def q_body(qi, acc):
        d_arr, l_arr = acc
        start = qi * q_block
        xq = jax.lax.dynamic_slice(x_padded, (start, 0), (q_block, d))
        bd, bl = assign_q_tile(xq)
        d_arr = jax.lax.dynamic_update_slice(d_arr, bd, (start,))
        l_arr = jax.lax.dynamic_update_slice(l_arr, bl, (start,))
        return d_arr, l_arr

    out_dist, out_lbl = jax.lax.fori_loop(0, n_q_blocks, q_body, (out_dist, out_lbl))
    if q_pad:
        out_dist = out_dist[:n]
        out_lbl = out_lbl[:n]
    return out_dist, out_lbl


def accumulate_batch_stats(
    x_values: jax.Array,
    labels: jax.Array,
    distances: jax.Array,
    valid_mask: jax.Array,
    k: int,
    *,
    spherical: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Accumulate per-cluster sums, counts, and objective in FP32.

    ``x_values`` holds the decoded/original FP32 rows (Appendix J.2: even when
    assignment runs in reduced precision, EMA sums are accumulated in FP32).
    """
    weights = valid_mask.astype(jnp.float32)
    safe_labels = jnp.where(valid_mask, labels, 0)
    counts = jax.ops.segment_sum(
        weights, safe_labels, num_segments=k, indices_are_sorted=False
    )
    weighted_x = x_values.astype(jnp.float32) * weights[:, None]
    sums = jax.ops.segment_sum(
        weighted_x, safe_labels, num_segments=k, indices_are_sorted=False
    )
    obj_terms = distances + (2.0 if spherical else 0.0)
    objective = jnp.sum(jnp.where(valid_mask, obj_terms, 0.0), dtype=jnp.float32)
    return sums, counts, objective


def ema_update_step(
    centroids: jax.Array,
    usage: jax.Array,
    sums: jax.Array,
    counts: jax.Array,
    alpha: jax.Array | float,
    decay: jax.Array | float,
    *,
    replace_usage: jax.Array | bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Apply Algorithm 1 line 8 (Equation 2) EMA update to centroids and masses.

    Maintains algebraic equivalence to ``N_j <- gamma N_j + (1 - gamma) n_j`` and
    ``S_j <- gamma S_j + (1 - gamma) s_j`` with ``c_j = S_j / N_j``.
    """
    alpha_f = jnp.asarray(alpha, dtype=jnp.float32)
    decay_f = jnp.asarray(decay, dtype=jnp.float32)
    replace_b = jnp.asarray(replace_usage, dtype=jnp.bool_)

    touched = counts > 0.0
    safe_counts = jnp.where(touched, counts, 1.0)
    mean = jnp.where(touched[:, None], sums / safe_counts[:, None], 0.0)

    usage_decayed = jnp.where(replace_b, usage, usage * decay_f)
    retained = jnp.where(replace_b, 0.0, usage_decayed)
    mass = retained + alpha_f * counts
    weight = alpha_f * counts / jnp.where(touched, mass, 1.0)

    position = centroids + weight[:, None] * (mean - centroids)
    position = jnp.where((weight == 1.0)[:, None], mean, position)
    new_centroids = jnp.where(touched[:, None], position, centroids)
    new_usage = jnp.where(touched, mass, usage_decayed)
    return new_centroids, new_usage


def choose_splits_static(
    usage: jax.Array,
    rng_key: jax.Array,
    unused_threshold: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Choose Gumbel-top-k donor-target pairs using purely static XLA shapes.

    Returns ``(source_perm, target_perm, n_split)`` where the first ``n_split``
    entries of ``source_perm`` and ``target_perm`` are disjoint donor and dead
    cluster indices.
    """
    k = usage.shape[0]
    threshold = jnp.sum(usage, dtype=jnp.float32) * jnp.float32(unused_threshold) / jnp.float32(k)
    unused = usage < threshold
    donors = (~unused) & (usage > 0.0)
    n_unused = jnp.sum(unused, dtype=jnp.int32)
    n_donors = jnp.sum(donors, dtype=jnp.int32)
    n_split = jnp.minimum(n_unused, n_donors)

    tiny = jnp.finfo(jnp.float32).tiny
    uniform = jax.random.uniform(
        rng_key, shape=(k,), dtype=jnp.float32, minval=tiny, maxval=1.0
    )
    keys = jnp.where(
        donors,
        jnp.log(jnp.maximum(usage, tiny)) - jnp.log(-jnp.log(uniform)),
        -jnp.inf,
    )
    source_perm = jnp.argsort(-keys, stable=True).astype(jnp.int32)
    # Sort ~unused (False=0 before True=1) so dead slots come first.
    target_perm = jnp.argsort(~unused, stable=True).astype(jnp.int32)
    return source_perm, target_perm, n_split


def apply_splits_static(
    centroids: jax.Array,
    usage: jax.Array,
    source_perm: jax.Array,
    target_perm: jax.Array,
    n_split: jax.Array,
    *,
    split_epsilon: float,
    assignment_dtype: jnp.dtype,
    slow_centroids: jax.Array | None = None,
    slow_usage: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
    """Apply donor-child splitting across static permutations ``source_perm`` / ``target_perm``."""
    k, d = centroids.shape
    active = jnp.arange(k, dtype=jnp.int32) < n_split
    sign = jnp.where(jnp.arange(d, dtype=jnp.int32) % 2 == 0, 1.0, -1.0).astype(jnp.float32)
    offset = jnp.float32(split_epsilon) * sign

    def _split_pair(c_table: jax.Array, u_table: jax.Array) -> tuple[jax.Array, jax.Array]:
        donors_c = c_table[source_perm]
        donor_child = donors_c * (1.0 - offset[None, :])
        dead_child = donors_c * (1.0 + offset[None, :])
        dead_child = separate_splits_jax(donor_child, dead_child, assignment_dtype)
        half_u = u_table[source_perm] * 0.5

        c1 = c_table.at[source_perm].set(jnp.where(active[:, None], donor_child, c_table[source_perm]))
        c2 = c1.at[target_perm].set(jnp.where(active[:, None], dead_child, c1[target_perm]))
        u1 = u_table.at[source_perm].set(jnp.where(active, half_u, u_table[source_perm]))
        u2 = u1.at[target_perm].set(jnp.where(active, half_u, u1[target_perm]))
        return c2, u2

    new_c, new_u = _split_pair(centroids, usage)
    if slow_centroids is not None and slow_usage is not None:
        new_sc, new_su = _split_pair(slow_centroids, slow_usage)
    else:
        new_sc, new_su = slow_centroids, slow_usage
    return new_c, new_u, new_sc, new_su


def revive_dead_clusters(
    centroids: jax.Array,
    usage: jax.Array,
    rng_key: jax.Array,
    *,
    unused_threshold: float,
    split_epsilon: float,
    assignment_dtype: jnp.dtype,
    slow_centroids: jax.Array | None = None,
    slow_usage: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None, jax.Array]:
    """Revive dead clusters every 5 batches via Gumbel-weighted donor splitting."""
    if unused_threshold <= 0.0:
        return centroids, usage, slow_centroids, slow_usage, jnp.int32(0)

    source_perm, target_perm, n_split = choose_splits_static(
        usage, rng_key, unused_threshold
    )

    def _do_revive(operands):
        c, u, sc, su = operands
        return apply_splits_static(
            c,
            u,
            source_perm,
            target_perm,
            n_split,
            split_epsilon=split_epsilon,
            assignment_dtype=assignment_dtype,
            slow_centroids=sc,
            slow_usage=su,
        )

    new_c, new_u, new_sc, new_su = jax.lax.cond(
        n_split > 0,
        _do_revive,
        lambda op: op,
        (centroids, usage, slow_centroids, slow_usage),
    )
    return new_c, new_u, new_sc, new_su, n_split


@partial(
    jax.jit,
    static_argnames=(
        "assignment_dtype",
        "spherical",
        "centroid_chunk_size",
        "assignment_chunk_size",
    ),
)
def jit_assign_batch(
    x: jax.Array,
    centroids_fp32: jax.Array,
    *,
    assignment_dtype: jnp.dtype,
    spherical: bool = False,
    centroid_chunk_size: int = 4096,
    assignment_chunk_size: int = 8192,
) -> tuple[jax.Array, jax.Array]:
    """JIT-compiled assignment returning (distances_or_similarity, labels)."""
    c_rep, c_norm = prepare_centroids_for_assignment(
        centroids_fp32, assignment_dtype, spherical=spherical
    )
    dist, labels = tiled_assign(
        x,
        c_rep,
        c_norm,
        assignment_dtype=assignment_dtype,
        spherical=spherical,
        centroid_chunk_size=centroid_chunk_size,
        assignment_chunk_size=assignment_chunk_size,
    )
    if spherical:
        dist = -0.5 * dist
    return dist, labels


@partial(
    jax.jit,
    static_argnames=(
        "k",
        "assignment_dtype",
        "spherical",
        "centroid_chunk_size",
        "assignment_chunk_size",
        "unused_threshold",
        "split_epsilon",
        "collect_pass_sums",
        "has_slow_ema",
    ),
)
def jit_train_step(
    x_batch_assign: jax.Array,
    x_batch_fp32: jax.Array,
    valid_mask: jax.Array,
    centroids: jax.Array,
    usage: jax.Array,
    pass_counts: jax.Array,
    pass_sums: jax.Array,
    epoch_obj: jax.Array,
    n_splits_acc: jax.Array,
    alpha: jax.Array,
    decay: jax.Array,
    do_revive: jax.Array,
    rng_key: jax.Array,
    slow_centroids: jax.Array,
    slow_usage: jax.Array,
    slow_alpha: jax.Array,
    *,
    k: int,
    assignment_dtype: jnp.dtype,
    spherical: bool,
    centroid_chunk_size: int,
    assignment_chunk_size: int,
    unused_threshold: float,
    split_epsilon: float,
    collect_pass_sums: bool,
    has_slow_ema: bool,
):
    """Single compiled E-means training step (assign + accumulate + EMA + conditional revival)."""
    c_rep, c_norm = prepare_centroids_for_assignment(
        centroids, assignment_dtype, spherical=spherical
    )
    dist, labels = tiled_assign(
        x_batch_assign,
        c_rep,
        c_norm,
        assignment_dtype=assignment_dtype,
        spherical=spherical,
        centroid_chunk_size=centroid_chunk_size,
        assignment_chunk_size=assignment_chunk_size,
    )
    sums, counts, batch_obj = accumulate_batch_stats(
        x_batch_fp32, labels, dist, valid_mask, k, spherical=spherical
    )

    pass_counts = pass_counts + counts
    if collect_pass_sums:
        pass_sums = pass_sums + sums
    epoch_obj = epoch_obj + batch_obj

    replace_usage = alpha == 1.0
    centroids, usage = ema_update_step(
        centroids, usage, sums, counts, alpha, decay, replace_usage=replace_usage
    )
    if has_slow_ema:
        slow_centroids, slow_usage = ema_update_step(
            slow_centroids,
            slow_usage,
            sums,
            counts,
            slow_alpha,
            1.0 - slow_alpha,
            replace_usage=False,
        )

    def _run_revive(op):
        c, u, sc, su, key = op
        nc, nu, nsc, nsu, ns = revive_dead_clusters(
            c,
            u,
            key,
            unused_threshold=unused_threshold,
            split_epsilon=split_epsilon,
            assignment_dtype=assignment_dtype,
            slow_centroids=sc if has_slow_ema else None,
            slow_usage=su if has_slow_ema else None,
        )
        return nc, nu, (nsc if has_slow_ema else sc), (nsu if has_slow_ema else su), ns

    centroids, usage, slow_centroids, slow_usage, step_splits = jax.lax.cond(
        do_revive,
        _run_revive,
        lambda op: (*op[:4], jnp.int32(0)),
        (centroids, usage, slow_centroids, slow_usage, rng_key),
    )
    n_splits_acc = n_splits_acc + step_splits
    return (
        centroids,
        usage,
        pass_counts,
        pass_sums,
        epoch_obj,
        n_splits_acc,
        slow_centroids,
        slow_usage,
        labels,
    )


@partial(
    jax.jit,
    static_argnames=(
        "k",
        "assignment_dtype",
        "spherical",
        "centroid_chunk_size",
        "assignment_chunk_size",
        "unused_threshold",
        "split_epsilon",
        "collect_pass_sums",
        "has_slow_ema",
        "capture_labels",
    ),
)
def jit_train_epoch(
    x_data: jax.Array,
    batch_indices: jax.Array,
    batch_masks: jax.Array,
    centroids: jax.Array,
    usage: jax.Array,
    pass_counts: jax.Array,
    pass_sums: jax.Array,
    epoch_obj: jax.Array,
    n_splits_acc: jax.Array,
    alphas: jax.Array,
    decays: jax.Array,
    do_revives: jax.Array,
    rng_key: jax.Array,
    slow_centroids: jax.Array,
    slow_usage: jax.Array,
    slow_alpha: jax.Array,
    *,
    k: int,
    assignment_dtype: jnp.dtype,
    spherical: bool,
    centroid_chunk_size: int,
    assignment_chunk_size: int,
    unused_threshold: float,
    split_epsilon: float,
    collect_pass_sums: bool,
    has_slow_ema: bool,
    capture_labels: bool,
):
    """Run an entire epoch inside a single XLA ``fori_loop`` with zero host sync."""
    n_steps, b_padded = batch_indices.shape
    labels_buf = jnp.zeros(
        (n_steps, b_padded) if capture_labels else (1, 1), dtype=jnp.int32
    )

    def _body(step_i, carry):
        c, u, pc, ps, obj, ns, sc, su, key, lbl_buf = carry
        idx = batch_indices[step_i]
        mask = batch_masks[step_i]
        safe_idx = jnp.maximum(idx, 0)
        x_raw = x_data[safe_idx]
        if assignment_dtype == jnp.int8:
            x_assign = (
                x_raw
                if x_raw.dtype == jnp.int8
                else jnp.clip(jnp.round(x_raw), -128.0, 127.0).astype(jnp.int8)
            )
        else:
            x_assign = x_raw if x_raw.dtype == assignment_dtype else x_raw.astype(assignment_dtype)
        x_fp32 = x_raw.astype(jnp.float32)

        key, step_key = jax.random.split(key)
        alpha = alphas[step_i]
        decay = decays[step_i]
        do_rev = do_revives[step_i]

        c_rep, c_norm = prepare_centroids_for_assignment(
            c, assignment_dtype, spherical=spherical
        )
        dist, labels = tiled_assign(
            x_assign,
            c_rep,
            c_norm,
            assignment_dtype=assignment_dtype,
            spherical=spherical,
            centroid_chunk_size=centroid_chunk_size,
            assignment_chunk_size=assignment_chunk_size,
        )
        sums, counts, batch_obj = accumulate_batch_stats(
            x_fp32, labels, dist, mask, k, spherical=spherical
        )
        pc = pc + counts
        if collect_pass_sums:
            ps = ps + sums
        obj = obj + batch_obj

        replace_usage = alpha == 1.0
        c, u = ema_update_step(c, u, sums, counts, alpha, decay, replace_usage=replace_usage)
        if has_slow_ema:
            sc, su = ema_update_step(
                sc, su, sums, counts, slow_alpha, 1.0 - slow_alpha, replace_usage=False
            )

        def _run_revive(op):
            oc, ou, osc, osu, okey = op
            nc, nu, nsc, nsu, nsp = revive_dead_clusters(
                oc,
                ou,
                okey,
                unused_threshold=unused_threshold,
                split_epsilon=split_epsilon,
                assignment_dtype=assignment_dtype,
                slow_centroids=osc if has_slow_ema else None,
                slow_usage=osu if has_slow_ema else None,
            )
            return nc, nu, (nsc if has_slow_ema else osc), (nsu if has_slow_ema else osu), nsp

        c, u, sc, su, step_splits = jax.lax.cond(
            do_rev,
            _run_revive,
            lambda op: (*op[:4], jnp.int32(0)),
            (c, u, sc, su, step_key),
        )
        ns = ns + step_splits
        if capture_labels:
            lbl_buf = lbl_buf.at[step_i].set(labels)
        return (c, u, pc, ps, obj, ns, sc, su, key, lbl_buf)

    init_carry = (
        centroids,
        usage,
        pass_counts,
        pass_sums,
        epoch_obj,
        n_splits_acc,
        slow_centroids,
        slow_usage,
        rng_key,
        labels_buf,
    )
    c, u, pc, ps, obj, ns, sc, su, key, lbl_buf = jax.lax.fori_loop(
        0, n_steps, _body, init_carry
    )
    return c, u, pc, ps, obj, ns, sc, su, key, lbl_buf


@partial(jax.jit, static_argnames=("n", "rows", "batch_size", "b_padded"))
def build_epoch_batches_jax(
    perm_key: jax.Array,
    *,
    n: int,
    rows: int,
    batch_size: int,
    b_padded: int,
) -> tuple[jax.Array, jax.Array]:
    """Generate shuffled ``(n_steps, b_padded)`` batch indices & masks on-device."""
    order = jax.random.permutation(perm_key, n).astype(jnp.int32)
    n_steps = (rows + batch_size - 1) // batch_size
    if batch_size == b_padded:
        total = n_steps * b_padded
        pad = total - rows
        idx_flat = order[:rows]
        mask_flat = jnp.ones((rows,), dtype=jnp.bool_)
        if pad > 0:
            idx_flat = jnp.pad(idx_flat, ((0, pad),))
            mask_flat = jnp.pad(mask_flat, ((0, pad),))
        return idx_flat.reshape(n_steps, b_padded), mask_flat.reshape(n_steps, b_padded)

    # Multi-device where batch_size wasn't already a multiple of n_devs
    b_idx = jnp.zeros((n_steps, b_padded), dtype=jnp.int32)
    b_mask = jnp.zeros((n_steps, b_padded), dtype=jnp.bool_)
    full_steps = rows // batch_size
    if full_steps > 0:
        b_idx = b_idx.at[:full_steps, :batch_size].set(
            order[: full_steps * batch_size].reshape(full_steps, batch_size)
        )
        b_mask = b_mask.at[:full_steps, :batch_size].set(True)
    rem = rows - full_steps * batch_size
    if rem > 0:
        b_idx = b_idx.at[full_steps, :rem].set(order[full_steps * batch_size : rows])
        b_mask = b_mask.at[full_steps, :rem].set(True)
    return b_idx, b_mask
