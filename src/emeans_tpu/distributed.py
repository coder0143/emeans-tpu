"""Multi-TPU / Multi-Device SPMD execution engines using ``jax.shard_map``.

Supports:
1. Replicated centroids + data-parallel batch sharding (all-reduce sums/counts).
2. Sharded centroids + global batch all-gather + distributed winner reduction
   and static-shape chunked centroid revival across TPU chips/hosts.

Compatible with TPU v5e (e.g. v5litepod-8), TPU v6e (Trillium), multi-host pods,
multi-GPU setups, and simulated multi-CPU devices via XLA_FLAGS.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from .kernels import (
    accumulate_batch_stats,
    choose_splits_static,
    ema_update_step,
    prepare_centroids_for_assignment,
    tiled_assign,
)
from .precision import separate_splits_jax


def create_device_mesh(
    devices: Sequence[jax.Device] | None = None,
    axis_name: str = "devices",
) -> Mesh:
    """Create a 1D JAX device ``Mesh`` over all (or specified) devices."""
    devs = list(jax.devices() if devices is None else devices)
    if not devs:
        raise RuntimeError("no JAX devices available")
    return Mesh(np.array(devs), (axis_name,))


def shard_data_rows(
    x: np.ndarray | jax.Array,
    mesh: Mesh,
    axis_name: str = "devices",
) -> jax.Array:
    """Place a 2D array sharded along axis 0 across ``mesh``."""
    sharding = NamedSharding(mesh, P(axis_name, None))
    return jax.device_put(x, sharding)


def replicate_array(
    x: np.ndarray | jax.Array,
    mesh: Mesh,
) -> jax.Array:
    """Replicate an array across all devices in ``mesh``."""
    sharding = NamedSharding(mesh, P())
    return jax.device_put(x, sharding)


def _sharded_revive_dead_clusters(
    centroids_shard: jax.Array,
    usage_shard: jax.Array,
    slow_centroids_shard: jax.Array,
    slow_usage_shard: jax.Array,
    rng_key: jax.Array,
    *,
    axis_name: str,
    global_k: int,
    k_local: int,
    unused_threshold: float,
    split_epsilon: float,
    assignment_dtype: jnp.dtype,
    has_slow_ema: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Static-shape, deadlock-free dead-cluster revival across centroid shards."""
    if unused_threshold <= 0.0:
        return centroids_shard, usage_shard, slow_centroids_shard, slow_usage_shard, jnp.int32(0)

    full_usage = jax.lax.all_gather(usage_shard, axis_name, tiled=True)
    source_perm, target_perm, n_split = choose_splits_static(
        full_usage, rng_key, unused_threshold
    )

    def _do_revive(operands):
        c_sh, u_sh, sc_sh, su_sh = operands
        d = c_sh.shape[1]
        shard_id = jax.lax.axis_index(axis_name)
        centroid_begin = shard_id * k_local
        c_revive = min(global_k, 2048)

        sign = jnp.where(jnp.arange(d, dtype=jnp.int32) % 2 == 0, 1.0, -1.0).astype(
            jnp.float32
        )
        offset = jnp.float32(split_epsilon) * sign

        def _process_chunk(
            offset_idx: jax.Array,
            c_cur: jax.Array,
            u_cur: jax.Array,
            sc_cur: jax.Array,
            su_cur: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            pair_idx = offset_idx + jnp.arange(c_revive, dtype=jnp.int32)
            active = pair_idx < n_split
            safe_pair = jnp.minimum(pair_idx, global_k - 1)
            src = source_perm[safe_pair]
            dst = target_perm[safe_pair]

            own_src = active & (src >= centroid_begin) & (src < centroid_begin + k_local)
            own_dst = active & (dst >= centroid_begin) & (dst < centroid_begin + k_local)
            safe_src = jnp.where(own_src, src - centroid_begin, k_local)
            safe_dst = jnp.where(own_dst, dst - centroid_begin, k_local)

            def _split_one_table(
                table_c: jax.Array, table_u: jax.Array
            ) -> tuple[jax.Array, jax.Array]:
                c_pad = jnp.pad(table_c, ((0, 1), (0, 0)))
                u_pad = jnp.pad(table_u, ((0, 1),))

                donors_c = c_pad[safe_src]
                donor_child = donors_c * (1.0 - offset[None, :])
                dead_child = donors_c * (1.0 + offset[None, :])
                dead_child = separate_splits_jax(donor_child, dead_child, assignment_dtype)
                half_u = u_pad[safe_src] * 0.5

                # Update owned donor slots locally.
                c_pad = c_pad.at[safe_src].set(
                    jnp.where(own_src[:, None], donor_child, c_pad[safe_src])
                )
                u_pad = u_pad.at[safe_src].set(
                    jnp.where(own_src, half_u, u_pad[safe_src])
                )

                # Broadcast child payloads via psum (only 1 owning shard is non-zero).
                payload_c = jnp.where(own_src[:, None], dead_child, 0.0)
                payload_u = jnp.where(own_src, half_u, 0.0)
                recv_c = jax.lax.psum(payload_c, axis_name)
                recv_u = jax.lax.psum(payload_u, axis_name)

                # Write received child centroids to owned target slots.
                c_pad = c_pad.at[safe_dst].set(
                    jnp.where(own_dst[:, None], recv_c, c_pad[safe_dst])
                )
                u_pad = u_pad.at[safe_dst].set(
                    jnp.where(own_dst, recv_u, u_pad[safe_dst])
                )
                return c_pad[:k_local], u_pad[:k_local]

            c_next, u_next = _split_one_table(c_cur, u_cur)
            if has_slow_ema:
                sc_next, su_next = _split_one_table(sc_cur, su_cur)
            else:
                sc_next, su_next = sc_cur, su_cur
            return c_next, u_next, sc_next, su_next

        if c_revive == global_k:
            return _process_chunk(jnp.int32(0), c_sh, u_sh, sc_sh, su_sh)

        def _cond(state):
            idx, *_ = state
            return idx < n_split

        def _body(state):
            idx, c_cur, u_cur, sc_cur, su_cur = state
            c_next, u_next, sc_next, su_next = _process_chunk(
                idx, c_cur, u_cur, sc_cur, su_cur
            )
            return idx + c_revive, c_next, u_next, sc_next, su_next

        _, c_out, u_out, sc_out, su_out = jax.lax.while_loop(
            _cond, _body, (jnp.int32(0), c_sh, u_sh, sc_sh, su_sh)
        )
        return c_out, u_out, sc_out, su_out

    new_c, new_u, new_sc, new_su = jax.lax.cond(
        n_split > 0,
        _do_revive,
        lambda op: op,
        (centroids_shard, usage_shard, slow_centroids_shard, slow_usage_shard),
    )
    return new_c, new_u, new_sc, new_su, n_split


def make_replicated_train_step_fn(
    mesh: Mesh,
    *,
    axis_name: str = "devices",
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
    """Build a compiled ``jax.shard_map`` step function with replicated centroids."""
    from .kernels import revive_dead_clusters

    rep = P()
    sharded_vec = P(axis_name, None)
    sharded_1d = P(axis_name)

    def _step(
        x_local_assign,
        x_local_fp32,
        valid_mask_local,
        centroids,
        usage,
        pass_counts,
        pass_sums,
        epoch_obj,
        n_splits_acc,
        alpha,
        decay,
        do_revive,
        rng_key,
        slow_centroids,
        slow_usage,
        slow_alpha,
    ):
        c_rep, c_norm = prepare_centroids_for_assignment(
            centroids, assignment_dtype, spherical=spherical
        )
        dist, labels = tiled_assign(
            x_local_assign,
            c_rep,
            c_norm,
            assignment_dtype=assignment_dtype,
            spherical=spherical,
            centroid_chunk_size=centroid_chunk_size,
            assignment_chunk_size=assignment_chunk_size,
        )
        local_sums, local_counts, local_obj = accumulate_batch_stats(
            x_local_fp32, labels, dist, valid_mask_local, k, spherical=spherical
        )
        sums = jax.lax.psum(local_sums, axis_name)
        counts = jax.lax.psum(local_counts, axis_name)
        batch_obj = jax.lax.psum(local_obj, axis_name)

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

    return jax.jit(
        jax.shard_map(
            _step,
            mesh=mesh,
            in_specs=(
                sharded_vec,
                sharded_vec,
                sharded_1d,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
            ),
            out_specs=(rep, rep, rep, rep, rep, rep, rep, rep, sharded_1d),
            check_vma=False,
        )
    )


def make_sharded_train_step_fn(
    mesh: Mesh,
    *,
    axis_name: str = "devices",
    global_k: int,
    k_local: int,
    assignment_dtype: jnp.dtype,
    spherical: bool,
    centroid_chunk_size: int,
    assignment_chunk_size: int,
    unused_threshold: float,
    split_epsilon: float,
    collect_pass_sums: bool,
    has_slow_ema: bool,
):
    """Build a compiled ``jax.shard_map`` step function with sharded centroids."""
    rep = P()
    sharded_vec = P(axis_name, None)
    sharded_1d = P(axis_name)

    def _step(
        x_local_assign,
        x_local_fp32,
        valid_mask_local,
        centroids_shard,
        usage_shard,
        pass_counts_shard,
        pass_sums_shard,
        epoch_obj,
        n_splits_acc,
        alpha,
        decay,
        do_revive,
        rng_key,
        slow_centroids_shard,
        slow_usage_shard,
        slow_alpha,
    ):
        shard_id = jax.lax.axis_index(axis_name)
        centroid_begin = shard_id * k_local
        local_n = x_local_assign.shape[0]

        x_global_assign = jax.lax.all_gather(x_local_assign, axis_name, tiled=True)
        x_global_fp32 = jax.lax.all_gather(x_local_fp32, axis_name, tiled=True)
        mask_global = jax.lax.all_gather(valid_mask_local, axis_name, tiled=True)

        c_rep, c_norm = prepare_centroids_for_assignment(
            centroids_shard, assignment_dtype, spherical=spherical
        )
        local_dist, local_lbl = tiled_assign(
            x_global_assign,
            c_rep,
            c_norm,
            assignment_dtype=assignment_dtype,
            spherical=spherical,
            centroid_chunk_size=centroid_chunk_size,
            assignment_chunk_size=assignment_chunk_size,
        )

        global_min_dist = jax.lax.pmin(local_dist, axis_name)
        is_tie = local_dist == global_min_dist
        sentinel = jnp.int32(2**31 - 1)
        cand_id = jnp.where(is_tie, local_lbl + centroid_begin, sentinel)
        global_winner = jax.lax.pmin(cand_id, axis_name)

        my_labels = jax.lax.dynamic_slice(
            global_winner, (shard_id * local_n,), (local_n,)
        )

        owned = (
            mask_global
            & (global_winner >= centroid_begin)
            & (global_winner < centroid_begin + k_local)
        )
        owned_local_lbl = jnp.where(owned, global_winner - centroid_begin, 0)
        sums, counts, local_obj = accumulate_batch_stats(
            x_global_fp32,
            owned_local_lbl,
            global_min_dist,
            owned,
            k_local,
            spherical=spherical,
        )
        batch_obj = jax.lax.psum(local_obj, axis_name)

        pass_counts_shard = pass_counts_shard + counts
        if collect_pass_sums:
            pass_sums_shard = pass_sums_shard + sums
        epoch_obj = epoch_obj + batch_obj

        replace_usage = alpha == 1.0
        centroids_shard, usage_shard = ema_update_step(
            centroids_shard,
            usage_shard,
            sums,
            counts,
            alpha,
            decay,
            replace_usage=replace_usage,
        )
        if has_slow_ema:
            slow_centroids_shard, slow_usage_shard = ema_update_step(
                slow_centroids_shard,
                slow_usage_shard,
                sums,
                counts,
                slow_alpha,
                1.0 - slow_alpha,
                replace_usage=False,
            )

        def _run_revive(op):
            c, u, sc, su, key = op
            return _sharded_revive_dead_clusters(
                c,
                u,
                sc,
                su,
                key,
                axis_name=axis_name,
                global_k=global_k,
                k_local=k_local,
                unused_threshold=unused_threshold,
                split_epsilon=split_epsilon,
                assignment_dtype=assignment_dtype,
                has_slow_ema=has_slow_ema,
            )

        (
            centroids_shard,
            usage_shard,
            slow_centroids_shard,
            slow_usage_shard,
            step_splits,
        ) = jax.lax.cond(
            do_revive,
            _run_revive,
            lambda op: (*op[:4], jnp.int32(0)),
            (
                centroids_shard,
                usage_shard,
                slow_centroids_shard,
                slow_usage_shard,
                rng_key,
            ),
        )
        n_splits_acc = n_splits_acc + step_splits
        return (
            centroids_shard,
            usage_shard,
            pass_counts_shard,
            pass_sums_shard,
            epoch_obj,
            n_splits_acc,
            slow_centroids_shard,
            slow_usage_shard,
            my_labels,
        )

    return jax.jit(
        jax.shard_map(
            _step,
            mesh=mesh,
            in_specs=(
                sharded_vec,
                sharded_vec,
                sharded_1d,
                sharded_vec,
                sharded_1d,
                sharded_1d,
                sharded_vec,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                sharded_vec,
                sharded_1d,
                rep,
            ),
            out_specs=(
                sharded_vec,
                sharded_1d,
                sharded_1d,
                sharded_vec,
                rep,
                rep,
                sharded_vec,
                sharded_1d,
                sharded_1d,
            ),
            check_vma=False,
        )
    )


def make_sharded_assign_fn(
    mesh: Mesh,
    *,
    axis_name: str = "devices",
    k_local: int,
    assignment_dtype: jnp.dtype,
    spherical: bool,
    centroid_chunk_size: int,
    assignment_chunk_size: int,
):
    """Build a compiled ``jax.shard_map`` assignment function over sharded centroids."""
    rep = P()
    sharded_c = P(axis_name, None)

    def _assign(x_chunk, centroids_shard):
        shard_id = jax.lax.axis_index(axis_name)
        centroid_begin = shard_id * k_local
        c_rep, c_norm = prepare_centroids_for_assignment(
            centroids_shard, assignment_dtype, spherical=spherical
        )
        local_dist, local_lbl = tiled_assign(
            x_chunk,
            c_rep,
            c_norm,
            assignment_dtype=assignment_dtype,
            spherical=spherical,
            centroid_chunk_size=centroid_chunk_size,
            assignment_chunk_size=assignment_chunk_size,
        )
        global_min_dist = jax.lax.pmin(local_dist, axis_name)
        is_tie = local_dist == global_min_dist
        cand_id = jnp.where(is_tie, local_lbl + centroid_begin, jnp.int32(2**31 - 1))
        global_winner = jax.lax.pmin(cand_id, axis_name)
        if spherical:
            global_min_dist = -0.5 * global_min_dist
        return global_min_dist, global_winner

    return jax.jit(
        jax.shard_map(
            _assign,
            mesh=mesh,
            in_specs=(rep, sharded_c),
            out_specs=(rep, rep),
            check_vma=False,
        )
    )


@lru_cache(maxsize=32)
def _cached_replicated_epoch_fn(
    devices_key: tuple[jax.Device, ...],
    axis_name: str,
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
    data_sharded: bool,
):
    mesh = Mesh(np.array(devices_key), (axis_name,))
    from .kernels import revive_dead_clusters

    rep = P()
    x_spec = P(axis_name, None) if data_sharded else P()
    batch_spec = P(None, axis_name)

    def _epoch(
        x_data,
        batch_indices,
        batch_masks,
        centroids,
        usage,
        pass_counts,
        pass_sums,
        epoch_obj,
        n_splits_acc,
        alphas,
        decays,
        do_revives,
        rng_key,
        slow_centroids,
        slow_usage,
        slow_alpha,
    ):
        n_steps, b_local = batch_indices.shape
        lbl_buf = jnp.zeros(
            (n_steps, b_local) if capture_labels else (1, 1), dtype=jnp.int32
        )

        def _body(step_i, carry):
            c, u, pc, ps, obj, ns, sc, su, key, lb = carry
            idx = batch_indices[step_i]
            mask = batch_masks[step_i]
            x_raw = x_data[jnp.maximum(idx, 0)]
            if assignment_dtype == jnp.int8:
                x_a = (
                    x_raw
                    if x_raw.dtype == jnp.int8
                    else jnp.clip(jnp.round(x_raw), -128.0, 127.0).astype(jnp.int8)
                )
            else:
                x_a = x_raw if x_raw.dtype == assignment_dtype else x_raw.astype(assignment_dtype)
            x_f = x_raw.astype(jnp.float32)

            key, step_key = jax.random.split(key)
            alpha = alphas[step_i]
            decay = decays[step_i]
            do_rev = do_revives[step_i]

            c_rep, c_norm = prepare_centroids_for_assignment(
                c, assignment_dtype, spherical=spherical
            )
            dist, labels = tiled_assign(
                x_a,
                c_rep,
                c_norm,
                assignment_dtype=assignment_dtype,
                spherical=spherical,
                centroid_chunk_size=centroid_chunk_size,
                assignment_chunk_size=assignment_chunk_size,
            )
            ls, lc, lo = accumulate_batch_stats(
                x_f, labels, dist, mask, k, spherical=spherical
            )
            sums = jax.lax.psum(ls, axis_name)
            counts = jax.lax.psum(lc, axis_name)
            batch_obj = jax.lax.psum(lo, axis_name)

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
                lb = lb.at[step_i].set(labels)
            return (c, u, pc, ps, obj, ns, sc, su, key, lb)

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
            lbl_buf,
        )
        return jax.lax.fori_loop(0, n_steps, _body, init_carry)

    out_lbl_spec = batch_spec if capture_labels else rep
    return jax.jit(
        jax.shard_map(
            _epoch,
            mesh=mesh,
            in_specs=(
                x_spec,
                batch_spec,
                batch_spec,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
            ),
            out_specs=(rep, rep, rep, rep, rep, rep, rep, rep, rep, out_lbl_spec),
            check_vma=False,
        )
    )


def make_replicated_epoch_fn(
    mesh: Mesh,
    *,
    axis_name: str = "devices",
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
    data_sharded: bool = False,
):
    """Compile (and cache) a full-epoch ``shard_map`` + ``fori_loop`` with replicated centroids."""
    return _cached_replicated_epoch_fn(
        tuple(mesh.devices.flat),
        axis_name,
        int(k),
        jnp.dtype(assignment_dtype),
        bool(spherical),
        int(centroid_chunk_size),
        int(assignment_chunk_size),
        float(unused_threshold),
        float(split_epsilon),
        bool(collect_pass_sums),
        bool(has_slow_ema),
        bool(capture_labels),
        bool(data_sharded),
    )


@lru_cache(maxsize=32)
def _cached_sharded_epoch_fn(
    devices_key: tuple[jax.Device, ...],
    axis_name: str,
    global_k: int,
    k_local: int,
    assignment_dtype: jnp.dtype,
    spherical: bool,
    centroid_chunk_size: int,
    assignment_chunk_size: int,
    unused_threshold: float,
    split_epsilon: float,
    collect_pass_sums: bool,
    has_slow_ema: bool,
    capture_labels: bool,
    data_sharded: bool,
):
    mesh = Mesh(np.array(devices_key), (axis_name,))
    rep = P()
    x_spec = P(axis_name, None) if data_sharded else P()
    batch_spec = P(None, axis_name)
    sharded_vec = P(axis_name, None)
    sharded_1d = P(axis_name)

    def _epoch(
        x_data,
        batch_indices,
        batch_masks,
        centroids_shard,
        usage_shard,
        pass_counts_shard,
        pass_sums_shard,
        epoch_obj,
        n_splits_acc,
        alphas,
        decays,
        do_revives,
        rng_key,
        slow_centroids_shard,
        slow_usage_shard,
        slow_alpha,
    ):
        shard_id = jax.lax.axis_index(axis_name)
        centroid_begin = shard_id * k_local
        n_steps, b_local = batch_indices.shape
        lbl_buf = jnp.zeros(
            (n_steps, b_local) if capture_labels else (1, 1), dtype=jnp.int32
        )

        def _body(step_i, carry):
            c_sh, u_sh, pc_sh, ps_sh, obj, ns, sc_sh, su_sh, key, lb = carry
            idx = batch_indices[step_i]
            mask = batch_masks[step_i]
            x_raw = x_data[jnp.maximum(idx, 0)]
            if assignment_dtype == jnp.int8:
                x_local_a = (
                    x_raw
                    if x_raw.dtype == jnp.int8
                    else jnp.clip(jnp.round(x_raw), -128.0, 127.0).astype(jnp.int8)
                )
            else:
                x_local_a = (
                    x_raw if x_raw.dtype == assignment_dtype else x_raw.astype(assignment_dtype)
                )
            x_local_f = x_raw.astype(jnp.float32)

            key, step_key = jax.random.split(key)
            alpha = alphas[step_i]
            decay = decays[step_i]
            do_rev = do_revives[step_i]

            x_global_a = jax.lax.all_gather(x_local_a, axis_name, tiled=True)
            x_global_f = jax.lax.all_gather(x_local_f, axis_name, tiled=True)
            mask_global = jax.lax.all_gather(mask, axis_name, tiled=True)

            c_rep, c_norm = prepare_centroids_for_assignment(
                c_sh, assignment_dtype, spherical=spherical
            )
            local_dist, local_lbl = tiled_assign(
                x_global_a,
                c_rep,
                c_norm,
                assignment_dtype=assignment_dtype,
                spherical=spherical,
                centroid_chunk_size=centroid_chunk_size,
                assignment_chunk_size=assignment_chunk_size,
            )

            global_min_dist = jax.lax.pmin(local_dist, axis_name)
            is_tie = local_dist == global_min_dist
            cand_id = jnp.where(
                is_tie, local_lbl + centroid_begin, jnp.int32(2**31 - 1)
            )
            global_winner = jax.lax.pmin(cand_id, axis_name)
            my_labels = jax.lax.dynamic_slice(
                global_winner, (shard_id * b_local,), (b_local,)
            )

            owned = (
                mask_global
                & (global_winner >= centroid_begin)
                & (global_winner < centroid_begin + k_local)
            )
            owned_local_lbl = jnp.where(owned, global_winner - centroid_begin, 0)
            sums, counts, local_obj = accumulate_batch_stats(
                x_global_f,
                owned_local_lbl,
                global_min_dist,
                owned,
                k_local,
                spherical=spherical,
            )
            batch_obj = jax.lax.psum(local_obj, axis_name)

            pc_sh = pc_sh + counts
            if collect_pass_sums:
                ps_sh = ps_sh + sums
            obj = obj + batch_obj

            replace_usage = alpha == 1.0
            c_sh, u_sh = ema_update_step(
                c_sh, u_sh, sums, counts, alpha, decay, replace_usage=replace_usage
            )
            if has_slow_ema:
                sc_sh, su_sh = ema_update_step(
                    sc_sh,
                    su_sh,
                    sums,
                    counts,
                    slow_alpha,
                    1.0 - slow_alpha,
                    replace_usage=False,
                )

            def _run_revive(op):
                oc, ou, osc, osu, okey = op
                return _sharded_revive_dead_clusters(
                    oc,
                    ou,
                    osc,
                    osu,
                    okey,
                    axis_name=axis_name,
                    global_k=global_k,
                    k_local=k_local,
                    unused_threshold=unused_threshold,
                    split_epsilon=split_epsilon,
                    assignment_dtype=assignment_dtype,
                    has_slow_ema=has_slow_ema,
                )

            c_sh, u_sh, sc_sh, su_sh, step_splits = jax.lax.cond(
                do_rev,
                _run_revive,
                lambda op: (*op[:4], jnp.int32(0)),
                (c_sh, u_sh, sc_sh, su_sh, step_key),
            )
            ns = ns + step_splits
            if capture_labels:
                lb = lb.at[step_i].set(my_labels)
            return (c_sh, u_sh, pc_sh, ps_sh, obj, ns, sc_sh, su_sh, key, lb)

        init_carry = (
            centroids_shard,
            usage_shard,
            pass_counts_shard,
            pass_sums_shard,
            epoch_obj,
            n_splits_acc,
            slow_centroids_shard,
            slow_usage_shard,
            rng_key,
            lbl_buf,
        )
        return jax.lax.fori_loop(0, n_steps, _body, init_carry)

    out_lbl_spec = batch_spec if capture_labels else rep
    return jax.jit(
        jax.shard_map(
            _epoch,
            mesh=mesh,
            in_specs=(
                x_spec,
                batch_spec,
                batch_spec,
                sharded_vec,
                sharded_1d,
                sharded_1d,
                sharded_vec,
                rep,
                rep,
                rep,
                rep,
                rep,
                rep,
                sharded_vec,
                sharded_1d,
                rep,
            ),
            out_specs=(
                sharded_vec,
                sharded_1d,
                sharded_1d,
                sharded_vec,
                rep,
                rep,
                sharded_vec,
                sharded_1d,
                rep,
                out_lbl_spec,
            ),
            check_vma=False,
        )
    )


def make_sharded_epoch_fn(
    mesh: Mesh,
    *,
    axis_name: str = "devices",
    global_k: int,
    k_local: int,
    assignment_dtype: jnp.dtype,
    spherical: bool,
    centroid_chunk_size: int,
    assignment_chunk_size: int,
    unused_threshold: float,
    split_epsilon: float,
    collect_pass_sums: bool,
    has_slow_ema: bool,
    capture_labels: bool,
    data_sharded: bool = False,
):
    """Compile (and cache) a full-epoch ``shard_map`` + ``fori_loop`` with sharded centroids."""
    return _cached_sharded_epoch_fn(
        tuple(mesh.devices.flat),
        axis_name,
        int(global_k),
        int(k_local),
        jnp.dtype(assignment_dtype),
        bool(spherical),
        int(centroid_chunk_size),
        int(assignment_chunk_size),
        float(unused_threshold),
        float(split_epsilon),
        bool(collect_pass_sums),
        bool(has_slow_ema),
        bool(capture_labels),
        bool(data_sharded),
    )
