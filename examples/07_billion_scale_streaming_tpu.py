"""Billion-scale (10^9 vectors) multi-TPU streaming E-means example.

Streams huge datasets (synthetic pooled chunks or out-of-core NumPy memmap files)
in fixed-size host->TPU BF16 shards through the compiled SPMD ``fori_loop``
engine (`make_replicated_epoch_fn`), keeping peak TPU HBM under ~16 GiB even at
n = 1,000,000,000 vectors.

On a Cloud TPU (v4-8, v5e-8, v6e-8):
    python3 examples/07_billion_scale_streaming_tpu.py \\
        --n 1000000000 --d 128 --k 16384 --nepochs 1.0 --chunk-rows 50000000

Quick local CPU/laptop verification:
    python3 examples/07_billion_scale_streaming_tpu.py --quick
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from emeans_tpu import create_device_mesh
from emeans_tpu.distributed import make_replicated_epoch_fn
from emeans_tpu.scaling_laws import compute_schedule_arrays, epoch_seed, resolve_run_recipe


def _build_chunk_schedule(
    chunk_rows: int,
    n_devs: int,
    batch_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Construct static-shape local indices and validity masks for one streamed chunk."""
    local_rows = (chunk_rows + n_devs - 1) // n_devs
    b_local = batch_size // n_devs
    n_steps = (local_rows + b_local - 1) // b_local

    b_idx = np.zeros((n_steps, n_devs, b_local), dtype=np.int32)
    b_mask = np.zeros((n_steps, n_devs, b_local), dtype=bool)
    for dev_i in range(n_devs):
        perm = np.random.RandomState(epoch_seed(seed, dev_i)).permutation(local_rows).astype(np.int32)
        for si in range(n_steps):
            s0 = si * b_local
            s1 = min(s0 + b_local, local_rows)
            take = max(0, s1 - s0)
            if take > 0:
                b_idx[si, dev_i, :take] = perm[s0:s1]
                b_mask[si, dev_i, :take] = True
    return b_idx.reshape(n_steps, batch_size), b_mask.reshape(n_steps, batch_size), local_rows * n_devs


def main() -> None:
    parser = argparse.ArgumentParser(description="Billion-scale SPMD streaming E-means on TPU/GPU/CPU")
    parser.add_argument("--n", type=int, default=1_000_000_000, help="Total vectors per epoch")
    parser.add_argument("--d", type=int, default=128, help="Vector dimensionality")
    parser.add_argument("--k", type=int, default=16_384, help="Number of clusters")
    parser.add_argument("--nepochs", type=float, default=1.0, help="Epoch budget (fractional supported)")
    parser.add_argument("--batch-size", type=int, default=1_048_576, help="Global mini-batch size")
    parser.add_argument("--chunk-rows", type=int, default=50_000_000, help="Host->TPU streamed chunk size")
    parser.add_argument("--pool-rows", type=int, default=1_000_000, help="Synthetic Gaussian pool size in RAM")
    parser.add_argument("--memmap-path", type=str, default=None, help="Optional float32/bf16 .npy memmap dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Run a lightweight smoke test for CPU/laptop")
    args = parser.parse_args()

    if args.quick:
        args.n = 50_000
        args.d = 64
        args.k = 256
        args.nepochs = 1.0
        args.batch_size = 4_096
        args.chunk_rows = 25_000
        args.pool_rows = 25_000

    devices = jax.devices()
    mesh = create_device_mesh(devices)
    n_devs = mesh.size
    bs = ((args.batch_size + n_devs - 1) // n_devs) * n_devs
    chunk_rows = min(args.chunk_rows, args.n)
    assign_dtype = jnp.bfloat16 if devices[0].platform in ("tpu", "gpu") else jnp.float32

    print(
        f"Streaming E-means | n={args.n:,} d={args.d} k={args.k:,} nepochs={args.nepochs} "
        f"| devices={n_devs} ({devices[0].platform}) | chunk={chunk_rows:,} | B={bs:,} | dtype={assign_dtype}"
    )

    recipe = resolve_run_recipe(
        n=args.n,
        d=args.d,
        k=args.k,
        nepochs=args.nepochs,
        batch_size=bs,
        seed=args.seed,
        backend="jax",
    )
    alphas, decays = compute_schedule_arrays(recipe["alpha0"], recipe["total_steps"])

    memmap_arr = np.load(args.memmap_path, mmap_mode="r") if args.memmap_path else None
    if memmap_arr is not None:
        init_fp32 = np.asarray(memmap_arr[: args.k], dtype=np.float32)
        chunk_host = None
    else:
        rng = np.random.RandomState(args.seed)
        pool_fp32 = rng.randn(max(args.pool_rows, args.k), args.d).astype(np.float32)
        pool_cast = np.asarray(jnp.asarray(pool_fp32[: args.pool_rows], dtype=assign_dtype))
        repeats = (chunk_rows + args.pool_rows - 1) // args.pool_rows
        chunk_host = np.tile(pool_cast, (repeats, 1))[:chunk_rows]
        init_fp32 = pool_fp32[: args.k].copy()
        del pool_fp32, pool_cast

    sh_data = NamedSharding(mesh, P("devices", None))
    sh_batch = NamedSharding(mesh, P(None, "devices"))
    rep = NamedSharding(mesh, P())

    b_idx_np, b_mask_np, padded_chunk_rows = _build_chunk_schedule(chunk_rows, n_devs, bs, args.seed)
    n_steps_chunk = b_idx_np.shape[0]
    b_idx_sh = jax.device_put(b_idx_np, sh_batch)
    b_mask_sh = jax.device_put(b_mask_np, sh_batch)

    epoch_fn = make_replicated_epoch_fn(
        mesh,
        k=args.k,
        assignment_dtype=assign_dtype,
        spherical=False,
        centroid_chunk_size=min(4096, args.k),
        assignment_chunk_size=8192,
        unused_threshold=0.1,
        split_epsilon=1e-4,
        collect_pass_sums=False,
        has_slow_ema=False,
        capture_labels=False,
        data_sharded=True,
    )

    c_cur = jax.device_put(init_fp32, rep)
    u_cur = jax.device_put(np.full((args.k,), 1e-6, dtype=np.float32), rep)
    pc_cur = jax.device_put(np.zeros((args.k,), dtype=np.float32), rep)
    ps_cur = jax.device_put(np.zeros((1, 1), dtype=np.float32), rep)
    obj_cur = jax.device_put(jnp.float32(0.0), rep)
    ns_cur = jax.device_put(jnp.int32(0), rep)
    sc_cur = jax.device_put(np.zeros((1, 1), dtype=np.float32), rep)
    su_cur = jax.device_put(np.zeros((1,), dtype=np.float32), rep)
    slow_alpha = jax.device_put(jnp.float32(0.0), rep)
    rng_cur = jax.device_put(jax.random.PRNGKey(args.seed), rep)
    dr_chunk = jax.device_put(np.array([(i % 5 == 4) for i in range(n_steps_chunk)], dtype=bool), rep)

    def _stage_chunk(src_np: np.ndarray) -> jax.Array:
        if len(src_np) < padded_chunk_rows:
            pad_n = padded_chunk_rows - len(src_np)
            src_np = np.pad(src_np, ((0, pad_n), (0, 0)))
        return jax.device_put(src_np, sh_data)

    # Warm up XLA compilation on one chunk
    t_warm = time.perf_counter()
    first_np = np.asarray(memmap_arr[:chunk_rows], dtype=assign_dtype) if memmap_arr is not None else chunk_host
    x_warm = _stage_chunk(first_np)
    al_w = jax.device_put(np.full((n_steps_chunk,), alphas[0], dtype=np.float32), rep)
    dc_w = jax.device_put(np.full((n_steps_chunk,), decays[0], dtype=np.float32), rep)
    warm_out = epoch_fn(
        x_warm, b_idx_sh, b_mask_sh, c_cur, u_cur, pc_cur, ps_cur,
        obj_cur, ns_cur, al_w, dc_w, dr_chunk, rng_cur, sc_cur, su_cur, slow_alpha,
    )
    warm_out[0].block_until_ready()
    del x_warm, warm_out
    print(f"Compiled SPMD chunk kernel in {time.perf_counter() - t_warm:.2f}s")

    # Stream epochs
    total_rows_target = sum(recipe["epoch_rows"])
    t_h2d = 0.0
    t_compute = 0.0
    t_wall0 = time.perf_counter()
    global_step = 0
    rows_seen = 0

    for ep_idx, ep_rows in enumerate(recipe["epoch_rows"]):
        ep_done = 0
        while ep_done < ep_rows:
            take = min(chunk_rows, ep_rows - ep_done)
            if memmap_arr is not None:
                chunk_np = np.asarray(memmap_arr[ep_done : ep_done + take], dtype=assign_dtype)
            else:
                chunk_np = chunk_host[:take]

            th0 = time.perf_counter()
            x_dev = _stage_chunk(chunk_np)
            x_dev.block_until_ready()
            t_h2d += time.perf_counter() - th0

            # Slice schedule arrays for this chunk
            idx_hi = min(global_step + n_steps_chunk, len(alphas))
            s_a = alphas[global_step:idx_hi]
            s_d = decays[global_step:idx_hi]
            if len(s_a) < n_steps_chunk:
                s_a = np.pad(s_a, (0, n_steps_chunk - len(s_a)), mode="edge")
                s_d = np.pad(s_d, (0, n_steps_chunk - len(s_d)), mode="edge")
            al_dev = jax.device_put(np.asarray(s_a, dtype=np.float32), rep)
            dc_dev = jax.device_put(np.asarray(s_d, dtype=np.float32), rep)

            tt0 = time.perf_counter()
            out = epoch_fn(
                x_dev, b_idx_sh, b_mask_sh, c_cur, u_cur, pc_cur, ps_cur,
                obj_cur, ns_cur, al_dev, dc_dev, dr_chunk, rng_cur, sc_cur, su_cur, slow_alpha,
            )
            c_cur, u_cur, pc_cur, ps_cur, obj_cur, ns_cur, sc_cur, su_cur, rng_cur, _ = out
            c_cur.block_until_ready()
            t_compute += time.perf_counter() - tt0

            del x_dev
            ep_done += take
            rows_seen += take
            global_step += n_steps_chunk

        print(f"  Epoch {ep_idx + 1}/{len(recipe['epoch_rows'])} complete ({rows_seen:,} / {total_rows_target:,} vectors)")

    wall = time.perf_counter() - t_wall0
    centroids = np.asarray(c_cur, dtype=np.float32)
    print(
        f"\nFinished {rows_seen:,} vector-passes -> k={args.k:,} centroids shape={centroids.shape}\n"
        f"Total wall time: {wall:.2f}s (H2D={t_h2d:.2f}s, Compute={t_compute:.2f}s, {rows_seen / wall / 1e6:.2f}M vec/s)"
    )


if __name__ == "__main__":
    main()
