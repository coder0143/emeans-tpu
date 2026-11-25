"""End-to-end E-means clustering classes for Google TPUs, GPUs, and CPUs.

Provides:
- ``Emeans``: Primary JAX/XLA implementation with automatic BF16/FP32/INT8 assignment,
  tiled Flash-KMeans assignment, static-shape dead-cluster revival, last-epoch-mean
  and slow-EMA finalizations, spherical mode, and single/multi-TPU execution.
- ``DistributedEmeans``: Replicated-centroid multi-TPU/multi-GPU SPMD E-means.
- ``ShardedEmeans``: Centroid-sharded multi-TPU/multi-GPU E-means for millions of clusters.
- ``IVFEmeans``: Approximate IVF-Flat assignment E-means for extreme cluster counts.
- ``NumpyEmeans``: CPU NumPy/Faiss reference implementation.
"""

from __future__ import annotations

import time
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from .distributed import (
    create_device_mesh,
    make_replicated_epoch_fn,
    make_replicated_train_step_fn,
    make_sharded_assign_fn,
    make_sharded_epoch_fn,
    make_sharded_train_step_fn,
)
from .ivf import IndexIVFFlat
from .kernels import (
    accumulate_batch_stats,
    build_epoch_batches_jax,
    ema_update_step,
    jit_assign_batch,
    jit_train_epoch,
    jit_train_step,
    prepare_centroids_for_assignment,
    revive_dead_clusters,
    tiled_assign,
)
from .pallas_tpu import is_pallas_tpu_supported, pallas_assign_tpu
from .precision import (
    CastQuantizer,
    Int8Quantizer,
    normalize_rows_jax,
    normalize_rows_numpy,
    resolve_assignment_dtype,
)
from .scaling_laws import (
    ALPHA_MIN_FACTOR,
    CHECK_UNUSED_EVERY,
    INIT_USAGE,
    SPLIT_EPSILON,
    compute_schedule_arrays,
    epoch_seed,
    resolve_run_recipe,
    resolve_unused_threshold,
    scheduled_alpha,
)


def _host_gather(arr: Any) -> np.ndarray:
    """Safely convert a JAX array (including multi-host sharded arrays) to a NumPy array."""
    if isinstance(arr, jax.Array) and not arr.is_fully_addressable:
        from jax.experimental import multihost_utils

        return np.asarray(multihost_utils.process_allgather(arr, tiled=True))
    return np.asarray(arr)


def _to_numpy_f32(x: Any) -> np.ndarray:
    """Convert NumPy, JAX, or PyTorch input safely to contiguous host/NumPy FP32."""
    if isinstance(x, np.ndarray):
        return np.ascontiguousarray(x, dtype=np.float32)
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        return np.ascontiguousarray(x.detach().cpu().float().numpy(), dtype=np.float32)
    return np.ascontiguousarray(np.asarray(x), dtype=np.float32)


def _to_jax_input(x: Any) -> jax.Array:
    """Convert NumPy, JAX, or PyTorch tensor to a JAX array without unnecessary copies."""
    if isinstance(x, jax.Array):
        return x
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        arr = x.detach().cpu().numpy()
        return jnp.asarray(arr)
    return jnp.asarray(x)


def _compute_slow_alpha(
    alpha0: float,
    *,
    slow_ema_alpha_factor: float = 0.25,
    slow_ema_halflife: float | None = None,
) -> float:
    if slow_ema_halflife is not None:
        hl = float(slow_ema_halflife)
        if hl <= 0.0:
            raise ValueError("slow_ema_halflife must be > 0")
        return float(min(max(1.0 - 2.0 ** (-1.0 / hl), 1e-6), 1.0))
    return float(min(max(slow_ema_alpha_factor * ALPHA_MIN_FACTOR * alpha0, 1e-6), 1.0))


class _EmeansSharedMixin:
    """Shared hyperparameter validation, subsampling, and sklearn-style aliases."""

    def _init_common(
        self,
        *,
        d: int,
        k: int,
        nepochs: float,
        batch_size: int | None,
        alpha0: float | None,
        batch_law: str,
        seed: int,
        verbose: bool,
        assignment_chunk_size: int | None,
        centroid_chunk_size: int,
        capture_assignments: bool,
        spherical: bool,
        finalization: Literal["last_epoch_mean", "slow_ema", "none"],
        slow_ema_alpha_factor: float,
        slow_ema_halflife: float | None,
        track_slow_ema: bool,
        unused_threshold: float | None,
        max_points_per_centroid: int | None,
    ) -> None:
        self.d = int(d)
        self.k = int(k)
        if self.d < 1 or self.k < 1:
            raise ValueError("d and k must be >= 1")
        if max_points_per_centroid is not None:
            max_points_per_centroid = int(max_points_per_centroid)
            if max_points_per_centroid < 1:
                raise ValueError("max_points_per_centroid must be >= 1 or None")
        self.max_points_per_centroid = max_points_per_centroid
        nepochs_f = float(nepochs)
        if nepochs_f <= 0:
            raise ValueError("nepochs must be > 0")
        self.nepochs: int | float = int(nepochs_f) if nepochs_f.is_integer() else nepochs_f
        self.batch_size = None if batch_size is None else int(batch_size)
        self.alpha0 = None if alpha0 is None else float(alpha0)
        self.batch_law = batch_law
        self.unused_threshold = unused_threshold
        self._unused_threshold = resolve_unused_threshold(unused_threshold, self.d)
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.assignment_chunk_size = (
            None if assignment_chunk_size is None else int(assignment_chunk_size)
        )
        self.centroid_chunk_size = int(centroid_chunk_size)
        if self.centroid_chunk_size < 1:
            raise ValueError("centroid_chunk_size must be >= 1")
        self.capture_assignments = bool(capture_assignments)
        self.spherical = bool(spherical)
        if finalization not in ("last_epoch_mean", "slow_ema", "none"):
            raise ValueError("finalization must be 'last_epoch_mean', 'slow_ema', or 'none'")
        self.finalization = finalization
        self.slow_ema_alpha_factor = float(slow_ema_alpha_factor)
        self.slow_ema_halflife = slow_ema_halflife
        self.track_slow_ema = bool(track_slow_ema or finalization == "slow_ema")

        self.centroids: Any = None
        self.slow_ema_centroids: Any = None
        self.last_epoch_centroids: Any = None
        self.assignments: Any = None
        self.obj: Any = None
        self.iteration_stats: list[dict[str, Any]] | None = None
        self.recipe: dict[str, Any] | None = None
        self.n_splits: int = 0
        self._failed: bool = False

    def _training_subset(self, n: int) -> np.ndarray | None:
        if self.max_points_per_centroid is None:
            return None
        limit = self.max_points_per_centroid * self.k
        if n <= limit:
            return None
        rng = np.random.default_rng(self.seed % (2**64))
        keep = rng.choice(n, limit, replace=False, shuffle=False)
        keep.sort()
        return keep

    def fit(self, x: Any, y: Any = None, *, init_centroids: Any = None):
        """Scikit-learn style alias for ``train(x)`` returning ``self``."""
        self.train(x, init_centroids=init_centroids)
        return self

    def predict(self, x: Any):
        """Return nearest centroid indices for ``x``."""
        _, labels = self.assign(x)
        return labels

    def fit_predict(self, x: Any, y: Any = None, *, init_centroids: Any = None):
        """Train on ``x`` and return final cluster labels."""
        _, labels = self.train(x, init_centroids=init_centroids)
        return labels

    def score(self, x: Any) -> float:
        """Return negative MSE (or mean cosine similarity in spherical mode)."""
        dist, _ = self.assign(x)
        mean_val = float(np.mean(np.asarray(dist, dtype=np.float64)))
        return mean_val if self.spherical else -mean_val


class Emeans(_EmeansSharedMixin):
    """JAX/XLA E-means clustering for Google TPUs (v5e/v6e), GPUs, and CPUs.

    Implements Algorithm 1 and scaling laws (Equations 5, 6, 7) of
    Bessa et al. (2026), *e-means: outperforming k-means (in one-tenth the epochs)*.
    """

    def __init__(
        self,
        d: int,
        k: int,
        nepochs: float = 5,
        batch_size: int | None = None,
        alpha0: float | None = None,
        batch_law: str = "auto",
        seed: int = 1234,
        verbose: bool = False,
        assignment_chunk_size: int | None = None,
        centroid_chunk_size: int = 4096,
        *,
        assignment_backend: Literal["auto", "xla", "pallas"] = "auto",
        precision: str = "auto",
        quantizer: CastQuantizer | Int8Quantizer | None = None,
        capture_assignments: bool = True,
        spherical: bool = False,
        finalization: Literal["last_epoch_mean", "slow_ema", "none"] = "last_epoch_mean",
        slow_ema_alpha_factor: float = 0.25,
        slow_ema_halflife: float | None = None,
        track_slow_ema: bool = False,
        unused_threshold: float | None = None,
        max_points_per_centroid: int | None = None,
        sharding: Literal["auto", "none", "replicated", "sharded"] = "auto",
        mesh: Mesh | None = None,
    ):
        self._init_common(
            d=d,
            k=k,
            nepochs=nepochs,
            batch_size=batch_size,
            alpha0=alpha0,
            batch_law=batch_law,
            seed=seed,
            verbose=verbose,
            assignment_chunk_size=assignment_chunk_size,
            centroid_chunk_size=centroid_chunk_size,
            capture_assignments=capture_assignments,
            spherical=spherical,
            finalization=finalization,
            slow_ema_alpha_factor=slow_ema_alpha_factor,
            slow_ema_halflife=slow_ema_halflife,
            track_slow_ema=track_slow_ema,
            unused_threshold=unused_threshold,
            max_points_per_centroid=max_points_per_centroid,
        )
        if assignment_backend not in ("auto", "xla", "pallas"):
            raise ValueError("assignment_backend must be 'auto', 'xla', or 'pallas'")
        if sharding not in ("auto", "none", "replicated", "sharded"):
            raise ValueError("sharding must be 'auto', 'none', 'replicated', or 'sharded'")

        self.assignment_backend = assignment_backend
        self.precision = precision
        self.quantizer = quantizer
        self.sharding_requested = sharding
        self.mesh = mesh

        # Internal lifecycle state
        self._centroids: jax.Array | None = None
        self._usage: jax.Array | None = None
        self._slow_centroids: jax.Array | None = None
        self._slow_usage: jax.Array | None = None
        self._pass_counts: jax.Array | None = None
        self._pass_sums: jax.Array | None = None
        self._epoch_obj: jax.Array | None = None
        self._n_splits_acc: jax.Array | None = None
        self._pending_sums: jax.Array | None = None
        self._pending_counts: jax.Array | None = None
        self._pending_obj: jax.Array | None = None
        self._pending_n: int = 0
        self._step: int = 0
        self._epoch: int = 0
        self._epoch_rows_done: int = 0
        self._splits_before: int = 0
        self._n: int = 0
        self._start_time: float = 0.0
        self._alphas: np.ndarray | None = None
        self._decays: np.ndarray | None = None
        self._slow_alpha: float = 0.0
        self._rng_key: jax.Array | None = None
        self._assignment_dtype: jnp.dtype = jnp.float32
        self._platform: str = "cpu"
        self._resolved_sharding: str = "none"
        self._step_fn: Any = None
        self._sharded_assign_fn: Any = None
        self._k_local: int = self.k

    def _resolve_platform_and_sharding(self, init_centroids: jax.Array) -> None:
        devs = list(self.mesh.devices.flat) if self.mesh is not None else jax.devices()
        self._platform = devs[0].platform if devs else "cpu"
        n_devs = len(devs)

        if self.sharding_requested == "none" or n_devs <= 1:
            self._resolved_sharding = "none"
            if self.sharding_requested == "sharded" and n_devs == 1:
                self._resolved_sharding = "none"
            return

        if self.mesh is None:
            self.mesh = create_device_mesh(devs)

        if self.sharding_requested == "auto":
            self._resolved_sharding = "replicated"
        else:
            self._resolved_sharding = self.sharding_requested

        if self._resolved_sharding == "sharded":
            if self.k < n_devs or self.k % n_devs != 0:
                raise ValueError(
                    f"sharded centroids require k ({self.k}) >= num_devices ({n_devs}) "
                    "and divisible by num_devices"
                )
            self._k_local = self.k // n_devs
        else:
            self._k_local = self.k

    def _get_assignment_chunk_size(self) -> int:
        if self.assignment_chunk_size is not None:
            return self.assignment_chunk_size
        return 8192

    def _resolve_backend_name(self) -> str:
        if self.assignment_backend == "pallas":
            if not is_pallas_tpu_supported(self._platform, self.d, self.k):
                raise RuntimeError(
                    f"assignment_backend='pallas' requires TPU platform (active: {self._platform})"
                )
            return "pallas"
        return "xla"

    def _prepare_rows_for_assign(self, rows: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return ``(assign_rows, fp32_values)`` respecting any configured quantizer."""
        if self.quantizer is not None:
            if isinstance(self.quantizer, Int8Quantizer):
                if rows.dtype != jnp.int8:
                    codes = self.quantizer.compute_codes(rows)
                else:
                    codes = rows
                fp32_vals = self.quantizer.decode(codes)
                return codes, fp32_vals
            # CastQuantizer
            if rows.dtype == self.quantizer.dtype and not self.quantizer.center:
                return rows, rows.astype(jnp.float32)
            codes = self.quantizer.compute_codes(rows)
            fp32_vals = self.quantizer.decode(codes)
            return codes, fp32_vals

        if self._assignment_dtype == jnp.int8:
            codes = (
                rows
                if rows.dtype == jnp.int8
                else jnp.clip(jnp.round(rows), -128.0, 127.0).astype(jnp.int8)
            )
            return codes, rows.astype(jnp.float32)

        return rows.astype(self._assignment_dtype), rows.astype(jnp.float32)

    def current_centroids(self) -> jax.Array:
        """Return current FP32 centroids (normalized if ``spherical=True``)."""
        if self._failed:
            raise RuntimeError("create a new object after execution failure")
        if self._centroids is None:
            if self.centroids is not None:
                return self.centroids
            raise RuntimeError("model has not been initialized with begin() or train()")
        c = self._centroids
        if self._resolved_sharding == "sharded":
            c = jnp.asarray(_host_gather(c))
        return normalize_rows_jax(c) if self.spherical else c

    def begin(
        self,
        global_n: int,
        init_centroids: Any,
        *,
        input_dtype: Any = jnp.float32,
    ) -> None:
        """Initialize E-means state for caller-driven streaming or resident training."""
        if self._failed or self.recipe is not None:
            raise RuntimeError("create a new object for another run or after failure")
        n = int(global_n)
        if n < 1:
            raise ValueError("global_n must be >= 1")
        init_arr = jnp.asarray(init_centroids, dtype=jnp.float32)
        if init_arr.shape != (self.k, self.d):
            raise ValueError(f"init_centroids must have shape ({self.k}, {self.d}), got {init_arr.shape}")

        self._failed = True
        self._resolve_platform_and_sharding(init_arr)

        if self.quantizer is not None:
            if self.spherical and getattr(self.quantizer, "center", False):
                raise ValueError("spherical mode does not support centered quantizers")
            self._assignment_dtype = self.quantizer.dtype
        else:
            self._assignment_dtype = resolve_assignment_dtype(
                self.precision, input_dtype, self._platform, self.d
            )

        chunk_sz = self._get_assignment_chunk_size()
        self.recipe = resolve_run_recipe(
            n=n,
            d=self.d,
            k=self.k,
            nepochs=self.nepochs,
            batch_law=self.batch_law,
            batch_size=self.batch_size,
            alpha0=self.alpha0,
            unused_threshold=self.unused_threshold,
            seed=self.seed,
            backend="jax",
            assignment_chunk_size=chunk_sz,
        )
        backend_name = self._resolve_backend_name()
        self.recipe.update(
            platform=self._platform,
            device_count=int(self.mesh.size) if self.mesh is not None else 1,
            sharding=self._resolved_sharding,
            assignment_backend=backend_name,
            precision=jnp.dtype(self._assignment_dtype).name,
            centroid_chunk_size=self.centroid_chunk_size,
            finalization=self.finalization,
            spherical=self.spherical,
        )

        if self.spherical:
            init_arr = normalize_rows_jax(init_arr)

        self._n = n
        self._step = 0
        self._epoch = 0
        self._splits_before = 0
        self.n_splits = 0
        self.iteration_stats = []
        self._alphas, self._decays = compute_schedule_arrays(
            self.recipe["alpha0"], self.recipe["total_steps"]
        )
        self._slow_alpha = _compute_slow_alpha(
            self.recipe["alpha0"],
            slow_ema_alpha_factor=self.slow_ema_alpha_factor,
            slow_ema_halflife=self.slow_ema_halflife,
        )
        self._rng_key = jax.random.PRNGKey(self.seed)

        init_usage = jnp.full((self.k,), INIT_USAGE, dtype=jnp.float32)
        if self._resolved_sharding == "replicated":
            rep = NamedSharding(self.mesh, P())
            self._centroids = jax.device_put(init_arr, rep)
            self._usage = jax.device_put(init_usage, rep)
            self._slow_centroids = (
                jax.device_put(init_arr.copy(), rep) if self.track_slow_ema else jax.device_put(jnp.zeros((1, 1), jnp.float32), rep)
            )
            self._slow_usage = (
                jax.device_put(init_usage.copy(), rep) if self.track_slow_ema else jax.device_put(jnp.zeros((1,), jnp.float32), rep)
            )
        elif self._resolved_sharding == "sharded":
            sh_2d = NamedSharding(self.mesh, P("devices", None))
            sh_1d = NamedSharding(self.mesh, P("devices"))
            self._centroids = jax.device_put(init_arr, sh_2d)
            self._usage = jax.device_put(init_usage, sh_1d)
            self._slow_centroids = (
                jax.device_put(init_arr.copy(), sh_2d) if self.track_slow_ema else jax.device_put(jnp.zeros((self.mesh.size, 1), jnp.float32), sh_2d)
            )
            self._slow_usage = (
                jax.device_put(init_usage.copy(), sh_1d) if self.track_slow_ema else jax.device_put(jnp.zeros((self.mesh.size,), jnp.float32), sh_1d)
            )
        else:
            self._centroids = init_arr
            self._usage = init_usage
            self._slow_centroids = init_arr.copy() if self.track_slow_ema else jnp.zeros((1, 1), jnp.float32)
            self._slow_usage = init_usage.copy() if self.track_slow_ema else jnp.zeros((1,), jnp.float32)

        self._step_fn = None
        self._start_epoch()
        self._start_time = time.perf_counter()
        self._failed = False

    def _start_epoch(self) -> None:
        self._epoch_rows_done = 0
        self._splits_before = self.n_splits
        is_last = self._epoch == len(self.recipe["epoch_rows"]) - 1
        collect_sums = is_last and self.finalization in ("last_epoch_mean", "none")

        if self._resolved_sharding == "replicated":
            rep = NamedSharding(self.mesh, P())
            self._pass_counts = jax.device_put(jnp.zeros((self.k,), dtype=jnp.float32), rep)
            self._pass_sums = jax.device_put(
                jnp.zeros((self.k, self.d) if collect_sums else (1, 1), dtype=jnp.float32),
                rep,
            )
            self._epoch_obj = jax.device_put(jnp.float32(0.0), rep)
            self._n_splits_acc = jax.device_put(jnp.int32(0), rep)
        elif self._resolved_sharding == "sharded":
            sh_1d = NamedSharding(self.mesh, P("devices"))
            sh_2d = NamedSharding(self.mesh, P("devices", None))
            rep = NamedSharding(self.mesh, P())
            self._pass_counts = jax.device_put(jnp.zeros((self.k,), dtype=jnp.float32), sh_1d)
            self._pass_sums = jax.device_put(
                jnp.zeros((self.k, self.d) if collect_sums else (self.mesh.size, 1), dtype=jnp.float32),
                sh_2d,
            )
            self._epoch_obj = jax.device_put(jnp.float32(0.0), rep)
            self._n_splits_acc = jax.device_put(jnp.int32(0), rep)
        else:
            self._pass_counts = jnp.zeros((self.k,), dtype=jnp.float32)
            self._pass_sums = jnp.zeros(
                (self.k, self.d) if collect_sums else (1, 1), dtype=jnp.float32
            )
            self._epoch_obj = jnp.float32(0.0)
            self._n_splits_acc = jnp.int32(0)

    def _local_batch_size(self) -> int:
        return min(
            self.recipe["batch_size"],
            self.recipe["epoch_rows"][self._epoch] - self._epoch_rows_done,
        )

    def accumulate(self, x_chunk: Any) -> dict[str, Any]:
        """Accumulate a chunk of rows against the frozen current centroids (streaming API)."""
        if self._failed or self.recipe is None:
            raise RuntimeError("call begin() before accumulate()")
        arr = _to_jax_input(x_chunk)
        n_chunk = int(arr.shape[0])
        target = self._local_batch_size()
        if self._pending_n + n_chunk > target:
            raise ValueError(
                f"accumulated rows ({self._pending_n + n_chunk}) exceed logical batch ({target})"
            )

        if self._pending_n == 0:
            self._pending_sums = jnp.zeros((self.k, self.d), dtype=jnp.float32)
            self._pending_counts = jnp.zeros((self.k,), dtype=jnp.float32)
            self._pending_obj = jnp.float32(0.0)

        x_assign, x_fp32 = self._prepare_rows_for_assign(arr)
        c_now = self.current_centroids()
        c_rep, c_norm = prepare_centroids_for_assignment(
            c_now, self._assignment_dtype, spherical=self.spherical
        )
        dist, labels = tiled_assign(
            x_assign,
            c_rep,
            c_norm,
            assignment_dtype=self._assignment_dtype,
            spherical=self.spherical,
            centroid_chunk_size=self.centroid_chunk_size,
            assignment_chunk_size=self._get_assignment_chunk_size(),
        )
        valid_mask = jnp.ones((n_chunk,), dtype=jnp.bool_)
        sums, counts, obj = accumulate_batch_stats(
            x_fp32, labels, dist, valid_mask, self.k, spherical=self.spherical
        )
        self._pending_sums = self._pending_sums + sums
        self._pending_counts = self._pending_counts + counts
        self._pending_obj = self._pending_obj + obj
        self._pending_n += n_chunk

        complete = self._pending_n == target
        out: dict[str, Any] = {
            "sums": self._pending_sums if complete else None,
            "counts": self._pending_counts if complete else None,
            "objective": self._pending_obj,
            "n": self._pending_n,
        }
        if self.capture_assignments and self._epoch == len(self.recipe["epoch_rows"]) - 1:
            out["labels"] = np.asarray(labels, dtype=np.int64)
        return out

    def update(self, stats: dict[str, Any]) -> None:
        """Apply one complete logical batch's statistics to the EMA state."""
        if self._failed or self.recipe is None:
            raise RuntimeError("call begin() before update()")
        expected_n = self._local_batch_size()
        if stats["n"] != expected_n:
            raise ValueError(f"expected batch of {expected_n} rows, got {stats['n']}")

        sums = jnp.asarray(stats["sums"], dtype=jnp.float32)
        counts = jnp.asarray(stats["counts"], dtype=jnp.float32)
        obj = jnp.asarray(stats["objective"], dtype=jnp.float32)

        alpha = float(self._alphas[self._step])
        decay = float(self._decays[self._step])

        self._pass_counts = self._pass_counts + counts
        is_last = self._epoch == len(self.recipe["epoch_rows"]) - 1
        if is_last and self.finalization in ("last_epoch_mean", "none"):
            self._pass_sums = self._pass_sums + sums
        self._epoch_obj = self._epoch_obj + obj

        self._centroids, self._usage = ema_update_step(
            self._centroids,
            self._usage,
            sums,
            counts,
            alpha,
            decay,
            replace_usage=(alpha == 1.0),
        )
        if self.track_slow_ema:
            self._slow_centroids, self._slow_usage = ema_update_step(
                self._slow_centroids,
                self._slow_usage,
                sums,
                counts,
                self._slow_alpha,
                1.0 - self._slow_alpha,
                replace_usage=False,
            )

        # Advance PRNG unconditionally per step so streaming matches _train_rows exactly.
        self._rng_key, subkey = jax.random.split(self._rng_key)
        if (self._step + 1) % CHECK_UNUSED_EVERY == 0 and self._unused_threshold > 0.0:
            (
                self._centroids,
                self._usage,
                self._slow_centroids,
                self._slow_usage,
                n_sp,
            ) = revive_dead_clusters(
                self._centroids,
                self._usage,
                subkey,
                unused_threshold=self._unused_threshold,
                split_epsilon=SPLIT_EPSILON,
                assignment_dtype=self._assignment_dtype,
                slow_centroids=self._slow_centroids if self.track_slow_ema else None,
                slow_usage=self._slow_usage if self.track_slow_ema else None,
            )
            self.n_splits += int(n_sp)

        self._step += 1
        self._epoch_rows_done += expected_n
        self._pending_sums = self._pending_counts = self._pending_obj = None
        self._pending_n = 0

    def end_epoch(self) -> dict[str, Any]:
        """Complete one epoch and record moving-pass statistics."""
        if self._failed or self.recipe is None:
            raise RuntimeError("call begin() before end_epoch()")
        rows = self.recipe["epoch_rows"][self._epoch]
        if self._epoch_rows_done != rows:
            raise RuntimeError(
                f"epoch {self._epoch} incomplete: got {self._epoch_rows_done} of {rows} rows"
            )
        pass_counts_np = _host_gather(self._pass_counts).astype(np.float64)
        count_sq = float(np.dot(pass_counts_np, pass_counts_np))
        obj_val = float(_host_gather(self._epoch_obj))
        splits_acc = int(_host_gather(self._n_splits_acc)) if self._n_splits_acc is not None else 0
        if splits_acc > 0:
            self.n_splits += splits_acc
        stat = {
            "obj": obj_val,
            "time": time.perf_counter() - self._start_time,
            "imbalance_factor": self.k * count_sq / (rows * rows),
            "nsplit": self.n_splits - self._splits_before,
        }
        self.iteration_stats.append(stat)
        if self.verbose:
            print(
                f"  Epoch {self._epoch + 1}/{len(self.recipe['epoch_rows'])} "
                f"({stat['time']:.2f} s): objective={stat['obj']:.6g}, "
                f"imbalance={stat['imbalance_factor']:.3f}, splits={stat['nsplit']}",
                flush=True,
            )
        self._epoch += 1
        if self._epoch < len(self.recipe["epoch_rows"]):
            self._start_epoch()
        return stat

    def finalize(self) -> jax.Array:
        """Compute final centroids after all epochs complete."""
        if self._failed:
            raise RuntimeError("create a new object after execution failure")
        if self.centroids is not None:
            return self.centroids
        if self.recipe is None or self._epoch < len(self.recipe["epoch_rows"]):
            raise RuntimeError("complete all epochs before finalize()")

        c_ema = _host_gather(self._centroids).astype(np.float32)
        if self.finalization in ("last_epoch_mean", "none"):
            pass_counts = _host_gather(self._pass_counts).astype(np.float64)
            pass_sums = _host_gather(self._pass_sums).astype(np.float64)
            nonempty = pass_counts > 0
            closing = c_ema.copy()
            if np.any(nonempty):
                closing[nonempty] = (pass_sums[nonempty] / pass_counts[nonempty, None]).astype(
                    np.float32
                )
            if self.spherical:
                closing = normalize_rows_numpy(closing)
            self.last_epoch_centroids = jnp.asarray(closing, dtype=jnp.float32)

        if self.track_slow_ema:
            sc = _host_gather(self._slow_centroids).astype(np.float32)
            if self.spherical:
                sc = normalize_rows_numpy(sc)
            self.slow_ema_centroids = jnp.asarray(sc, dtype=jnp.float32)

        if self.finalization == "last_epoch_mean":
            self.centroids = self.last_epoch_centroids
        elif self.finalization == "slow_ema":
            self.centroids = self.slow_ema_centroids
        else:
            final_ema = normalize_rows_numpy(c_ema) if self.spherical else c_ema
            self.centroids = jnp.asarray(final_ema, dtype=jnp.float32)

        self.obj = np.asarray([s["obj"] for s in self.iteration_stats], dtype=np.float64)
        self._centroids = self._usage = None
        self._slow_centroids = self._slow_usage = None
        self._pass_counts = self._pass_sums = None
        return self.centroids

    def _get_compiled_step_fn(self, collect_pass_sums: bool):
        common_kwargs = dict(
            assignment_dtype=self._assignment_dtype,
            spherical=self.spherical,
            centroid_chunk_size=self.centroid_chunk_size,
            assignment_chunk_size=self._get_assignment_chunk_size(),
            unused_threshold=self._unused_threshold,
            split_epsilon=SPLIT_EPSILON,
            collect_pass_sums=collect_pass_sums,
            has_slow_ema=self.track_slow_ema,
        )
        if self._resolved_sharding == "replicated":
            return make_replicated_train_step_fn(self.mesh, k=self.k, **common_kwargs)
        if self._resolved_sharding == "sharded":
            return make_sharded_train_step_fn(
                self.mesh,
                global_k=self.k,
                k_local=self._k_local,
                **common_kwargs,
            )
        return None

    def train(
        self,
        x: Any,
        init_centroids: Any = None,
    ) -> tuple[jax.Array, np.ndarray | None]:
        """Train E-means on ``x`` and return ``(centroids, last_pass_labels)``."""
        if self._failed or self.recipe is not None:
            raise RuntimeError("create a new object for another run or after failure")

        keep = self._training_subset(len(x))
        if keep is not None:
            _, sampled_labels = self._train_rows(x[keep], init_centroids=init_centroids)
            if sampled_labels is not None:
                labels = np.full(len(x), -1, dtype=np.int64)
                labels[keep] = np.asarray(sampled_labels, dtype=np.int64)
                self.assignments = labels
            return self.centroids, self.assignments
        return self._train_rows(x, init_centroids=init_centroids)

    def _train_rows(
        self,
        x: Any,
        init_centroids: Any = None,
    ) -> tuple[jax.Array, np.ndarray | None]:
        x_jax = _to_jax_input(x)
        n, d = int(x_jax.shape[0]), int(x_jax.shape[1])
        if d != self.d:
            raise ValueError(f"expected dimension {self.d}, got {d}")
        if n < self.k:
            raise ValueError(f"dataset size ({n}) must be >= k ({self.k})")

        if init_centroids is None:
            if n == self.k:
                init_raw = x_jax
            else:
                perm = np.random.RandomState(self.seed).permutation(n)[: self.k]
                init_raw = x_jax[jnp.asarray(perm)]
            if self.quantizer is not None:
                _, init_c = self._prepare_rows_for_assign(init_raw)
            else:
                init_c = init_raw.astype(jnp.float32)
        else:
            init_c = jnp.asarray(init_centroids, dtype=jnp.float32)

        self.begin(n, init_c, input_dtype=x_jax.dtype)
        batch_size = self.recipe["batch_size"]
        n_devs = int(self.mesh.size) if (self.mesh is not None and self._resolved_sharding != "none") else 1
        # Fixed padded batch size guarantees zero XLA recompilation even on remainder batches.
        b_padded = ((batch_size + n_devs - 1) // n_devs) * n_devs

        if self._resolved_sharding in ("replicated", "sharded"):
            row_sharding = NamedSharding(self.mesh, P("devices", None))
            mask_sharding = NamedSharding(self.mesh, P("devices"))
        else:
            row_sharding = mask_sharding = None

        assignments = np.full(n, -1, dtype=np.int64) if self.capture_assignments else None

        # Keep a single copy of x_jax and run full-epoch XLA fori_loop when quantizer is None.
        n_epochs = len(self.recipe["epoch_rows"])
        step_fns: dict[bool, Any] = {}
        epoch_fns: dict[tuple[bool, bool], Any] = {}

        if self.quantizer is None:
            use_spmd = self._resolved_sharding in ("replicated", "sharded")
            data_sharded = False
            if use_spmd:
                n_bytes = int(x_jax.size) * int(x_jax.dtype.itemsize)
                data_sharded = n_bytes > (2 << 30)
                if data_sharded:
                    pad_n = (n_devs - (n % n_devs)) % n_devs
                    x_res = jnp.pad(x_jax, ((0, pad_n), (0, 0))) if pad_n else x_jax
                    target_sh = NamedSharding(self.mesh, P("devices", None))
                    if getattr(x_res, "sharding", None) != target_sh:
                        x_res = jax.device_put(x_res, target_sh)
                    n_local_pad = x_res.shape[0] // n_devs
                else:
                    target_sh = NamedSharding(self.mesh, P())
                    x_res = (
                        x_jax
                        if getattr(x_jax, "sharding", None) == target_sh
                        else jax.device_put(x_jax, target_sh)
                    )
                    n_local_pad = n
            else:
                x_res = x_jax
                n_local_pad = n

            try:
                for epoch, rows in enumerate(self.recipe["epoch_rows"]):
                    is_last = epoch == n_epochs - 1
                    collect_sums = is_last and self.finalization in ("last_epoch_mean", "none")
                    capture_lbl = bool(assignments is not None and is_last)
                    n_steps = (rows + batch_size - 1) // batch_size

                    if use_spmd and data_sharded:
                        # Shard-local permutation per device for >2 GiB datasets (Section M.1).
                        b_local = b_padded // n_devs
                        b_idx_shards = np.zeros((n_steps, n_devs, b_local), dtype=np.int32)
                        b_mask_shards = np.zeros((n_steps, n_devs, b_local), dtype=bool)
                        global_orders = []
                        for r_id in range(n_devs):
                            valid_r = max(0, min(n_local_pad, n - r_id * n_local_pad))
                            loc_ord = np.random.RandomState(
                                epoch_seed(self.seed + r_id, epoch)
                            ).permutation(valid_r)
                            take_r = min(valid_r, (rows + n_devs - 1) // n_devs)
                            loc_ord = loc_ord[:take_r]
                            global_orders.append(r_id * n_local_pad + loc_ord)
                            for s in range(n_steps):
                                a = s * b_local
                                b = min(a + b_local, take_r)
                                if b > a:
                                    b_idx_shards[s, r_id, : b - a] = loc_ord[a:b]
                                    b_mask_shards[s, r_id, : b - a] = True
                        b_idx_np = b_idx_shards.reshape(n_steps, b_padded)
                        b_mask_np = b_mask_shards.reshape(n_steps, b_padded)
                    elif self._platform == "tpu" and n > 16_384:
                        # On TPU at scale, permute on-device to avoid ~35ms/epoch CPU permutation.
                        b_idx_j, b_mask_j = build_epoch_batches_jax(
                            jax.random.PRNGKey(epoch_seed(self.seed, epoch)),
                            n=n,
                            rows=rows,
                            batch_size=batch_size,
                            b_padded=b_padded,
                        )
                        b_idx_np = b_mask_np = None
                    else:
                        order = np.random.RandomState(epoch_seed(self.seed, epoch)).permutation(n)
                        b_idx_np = np.zeros((n_steps, b_padded), dtype=np.int32)
                        b_mask_np = np.zeros((n_steps, b_padded), dtype=bool)
                        full_steps = rows // batch_size
                        if full_steps > 0 and batch_size == b_padded:
                            b_idx_np[:full_steps] = order[: full_steps * batch_size].reshape(
                                full_steps, batch_size
                            )
                            b_mask_np[:full_steps] = True
                            rem_start = full_steps * batch_size
                            if rem_start < rows:
                                rem = rows - rem_start
                                b_idx_np[full_steps, :rem] = order[rem_start:rows]
                                b_mask_np[full_steps, :rem] = True
                        else:
                            for s in range(n_steps):
                                st = s * batch_size
                                en = min(st + batch_size, rows)
                                ln = en - st
                                b_idx_np[s, :ln] = order[st:en]
                                b_mask_np[s, :ln] = True

                    s_end = self._step + n_steps
                    ep_alphas = jnp.asarray(self._alphas[self._step : s_end], dtype=jnp.float32)
                    ep_decays = jnp.asarray(self._decays[self._step : s_end], dtype=jnp.float32)
                    ep_revives = jnp.asarray(
                        ((np.arange(self._step, s_end) + 1) % CHECK_UNUSED_EVERY == 0)
                        & (self._unused_threshold > 0.0),
                        dtype=jnp.bool_,
                    )
                    slow_alpha = jnp.float32(self._slow_alpha)

                    if use_spmd:
                        key_fn = (collect_sums, capture_lbl)
                        if key_fn not in epoch_fns:
                            common_ep = dict(
                                assignment_dtype=self._assignment_dtype,
                                spherical=self.spherical,
                                centroid_chunk_size=self.centroid_chunk_size,
                                assignment_chunk_size=self._get_assignment_chunk_size(),
                                unused_threshold=self._unused_threshold,
                                split_epsilon=SPLIT_EPSILON,
                                collect_pass_sums=collect_sums,
                                has_slow_ema=self.track_slow_ema,
                                capture_labels=capture_lbl,
                                data_sharded=data_sharded,
                            )
                            if self._resolved_sharding == "replicated":
                                epoch_fns[key_fn] = make_replicated_epoch_fn(
                                    self.mesh, k=self.k, **common_ep
                                )
                            else:
                                epoch_fns[key_fn] = make_sharded_epoch_fn(
                                    self.mesh,
                                    global_k=self.k,
                                    k_local=self._k_local,
                                    **common_ep,
                                )
                        rep = NamedSharding(self.mesh, P())
                        b_sh = NamedSharding(self.mesh, P(None, "devices"))
                        if b_idx_np is not None:
                            b_idx_j = jax.device_put(b_idx_np, b_sh)
                            b_mask_j = jax.device_put(b_mask_np, b_sh)
                        else:
                            b_idx_j = jax.device_put(b_idx_j, b_sh)
                            b_mask_j = jax.device_put(b_mask_j, b_sh)
                        (
                            self._centroids,
                            self._usage,
                            self._pass_counts,
                            self._pass_sums,
                            self._epoch_obj,
                            self._n_splits_acc,
                            self._slow_centroids,
                            self._slow_usage,
                            self._rng_key,
                            lbl_buf,
                        ) = epoch_fns[key_fn](
                            x_res,
                            b_idx_j,
                            b_mask_j,
                            self._centroids,
                            self._usage,
                            self._pass_counts,
                            self._pass_sums,
                            self._epoch_obj,
                            self._n_splits_acc,
                            jax.device_put(ep_alphas, rep),
                            jax.device_put(ep_decays, rep),
                            jax.device_put(ep_revives, rep),
                            jax.device_put(self._rng_key, rep),
                            self._slow_centroids,
                            self._slow_usage,
                            jax.device_put(slow_alpha, rep),
                        )
                    else:
                        (
                            self._centroids,
                            self._usage,
                            self._pass_counts,
                            self._pass_sums,
                            self._epoch_obj,
                            self._n_splits_acc,
                            self._slow_centroids,
                            self._slow_usage,
                            self._rng_key,
                            lbl_buf,
                        ) = jit_train_epoch(
                            x_res,
                            jnp.asarray(b_idx_np) if b_idx_np is not None else b_idx_j,
                            jnp.asarray(b_mask_np) if b_mask_np is not None else b_mask_j,
                            self._centroids,
                            self._usage,
                            self._pass_counts,
                            self._pass_sums,
                            self._epoch_obj,
                            self._n_splits_acc,
                            ep_alphas,
                            ep_decays,
                            ep_revives,
                            self._rng_key,
                            self._slow_centroids,
                            self._slow_usage,
                            slow_alpha,
                            k=self.k,
                            assignment_dtype=self._assignment_dtype,
                            spherical=self.spherical,
                            centroid_chunk_size=self.centroid_chunk_size,
                            assignment_chunk_size=self._get_assignment_chunk_size(),
                            unused_threshold=self._unused_threshold,
                            split_epsilon=SPLIT_EPSILON,
                            collect_pass_sums=collect_sums,
                            has_slow_ema=self.track_slow_ema,
                            capture_labels=capture_lbl,
                        )

                    if capture_lbl:
                        lbl_np = _host_gather(lbl_buf)
                        if use_spmd and data_sharded:
                            b_local = b_padded // n_devs
                            lbl_s = lbl_np.reshape(n_steps, n_devs, b_local)
                            m_s = b_mask_np.reshape(n_steps, n_devs, b_local)
                            idx_s = b_idx_np.reshape(n_steps, n_devs, b_local)
                            for r_id in range(n_devs):
                                valid_r = m_s[:, r_id, :]
                                g_ids = r_id * n_local_pad + idx_s[:, r_id, :][valid_r]
                                valid_g = g_ids < n
                                assignments[g_ids[valid_g]] = lbl_s[:, r_id, :][valid_r][valid_g]
                        else:
                            if b_idx_np is None:
                                b_idx_np = _host_gather(b_idx_j)
                                b_mask_np = _host_gather(b_mask_j)
                            flat_mask = b_mask_np.ravel()
                            assignments[b_idx_np.ravel()[flat_mask]] = lbl_np.ravel()[flat_mask]

                    self._step = s_end
                    self._epoch_rows_done = rows
                    self.end_epoch()
                self.finalize()
            except BaseException:
                self._failed = True
                self.assignments = None
                raise

            self.assignments = assignments
            return self.centroids, self.assignments

        try:
            for epoch, rows in enumerate(self.recipe["epoch_rows"]):
                is_last = epoch == n_epochs - 1
                collect_sums = is_last and self.finalization in ("last_epoch_mean", "none")
                if self._resolved_sharding in ("replicated", "sharded"):
                    if collect_sums not in step_fns:
                        step_fns[collect_sums] = self._get_compiled_step_fn(collect_sums)
                    step_fn = step_fns[collect_sums]

                order = np.random.RandomState(epoch_seed(self.seed, epoch)).permutation(n)

                for begin in range(0, rows, batch_size):
                    end = min(begin + batch_size, rows)
                    cur_len = end - begin
                    idx_np = order[begin:end]
                    idx_jax = jnp.asarray(idx_np)

                    x_raw_batch = x_jax[idx_jax]
                    x_a_batch, x_f_batch = self._prepare_rows_for_assign(x_raw_batch)
                    if cur_len < b_padded:
                        pad = b_padded - cur_len
                        x_a_batch = jnp.pad(x_a_batch, ((0, pad), (0, 0)))
                        x_f_batch = jnp.pad(x_f_batch, ((0, pad), (0, 0)))
                        valid_mask = jnp.concatenate(
                            [
                                jnp.ones((cur_len,), dtype=jnp.bool_),
                                jnp.zeros((pad,), dtype=jnp.bool_),
                            ]
                        )
                    else:
                        valid_mask = jnp.ones((b_padded,), dtype=jnp.bool_)

                    if row_sharding is not None:
                        x_a_batch = jax.device_put(x_a_batch, row_sharding)
                        x_f_batch = jax.device_put(x_f_batch, row_sharding)
                        valid_mask = jax.device_put(valid_mask, mask_sharding)

                    alpha = jnp.float32(self._alphas[self._step])
                    decay = jnp.float32(self._decays[self._step])
                    do_revive = jnp.bool_(
                        ((self._step + 1) % CHECK_UNUSED_EVERY == 0)
                        and (self._unused_threshold > 0.0)
                    )
                    self._rng_key, step_key = jax.random.split(self._rng_key)
                    slow_alpha = jnp.float32(self._slow_alpha)

                    if self._resolved_sharding in ("replicated", "sharded"):
                        (
                            self._centroids,
                            self._usage,
                            self._pass_counts,
                            self._pass_sums,
                            self._epoch_obj,
                            self._n_splits_acc,
                            self._slow_centroids,
                            self._slow_usage,
                            labels_out,
                        ) = step_fn(
                            x_a_batch,
                            x_f_batch,
                            valid_mask,
                            self._centroids,
                            self._usage,
                            self._pass_counts,
                            self._pass_sums,
                            self._epoch_obj,
                            self._n_splits_acc,
                            alpha,
                            decay,
                            do_revive,
                            step_key,
                            self._slow_centroids,
                            self._slow_usage,
                            slow_alpha,
                        )
                    else:
                        (
                            self._centroids,
                            self._usage,
                            self._pass_counts,
                            self._pass_sums,
                            self._epoch_obj,
                            self._n_splits_acc,
                            self._slow_centroids,
                            self._slow_usage,
                            labels_out,
                        ) = jit_train_step(
                            x_a_batch,
                            x_f_batch,
                            valid_mask,
                            self._centroids,
                            self._usage,
                            self._pass_counts,
                            self._pass_sums,
                            self._epoch_obj,
                            self._n_splits_acc,
                            alpha,
                            decay,
                            do_revive,
                            step_key,
                            self._slow_centroids,
                            self._slow_usage,
                            slow_alpha,
                            k=self.k,
                            assignment_dtype=self._assignment_dtype,
                            spherical=self.spherical,
                            centroid_chunk_size=self.centroid_chunk_size,
                            assignment_chunk_size=self._get_assignment_chunk_size(),
                            unused_threshold=self._unused_threshold,
                            split_epsilon=SPLIT_EPSILON,
                            collect_pass_sums=collect_sums,
                            has_slow_ema=self.track_slow_ema,
                        )

                    if assignments is not None and is_last:
                        assignments[idx_np] = np.asarray(labels_out[:cur_len], dtype=np.int64)

                    self._step += 1
                    self._epoch_rows_done += cur_len

                self.end_epoch()
            self.finalize()
        except BaseException:
            self._failed = True
            self.assignments = None
            raise

        self.assignments = assignments
        return self.centroids, self.assignments

    def assign(self, x: Any) -> tuple[jax.Array, jax.Array]:
        """Assign vectors in ``x`` to their nearest trained centroids."""
        if self._failed or self.centroids is None:
            raise RuntimeError("train() or finalize() must complete before assign()")
        x_jax = _to_jax_input(x)
        x_assign, _ = self._prepare_rows_for_assign(x_jax)
        chunk_sz = self._get_assignment_chunk_size()

        if self._resolved_sharding == "sharded" and self.mesh is not None:
            if self._sharded_assign_fn is None:
                self._sharded_assign_fn = make_sharded_assign_fn(
                    self.mesh,
                    k_local=self._k_local,
                    assignment_dtype=self._assignment_dtype,
                    spherical=self.spherical,
                    centroid_chunk_size=self.centroid_chunk_size,
                    assignment_chunk_size=chunk_sz,
                )
            c_sharded = jax.device_put(
                self.centroids, NamedSharding(self.mesh, P("devices", None))
            )
            rep = NamedSharding(self.mesh, P())
            dists, lbls = [], []
            for begin in range(0, int(x_assign.shape[0]), chunk_sz):
                end = min(begin + chunk_sz, int(x_assign.shape[0]))
                xb = jax.device_put(x_assign[begin:end], rep)
                d_c, l_c = self._sharded_assign_fn(xb, c_sharded)
                dists.append(d_c)
                lbls.append(l_c)
            return jnp.concatenate(dists, axis=0), jnp.concatenate(lbls, axis=0)

        if self._resolve_backend_name() == "pallas":
            d_out, l_out = pallas_assign_tpu(
                x_assign,
                self.centroids,
                assignment_dtype=self._assignment_dtype,
                spherical=self.spherical,
            )
            if self.spherical:
                d_out = -0.5 * d_out
            return d_out, l_out

        return jit_assign_batch(
            x_assign,
            self.centroids,
            assignment_dtype=self._assignment_dtype,
            spherical=self.spherical,
            centroid_chunk_size=self.centroid_chunk_size,
            assignment_chunk_size=chunk_sz,
        )


class DistributedEmeans(Emeans):
    """Data-parallel E-means with replicated centroids across TPU/GPU devices."""

    def __init__(self, d: int, k: int, *args: Any, **kwargs: Any):
        kwargs.setdefault("sharding", "replicated")
        super().__init__(d, k, *args, **kwargs)


class ShardedEmeans(Emeans):
    """Centroid-sharded E-means for large cluster counts across TPU/GPU devices."""

    def __init__(self, d: int, k: int, *args: Any, **kwargs: Any):
        kwargs.setdefault("sharding", "sharded")
        super().__init__(d, k, *args, **kwargs)


class IVFEmeans(Emeans):
    """E-means with approximate IVF-Flat assignment for millions of clusters (Section 3.4)."""

    def __init__(
        self,
        d: int,
        k: int,
        *args: Any,
        nlist: int = 256,
        nprobe: int = 4,
        coarse_niter: int = 10,
        rebuild_period: int = 1,
        **kwargs: Any,
    ):
        if kwargs.get("spherical", False):
            raise ValueError("IVFEmeans supports Euclidean mode only (spherical=False)")
        kwargs.setdefault("sharding", "none")
        super().__init__(d, k, *args, **kwargs)
        if not (1 <= nprobe <= nlist <= self.k):
            raise ValueError("require 1 <= nprobe <= nlist <= k")
        if coarse_niter < 1 or rebuild_period < 1:
            raise ValueError("coarse_niter and rebuild_period must be >= 1")
        self.nlist = int(nlist)
        self.nprobe = int(nprobe)
        self.coarse_niter = int(coarse_niter)
        self.rebuild_period = int(rebuild_period)
        self._ivf: IndexIVFFlat | None = None

    def begin(self, global_n: int, init_centroids: Any, *, input_dtype: Any = jnp.float32) -> None:
        super().begin(global_n, init_centroids, input_dtype=input_dtype)
        self._ivf = IndexIVFFlat.train_coarse(
            self._centroids,
            self.nlist,
            niter=self.coarse_niter,
            nprobe=self.nprobe,
            seed=self.seed,
            assignment_dtype=self._assignment_dtype,
        )
        self._ivf.add(self._centroids)
        self.recipe.update(index_factory=f"IVF{self.nlist},Flat", nprobe=self.nprobe)

    def _train_rows(self, x: Any, init_centroids: Any = None) -> tuple[jax.Array, np.ndarray | None]:
        x_jax = _to_jax_input(x)
        n, d = int(x_jax.shape[0]), int(x_jax.shape[1])
        if d != self.d:
            raise ValueError(f"expected dimension {self.d}, got {d}")
        if init_centroids is None:
            perm = np.random.RandomState(self.seed).permutation(n)[: self.k]
            init_c = x_jax[jnp.asarray(perm)].astype(jnp.float32)
        else:
            init_c = jnp.asarray(init_centroids, dtype=jnp.float32)

        self.begin(n, init_c, input_dtype=x_jax.dtype)
        batch_size = self.recipe["batch_size"]
        assignments = np.full(n, -1, dtype=np.int64) if self.capture_assignments else None
        n_epochs = len(self.recipe["epoch_rows"])

        try:
            for epoch, rows in enumerate(self.recipe["epoch_rows"]):
                is_last = epoch == n_epochs - 1
                order = np.random.RandomState(epoch_seed(self.seed, epoch)).permutation(n)
                for begin in range(0, rows, batch_size):
                    end = min(begin + batch_size, rows)
                    idx_np = order[begin:end]
                    xb = x_jax[jnp.asarray(idx_np)].astype(jnp.float32)
                    if self._step % self.rebuild_period == 0:
                        self._ivf.add(self._centroids)
                    dist, labels = self._ivf.search_1nn(xb)
                    valid_mask = jnp.ones((len(xb),), dtype=jnp.bool_)
                    sums, counts, obj = accumulate_batch_stats(
                        xb, labels, dist, valid_mask, self.k, spherical=False
                    )
                    self.update(
                        {"sums": sums, "counts": counts, "objective": obj, "n": len(xb)}
                    )
                    if assignments is not None and is_last:
                        assignments[idx_np] = np.asarray(labels, dtype=np.int64)
                self.end_epoch()
            self.finalize()
        except BaseException:
            self._failed = True
            self.assignments = None
            raise

        self.assignments = assignments
        return self.centroids, self.assignments

    def assign(self, x: Any) -> tuple[jax.Array, jax.Array]:
        if self._failed or self.centroids is None:
            raise RuntimeError("train() must complete before assign()")
        x_jax = _to_jax_input(x).astype(jnp.float32)
        if self._ivf is None:
            return super().assign(x_jax)
        self._ivf.add(self.centroids)
        return self._ivf.search_1nn(x_jax)


class NumpyEmeans(_EmeansSharedMixin):
    """CPU FP32 E-means with Faiss (if installed) or chunked NumPy BLAS assignment."""

    def __init__(
        self,
        d: int,
        k: int,
        nepochs: float = 5,
        batch_size: int | None = None,
        alpha0: float | None = None,
        batch_law: str = "auto",
        seed: int = 1234,
        verbose: bool = False,
        assignment_chunk_size: int | None = None,
        capture_assignments: bool = True,
        spherical: bool = False,
        *,
        finalization: Literal["last_epoch_mean", "slow_ema", "none"] = "last_epoch_mean",
        slow_ema_alpha_factor: float = 0.25,
        slow_ema_halflife: float | None = None,
        track_slow_ema: bool = False,
        unused_threshold: float | None = None,
        max_points_per_centroid: int | None = None,
    ):
        self._init_common(
            d=d,
            k=k,
            nepochs=nepochs,
            batch_size=batch_size,
            alpha0=alpha0,
            batch_law=batch_law,
            seed=seed,
            verbose=verbose,
            assignment_chunk_size=assignment_chunk_size,
            centroid_chunk_size=4096,
            capture_assignments=capture_assignments,
            spherical=spherical,
            finalization=finalization,
            slow_ema_alpha_factor=slow_ema_alpha_factor,
            slow_ema_halflife=slow_ema_halflife,
            track_slow_ema=track_slow_ema,
            unused_threshold=unused_threshold,
            max_points_per_centroid=max_points_per_centroid,
        )
        self._centroids: np.ndarray | None = None
        self._usage: np.ndarray | None = None
        self._slow_centroids: np.ndarray | None = None
        self._slow_usage: np.ndarray | None = None
        self._pass_counts: np.ndarray | None = None
        self._pass_sums: np.ndarray | None = None
        self._objective: float = 0.0
        self._step: int = 0
        self._epoch: int = 0
        self._epoch_rows_done: int = 0
        self._splits_before: int = 0
        self._n: int = 0
        self._start_time: float = 0.0
        self._split_rng: np.random.RandomState | None = None
        self._pending_stats: dict[str, Any] | None = None
        self._batch_stats: np.ndarray | None = None
        self._slow_alpha: float = 0.0

        try:
            import faiss  # type: ignore

            self._faiss = faiss
        except ImportError:
            self._faiss = None

    def _get_assignment_chunk_size(self) -> int:
        return self.assignment_chunk_size or 65536

    def _assign_rows(self, x: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._faiss is not None:
            if self.spherical:
                sim, lbl = self._faiss.knn(
                    x, centroids, 1, metric=self._faiss.METRIC_INNER_PRODUCT
                )
                return -2.0 * sim.ravel(), lbl.ravel()
            dist, lbl = self._faiss.knn(x, centroids, 1)
            return dist.ravel(), lbl.ravel()

        c_norm = np.einsum("ij,ij->i", centroids, centroids)
        dots = x @ centroids.T
        if self.spherical:
            lbl = np.argmax(dots, axis=1)
            sim = dots[np.arange(len(x)), lbl]
            return (-2.0 * sim).astype(np.float32), lbl.astype(np.int64)
        x_norm = np.einsum("ij,ij->i", x, x)
        sq = x_norm[:, None] + c_norm[None, :] - 2.0 * dots
        lbl = np.argmin(sq, axis=1)
        dist = np.maximum(sq[np.arange(len(x)), lbl], 0.0)
        return dist.astype(np.float32), lbl.astype(np.int64)

    def current_centroids(self) -> np.ndarray:
        if self._failed:
            raise RuntimeError("create a new object after execution failure")
        if self._centroids is None:
            return self.centroids
        return normalize_rows_numpy(self._centroids) if self.spherical else self._centroids.copy()

    def begin(self, global_n: int, init_centroids: Any) -> None:
        if self._failed or self.recipe is not None:
            raise RuntimeError("create a new object for another run or after failure")
        n = int(global_n)
        centroids = _to_numpy_f32(init_centroids).copy()
        if centroids.shape != (self.k, self.d):
            raise ValueError(f"init_centroids must have shape ({self.k}, {self.d})")
        if self.spherical:
            centroids = normalize_rows_numpy(centroids)
        self._centroids = centroids
        self._usage = np.full(self.k, INIT_USAGE, dtype=np.float32)
        self._slow_centroids = centroids.copy() if self.track_slow_ema else None
        self._slow_usage = self._usage.copy() if self.track_slow_ema else None
        self._batch_stats = np.empty((self.k, self.d + 1), dtype=np.float32)
        self._split_rng = np.random.RandomState(self.seed)
        self.recipe = resolve_run_recipe(
            n=n,
            d=self.d,
            k=self.k,
            nepochs=self.nepochs,
            batch_law=self.batch_law,
            batch_size=self.batch_size,
            alpha0=self.alpha0,
            unused_threshold=self.unused_threshold,
            seed=self.seed,
            backend="faiss" if self._faiss is not None else "numpy",
            assignment_chunk_size=self._get_assignment_chunk_size(),
        )
        self._slow_alpha = _compute_slow_alpha(
            self.recipe["alpha0"],
            slow_ema_alpha_factor=self.slow_ema_alpha_factor,
            slow_ema_halflife=self.slow_ema_halflife,
        )
        self._n = n
        self._step = self._epoch = 0
        self.iteration_stats = []
        self._start_epoch()
        self._start_time = time.perf_counter()

    def _start_epoch(self) -> None:
        self._epoch_rows_done = 0
        self._splits_before = self.n_splits
        self._pass_counts = np.zeros(self.k, dtype=np.float64)
        self._objective = 0.0
        is_last = self._epoch == len(self.recipe["epoch_rows"]) - 1
        self._pass_sums = np.zeros_like(self._centroids) if is_last else None

    def _revive_unused(self) -> int:
        if self._unused_threshold <= 0.0:
            return 0
        total = self._usage.sum(dtype=np.float32)
        threshold = np.divide(
            np.multiply(total, np.float32(self._unused_threshold), dtype=np.float32),
            np.float32(self.k),
            dtype=np.float32,
        )
        unused = self._usage < threshold
        donors = (~unused) & (self._usage > 0)
        nsplit = min(int(unused.sum()), int(donors.sum()))
        if nsplit == 0:
            return 0
        uniform = np.maximum(
            self._split_rng.random_sample(self.k), np.finfo("float64").tiny
        )
        keys = np.full(self.k, -np.inf)
        keys[donors] = np.log(self._usage[donors]) - np.log(-np.log(uniform[donors]))
        source = np.argsort(keys)[-nsplit:][::-1]
        target = np.flatnonzero(unused)[:nsplit]

        sign = np.ones(self.d, dtype=np.float32)
        sign[1::2] = -1.0
        offset = np.float32(SPLIT_EPSILON) * sign

        def _split(c_arr: np.ndarray, u_arr: np.ndarray) -> None:
            c = c_arr[source]
            donor_c = c * (1.0 - offset)
            child_c = c * (1.0 + offset)
            collapsed = (donor_c == child_c).all(axis=1)
            if np.any(collapsed):
                val = child_c[:, 0]
                nbr = np.nextafter(val, np.float32(np.inf))
                nbr = np.where(np.isfinite(nbr), nbr, np.nextafter(val, np.float32(-np.inf)))
                child_c[:, 0] = np.where(collapsed, nbr, val)
            half_u = u_arr[source] / 2.0
            u_arr[source] = half_u
            c_arr[source] = donor_c
            u_arr[target] = half_u
            c_arr[target] = child_c

        _split(self._centroids, self._usage)
        if self.track_slow_ema:
            _split(self._slow_centroids, self._slow_usage)
        self.n_splits += nsplit
        return nsplit

    def accumulate(self, x: Any) -> dict[str, Any]:
        x32 = _to_numpy_f32(x)
        n = len(x32)
        target = min(
            self.recipe["batch_size"],
            self.recipe["epoch_rows"][self._epoch] - self._epoch_rows_done,
        )
        pending_n = 0 if self._pending_stats is None else self._pending_stats["n"]
        if pending_n == 0:
            self._batch_stats.fill(0.0)
            self._batch_obj = 0.0
            self._batch_centroids = self.current_centroids()
        sums = self._batch_stats[:, :-1]
        counts = self._batch_stats[:, -1]
        chunk_sz = self.recipe["assignment_chunk_size"]
        labels_all = np.empty(n, dtype=np.int64)
        for begin in range(0, n, chunk_sz):
            end = min(begin + chunk_sz, n)
            rows = x32[begin:end]
            dist, lbl = self._assign_rows(rows, self._batch_centroids)
            labels_all[begin:end] = lbl
            if self.spherical:
                self._batch_obj += 2.0 * len(rows)
            self._batch_obj += float(dist.sum(dtype=np.float64))
            counts += np.bincount(lbl, minlength=self.k)
            np.add.at(sums, lbl, rows)
        total_n = pending_n + n
        complete = total_n == target or total_n == 0
        stats = {
            "sums": sums if complete else None,
            "counts": counts if complete else None,
            "objective": self._batch_obj,
            "n": total_n,
            "labels": labels_all,
        }
        self._pending_stats = stats
        return stats

    def update(self, stats: dict[str, Any]) -> None:
        expected_n = min(
            self.recipe["batch_size"],
            self.recipe["epoch_rows"][self._epoch] - self._epoch_rows_done,
        )
        if stats["n"] != expected_n:
            raise ValueError(f"expected {expected_n} rows, got {stats['n']}")
        sums, counts = stats["sums"], stats["counts"]
        self._objective += float(stats["objective"])
        self._pass_counts += counts
        if self._pass_sums is not None:
            self._pass_sums += sums

        alpha = scheduled_alpha(
            self.recipe["alpha0"], self._step, self.recipe["total_steps"]
        )
        decay = 1.0 - alpha

        def _ema(c_arr: np.ndarray, u_arr: np.ndarray, a: float, d_val: float, rep: bool) -> None:
            touched = counts > 0
            if not rep:
                u_arr *= d_val
            ret = u_arr[touched] if not rep else np.zeros_like(counts[touched])
            mass = ret + a * counts[touched]
            mean = sums[touched] / counts[touched, None]
            w = a * counts[touched] / mass
            pos = c_arr[touched] + w[:, None] * (mean - c_arr[touched])
            pos[w == 1.0] = mean[w == 1.0]
            c_arr[touched] = pos
            u_arr[touched] = mass

        _ema(self._centroids, self._usage, alpha, decay, alpha == 1.0)
        if self.track_slow_ema:
            _ema(
                self._slow_centroids,
                self._slow_usage,
                self._slow_alpha,
                1.0 - self._slow_alpha,
                False,
            )

        if (self._step + 1) % CHECK_UNUSED_EVERY == 0:
            self._revive_unused()

        self._step += 1
        self._epoch_rows_done += expected_n
        self._pending_stats = None

    def end_epoch(self) -> dict[str, Any]:
        rows = self.recipe["epoch_rows"][self._epoch]
        count_sq = float(np.dot(self._pass_counts, self._pass_counts))
        stat = {
            "obj": float(self._objective),
            "time": time.perf_counter() - self._start_time,
            "imbalance_factor": self.k * count_sq / (rows * rows),
            "nsplit": self.n_splits - self._splits_before,
        }
        self.iteration_stats.append(stat)
        self._epoch += 1
        if self._epoch < len(self.recipe["epoch_rows"]):
            self._start_epoch()
        return stat

    def finalize(self) -> np.ndarray:
        if self.centroids is not None:
            return self.centroids
        nonempty = self._pass_counts > 0
        closing = self._centroids.copy()
        closing[nonempty] = self._pass_sums[nonempty] / self._pass_counts[
            nonempty, None
        ].astype(np.float32)
        if self.spherical:
            closing = normalize_rows_numpy(closing)
        self.last_epoch_centroids = np.ascontiguousarray(closing, dtype=np.float32)

        if self.track_slow_ema:
            sc = self._slow_centroids.copy()
            if self.spherical:
                sc = normalize_rows_numpy(sc)
            self.slow_ema_centroids = np.ascontiguousarray(sc, dtype=np.float32)

        if self.finalization == "last_epoch_mean":
            self.centroids = self.last_epoch_centroids
        elif self.finalization == "slow_ema":
            self.centroids = self.slow_ema_centroids
        else:
            ema_out = normalize_rows_numpy(self._centroids) if self.spherical else self._centroids.copy()
            self.centroids = np.ascontiguousarray(ema_out, dtype=np.float32)

        self.obj = np.asarray([s["obj"] for s in self.iteration_stats], dtype=np.float64)
        self._centroids = self._usage = self._batch_stats = None
        self._slow_centroids = self._slow_usage = None
        self._pass_sums = self._pass_counts = None
        return self.centroids

    def train(self, x: Any, init_centroids: Any = None) -> tuple[np.ndarray, np.ndarray | None]:
        keep = self._training_subset(len(x))
        if keep is not None:
            _, sampled = self._train_rows(x[keep], init_centroids)
            if sampled is not None:
                labels = np.full(len(x), -1, dtype=sampled.dtype)
                labels[keep] = sampled
                self.assignments = labels
            return self.centroids, self.assignments
        return self._train_rows(x, init_centroids)

    def _train_rows(self, x: Any, init_centroids: Any = None) -> tuple[np.ndarray, np.ndarray | None]:
        x32 = _to_numpy_f32(x)
        n = len(x32)
        if init_centroids is None:
            init_c = (
                x32
                if n == self.k
                else x32[np.random.RandomState(self.seed).permutation(n)[: self.k]]
            )
        else:
            init_c = _to_numpy_f32(init_centroids)
        self.begin(n, init_c)
        assignments = np.full(n, -1, dtype=np.int64) if self.capture_assignments else None
        for epoch, rows in enumerate(self.recipe["epoch_rows"]):
            order = np.random.RandomState(epoch_seed(self.seed, epoch)).permutation(n)
            for begin in range(0, rows, self.recipe["batch_size"]):
                batch_idx = order[begin : min(begin + self.recipe["batch_size"], rows)]
                stats = self.accumulate(x32[batch_idx])
                self.update(stats)
                if assignments is not None and epoch == len(self.recipe["epoch_rows"]) - 1:
                    assignments[batch_idx] = stats["labels"]
            self.end_epoch()
        self.finalize()
        self.assignments = assignments
        return self.centroids, self.assignments

    def assign(self, x: Any) -> tuple[np.ndarray, np.ndarray]:
        x32 = _to_numpy_f32(x)
        dist = np.empty(len(x32), dtype=np.float32)
        labels = np.empty(len(x32), dtype=np.int64)
        chunk = self._get_assignment_chunk_size()
        for begin in range(0, len(x32), chunk):
            end = min(begin + chunk, len(x32))
            dist[begin:end], labels[begin:end] = self._assign_rows(
                x32[begin:end], self.centroids
            )
        if self.spherical:
            dist *= -0.5
        return dist, labels
