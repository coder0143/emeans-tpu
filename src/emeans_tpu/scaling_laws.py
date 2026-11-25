"""Scaling laws, schedule calculations, and configuration for E-means.

Equations and constants follow:
"e-means: outperforming k-means (in one-tenth the epochs)"
(Bessa et al., 2026; https://arxiv.org/abs/2611.09501)
and the reference Meta FAIR implementation in faiss.contrib.e_means.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

# Epsilon in Equation 5: cosine schedule floor alpha_min = 0.1 * alpha0.
ALPHA_MIN_FACTOR: float = 0.1

# Number of logical batch updates between dead-cluster revival checks (Algorithm 1, line 9).
CHECK_UNUSED_EVERY: int = 5

# Initial EMA mass N_j (matches reference faiss.contrib.e_means._INIT_USAGE).
INIT_USAGE: float = 2.0**-16

# Relative coordinate perturbation delta for donor splits (Appendix H.1, Eq. 8).
SPLIT_EPSILON: float = 1e-4

# Revival threshold tau: revive clusters with N_j < tau * mean(N).
UNUSED_THRESHOLD: float = 0.1

# unused_threshold=None disables revival at or below this dimension (d <= 2).
NO_REVIVAL_MAX_D: int = 2

# batch_law="auto" selects "quality" for d <= 16 and "throughput" above it.
AUTO_QUALITY_MAX_D: int = 16

# Batch law B = C_B * k^b_k * n^b_n * T^b_T (Equation 7).
BATCH_LAWS: dict[str, tuple[float, float, float, float]] = {
    "throughput": (0.035134, 0.134749, 0.876473, 0.813344),
    "quality": (0.00439175, 0.134749, 0.876473, 0.813344),
}

# Step law alpha0 = C_alpha * k^a_k * B^a_B * n^a_n * T^a_T (Equation 6).
ALPHA_LAW: tuple[float, float, float, float, float] = (
    0.8244,
    -0.4617,
    0.9003,
    -0.4498,
    -0.1057,
)


def round_power_of_two(value: float) -> int:
    """Round a positive scalar to the nearest power of two."""
    if value <= 1:
        return 1
    low = 2 ** int(math.floor(math.log2(value)))
    high = 2 * low
    return low if value / low < high / value else high


def compute_alpha0(n: int, k: int, nepochs: float, batch_size: int) -> float:
    """Compute initial EMA step alpha0 from the step scaling law (Equation 6).

    Clamped to [1e-4, 1.0].
    """
    if n < 1 or k < 1 or nepochs <= 0 or batch_size < 1:
        raise ValueError("n, k, nepochs, and batch_size must be positive")
    c_alpha, a_k, a_b, a_n, a_t = ALPHA_LAW
    alpha0 = (
        c_alpha
        * (k**a_k)
        * (batch_size**a_b)
        * (n**a_n)
        * (nepochs**a_t)
    )
    return float(min(max(alpha0, 1e-4), 1.0))


def compute_batch_size(
    n: int,
    k: int,
    nepochs: float,
    batch_law: Literal["throughput", "quality"] = "throughput",
) -> int:
    """Compute the batch size B from the fitted batch scaling law (Equation 7)."""
    if batch_law not in BATCH_LAWS:
        raise ValueError(
            f"unknown batch_law {batch_law!r}; expected one of {tuple(BATCH_LAWS)} or 'auto'"
        )
    c_b, b_k, b_n, b_t = BATCH_LAWS[batch_law]
    raw_batch = c_b * (k**b_k) * (n**b_n) * (nepochs**b_t)
    batch_size = round_power_of_two(raw_batch)
    if batch_law == "throughput":
        batch_size = min(batch_size, round_power_of_two(n / 2))
    else:
        batch_size = min(batch_size, n // 2)
    return int(max(1, min(batch_size, n)))


def resolve_batch_law(batch_law: str, d: int) -> tuple[str, str]:
    """Resolve ``batch_law='auto'`` using vector dimensionality ``d``."""
    if batch_law != "auto":
        if batch_law not in BATCH_LAWS:
            raise ValueError(
                f"unknown batch_law {batch_law!r}; expected 'auto', 'throughput', or 'quality'"
            )
        return batch_law, "requested"
    if d <= AUTO_QUALITY_MAX_D:
        return "quality", f"d <= {AUTO_QUALITY_MAX_D}"
    return "throughput", f"d > {AUTO_QUALITY_MAX_D}"


def resolve_unused_threshold(unused_threshold: float | None, d: int) -> float:
    """Resolve dead-cluster revival threshold tau (0 disables revival)."""
    if unused_threshold is None:
        return 0.0 if d <= NO_REVIVAL_MAX_D else UNUSED_THRESHOLD
    tau = float(unused_threshold)
    if not (tau >= 0.0) or math.isnan(tau):
        raise ValueError("unused_threshold must be >= 0 (0 disables revival)")
    return tau


def resolve_recipe_params(
    n: int,
    k: int,
    nepochs: float,
    batch_law: str,
    batch_size: int | None,
    alpha0: float | None,
) -> tuple[int, float]:
    """Resolve batch size B and initial EMA step alpha0."""
    if batch_size is None:
        resolved_batch = compute_batch_size(n, k, nepochs, batch_law)
    else:
        resolved_batch = int(batch_size)
        if resolved_batch < 1:
            raise ValueError("batch_size must be >= 1")
        resolved_batch = min(resolved_batch, n)
    if alpha0 is None:
        resolved_alpha0 = compute_alpha0(n, k, nepochs, resolved_batch)
    else:
        resolved_alpha0 = float(alpha0)
        if not (0.0 < resolved_alpha0 <= 1.0):
            raise ValueError("alpha0 must be in (0, 1]")
    return resolved_batch, resolved_alpha0


def epoch_rows(n: int, nepochs: float) -> list[int]:
    """Compute row counts per epoch: whole passes plus optional fractional pass before final pass.

    Matches ``faiss.contrib.e_means.base._epoch_rows``:
    - If ``nepochs < 1``, a single pass of ``round(nepochs * n)`` rows is used.
    - Otherwise, ``floor(nepochs) - 1`` full passes, then the fractional prefix (if any),
      then one final full pass for closing-mean estimation.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if nepochs <= 0:
        raise ValueError("nepochs must be > 0")
    whole = math.floor(nepochs)
    remainder = round((nepochs - whole) * n)
    if whole == 0:
        return [max(1, remainder)]
    return [n] * (whole - 1) + ([remainder] if remainder else []) + [n]


def epoch_seed(seed: int, iteration: int) -> int:
    """Derive a reproducible 32-bit epoch permutation seed."""
    return (int(seed) * 1000003 + int(iteration)) % (2**32)


def scheduled_alpha(alpha0: float, step: int, total_steps: int) -> float:
    """Cosine-anneal EMA step alpha(t) from alpha0 down to 0.1 * alpha0 (Equation 5)."""
    fraction = min(step, total_steps) / max(1, total_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * fraction))
    return float(alpha0 * (ALPHA_MIN_FACTOR + (1.0 - ALPHA_MIN_FACTOR) * cosine))


def compute_schedule_arrays(alpha0: float, total_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Return FP32 arrays ``(alphas, decays)`` of shape ``(total_steps,)``."""
    alphas = np.array(
        [scheduled_alpha(alpha0, t, total_steps) for t in range(total_steps)],
        dtype=np.float32,
    )
    decays = (1.0 - alphas).astype(np.float32)
    return alphas, decays


def resolve_run_recipe(
    *,
    n: int,
    d: int,
    k: int,
    nepochs: float,
    batch_law: str = "auto",
    batch_size: int | None = None,
    alpha0: float | None = None,
    unused_threshold: float | None = None,
    seed: int = 1234,
    backend: str = "jax",
    assignment_chunk_size: int = 8192,
) -> dict:
    """Build the full training recipe dictionary for an E-means run."""
    if n < 1 or d < 1 or k < 1:
        raise ValueError("n, d, and k must be positive integers")
    nepochs_f = float(nepochs)
    nepochs_val: int | float = int(nepochs_f) if nepochs_f.is_integer() else nepochs_f
    if nepochs_val <= 0:
        raise ValueError("nepochs must be positive")

    resolved_law, reason = resolve_batch_law(batch_law, d)
    resolved_tau = resolve_unused_threshold(unused_threshold, d)
    resolved_batch, resolved_alpha0 = resolve_recipe_params(
        n, k, nepochs_val, resolved_law, batch_size, alpha0
    )
    steps_per_pass = (n + resolved_batch - 1) // resolved_batch
    rows_per_epoch = epoch_rows(n, nepochs_val)
    steps_per_epoch = [(rows + resolved_batch - 1) // resolved_batch for rows in rows_per_epoch]

    batch_given = batch_size is not None
    alpha_given = alpha0 is not None
    return {
        "name": ("manual" if alpha_given else "manual_batch") if batch_given else "canonical_v1",
        "batch_law": None if batch_given else resolved_law,
        "batch_law_requested": None if batch_given else batch_law,
        "batch_law_reason": None if batch_given else reason,
        "batch_size": resolved_batch,
        "batch_size_requested": int(batch_size) if batch_given else None,
        "alpha0": resolved_alpha0,
        "alpha0_source": "given" if alpha_given else "step_law",
        "nepochs": nepochs_val,
        "steps_per_pass": steps_per_pass,
        "total_steps": sum(steps_per_epoch),
        "epoch_rows": rows_per_epoch,
        "epoch_steps": steps_per_epoch,
        "tail_policy": "keep",
        "alpha_min_factor": ALPHA_MIN_FACTOR,
        "check_unused_every": CHECK_UNUSED_EVERY,
        "unused_threshold": resolved_tau,
        "split_epsilon": SPLIT_EPSILON,
        "init_usage": INIT_USAGE,
        "seed": int(seed),
        "backend": backend,
        "assignment_chunk_size": int(assignment_chunk_size),
    }


@dataclass(frozen=True)
class EmeansConfig:
    """Immutable configuration bundle for E-means runs."""

    d: int
    k: int
    nepochs: float = 5
    batch_size: int | None = None
    alpha0: float | None = None
    batch_law: str = "auto"
    seed: int = 1234
    unused_threshold: float | None = None
    max_points_per_centroid: int | None = None
    spherical: bool = False
    capture_assignments: bool = True
    precision: str = "auto"
    finalization: Literal["last_epoch_mean", "slow_ema", "none"] = "last_epoch_mean"
    slow_ema_halflife: float | None = None
    assignment_chunk_size: int | None = None
    centroid_chunk_size: int = 4096

    def __post_init__(self) -> None:
        if self.d < 1 or self.k < 1:
            raise ValueError("d and k must be >= 1")
        if self.nepochs <= 0:
            raise ValueError("nepochs must be > 0")
        if self.finalization not in ("last_epoch_mean", "slow_ema", "none"):
            raise ValueError(
                "finalization must be 'last_epoch_mean', 'slow_ema', or 'none'"
            )
        if self.max_points_per_centroid is not None and self.max_points_per_centroid < 1:
            raise ValueError("max_points_per_centroid must be >= 1 or None")
        if self.centroid_chunk_size < 1:
            raise ValueError("centroid_chunk_size must be >= 1")
