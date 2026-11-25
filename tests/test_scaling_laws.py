"""Tests for scaling laws, cosine schedule, and recipe resolution."""

import math

import pytest

from emeans_tpu.scaling_laws import (
    ALPHA_MIN_FACTOR,
    EmeansConfig,
    compute_alpha0,
    compute_batch_size,
    epoch_rows,
    epoch_seed,
    resolve_batch_law,
    resolve_run_recipe,
    resolve_unused_threshold,
    round_power_of_two,
    scheduled_alpha,
)


def test_round_power_of_two():
    assert round_power_of_two(0.5) == 1
    assert round_power_of_two(1.0) == 1
    assert round_power_of_two(3.0) == 4
    assert round_power_of_two(6.0) == 8
    assert round_power_of_two(1000.0) == 1024


def test_batch_and_step_laws_match_paper():
    # Check Equation 7 & 6 behavior across realistic scales.
    b_tp = compute_batch_size(1_000_000, 16_384, 5, "throughput")
    b_q = compute_batch_size(1_000_000, 16_384, 5, "quality")
    assert b_tp == 8 * b_q or b_tp >= b_q
    assert (b_tp & (b_tp - 1)) == 0
    assert (b_q & (b_q - 1)) == 0

    a0 = compute_alpha0(1_000_000, 16_384, 5, b_tp)
    assert 1e-4 <= a0 <= 1.0


def test_resolve_batch_law_and_unused_threshold():
    assert resolve_batch_law("auto", 16) == ("quality", "d <= 16")
    assert resolve_batch_law("auto", 17) == ("throughput", "d > 16")
    assert resolve_batch_law("throughput", 4) == ("throughput", "requested")
    assert resolve_unused_threshold(None, 2) == 0.0
    assert resolve_unused_threshold(None, 3) == 0.1
    assert resolve_unused_threshold(0.25, 2) == 0.25
    with pytest.raises(ValueError):
        resolve_unused_threshold(-0.1, 16)


def test_epoch_rows_fractional_and_whole():
    assert epoch_rows(100, 5) == [100, 100, 100, 100, 100]
    assert epoch_rows(100, 2.5) == [100, 50, 100]
    assert epoch_rows(100, 0.4) == [40]
    assert epoch_rows(100, 1) == [100]


def test_scheduled_alpha_cosine():
    a0 = 0.2
    assert scheduled_alpha(a0, 0, 100) == pytest.approx(a0)
    assert scheduled_alpha(a0, 100, 100) == pytest.approx(a0 * ALPHA_MIN_FACTOR)
    mid = scheduled_alpha(a0, 50, 100)
    expected_mid = a0 * (ALPHA_MIN_FACTOR + (1.0 - ALPHA_MIN_FACTOR) * 0.5)
    assert mid == pytest.approx(expected_mid)


def test_resolve_run_recipe_and_config():
    recipe = resolve_run_recipe(n=10_000, d=64, k=128, nepochs=3.5)
    assert recipe["name"] == "canonical_v1"
    assert recipe["batch_law"] == "throughput"
    assert recipe["epoch_rows"] == [10_000, 10_000, 5_000, 10_000]
    assert recipe["total_steps"] == sum(recipe["epoch_steps"])

    cfg = EmeansConfig(d=64, k=128, nepochs=3)
    assert cfg.finalization == "last_epoch_mean"
    with pytest.raises(ValueError):
        EmeansConfig(d=0, k=10)
    assert epoch_seed(1234, 0) != epoch_seed(1234, 1)
    assert math.isfinite(recipe["alpha0"])
