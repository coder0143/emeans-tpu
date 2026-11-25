"""Numerical equivalence tests against the reference Meta FAIR implementation."""

import sys
from pathlib import Path

import numpy as np
import pytest

from emeans_tpu import Emeans, NumpyEmeans, evaluate_mse, generate_synthetic_dataset

REF_PARENT = Path("/home/LinuxGod/opensource/emeans_tpu")
REF_PKG = REF_PARENT / "facebookresearch_faiss_main_contrib-e_means"


@pytest.mark.skipif(not REF_PKG.exists(), reason="reference Meta FAIR repo not present")
def test_equivalence_against_reference_numpy_emeans():
    import importlib.util

    # Load reference package directly because directory name contains a hyphen.
    pkg_name = "ref_e_means"
    if pkg_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            str(REF_PKG / "__init__.py"),
            submodule_search_locations=[str(REF_PKG)],
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = mod
        spec.loader.exec_module(mod)
    else:
        mod = sys.modules[pkg_name]
    RefNumpyEmeans = mod.NumpyEmeans

    x = generate_synthetic_dataset("gaussian_mixture", n=2000, d=24, k=16, seed=123)

    # 1. Exact algorithmic parity when PRNG-driven revival is disabled.
    ref_nr = RefNumpyEmeans(24, 16, nepochs=5, seed=42, unused_threshold=0)
    ref_nr_c, ref_nr_lbl = ref_nr.train(x)

    jax_nr = Emeans(24, 16, nepochs=5, seed=42, precision="fp32", unused_threshold=0)
    jax_nr_c, jax_nr_lbl = jax_nr.train(x)
    np.testing.assert_allclose(np.asarray(jax_nr_c), ref_nr_c, atol=1e-5)
    assert np.array_equal(jax_nr_lbl, ref_nr_lbl)

    # 2. Full default recipe parity (with revival enabled).
    ref = RefNumpyEmeans(24, 16, nepochs=5, seed=42)
    ref_c, ref_lbl = ref.train(x)

    ours_np = NumpyEmeans(24, 16, nepochs=5, seed=42)
    np_c, np_lbl = ours_np.train(x)

    ours_jax = Emeans(24, 16, nepochs=5, seed=42, precision="fp32")
    jax_c, jax_lbl = ours_jax.train(x)

    assert ours_jax.recipe["batch_size"] == ref.recipe["batch_size"]
    assert ours_jax.recipe["alpha0"] == pytest.approx(ref.recipe["alpha0"])
    assert ours_jax.recipe["epoch_rows"] == ref.recipe["epoch_rows"]

    np.testing.assert_allclose(np_c, ref_c, atol=1e-5)
    assert np.array_equal(np_lbl, ref_lbl)

    mse_ref = evaluate_mse(x, ref_c)
    mse_jax = evaluate_mse(x, np.asarray(jax_c))
    assert mse_jax <= mse_ref * 1.02
