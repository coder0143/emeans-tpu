"""Multi-device SPMD tests simulating 4 TPU/GPU chips via XLA_FLAGS."""

import os
import subprocess
import sys

import pytest


def test_multi_device_replicated_and_sharded_spmd():
    script = """
import jax
import numpy as np
from emeans_tpu import (
    DistributedEmeans,
    Emeans,
    ShardedEmeans,
    create_device_mesh,
    evaluate_mse,
    generate_synthetic_dataset,
)

devs = jax.devices()
assert len(devs) == 4, f"expected 4 virtual CPU devices, got {len(devs)}"
mesh = create_device_mesh(devs)

x = generate_synthetic_dataset("gaussian_mixture", n=512, d=24, k=16, seed=21)
init = x[np.random.RandomState(21).permutation(len(x))[:16]]

# Single-device baseline (uses only device 0)
em_1 = Emeans(24, 16, nepochs=3, batch_size=64, seed=21, precision="fp32", sharding="none")
c1, l1 = em_1.train(x, init_centroids=init)

# Replicated centroids across 4 devices
em_rep = DistributedEmeans(
    24, 16, nepochs=3, batch_size=64, seed=21, precision="fp32", mesh=mesh
)
c_rep, l_rep = em_rep.train(x, init_centroids=init)
assert em_rep.recipe["sharding"] == "replicated"
assert em_rep.recipe["device_count"] == 4
np.testing.assert_allclose(np.asarray(c_rep), np.asarray(c1), atol=1e-4)
assert np.array_equal(l_rep, l1)

# Sharded centroids across 4 devices (4 centroids per device)
em_sh = ShardedEmeans(
    24, 16, nepochs=3, batch_size=64, seed=21, precision="fp32", mesh=mesh
)
c_sh, l_sh = em_sh.train(x, init_centroids=init)
assert em_sh.recipe["sharding"] == "sharded"
assert em_sh.recipe["device_count"] == 4
np.testing.assert_allclose(np.asarray(c_sh), np.asarray(c1), atol=1e-4)
assert np.array_equal(l_sh, l1)

# Sharded assign()
d_sh, idx_sh = em_sh.assign(x[:64])
d_1, idx_1 = em_1.assign(x[:64])
np.testing.assert_allclose(np.asarray(d_sh), np.asarray(d_1), atol=1e-5)
assert np.array_equal(np.asarray(idx_sh), np.asarray(idx_1))

# Sharded dead-cluster revival across shards
init_dead = np.repeat(x[:1], 16, axis=0)
init_dead[1:] += 1000.0
em_sh_rev = ShardedEmeans(
    24, 16, nepochs=4, batch_size=32, seed=99, precision="fp32", mesh=mesh
)
c_rev, _ = em_sh_rev.train(x, init_centroids=init_dead)
assert em_sh_rev.n_splits > 0
assert np.all(np.linalg.norm(np.asarray(c_rev), axis=1) < 50.0)
assert evaluate_mse(x, np.asarray(c_rev)) < 30.0
print("SPMD_OK")
"""
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    env["PYTHONPATH"] = os.path.join(os.getcwd(), "src")
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        pytest.fail(f"SPMD subprocess failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    assert "SPMD_OK" in res.stdout
