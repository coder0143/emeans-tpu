"""Tests for the caller-driven streaming lifecycle (begin/accumulate/update/end_epoch/finalize)."""

import numpy as np
import pytest

from emeans_tpu import Emeans, epoch_seed, generate_synthetic_dataset


def test_streaming_matches_resident_train_exactly():
    x = generate_synthetic_dataset("isotropic_gaussian", n=1000, d=20, seed=15)
    k = 16

    em_res = Emeans(20, k, nepochs=3.5, batch_size=128, seed=15, precision="fp32")
    c_res, _ = em_res.train(x)

    em_stream = Emeans(20, k, nepochs=3.5, batch_size=128, seed=15, precision="fp32")
    init = x[np.random.RandomState(15).permutation(len(x))[:k]]
    em_stream.begin(len(x), init)
    assert em_stream.recipe["batch_size"] == 128

    for epoch, rows in enumerate(em_stream.recipe["epoch_rows"]):
        order = np.random.RandomState(epoch_seed(15, epoch)).permutation(len(x))
        for begin in range(0, rows, 128):
            end = min(begin + 128, rows)
            batch = x[order[begin:end]]
            # Feed sub-batch chunks to test multi-chunk accumulate!
            mid = len(batch) // 2
            if mid > 0:
                s1 = em_stream.accumulate(batch[:mid])
                assert s1["sums"] is None
                s2 = em_stream.accumulate(batch[mid:])
            else:
                s2 = em_stream.accumulate(batch)
            assert s2["sums"] is not None
            em_stream.update(s2)
        em_stream.end_epoch()

    c_stream = em_stream.finalize()
    np.testing.assert_allclose(np.asarray(c_stream), np.asarray(c_res), atol=1e-4)


def test_lifecycle_guards():
    x = generate_synthetic_dataset("isotropic_gaussian", n=100, d=8, seed=0)
    em = Emeans(8, 4, nepochs=2, batch_size=32)
    with pytest.raises(RuntimeError):
        em.current_centroids()
    em.train(x)
    with pytest.raises(RuntimeError):
        em.train(x)
    with pytest.raises(RuntimeError):
        em.begin(100, x[:4])
