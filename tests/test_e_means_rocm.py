# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""e-means-rocm's own NumPy tests (kept apart from the upstream test files)."""

import unittest

import numpy as np

from faiss.contrib.e_means import NumpyEmeans as Emeans


class TestFewerRowsThanCentroids(unittest.TestCase):
    """e-means-rocm: train() with sampled init needs n >= k; upstream fails with an IndexError."""

    def test_sampled_init_needs_k_rows(self):
        x = np.random.default_rng(0).standard_normal((10, 8)).astype("float32")
        with self.assertRaisesRegex(ValueError, r"at least k rows \(got 10\); pass init_centroids"):
            Emeans(8, 16, nepochs=2).train(x)
        centroids, _ = Emeans(8, 10, nepochs=2).train(x)  # n == k still trains
        self.assertEqual(centroids.shape, (10, 8))
        init = np.random.default_rng(1).standard_normal((16, 8)).astype("float32")
        centroids, _ = Emeans(8, 16, nepochs=2).train(x, init)  # explicit init: k > n trains
        self.assertEqual(centroids.shape, (16, 8))
        self.assertTrue(np.isfinite(centroids).all())


if __name__ == "__main__":
    unittest.main()
