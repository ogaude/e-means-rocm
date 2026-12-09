# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import itertools
import os
import unittest
from unittest import mock
import torch
from faiss.contrib.e_means import EmeansBalanced
from e_means_gpu_conditions import triton_gpu

# NVIDIA SM80+ or an AMD target family (e_means_gpu_conditions).
REDUCED_GPU = triton_gpu()


def _blobs(n, d, k, seed, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(k, d, generator=g) * 4
    weights = torch.arange(1, k + 1, dtype=torch.float64) ** -1.0
    comp = torch.multinomial(weights, n, replacement=True, generator=g)
    return (means[comp] + torch.randn(n, d, generator=g)).to(device)


class TestBalancedCPU(unittest.TestCase):
    def test_public_fit_and_reference_queries(self):
        rows = _blobs(12000, 8, 40, 0)
        model = EmeansBalanced(8, 64, nepochs=5, polish_epochs=2, seed=3)
        centroids, labels = model.train(rows)
        distance, biased = model.assign(rows)
        _, plain = model.assign(rows, biased=False)
        full = (rows[:, None] - centroids).square().sum(2)
        self.assertGreater(
            (biased == (full - model.bias).argmin(1)).float().mean().item(), 0.999
        )
        self.assertGreater((plain == full.argmin(1)).float().mean().item(), 0.999)
        torch.testing.assert_close(
            distance, full[torch.arange(len(rows)), biased], rtol=1e-4, atol=1e-3
        )
        balance = [
            torch.bincount(x, minlength=64).double().square().mean()
            / (len(rows) / 64) ** 2
            for x in (biased, plain)
        ]
        self.assertLess(balance[0], balance[1])
        self.assertLess(balance[0], 1.1)
        self.assertGreater(model.n_splits + model.n_inplace, 0)


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("triton"),
    "CUDA and Triton required",
)
class TestBalancedGPU(unittest.TestCase):
    @unittest.skipUnless(REDUCED_GPU, "auto FP16/BF16 assignment requires NVIDIA SM80+ or an AMD target family")
    def test_public_eager_and_replay_fits(self):
        rows = _blobs(60000, 32, 64, 7, "cuda")
        initial = rows[:512].float().clone()
        initial[384:] += 100
        for dtype, options in (
            (torch.float32, {}),
            (torch.float16, {}),
            (torch.bfloat16, dict(lower_factor=0.8, upper_factor=1.2)),
        ):
            results = []
            for graphs in (False, True):
                model = EmeansBalanced(
                    32,
                    512,
                    nepochs=5,
                    polish_epochs=2,
                    seed=4,
                    batch_size=8192,
                    donor_rule="largest",
                    cuda_graphs=graphs,
                    **options,
                )
                c, labels = model.train(rows.to(dtype), init_centroids=initial)
                self.assertGreater(model.n_splits + model.n_inplace, 0)
                results.append(
                    (c, labels, model.bias, model.obj, model.n_splits, model.n_inplace)
                )
            a, b = results
            self.assertEqual(a[4:], b[4:])
            self.assertGreater((a[1] == b[1]).float().mean().item(), 0.99)
            self.assertLess(((a[0] - b[0]).abs().max() / b[0].abs().max()).item(), 1e-2)
            torch.testing.assert_close(a[2], b[2], rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(
                torch.as_tensor(a[3]), torch.as_tensor(b[3]), rtol=1e-2, atol=1e-2
            )

    @unittest.skipUnless(REDUCED_GPU, "auto FP16/BF16 assignment requires NVIDIA SM80+ or an AMD target family")
    def test_wide_public_bias_with_polish(self):
        half = 2**24
        rows = torch.empty((2 * half, 1), device="cuda", dtype=torch.bfloat16)
        rows[: half + 1] = 1
        rows[half + 1 :] = 99
        results = []
        for graphs in (False, True):
            model = EmeansBalanced(
                1,
                2,
                nepochs=5,
                polish_epochs=4,
                batch_size=len(rows),
                alpha0=1,
                u=1,
                cap_mode=None,
                unused_threshold=0,
                cuda_graphs=graphs,
            )
            model.begin(
                len(rows),
                torch.tensor([[0], [100]], device="cuda", dtype=torch.float32),
            )
            for epoch in range(5):
                model.step_batch(rows)
                if epoch == 0:
                    torch.testing.assert_close(
                        model.bias,
                        torch.tensor([-(2**-24), 2**-24], device="cuda"),
                        rtol=0,
                        atol=0,
                    )
                model.end_epoch()
            model.finalize()
            results.append((model.centroids, model.bias, model.obj))
        for a, b in zip(*results):
            torch.testing.assert_close(
                torch.as_tensor(a), torch.as_tensor(b), rtol=0, atol=0
            )
        torch.testing.assert_close(
            results[0][0],
            torch.tensor([[1], [99]], device="cuda", dtype=torch.float32),
            rtol=0,
            atol=0,
        )

    @unittest.skipUnless(REDUCED_GPU and torch.version.hip, "AMD only: label-sorted sums with both backends")
    def test_rocm_runs_repeat(self):
        from faiss.contrib.e_means.triton_assignment import accumulate_segments

        for (d, batch), dtype, backend in itertools.product(
            ((1, None), (8, 8192), (100, None), (768, None), (5000, 4096)),
            (torch.float16, torch.bfloat16), ("triton", "native")
        ):
            rows = _blobs(20000 if d < 5000 else 8192, d, 64, 5, "cuda").to(dtype)
            with self.subTest(d=d, batch=batch, dtype=dtype, backend=backend):
                results = []
                for _ in range(3):
                    model = EmeansBalanced(d, 128, nepochs=4, seed=1, batch_size=batch, assignment_backend=backend)
                    taken = []

                    def segments(*args, **kwargs):
                        taken.append(accumulate_segments(*args, **kwargs))
                        return taken[-1]

                    with mock.patch("faiss.contrib.e_means.triton_assignment.accumulate_segments", segments):
                        results.append((*model.train(rows), model.bias, torch.as_tensor(model.obj)))
                    # The backends' own sums may add in any order: every call must take the sorted ones
                    # (graph replay calls only while it records).
                    self.assertTrue(taken and all(taken))
                for other in results[1:]:
                    for x, y in zip(results[0], other):
                        self.assertTrue(torch.equal(x, y))

    @unittest.skipUnless(REDUCED_GPU, "Triton GPU required")
    def test_wide_rows_are_summed_in_slices(self):
        from faiss.contrib.e_means.balanced_triton import accumulate_ordered

        g = torch.Generator("cuda").manual_seed(0)
        labels = torch.randint(40, (3000,), device="cuda", generator=g)
        for d in (4096, 4097, 5000, 8192, 8193, 9000):
            with self.subTest(d=d):
                # Integers: every sum is exact, so slices and counts must match index_add_.
                rows = torch.randint(-8, 9, (3000, d), device="cuda", generator=g).to(torch.float16)
                stats = torch.ones(50, d + 1, device="cuda")
                expected = stats.clone().index_add_(0, labels, torch.nn.functional.pad(rows.float(), (0, 1), value=1))
                self.assertTrue(accumulate_ordered(rows, labels, stats))
                self.assertTrue(torch.equal(stats, expected))

    @unittest.skipUnless(REDUCED_GPU and torch.version.hip, "AMD only: distances added in a fixed order")
    def test_rocm_distance_sum_is_ordered(self):
        from faiss.contrib.e_means import balanced_triton as bt

        # Magnitudes from 1e-4 to 1e8: FP64 sums of the blocks depend on their order.
        n, k = 400_000, 16
        g = torch.Generator("cuda").manual_seed(0)
        dist = 10 ** (torch.rand(n, device="cuda", generator=g) * 12 - 4)
        codes = torch.randint(k, (n,), device="cuda", generator=g)
        zero = torch.zeros((), device="cuda")
        fused = bt.FusedBias(n, k, "cuda")
        with mock.patch.object(bt, "_batch_distance_kernel", None):  # the atomic one must not run
            sums = [fused.distances(dist, codes, torch.zeros(k, device="cuda"), zero, None, True).item()
                    for _ in range(50)]
        self.assertEqual(len(set(sums)), 1)
        exact = dist.double().sum().item()
        self.assertLess(abs(sums[0] - exact), 1e-12 * exact)
        self.assertTrue(torch.equal(fused.counts, torch.bincount(codes, minlength=k).float()))

    @unittest.skipUnless(REDUCED_GPU and torch.version.hip, "AMD only: label-sorted sums with both backends")
    def test_rocm_keeps_custom_sums_and_other_cards(self):
        rows = _blobs(5000, 8, 16, 5, "cuda").bfloat16()
        target = "faiss.contrib.e_means.triton_assignment.accumulate_segments"
        supported = "faiss.contrib.e_means.e_means_balanced.amd_triton_supported"
        for backend, custom in itertools.product(("triton", "native"), (True, False)):
            with self.subTest(backend=backend, custom=custom):
                model = EmeansBalanced(8, 32, nepochs=2, batch_size=1000, assignment_backend=backend)
                model.begin(len(rows), rows[:32].float())
                model.step_batch(rows[:1000])  # the first batch selects the backend
                engine, calls = model._execution_backend, []
                builtin = engine.accumulate

                def accumulate(*args, **kwargs):
                    calls.append(1)
                    return builtin(*args, **kwargs)

                if custom:
                    engine.accumulate = accumulate
                with mock.patch(target, side_effect=AssertionError), \
                        mock.patch(supported, return_value=custom):
                    model.step_batch(rows[1000:2000])
                self.assertEqual(len(calls), int(custom))

    def test_unsupported_public_representation_is_refused(self):
        with self.assertRaises(ValueError):
            EmeansBalanced(2, 2, nepochs=1, polish_epochs=0, batch_size=4).train(
                torch.zeros(4, 2, device="cuda", dtype=torch.int8)
            )

    @unittest.skipUnless(REDUCED_GPU and torch.version.hip, "AMD only: the replay default")
    def test_replay_default_on_rocm(self):
        from faiss.contrib.e_means import device_profile as dp

        rows = _blobs(20000, 16, 32, 3, "cuda")
        rdna4 = dp.device_profile(rows.device).family == "rdna4"
        real = torch.cuda.CUDAGraph.replay
        for backend, value in itertools.product(("triton", "native"), (None, "0", "1")):
            with self.subTest(backend=backend, env=value):
                calls = [0]

                def replay(graph):
                    calls[0] += 1
                    return real(graph)

                env = {} if value is None else {dp.GRAPH_REPLAY_ENV: value}
                with mock.patch.dict("os.environ", env), \
                     mock.patch.object(torch.cuda.CUDAGraph, "replay", replay):
                    if value is None:
                        os.environ.pop(dp.GRAPH_REPLAY_ENV, None)
                    EmeansBalanced(16, 32, nepochs=2, assignment_backend=backend).train(rows)
                expected = value == "1" or (value is None and backend == "triton" and rdna4)
                self.assertEqual(calls[0] > 0, expected)
