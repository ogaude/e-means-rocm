# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""e-means-rocm's own training tests (kept apart from the upstream test files).

Determinism and exact code sums of the encoded paths, the fast kernel launch, refusals, and
spherical training with a centered cast.
"""

import importlib.util
import os
import subprocess
import sys
import unittest
from unittest import mock

import torch

from faiss.contrib.e_means.e_means_quantized import QuantizedEmeans
from faiss.contrib.e_means.e_means_torch import Emeans
from faiss.contrib.e_means.quantizer import CastQuantizer
from faiss.contrib.e_means.quantizer_fp8 import Fp8Quantizer
from faiss.contrib.e_means.quantizer_int8 import Int8Quantizer
from e_means_gpu_conditions import amd_triton_gpu, int8_gpu, nvidia_sm80, triton_gpu

TRITON_CUDA = triton_gpu()
INT8_CUDA = TRITON_CUDA and int8_gpu()


def _cuda_ready():
    return nvidia_sm80() or amd_triton_gpu()


class TestTorchFewerRowsThanCentroids(unittest.TestCase):
    """e-means-rocm: train() with sampled init needs n >= k (upstream: a tensor shape error)."""

    def test_sampled_init_needs_k_rows(self):
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                x = torch.randn(10, 8, device=device, generator=torch.Generator(device).manual_seed(0))
                with self.assertRaisesRegex(ValueError, r"at least k rows \(got 10\)"):
                    Emeans(8, 16, nepochs=2).train(x)
                centroids, _ = Emeans(8, 10, nepochs=2).train(x)
                self.assertEqual(tuple(centroids.shape), (10, 8))
                init = torch.randn(16, 8, device=device, generator=torch.Generator(device).manual_seed(1))
                centroids, _ = Emeans(8, 16, nepochs=2).train(x, init)
                self.assertEqual(tuple(centroids.shape), (16, 8))
                self.assertTrue(torch.isfinite(centroids).all())


class TestRocmTraining(unittest.TestCase):
    def _floating_backends(self):
        return ("native", "triton") if TRITON_CUDA else ("native",)

    @unittest.skipUnless(torch.cuda.is_available(), "GPU required")
    def test_emeans_refuses_byte_codes_on_gpu_up_front(self):
        # Raw INT8/UINT8 codes belong to QuantizedEmeans; Emeans used to fail
        # deep in the Triton launcher with a dtype-mismatch TypeError.
        for dtype in (torch.int8, torch.uint8):
            rows = torch.zeros(64, 8, dtype=dtype, device="cuda")
            for call in ("train", "accumulate", "assign"):
                with self.subTest(dtype=dtype, call=call):
                    model = Emeans(8, 4, nepochs=1)
                    with self.assertRaisesRegex(TypeError, "QuantizedEmeans"):
                        if call == "train":
                            model.train(rows)
                        elif call == "accumulate":
                            model.begin(64, torch.zeros(4, 8, device="cuda"))
                            model.accumulate(rows)
                        else:
                            model.train(torch.zeros(64, 8, device="cuda"))
                            model.assign(rows)
            # The CPU path converts every input to FP32, as before.
            Emeans(8, 4, nepochs=1).train(rows.cpu())

    @unittest.skipUnless(TRITON_CUDA, "Triton GPU required (NVIDIA SM80+ or AMD target family)")
    def test_deterministic_mode_training_is_bit_identical(self):
        # Whole training runs, not only one batch of statistics: with
        # torch.use_deterministic_algorithms(True), two runs with the same
        # seed and data must give bit-identical centroids and labels.
        generator = torch.Generator().manual_seed(11)
        n, d, k = 40_000, 32, 32
        means = torch.randn(k, d, generator=generator) * 4
        rows = means[torch.randint(k, (n,), generator=generator)]
        rows = (rows + torch.randn(n, d, generator=generator)).cuda()
        cases = [(QuantizedEmeans, torch.float32, backend, {"quantizer": None})
                 for backend in self._floating_backends()]
        cases += [(Emeans, dtype, "triton", {}) for dtype in (torch.float16, torch.bfloat16)]
        previous = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            for model_class, dtype, backend, options in cases:
                with self.subTest(model=model_class.__name__, dtype=dtype, backend=backend):
                    x = rows.to(dtype)
                    runs = []
                    for _ in range(2):
                        model = model_class(d, k, nepochs=3, seed=5, capture_assignments=True,
                                            assignment_backend=backend, **options)
                        centroids, labels = model.train(x)
                        runs.append((centroids.clone(), labels.clone()))
                    torch.testing.assert_close(runs[0][0], runs[1][0], rtol=0, atol=0)
                    torch.testing.assert_close(runs[0][1], runs[1][1], rtol=0, atol=0)
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=warn_only)

    @unittest.skipUnless(INT8_CUDA, "qualified INT8 CUDA required")
    def test_int8_quantizer_training_is_bit_identical_by_default(self):
        # e-means-rocm: stock Int8Quantizer sums its integer codes (exact in FP32 up to
        # 2**24 / 128 rows per batch) and decodes once per batch, so two runs repeat bit for
        # bit without deterministic mode. Decoded rows added by float index_add_ did not.
        # batch_size=150_000 exceeds that bound: decoded rows then go through label-sorted
        # sums, also without atomics.
        generator = torch.Generator().manual_seed(11)
        n, d, k = 160_000, 96, 64
        means = torch.randn(k, d, generator=generator) * 4
        rows = means[torch.randint(k, (n,), generator=generator)]
        rows = (rows + torch.randn(n, d, generator=generator)).cuda()
        q = Int8Quantizer(d)
        q.train(rows)
        codes = q.compute_codes(rows)
        self.assertFalse(torch.are_deterministic_algorithms_enabled())
        for revival in (None, 0.1):
            for batch_size in (None, 150_000):
                with self.subTest(unused_threshold=revival, batch_size=batch_size):
                    runs = []
                    for _ in range(2):
                        model = QuantizedEmeans(
                            d, k, nepochs=3, seed=5, quantizer=q, capture_assignments=True,
                            assignment_backend="triton", unused_threshold=revival,
                            **({"batch_size": batch_size} if batch_size else {}))
                        centroids, labels = model.train(codes)
                        runs.append((centroids.clone(), labels.clone()))
                    torch.testing.assert_close(runs[0][0], runs[1][0], rtol=0, atol=0)
                    torch.testing.assert_close(runs[0][1], runs[1][1], rtol=0, atol=0)

    @unittest.skipUnless(TRITON_CUDA, "Triton GPU required (NVIDIA SM80+ or AMD target family)")
    def test_fp8_quantizer_training_is_bit_identical_by_default(self):
        # e-means-rocm: stock Fp8Quantizer sums E4M3 code units from label-sorted rows (no
        # atomics), so two runs repeat bit for bit without deterministic mode.
        generator = torch.Generator().manual_seed(13)
        n, d, k = 120_000, 96, 64
        means = torch.randn(k, d, generator=generator) * 4
        rows = means[torch.randint(k, (n,), generator=generator)]
        rows = (rows + torch.randn(n, d, generator=generator)).cuda()
        q = Fp8Quantizer(d)
        q.train(rows)
        codes = q.compute_codes(rows)
        self.assertFalse(torch.are_deterministic_algorithms_enabled())
        for revival in (None, 0.1):
            with self.subTest(unused_threshold=revival):
                runs = []
                for _ in range(2):
                    model = QuantizedEmeans(d, k, nepochs=3, seed=5, quantizer=q, capture_assignments=True,
                                            assignment_backend="triton", unused_threshold=revival)
                    centroids, labels = model.train(codes)
                    runs.append((centroids.clone(), labels.clone()))
                torch.testing.assert_close(runs[0][0], runs[1][0], rtol=0, atol=0)
                torch.testing.assert_close(runs[0][1], runs[1][1], rtol=0, atol=0)

    @unittest.skipUnless(INT8_CUDA, "qualified INT8 CUDA required")
    def test_fast_launch_matches_triton_launch(self):
        # e-means-rocm: _FastLaunch must pick the kernel Triton's own launch would pick (checked on
        # every hit with EMEANS_ROCM_CHECK_FAST_LAUNCH=1) and give the same bits as with it off.
        # The switches are read at import, so each mode runs in its own process.
        script = (
            "import hashlib, sys, torch\n"
            "from faiss.contrib.e_means import triton_assignment as ta\n"
            "from faiss.contrib.e_means.e_means_quantized import QuantizedEmeans\n"
            "from faiss.contrib.e_means.e_means_torch import Emeans\n"
            "from faiss.contrib.e_means.quantizer_int8 import Int8Quantizer\n"
            "g = torch.Generator().manual_seed(7)\n"
            "x = torch.randn(30000, 64, generator=g).cuda()\n"
            "q = Int8Quantizer(64); q.train(x); codes = q.compute_codes(x)\n"
            "h = hashlib.sha256()\n"
            "for revival in (None, 0.1):\n"
            "    for model, data in ((QuantizedEmeans(64, 64, nepochs=2, seed=3, quantizer=q,\n"
            "                                         assignment_backend='triton', unused_threshold=revival), codes),\n"
            "                        (Emeans(64, 64, nepochs=2, seed=3, assignment_backend='triton',\n"
            "                                unused_threshold=revival), x)):\n"
            "        c, labels = model.train(data)\n"
            "        h.update(c.cpu().numpy().tobytes()); h.update(labels.cpu().numpy().tobytes())\n"
            "print(h.hexdigest(), sum(len(f.cache) for f in ta._FAST_LAUNCHERS.values()))\n")
        # Free this process's cached GPU memory first: after a long suite the PyTorch cache can hold
        # nearly all VRAM, and a starved child process can hang inside the HIP runtime (observed on
        # an RX 9060 XT: an hipBLASLt out-of-memory error, then a wait that never returns).
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        results = {}
        for mode, env in (("fast", {}), ("checked", {"EMEANS_ROCM_CHECK_FAST_LAUNCH": "1"}),
                          ("off", {"EMEANS_ROCM_FAST_LAUNCH": "0"})):
            base = {name: value for name, value in os.environ.items()
                    if name not in ("EMEANS_ROCM_FAST_LAUNCH", "EMEANS_ROCM_CHECK_FAST_LAUNCH")}
            out = subprocess.run([sys.executable, "-c", script], env={**base, **env},
                                 capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            digest, cached = out.stdout.split()[-2:]
            results[mode] = (digest, int(cached))
        self.assertGreater(results["fast"][1], 0)  # the fast path was used
        self.assertEqual(results["off"][1], 0)
        self.assertEqual(results["fast"][0], results["off"][0])
        self.assertEqual(results["checked"][0], results["off"][0])

    @unittest.skipUnless(INT8_CUDA, "qualified INT8 CUDA required")
    def test_int8_code_sums_match_decoded_row_sums(self):
        # One batch: the code-sum statistics equal the decoded rows' sums (FP64 reference)
        # to FP32 rounding of the final decode.
        generator = torch.Generator().manual_seed(3)
        n, d, k = 8192, 64, 16
        rows = (torch.randn(n, d, generator=generator) * 3 + 1).cuda()
        q = Int8Quantizer(d)
        q.train(rows)
        codes = q.compute_codes(rows)
        model = QuantizedEmeans(d, k, nepochs=1, seed=0, quantizer=q, batch_size=n,
                                assignment_backend="triton", unused_threshold=0)
        model.begin(n, rows[:k].clone())
        stats = model.accumulate(codes)
        self.assertTrue(model._batch_int8_codes)
        labels = stats["labels"] if "labels" in stats else model.assign(codes)[1]
        decoded = q.decode(codes).double()
        expected = torch.zeros(k, d, dtype=torch.float64, device=rows.device).index_add_(0, labels, decoded)
        counts = torch.bincount(labels, minlength=k).double()
        torch.testing.assert_close(stats["counts"].double(), counts, rtol=0, atol=0)
        torch.testing.assert_close(stats["sums"].double(), expected, rtol=1e-6, atol=1e-4)
        # Both code-sum paths add exact integers: label-sorted segments and the atomic byte
        # kernel (used where segments cannot run) give the same bits.
        from faiss.contrib.e_means.triton_assignment import accumulate_bytes, accumulate_segments
        by_segments = torch.zeros(k, d + 1, device=rows.device)
        by_atomics = torch.zeros_like(by_segments)
        self.assertTrue(accumulate_segments(codes, labels, by_segments))
        self.assertTrue(accumulate_bytes(codes, labels, by_atomics))
        torch.testing.assert_close(by_segments, by_atomics, rtol=0, atol=0)


def _tight_cone(n, d, spread, seed):
    """Unit rows around one direction: average pairwise cosine about 1 - spread**2."""
    g = torch.Generator().manual_seed(seed)
    c = torch.randn(d, generator=g)
    c /= c.norm()
    x = c + spread * torch.randn(n, d, generator=g) / d ** 0.5
    return (x / x.norm(dim=1, keepdim=True)).cuda()


@unittest.skipUnless(_cuda_ready(), "requires a CUDA/ROCm GPU with reduced-precision Triton support")
class TestSphericalCenteredCast(unittest.TestCase):
    """e-means-rocm 0.2.10: spherical training with a centered CastQuantizer.

    Rows are coded as x - m and centroids stay uncentered; the FP32 bias -2 m.c keeps the
    distance -2 x.c, so assign() returns x.c. On a tight cone (cosine ~0.96) plain BF16
    mislabels ~16% of rows against its own final centroids; centering keeps over 98.5%.
    Measured on an RX 9060 XT: plain BF16 0.842, centered 0.992; FP16 0.991 / 0.999.
    """

    def _fit(self, x, dtype, center, backend):
        q = CastQuantizer(x.shape[1], dtype, center=center)
        if center:
            q.train(x[:2048])
            q.to("cuda")
        model = QuantizedEmeans(x.shape[1], 64, nepochs=3, seed=1, spherical=True,
                                quantizer=q, assignment_backend=backend)
        model.train(x)
        similarity, labels = model.assign(x)
        reference = x.double() @ model.centroids.double().T
        agreement = (labels == reference.argmax(1)).double().mean().item()
        error = (similarity.double() - reference.gather(1, labels[:, None]).squeeze(1)).abs().max().item()
        return model, agreement, error

    def test_tight_cone_assignment_matches_fp32(self):
        x = _tight_cone(8192, 128, 0.2, 0)
        backends = ["native"] + (["triton"] if importlib.util.find_spec("triton") else [])
        for backend in backends:
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(backend=backend, dtype=dtype):
                    model, agreement, error = self._fit(x, dtype, True, backend)
                    self.assertEqual(model.recipe["assignment_backend"], backend)
                    self.assertTrue(torch.isfinite(model.centroids).all())
                    torch.testing.assert_close(model.centroids.norm(dim=1),
                                               torch.ones(64, device="cuda"), atol=1e-5, rtol=0)
                    self.assertGreater(agreement, 0.985)
                    self.assertLess(error, 4e-4)
            # The fixture is sensitive: plain BF16 is clearly worse on the same rows.
            with self.subTest(backend=backend, dtype="bfloat16 uncentered"):
                _, agreement, error = self._fit(x, torch.bfloat16, False, backend)
                self.assertLess(agreement, 0.95)
                self.assertGreater(error, 4e-4)

    def test_bias_is_the_uncentered_distance(self):
        # One prepared assignment: the kernels' score centroid_norm - 2 x.c equals -2 x.c.
        x = _tight_cone(1024, 64, 0.2, 1)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                q = CastQuantizer(64, dtype, center=True)
                q.train(x)
                q.to("cuda")
                model = QuantizedEmeans(64, 8, nepochs=1, seed=1, spherical=True, quantizer=q,
                                        assignment_backend="native")
                model.begin(len(x), x[:8])
                represented, norm = model._prepare_torch_assignment(model._centroids)
                centroids = model._readout()
                self.assertEqual(represented.dtype, dtype)
                torch.testing.assert_close(represented.float(), centroids.to(dtype).float(), rtol=0, atol=0)
                torch.testing.assert_close(norm, -2 * centroids @ q.shift, rtol=1e-6, atol=1e-6)
                score = norm[None] - 2 * (q.compute_codes(x).float() @ represented.float().T)
                torch.testing.assert_close(score, -2 * x @ centroids.T, atol=2e-3, rtol=0)

    def test_cute_refuses(self):
        q = CastQuantizer(16, torch.bfloat16, center=True)
        q.train(torch.randn(4, 16))
        q.to("cuda")
        model = QuantizedEmeans(16, 2, spherical=True, quantizer=q, assignment_backend="native")
        model.begin(4, torch.nn.functional.normalize(torch.randn(2, 16, device="cuda"), dim=1))
        with mock.patch.object(type(model), "_assignment_backend",
                               new_callable=mock.PropertyMock, return_value="cute"):
            with self.assertRaisesRegex(ValueError, "centered CastQuantizer requires"):
                model._prepare_torch_assignment(model._centroids)


@unittest.skipUnless(amd_triton_gpu(), "AMD only: the eager default of plain Emeans")
class TestRocmPlainEmeansEager(unittest.TestCase):
    """With EMEANS_ROCM_GRAPH_REPLAY unset, plain Emeans captures no CUDA graph on ROCm,
    revival's removal check included; =1 replays, with the same results."""

    def _train(self, value):
        from faiss.contrib.e_means import device_profile as dp

        calls = [0]
        real = torch.cuda.CUDAGraph.replay

        def replay(graph):
            calls[0] += 1
            return real(graph)

        env = {} if value is None else {dp.GRAPH_REPLAY_ENV: value}
        g = torch.Generator("cuda").manual_seed(0)
        x = torch.randn(60_000, 32, device="cuda", generator=g)
        x[: 30_000] *= 0.1
        with mock.patch.dict("os.environ", env), \
             mock.patch.object(torch.cuda.CUDAGraph, "replay", replay):
            if value is None:
                os.environ.pop(dp.GRAPH_REPLAY_ENV, None)
            centroids, labels = Emeans(32, 256, nepochs=5).train(x)
        return calls[0], centroids, labels

    def test_no_graph_by_default(self):
        eager, c0, l0 = self._train(None)
        replayed, c1, l1 = self._train("1")
        self.assertEqual(eager, 0)
        self.assertGreater(replayed, 0)
        self.assertTrue(torch.equal(c0, c1))
        self.assertTrue(torch.equal(l0, l1))
