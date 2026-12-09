# supported(), memory_estimate() and check_finite. The mocked-device tests need no
# GPU; the others compare the answers with real training on the local device.

import contextlib
import os
import subprocess
import sys
import unittest
import warnings
from unittest import mock

import torch

from faiss.contrib.e_means import Emeans, EmeansBalanced, QuantizedEmeans, memory_estimate, supported
from faiss.contrib.e_means import capabilities
from faiss.contrib.e_means.torch_backend import CuteBackend, TritonBackend
from faiss.contrib.e_means.quantizer import CastQuantizer
from faiss.contrib.e_means.quantizer_fp8 import Fp8Quantizer
from faiss.contrib.e_means.quantizer_int8 import Int8Quantizer
from torch_test_e_means_backend_selection import amd, nvidia
from e_means_gpu_conditions import fp8_gpu, int8_gpu, triton_gpu

FP8 = torch.float8_e4m3fn
FLOATING = (torch.float32, torch.float16, torch.bfloat16)
BYTES = (torch.int8, torch.uint8)
ALL = FLOATING + BYTES + (FP8,)
BACKENDS = ("auto", "native", "triton", "cute")
GPU = torch.cuda.is_available()


def _software_present():
    """Treat Triton and the CuTe stack as installed, for mocked devices."""
    return mock.patch.multiple(
        "faiss.contrib.e_means.torch_backend",
        TritonBackend=type("T", (TritonBackend,), {"require_training": lambda self, d: None}),
        CuteBackend=type("C", (CuteBackend,), {"require_training": lambda self, d: None}),
    )


class SupportedMockedTest(unittest.TestCase):

    def test_cpu_runs_everything_on_native(self):
        for dtype in ALL:
            for spherical in (False, True):
                with self.subTest(dtype=dtype, spherical=spherical):
                    self.assertEqual(supported("cpu", dtype, spherical=spherical), "native")
                    self.assertEqual(supported("cpu", dtype, backend="native"), "native")
                    self.assertIsNone(supported("cpu", dtype, backend="triton"))
                    self.assertIsNone(supported("cpu", dtype, backend="cute"))

    def test_unknown_representation_and_backend(self):
        self.assertIsNone(supported("cpu", torch.float64))
        with self.assertRaises(ValueError):
            supported("cpu", torch.float32, backend="cuda")

    def test_amd_target_families(self):
        with _software_present():
            for arch, fp8 in (("gfx942", False), ("gfx950", True), ("gfx1100", False),
                              ("gfx1200", True)):
                with self.subTest(arch=arch), amd(arch):
                    for dtype in FLOATING + BYTES:
                        self.assertEqual(supported("cuda:0", dtype), "triton")
                    self.assertEqual(supported("cuda:0", FP8), "triton" if fp8 else None)
                    for dtype in BYTES + (FP8,):
                        self.assertIsNone(supported("cuda:0", dtype, spherical=True))
                        self.assertIsNone(supported("cuda:0", dtype, backend="native"))
                    for dtype in FLOATING:
                        self.assertEqual(supported("cuda:0", dtype, spherical=True), "triton")
                        self.assertEqual(supported("cuda:0", dtype, backend="native"), "native")
                    self.assertIsNone(supported("cuda:0", torch.bfloat16, backend="cute"))
                    self.assertIsNone(supported("cuda:0", torch.int8, d=43920))

    def test_amd_outside_targets_or_without_triton(self):
        with amd("gfx90a"):
            self.assertEqual(supported("cuda:0", torch.float32), "native")
            self.assertIsNone(supported("cuda:0", torch.bfloat16))
            self.assertIsNone(supported("cuda:0", torch.int8))
            self.assertIsNone(supported("cuda:0", torch.float32, backend="triton"))
        with amd("gfx1200", triton=False):
            self.assertEqual(supported("cuda:0", torch.bfloat16), "native")
            self.assertIsNone(supported("cuda:0", torch.int8))
            self.assertIsNone(supported("cuda:0", torch.bfloat16, backend="triton"))

    def test_nvidia(self):
        with _software_present():
            with nvidia((9, 0)):
                self.assertEqual(supported("cuda:0", torch.bfloat16), "cute")
                self.assertEqual(supported("cuda:0", torch.float16), "triton")
                self.assertEqual(supported("cuda:0", FP8), "triton")
                self.assertEqual(supported("cuda:0", FP8, backend="cute"), "cute")
                self.assertEqual(supported("cuda:0", torch.int8, backend="cute"), "cute")
                self.assertIsNone(supported("cuda:0", torch.float16, backend="cute"))
                self.assertIsNone(supported("cuda:0", torch.float32, backend="cute"))
                self.assertEqual(supported("cuda:0", torch.bfloat16, spherical=True,
                                           backend="cute"), "cute")
                self.assertIsNone(supported("cuda:0", FP8, spherical=True, backend="cute"))
            with nvidia((8, 0)):
                self.assertEqual(supported("cuda:0", torch.bfloat16), "triton")
                self.assertEqual(supported("cuda:0", torch.int8), "triton")
                self.assertIsNone(supported("cuda:0", FP8))
                self.assertIsNone(supported("cuda:0", torch.bfloat16, backend="cute"))
            with nvidia((8, 9)):
                self.assertIsNone(supported("cuda:0", torch.int8))
            with nvidia((7, 5)):
                self.assertEqual(supported("cuda:0", torch.float32), "native")
                self.assertIsNone(supported("cuda:0", torch.bfloat16))
                self.assertIsNone(supported("cuda:0", torch.float32, backend="triton"))

    def test_missing_software_gives_none(self):
        with amd("gfx1200"), mock.patch(
                "faiss.contrib.e_means.torch_backend._get_triton_assign_rows",
                side_effect=ImportError("no triton")):
            self.assertIsNone(supported("cuda:0", torch.bfloat16))
            self.assertIsNone(supported("cuda:0", torch.bfloat16, backend="triton"))


def _rows(dtype, device, n=512, d=64):
    x = torch.randn(n, d, generator=torch.Generator().manual_seed(0)).to(device)
    if dtype is torch.int8:
        return (x * 20).clamp(-127, 127).to(dtype)
    if dtype is torch.uint8:
        return (x * 20 + 128).clamp(0, 255).to(dtype)
    return x.to(dtype)


class SupportedMatchesTrainingTest(unittest.TestCase):

    def _check(self, device):
        for dtype in ALL:
            if device == "cuda" and dtype is FP8 and not hasattr(torch, "float8_e4m3fn"):
                continue
            x = _rows(dtype, device)
            for spherical in (False, True):
                for backend in BACKENDS:
                    with self.subTest(dtype=dtype, spherical=spherical, backend=backend):
                        model = QuantizedEmeans(64, 16, nepochs=1, spherical=spherical,
                                                assignment_backend=backend, quantizer=None)
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                model.train(x)
                            ran = model._resolved_assignment_backend
                        except Exception:
                            ran = None
                        self.assertEqual(
                            supported(device, dtype, spherical=spherical, backend=backend,
                                      d=64, k=16), ran)

    def test_cpu(self):
        self._check("cpu")

    @unittest.skipUnless(GPU, "GPU required")
    def test_gpu(self):
        self._check("cuda")


class MemoryEstimateTest(unittest.TestCase):

    def test_cpu_is_zero_and_other_quantizers_are_refused(self):
        class Custom(CastQuantizer):
            pass

        self.assertEqual(memory_estimate(Emeans(8, 4), 100, torch.float32, "cpu"), 0)
        for quantizer in (Fp8Quantizer(8), Int8Quantizer(8), Custom(8, torch.bfloat16)):
            with self.subTest(quantizer=type(quantizer).__name__):
                model = QuantizedEmeans(8, 4, quantizer=quantizer)
                self.assertEqual(memory_estimate(model, 100, torch.float32, "cpu"), 0)
                with self.assertRaisesRegex(ValueError, type(quantizer).__name__):
                    memory_estimate(model, 100, torch.float32, "cuda:0")
        with self.assertRaisesRegex(ValueError, "d=4"):
            memory_estimate(QuantizedEmeans(8, 4, quantizer=CastQuantizer(4, torch.bfloat16)),
                            100, torch.float32, "cuda:0")
        with self.assertRaises(ValueError):
            memory_estimate(Emeans(8, 4), 0, torch.float32, "cuda:0")

    def test_balanced_subclass_is_refused(self):
        self.assertEqual(memory_estimate(EmeansBalanced(8, 4), 100, torch.float32, "cpu"), 0)
        model = type("Custom", (EmeansBalanced,), {})(8, 4)
        with self.assertRaisesRegex(ValueError, "does not cover Custom"):
            memory_estimate(model, 100, torch.float32, "cuda:0")

    @unittest.skipUnless(triton_gpu(), "Triton GPU required")
    def test_balanced_bound_holds_against_measured_peak(self):
        # d = 256 and small k at d = 128 also guard the masked search's tiles (LDS) on AMD.
        for n, d, k, options in ((60_000, 256, 512, {}), (60_000, 128, 16, {}),
                                 (40_000, 100, 4096, dict(batch_size=8192)),
                                 (60_000, 64, 256, dict(batch_size=50_000, capture_assignments=False)),
                                 (60_000, 32, 64, dict(max_points_per_centroid=200))):
            for dtype in FLOATING:
                for backend in ("triton", "native"):
                    with self.subTest(n=n, d=d, k=k, dtype=dtype, backend=backend, **options):
                        def model():
                            # Graph replay off: the replay default has its own test below.
                            return EmeansBalanced(d, k, nepochs=2, assignment_backend=backend,
                                                  cuda_graphs=False, **options)
                        generator = torch.Generator("cuda").manual_seed(0)
                        torch.cuda.empty_cache()
                        base = torch.cuda.memory_allocated()
                        x = torch.randn(n, d, device="cuda", generator=generator)
                        x[: n // 2] *= 0.1  # uneven clusters: the cap moves rows
                        x = x.to(dtype)
                        estimate = memory_estimate(model(), n, dtype, "cuda")
                        torch.cuda.reset_peak_memory_stats()
                        model().train(x)
                        peak = torch.cuda.max_memory_allocated() - base
                        self.assertGreaterEqual(estimate, peak)
                        del x

    @unittest.skipUnless(triton_gpu() and torch.version.hip, "AMD only: the balanced replay default")
    def test_balanced_bound_holds_with_replay_default(self):
        from faiss.contrib.e_means import device_profile as dp

        if dp.device_profile("cuda").family != "rdna4":
            self.skipTest("replay is the balanced default on RX 9000 only")
        env = mock.patch.dict("os.environ", {})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(dp.GRAPH_REPLAY_ENV, None)
        calls = [0]
        real = torch.cuda.CUDAGraph.replay

        def replay(graph):
            calls[0] += 1
            return real(graph)

        for n, d, k, options in ((60_000, 256, 512, {}), (40_000, 100, 4096, dict(batch_size=8192)),
                                 (60_000, 32, 64, dict(max_points_per_centroid=200))):
            for dtype in FLOATING:
                with self.subTest(n=n, d=d, k=k, dtype=dtype, **options):
                    def model():
                        return EmeansBalanced(d, k, nepochs=2, assignment_backend="triton", **options)
                    generator = torch.Generator("cuda").manual_seed(0)
                    torch.cuda.empty_cache()
                    base = torch.cuda.memory_allocated()
                    x = torch.randn(n, d, device="cuda", generator=generator)
                    x[: n // 2] *= 0.1
                    x = x.to(dtype)
                    estimate = memory_estimate(model(), n, dtype, "cuda")
                    torch.cuda.reset_peak_memory_stats()
                    calls[0] = 0
                    with mock.patch.object(torch.cuda.CUDAGraph, "replay", replay):
                        model().train(x)
                    peak = torch.cuda.max_memory_allocated() - base
                    self.assertGreater(calls[0], 0)
                    self.assertGreaterEqual(estimate, peak)
                    del x

    @unittest.skipUnless(triton_gpu(), "Triton GPU required")
    def test_fp16_bound_holds_in_deterministic_mode(self):
        # FP16 batch sums then run in PyTorch, with an FP32 copy of the rows (balanced training on AMD:
        # only above 2**24 rows a batch, the last case, in FP64).
        before = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(torch.use_deterministic_algorithms, before)
        torch.use_deterministic_algorithms(True)
        for cls, d, n, options in ((EmeansBalanced, 1024, 100_000, dict(cuda_graphs=False)),
                                   (EmeansBalanced, 5000, 20_000, dict(cuda_graphs=False)),
                                   (EmeansBalanced, 8200, 20_000, dict(cuda_graphs=False)),
                                   (Emeans, 1024, 100_000, dict(unused_threshold=0)),
                                   (EmeansBalanced, 4, 2**25 + 2, dict(cuda_graphs=False, cap_mode=None))):
            with self.subTest(cls=cls.__name__, d=d):
                def model():
                    return cls(d, 256, nepochs=2, batch_size=n // 2, assignment_backend="triton", **options)
                torch.cuda.empty_cache()
                base = torch.cuda.memory_allocated()
                x = torch.randn(n, d, device="cuda", dtype=torch.float16)
                estimate = memory_estimate(model(), len(x), x.dtype, "cuda")
                torch.cuda.reset_peak_memory_stats()
                model().train(x)
                self.assertGreaterEqual(estimate, torch.cuda.max_memory_allocated() - base)
                del x

    @unittest.skipUnless(triton_gpu(), "Triton GPU required")
    def test_balanced_replay_and_missing_triton(self):
        rule = "faiss.contrib.e_means.device_profile.balanced_graph_replay_supported"
        from faiss.contrib.e_means import device_profile as dp

        rdna4 = bool(torch.version.hip) and dp.device_profile("cuda").family == "rdna4"
        triton = EmeansBalanced(8, 4, assignment_backend="triton")
        with mock.patch(rule, return_value=True):
            # Replay with the Triton backend is covered on RX 9000 only (same peak as eager);
            # elsewhere, NVIDIA included, it raises.
            if rdna4:
                memory_estimate(triton, 1000, torch.float32, "cuda")
            else:
                with self.assertRaisesRegex(ValueError, "cuda_graphs=False"):
                    memory_estimate(triton, 1000, torch.float32, "cuda")
            with self.assertRaisesRegex(ValueError, "cuda_graphs=False"):
                memory_estimate(EmeansBalanced(8, 4, assignment_backend="native"), 1000, torch.float32, "cuda")
            if torch.version.hip:
                # Another AMD family with the replay forced on: not covered.
                other = dp.profile_for_arch("gfx942")
                with mock.patch("faiss.contrib.e_means.device_profile.device_profile", return_value=other):
                    with self.assertRaisesRegex(ValueError, "cuda_graphs=False"):
                        memory_estimate(triton, 1000, torch.float32, "cuda")
        with mock.patch(rule, return_value=False):
            memory_estimate(EmeansBalanced(8, 4, assignment_backend="native"), 1000, torch.float32, "cuda")
        for backend in ("auto", "native"):
            model = EmeansBalanced(8, 4, assignment_backend=backend, cuda_graphs=False)
            with mock.patch.object(TritonBackend, "require_training", side_effect=ImportError("no triton")):
                with self.assertRaisesRegex(RuntimeError, "[Tt]riton"):
                    memory_estimate(model, 1000, torch.float32, "cuda")

    @unittest.skipUnless(triton_gpu(), "Triton GPU required")
    def test_closing_piece_matches_the_kernel(self):
        from faiss.contrib.e_means import triton_assignment

        self.assertEqual(capabilities._CLOSING_PIECE, triton_assignment._CLOSING_PIECE)

    @unittest.skipUnless(triton_gpu(), "Triton GPU required")
    def test_cast_terms(self):
        n, d, k = 1_000_000, 1024, 1000

        def estimate(quantizer, dtype=torch.float32, n=n, **options):
            return memory_estimate(QuantizedEmeans(d, k, quantizer=quantizer, **options),
                                   n, dtype, "cuda", include_input=False)

        def cast(center):  # Untrained: the estimate comes before the data is on the GPU.
            return CastQuantizer(d, torch.bfloat16, center=center)

        for batch, chunk in ((32_768, 32_768), (262_144, 65_536)):  # chunk = 2**26 / d
            with self.subTest(batch=batch):
                options = dict(batch_size=batch)
                none, plain, centered = (estimate(q, **options)
                                         for q in (None, cast(False), cast(True)))
                margin = capabilities._MARGIN
                self.assertAlmostEqual(plain - none, margin * chunk * d * 2, delta=2)
                self.assertAlmostEqual(centered - none, margin * chunk * d * 6, delta=2)
        # Rows in the cast's dtype are codes: gathered and decoded, not encoded.
        self.assertLess(estimate(cast(True), torch.bfloat16), estimate(cast(True), torch.float16))
        # The plain cast is what Emeans does to FP32 rows by default.
        self.assertEqual(estimate(cast(False)),
                         memory_estimate(Emeans(d, k), n, torch.float32, "cuda", include_input=False))
        with self.assertRaisesRegex(RuntimeError, "FP32, FP16 or BF16"):
            estimate(cast(True), torch.int8)

    @unittest.skipUnless(triton_gpu(), "Triton GPU required")
    def test_bound_holds_outside_the_fused_revival_kernel(self):
        # PyTorch revival statistics (native, d > 4,096, byte rows) and FP8 rows: large rows x d or
        # k x d, so that these terms exceed the BLAS workspace a warm process no longer allocates.
        for n, d, k, dtype, backend, batch, capture in (
                (200_000, 1024, 1000, torch.float32, "native", 65_536, True),
                (100_000, 1024, 32_768, torch.float32, "native", 4096, False),
                (40_000, 6144, 500, torch.float32, "triton", 16_384, True),
                (200_000, 1024, 1000, torch.int8, "auto", 65_536, True),
                (200_000, 1024, 1000, FP8, "auto", 65_536, True)):
            if (dtype is torch.int8 and not int8_gpu()) or (dtype is FP8 and not fp8_gpu()):
                continue
            with self.subTest(n=n, d=d, k=k, dtype=dtype, backend=backend):
                def model():
                    return QuantizedEmeans(d, k, quantizer=None, nepochs=2, batch_size=batch,
                                           assignment_backend=backend, capture_assignments=capture)

                estimate = memory_estimate(model(), n, dtype, "cuda")
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                base = torch.cuda.memory_allocated()
                x = torch.empty(n, d, device="cuda", dtype=dtype)
                for begin in range(0, n, 20_000):
                    rows = torch.randn(len(x[begin:begin + 20_000]), d, device="cuda")
                    x[begin:begin + 20_000] = rows * 30 if dtype is torch.int8 else rows
                del rows
                torch.cuda.reset_peak_memory_stats()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model().train(x)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() - base
                del x
                self.assertGreaterEqual(estimate, peak)

    @unittest.skipUnless(triton_gpu(), "Triton GPU required")
    def test_bound_holds_for_settings_that_add_memory(self):
        def cast(d, center=False):
            return lambda: CastQuantizer(d, torch.bfloat16, center=center)

        small = dict(batch_size=1024, nepochs=2)
        for n, d, k, dtype, quantizer, options in (
                # Records of the revival checks, in the closing pass and from earlier epochs.
                (300_000, 16, 65_536, torch.float32, lambda: None, small),
                (300_000, 16, 65_536, torch.float32, cast(16, True), small),
                (300_000, 8, 65_536, torch.float32, lambda: None, dict(batch_size=1024, nepochs=6)),
                # Without revival a cast's rows are decoded, two chunks at once.
                (400_000, 1024, 100, torch.bfloat16, cast(1024),
                 dict(batch_size=262_144, nepochs=1, unused_threshold=0)),
                # The shuffle, the finite scan and the subset's copy.
                (8_000_000, 8, 64, torch.bfloat16, lambda: None, dict(nepochs=2)),
                (300_000, 64, 1024, torch.float32, lambda: None, dict(nepochs=1, check_finite=True)),
                (1_000_000, 64, 1000, torch.float32, lambda: None,
                 dict(nepochs=1, max_points_per_centroid=900))):
            with self.subTest(n=n, d=d, k=k, dtype=dtype, **options):
                def model(quantizer):
                    return QuantizedEmeans(d, k, quantizer=quantizer, assignment_backend="triton",
                                           **options)

                estimate = memory_estimate(model(quantizer()), n, dtype, "cuda")
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                base = torch.cuda.memory_allocated()
                x = torch.randn(n, d, device="cuda", dtype=dtype)
                fitted = quantizer()
                if fitted is not None and fitted.center:
                    fitted.train(x[:10_000].float())
                torch.cuda.reset_peak_memory_stats()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model(fitted).train(x)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() - base
                del x
                self.assertGreaterEqual(estimate, peak)

    @unittest.skipUnless(triton_gpu() and int8_gpu(), "INT8 Triton GPU required")
    def test_byte_rows_are_refused_where_training_refuses_them(self):
        with self.assertRaisesRegex(RuntimeError, "QuantizedEmeans"):
            memory_estimate(Emeans(64, 16), 1000, torch.int8, "cuda")
        self.assertGreater(memory_estimate(QuantizedEmeans(64, 16, quantizer=None), 1000,
                                           torch.int8, "cuda"), 0)

    @unittest.skipUnless(triton_gpu(), "Triton GPU required")
    def test_bound_holds_when_half_the_centroids_move_at_once(self):
        n, d, k = 40_000, 2048, 32_768
        for dtype in (torch.float32, torch.float16):
            with self.subTest(dtype=dtype):
                def model():
                    return QuantizedEmeans(d, k, quantizer=None, nepochs=1, batch_size=1024,
                                           unused_threshold=0.1, assignment_backend="triton",
                                           capture_assignments=False)

                estimate = memory_estimate(model(), n, dtype, "cuda")
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                base = torch.cuda.memory_allocated()
                x = torch.randn(n, d, device="cuda", dtype=dtype)
                init = x[:k].clone()
                init[k // 2:] = 100  # far from every row: unused, so revived
                torch.cuda.reset_peak_memory_stats()
                trained = model()
                trained.train(x, init)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() - base
                self.assertGreater(int(trained.n_splits), k // 4)
                del x, init, trained
                self.assertGreaterEqual(estimate, peak)

    @unittest.skipUnless(triton_gpu(), "Triton GPU required")
    def test_cast_bound_holds_against_measured_peak(self):
        for n, d, k in ((20_000, 32, 64), (200_000, 64, 1024), (100_000, 768, 512)):
            for dtype in FLOATING:
                for center in (False, True):
                    for spherical in (False, True):
                        for backend in ("triton", "native"):
                            with self.subTest(n=n, d=d, dtype=dtype, center=center,
                                              spherical=spherical, backend=backend):
                                options = dict(nepochs=2, spherical=spherical,
                                               assignment_backend=backend)
                                quantizer = CastQuantizer(d, torch.bfloat16, center=center)
                                estimate = memory_estimate(
                                    QuantizedEmeans(d, k, quantizer=quantizer, **options),
                                    n, dtype, "cuda")
                                torch.cuda.synchronize()
                                torch.cuda.empty_cache()
                                base = torch.cuda.memory_allocated()
                                x = torch.randn(n, d, device="cuda", dtype=dtype)
                                quantizer.train(x[:10_000].float())
                                torch.cuda.reset_peak_memory_stats()
                                with warnings.catch_warnings():
                                    warnings.simplefilter("ignore")
                                    QuantizedEmeans(d, k, quantizer=quantizer, **options).train(x)
                                torch.cuda.synchronize()
                                peak = torch.cuda.max_memory_allocated() - base
                                del x
                                self.assertGreaterEqual(estimate, peak)

    @unittest.skipUnless(GPU, "GPU required")
    def test_input_term(self):
        model = Emeans(64, 256)
        with_input = memory_estimate(model, 100_000, torch.float16, "cuda")
        without = memory_estimate(model, 100_000, torch.float16, "cuda", include_input=False)
        self.assertEqual(with_input - without, 100_000 * 64 * 2)

    @unittest.skipUnless(triton_gpu(), "Triton GPU required")
    def test_bound_holds_against_measured_peak(self):
        cases = [(Emeans, torch.float32), (Emeans, torch.bfloat16), (Emeans, torch.float16),
                 (QuantizedEmeans, torch.float32)]
        for n, d, k in ((20_000, 32, 64), (200_000, 64, 1024), (100_000, 64, 8192),
                        (400_000, 64, 32_768),  # the closing pass's partial sums dominate
                        (100_000, 768, 512)):
            for cls, dtype in cases:
                for backend in ("triton", "native"):
                    for capture in (True, False):
                        with self.subTest(n=n, d=d, k=k, model=cls.__name__, dtype=dtype,
                                          backend=backend, capture=capture):
                            options = dict(nepochs=2, assignment_backend=backend,
                                           capture_assignments=capture)
                            if cls is QuantizedEmeans:
                                options["quantizer"] = None
                            estimate = memory_estimate(cls(d, k, **options), n, dtype, "cuda")
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()
                            base = torch.cuda.memory_allocated()
                            torch.cuda.reset_peak_memory_stats()
                            # Created in dtype, so no FP32 temporary counts.
                            x = torch.randn(n, d, device="cuda", dtype=dtype)
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                cls(d, k, **options).train(x)
                            torch.cuda.synchronize()
                            peak = torch.cuda.max_memory_allocated() - base
                            del x
                            self.assertGreaterEqual(estimate, peak)


class CheckFiniteTest(unittest.TestCase):

    def _check(self, device):
        for dtype in (torch.float32, torch.float16, torch.bfloat16, FP8):
            for bad in (float("nan"), float("inf")):
                if dtype is FP8 and bad == float("inf"):
                    continue  # E4M3FN has no infinity: inf becomes NaN, tested above
                x = torch.randn(300, 8, device=device).to(dtype)
                x[211, 5] = bad
                for make in (lambda **o: Emeans(8, 4, nepochs=1, **o),
                             lambda **o: QuantizedEmeans(8, 4, nepochs=1, quantizer=None, **o)):
                    with self.subTest(dtype=dtype, bad=bad):
                        with self.assertRaisesRegex(ValueError, "NaN or infinite"):
                            make(check_finite=True).train(x)
                        model = make(check_finite=True)
                        model.begin(300, torch.zeros(4, 8, device=device))
                        with self.assertRaisesRegex(ValueError, "NaN or infinite"):
                            model.accumulate(x)
        clean = torch.randn(300, 8, device=device)
        Emeans(8, 4, nepochs=1, check_finite=True).train(clean)
        init = torch.zeros(4, 8, device=device)
        init[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "init_centroids"):
            Emeans(8, 4, nepochs=1, check_finite=True).train(clean, init)
        self.assertFalse(Emeans(8, 4).check_finite)

    def test_cpu(self):
        self._check("cpu")

    @unittest.skipUnless(GPU, "GPU required")
    def test_gpu(self):
        self._check("cuda")

    @unittest.skipUnless(triton_gpu(), "Triton GPU required")
    def test_bytes_are_accepted(self):
        q = QuantizedEmeans(64, 16, nepochs=1, quantizer=None, check_finite=True)
        q.train(_rows(torch.int8, "cuda"))


NAMES = ("float32", "float16", "bfloat16", "int8", "uint8", "float8_e4m3fn")

# Runs in a separate interpreter where importing torch fails, as on a CPU-only install.
WITHOUT_TORCH = r"""
import importlib, importlib.abc, os, sys

class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")

sys.meta_path.insert(0, NoTorch())
package = importlib.import_module(sys.argv[1])
assert os.path.realpath(package.__file__) == os.path.realpath(sys.argv[2])
supported, memory_estimate = package.supported, package.memory_estimate
assert supported("cuda", "bfloat16") is None
assert supported("cuda:0", "bfloat16", explain=True) == (None, "torch is not installed")
assert supported("cpu", "float32", explain=True) == (None, "torch is not installed")
try:
    supported("cpu", "float32", backend="gpu")
except ValueError:
    pass
else:
    raise AssertionError("an unknown backend was accepted")
model = package.NumpyEmeans(8, 4)
assert memory_estimate(model, 1000, "float32", "cpu") == 0
try:
    memory_estimate(model, 1000, "float32", "cuda:0")
except RuntimeError as error:
    assert "torch is not installed" in str(error), error
else:
    raise AssertionError("no error for a GPU without torch")
try:
    memory_estimate(model, 1000, "float32", 0)
except RuntimeError:
    pass
else:
    raise AssertionError("device 0 was not taken as a GPU")
assert "torch" not in sys.modules
"""


class WithoutTorchTest(unittest.TestCase):

    def test_supported_and_memory_estimate_answer_without_torch(self):
        # The package under test, by its real import name (faiss.contrib.e_means in a
        # clone, emeans_rocm for the installed package).
        name = capabilities.__spec__.parent
        package = sys.modules[name]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        result = subprocess.run([sys.executable, "-c", WITHOUT_TORCH, name, package.__file__],
                                capture_output=True, text=True, env=env, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr)


class SupportedExplainTest(unittest.TestCase):

    def _devices(self):
        yield "cpu", "cpu", contextlib.nullcontext()
        for arch in ("gfx942", "gfx1200"):
            yield arch, "cuda:0", amd(arch)
        for capability in ((8, 0), (9, 0)):
            yield "sm%d%d" % capability, "cuda:0", nvidia(capability)

    def test_dtype_names_match_torch_dtypes(self):
        with _software_present():
            for label, device, context in self._devices():
                with context:
                    for name in NAMES:
                        for backend in BACKENDS:
                            for spherical in (False, True):
                                with self.subTest(device=label, dtype=name, backend=backend,
                                                  spherical=spherical):
                                    kwargs = dict(backend=backend, spherical=spherical)
                                    by_name = supported(device, name, explain=True, **kwargs)
                                    by_dtype = supported(device, getattr(torch, name),
                                                         explain=True, **kwargs)
                                    self.assertEqual(by_name, by_dtype)
                                    self.assertEqual(supported(device, name, **kwargs),
                                                     by_name[0])
                                    self.assertEqual(by_name[0] is None, by_name[1] is not None)

    def test_reasons(self):
        self.assertEqual(supported("cpu", torch.float32, explain=True), ("native", None))
        self.assertEqual(supported("cpu", torch.float32, backend="triton", explain=True),
                         (None, "triton runs only on a GPU"))
        name, reason = supported("cpu", torch.float64, explain=True)
        self.assertIsNone(name)
        self.assertIn("not a representation", reason)
        self.assertEqual(supported("cpu", "float64"), None)
        with _software_present(), amd("gfx942"):
            name, reason = supported("cuda:0", FP8, explain=True)
            self.assertIsNone(name)
            self.assertTrue(reason)
            self.assertEqual(supported("cuda:0", torch.int8, spherical=True, explain=True),
                             (None, "spherical training takes FP32, FP16 or BF16 rows"))
            self.assertEqual(supported("cuda:0", torch.bfloat16, backend="cute", explain=True),
                             (None, "CuTe assignment needs an NVIDIA SM90 GPU"))

    def test_no_gpu_answers_instead_of_raising(self):
        # Asking about the GPU must not raise when torch has none: a GPU build with no
        # visible GPU raises RuntimeError, a CPU-only build AssertionError.
        for error in (RuntimeError("No CUDA GPUs are available"),
                      AssertionError("Torch not compiled with CUDA enabled")):
            with mock.patch.object(torch.version, "hip", None), \
                 mock.patch.object(torch.cuda, "device_count", return_value=0), \
                 mock.patch.object(torch.cuda, "get_device_capability", side_effect=error):
                for backend in BACKENDS:
                    for dtype in ALL:
                        with self.subTest(error=type(error).__name__, backend=backend,
                                          dtype=dtype):
                            name, reason = supported("cuda", dtype, backend=backend,
                                                     explain=True)
                            self.assertIsNone(name)
                            self.assertEqual(reason, str(error))
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "torch sees no GPU"):
                memory_estimate(Emeans(8, 4), 100, torch.float32, "cuda")

    def test_memory_estimate_takes_names(self):
        self.assertEqual(memory_estimate(Emeans(8, 4), 100, "float32", "cpu"), 0)

    @unittest.skipUnless(GPU, "GPU required")
    def test_memory_estimate_names_match_torch_dtypes(self):
        model = Emeans(64, 256)
        for name in ("float32", "float16", "bfloat16"):
            with self.subTest(dtype=name):
                self.assertEqual(memory_estimate(model, 100_000, name, "cuda:0"),
                                 memory_estimate(model, 100_000, getattr(torch, name), "cuda"))


if __name__ == "__main__":
    unittest.main()
