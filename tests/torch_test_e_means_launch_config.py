# Launch configurations of the Triton assignment kernels, GPU-free.
#
# What this guards:
#   * every configuration the launcher can pick for each AMD target family (direct,
#     split-K and its reduction; FP32, BF16, FP8 where native) compiles within the
#     family's LDS budget (device_profile), as the README's "compile-checked" promises;
#   * the configurations themselves: NVIDIA keeps the upstream constants, rdna4 its
#     tuned tables, cdna4 its 64 KiB cap, other families the constants;
#   * _launch_assignment passes exactly _direct_config's choice to the kernel, and the
#     per-family split-K stage count;
#   * rule boundaries: INT8 small-batch rows and widths, the split-K row-block cap;
#   * the Triton fallback of the AMD arch lookup.

import inspect
import itertools
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

try:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from faiss.contrib.e_means import balanced_triton as bt
    from faiss.contrib.e_means import device_profile as dp
    from faiss.contrib.e_means import triton_assignment as ta
    HAVE_TRITON = True
except Exception:  # pragma: no cover - environment without triton
    HAVE_TRITON = False

ARCHS = {"cdna3": "gfx942", "cdna4": "gfx950", "rdna3": "gfx1100", "rdna4": "gfx1200"}
WIDTHS = (32, 64, 96, 128, 192, 256, 768)
DTYPE = {"fp32": "fp32", "bf16": "bf16", "fp8": "fp8e4nv"}
ASSIGN_SIG = dict(x_ptr="*bf16", centroid_ptr="*bf16", centroid_norm_ptr="*fp32",
                  distance_ptr="*fp32", label_ptr="*i64", B="i32", K="i32", D="i32",
                  stride_xb="i64", stride_xd="i64", stride_ck="i64", stride_cd="i64")
SPLIT_SIG = dict(x_ptr="*bf16", centroid_ptr="*bf16", centroid_norm_ptr="*fp32",
                 partial_score_ptr="*fp32", partial_label_ptr="*i32", B="i32", K="i32",
                 D="i32", stride_xb="i64", stride_xd="i64", stride_ck="i64",
                 stride_cd="i64")
REDUCE_SIG = dict(x_ptr="*bf16", centroid_ptr="*bf16", partial_score_ptr="*fp32",
                  partial_label_ptr="*i32", distance_ptr="*fp32", label_ptr="*i64",
                  B="i32", D="i32", stride_xb="i64", stride_xd="i64", stride_ck="i64",
                  stride_cd="i64")


def _target(arch):
    return GPUTarget("hip", arch, 32 if arch.startswith("gfx1") else 64)


def _compile(fn, signature, constexprs, arch, warps, stages):
    signature = dict(signature, **{name: "constexpr" for name in constexprs})
    return triton.compile(ASTSource(fn=fn, signature=signature, constexprs=constexprs),
                          target=_target(arch),
                          options=dict(num_warps=warps, num_stages=stages,
                                       enable_fp_fusion=False))


# Second-nearest outputs (cost-based revival, closing handover): off, distance, distance + label.
# Each pointer is a constexpr None when its output is off, as at the launch sites.
SECOND_VARIANTS = {"nearest": (False, False), "second": (True, False), "second+label": (True, True)}


def _second_args(pointers, second, label, fp8, defer=None):
    """Signature and constexpr entries for the second-output parameters.

    pointers maps each parameter to (dtype, needs): "second" (the second distance),
    "buffer" (the second-label buffers) or "caller" (pending, allocated only when the caller
    asks for second labels). As in _launch_assignment, SECOND_LABEL is off for E4M3, but
    with a second distance E4M3 always gets the label buffers; pending is allocated
    before that, so it stays None unless the caller asked.
    """
    buffers = label or (fp8 and second)
    sig, cx = {}, dict(SECOND=second, SECOND_LABEL=label and not fp8)
    if defer is not None:
        cx["DEFER_SECOND_LABEL"] = defer
    for name, (dtype, needs) in pointers.items():
        if {"second": second, "buffer": buffers, "caller": label}[needs]:
            sig[name] = dtype
        else:
            cx[name] = None
    return sig, cx


# Parameter types of the balanced bookkeeping kernels, by name: each name has one type at every
# launch site in balanced_triton.py, except those that BALANCED_CASES overrides.
BALANCED_TYPES = dict(
    {name: "*i64" for name in ("codes", "cap_ptr", "packed", "keys", "sorted_keys", "order", "stats",
                               "step_ptr", "moved_total", "index")},
    **{name: "*i32" for name in ("counts", "seglen", "local", "starts", "ends", "members", "own", "held",
                                 "flags", "positions", "counter", "count_ptr", "total_ptr", "second_l")},
    **{name: "*fp32" for name in ("dist", "second_d", "row_norm", "margin", "score", "key_values", "bias",
                                  "shift_ptr", "lam", "mu", "distance", "distance_next", "scale_ptr", "norms")},
    **{name: "*fp64" for name in ("batch_sum", "epoch_sum", "partial")},
    **{name: "i32" for name in ("n", "d", "k", "column", "begin", "max_rows", "counts_stride", "logical_n")},
    **{name: "fp32" for name in ("inv_n", "u", "share", "rate", "lower_factor", "upper_factor")},
    arrived="*i8", x_stride="i64")
# CuTe searches only (buckets of evicted rows), never launched on AMD.
BALANCED_CUTE_ONLY = {"_compact_kernel", "_bucket_apply_kernel", "_held_add_kernel"}


def _balanced_cases():
    """(kernel name, constexprs, type overrides) as balanced_triton launches them on AMD."""
    block = dict(BLOCK=1024)
    rank = dict(BLOCK_I=64, BLOCK_J=64)
    for source, out in (("fp32", "bf16"), ("bf16", "bf16"), ("fp16", "fp16")):
        for block_d in (16, 32, 64, 128):
            yield ("_gather_rows_kernel", dict(BLOCK_M=32, BLOCK_D=block_d, GATHER=True),
                   dict(x="*" + source, out="*" + out))
            yield ("_gather_rows_kernel", dict(BLOCK_M=32, BLOCK_D=block_d, GATHER=False),
                   dict(x="*" + source, out="*fp32", index="*fp32"))
    yield "_first_count_kernel", block, {}
    for arrivals in (False, True):
        yield "_group_kernel", dict(block, ARRIVALS=arrivals), {}
        yield "_place_kernel", dict(block, ARRIVALS=arrivals), {}
        yield "_sorted_keys_kernel", dict(block, ROUND=arrivals), {}
    for lazy in (False, True):
        second = dict(second_l="*i64" if lazy else "*i32")  # lazy passes the codes
        yield "_first_rank_kernel", dict(rank, LAZY=lazy), second
        yield "_sorted_first_kernel", dict(block, LAZY=lazy), second
    yield "_lazy_apply_kernel", block, {}
    yield "_round_rank_kernel", dict(rank, FLAGS=False), {}
    yield "_sorted_round_kernel", dict(block, FLAGS=False), {}
    yield "_round_apply_kernel", dict(block, ADD_HELD=True), {}
    for count, counts in itertools.product((False, True), ("*fp32", "*i64")):
        yield "_batch_distance_kernel", dict(block, COUNT=count, EPOCH=False), dict(counts=counts)
        yield "_partial_distance_kernel", dict(block, COUNT=count), dict(counts=counts)
    for first, (wide, counts) in itertools.product(
            (False, True), ((False, "*fp32"), (True, "*fp64"), (True, "*i64"))):
        yield "_band_kernel", dict(block, FIRST=first, WIDE=wide), dict(counts=counts)


def _kinds(family):
    kinds = ["fp32", "bf16"]
    if dp._FAMILIES[family]["native_fp8"]:
        kinds.append("fp8")
    return kinds


@unittest.skipUnless(HAVE_TRITON, "triton not installed")
class LdsBudgetTest(unittest.TestCase):
    """What the launcher picks must fit the family's LDS budget, kernel by kernel."""

    def test_direct_kernel_fits(self):
        for family, arch in ARCHS.items():
            budget = dp.profile_for_arch(arch).lds_bytes
            for kind in _kinds(family):
                for d, (variant, (second, label)) in itertools.product(
                        WIDTHS, SECOND_VARIANTS.items()):
                    full_d, bb, bk, bd, warps, stages = ta._direct_config(
                        family, kind != "fp32", kind == "fp8", d)
                    cx = dict(BLOCK_B=bb, BLOCK_K=bk, BLOCK_D=bd, FULL_D=full_d,
                              REDUCED=kind != "fp32", FP16=False, FP8=kind == "fp8",
                              WIDE_CENTROID=False, x_desc=None, centroid_desc=None,
                              SPHERICAL=False)
                    extra_sig, extra_cx = _second_args(
                        dict(second_ptr=("*fp32", "second"), second_label_ptr=("*i32", "buffer"),
                             pending_ptr=("*i32", "caller")),
                        second, label, kind == "fp8", defer=d <= ta._DEFER_SECOND_LABEL_MAX_D)
                    cx.update(extra_cx)
                    sig = dict(ASSIGN_SIG, x_ptr="*" + DTYPE[kind],
                               centroid_ptr="*" + DTYPE[kind], **extra_sig)
                    with self.subTest(arch=arch, kind=kind, d=d, outputs=variant):
                        kernel = _compile(ta._assign_kernel, sig, cx, arch, warps, stages)
                        self.assertLessEqual(kernel.metadata.shared, budget)

    def test_balanced_masked_search_fits(self):
        # One centroid tile a slice needs the most LDS, so small k as well as large.
        sig = dict(row_stride="i64", positions="*i32", count_ptr="*i32", centroid_stride="i64",
                   norms="*fp32", full="*i32", cap_ptr="*i64", packed="*i64", k="i32", d="i32",
                   n_slices="i32")
        for arch, d, k, exclude, dtype in itertools.product(
                ARCHS.values(), (16, 64, 128, 256, 768), (16, 4096), (False, True), ("bf16", "fp16")):
            one, bd, bk, tiles, bm, warps, stages = bt._search_geometry(k, d, hip=True)
            cx = dict(BLOCK_M=bm, BLOCK_K=bk, BLOCK_D=bd, SLICE_TILES=tiles, ONE_D_TILE=one,
                      HAS_FULL=False, FULL_FROM_COUNTS=not exclude, EXCLUDE=exclude)
            types = dict(sig, rows="*" + dtype, centroids="*" + dtype,
                         exclude="*i64" if exclude else "*i32")
            with self.subTest(arch=arch, d=d, k=k, exclude=exclude, dtype=dtype):
                kernel = _compile(bt._masked_assign_kernel, types, cx, arch, warps, stages)
                self.assertLessEqual(kernel.metadata.shared, dp.profile_for_arch(arch).lds_bytes)

    def test_balanced_bookkeeping_kernels_fit(self):
        cases = list(_balanced_cases())
        # A kernel that an upstream sync adds has to be listed here.
        defined = {name for name in vars(bt) if name.endswith("_kernel")}
        self.assertEqual(defined, {name for name, _, _ in cases} | BALANCED_CUTE_ONLY
                         | {"_masked_assign_kernel"})
        for arch, (name, cx, types) in itertools.product(ARCHS.values(), cases):
            fn = getattr(bt, name)
            names = list(inspect.signature(fn.fn).parameters)
            sig = {p: "constexpr" if p in cx else types.get(p) or BALANCED_TYPES[p] for p in names}
            with self.subTest(arch=arch, kernel=name, **cx):
                # The launches leave warps (but for 4, the default) and stages to Triton's defaults.
                kernel = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=cx), target=_target(arch),
                                        options=dict(enable_fp_fusion=True))
                self.assertLessEqual(kernel.metadata.shared, dp.profile_for_arch(arch).lds_bytes)

    def test_byte_stats_fit(self):
        # Emeans' FP16 sums with revival off (accumulate_bytes).
        for arch, d in itertools.product(ARCHS.values(), (8, 128, 4096, 6144)):
            sig = dict(rows="*fp16", labels="*i64", stats="*fp32", n="i32", row_stride="i64",
                       label_stride="i64", stats_stride="i64")
            with self.subTest(arch=arch, d=d):
                kernel = _compile(ta._byte_stats_kernel, sig, dict(d=d, SHIFT=False, BLOCK=512), arch, 4, 2)
                self.assertLessEqual(kernel.metadata.shared, dp.profile_for_arch(arch).lds_bytes)

    def test_balanced_sums_and_update_fit(self):
        # Shared kernels as balanced training launches them: label-sorted sums (at most
        # 4,096 columns at a time), and the EMA with device rates (FP64 statistics above 2**24 rows a batch).
        for arch in ARCHS.values():
            budget = dp.profile_for_arch(arch).lds_bytes
            for rows, labels, block_d in itertools.product(("*fp16", "*bf16"), ("*i16", "*i32"),
                                                           (1, 8, 128, 256, 512, 1024, bt._SEGMENT_COLUMNS)):
                small = (4, 1) if block_d <= 128 else (2, 2 if block_d <= 512 else 4)
                for block_r, warps in ((16, 4), small):  # accumulate_segments' two choices
                    sig = dict(rows=rows, order="*i64", offsets="*i64", sorted_labels=labels, partial="*fp32",
                               counter="*i32", stats="*fp32", d="i32", n="i32", pieces="i32", row_stride="i64",
                               stats_stride="i64")
                    cx = dict(BLOCK_R=block_r, BLOCK_D=block_d, LONG=ta._LONG_SEGMENT)
                    with self.subTest(arch=arch, kernel="segment_sums", rows=rows, labels=labels, **cx):
                        kernel = _compile(ta._segment_sums_kernel, sig, cx, arch, warps, 2)
                        self.assertLessEqual(kernel.metadata.shared, budget)
            for wide, block_d in itertools.product((False, True), (8, 128, 1024)):
                stats = "*fp64" if wide else "*fp32"
                sig = dict(sums=stats, counts=stats, centroids="*fp32", usage="*fp32", k="i32", d="i32",
                           sum_stride="i64", count_stride="i64", alpha="*fp32", decay="*fp32")
                cx = dict(DECAY=True, SCALARS=True, WIDE=wide, BLOCK_K=2048 // block_d, BLOCK_D=block_d)
                with self.subTest(arch=arch, kernel="ema_update", wide=wide, block_d=block_d):
                    kernel = _compile(ta._ema_update_kernel, sig, cx, arch, 4, 2)
                    self.assertLessEqual(kernel.metadata.shared, budget)

    def test_balanced_masked_search_is_unchanged_on_nvidia(self):
        self.assertEqual(bt._search_geometry(4096, 256), (True, 256, 128, 8, 128, 4, 2))
        self.assertEqual(bt._search_geometry(16, 100), (True, 128, 128, 1, 128, 4, 2))
        self.assertEqual(bt._search_geometry(4096, 768), (False, 64, 64, 8, 64, 8, 2))

    def test_split_k_kernels_fit(self):
        for family, arch in ARCHS.items():
            budget = dp.profile_for_arch(arch).lds_bytes
            stages = ta._AMD_SPLIT_K_STAGES.get(family, ta._SPLIT_K_NUM_STAGES)
            for kind in _kinds(family):
                if kind == "fp32":
                    continue  # split-K is reduced precision only
                dtype = DTYPE[kind]
                fp8 = kind == "fp8"
                for variant, (second, label) in SECOND_VARIANTS.items():
                    with self.subTest(arch=arch, kind=kind, kernel="split", outputs=variant):
                        cx = dict(PARTITIONS=ta._SPLIT_K_MAX_PARTITIONS,
                                  BLOCK_B=ta._SPLIT_K_BLOCK_B, BLOCK_K=ta._SPLIT_K_BLOCK_K,
                                  BLOCK_D=ta._SPLIT_K_BLOCK_D, FP16=False, FP8=fp8,
                                  WIDE_CENTROID=False)
                        extra_sig, extra_cx = _second_args(
                            dict(partial_second_ptr=("*fp32", "second"),
                                 partial_second_label_ptr=("*i32", "buffer"),
                                 partial_pending_ptr=("*i32", "buffer")),
                            second, label, fp8, defer=True)
                        cx.update(extra_cx)
                        sig = dict(SPLIT_SIG, x_ptr="*" + dtype, centroid_ptr="*" + dtype, **extra_sig)
                        kernel = _compile(ta._assign_split_k_kernel, sig, cx, arch,
                                          ta._SPLIT_K_NUM_WARPS, stages)
                        self.assertLessEqual(kernel.metadata.shared, budget)
                    with self.subTest(arch=arch, kind=kind, kernel="reduce", outputs=variant):
                        p = ta._SPLIT_K_MAX_PARTITIONS
                        cx = dict(PARTITIONS=p, BLOCK_PARTITIONS=triton.next_power_of_2(p),
                                  BLOCK_D=128, FP16=False, FP8=fp8, SPHERICAL=False)
                        extra_sig, extra_cx = _second_args(
                            dict(partial_second_ptr=("*fp32", "second"), second_ptr=("*fp32", "second"),
                                 partial_second_label_ptr=("*i32", "buffer"),
                                 second_label_ptr=("*i32", "buffer"),
                                 partial_pending_ptr=("*i32", "buffer"), pending_ptr=("*i32", "caller")),
                            second, label, fp8)
                        cx.update(extra_cx)
                        sig = dict(REDUCE_SIG, x_ptr="*" + dtype, centroid_ptr="*" + dtype, **extra_sig)
                        kernel = _compile(ta._reduce_split_k_kernel, sig, cx, arch, 4, 1)
                        self.assertLessEqual(kernel.metadata.shared, budget)


@unittest.skipUnless(HAVE_TRITON, "triton not installed")
class DirectConfigTest(unittest.TestCase):
    """Pinned launch configurations: (FULL_D, BLOCK_B, BLOCK_K, BLOCK_D, warps, stages)."""

    def test_nvidia_and_untuned_families_keep_the_constants(self):
        s = ta._NUM_STAGES
        expected = {
            (True, False, 64): (False, 64, 256, 64, 8, s),
            (True, False, 96): (True, 64, 128, 128, 4, s),
            (True, False, 768): (False, 128, 256, 64, 8, s),    # aligned: 128-row tile
            (False, False, 768): (False, 64, 128, 32, 8, s),
            (True, True, 64): (False, 64, 256, 64, 8, s),       # FP8: 128 would pad
            (True, True, 128): (True, 64, 128, 128, 4, s),
            (True, True, 768): (False, 64, 256, 128, 8, s),     # FP8: wider D, no pad
        }
        for family in (None, "cdna3", "rdna3"):
            for (reduced, fp8, d), config in expected.items():
                with self.subTest(family=family, reduced=reduced, fp8=fp8, d=d):
                    self.assertEqual(ta._direct_config(family, reduced, fp8, d), config)
        # Misaligned tensors keep the 64-row tile at d > 128.
        self.assertEqual(ta._direct_config(None, True, False, 768, wide_rows_ok=False),
                         (False, 64, 256, 64, 8, s))

    def test_rdna4_tables(self):
        cases = {
            (True, False, 64): (False, 32, 256, 32, 4, 2),
            (True, False, 96): (True, 128, 64, 128, 8, 1),
            (True, False, 768): (False, 64, 256, 64, 8, 2),
            (False, False, 768): (False, 64, 64, 16, 4, 3),
            (True, True, 64): (False, 32, 256, 64, 4, 1),
            (True, True, 65): (True, 32, 256, 128, 4, 1),
            (True, True, 128): (True, 32, 256, 128, 4, 1),
            (True, True, 129): (False, 64, 256, 64, 8, 1),
        }
        for (reduced, fp8, d), config in cases.items():
            with self.subTest(reduced=reduced, fp8=fp8, d=d):
                self.assertEqual(ta._direct_config("rdna4", reduced, fp8, d), config)

    def test_cdna4_caps_the_128_row_tile(self):
        s = ta._NUM_STAGES
        self.assertEqual(ta._direct_config("cdna4", True, False, 768),
                         (False, 64, 256, 64, 8, s))
        self.assertEqual(ta._direct_config("cdna4", True, False, 96),
                         (True, 64, 128, 128, 4, s))
        self.assertEqual(ta._AMD_SPLIT_K_STAGES.get("cdna4"), 1)

    def test_family_without_fp8_rules_uses_the_constants(self):
        rules = {"reduced": ta._AMD_DIRECT_CONFIGS["rdna4"]["reduced"]}
        with mock.patch.dict(ta._AMD_DIRECT_CONFIGS, {"rdna4": rules}):
            self.assertEqual(ta._direct_config("rdna4", True, True, 768),
                             ta._direct_config(None, True, True, 768))


@unittest.skipUnless(HAVE_TRITON, "triton not installed")
class LaunchSiteTest(unittest.TestCase):
    """_launch_assignment passes _direct_config's choice to the kernel unchanged."""

    def _launch(self, family, dtype, d, split_k=False, b=8192, k=4096):
        x = torch.zeros((b, d), dtype=dtype)
        c = torch.zeros((k, d), dtype=dtype)
        norm = torch.zeros(k)
        dist, labels = torch.zeros(b), torch.zeros(b, dtype=torch.int64)
        kernels = {name: mock.MagicMock() for name in
                   ("_assign_kernel", "_assign_split_k_kernel", "_reduce_split_k_kernel")}
        with mock.patch.object(ta, "_amd_family", return_value=family), \
             mock.patch.object(ta, "_select_split_k", return_value=split_k), \
             mock.patch.multiple(ta, **kernels):
            ta._launch_assignment(x, c, norm, dist, labels, False)
        return kernels

    def test_direct_launch_uses_direct_config(self):
        for family in (None, "rdna4", "cdna4", "cdna3"):
            for dtype, d in ((torch.bfloat16, 64), (torch.bfloat16, 96),
                             (torch.bfloat16, 768), (torch.float32, 768),
                             (torch.float8_e4m3fn, 64), (torch.float8_e4m3fn, 128),
                             (torch.float8_e4m3fn, 768)):
                with self.subTest(family=family, dtype=dtype, d=d):
                    kernels = self._launch(family, dtype, d)
                    launch = kernels["_assign_kernel"].__getitem__.return_value
                    kw = launch.call_args.kwargs
                    got = (kw["FULL_D"], kw["BLOCK_B"], kw["BLOCK_K"], kw["BLOCK_D"],
                           kw["num_warps"], kw["num_stages"])
                    reduced, fp8 = dtype != torch.float32, dtype == torch.float8_e4m3fn
                    # CPU tensors from torch.zeros are aligned, so the 128-row tile is allowed.
                    self.assertEqual(got, ta._direct_config(family, reduced, fp8, d))
                    self.assertEqual(kw["FP8"], fp8)

    def test_split_k_uses_the_family_stage_count(self):
        for family, stages in (("cdna4", 1), ("rdna4", ta._SPLIT_K_NUM_STAGES),
                               (None, ta._SPLIT_K_NUM_STAGES)):
            with self.subTest(family=family):
                kernels = self._launch(family, torch.bfloat16, 128, split_k=True, b=256)
                launch = kernels["_assign_split_k_kernel"].__getitem__.return_value
                self.assertEqual(launch.call_args.kwargs["num_stages"], stages)
                kernels["_assign_kernel"].__getitem__.assert_not_called()


@unittest.skipUnless(HAVE_TRITON, "triton not installed")
class RuleBoundaryTest(unittest.TestCase):

    def test_int8_small_batch_boundaries(self):
        cfg = ta._int8_launch_config
        cases = {
            (128, 4096): (True, 64, 256, 128, 8, 1),     # small-batch rule, last row
            (128, 4097): (True, 128, 64, 128, 4, 1),     # main table
            (144, 2048): (True, 64, 128, 256, 8, 1),
            (144, 2049): (True, 128, 64, 256, 8, 1),
            (256, 2048): (True, 64, 128, 256, 8, 1),
            (256, 2049): (True, 128, 64, 256, 8, 1),
            (272, 1024): (False, 64, 256, 128, 8, 1),    # tiled path, no small rule
            (16, 4097): (True, 128, 128, 16, 4, 1),
        }
        for (physical_d, rows), expected in cases.items():
            with self.subTest(physical_d=physical_d, rows=rows):
                self.assertEqual(cfg(physical_d, "rdna4", rows), expected)
        self.assertEqual(cfg(128, "rdna4", None), cfg(128, "rdna4", 4097))

    def test_int8_nvidia_ignores_rows(self):
        for physical_d in (16, 128, 256, 512):
            with self.subTest(physical_d=physical_d):
                self.assertEqual(ta._int8_launch_config(physical_d, None, 1024),
                                 ta._int8_launch_config(physical_d, None))
                self.assertEqual(ta._int8_launch_config(physical_d, None)[5], 3)

    def test_split_k_cap_boundary(self):
        device = torch.device("cuda", 0)
        with mock.patch.object(torch.version, "hip", "7.16"), \
             mock.patch.object(dp, "device_profile",
                               return_value=dp.profile_for_arch("gfx1200")):
            self.assertTrue(ta._use_split_k(513, 16384, 128, True))
            self.assertTrue(ta._select_split_k(device, 512, 16384, 128, True))
            self.assertFalse(ta._select_split_k(device, 513, 16384, 128, True))
            self.assertFalse(ta._select_split_k(device, 256, 16384, 128, False))  # FP32


class AmdArchFallbackTest(unittest.TestCase):
    """_amd_arch falls back to the Triton target when gcnArchName is empty."""

    def setUp(self):
        from faiss.contrib.e_means import device_profile
        self.dp = device_profile
        self.dp._amd_arch.cache_clear()
        self.addCleanup(self.dp._amd_arch.cache_clear)

    def _props(self):
        return mock.patch.object(torch.cuda, "get_device_properties",
                                 return_value=SimpleNamespace(gcnArchName=""))

    @unittest.skipUnless(HAVE_TRITON, "triton not installed")
    def test_triton_target_is_used(self):
        target = SimpleNamespace(arch="gfx1201")
        driver = SimpleNamespace(get_current_target=lambda: target)
        with self._props(), mock.patch.object(triton.runtime.driver, "_active", driver,
                                              create=True), \
             mock.patch.object(type(triton.runtime.driver), "active",
                               new_callable=mock.PropertyMock, return_value=driver):
            self.assertEqual(self.dp._amd_arch(0), "gfx1201")
            self.assertEqual(self.dp.family_of(self.dp._amd_arch(0)), "rdna4")

    @unittest.skipUnless(HAVE_TRITON, "triton not installed")
    def test_no_arch_means_no_family(self):
        def broken():
            raise RuntimeError("no driver")
        driver = SimpleNamespace(get_current_target=broken)
        with self._props(), \
             mock.patch.object(type(triton.runtime.driver), "active",
                               new_callable=mock.PropertyMock, return_value=driver):
            self.assertIsNone(self.dp._amd_arch(0))
            self.assertIsNone(self.dp.family_of(self.dp._amd_arch(0)))


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_TRITON, "triton not installed")
class SecondOutputRulesTest(unittest.TestCase):
    """Second-output rules (cost-based revival): where they apply, and that they fit."""

    def test_fp8_rule_boundaries(self):
        rule = ta._AMD_DIRECT_SECOND_CONFIGS["rdna4"]["fp8"][0]
        lo, hi, min_rows, (bb, bk, _, warps, stages) = rule
        ordinary = lambda d: ta._direct_config("rdna4", True, True, d)
        for d in (lo + 1, 96, hi):
            with self.subTest(d=d):
                self.assertEqual(ta._direct_config("rdna4", True, True, d, second_rows=min_rows),
                                 (True, bb, bk, max(16, triton.next_power_of_2(d)), warps, stages))
                # Below the batch size, without a second output, or off RDNA4: unchanged.
                for got in (ta._direct_config("rdna4", True, True, d, second_rows=min_rows - 1),
                            ta._direct_config("rdna4", True, True, d)):
                    self.assertEqual(got, ordinary(d))
        for d in (lo, hi + 64):
            self.assertEqual(ta._direct_config("rdna4", True, True, d, second_rows=1 << 20), ordinary(d))
        for family in (None, "cdna3", "cdna4", "rdna3"):
            self.assertEqual(ta._direct_config(family, True, True, 128, second_rows=1 << 20),
                             ta._direct_config(family, True, True, 128))
        # BF16/FP16 and FP32 have no second-output rule.
        for reduced in (True, False):
            self.assertEqual(ta._direct_config("rdna4", reduced, False, 128, second_rows=1 << 20),
                             ta._direct_config("rdna4", reduced, False, 128))

    def test_int8_rule_boundaries(self):
        lo, hi, min_rows, config = ta._AMD_INT8_SECOND_CONFIGS["rdna4"][0]
        for d in (16, hi):
            with self.subTest(d=d):
                full, bb, bk, bd, warps, stages = config
                self.assertEqual(ta._int8_launch_config(d, "rdna4", min_rows, second=True),
                                 (full, bb, bk, max(16, triton.next_power_of_2(d)) if bd is None else bd,
                                  warps, stages))
                self.assertEqual(ta._int8_launch_config(d, "rdna4", min_rows),
                                 ta._int8_launch_config(d, "rdna4", min_rows, second=False))
                self.assertEqual(ta._int8_launch_config(d, "rdna4", min_rows - 1, second=True),
                                 ta._int8_launch_config(d, "rdna4", min_rows - 1))
        self.assertEqual(ta._int8_launch_config(hi + 64, "rdna4", 1 << 20, second=True),
                         ta._int8_launch_config(hi + 64, "rdna4", 1 << 20))
        self.assertEqual(ta._int8_launch_config(64, None, 1 << 20, second=True),
                         ta._int8_launch_config(64, None, 1 << 20))

    def test_fp8_rule_fits_lds(self):
        budget = dp.profile_for_arch("gfx1200").lds_bytes
        lo, hi, min_rows, _ = ta._AMD_DIRECT_SECOND_CONFIGS["rdna4"]["fp8"][0]
        for d in (lo + 1, hi):
            full_d, bb, bk, bd, warps, stages = ta._direct_config(
                "rdna4", True, True, d, second_rows=min_rows)
            for variant, (second, label) in SECOND_VARIANTS.items():
                with self.subTest(d=d, outputs=variant):
                    cx = dict(BLOCK_B=bb, BLOCK_K=bk, BLOCK_D=bd, FULL_D=full_d, REDUCED=True,
                              FP16=False, FP8=True, WIDE_CENTROID=False, x_desc=None,
                              centroid_desc=None, SPHERICAL=False)
                    extra_sig, extra_cx = _second_args(
                        dict(second_ptr=("*fp32", "second"), second_label_ptr=("*i32", "buffer"),
                             pending_ptr=("*i32", "caller")),
                        second, label, True, defer=d <= ta._DEFER_SECOND_LABEL_MAX_D)
                    cx.update(extra_cx)
                    sig = dict(ASSIGN_SIG, x_ptr="*fp8e4nv", centroid_ptr="*fp8e4nv", **extra_sig)
                    kernel = _compile(ta._assign_kernel, sig, cx, "gfx1200", warps, stages)
                    self.assertLessEqual(kernel.metadata.shared, budget)
