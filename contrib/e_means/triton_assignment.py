# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Triton nearest-centroid assignment and dense CUDA EMA for E-means.

Dispatch uses fixed shape and dtype rules without runtime autotuning. Kernels
stream centroid tiles with bounded score workspaces instead of materializing
the native backend's row-by-centroid score tensor.
"""

from functools import lru_cache

import torch

try:
    import triton
    import triton.language as tl
except ImportError as error:
    raise ImportError(
        "Triton assignment requires the triton package"
    ) from error

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None

try:
    from triton.language.extra.cuda import libdevice as _fp8_libdevice
except ImportError:
    _fp8_libdevice = None

from .device_profile import nvidia_capability


class _FastLaunch:
    """e-means-rocm: launch a JIT kernel through its compiled handle, skipping Triton's binder.

    Triton (3.8, 3.9) specializes every argument on every launch: in Python, per tensor, its 16-byte
    alignment and (AMD buffer ops) whether its storage fits 2 GiB; about 20 us per launch of the
    revival kernels, a third of a 200k-row fit's wall time. The key here records the same facts
    (tensor dtype, alignment, storage under 2 GiB; integer == 1, % 16, width class; every
    constexpr and launch option), finer or equal to Triton's, so a hit can only name the kernel
    Triton would choose. A miss (or any unhandled argument type, debug/instrumentation mode, a
    pre-run hook) goes through the normal launch, which compiles and returns the kernel to cache.
    EMEANS_ROCM_FAST_LAUNCH=0 turns it off; EMEANS_ROCM_CHECK_FAST_LAUNCH=1 also runs Triton's
    own lookup on every hit and raises if it names another kernel (used by the tests).

    It copies private Triton internals, so it runs only where they were verified: a ROCm (HIP)
    torch with Triton 3.8.x or 3.9.x and every attribute it reads present. 3.9 adds the
    fpsan_homomorphic_casts compilation knob to every launch's options; a launch with it set goes
    through Triton. Elsewhere, NVIDIA included,
    every launch is Triton's own.
    """

    _MAX_ENTRIES = 512
    # Read once at import: the switches are for tests and debugging, not toggled mid-run.
    _ENABLED = __import__("os").environ.get("EMEANS_ROCM_FAST_LAUNCH") != "0"
    _CHECK = __import__("os").environ.get("EMEANS_ROCM_CHECK_FAST_LAUNCH") == "1"
    _VERIFIED_TRITON = ("3.8.", "3.9.")
    _supported = None  # decided on first launch: _verified()

    @classmethod
    def _verified(cls):
        if cls._supported is None:
            try:
                from triton.compiler.compiler import CompiledKernel
                from triton.runtime.jit import JITFunction, compute_cache_key  # noqa: F401
                knobs = triton.knobs
                cls._supported = bool(
                    torch.version.hip is not None
                    and triton.__version__.startswith(cls._VERIFIED_TRITON)
                    and hasattr(knobs.runtime, "add_stages_inspection_hook")
                    and hasattr(knobs.runtime, "launch_enter_hook") and hasattr(knobs.runtime, "launch_exit_hook")
                    and hasattr(knobs.compilation, "instrumentation_mode")
                    and hasattr(CompiledKernel, "launch_metadata") and hasattr(CompiledKernel, "run")
                    and hasattr(JITFunction, "run") and hasattr(triton.runtime, "driver"))
            except Exception:
                cls._supported = False
        return cls._supported

    def __init__(self, fn):
        self.fn = fn
        params = fn.signature.parameters
        self.names = list(params)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.defaults = [p.default for p in params.values()]
        self.cache = {}

    @staticmethod
    def _spec(value):
        if isinstance(value, torch.Tensor):
            return (value.dtype, value.data_ptr() % 16 == 0, value.untyped_storage().size() <= _INT32_MAX)
        if isinstance(value, bool):
            return ("b", value)
        if isinstance(value, int):
            width = (0 if -2**31 <= value < 2**31 else 1 if 0 <= value < 2**63
                     else 2 if 0 <= value < 2**64 else 3)
            return ("i", value == 1, value % 16 == 0, width)
        if isinstance(value, float):
            return ("f",)
        if value is None:
            return ("n",)
        raise TypeError  # constexpr values are keyed by value below

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launch(grid, args, kwargs)

    def launch(self, grid, args, kwargs):
        fn = self.fn
        if not (self._ENABLED and self._verified()) or callable(grid):
            return fn.run(*args, grid=grid, warmup=False, **kwargs)
        knobs = triton.knobs
        if (fn.pre_run_hooks or knobs.runtime.debug
                or kwargs.get("debug") or knobs.compilation.instrumentation_mode
                or getattr(knobs.compilation, "fpsan_homomorphic_casts", False)  # Triton 3.9
                or knobs.runtime.add_stages_inspection_hook is not None):
            return fn.run(*args, grid=grid, warmup=False, **kwargs)
        values = list(args) + self.defaults[len(args):]
        options = []
        for name, value in kwargs.items():
            i = self.index.get(name)
            if i is None:
                options.append((name, value))
            elif i < len(args):  # given twice: let Triton raise its TypeError
                return fn.run(*args, grid=grid, warmup=False, **kwargs)
            else:
                values[i] = value
        driver = triton.runtime.driver
        device = driver.active.get_current_device()
        try:
            spec = tuple(value if p.is_constexpr else self._spec(value) for p, value in zip(fn.params, values))
            key = (device, spec, tuple(sorted(options)))
            kernel = self.cache.get(key)
        except TypeError:
            return fn.run(*args, grid=grid, warmup=False, **kwargs)
        if kernel is None:
            kernel = fn.run(*args, grid=grid, warmup=False, **kwargs)
            if kernel is not None:
                if len(self.cache) >= self._MAX_ENTRIES:
                    self.cache.clear()
                self.cache[key] = kernel
            return kernel
        if self._CHECK:
            self._check(device, kernel, args, kwargs)
        not_present = object()
        for (name, _), (val, globals_dict) in fn.used_global_vals.items():
            if globals_dict.get(name, not_present) != val:
                return fn.run(*args, grid=grid, warmup=False, **kwargs)  # raises as Triton does
        stream = driver.active.get_current_stream(device)
        grid = tuple(grid)
        g1 = grid[1] if len(grid) > 1 else 1
        g2 = grid[2] if len(grid) > 2 else 1
        launch_metadata = kernel.launch_metadata(grid, stream, *values)  # as JITFunction.run
        kernel.run(grid[0], g1, g2, stream, kernel.function, kernel.packed_metadata, launch_metadata,
                   knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook, *values)
        return kernel

    def _check(self, device, kernel, args, kwargs):
        from triton import knobs
        from triton.runtime.jit import compute_cache_key
        fn = self.fn
        kwargs = dict(kwargs, debug=kwargs.get("debug", fn.debug) or knobs.runtime.debug,
                      instrumentation_mode=knobs.compilation.instrumentation_mode)
        if hasattr(knobs.compilation, "fpsan_homomorphic_casts"):  # Triton 3.9, as JITFunction.run
            kwargs["fpsan_homomorphic_casts"] = knobs.compilation.fpsan_homomorphic_casts
        kernel_cache, kernel_key_cache, _, _, binder = fn.device_caches[device]
        _, specialization, options = binder(*args, **kwargs)
        expected = kernel_cache.get(compute_cache_key(kernel_key_cache, specialization, options))
        if expected is not kernel:
            raise RuntimeError(f"fast launch of {fn.fn.__name__} chose a different compiled kernel")


_FAST_LAUNCHERS = {}


def _fast(fn):
    """The cached _FastLaunch of a JIT kernel: _fast(kernel)[grid](*args, **kwargs).

    Anything else (a test's mock, an already-wrapped kernel) is returned unchanged.
    """
    if not isinstance(fn, triton.runtime.jit.JITFunction):
        return fn
    launcher = _FAST_LAUNCHERS.get(fn)
    if launcher is None:
        launcher = _FAST_LAUNCHERS[fn] = _FastLaunch(fn)
    return launcher


_INT32_MAX = 2**31 - 1
# e-means-rocm: FP fusion for the kernels that never set it, explicitly. It is Triton 3.8's and 3.9's
# default (3.9 warns when it is left unset), so results do not change; Triton 3.10 turns the default
# off, which would change these kernels' rounding. Kernels whose numerics need it off pass False.
_FP_FUSION = True
# ROCm (10.1) Triton keeps num_stages - 1 LDS copies of each streamed tile; at three
# stages the FP16/BF16 tiles exceed the 64 KiB LDS of gfx942 (MI300X/MI325X).
_NUM_STAGES = 2 if torch.version.hip else 3
_SPLIT_K_BLOCK_B = 64
_SPLIT_K_BLOCK_K = 128
_SPLIT_K_BLOCK_D = 128
_SPLIT_K_MAX_PARTITIONS = 128
_SPLIT_K_NUM_WARPS = 8
_SPLIT_K_NUM_STAGES = _NUM_STAGES
# Small empirical occupancy target; not a hardware legality constraint.
_SPLIT_K_TARGET_PROGRAMS = 512
_SPLIT_K_MIN_TILES_PER_PARTITION = 4
_DIRECT_BLOCK_B = 64
_DIRECT_BLOCK_K = 256
_DIRECT_REDUCED_BLOCK_D = 64
_DIRECT_FP32_BLOCK_D = 32
_FLOAT8_E4M3FN = getattr(torch, "float8_e4m3fn", None)
_FULL_D_MAX_D = 128
_FULL_D_CONFIG = (64, 128, 4, _NUM_STAGES)
_INT8_BLOCK_B = 128
_INT8_BLOCK_K = 256
_INT8_BLOCK_D = 128
_INT8_PREPARE_BLOCK_D = 256
_INT8_MAX_D = 43919
_INT8_D_ALIGNMENT = 16
# Per-family direct-kernel configurations for AMD (W6). NVIDIA, and AMD families
# without an entry, keep the constants above. Each rule is (max_d, (BLOCK_B, BLOCK_K,
# BLOCK_D, num_warps, num_stages)); the first rule with d <= max_d applies. BLOCK_D is
# None on the FULL_D path (64 < d <= 128, reduced precision), where it is d rounded up.
# rdna4 (gfx120x): chosen with tools/tune_assign.py on an RX 9060 XT (gfx1200, ROCm
# 10.1, Triton 3.8); comments give the speed-up over the constants above from
# `tune_assign.py --compare` at 65,536 rows (v0.1). Re-measured 2026-11-20 with the
# current table (d = 32 to 768, k = 1,024 to 16,384): BF16/FP16 1.06-2.80x at 65,536 rows
# and 0.95-3.45x at 2,048 rows, FP32 1.04-1.40x; same labels, or distances equal within
# FP32 rounding where tie order differs. BF16 training (warm train(), 3 epochs) is 1.0x
# at 200k x 64, 1.26x at 1M x 128 and 1.80x at 4M x 128.
# d <= 64 was re-chosen in v0.2 over 2,048 to 262,144 rows: the v0.1 picks ranged from
# 0.55x to 1.72x of the constants (worst on small batches); this one stays at
# 0.96-1.69x for every row count and k = 1,024 to 16,384.
_AMD_DIRECT_CONFIGS = {
    "rdna4": {
        "reduced": (
            (64, (32, 256, 32, 4, 2)),          # all batch sizes, see above
            (128, (128, 64, None, 8, 1)),       # FULL_D, 1.6-2.4x
            (None, (64, 256, 64, 8, 2)),        # BLOCK_B 64, not 128: 2.1-2.7x
        ),
        "fp32": (
            (None, (64, 64, 16, 4, 3)),         # 1.2-1.7x
        ),
        # FP8 (E4M3; rows and centroids are padded to d % 64 == 0), v0.2: swept with
        # `tune_assign.py --dtypes fp8` at 65,536 and 4,096 rows, then the candidates
        # timed from 2,048 to 262,144 rows (k = 1,024 and 16,384); these are the ones
        # that hold up at every batch size (re-measured 2026-11-20 over d = 64 to 768:
        # 1.22-2.74x at 65,536 rows, 0.99-2.75x at 2,048). Per rule, over the constants:
        "fp8": (
            (64, (32, 256, 64, 4, 1)),          # 0.98-1.87x
            (128, (32, 256, None, 4, 1)),       # FULL_D, 2.07-2.89x
            (None, (64, 256, 64, 8, 1)),        # 1.37-2.21x
        ),
    },
    # cdna4 (gfx950, MI350): not tuned and never run. These are the constants above,
    # except BLOCK_B 64 instead of 128 at d > 128: the 128-row BF16/FP16 tile compiles
    # to 96 KiB of LDS on gfx950 (Triton 3.8), over the 64 KiB budget device_profile
    # assumes for cdna4 until measured. TO TEST on MI350 hardware: if its per-workgroup
    # LDS is larger, raise cdna4's lds_bytes and drop this entry (and the cdna4 split-K
    # stage cap below) after timing both.
    "cdna4": {
        "reduced": (
            (64, (_DIRECT_BLOCK_B, _DIRECT_BLOCK_K, _DIRECT_REDUCED_BLOCK_D, 8, _NUM_STAGES)),
            (128, (_FULL_D_CONFIG[0], _FULL_D_CONFIG[1], None, _FULL_D_CONFIG[2],
                   _FULL_D_CONFIG[3])),
            (None, (_DIRECT_BLOCK_B, _DIRECT_BLOCK_K, _DIRECT_REDUCED_BLOCK_D, 8, _NUM_STAGES)),
        ),
    },
}


# Rules for launches that also return the second-nearest distance (cost-based revival,
# upstream b14b3d69): (lo, hi, min_rows, config), used for lo < d <= hi from min_rows rows,
# before the family's ordinary rules. Swept with `tune_assign.py --second` (65,536 rows,
# k = 4,096), then timed against the ordinary rule at 2,048 to 262,144 rows and k = 1,024 and
# 16,384 (2026-11-26, RX 9060 XT); kept only where they win at every batch size they cover.
_AMD_DIRECT_SECOND_CONFIGS = {
    "rdna4": {
        "fp8": ((64, 128, 8192, (64, 64, None, 4, 1)),),   # FULL_D, 1.46-2.31x (2,048 rows: 0.54x)
    },
}
_AMD_INT8_SECOND_CONFIGS = {
    "rdna4": (
        (0, 64, 16384, (True, 64, 128, None, 4, 1)),       # 1.15-1.74x (8,192 rows: 0.73x)
    ),
}


def _second_rule(rules, d, second_rows):
    """The config of the first second-output rule covering d and second_rows, or None."""
    if second_rows is None:
        return None
    for lo, hi, min_rows, config in rules:
        if lo < d <= hi and second_rows >= min_rows:
            return config
    return None


def _direct_config(family, is_reduced, is_fp8, d, wide_rows_ok=True, second_rows=None):
    """Direct-kernel (FULL_D, BLOCK_B, BLOCK_K, BLOCK_D, num_warps, num_stages).

    ``family`` is the AMD architecture family, or None on NVIDIA and untuned devices
    (then the module constants apply, as upstream). ``wide_rows_ok`` says whether the
    tensors allow the 128-row reduced-precision tile at d > 128 (unit stride,
    16-element pitch, 16-byte alignment). ``second_rows`` is the row count of a launch that
    also returns the second-nearest distance (None otherwise): such launches use
    _AMD_DIRECT_SECOND_CONFIGS where one applies. Pure, so tests can check every family.
    """
    full_d = is_reduced and _DIRECT_REDUCED_BLOCK_D < d <= _FULL_D_MAX_D
    direct_block_d = _DIRECT_REDUCED_BLOCK_D if is_reduced else _DIRECT_FP32_BLOCK_D
    # E4M3 benefits from a wider contraction tile when it adds no padded work.
    if (is_fp8 and triton.cdiv(d, 128) * 128
            == triton.cdiv(d, _DIRECT_REDUCED_BLOCK_D) * _DIRECT_REDUCED_BLOCK_D):
        direct_block_d = 128
    rules = _AMD_DIRECT_CONFIGS.get(family) if family is not None else None
    kind = "fp8" if is_fp8 else "reduced" if is_reduced else "fp32"
    second = _second_rule(_AMD_DIRECT_SECOND_CONFIGS.get(family, {}).get(kind, ()), d, second_rows)
    if second is not None:
        block_b, block_k, block_d, num_warps, num_stages = second
        if full_d:
            block_d = max(16, triton.next_power_of_2(d))
        return full_d, block_b, block_k, block_d, num_warps, num_stages
    for max_d, config in (rules or {}).get(kind, ()):
        if max_d is None or d <= max_d:
            block_b, block_k, block_d, num_warps, num_stages = config
            if full_d:
                block_d = max(16, triton.next_power_of_2(d))
            return full_d, block_b, block_k, block_d, num_warps, num_stages
    if full_d:
        block_b, block_k, num_warps, num_stages = _FULL_D_CONFIG
        return full_d, block_b, block_k, max(16, triton.next_power_of_2(d)), num_warps, num_stages
    block_b = (128 if is_reduced and not is_fp8 and d > _FULL_D_MAX_D and d % 16 == 0
               and wide_rows_ok else _DIRECT_BLOCK_B)
    block_k = _DIRECT_BLOCK_K if is_reduced else 128
    return False, block_b, block_k, direct_block_d, 8, _NUM_STAGES


def _amd_family(device):
    """AMD architecture family of a device, or None on NVIDIA (and CPU)."""
    if torch.version.hip is None:
        return None
    from .device_profile import device_profile

    return device_profile(device).family


def _amd_direct_config(device, is_reduced, d, fp8=False):
    """Tuned (BLOCK_B, BLOCK_K, BLOCK_D, num_warps, num_stages) on AMD, else None.

    FP8 uses the family's "fp8" rules, or the constants when it has none.
    """
    if torch.version.hip is None:
        return None
    from .device_profile import device_profile

    rules = _AMD_DIRECT_CONFIGS.get(device_profile(device).family)
    if rules is None:
        return None
    kind = "fp8" if fp8 else "reduced" if is_reduced else "fp32"
    for max_d, config in rules.get(kind, ()):
        if max_d is None or d <= max_d:
            return config
    return None


# INT8 pipeline stages per AMD family (v0.2). Upstream hard-codes num_stages=3, which
# fits gfx942 but not the other families: ROCm Triton 3.8 compiles the INT8 kernel to
# this much LDS (bytes; tests/torch_test_e_means_int8_compile.py re-checks it offline):
#
#   path (BLOCK_D)        stages:  1      2      3
#   FULL_D 128   gfx950        16384  33792  50176    gfx11xx/gfx120x  16384  17408  33792
#   FULL_D 256   gfx950        32768  66560  99328    gfx11xx/gfx120x  32768  33792  66560
#   tiled  128   gfx950        16384  81920 114688    gfx11xx/gfx120x  16384  49152  81920
#   gfx942: 16384 (32768 for FULL_D 256) at any stage count.
#
# Each entry is the largest stage count (at most upstream's 3) inside the family's
# 64 KiB LDS budget (device_profile; conservative for cdna4 and rdna3). Chosen for
# fit, not speed: tune on hardware.
_AMD_INT8_STAGES = {
    #         FULL_D 128, FULL_D 256, tiled
    "cdna3": (3, 3, 3),
    "cdna4": (3, 1, 1),
    "rdna3": (3, 2, 2),
    "rdna4": (3, 2, 2),
}


# Tuned INT8 configurations per AMD family, same rule format as _AMD_DIRECT_CONFIGS
# with (FULL_D, BLOCK_B, BLOCK_K, BLOCK_D, num_warps, num_stages); BLOCK_D None on the
# FULL_D path means physical_d rounded up to a power of two. Families without an entry
# use _int8_default_config.
# rdna4 (gfx120x): chosen with `tools/tune_assign.py --dtypes int8` on an RX 9060 XT
# (gfx1200, ROCm 10.1, Triton 3.8; 65,536 rows, d = 32 to 768, k = 1,024 to 16,384:
# 21 shapes, every candidate with distances and labels identical to the default).
# Comments give the speed-up over _int8_default_config from the sweep; re-measured
# 2026-11-20 with the small-batch rules (d = 32 to 768): 2.99-8.51x at 65,536 rows,
# 2.57-10.4x at 2,048 rows. One stage won on every shape.
# Small-batch INT8 rules, (max_physical_d, max_rows, config), tried before
# _AMD_INT8_CONFIGS for batches of at most max_rows rows: the main table was tuned at
# 65,536 rows, and its 128-row tiles leave work-groups idle on small batches. rdna4:
# 1.2-1.9x at 2,048 rows; at 4,096 rows 0.96-1.09x for d <= 128 and 0.93-1.0x at
# d = 256, hence the lower bound there.
_AMD_INT8_SMALL_CONFIGS = {
    "rdna4": (
        (128, 4096, (True, 64, 256, None, 8, 1)),
        (256, 2048, (True, 64, 128, 256, 8, 1)),
    ),
}
_AMD_INT8_CONFIGS = {
    "rdna4": (
        (64, (True, 128, 128, None, 4, 1)),     # no padding of D to 128: 5.2-8.5x
        (128, (True, 128, 64, 128, 4, 1)),      # 2.5-3.4x
        (256, (True, 128, 64, 256, 8, 1)),      # 4.8-6.0x
        (None, (False, 64, 256, 128, 8, 1)),    # 2.8-2.9x
    ),
}


def _int8_default_config(physical_d, family=None):
    """Upstream INT8 launch configuration; on AMD with the family's stage count."""
    full_d = physical_d <= 256
    # Wider operands retain the original launch configuration.
    block_b, block_k, num_warps = (128, 128, 4) if full_d else (_INT8_BLOCK_B, _INT8_BLOCK_K, 8)
    block_d = (triton.next_power_of_2(max(_INT8_BLOCK_D, physical_d))
               if full_d else _INT8_BLOCK_D)
    num_stages = 3
    if family is not None:
        stages = _AMD_INT8_STAGES[family]
        num_stages = stages[2] if not full_d else stages[0] if block_d <= 128 else stages[1]
    return full_d, block_b, block_k, block_d, num_warps, num_stages


def _int8_launch_config(physical_d, family=None, rows=None, second=False):
    """INT8 assignment (FULL_D, BLOCK_B, BLOCK_K, BLOCK_D, num_warps, num_stages).

    ``family`` is the AMD architecture family, or None on NVIDIA (upstream settings).
    ``second``: the launch also returns the second-nearest distance; then
    _AMD_INT8_SECOND_CONFIGS applies where it covers physical_d and rows.
    Pure, so offline compile tests can check every family's configuration.
    """
    config = _second_rule(_AMD_INT8_SECOND_CONFIGS.get(family, ()), physical_d,
                          rows if second else None)
    if config is not None:
        full_d, block_b, block_k, block_d, num_warps, num_stages = config
        if full_d and block_d is None:
            block_d = max(16, triton.next_power_of_2(physical_d))
        return full_d, block_b, block_k, block_d, num_warps, num_stages
    rules = tuple((max_d, config) for max_d, max_rows, config
                  in _AMD_INT8_SMALL_CONFIGS.get(family, ())
                  if rows is not None and rows <= max_rows)
    for max_d, config in rules + _AMD_INT8_CONFIGS.get(family, ()):
        if max_d is None or physical_d <= max_d:
            full_d, block_b, block_k, block_d, num_warps, num_stages = config
            if full_d and block_d is None:
                block_d = max(16, triton.next_power_of_2(physical_d))
            return full_d, block_b, block_k, block_d, num_warps, num_stages
    return _int8_default_config(physical_d, family)


_MAX_K = 2**31 - max(
    _SPLIT_K_MAX_PARTITIONS,
    _SPLIT_K_BLOCK_K,
    _DIRECT_BLOCK_K,
)


_int8_libdevice = None


@lru_cache(maxsize=None)
def _cuda_assignment_device_properties(device_index):
    """Read the tensor device's capability and Triton launch limit once."""
    capability = torch.cuda.get_device_capability(device_index)
    properties = triton.runtime.driver.active.utils.get_device_properties(device_index)
    return capability, properties["max_shared_mem"]


def _full_d_config(device):
    if torch.version.hip is not None:
        return _FULL_D_CONFIG
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    capability, shared_limit = _cuda_assignment_device_properties(device_index)
    if capability >= (8, 0) or shared_limit >= 98304:
        return _FULL_D_CONFIG
    # Triton 3.9's CUDA SIMT full-D dot holds FP32 B64/D128 and D128/K128
    # operand tiles (98304 bytes), independent of pipeline depth. K64 fits
    # 65536 bytes without changing the full-D contraction or stage count.
    if shared_limit < 65536:
        raise RuntimeError(
            "Triton full-D CUDA SIMT assignment (B64/K64/D128, 4 warps, %d stages) "
            "requires at least 65536 bytes of shared memory on cuda:%d; "
            "device limit is %d" % (_NUM_STAGES, device_index, shared_limit)
        )
    block_b, _, num_warps, num_stages = _FULL_D_CONFIG
    return block_b, 64, num_warps, num_stages


def _load_int8_libdevice():
    """Load the INT8 rounding dependency only when INT8 is selected."""
    global _int8_libdevice
    if _int8_libdevice is None:
        try:
            from triton.language.extra import libdevice
        except ImportError as error:
            raise ImportError(
                "INT8 assignment requires Triton libdevice support"
            ) from error
        if not hasattr(libdevice, "rint"):
            raise ImportError(
                "INT8 assignment requires Triton libdevice.rint support"
            )
        _int8_libdevice = libdevice
    return _int8_libdevice


def _centroid_offset_is_wide(shape, stride):
    """Return whether any physical centroid lane needs int64."""
    physical_k = max(
        triton.cdiv(shape[0], _DIRECT_BLOCK_K) * _DIRECT_BLOCK_K,
        shape[0] + _SPLIT_K_BLOCK_K - 1,
    )
    physical_d = (
        triton.cdiv(shape[1], _SPLIT_K_BLOCK_D) * _SPLIT_K_BLOCK_D
    )
    maximum = (physical_k - 1) * stride[0] + (physical_d - 1) * stride[1]
    return maximum > _INT32_MAX


@triton.jit
def _selected_fp8_distance(
    x_ptr, centroid_ptr, row, label, D,
    stride_xb, stride_xd, stride_ck, stride_cd,
    row_mask, BLOCK_D: tl.constexpr,
):
    distance = tl.full(row.shape, 0.0, tl.float32)
    for d0 in range(0, D, BLOCK_D):
        column = d0 + tl.arange(0, BLOCK_D)
        mask = row_mask[:, None] & (column[None, :] < D)
        x = tl.load(
            x_ptr + row[:, None] * stride_xb + column[None, :] * stride_xd,
            mask=mask, other=0.0,
        ).to(tl.float32)
        c = tl.load(
            centroid_ptr + label[:, None].to(tl.int64) * stride_ck
            + column[None, :].to(tl.int64) * stride_cd,
            mask=mask, other=0.0,
        ).to(tl.float32)
        delta = x - c
        distance += tl.sum(delta * delta, axis=1)
    return distance


@triton.jit
def _merge_second(score, block_score, block_label, best_score, second):
    """Running exact second-best score: a tile's best beating the best demotes it."""
    column = tl.arange(0, score.shape[1])[None, :]
    block_second = tl.min(tl.where(column == block_label[:, None], float("inf"), score), axis=1)
    return tl.where(block_score < best_score, tl.minimum(best_score, block_second),
                    tl.minimum(second, block_score))


@triton.jit
def _merge_second_label(score, block_score, block_label, best_score, best_label, second,
                        second_label, pending, offset, DEFER: tl.constexpr = True):
    """``_merge_second`` that also carries the second-best centroid index.

    The index is known in every case but one: a tile that beats the row's best
    and whose own second beats the old best. That tile's own second column is
    not searched here (it would cost an indexed reduction on every tile);
    the row is marked ``pending`` with the tile's first centroid and its label
    is resolved after the scan (``_resolve_second_kernel``), where the row's
    best lies in that same tile. ``block_label`` is tile-local, ``offset`` the
    tile's first centroid, ``best_label`` / ``second_label`` global indices.

    With ``DEFER`` off (wide rows, where resolving a pending row costs a whole
    tile of CUDA-core work), the column is searched in the scan instead, but
    only on tiles where some row of the program needs it.
    """
    column = tl.arange(0, score.shape[1])[None, :]
    block_second = tl.min(tl.where(column == block_label[:, None], float("inf"), score), axis=1)
    better = block_score < best_score
    old_best_second = best_score <= block_second
    replaced = block_score < second
    own = -1
    if not DEFER:
        own = tl.zeros_like(second_label)
        if tl.max((better & ~old_best_second).to(tl.int32), axis=0) > 0:
            own = tl.min(tl.where(
                (score == block_second[:, None]) & (column != block_label[:, None]), column, 2**30),
                axis=1).to(tl.int32) + offset
    label = tl.where(better, tl.where(old_best_second, best_label, own),
                     tl.where(replaced, block_label.to(tl.int32) + offset, second_label))
    if DEFER:
        pending = tl.where(better, tl.where(old_best_second, -1, offset), tl.where(replaced, -1, pending))
    second = tl.where(better, tl.minimum(best_score, block_second), tl.minimum(second, block_score))
    return second, label, pending


@triton.jit
def _resolve_second_kernel(x_ptr, centroid_ptr, centroid_norm_ptr, label_ptr, second_label_ptr,
                           pending_ptr, B, K, D, stride_xb, stride_xd, stride_ck, stride_cd,
                           TILE: tl.constexpr, BLOCK_D: tl.constexpr, ROWS: tl.constexpr,
                           FP16: tl.constexpr):
    """Second label of each pending row: the nearest centroid of its pending
    tile other than its best (ties to the lower index). Pending rows are rare,
    so a program whose rows have none returns at once."""
    first = tl.program_id(0).to(tl.int64) * ROWS
    lanes = first + tl.arange(0, ROWS).to(tl.int64)
    tiles = tl.load(pending_ptr + lanes, mask=lanes < B, other=-1)
    if tl.max(tiles, axis=0) >= 0:
        for r in range(ROWS):
            row = first + r
            tile = tl.load(pending_ptr + row, mask=row < B, other=-1)
            if tile >= 0:
                centroid = tile + tl.arange(0, TILE)
                valid = centroid < K
                score = tl.zeros((TILE,), tl.float32)
                for d0 in range(0, D, BLOCK_D):
                    column = d0 + tl.arange(0, BLOCK_D)
                    xr = tl.load(x_ptr + row * stride_xb + column * stride_xd, mask=column < D, other=0.0)
                    xr = (xr.to(tl.float16) if FP16 else xr.to(tl.bfloat16)).to(tl.float32)
                    c = tl.load(centroid_ptr + centroid[:, None].to(tl.int64) * stride_ck
                                + column[None, :] * stride_cd,
                                mask=valid[:, None] & (column[None, :] < D), other=0.0)
                    score += tl.sum(c.to(tl.float32) * xr[None, :], axis=1)
                best = tl.load(label_ptr + row).to(tl.int32)
                score = tl.load(centroid_norm_ptr + centroid, mask=valid, other=float("inf")) - 2.0 * score
                score = tl.where((centroid == best) | ~valid, float("inf"), score)
                _, local = tl.min(score, axis=0, return_indices=True, return_indices_tie_break_left=True)
                tl.store(second_label_ptr + row, tile + local.to(tl.int32))


@triton.jit
def _merge_second_id(score, block_score, block_local, start, best_score, best_label, second, second_label):
    column = tl.arange(0, score.shape[1])[None, :]
    other_score, other_local = tl.min(
        tl.where(column != block_local[:, None], score, float("inf")),
        axis=1,
        return_indices=True,
        return_indices_tie_break_left=True,
    )
    other_label = other_local.to(tl.int32) + start
    block_label = block_local.to(tl.int32) + start
    improves = block_score < best_score
    left, left_label = tl.where(improves, best_score, second), tl.where(improves, best_label, second_label)
    right, right_label = tl.where(improves, other_score, block_score), tl.where(improves, other_label, block_label)
    take_right = (right < left) | ((right == left) & (right_label < left_label))
    return tl.where(take_right, right, left), tl.where(take_right, right_label, left_label)


@triton.jit
def _assign_kernel(
    x_ptr,
    centroid_ptr,
    centroid_norm_ptr,
    distance_ptr,
    label_ptr,
    B,
    K,
    D,
    stride_xb,
    stride_xd,
    stride_ck,
    stride_cd,
    BLOCK_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FULL_D: tl.constexpr,
    REDUCED: tl.constexpr,
    FP16: tl.constexpr,
    FP8: tl.constexpr,
    WIDE_CENTROID: tl.constexpr,
    x_desc=None,
    centroid_desc=None,
    SPHERICAL: tl.constexpr = False,
    second_ptr=None,
    SECOND: tl.constexpr = 0,
    second_label_ptr=None,
    SECOND_LABEL: tl.constexpr = 0,
    pending_ptr=None,
    DEFER_SECOND_LABEL: tl.constexpr = True,
):
    row_program = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK_B).to(tl.int64)
    row = row_program * BLOCK_B + lane
    row_mask = row < B
    row_norm = tl.zeros((BLOCK_B,), tl.float32)

    if FULL_D:
        column = tl.arange(0, BLOCK_D)
        full_x = tl.load(
            x_ptr
            + row[:, None] * stride_xb
            + column[None, :] * stride_xd,
            mask=row_mask[:, None] & (column[None, :] < D),
            other=0.0,
        )
        if REDUCED and not FP8:
            full_x = (
                full_x.to(tl.float16) if FP16 else full_x.to(tl.bfloat16)
            )
        if not FP8 and not SPHERICAL:
            x_float = full_x.to(tl.float32)
            row_norm = tl.sum(x_float * x_float, axis=1)
    elif not FP8 and not SPHERICAL:
        for d0 in range(0, D, BLOCK_D):
            column = d0 + tl.arange(0, BLOCK_D)
            x = tl.load(
                x_ptr
                + row[:, None] * stride_xb
                + column[None, :] * stride_xd,
                mask=row_mask[:, None] & (column[None, :] < D),
                other=0.0,
            )
            if REDUCED and not FP8:
                x = x.to(tl.float16) if FP16 else x.to(tl.bfloat16)
            x = x.to(tl.float32)
            row_norm += tl.sum(x * x, axis=1)

    best_score = tl.full((BLOCK_B,), float("inf"), tl.float32)
    best_label = tl.zeros((BLOCK_B,), tl.int32)
    second = best_score
    second_label = tl.full((BLOCK_B,), 2147483647 if FP8 and SECOND else -1, tl.int32)
    pending = tl.full((BLOCK_B,), -1, tl.int32)
    # Only paired-descriptor FP8 uses two halves; pointer tiles stay unchanged.
    halves: tl.constexpr = FP8 and not FULL_D and centroid_desc is not None
    score_k: tl.constexpr = BLOCK_K // 2 if halves else BLOCK_K
    for k0 in range(0, K, BLOCK_K):
        centroid = k0 + tl.arange(0, score_k)
        centroid_mask = centroid < K
        if FULL_D:
            column = tl.arange(0, BLOCK_D)
            column_mask = column < D
            if WIDE_CENTROID:
                centroid_offset = (
                    centroid[:, None].to(tl.int64) * stride_ck
                    + column[None, :].to(tl.int64) * stride_cd
                )
            else:
                centroid_offset = (
                    centroid[:, None] * stride_ck
                    + column[None, :] * stride_cd
                )
            c = tl.load(
                centroid_ptr + centroid_offset,
                mask=centroid_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            if FP8:
                score = tl.dot(
                    full_x,
                    tl.trans(c),
                    out_dtype=tl.float32,
                    max_num_imprecise_acc=max(32, BLOCK_D),
                )
            else:
                score = tl.dot(
                    full_x,
                    tl.trans(c),
                    out_dtype=tl.float32,
                )
        else:
            score = tl.zeros((BLOCK_B, score_k), tl.float32)
            if halves:
                upper_score = tl.zeros((BLOCK_B, score_k), tl.float32)
            for d0 in range(0, D, BLOCK_D):
                column = d0 + tl.arange(0, BLOCK_D)
                column_mask = column < D
                if x_desc is not None:
                    x = x_desc.load([(row_program * BLOCK_B).to(tl.int32), d0])
                    c = centroid_desc.load([k0, d0])
                else:
                    x = tl.load(
                        x_ptr
                        + row[:, None] * stride_xb
                        + column[None, :] * stride_xd,
                        mask=row_mask[:, None] & column_mask[None, :],
                        other=0.0,
                    )
                    if WIDE_CENTROID:
                        centroid_offset = (
                            centroid[:, None].to(tl.int64) * stride_ck
                            + column[None, :].to(tl.int64) * stride_cd
                        )
                    else:
                        centroid_offset = (
                            centroid[:, None] * stride_ck
                            + column[None, :] * stride_cd
                        )
                    c = tl.load(
                        centroid_ptr + centroid_offset,
                        mask=centroid_mask[:, None] & column_mask[None, :],
                        other=0.0,
                    )
                if REDUCED and not FP8:
                    x = x.to(tl.float16) if FP16 else x.to(tl.bfloat16)
                if FP8:
                    score = tl.dot(
                        x,
                        tl.trans(c),
                        acc=score,
                        out_dtype=tl.float32,
                        max_num_imprecise_acc=max(32, BLOCK_D),
                    )
                    if halves:
                        u = centroid_desc.load([k0 + BLOCK_K // 2, d0])
                        upper_score = tl.dot(
                            x, tl.trans(u), acc=upper_score, out_dtype=tl.float32,
                            max_num_imprecise_acc=max(32, BLOCK_D),
                        )
                elif REDUCED:
                    score = tl.dot(
                        x,
                        tl.trans(c),
                        acc=score,
                        out_dtype=tl.float32,
                    )
                else:
                    score = tl.dot(
                        x,
                        tl.trans(c),
                        acc=score,
                        input_precision="ieee",
                        out_dtype=tl.float32,
                    )

        for half in tl.static_range(0, 2 if halves else 1):
            if halves:
                if half == 1:
                    score = upper_score
                centroid = k0 + half * score_k + tl.arange(0, score_k)
                centroid_mask = centroid < K
            norm = tl.load(
                centroid_norm_ptr + centroid,
                mask=centroid_mask,
                other=float("inf"),
            )
            score = norm[None, :] - 2.0 * score
            block_score, block_label = tl.min(
                score,
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            if SECOND and FP8:
                second, second_label = _merge_second_id(
                    score, block_score, block_label, k0 + half * score_k if halves else k0,
                    best_score, best_label, second, second_label)
            elif SECOND_LABEL:
                tile_offset = k0
                if halves:
                    tile_offset += half * score_k
                second, second_label, pending = _merge_second_label(
                    score, block_score, block_label, best_score, best_label, second,
                    second_label, pending, tile_offset, DEFER_SECOND_LABEL)
            elif SECOND:
                second = _merge_second(score, block_score, block_label,
                                       best_score, second)
            block_label = block_label.to(tl.int32) + k0
            if halves:
                block_label += half * score_k
            better = block_score < best_score
            best_score = tl.where(better, block_score, best_score)
            best_label = tl.where(better, block_label, best_label)

    if SPHERICAL:
        distance = best_score
    elif FP8:
        distance = _selected_fp8_distance(
            x_ptr, centroid_ptr, row, best_label, D,
            stride_xb, stride_xd, stride_ck, stride_cd, row_mask, BLOCK_D,
        )
    else:
        distance = tl.maximum(best_score + row_norm, 0.0)
    tl.store(distance_ptr + row, distance, mask=row_mask)
    tl.store(label_ptr + row, best_label.to(tl.int64), mask=row_mask)
    if SECOND:
        if FP8:
            second = _selected_fp8_distance(
                x_ptr,
                centroid_ptr,
                row,
                second_label,
                D,
                stride_xb,
                stride_xd,
                stride_ck,
                stride_cd,
                row_mask,
                BLOCK_D,
            )
            if second_label_ptr is not None:
                tl.store(second_label_ptr + row, second_label.to(tl.int64), mask=row_mask)
        elif not SPHERICAL:
            second = tl.maximum(second + row_norm, 0.0)
        tl.store(second_ptr + row, second, mask=row_mask)
    if SECOND_LABEL:
        tl.store(second_label_ptr + row, second_label, mask=row_mask)
        tl.store(pending_ptr + row, pending, mask=row_mask)


@triton.jit
def _assign_split_k_kernel(
    x_ptr,
    centroid_ptr,
    centroid_norm_ptr,
    partial_score_ptr,
    partial_label_ptr,
    B,
    K,
    D,
    stride_xb,
    stride_xd,
    stride_ck,
    stride_cd,
    PARTITIONS: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FP16: tl.constexpr,
    FP8: tl.constexpr,
    WIDE_CENTROID: tl.constexpr,
    partial_second_ptr=None,
    SECOND: tl.constexpr = 0,
    partial_second_label_ptr=None,
    SECOND_LABEL: tl.constexpr = 0,
    partial_pending_ptr=None,
    DEFER_SECOND_LABEL: tl.constexpr = True,
):
    row_program = tl.program_id(0).to(tl.int64)
    partition = tl.program_id(1)
    lane = tl.arange(0, BLOCK_B).to(tl.int64)
    row = row_program * BLOCK_B + lane
    row_mask = row < B
    partition_size = (K - 1) // PARTITIONS + 1
    centroid_start = partition * partition_size
    centroid_end = tl.minimum(centroid_start + partition_size, K)
    best_score = tl.full((BLOCK_B,), float("inf"), tl.float32)
    best_label = tl.zeros((BLOCK_B,), tl.int32)
    second = best_score
    second_label = tl.full((BLOCK_B,), 2147483647 if FP8 and SECOND else -1, tl.int32)
    pending = tl.full((BLOCK_B,), -1, tl.int32)

    k0 = centroid_start
    while k0 < centroid_end:
        centroid = k0 + tl.arange(0, BLOCK_K)
        centroid_mask = centroid < centroid_end
        score = tl.zeros((BLOCK_B, BLOCK_K), tl.float32)

        for d0 in range(0, D, BLOCK_D):
            column = d0 + tl.arange(0, BLOCK_D)
            column_mask = column < D
            x = tl.load(
                x_ptr
                + row[:, None] * stride_xb
                + column[None, :] * stride_xd,
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            if not FP8:
                x = x.to(tl.float16) if FP16 else x.to(tl.bfloat16)
            if WIDE_CENTROID:
                centroid_offset = (
                    centroid[:, None].to(tl.int64) * stride_ck
                    + column[None, :].to(tl.int64) * stride_cd
                )
            else:
                centroid_offset = (
                    centroid[:, None] * stride_ck
                    + column[None, :] * stride_cd
                )
            c = tl.load(
                centroid_ptr + centroid_offset,
                mask=centroid_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            if FP8:
                score = tl.dot(
                    x,
                    tl.trans(c),
                    acc=score,
                    out_dtype=tl.float32,
                    max_num_imprecise_acc=max(32, BLOCK_D),
                )
            else:
                score = tl.dot(
                    x,
                    tl.trans(c),
                    acc=score,
                    out_dtype=tl.float32,
                )

        norm = tl.load(
            centroid_norm_ptr + centroid,
            mask=centroid_mask,
            other=float("inf"),
        )
        score = norm[None, :] - 2.0 * score
        block_score, block_label = tl.min(
            score,
            axis=1,
            return_indices=True,
            return_indices_tie_break_left=True,
        )
        if SECOND and FP8:
            second, second_label = _merge_second_id(
                score, block_score, block_label, k0, best_score, best_label, second, second_label)
        elif SECOND_LABEL:
            second, second_label, pending = _merge_second_label(
                score, block_score, block_label, best_score, best_label, second, second_label,
                pending, k0, DEFER_SECOND_LABEL)
        elif SECOND:
            second = _merge_second(score, block_score, block_label,
                                   best_score, second)
        block_label = block_label.to(tl.int32) + k0
        better = block_score < best_score
        best_score = tl.where(better, block_score, best_score)
        best_label = tl.where(better, block_label, best_label)
        k0 += BLOCK_K

    offset = row * PARTITIONS + partition
    tl.store(partial_score_ptr + offset, best_score, mask=row_mask)
    tl.store(partial_label_ptr + offset, best_label, mask=row_mask)
    if SECOND:
        tl.store(partial_second_ptr + offset, second, mask=row_mask)
    if SECOND and FP8:
        tl.store(partial_second_label_ptr + offset, second_label, mask=row_mask)
    if SECOND_LABEL:
        tl.store(partial_second_label_ptr + offset, second_label, mask=row_mask)
        tl.store(partial_pending_ptr + offset, pending, mask=row_mask)


@triton.jit
def _reduce_split_k_kernel(
    x_ptr,
    centroid_ptr,
    partial_score_ptr,
    partial_label_ptr,
    distance_ptr,
    label_ptr,
    B,
    D,
    stride_xb,
    stride_xd,
    stride_ck,
    stride_cd,
    PARTITIONS: tl.constexpr,
    BLOCK_PARTITIONS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FP16: tl.constexpr,
    FP8: tl.constexpr,
    SPHERICAL: tl.constexpr = False,
    partial_second_ptr=None,
    second_ptr=None,
    SECOND: tl.constexpr = 0,
    partial_second_label_ptr=None,
    second_label_ptr=None,
    SECOND_LABEL: tl.constexpr = 0,
    partial_pending_ptr=None,
    pending_ptr=None,
):
    row = tl.program_id(0).to(tl.int64)
    if not FP8 and not SPHERICAL:
        row_norm = tl.zeros((), tl.float32)
        for d0 in range(0, D, BLOCK_D):
            column = d0 + tl.arange(0, BLOCK_D)
            x = tl.load(
                x_ptr + row * stride_xb + column * stride_xd,
                mask=column < D,
                other=0.0,
            )
            x = x.to(tl.float16) if FP16 else x.to(tl.bfloat16)
            x = x.to(tl.float32)
            row_norm += tl.sum(x * x, axis=0)

    partition = tl.arange(0, BLOCK_PARTITIONS)
    mask = partition < PARTITIONS
    offset = row * PARTITIONS + partition
    score = tl.load(
        partial_score_ptr + offset,
        mask=mask,
        other=float("inf"),
    )
    # Partitions are in centroid order, so a left tie is the lowest label.
    best_score, best_partition = tl.min(
        score,
        axis=0,
        return_indices=True,
        return_indices_tie_break_left=True,
    )
    partial_label = tl.load(partial_label_ptr + offset, mask=mask, other=0)
    best_label = tl.sum(
        tl.where(partition == best_partition, partial_label, 0), axis=0
    )
    if SPHERICAL:
        distance = best_score
    elif FP8:
        rows = row + tl.arange(0, 1).to(tl.int64)
        labels = best_label + tl.arange(0, 1)
        distance = tl.sum(_selected_fp8_distance(
            x_ptr, centroid_ptr, rows, labels, D,
            stride_xb, stride_xd, stride_ck, stride_cd, rows < B, BLOCK_D,
        ), axis=0)
    else:
        distance = tl.maximum(best_score + row_norm, 0.0)
    tl.store(distance_ptr + row, distance)
    tl.store(label_ptr + row, best_label.to(tl.int64))
    if SECOND:
        # Exact merge: the winner's own second, or another partition's best.
        second = tl.min(tl.where(partition == best_partition, tl.load(
            partial_second_ptr + offset, mask=mask, other=float("inf")), score), axis=0)
        if FP8:
            alternate_scores = tl.where(partition == best_partition, tl.load(
                partial_second_ptr + offset, mask=mask, other=float("inf")), score)
            alternate_labels = tl.where(partition == best_partition, tl.load(
                partial_second_label_ptr + offset, mask=mask, other=2147483647), partial_label)
            second_label = tl.min(tl.where(mask & (alternate_scores == second), alternate_labels, 2147483647), axis=0)
            second = tl.sum(
                _selected_fp8_distance(
                    x_ptr,
                    centroid_ptr,
                    rows,
                    second_label + tl.arange(0, 1),
                    D,
                    stride_xb,
                    stride_xd,
                    stride_ck,
                    stride_cd,
                    rows < B,
                    BLOCK_D,
                ),
                axis=0,
            )
            if second_label_ptr is not None:
                tl.store(second_label_ptr + row, second_label.to(tl.int64))
        elif not SPHERICAL:
            second = tl.maximum(second + row_norm, 0.0)
        tl.store(second_ptr + row, second)
    if SECOND_LABEL:
        # The partition holding the second: the winner's own second, or another partition's best.
        own_label = tl.load(partial_second_label_ptr + offset, mask=mask, other=-1)
        _, second_partition = tl.min(
            tl.where(partition == best_partition, tl.load(
                partial_second_ptr + offset, mask=mask, other=float("inf")), score),
            axis=0, return_indices=True, return_indices_tie_break_left=True)
        second_label = tl.sum(tl.where(partition == second_partition, tl.where(
            partition == best_partition, own_label, partial_label), 0), axis=0)
        own_pending = tl.load(partial_pending_ptr + offset, mask=mask, other=-1)
        pending = tl.sum(tl.where((partition == second_partition) & (partition == best_partition),
                                  own_pending + 1, 0), axis=0) - 1
        tl.store(second_label_ptr + row, second_label)
        tl.store(pending_ptr + row, pending)


@triton.jit
def _stage_int8_rows_kernel(
    x_ptr,
    prepared_ptr,
    D,
    stride_xb,
    stride_xd,
    stride_pb,
    UNSIGNED: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    for d0 in range(0, D, BLOCK_D):
        column = d0 + tl.arange(0, BLOCK_D)
        mask = column < D
        value = tl.load(
            x_ptr + row * stride_xb + column * stride_xd,
            mask=mask,
            other=0,
        )
        if UNSIGNED:
            value = value.to(tl.int16) - 128
        value = tl.where(mask, value, 0).to(tl.int8)
        tl.store(
            prepared_ptr + row * stride_pb + column,
            value,
            mask=column < stride_pb,
        )


@triton.jit
def _prepare_int8_kernel(
    centroid_ptr,
    prepared_ptr,
    norm_ptr,
    D,
    stride_ck,
    stride_cd,
    stride_pk,
    UNSIGNED: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    centroid = tl.program_id(0).to(tl.int64)
    norm = tl.zeros((), tl.int32)
    for d0 in range(0, D, BLOCK_D):
        column = d0 + tl.arange(0, BLOCK_D)
        mask = column < D
        value = tl.load(
            centroid_ptr + centroid * stride_ck + column * stride_cd,
            mask=mask,
            other=0.0,
        )
        if UNSIGNED:
            value = _int8_libdevice.rint(value - 128.0)
        else:
            value = _int8_libdevice.rint(value)
        value = tl.maximum(-128.0, tl.minimum(127.0, value))
        value = tl.where(mask, value, 0).to(tl.int8)
        tl.store(
            prepared_ptr + centroid * stride_pk + column,
            value,
            mask=column < stride_pk,
        )
        value = value.to(tl.int32)
        norm += tl.sum(value * value, axis=0)
    tl.store(norm_ptr + centroid, norm)


@triton.jit
def _assign_int8_kernel(
    x_ptr,
    centroid_ptr,
    centroid_norm_ptr,
    distance_ptr,
    label_ptr,
    B,
    K,
    D,
    stride_xb,
    stride_xd,
    stride_ck,
    stride_cd,
    UNSIGNED: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WIDE_CENTROID: tl.constexpr,
    FULL_D: tl.constexpr,
    PACKED: tl.constexpr,
    second_ptr=None,
    second_label_ptr=None,
    SECOND: tl.constexpr = False,
    x_desc=None,
    centroid_desc=None,
):
    row_program = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK_B).to(tl.int64)
    row = row_program * BLOCK_B + lane
    row_mask = row < B
    row_norm = tl.zeros((BLOCK_B,), tl.int32)

    for d0 in range(0, D, BLOCK_D):
        column = d0 + tl.arange(0, BLOCK_D)
        column_mask = column < D
        value = tl.load(
            x_ptr
            + row[:, None] * stride_xb
            + column[None, :] * stride_xd,
            mask=row_mask[:, None] & column_mask[None, :],
            other=0,
        )
        if UNSIGNED:
            value = value.to(tl.int16) - 128
        value = tl.where(column_mask[None, :], value, 0).to(tl.int8)
        value = value.to(tl.int32)
        row_norm += tl.sum(value * value, axis=1)

    if FULL_D:
        # Keep the narrow row operand resident across the centroid search.
        column = tl.arange(0, BLOCK_D)
        full_x = tl.load(
            x_ptr + row[:, None] * stride_xb + column[None, :] * stride_xd,
            mask=row_mask[:, None] & (column[None, :] < D), other=0,
        )
        if UNSIGNED:
            full_x = full_x.to(tl.int16) - 128
        full_x = tl.where(column[None, :] < D, full_x, 0).to(tl.int8)

    best_score = tl.full((BLOCK_B,), 2147483647, tl.int32)
    best_label = tl.zeros((BLOCK_B,), tl.int32)
    if SECOND:
        second_key = tl.full((BLOCK_B,), 9223372036854775807, tl.int64)
    for k0 in tl.range(0, K, BLOCK_K, flatten=x_desc is not None):
        centroid = k0 + tl.arange(0, BLOCK_K)
        centroid_mask = centroid < K
        score = tl.zeros((BLOCK_B, BLOCK_K), tl.int32)
        if FULL_D:
            column = tl.arange(0, BLOCK_D)
            if WIDE_CENTROID:
                centroid_offset = (
                    centroid[:, None].to(tl.int64) * stride_ck
                    + column[None, :].to(tl.int64) * stride_cd
                )
            else:
                centroid_offset = (
                    centroid[:, None] * stride_ck + column[None, :] * stride_cd
                )
            c = tl.load(
                centroid_ptr + centroid_offset,
                mask=centroid_mask[:, None] & (column[None, :] < D), other=0,
            )
            score = tl.dot(full_x, tl.trans(c), out_dtype=tl.int32)
        else:
            for d0 in range(0, D, BLOCK_D):
                if x_desc is None:
                    column = d0 + tl.arange(0, BLOCK_D)
                    column_mask = column < D
                    value = tl.load(
                        x_ptr
                        + row[:, None] * stride_xb
                        + column[None, :] * stride_xd,
                        mask=row_mask[:, None] & column_mask[None, :],
                        other=0,
                    )
                    if UNSIGNED:
                        value = value.to(tl.int16) - 128
                    value = tl.where(column_mask[None, :], value, 0).to(tl.int8)
                    if WIDE_CENTROID:
                        centroid_offset = (
                            centroid[:, None].to(tl.int64) * stride_ck
                            + column[None, :].to(tl.int64) * stride_cd
                        )
                    else:
                        centroid_offset = (
                            centroid[:, None] * stride_ck
                            + column[None, :] * stride_cd
                        )
                    c = tl.load(
                        centroid_ptr + centroid_offset,
                        mask=centroid_mask[:, None] & column_mask[None, :],
                        other=0,
                    )
                else:
                    value = x_desc.load([tl.program_id(0) * BLOCK_B, d0])
                    c = centroid_desc.load([k0, d0])
                    if UNSIGNED:
                        # Unstaged UINT8: zero-filled centroid tails cancel -128.
                        value = (value.to(tl.int16) - 128).to(tl.int8)
                score = tl.dot(
                    value,
                    tl.trans(c),
                    acc=score,
                    out_dtype=tl.int32,
                )

        norm = tl.load(
            centroid_norm_ptr + centroid,
            mask=centroid_mask,
            other=0 if PACKED else 2147483647,
        )
        if PACKED:
            # Masked norms are zero, so every intermediate stays in range.
            base = tl.where(centroid_mask,
                            norm * BLOCK_K + tl.arange(0, BLOCK_K), 2147483647)
            packed = base[None, :] - 2 * BLOCK_K * score
            key = tl.min(packed, axis=1)
            local = key & (BLOCK_K - 1)
            block_score = (key - local) // BLOCK_K
            block_label = local + k0
            if SECOND:
                other = tl.min(
                    tl.where(
                        centroid_mask[None, :]
                        & (tl.arange(0, BLOCK_K)[None, :] != local[:, None]),
                        packed,
                        2147483647,
                    ),
                    axis=1,
                )
                other_local = other & (BLOCK_K - 1)
                other_score = (other - other_local) // BLOCK_K
                other_label = other_local + k0
                other_valid = other != 2147483647
        else:
            score = norm[None, :] - 2 * score
            block_score, block_label = tl.min(
                score,
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            if SECOND:
                other_score, other_local = tl.min(
                    tl.where(
                        centroid_mask[None, :]
                        & (
                            tl.arange(0, BLOCK_K)[None, :]
                            != block_label[:, None]
                        ),
                        score,
                        2147483647,
                    ),
                    axis=1,
                    return_indices=True,
                    return_indices_tie_break_left=True,
                )
                other_label = other_local.to(tl.int32) + k0
                other_valid = other_score != 2147483647
            block_label = block_label.to(tl.int32) + k0
        better = block_score < best_score
        if SECOND:
            # Signed score in the high word, global ID in the low word: exact order.
            previous_key = tl.where(
                best_score != 2147483647,
                best_score.to(tl.int64) * 4294967296 + best_label.to(tl.int64),
                9223372036854775807,
            )
            block_key = block_score.to(tl.int64) * 4294967296 + block_label.to(tl.int64)
            other_key = tl.where(
                other_valid,
                other_score.to(tl.int64) * 4294967296
                + other_label.to(tl.int64),
                9223372036854775807,
            )
            second_key = tl.where(better, tl.minimum(previous_key, other_key),
                                  tl.minimum(second_key, block_key))
        best_score = tl.where(better, block_score, best_score)
        best_label = tl.where(better, block_label, best_label)

    distance = best_score.to(tl.int64) + row_norm.to(tl.int64)
    distance = tl.maximum(distance, 0).to(distance_ptr.dtype.element_ty)
    tl.store(distance_ptr + row, distance, mask=row_mask)
    tl.store(label_ptr + row, best_label.to(tl.int64), mask=row_mask)
    if SECOND:
        # The caller rejects K<2, so every valid row has a second logical candidate.
        second_score = second_key >> 32
        second_distance = tl.maximum(second_score + row_norm.to(tl.int64), 0)
        tl.store(second_ptr + row, second_distance.to(second_ptr.dtype.element_ty), mask=row_mask)
        if second_label_ptr is not None:
            tl.store(second_label_ptr + row, second_key & 0xFFFFFFFF, mask=row_mask)


def _use_split_k(b, k, d, is_reduced, direct_block_d=_DIRECT_REDUCED_BLOCK_D):
    """Add parallelism only to a small grid after accounting for padding work."""
    if not is_reduced or _split_k_partitions(b, k) == 1:
        return False
    rows = triton.cdiv(b, _DIRECT_BLOCK_B)
    direct_span = triton.cdiv(d, direct_block_d) * direct_block_d
    split_span = triton.cdiv(d, _SPLIT_K_BLOCK_D) * _SPLIT_K_BLOCK_D
    # About one wave of the original four-wave target. A wider reduction tile
    # can double work for short rows; avoid it on an already adequate row grid.
    return rows * split_span < (_SPLIT_K_TARGET_PROGRAMS // 4) * direct_span


# AMD families whose direct kernel beats split-K beyond a few row blocks: split-K only
# when cdiv(b, _SPLIT_K_BLOCK_B) is at most this many, on top of _use_split_k.
# rdna4: `tools/tune_split_k.py` on an RX 9060 XT (BF16, d = 64 to 768, k = 4,096 to
# 65,536; re-measured 2026-11-20): split-K is 1.1-3.9x faster at 256 rows (4 blocks;
# the one exception, 0.71x at d = 64 and k = 4,096, follows the v0.2 d <= 64 rule), but
# at 1,024 rows 0.39-0.63x (except 1.02-1.14x at d = 128) and at 4,096 rows 0.26-0.41x,
# where _use_split_k still chose it. Families without an entry keep _use_split_k.
_AMD_SPLIT_K_MAX_ROW_BLOCKS = {"rdna4": 8}
# Split-K pipeline stages per AMD family (default _SPLIT_K_NUM_STAGES). cdna4: two
# stages compile to 96 KiB of LDS for BF16 on gfx950, over the assumed 64 KiB budget;
# one stage needs 16 KiB. TO TEST on MI350 hardware, with the cdna4 direct entry.
_AMD_SPLIT_K_STAGES = {"cdna4": 1}


def _select_split_k(device, b, k, d, is_reduced, direct_block_d=_DIRECT_REDUCED_BLOCK_D):
    """Whether _launch_assignment uses split-K: _use_split_k plus the AMD cap."""
    if not _use_split_k(b, k, d, is_reduced, direct_block_d):
        return False
    if torch.version.hip is None:
        return True
    from .device_profile import device_profile

    limit = _AMD_SPLIT_K_MAX_ROW_BLOCKS.get(device_profile(device).family)
    return limit is None or triton.cdiv(b, _SPLIT_K_BLOCK_B) <= limit


def _split_k_partitions(b, k):
    """Bound parallelism and ensure each partition has several K tiles.

    The program target amortizes the extra reduction launch on undersubscribed
    row grids; four tiles per partition avoid trivial partial searches. Both
    are conservative performance defaults, not a measured portable crossover.
    """
    k_blocks = triton.cdiv(k, _SPLIT_K_BLOCK_K)
    b_blocks = triton.cdiv(b, _SPLIT_K_BLOCK_B)
    maximum = max(1, min(
        k_blocks // _SPLIT_K_MIN_TILES_PER_PARTITION, _SPLIT_K_MAX_PARTITIONS
    ))
    partitions = 1
    while (2 * partitions <= maximum
           and b_blocks * partitions < _SPLIT_K_TARGET_PROGRAMS):
        partitions *= 2
    return partitions


def _descriptor_layout(tensor):
    byte_pitch = tensor.stride(0) * tensor.element_size()
    return (tensor.stride(1) == 1 and tensor.data_ptr() % 16 == 0
            and 0 < byte_pitch < 2**40 and byte_pitch % 16 == 0
            and all(0 < dim <= 2**31 for dim in tensor.shape))


def _descriptor_from_tensor():
    factory = getattr(TensorDescriptor, "from_tensor", None)
    if not callable(factory):
        raise ImportError("selected Triton assignment requires callable "
                          "triton.tools.tensor_descriptor.TensorDescriptor.from_tensor")
    return factory


_RESOLVE_ROWS = 32  # Rows per resolve program: about 2x faster than 128 at k = 16384.
# Pending second labels are resolved after the scan up to the direct kernel's full-d
# width (_FULL_D_MAX_D), so the switch follows an existing kernel boundary. Searching
# in the scan instead costs +10% at d = 96, +0.5..0.8% at d = 256, and wins at
# d = 1024.
_DEFER_SECOND_LABEL_MAX_D = _FULL_D_MAX_D


def _resolve_pending(x, centroids, centroid_norm, labels, second_label, pending, tile, fp16):
    """Second labels the scan left pending (see ``_merge_second_label``)."""
    b, d = x.shape
    # One centroid tile leaves every finite row pending. Give each row its
    # own program instead of serializing 32 dense rescans in one program.
    rows = 1 if len(centroids) <= tile else _RESOLVE_ROWS
    _fast(_resolve_second_kernel)[(triton.cdiv(b, rows),)](
        x, centroids, centroid_norm, labels, second_label, pending, b, centroids.shape[0], d,
        x.stride(0), x.stride(1), centroids.stride(0), centroids.stride(1),
        TILE=tile, BLOCK_D=min(128, triton.next_power_of_2(d)), ROWS=rows, FP16=fp16,
        num_warps=4, enable_fp_fusion=_FP_FUSION)


def _launch_assignment(
    x, centroids, centroid_norm, distance, labels, wide_centroid, spherical=False,
    second=None, second_label=None,
):
    b, d = x.shape
    k = centroids.shape[0]
    is_reduced = centroids.dtype != torch.float32
    is_fp16 = centroids.dtype == torch.float16
    # Second labels left pending by the scan are resolved after it, up to d = 128;
    # wider rows search the column in the scan (see _merge_second_label).
    defer = d <= _DEFER_SECOND_LABEL_MAX_D
    pending = None if second_label is None else torch.empty(b, dtype=torch.int32, device=x.device)
    is_fp8 = centroids.dtype == _FLOAT8_E4M3FN
    if is_fp8 and second is not None and second_label is None:
        second_label = torch.empty(b, dtype=torch.int32, device=x.device)
    direct_block_d = _DIRECT_REDUCED_BLOCK_D if is_reduced else _DIRECT_FP32_BLOCK_D
    # E4M3 benefits from a wider contraction tile when it adds no padded work.
    # This replaces the old fitted D>=512 gate with the actual padded span.
    if (is_fp8 and triton.cdiv(d, 128) * 128
            == triton.cdiv(d, _DIRECT_REDUCED_BLOCK_D) * _DIRECT_REDUCED_BLOCK_D):
        direct_block_d = 128
    split_k = _select_split_k(x.device, b, k, d, is_reduced, direct_block_d)
    if not split_k:
        full_d = (
            is_reduced
            and _DIRECT_REDUCED_BLOCK_D < d <= _FULL_D_MAX_D
        )
        use_descriptors = (
            not full_d
            and is_reduced
            and d > _FULL_D_MAX_D
            and x.dtype == centroids.dtype
            and nvidia_capability(x.device) == (9, 0)
            and all(
                t.stride(0) >= t.shape[1] and _descriptor_layout(t)
                for t in (x, centroids)
            )
        )
        # Match Triton's D/element-stride divisibility and pointer alignment.
        wide_rows_ok = all(t.stride(1) == 1 and t.stride(0) % 16 == 0
                           and t.data_ptr() % 16 == 0 for t in (x, centroids))
        family = _amd_family(x.device)
        _, block_b, block_k, block_d, num_warps, num_stages = _direct_config(
            family, is_reduced, is_fp8, d, wide_rows_ok, second_rows=b if second is not None else None)
        if full_d and family is None:
            # Upstream's CUDA shared-memory fallback (K64 below SM80 with < 96 KiB);
            # on HIP _full_d_config is _FULL_D_CONFIG, which _direct_config already used.
            block_b, block_k, num_warps, num_stages = _full_d_config(x.device)
        if is_fp8 and use_descriptors:
            block_b = 128
        descriptors = {}
        if use_descriptors:
            from_tensor = _descriptor_from_tensor()
            descriptors = dict(
                x_desc=from_tensor(x, [block_b, block_d]),
                centroid_desc=from_tensor(
                    centroids, [block_k // 2 if is_fp8 else block_k, block_d],
                ),
            )
        _fast(_assign_kernel)[(triton.cdiv(b, block_b),)](
            x,
            centroids,
            centroid_norm,
            distance,
            labels,
            b,
            k,
            d,
            x.stride(0),
            x.stride(1),
            centroids.stride(0),
            centroids.stride(1),
            BLOCK_B=block_b,
            BLOCK_K=block_k,
            BLOCK_D=block_d,
            FULL_D=full_d,
            REDUCED=is_reduced,
            FP16=is_fp16,
            FP8=is_fp8,
            WIDE_CENTROID=wide_centroid,
            SPHERICAL=spherical,
            second_ptr=second,
            SECOND=second is not None,
            second_label_ptr=second_label,
            SECOND_LABEL=second_label is not None and not is_fp8,
            pending_ptr=pending,
            DEFER_SECOND_LABEL=defer,
            **descriptors,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=_FP_FUSION,
        )
        if second_label is not None and defer and not is_fp8:
            _resolve_pending(x, centroids, centroid_norm, labels, second_label, pending,
                             block_k // 2 if is_fp8 and use_descriptors else block_k, is_fp16)
        return

    partitions = _split_k_partitions(b, k)
    partial_score = torch.empty(
        (b, partitions), dtype=torch.float32, device=x.device
    )
    partial_label = torch.empty(
        (b, partitions), dtype=torch.int32, device=x.device
    )
    partial_second = None if second is None else torch.empty_like(partial_score)
    partial_second_label = None if second_label is None else torch.empty_like(partial_label)
    partial_pending = None if second_label is None else torch.empty_like(partial_label)
    _assign_split_k_kernel[
        (triton.cdiv(b, _SPLIT_K_BLOCK_B), partitions)
    ](
        x,
        centroids,
        centroid_norm,
        partial_score,
        partial_label,
        b,
        k,
        d,
        x.stride(0),
        x.stride(1),
        centroids.stride(0),
        centroids.stride(1),
        PARTITIONS=partitions,
        BLOCK_B=_SPLIT_K_BLOCK_B,
        BLOCK_K=_SPLIT_K_BLOCK_K,
        BLOCK_D=_SPLIT_K_BLOCK_D,
        FP16=is_fp16,
        FP8=is_fp8,
        WIDE_CENTROID=wide_centroid,
        partial_second_ptr=partial_second,
        SECOND=second is not None,
        partial_second_label_ptr=partial_second_label,
        SECOND_LABEL=second_label is not None and not is_fp8,
        partial_pending_ptr=partial_pending,
        DEFER_SECOND_LABEL=defer,
        num_warps=_SPLIT_K_NUM_WARPS,
        num_stages=_AMD_SPLIT_K_STAGES.get(_amd_family(x.device), _SPLIT_K_NUM_STAGES),
        enable_fp_fusion=_FP_FUSION,
    )
    _reduce_split_k_kernel[(b,)](
        x,
        centroids,
        partial_score,
        partial_label,
        distance,
        labels,
        b,
        d,
        x.stride(0),
        x.stride(1),
        centroids.stride(0),
        centroids.stride(1),
        PARTITIONS=partitions,
        BLOCK_PARTITIONS=triton.next_power_of_2(partitions),
        BLOCK_D=128,
        FP16=is_fp16,
        FP8=is_fp8,
        SPHERICAL=spherical,
        partial_second_ptr=partial_second,
        second_ptr=second,
        SECOND=second is not None,
        partial_second_label_ptr=partial_second_label,
        second_label_ptr=second_label,
        SECOND_LABEL=second_label is not None and not is_fp8,
        partial_pending_ptr=partial_pending,
        pending_ptr=pending,
        num_warps=4,
        enable_fp_fusion=_FP_FUSION,
    )
    if second_label is not None and defer and not is_fp8:
        _resolve_pending(x, centroids, centroid_norm, labels, second_label, pending, _SPLIT_K_BLOCK_K, is_fp16)


def _pad_columns(value, multiple):
    """Return unit-stride rows whose width and stride are multiples."""
    if value.stride(1) == 1 and not (value.shape[1] % multiple or value.stride(0) % multiple):
        return value
    d = value.shape[1]
    result = value.new_zeros((len(value), d + -d % multiple))
    result[:, :d] = value
    return result


def _int8_unsigned(source):
    if source == "int8":
        return False
    if source == "uint8":
        return True
    raise ValueError("unsupported INT8 representation %r" % source)


def _int8_physical_d(d):
    return (
        (d + _INT8_D_ALIGNMENT - 1)
        // _INT8_D_ALIGNMENT
        * _INT8_D_ALIGNMENT
    )


def _check_int8_source(x, source):
    from .quantizer_int8 import _check_int8_support

    _check_int8_support(x.device)
    return _int8_unsigned(source)


def prepare_int8_centroids(centroids, representation, *, validate=True):
    """Return signed-byte centroids and their matched INT32 norms."""
    unsigned = _check_int8_source(centroids, representation)
    _load_int8_libdevice()
    if centroids.dtype != torch.float32 or centroids.ndim != 2:
        raise TypeError("INT8 centroid preparation requires an FP32 matrix")
    if validate and not bool(torch.isfinite(centroids).all()):
        raise ValueError("INT8 centroids must be finite")
    k, d = centroids.shape
    if d > _INT8_MAX_D:
        raise ValueError("INT8 assignment requires d <= 43919")
    with torch.cuda.device(centroids.device):
        physical_d = _int8_physical_d(d)
        prepared = torch.empty(
            (k, physical_d), dtype=torch.int8, device=centroids.device
        )
        norm = torch.empty(k, dtype=torch.int32, device=centroids.device)
        _fast(_prepare_int8_kernel)[(k,)](
            centroids,
            prepared,
            norm,
            d,
            centroids.stride(0),
            centroids.stride(1),
            prepared.stride(0),
            UNSIGNED=unsigned,
            BLOCK_D=_INT8_PREPARE_BLOCK_D,
            num_warps=4,
            enable_fp_fusion=_FP_FUSION,
        )
    return prepared, norm


def assign_int8_rows(
    x,
    centroids,
    centroid_norm,
    representation,
    distance_out=None,
    second_out=None,
    second_labels_out=None,
):
    """Return exact-ranking INT8 distances and centroid indices.

    centroid_norm must be the squared norms of the matching signed-byte centroids.
    Distances default to FP32; a caller INT64 vector retains exact integer values.
    Optional SECOND uses the same raw-distance dtype and may retain its distinct ID.
    Encoded SECOND requires at least two logical centroids.
    """
    if (
        x.device.type != "cuda"
        or centroids.device != x.device
        or centroid_norm.device != x.device
    ):
        raise ValueError(
            "Triton assignment requires tensors on one CUDA device"
        )
    unsigned = _check_int8_source(x, representation)
    expected_dtype = {
        "int8": (torch.int8,),
        "uint8": (torch.uint8,),
    }[representation]
    if x.dtype not in expected_dtype or centroids.dtype != torch.int8:
        raise TypeError(
            "INT8 assignment input does not match its representation"
        )
    if centroid_norm.dtype != torch.int32:
        raise TypeError("INT8 centroid norms must be int32")
    if x.ndim != 2 or centroids.ndim != 2 or centroid_norm.ndim != 1:
        raise ValueError("INT8 assignment expects matrices and a norm vector")
    b, d = x.shape
    k, centroid_d = centroids.shape
    if second_labels_out is not None and second_out is None:
        raise ValueError("second labels require second distances")
    if second_out is not None and k < 2:
        raise ValueError("encoded SECOND requires at least two centroids")
    if d > _INT8_MAX_D:
        raise ValueError("INT8 assignment requires d <= 43919")
    if k > _MAX_K:
        raise ValueError("Triton assignment requires k <= 2**31 - 256")
    physical_d = _int8_physical_d(d)
    if physical_d != centroid_d or centroid_norm.shape[0] != k:
        raise ValueError("INT8 assignment shapes do not match")
    if not centroid_norm.is_contiguous():
        raise ValueError("centroid_norm must be contiguous")
    if distance_out is not None and (
        distance_out.dtype not in (torch.float32, torch.int64)
        or distance_out.device != x.device
        or distance_out.shape != (b,)
        or not distance_out.is_contiguous()
    ):
        raise ValueError("distance output must be a same-device contiguous FP32/INT64 vector")
    distance_dtype = torch.float32 if distance_out is None else distance_out.dtype
    if second_out is not None and (
        second_out.dtype != distance_dtype or second_out.device != x.device
        or second_out.shape != (b,) or not second_out.is_contiguous()
    ):
        raise ValueError("second distance output must match the first raw FP32/INT64 vector")
    if second_labels_out is not None and (
        second_labels_out.dtype != torch.int64 or second_labels_out.device != x.device
        or second_labels_out.shape != (b,) or not second_labels_out.is_contiguous()
    ):
        raise ValueError("second labels must be a same-device contiguous INT64 vector")

    stage_rows = physical_d != d
    family = None
    if torch.version.hip is not None:
        from .device_profile import device_profile

        family = device_profile(x.device).family
    full_d, block_b, block_k, block_d, num_warps, num_stages = _int8_launch_config(
        physical_d, family, b, second=second_out is not None
    )
    # The staged width is bounded and16-aligned by _int8_physical_d;
    # its CUDA allocation has aligned unit-stride rows. Check before staging.
    use_descriptors = (not full_d
                       and nvidia_capability(x.device) == (9, 0)
                       and _descriptor_layout(centroids)
                       and (0 < b <= 2**31 if stage_rows else _descriptor_layout(x)))
    from_tensor = _descriptor_from_tensor() if use_descriptors else None

    with torch.cuda.device(x.device):
        if stage_rows:
            staged = torch.empty(
                (b, physical_d), dtype=torch.int8, device=x.device
            )
            _stage_int8_rows_kernel[(b,)](
                x,
                staged,
                d,
                x.stride(0),
                x.stride(1),
                staged.stride(0),
                UNSIGNED=unsigned,
                BLOCK_D=_INT8_PREPARE_BLOCK_D,
                num_warps=4,
                enable_fp_fusion=_FP_FUSION,
            )
            x = staged
            unsigned = False
        distance = (torch.empty(b, dtype=torch.float32, device=x.device)
                    if distance_out is None else distance_out)
        labels = torch.empty(b, dtype=torch.int64, device=x.device)
        wide_centroid = _centroid_offset_is_wide(
            centroids.shape, centroids.stride()
        )
        descriptors = {}
        if use_descriptors:
            descriptors = dict(
                x_desc=from_tensor(x, [block_b, _INT8_BLOCK_D]),
                centroid_desc=from_tensor(centroids, [block_k, _INT8_BLOCK_D]),
            )
        _fast(_assign_int8_kernel)[(triton.cdiv(b, block_b),)](
            x,
            centroids,
            centroid_norm,
            distance,
            labels,
            b,
            k,
            physical_d,
            x.stride(0),
            x.stride(1),
            centroids.stride(0),
            centroids.stride(1),
            UNSIGNED=unsigned,
            BLOCK_B=block_b,
            BLOCK_K=block_k,
            BLOCK_D=block_d,
            WIDE_CENTROID=wide_centroid,
            FULL_D=full_d,
            PACKED=48896 * physical_d * block_k + block_k - 1 < 2**31,
            second_ptr=second_out,
            second_label_ptr=second_labels_out,
            SECOND=second_out is not None,
            **descriptors,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=_FP_FUSION,
        )
    return distance, labels


# Triton 3.8 mispacks E4M3 stores when d == 1 is specialized as a constant.
@triton.jit(do_not_specialize=["d"])
def _cast_fp8_centroids_kernel(
    source,
    out,
    squares,
    peak,
    bias,
    k,
    d,
    width: tl.constexpr,
    scale,
    QUANTIZED: tl.constexpr,
    AFFINE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    row, column = lane // width, lane % width
    mask = (row < k) & (column < d)
    value = tl.load(source + row * d + column, mask=mask, other=0.0)
    if AFFINE:
        shift = tl.load(bias + column, mask=mask, other=0.0)
        # Single-rounding FMA; the launch sets enable_fp_fusion=False, so no other
        # multiply/add pair in this kernel is contracted.
        value = tl.fma(value, scale, shift)
    elif QUANTIZED:
        value = value * scale
    value = tl.where(mask, value, 0.0)
    # Absolute finite bits are ordered; unsigned maximum also retains any prior NaN.
    maximum = tl.max(tl.abs(value).to(tl.uint32, bitcast=True), 0)
    tl.atomic_max(peak.to(tl.pointer_type(tl.uint32)), maximum)
    code = value.to(out.dtype.element_ty, fp_downcast_rounding="rtne")
    tl.store(out + lane, code, mask=row < k)
    code = code.to(tl.float32)
    tl.store(squares + row * d + column, code * code, mask=mask)


def _cast_fp8_centroids(source, quantizer, peak):
    """FP8-only preparation; logical contiguous squares retain the ATen reduction."""
    if (type(source) is not torch.Tensor or not source.is_cuda
            or source.dtype is not torch.float32 or not source.is_contiguous()):
        return None
    k, d = source.shape
    bias = None if quantizer is None else quantizer._bias
    if (
        quantizer is not None and type(quantizer.scale) is not float
    ) or (
        bias is not None
        and (
            type(bias) is not torch.Tensor
            or bias.dtype is not torch.float32
            or bias.device != source.device
            or bias.shape != (d,)
            or not bias.is_contiguous()
        )
    ):
        return None
    width = d + (-d % 64)
    out, squares = source.new_empty((k, width), dtype=_FLOAT8_E4M3FN), source.new_empty((k, d))
    with torch.cuda.device(source.device):
        _fast(_cast_fp8_centroids_kernel)[(triton.cdiv(k * width, 2048),)](
            source, out, squares, peak.view(torch.int32), source if bias is None else bias,
            k, d, width, 1.0 if quantizer is None else quantizer.scale,
            QUANTIZED=quantizer is not None, AFFINE=bias is not None,
            BLOCK=2048, num_warps=4, enable_fp_fusion=False)
    torch.autograd.graph.increment_version(peak)
    return out, squares.sum(dim=1)


@triton.jit
def _byte_stats_kernel(rows, labels, stats, n, d: tl.constexpr, row_stride, label_stride,
                       stats_stride, SHIFT: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    row, col = lane // (d + 1), lane % (d + 1)
    valid = row < n
    label = tl.load(labels + row * label_stride, mask=valid, other=0).to(tl.int64)
    value = tl.load(rows + row * row_stride + col,
                    mask=valid & (col < d), other=0.0).to(stats.dtype.element_ty)
    if SHIFT:
        value -= 128
    value = tl.where(col == d, 1, value)
    tl.atomic_add(stats + label * stats_stride + col, value,
                  mask=valid, sem="relaxed")


def accumulate_bytes(rows, labels, stats, *, fp8_code_units=False, shift=False):
    """Add admitted typed rows to packed stats under whole-batch bounds.

    Internal assignment labels are valid; unit inner stride is required.
    Whole-batch n<=2**24 keeps counts exact. INT8 n<=131072 or UINT8 n<=65793
    makes every FP32 sum addition exact. Raw bytes use bounded INT32 scratch;
    shift subtracts 128 from UINT8 when 255*n could exceed INT32.
    Finite native FP16 remains lattice-safe.
    These lattices never reach FP32 subnormals. The caller excludes quantizers
    and deterministic mode, except stock Int8Quantizer codes at d > 4,096 (exact
    integer sums, decoded once per batch by QuantizedEmeans), whose order does not matter.
    Opt-in finite E4M3 code units require a zeroed table and whole-batch n<=2**24;
    FP32 RN sums have unspecified addition order, while counts remain exact.
    """
    if ((rows.dtype not in (torch.int8, torch.uint8, torch.float16)
         and not (fp8_code_units and rows.dtype is torch.float8_e4m3fn))
            or rows.stride(1) != 1):
        return False
    n, d = rows.shape
    with torch.cuda.device(rows.device):
        _fast(_byte_stats_kernel)[(triton.cdiv(n * (d + 1), 512),)](
            rows, labels, stats, n, d, rows.stride(0), labels.stride(0), stats.stride(0),
            SHIFT=shift, BLOCK=512,
            enable_fp_fusion=_FP_FUSION,
        )
    torch.autograd.graph.increment_version(stats)
    return True


@triton.jit
def _copy_byte_stats_kernel(source, out, k, d: tl.constexpr, source_stride, out_stride,
                            UNSIGNED: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    row, col = lane // (d + 1), lane % (d + 1)
    valid = row < k
    value = tl.load(source + row * source_stride + col, mask=valid, other=0).to(tl.int64)
    if UNSIGNED:
        count = tl.load(source + row * source_stride + d, mask=valid, other=0).to(tl.int64)
        value += tl.where(col < d, 128 * count, 0)
    tl.store(out + row * out_stride + col, value, mask=valid)


def copy_byte_stats(source, out, *, unsigned):
    """Reconstruct raw totals from disjoint bounded INT32 sums/counts."""
    k, width = source.shape
    with torch.cuda.device(source.device):
        _copy_byte_stats_kernel[(triton.cdiv(k * width, 512),)](
            source, out, k, width - 1, source.stride(0), out.stride(0),
            UNSIGNED=unsigned, BLOCK=512, enable_fp_fusion=_FP_FUSION)
    torch.autograd.graph.increment_version(out)


# The helper below is a plain IEEE-754 operation. It keeps the rounding of the
# per-operation PTX it replaces only because its callers launch with
# enable_fp_fusion=False (no FMA contraction) and the default allow_flush_denorm=False
# (subnormals preserved). Do not drop either launch option.
@triton.jit
def _rn_bf16_bits(low, high):
    return (low.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.uint16, bitcast=True),
            high.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.uint16, bitcast=True))


@triton.jit
def _ema_update_kernel(
    sums, counts, centroids, usage, k, d, sum_stride, count_stride,
    alpha, decay, DECAY: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr,
    SCALARS: tl.constexpr = False,
    WIDE: tl.constexpr = False,
):
    if SCALARS:
        alpha = tl.load(alpha)
        decay = tl.load(decay)
    row = (tl.program_id(0) * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
    valid = row < k
    count = tl.load(counts + row * count_stride, mask=valid, other=0.0).to(tl.float32)
    old_usage = tl.load(usage + row, mask=valid, other=0.0)
    touched = count > 0
    # Keep FP32 operation order; the launch disables fusion and denormal flushing.
    retained = old_usage * decay if DECAY else 0.0
    step = alpha * count
    mass = retained + step
    weight = tl.math.div_rn(step, tl.where(touched, mass, 1.0))
    divisor = tl.where(touched, count, 1.0)[:, None]
    if WIDE:
        raw_count = tl.load(counts + row * count_stride, mask=valid, other=0).to(tl.float64)
        exact_step = tl.full((), alpha, tl.float64) * raw_count
        if DECAY:
            exact_retained = retained.to(tl.float64)
        else:
            exact_retained = tl.full((BLOCK_K,), 0.0, tl.float64)
        exact_mass = exact_retained + exact_step
        weight = (exact_step / tl.where(touched, exact_mass, 1.0)).to(tl.float32)
        mass = exact_mass.to(tl.float32)
    for begin in range(0, d, BLOCK_D):
        col = (begin + tl.arange(0, BLOCK_D)).to(tl.int64)
        moving = valid[:, None] & touched[:, None] & (col < d)[None, :]
        value = tl.load(sums + row[:, None] * sum_stride + col[None, :],
                        mask=moving, other=0.0).to(tl.float32)
        offset = row[:, None] * d + col[None, :]
        centroid = tl.load(centroids + offset, mask=moving, other=0.0)
        mean = tl.math.div_rn(value, divisor)
        if WIDE:
            raw_value = tl.load(sums + row[:, None] * sum_stride + col[None, :],
                                mask=moving, other=0.0).to(tl.float64)
            mean = (raw_value / tl.where(touched, raw_count, 1.0)[:, None]).to(tl.float32)
        delta = mean - centroid
        scaled = delta * weight[:, None]
        position = scaled + centroid
        tl.store(centroids + offset, tl.where((weight == 1)[:, None], mean, position),
                 mask=moving)
    # Retained usage can be reloaded per layout: finish every read before writing.
    tl.debug_barrier()
    tl.store(usage + row, tl.where(touched, mass, retained if DECAY else old_usage),
             mask=valid)


def ema_update(sums, counts, centroids, usage, alpha, decay, replace_usage, *, wide=False):
    """Apply FP32 CUDA EMA from FP32, raw INT64 or bounded INT32 replay statistics.

    State is owned/contiguous; statistics have checked shape/dtype/device.
    Rates are independently computed host floats or owned 0-dim FP32 device views.
    Device rates are loaded in the kernel; no GPU values are scanned.
    """
    if sums.stride(1) != 1:
        return False
    mutable = {centroids.untyped_storage().data_ptr(), usage.untyped_storage().data_ptr()}
    if any(value.untyped_storage().data_ptr() in mutable for value in (sums, counts)):
        return False
    k, d = centroids.shape
    block_d = min(triton.next_power_of_2(d), 1024)
    block_k = max(1, 2048 // block_d)
    sms = torch.cuda.get_device_properties(centroids.device).multi_processor_count
    while block_k > 1 and triton.cdiv(k, block_k) < 2 * sms:
        block_k //= 2
    with torch.cuda.device(centroids.device):
        _fast(_ema_update_kernel)[(triton.cdiv(k, block_k),)](
            sums, counts, centroids, usage, k, d, sums.stride(0), counts.stride(0),
            alpha, decay, DECAY=not replace_usage, SCALARS=isinstance(alpha, torch.Tensor), WIDE=wide,
            BLOCK_K=block_k, BLOCK_D=block_d,
            num_warps=4, enable_fp_fusion=False,
            **({"allow_flush_denorm": False} if torch.version.hip is not None else {}),
        )
    torch.autograd.graph.increment_version((centroids, usage))
    return True


@triton.jit
def _pow2(exponent):
    """Exact FP32 2**exponent for -149 <= exponent <= 127, built from its bits.

    Multiplying a finite value by it rounds the exact product once, which is what
    ldexp computes (torch.ldexp is itself value * 2**exponent). The FP8 decode
    exponents stay within [-127, 127] (Fp8Quantizer.fit). Used on AMD, whose
    Triton library has no ldexp.
    """
    exponent = exponent.to(tl.int32)
    normal = ((exponent + 127) << 23).to(tl.float32, bitcast=True)
    subnormal = (tl.full(exponent.shape, 1, tl.int32) << tl.maximum(exponent + 149, 0)).to(
        tl.float32, bitcast=True)
    return tl.where(exponent >= -126, normal, subnormal)


@triton.jit
def _write_float_splits_kernel(
    centroids,
    usage,
    source,
    target,
    axes,
    norm,
    d,
    scale,
    decode_exponent,
    AXES: tl.constexpr,
    BF16: tl.constexpr,
    FP8: tl.constexpr,
    SCALED: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LIBDEVICE_LDEXP: tl.constexpr = True,
    count=None,
):
    # One pair owns both rows; hold donor operands in SSA until final stores.
    # With a device count, programs past it write nothing.
    live = True if count is None else tl.program_id(0) < tl.load(count)
    donor = tl.load(source + tl.program_id(0)).to(tl.int64)
    child = tl.load(target + tl.program_id(0)).to(tl.int64)
    col = tl.arange(0, BLOCK_D).to(tl.int64)
    value = tl.load(centroids + donor * d + col, mask=(col < d) & live, other=0.0)
    low, high = value, value
    if AXES:
        # c_j -/+ s_j u_j as _half_mean_offsets: FP64, rounded once to FP32, N_j
        # before halving. PyTorch CUDA divides by a host scalar through its
        # reciprocal, so "/ pi" is "* fl(1 / pi)" here. Upstream writes this in PTX
        # (div/mul/sqrt/sub/add .rn.f64); FP64 IEEE operations round to nearest on
        # both targets, and enable_fp_fusion=False keeps step * u from contracting
        # into an FMA with c -/+.
        mass = tl.load(usage + donor, mask=live, other=0.0).to(tl.float64)
        size = tl.load(norm + donor, mask=live, other=0.0)
        valid = (size > 0) & (mass > 0) & (size < float("inf")) & (mass < float("inf"))
        # fl(1 / pi) from its FP64 bits: a float literal would be an FP32 constant.
        inv_pi = tl.full((), 0x3FD45F306DC9C883, tl.int64).to(tl.float64, bitcast=True)
        step = tl.sqrt(tl.where(valid, size, 0.0) / tl.where(valid, mass, 1.0) * 2.0 * inv_pi)
        axis = tl.load(axes + donor * d + col, mask=(col < d) & live, other=0.0)
        offset = step * axis.to(tl.float64)
        center = value.to(tl.float64)
        low = (center - offset).to(tl.float32)
        high = (center + offset).to(tl.float32)
    if FP8:
        low_code, high_code = low, high
        if SCALED:
            low_code = low * scale
            high_code = high * scale
        low_bits = low_code.to(tl.float8e4nv, fp_downcast_rounding="rtne").to(tl.uint8, bitcast=True).to(tl.uint32)
        high_bits = high_code.to(tl.float8e4nv, fp_downcast_rounding="rtne").to(tl.uint8, bitcast=True).to(tl.uint32)
    elif BF16:
        low_bits, high_bits = _rn_bf16_bits(low, high)
        low_bits, high_bits = low_bits.to(tl.uint32), high_bits.to(tl.uint32)
    else:
        low_bits, high_bits = low.to(tl.uint32, bitcast=True), high.to(tl.uint32, bitcast=True)
    sign: tl.constexpr = 0x80 if FP8 else (0x8000 if BF16 else 0x80000000)
    magnitude: tl.constexpr = sign - 1
    infinity: tl.constexpr = 0x7F if FP8 else (0x7F80 if BF16 else 0x7F800000)
    low_abs, high_abs = low_bits & magnitude, high_bits & magnitude
    equal = ((low_bits == high_bits) | ((low_abs == 0) & (high_abs == 0)))
    equal = equal & (low_abs <= infinity) & (high_abs <= infinity)
    if FP8:
        equal = equal & (low_abs < infinity) & (high_abs < infinity)
    collapsed = tl.sum(tl.where((col < d) & ~equal, 1, 0), 0) == 0
    # Represented nextafter toward +inf, otherwise inward; keep NaNs as NaNs.
    negative = (high_bits & sign) != 0
    up = tl.where(high_abs == 0, 1, tl.where(negative, high_bits - 1, high_bits + 1))
    inward = tl.where(high_abs == 0, sign | 1,
                      tl.where(negative, high_bits + 1, high_bits - 1))
    moved = tl.where((up & magnitude) < infinity, up, inward)
    moved = tl.where(high_abs > infinity, high_bits, moved)
    if FP8:
        neighbor = moved.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        if SCALED:
            if LIBDEVICE_LDEXP:  # NVIDIA, as upstream
                neighbor = _fp8_libdevice.ldexp(neighbor, tl.load(decode_exponent))
            else:  # AMD: exact power-of-two multiply, same single rounding
                neighbor = neighbor * _pow2(tl.load(decode_exponent))
        collapsed = collapsed & (tl.abs(neighbor) < float("inf"))
    else:
        neighbor = (moved << 16 if BF16 else moved).to(tl.float32, bitcast=True)
    high = tl.where((col == 0) & collapsed, neighbor, high)
    # x * 0.5 and x / 2.0 both round the exact x/2 once, so they are equal for every
    # input, subnormals included (only odd subnormals actually round).
    half = tl.load(usage + donor, mask=live, other=0.0) * 0.5
    tl.store(centroids + donor * d + col, low, mask=(col < d) & live)
    tl.store(centroids + child * d + col, high, mask=(col < d) & live)
    tl.store(usage + donor, half, mask=live)
    tl.store(usage + child, half, mask=live)


def _write_float_splits(centroids, usage, source, target, dtype, axes=None, norm=None, quantizer=None, count=None):
    fp8 = _FLOAT8_E4M3FN is not None and dtype is _FLOAT8_E4M3FN
    if axes is not None and (axes.shape != centroids.shape or axes.dtype != torch.float32 or norm.dtype != torch.float64
                             or not axes.is_contiguous() or not norm.is_contiguous()):
        return False
    if quantizer is not None:
        from .quantizer_fp8 import Fp8Quantizer

        if (not fp8 or type(quantizer) is not Fp8Quantizer
                or quantizer.shift is not None or quantizer._bias is not None
                or any(name in vars(quantizer) for name in ("compute_codes", "decode"))):
            return False
    if (dtype not in (None, torch.float32, torch.bfloat16, _FLOAT8_E4M3FN)
            or not centroids.is_cuda or centroids.shape[1] > 8192
            or centroids.dtype != torch.float32 or usage.dtype != torch.float32
            or not centroids.is_contiguous() or not usage.is_contiguous()):
        return False
    libdevice_ldexp = torch.version.hip is None
    if (quantizer is not None and libdevice_ldexp
            and not callable(getattr(_fp8_libdevice, "ldexp", None))):
        raise ImportError("scaled FP8 centroid splitting requires callable "
                          "triton.language.extra.cuda.libdevice.ldexp")
    with torch.cuda.device(centroids.device):
        _fast(_write_float_splits_kernel)[(len(source),)](
            centroids, usage, source, target, axes, norm, centroids.shape[1],
            1.0 if quantizer is None else quantizer.scale,
            None if quantizer is None else quantizer._decode_exponent,
            AXES=axes is not None, BF16=dtype is torch.bfloat16, FP8=fp8, SCALED=quantizer is not None,
            BLOCK_D=triton.next_power_of_2(centroids.shape[1]),
            LIBDEVICE_LDEXP=libdevice_ldexp, count=count,
            num_warps=max(4, triton.next_power_of_2(centroids.shape[1]) // 256), enable_fp_fusion=False,
        )
    torch.autograd.graph.increment_version((centroids, usage))
    return True


def assign_rows(x, centroids, centroid_norm, *, spherical=False, return_score=False,
                second_out=None, second_labels_out=None):
    """Return nearest-centroid squared distances and indices.

    ``second_out`` receives the second distance. E4M3 retains approximate
    selection and completes both selected represented distances identically.
    It must be a same-device contiguous FP32 vector of length ``len(x)``.
    ``second_labels_out`` (with ``second_out``) receives the second-nearest
    indices, -1 when there is none: a same-device contiguous int32 vector.

    ``return_score=True`` returns the ranking score ``||c||² - 2*x.c``
    without adding the row norm or clamping. This preserves cross-shard
    ranking, including negative scores, when evaluation recomputes distances
    from the selected original FP32 operands. Centroid norms are supplied by
    the caller in both modes.
    """
    if (
        x.device.type != "cuda"
        or centroids.device != x.device
        or centroid_norm.device != x.device
    ):
        raise ValueError(
            "Triton assignment requires tensors on one CUDA device"
        )
    if x.dtype not in (torch.float32, centroids.dtype) or centroids.dtype not in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
        _FLOAT8_E4M3FN,
    ):
        raise TypeError(
            "Triton rows must be FP32 or match floating centroid dtype; E4M3 must match"
        )
    is_fp8 = centroids.dtype == _FLOAT8_E4M3FN
    if return_score and is_fp8:
        raise ValueError("ranking scores require unencoded floating operands")
    if spherical and is_fp8:
        raise ValueError("spherical Triton requires unencoded floating operands")
    if is_fp8:
        from .quantizer_fp8 import _check_fp8_support

        _check_fp8_support(x.device)
        if x.dtype != _FLOAT8_E4M3FN:
            raise TypeError("FP8 assignment requires native E4M3 rows")
    if centroid_norm.dtype != torch.float32:
        raise TypeError("centroid_norm must be float32")
    if x.ndim != 2 or centroids.ndim != 2 or centroid_norm.ndim != 1:
        raise ValueError("Triton assignment expects matrices and a norm vector")
    b, d = x.shape
    k, centroid_d = centroids.shape
    if is_fp8 and second_out is not None and k < 2:
        raise ValueError("encoded SECOND requires at least two centroids")
    if k > _MAX_K:
        raise ValueError("Triton assignment requires k <= 2**31 - 256")
    if not centroid_norm.is_contiguous():
        raise ValueError("centroid_norm must be contiguous")
    if d != centroid_d or centroid_norm.shape[0] != k:
        raise ValueError("Triton assignment shapes do not match")
    if second_out is not None:
        if not isinstance(second_out, torch.Tensor):
            raise TypeError("second output must be a tensor")
        if (second_out.dtype != torch.float32 or second_out.device != x.device
                or second_out.shape != (b,) or not second_out.is_contiguous()):
            raise ValueError("second output must be a same-device contiguous FP32 vector of shape (%d,)" % b)
    if second_labels_out is not None:
        if second_out is None:
            raise ValueError("second labels require second_out")
        label_dtypes = (torch.int32, torch.int64) if x.dtype == torch.float8_e4m3fn else (torch.int32,)
        if (not isinstance(second_labels_out, torch.Tensor) or second_labels_out.dtype not in label_dtypes
                or second_labels_out.device != x.device or second_labels_out.shape != (b,)
                or not second_labels_out.is_contiguous()):
            raise ValueError("second labels must be a same-device contiguous integer vector of shape (%d,) with dtype %s" % (b, label_dtypes))
    with torch.cuda.device(x.device):
        if is_fp8 or (d % 16 and centroids.dtype != torch.float32):
            # Zero columns add exact zeros at unchanged tile positions.
            x = _pad_columns(x, 64 if is_fp8 else 16)
            centroids = _pad_columns(centroids, 64 if is_fp8 else 16)
        distance = torch.empty(b, dtype=torch.float32, device=x.device)
        labels = torch.empty(b, dtype=torch.int64, device=x.device)
        wide_centroid = _centroid_offset_is_wide(
            centroids.shape, centroids.stride()
        )
        _launch_assignment(
            x,
            centroids,
            centroid_norm,
            distance,
            labels,
            wide_centroid,
            # The kernel's spherical flag only suppresses row norms/clamping;
            # the supplied centroid norms still determine L2 ranking.
            spherical=spherical or return_score,
            second=second_out,
            second_label=second_labels_out,
        )
    return distance, labels


@triton.jit
def _decode_codes(value, mask, col, cmask, exponent, shift, SHIFTED: tl.constexpr):
    """e-means-rocm: Int8Quantizer / Fp8Quantizer.decode of loaded codes, ldexp(code, e) (+ shift).

    The codes are exact in FP32; times the exact 2**e it is ldexp's one rounding, and the shift
    add rounds once more, as torch does (the launches keep FMA contraction off). Masked lanes
    stay 0."""
    value = value * _pow2(tl.load(exponent))
    if SHIFTED:
        value = value + tl.load(shift + col, mask=cmask, other=0.0)[None, :]
    return tl.where(mask, value, 0.0)


@triton.jit
def _removal_stats_kernel(rows, order, offsets, distance, second, axes, centroids, stats, removal, d,
                          row_stride, stats_stride, removal_stride, alpha, decay, BLOCK_R: tl.constexpr,
                          BLOCK_D: tl.constexpr, EMA: tl.constexpr, SCALARS: tl.constexpr, LONG: tl.constexpr,
                          STATS: tl.constexpr = True, exponent=None, shift=None, DECODE: tl.constexpr = False,
                          SHIFTED: tl.constexpr = False):
    # STATS=False (e-means-rocm): removal terms only, for callers whose [x | 1] sums come from
    # elsewhere (encoded rows, summed exactly from their codes).
    # Centroid j owns its segment of label-sorted rows (one read of each row, no atomics) and
    # adds [x | 1] to stats and [p y | d2 - d1] to removal, y = x - c, p = y.v; with EMA, removal is
    # the EMA itself: [U | R] <- decay [U | R] + alpha (0 + this batch), V <- U / |U| where |U| > 0,
    # for every centroid (as removal_update on a zero batch table). More than LONG rows: _long_pieces_kernel.
    j = tl.program_id(0).to(tl.int64)
    start = tl.load(offsets + j)
    end = tl.load(offsets + j + 1)
    col = tl.arange(0, BLOCK_D)
    cmask = col < d
    axis = tl.load(axes + j * d + col, mask=cmask, other=0.0)
    oja = tl.zeros((BLOCK_D,), tl.float32)
    margin = tl.zeros((BLOCK_R,), tl.float32)
    short = end - start <= LONG
    if (start < end) & short:
        center = tl.load(centroids + j * d + col, mask=cmask, other=0.0)
        total = tl.zeros((BLOCK_D,), tl.float32)
        for begin in range(start, end, BLOCK_R):
            lane = begin + tl.arange(0, BLOCK_R)
            rmask = lane < end
            row = tl.load(order + lane, mask=rmask, other=0).to(tl.int64)
            value = tl.load(rows + row[:, None] * row_stride + col[None, :],
                            mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
            if DECODE:
                value = _decode_codes(value, rmask[:, None] & cmask[None, :], col, cmask, exponent, shift, SHIFTED)
            total += tl.sum(value, axis=0)
            y = tl.where(rmask[:, None] & cmask[None, :], value - center[None, :], 0.0)
            oja += tl.sum(tl.sum(y * axis[None, :], axis=1)[:, None] * y, axis=0)
            gap = tl.load(second + row, mask=rmask, other=0.0) - tl.load(distance + row, mask=rmask, other=0.0)
            gap = tl.where(gap == float("-inf"), -3.4028234663852886e38, gap)  # as nan_to_num(0, 0)
            margin += tl.where(rmask & (gap == gap) & (gap < float("inf")), gap, 0.0)
        if STATS:
            out = stats + j * stats_stride
            tl.store(out + col, tl.load(out + col, mask=cmask) + total, mask=cmask)
            tl.store(out + d, tl.load(out + d) + (end - start).to(tl.float32))
        if not EMA:
            out = removal + j * removal_stride
            tl.store(out + col, tl.load(out + col, mask=cmask) + oja, mask=cmask)
            tl.store(out + d, tl.load(out + d) + tl.sum(margin))
    if EMA:
        if SCALARS:
            alpha = tl.load(alpha)
            decay = tl.load(decay)
        if short:
            out = removal + j * removal_stride
            u = tl.load(out + col, mask=cmask, other=0.0) * decay + alpha * (0.0 + oja)
            tl.store(out + col, u, mask=cmask)
            tl.store(out + d, tl.load(out + d) * decay + alpha * (0.0 + tl.sum(margin)))
            u = tl.where(cmask, u, 0.0).to(tl.float64)  # FP64: |U|^2 can overflow FP32
            norm = tl.sqrt(tl.sum(u * u))
            tl.store(axes + j * d + col, (u / norm).to(tl.float32), mask=cmask & (norm > 0))


def _label_segments(labels, k):
    """Label-sorted row order and per-centroid offsets: (sorted_labels, order, offsets)."""
    dtype = torch.int16 if k < 2**15 else torch.int32  # positions run to k inclusive
    sorted_labels, order = torch.sort(labels.to(dtype))
    offsets = torch.searchsorted(sorted_labels, torch.arange(k + 1, device=labels.device, dtype=dtype))
    return sorted_labels, order, offsets


def accumulate_removal(rows, labels, stats, distance, second, axes, centroids, removal, ema=None,
                       statistics_rows=None, add_stats=True, decode=None, segments_out=None):
    """Add [x | 1] to FP32 stats and [p y | d2 - d1] to removal by label (y = x - centroids,
    p = y.axes), deterministically, from label-sorted rows.

    ema = (state, alpha, decay), only for a batch accumulated in this one call into a zero `removal` table
    (left untouched): removal_update's EMA is applied to state and axes, and the result is "folded" (up to
    d = 2048; above, True and removal_update as usual). alpha and decay are floats or 0-d tensors.

    add_stats=False (e-means-rocm) adds only the removal terms; stats may then be None. Used for
    decoded encoded rows, whose [x | 1] sums the caller takes exactly from the codes.

    decode = (exponent, shift) (e-means-rocm): rows are INT8 or E4M3 codes, decoded in the kernel
    as Int8Quantizer / Fp8Quantizer.decode does (a 0-dim int32 exponent, a (d,) FP32 shift or
    None); only with add_stats=False.

    segments_out (e-means-rocm): a list; the label sort of this call is appended as
    (labels, sorted_labels, order, offsets), so accumulate_segments on the same labels can reuse it."""
    if statistics_rows is not None:
        rows = statistics_rows
    if not add_stats:
        stats = removal  # shape and stride checks only; the kernels then never write it
    k, width = stats.shape
    exponent = shift = None
    if decode is not None:
        exponent, shift = decode
        if (add_stats or rows.dtype not in (torch.int8, _FLOAT8_E4M3FN) or exponent.dtype != torch.int32
                or exponent.numel() != 1 or exponent.device != rows.device
                or (shift is not None and (shift.dtype != torch.float32 or shift.shape != (rows.shape[1],)
                                           or not shift.is_contiguous() or shift.device != rows.device))):
            return False
    elif not rows.dtype.is_floating_point:
        return False
    fits = not (not rows.is_cuda or rows.stride(1) != 1 or width > 4097
                or width != rows.shape[1] + 1 or stats.stride(1) != 1 or removal.stride(1) != 1
                or not stats.dtype == removal.dtype == axes.dtype == centroids.dtype == torch.float32
                or not axes.is_contiguous() or not centroids.is_contiguous())
    if not fits:
        return False
    sorted_labels, order, offsets = _label_segments(labels, k)
    if segments_out is not None:
        segments_out.append((labels, sorted_labels, order, offsets))
    with torch.cuda.device(rows.device):
        block_d = triton.next_power_of_2(rows.shape[1])
        # Short segments are latency-bound: small programs keep more of them in flight.
        block_r, warps = (4, 1) if block_d <= 128 else (2, 2 if block_d <= 512 else 4 if block_d <= 2048 else 8)
        # Same arithmetic as removal_update; from 4 warps (d > 512) its batch sums may differ by an ULP.
        # Fusion off (both launches): the EMA rounds each product and sum, as removal_update; upstream
        # protects only the EMA with mul.rn/add.rn PTX, so the other sums here may differ from it by an ULP.
        fold = ema is not None and block_d <= 2048
        state, alpha, decay = ema if fold else (removal, 0.0, 0.0)
        scalars = isinstance(alpha, torch.Tensor)
        _fast(_removal_stats_kernel)[(k,)](
            rows, order, offsets, distance, second, axes, centroids, stats, state, rows.shape[1],
            rows.stride(0), stats.stride(0), state.stride(0), alpha, decay, BLOCK_R=block_r,
            BLOCK_D=block_d, EMA=fold, SCALARS=scalars, LONG=_LONG_SEGMENT, STATS=add_stats,
            exponent=exponent, shift=shift, DECODE=decode is not None, SHIFTED=shift is not None,
            num_warps=warps, enable_fp_fusion=False)
        pieces, partial, counter = _pieces(rows, stats, 2 * block_d + 1)
        _fast(_long_pieces_kernel)[(pieces,)](
            rows, order, offsets, sorted_labels, partial, counter, distance, second, axes, centroids, stats, state,
            rows.shape[1], len(rows), rows.stride(0), stats.stride(0), state.stride(0), alpha, decay,
            BLOCK_R=block_r, BLOCK_D=block_d, LONG=_LONG_SEGMENT, EMA=fold, SCALARS=scalars, STATS=add_stats,
            exponent=exponent, shift=shift, DECODE=decode is not None, SHIFTED=shift is not None,
            num_warps=warps, enable_fp_fusion=False)
        torch.autograd.graph.increment_version((stats, state, axes) if fold else (stats, removal))
        return "folded" if fold else True


@triton.jit
def _removal_update_kernel(stats, batch, axes, alpha, decay, k, d, stats_stride, batch_stride,
                           ROWS: tl.constexpr, BLOCK_W: tl.constexpr, SCALARS: tl.constexpr,
                           axis_norms=None):
    # [U | R] <- decay [U | R] + alpha [sum p y | sum d2 - d1], which is then zeroed for the next
    # batch; V <- U / |U| where |U| > 0.
    if SCALARS:
        alpha = tl.load(alpha)
        decay = tl.load(decay)
    j = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, BLOCK_W)
    live = (j < k)[:, None] & (col <= d)[None, :]
    s = stats + j[:, None] * stats_stride + col[None, :]
    b = batch + j[:, None] * batch_stride + col[None, :]
    value = tl.load(s, mask=live) * decay + alpha * tl.load(b, mask=live)
    tl.store(s, value, mask=live)
    tl.store(b, tl.zeros_like(value), mask=live)
    axis = tl.where(col[None, :] < d, value, 0.0).to(tl.float64)  # FP64: |U|^2 can overflow FP32
    norm = tl.sqrt(tl.sum(axis * axis, axis=1))
    if axis_norms is not None:
        tl.store(axis_norms + j, norm.to(tl.float32), mask=j < k)
    tl.store(axes + j[:, None] * d + col[None, :], (axis / norm[:, None]).to(tl.float32),
             mask=live & (col < d)[None, :] & (norm > 0)[:, None])


def removal_update(stats, batch, axes, alpha, decay, axis_norms=None):
    """Fused removal-statistics EMA, zeroing batch: stats bitwise as the torch ops; V from an FP64 |U|."""
    if not (stats.is_cuda and stats.dtype == batch.dtype == axes.dtype == torch.float32
            and stats.stride(1) == batch.stride(1) == 1 and axes.is_contiguous() and stats.shape[1] <= 8193):
        return False
    block_w = triton.next_power_of_2(stats.shape[1])
    rows = max(1, 2048 // block_w)
    with torch.cuda.device(stats.device):
        _fast(_removal_update_kernel)[(triton.cdiv(len(stats), rows),)](
            stats, batch, axes, alpha, decay, len(stats), axes.shape[1], stats.stride(0), batch.stride(0),
            ROWS=rows, BLOCK_W=block_w, SCALARS=isinstance(alpha, torch.Tensor), num_warps=4,
            axis_norms=axis_norms, enable_fp_fusion=False)
    torch.autograd.graph.increment_version((stats, batch, axes) + (() if axis_norms is None else (axis_norms,)))
    return True


@triton.jit
def _removal_split_kernel(stats, axes, source, target, width, d, stats_stride,
                          BLOCK_W: tl.constexpr, BLOCK_D: tl.constexpr, count=None):
    # Donor halves its removal statistics; the moved centroid copies them and the axis.
    pair = tl.program_id(0)
    live = True if count is None else pair < tl.load(count)
    s = tl.load(source + pair).to(tl.int64)
    t = tl.load(target + pair).to(tl.int64)
    col = tl.arange(0, BLOCK_W)
    half = tl.load(stats + s * stats_stride + col, mask=(col < width) & live) / 2
    tl.store(stats + s * stats_stride + col, half, mask=(col < width) & live)
    tl.store(stats + t * stats_stride + col, half, mask=(col < width) & live)
    dim = tl.arange(0, BLOCK_D)
    tl.store(axes + t * d + dim, tl.load(axes + s * d + dim, mask=(dim < d) & live), mask=(dim < d) & live)


def removal_split(stats, axes, source, target, count):
    """stats[source] /= 2; stats[target] = stats[source]; axes[target] = axes[source] (disjoint ids).

    A device ``count`` limits the pairs to source[:count], target[:count] (None: all pairs)."""
    if not (stats.is_cuda and stats.stride(1) == 1 and axes.is_contiguous()
            and stats.dtype == axes.dtype == torch.float32 and stats.shape[1] <= 8194):
        return False
    with torch.cuda.device(stats.device):
        _fast(_removal_split_kernel)[(len(source),)](
            stats, axes, source, target, stats.shape[1], axes.shape[1], stats.stride(0),
            BLOCK_W=triton.next_power_of_2(stats.shape[1]), BLOCK_D=triton.next_power_of_2(axes.shape[1]),
            count=count, num_warps=4, enable_fp_fusion=_FP_FUSION)
    torch.autograd.graph.increment_version((stats, axes))
    return True


@triton.jit
def _long_pieces(rows, order, offsets, sorted_labels, partial, counter, stats, d, n, row_stride, stats_stride,
                 BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr, LONG: tl.constexpr,
                 distance=None, second=None, axes=None, centroids=None, removal=None, removal_stride=0,
                 alpha=0.0, decay=0.0, REMOVAL: tl.constexpr = False, EMA: tl.constexpr = False,
                 STATS: tl.constexpr = True, exponent=None, shift=None, DECODE: tl.constexpr = False,
                 SHIFTED: tl.constexpr = False):
    # Program q takes the pieces of segments longer than LONG in label-sorted rows q LONG..(q + 1) LONG (the
    # first and last segments there); the last of a segment's pieces adds them up in row order and flushes them
    # as the per-centroid programs would: deterministic.
    # REMOVAL: also [p y | d2 - d1] to removal, as _removal_stats_kernel.
    # With EMA: removal_update's EMA of removal instead.
    q = tl.program_id(0).to(tl.int64)
    lo = q * LONG
    hi = tl.minimum(lo + LONG, n)
    col = tl.arange(0, BLOCK_D)
    cmask = col < d
    width = 2 * BLOCK_D + 1 if REMOVAL else BLOCK_D  # partial sums per piece
    first = tl.load(sorted_labels + lo)
    for side in tl.static_range(2):  # the chunk's first segment, then its last if another one
        j = tl.load(sorted_labels + lo + side * (hi - 1 - lo))
        start = tl.load(offsets + j)
        end = tl.load(offsets + j + 1)
        j = j.to(tl.int64)
        if (end - start > LONG) & ((side == 0) | (j != first)):
            total = tl.zeros((BLOCK_D,), tl.float32)
            if REMOVAL:
                axis = tl.load(axes + j * d + col, mask=cmask, other=0.0)
                center = tl.load(centroids + j * d + col, mask=cmask, other=0.0)
                oja = tl.zeros((BLOCK_D,), tl.float32)
                margin = tl.zeros((BLOCK_R,), tl.float32)
            for begin in range(tl.maximum(start, lo), tl.minimum(end, hi), BLOCK_R):
                lane = begin + tl.arange(0, BLOCK_R)
                rmask = lane < tl.minimum(end, hi)
                row = tl.load(order + lane, mask=rmask, other=0).to(tl.int64)
                value = tl.load(rows + row[:, None] * row_stride + col[None, :],
                                mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
                if DECODE:
                    value = _decode_codes(value, rmask[:, None] & cmask[None, :], col, cmask, exponent, shift,
                                          SHIFTED)
                total += tl.sum(value, axis=0)
                if REMOVAL:
                    y = tl.where(rmask[:, None] & cmask[None, :], value - center[None, :], 0.0)
                    oja += tl.sum(tl.sum(y * axis[None, :], axis=1)[:, None] * y, axis=0)
                    gap = tl.load(second + row, mask=rmask, other=0.0) - tl.load(distance + row, mask=rmask, other=0.0)
                    gap = tl.where(gap == float("-inf"), -3.4028234663852886e38, gap)  # as nan_to_num(0, 0)
                    margin += tl.where(rmask & (gap == gap) & (gap < float("inf")), gap, 0.0)
            # Piece slots: 2 p for chunks p = start // LONG..(end - 1) // LONG, 2 p + 1 if it starts inside chunk p.
            slot = partial + (q * 2 + (start > lo).to(tl.int64)) * width
            tl.store(slot + col, total)
            if REMOVAL:
                tl.store(slot + BLOCK_D + col, oja)
                tl.store(slot + 2 * BLOCK_D, tl.sum(margin))
            # This condition is CTA-uniform: publish only after every warp's stores.
            tl.debug_barrier()
            if tl.atomic_add(counter + j, 1) == (end - 1) // LONG - start // LONG:  # the last piece
                total = tl.zeros((BLOCK_D,), tl.float32)
                if REMOVAL:
                    oja = tl.zeros((BLOCK_D,), tl.float32)
                    gaps = 0.0
                for p in range(start // LONG, (end - 1) // LONG + 1):
                    slot = partial + (p * 2 + (start > p * LONG).to(tl.int64)) * width
                    total += tl.load(slot + col)
                    if REMOVAL:
                        oja += tl.load(slot + BLOCK_D + col)
                        gaps += tl.load(slot + 2 * BLOCK_D)
                if STATS:
                    out = stats + j * stats_stride
                    tl.store(out + col, tl.load(out + col, mask=cmask) + total, mask=cmask)
                    tl.store(out + d, tl.load(out + d) + (end - start).to(tl.float32))
                if REMOVAL:
                    out = removal + j * removal_stride
                    if EMA:
                        u = tl.load(out + col, mask=cmask, other=0.0) * decay + alpha * (0.0 + oja)
                        tl.store(out + col, u, mask=cmask)
                        tl.store(out + d, tl.load(out + d) * decay + alpha * (0.0 + gaps))
                        u = tl.where(cmask, u, 0.0).to(tl.float64)  # FP64: |U|^2 can overflow FP32
                        norm = tl.sqrt(tl.sum(u * u))
                        tl.store(axes + j * d + col, (u / norm).to(tl.float32), mask=cmask & (norm > 0))
                    else:
                        tl.store(out + col, tl.load(out + col, mask=cmask) + oja, mask=cmask)
                        tl.store(out + d, tl.load(out + d) + gaps)


@triton.jit
def _long_pieces_kernel(rows, order, offsets, sorted_labels, partial, counter, distance, second, axes, centroids,
                        stats, removal, d, n, row_stride, stats_stride, removal_stride, alpha, decay,
                        BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr, LONG: tl.constexpr, EMA: tl.constexpr,
                        SCALARS: tl.constexpr, STATS: tl.constexpr = True, exponent=None, shift=None,
                        DECODE: tl.constexpr = False, SHIFTED: tl.constexpr = False):
    # accumulate_removal's long segments, in a launch of their own: inside _removal_stats_kernel, _long_pieces'
    # registers would cost the per-centroid programs occupancy.
    if EMA:
        if SCALARS:
            alpha = tl.load(alpha)
            decay = tl.load(decay)
    _long_pieces(rows, order, offsets, sorted_labels, partial, counter, stats, d, n, row_stride, stats_stride, BLOCK_R,
                 BLOCK_D, LONG, distance, second, axes, centroids, removal, removal_stride, alpha, decay, True, EMA,
                 STATS, exponent, shift, DECODE, SHIFTED)


_LONG_SEGMENT = 256  # rows; longer segments are summed in pieces (no single-program tail)


def _pieces(rows, stats, width):
    """(number of LONG-row pieces, their partial sums, zeroed per-centroid piece counters of this call)."""
    pieces = triton.cdiv(len(rows), _LONG_SEGMENT)
    return pieces, stats.new_empty(2 * pieces, width), torch.zeros(len(stats), dtype=torch.int32, device=rows.device)


@triton.jit
def _segment_sums_kernel(rows, order, offsets, sorted_labels, partial, counter, stats, d, n, pieces, row_stride,
                         stats_stride, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr, LONG: tl.constexpr):
    # Program pieces + j: centroid j owns its segment of label-sorted rows (one read of each row, no atomics)
    # unless it has more than LONG rows: programs < pieces sum those (_long_pieces).
    if tl.program_id(0) < pieces:
        _long_pieces(rows, order, offsets, sorted_labels, partial, counter, stats, d, n, row_stride, stats_stride,
                     BLOCK_R, BLOCK_D, LONG)
        return
    j = (tl.program_id(0) - pieces).to(tl.int64)
    start = tl.load(offsets + j)
    end = tl.load(offsets + j + 1)
    if (start < end) & (end - start <= LONG):
        col = tl.arange(0, BLOCK_D)
        total = tl.zeros((BLOCK_D,), tl.float32)
        for begin in range(start, end, BLOCK_R):
            lane = begin + tl.arange(0, BLOCK_R)
            row = tl.load(order + lane, mask=lane < end, other=0).to(tl.int64)
            total += tl.sum(tl.load(rows + row[:, None] * row_stride + col[None, :],
                                    mask=(lane < end)[:, None] & (col < d)[None, :], other=0.0).to(tl.float32), 0)
        out = stats + j * stats_stride
        tl.store(out + col, tl.load(out + col, mask=col < d) + total, mask=col < d)
        tl.store(out + d, tl.load(out + d) + (end - start).to(tl.float32))


def accumulate_segments(rows, labels, stats, segments=None):
    """Add [x | 1] rows to FP32 stats by label, deterministically: rows sorted by label.

    Floating rows, or INT8 codes (QuantizedEmeans' exact code sums; values are read as FP32).
    segments: an entry of accumulate_removal's segments_out; its sort is reused when it was made
    from this very labels tensor (same object, so the same order and the same bits).
    """
    k, width = stats.shape
    if (not rows.is_cuda or stats.dtype != torch.float32
            or not (rows.dtype.is_floating_point or rows.dtype == torch.int8)
            or rows.stride(1) != 1 or stats.stride(1) != 1 or width != rows.shape[1] + 1 or width > 4097):
        return False
    if (segments is not None and segments[0] is labels and len(segments[2]) == len(labels)
            and len(segments[3]) == k + 1):
        _, sorted_labels, order, offsets = segments
    else:
        sorted_labels, order, offsets = _label_segments(labels, k)
    block_d = triton.next_power_of_2(rows.shape[1])
    # Short segments are latency-bound: small programs keep more of them in flight.
    block_r, warps = ((16, 4) if len(rows) >= 8 * k else (4, 1) if block_d <= 128
                      else (2, 2 if block_d <= 512 else 4))
    pieces, partial, counter = _pieces(rows, stats, block_d)
    with torch.cuda.device(rows.device):
        _fast(_segment_sums_kernel)[(pieces + k,)](
            rows, order, offsets, sorted_labels, partial, counter, stats, rows.shape[1], len(rows), pieces,
            rows.stride(0), stats.stride(0), BLOCK_R=block_r, BLOCK_D=block_d, LONG=_LONG_SEGMENT, num_warps=warps, enable_fp_fusion=_FP_FUSION)
    torch.autograd.graph.increment_version(stats)
    return True


@triton.jit(do_not_specialize=["stride_inner"])
def _closing_partials_kernel(x, stride_x, stride_inner, index, starts, offsets, owner, left, right, k, step,
                             d, PIECE: tl.constexpr, BLOCK_D: tl.constexpr, UNROLL: tl.constexpr,
                             CAST: tl.constexpr, UNIT_INNER: tl.constexpr):
    # Piece p of centroid c: its sorted rows in [max(start, s * PIECE), min(end, (s + 1) * PIECE)),
    # summed in FP64 in index order, split at a multiple of ``step`` if one falls inside.
    p = tl.program_id(0)
    if p < tl.load(offsets + k):
        c = tl.load(owner + p)
        start = tl.load(starts + c)
        end = tl.load(starts + c + 1)
        s = start // PIECE + (p - tl.load(offsets + c))
        lo = tl.maximum(start, s * PIECE)
        hi = tl.minimum(end, (s + 1) * PIECE)
        boundary = (lo // step + 1) * step
        cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        live = cols < d
        acc_l = tl.zeros([BLOCK_D], dtype=tl.float64)
        acc_r = tl.zeros([BLOCK_D], dtype=tl.float64)
        for q in range(lo, hi, UNROLL):
            for u in tl.static_range(UNROLL):
                valid = q + u < hi
                row = tl.load(index + q + u, mask=valid, other=0)
                value = tl.load(x + row * stride_x + (cols if UNIT_INNER else cols.to(tl.int64) * stride_inner),
                                mask=live & valid, other=0.0)
                if CAST == 1:
                    # Exact half widening avoids Triton 3.9's SM75 half-to-BF16 lowering.
                    if value.dtype == tl.float16:
                        value = value.to(tl.float32)
                    value = value.to(tl.bfloat16)
                elif CAST == 2:
                    value = value.to(tl.float16)
                if value.dtype == tl.float8e4nv:
                    # Triton lowers FP8 widening through FP32, not directly
                    # to FP64. Every finite FP8 value is exact in FP32.
                    value = value.to(tl.float32)
                value = tl.where(valid, value.to(tl.float64), 0.0)
                before = q + u < boundary
                acc_l += tl.where(before, value, 0.0)
                acc_r += tl.where(before, 0.0, value)
        tl.store(left + p * d + cols, acc_l, mask=live)
        tl.store(right + p * d + cols, acc_r, mask=live)


@triton.jit
def _closing_flush_kernel(starts, offsets, left, right, sums, stride_s, counts, step, d,
                          PIECE: tl.constexpr, BLOCK_D: tl.constexpr):
    # Centroid c: its piece partials in order, flushed into the sums at every
    # multiple of ``step`` sorted positions, as a per-segment loop over blocks of
    # ``step`` rows does.
    c = tl.program_id(0)
    start = tl.load(starts + c)
    end = tl.load(starts + c + 1)
    if start < end:
        cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        live = cols < d
        out = tl.load(sums + c * stride_s + cols, mask=live, other=0.0)
        acc = tl.zeros([BLOCK_D], dtype=tl.float64)
        cur = start // step
        first = tl.load(offsets + c)
        for p in range(first, tl.load(offsets + c + 1)):
            s = start // PIECE + (p - first)
            lo = tl.maximum(start, s * PIECE)
            hi = tl.minimum(end, (s + 1) * PIECE)
            block = lo // step
            flush = block != cur
            out = tl.where(flush, out + acc.to(out.dtype), out)
            acc = tl.where(flush, 0.0, acc)
            cur = block
            acc += tl.load(left + p * d + cols, mask=live, other=0.0)
            split = (block + 1) * step < hi
            out = tl.where(split, out + acc.to(out.dtype), out)
            acc = tl.where(split, tl.load(right + p * d + cols, mask=live, other=0.0), acc)
            cur = tl.where(split, block + 1, cur)
        out = out + acc.to(out.dtype)
        tl.store(sums + c * stride_s + cols, out, mask=live)
        if tl.program_id(1) == 0:
            tl.store(counts + c, tl.load(counts + c) + (end - start).to(tl.float64))


_CLOSING_CAST = {None: 0, torch.bfloat16: 1, torch.float16: 2}
_CLOSING_PIECE = 2048


def closing_sums(x, index, starts, sums, counts, step, cast=None):
    """Add to ``sums`` (k, d) and ``counts`` (k,) the rows ``x[index[starts[c]
    : starts[c + 1]]]`` of each centroid c, ``index`` grouped by centroid in
    ascending order: FP64 sums of fixed pieces of each run (in parallel), added
    in order and converted to the sums' dtype at every multiple of ``step``
    positions of ``index`` (FP64 per-segment sums over blocks of ``step`` sorted
    rows). ``cast`` rounds each row to that dtype first, as the model's row
    preparation does. Deterministic: no atomics, a fixed reduction order, and
    no host synchronization."""
    k, d = sums.shape
    starts = starts.long()
    end, begin = starts[1:], starts[:-1]
    pieces = torch.where(end > begin, (end + _CLOSING_PIECE - 1) // _CLOSING_PIECE - begin // _CLOSING_PIECE, 0)
    offsets = torch.cat((pieces.new_zeros(1), pieces.cumsum(0)))
    bound = len(index) // _CLOSING_PIECE + 2 * k + 1
    # Piece -> its centroid (the last c with offsets[c] <= piece), on the device.
    owner = torch.searchsorted(offsets, torch.arange(bound, device=sums.device), right=True) - 1
    left = torch.empty((bound, d), dtype=torch.float64, device=sums.device)
    right = torch.empty_like(left)
    block = min(128, triton.next_power_of_2(d))
    warps = 1 if block <= 32 else 2 if block <= 64 else 4
    _closing_partials_kernel[(bound, triton.cdiv(d, block))](
        x, x.stride(0), x.stride(1), index, starts, offsets, owner, left, right, k, step, d,
        UNIT_INNER=x.stride(1) == 1, PIECE=_CLOSING_PIECE, BLOCK_D=block, UNROLL=8, CAST=_CLOSING_CAST[cast], num_warps=warps, enable_fp_fusion=_FP_FUSION)
    _closing_flush_kernel[(k, triton.cdiv(d, block))](
        starts, offsets, left, right, sums, sums.stride(0), counts, step, d,
        PIECE=_CLOSING_PIECE, BLOCK_D=block, num_warps=warps, enable_fp_fusion=_FP_FUSION)


@triton.jit(do_not_specialize=["stride_inner"])
def _twin_route_kernel(x, stride_x, stride_inner, index, row_index, labels, stale, key, target, source, born, moved_at,
                       centroids, stride_c, n, begin, span, n_events, segment, d,
                       BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr, CAST: tl.constexpr,
                       LOCAL_ROWS: tl.constexpr, UNIT_INNER: tl.constexpr):
    # Rows index[r] of one closing-pass chunk (visit rank begin + r): a row of
    # donor L, not stale, goes to the nearer of L and the child of L's first
    # split after the row (FP32 differences, squared and summed in FP64, ties
    # to the lower id); a child moved again after that split does not count.
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    live = r < n
    idx = tl.load(index + r, mask=live, other=0)
    storage_row = tl.load(row_index + r, mask=live, other=0) if LOCAL_ROWS else idx
    rank = r.to(tl.int64) + begin
    lab = tl.load(labels + idx, mask=live, other=0)
    stale_row = tl.load(stale + idx, mask=live, other=1) != 0
    value = lab * span + rank
    # searchsorted(key, value, right=True), within the row's donor's own splits
    # (segment[L] : segment[L + 1] of the sorted keys): the same position.
    lo = tl.load(segment + lab, mask=live, other=0)
    hi = tl.load(segment + lab + 1, mask=live, other=0)
    while tl.max(hi - lo, axis=0) > 0:
        go = lo < hi
        mid = (lo + hi) // 2
        at = tl.load(key + mid, mask=live & go, other=0)
        below = at <= value
        lo = tl.where(go & below, mid + 1, lo)
        hi = tl.where(go & ~below, mid, hi)
    split = tl.minimum(lo, n_events - 1)
    donor = tl.load(source + split, mask=live, other=-1)
    birth = tl.load(born + split, mask=live, other=0)
    child = tl.load(target + split, mask=live, other=0)
    child_moved = tl.load(moved_at + child, mask=live, other=-1)
    twin = live & ~stale_row & (donor == lab) & (birth > rank) & (child_moved == birth)
    if tl.max(twin.to(tl.int32), axis=0) > 0:  # Tiles without a routed row stop here.
        _twin_distances(x, stride_x, stride_inner, idx, storage_row, lab, child, twin, centroids, stride_c,
                        labels, d, BLOCK_R, BLOCK_D, CAST, UNIT_INNER)


@triton.jit(do_not_specialize=["stride_inner"])
def _twin_distances(x, stride_x, stride_inner, idx, storage_row, lab, child, twin, centroids, stride_c, labels, d,
                    BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr, CAST: tl.constexpr,
                    UNIT_INNER: tl.constexpr):
    near_own = tl.zeros([BLOCK_R], dtype=tl.float64)
    near_child = tl.zeros([BLOCK_R], dtype=tl.float64)
    for start in range(0, d, BLOCK_D):
        cols = start + tl.arange(0, BLOCK_D)
        m = twin[:, None] & (cols < d)[None, :]
        row = tl.load(x + storage_row[:, None] * stride_x
                      + (cols[None, :] if UNIT_INNER else cols[None, :].to(tl.int64) * stride_inner), mask=m, other=0.0)
        if CAST == 1:
            # Keep the same exact intermediate as the closing sums cast.
            if row.dtype == tl.float16:
                row = row.to(tl.float32)
            row = row.to(tl.bfloat16)
        elif CAST == 2:
            row = row.to(tl.float16)
        row = row.to(tl.float32)
        own = tl.load(centroids + lab[:, None] * stride_c + cols[None, :], mask=m, other=0.0)
        twin_c = tl.load(centroids + child[:, None] * stride_c + cols[None, :], mask=m, other=0.0)
        a = (row - own).to(tl.float64)
        b = (row - twin_c).to(tl.float64)
        near_own += tl.sum(a * a, axis=1)
        near_child += tl.sum(b * b, axis=1)
    new = tl.where((near_child < near_own) | ((near_child == near_own) & (child < lab)), child, lab)
    tl.store(labels + idx, new, mask=twin)


def twin_route(x, index, labels, stale, key, segment, target, source, born, moved_at, centroids, begin, span,
               cast=None, *, row_index=None):
    """Twin reassignment of one closing-pass chunk, in place on ``labels``, in
    one launch: no host sync, no temporaries. ``key`` (sorted donor * span +
    birth), ``target``, ``source``, ``born`` describe the pass's splits;
    ``stale`` (n,) marks rows the stale-row rule handled."""
    n, d = len(index), x.shape[1]
    events = len(key)
    if not n or not events:
        return
    block_d = min(128, triton.next_power_of_2(d))
    block_r = 16
    _twin_route_kernel[(triton.cdiv(n, block_r),)](
        x, x.stride(0), x.stride(1), index, index if row_index is None else row_index,
        labels, stale, key, target, source, born, moved_at,
        centroids, centroids.stride(0), n, begin, span, events, segment, d,
        BLOCK_R=block_r, BLOCK_D=block_d, CAST=_CLOSING_CAST[cast],
        LOCAL_ROWS=row_index is not None, UNIT_INNER=x.stride(1) == 1, num_warps=4, enable_fp_fusion=_FP_FUSION)
