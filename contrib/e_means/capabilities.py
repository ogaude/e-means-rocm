"""Ask before training: which backend would run, and how much GPU memory it needs.

* ``supported(device, dtype, ...)`` returns the assignment backend that training
  would use for a representation on a device ("native", "triton" or "cute"), or
  ``None`` when training would be refused. It checks the same device facts and
  installed software as training, without running a kernel. ``explain=True`` also
  gives the reason for a refusal.
* ``memory_estimate(model, n, dtype, device)`` returns an upper bound, in bytes, on
  the GPU memory an untrained ``Emeans``, ``EmeansBalanced`` or ``QuantizedEmeans``
  (without a quantizer, or with a ``CastQuantizer``) needs to ``train`` on ``n`` rows, so a caller can choose
  between ``train`` and the streaming loop (``begin``/``accumulate``/``update``/
  ``finalize``) up front.

Both answer without PyTorch installed: ``supported`` refuses with the reason "torch
is not installed", and ``memory_estimate`` returns 0 for the CPU and raises for a
GPU. Devices and dtypes may be given as strings ("cuda:0", "bfloat16") for that case.
"""

from types import SimpleNamespace

try:
    import torch
except ImportError:  # CPU-only install: NumpyEmeans works, the torch path does not.
    torch = None

__all__ = ["supported", "memory_estimate"]

_BACKENDS = ("auto", "native", "triton", "cute")
_NAMES = ("float32", "float16", "bfloat16", "int8", "uint8", "float8_e4m3fn")
_NO_TORCH = "torch is not installed"


def _torch_dtypes():
    floating = (torch.float32, torch.float16, torch.bfloat16)
    fp8 = getattr(torch, "float8_e4m3fn", None)
    return floating, (torch.int8, torch.uint8), fp8


def _as_dtype(dtype):
    """A torch dtype from a torch dtype or its name ("bfloat16"); None if unknown."""
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype, None) if dtype in _NAMES else None
    floating, nbytes, fp8 = _torch_dtypes()
    if dtype in floating or dtype in nbytes or (fp8 is not None and dtype is fp8):
        return dtype
    return None


def _device_type(device):
    if torch is not None:
        return torch.device(device).type
    if isinstance(device, int):  # as torch.device(0): GPU 0
        return "cuda"
    return str(device).split(":", 1)[0]


def _refusal(name, device, dtype, spherical, d):
    """Why an explicit backend cannot run this representation, or None if it can."""
    from .device_profile import (
        AMD_TARGETS,
        amd_native_reduced_supported,
        amd_triton_supported,
        is_rocm,
        nvidia_capability,
    )

    floating, nbytes, fp8 = _torch_dtypes()
    if device.type != "cuda":
        return None if name == "native" else "%s runs only on a GPU" % name
    capability = nvidia_capability(device)
    if name == "native":
        if dtype is torch.float32:
            return None
        if dtype not in floating:
            return "native takes FP32, FP16 or BF16 rows on a GPU"
        if is_rocm():
            if amd_native_reduced_supported(device):
                return None
            return "native FP16/BF16 on AMD needs a %s GPU and torch.addmm(out_dtype=)" % AMD_TARGETS
        if capability >= (8, 0) and "out_dtype" in (torch.addmm.__doc__ or ""):
            return None
        return "native FP16/BF16 needs an NVIDIA SM80 or later GPU and torch.addmm(out_dtype=)"
    if spherical and dtype not in floating:
        return "spherical training takes FP32, FP16 or BF16 rows"
    if name == "triton":
        if is_rocm():
            if not amd_triton_supported(device):
                return "Triton assignment on AMD needs a %s GPU and Triton installed" % AMD_TARGETS
        elif capability < (8, 0):
            return "Triton assignment needs an NVIDIA SM80 or later GPU"
        try:
            if dtype in nbytes:
                from .quantizer_int8 import _check_int8_support

                _check_int8_support(device)
                if d is not None and d > 43919:
                    return "INT8 assignment needs d <= 43,919"
            elif dtype is fp8:
                from .quantizer_fp8 import _check_fp8_support

                _check_fp8_support(device)
        except (RuntimeError, ValueError) as error:
            return str(error)
        return None
    # CuTe: NVIDIA SM90 only; BF16, E4M3 and bytes; spherical only plain BF16.
    if is_rocm() or capability != (9, 0):
        return "CuTe assignment needs an NVIDIA SM90 GPU"
    if spherical:
        return None if dtype is torch.bfloat16 else "spherical CuTe assignment takes BF16 rows"
    if dtype is torch.bfloat16 or dtype is fp8 or dtype in nbytes:
        return None
    return "CuTe assignment takes BF16, FP8 E4M3 or INT8/UINT8 rows"


def _supported(device, dtype, spherical, backend, d, k):
    """(backend name, None) when training would run, else (None, reason)."""
    if torch is None:
        return None, _NO_TORCH
    representation = _as_dtype(dtype)
    if representation is None:
        return None, ("%r is not a representation e-means trains (FP32, FP16, BF16, "
                      "float8_e4m3fn, INT8, UINT8)" % (dtype,))
    device = torch.device(device)
    try:
        if device.type == "cuda" and torch.cuda.device_count() and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if backend == "auto":
            from .torch_backend import select_backend

            try:
                name = select_backend(SimpleNamespace(device=device), representation,
                                      k or 1, d or 1, "auto").name
            except (RuntimeError, ValueError, ImportError, AssertionError) as error:
                return None, str(error)
        else:
            name = backend
        reason = _refusal(name, device, representation, spherical, d)
    except (RuntimeError, AssertionError) as error:
        # No usable GPU: torch raises RuntimeError("No CUDA GPUs are available") on a GPU
        # build with no visible GPU, AssertionError("Torch not compiled with CUDA
        # enabled") on a CPU-only build.
        return None, str(error)
    if reason is not None:
        return None, reason
    try:
        from .torch_backend import CuteBackend, TorchBackend, TritonBackend

        cls = {"native": TorchBackend, "triton": TritonBackend, "cute": CuteBackend}[name]
        cls(4096).require_training(device)
    except (RuntimeError, ImportError, ValueError) as error:
        return None, str(error)
    return name, None


def supported(device, dtype, *, spherical=False, backend="auto", d=None, k=None,
              explain=False):
    """Backend name training would use for ``dtype`` rows on ``device``, or None.

    ``dtype`` is the representation the assignment sees: the dtype of the rows you
    pass (FP32, FP16, BF16, ``float8_e4m3fn``, INT8, UINT8), or the quantizer's
    dtype, as a torch dtype or its name (``"bfloat16"``). Raw INT8/UINT8 rows are
    trained with ``QuantizedEmeans``. FP32 rows given to ``Emeans`` on a GPU are
    converted to BF16 by default: ask for ``torch.bfloat16`` there, or for
    ``torch.float32`` with ``QuantizedEmeans(quantizer=None)``. On the CPU every
    representation is converted to FP32 and runs on "native". ``device`` is a torch
    device or a string ("cpu", "cuda", "cuda:1").

    ``backend`` is the requested ``assignment_backend``. ``d`` and ``k``, when
    given, also apply the extent limits (INT8 needs d <= 43,919). Missing or broken
    software for the selected backend (Triton, the CuTe stack) gives None, as
    training would raise. The answer comes from device facts and installed
    packages; it does not compile or run a kernel, so a broken GPU driver can still
    fail at training time.

    Without PyTorch installed, ``Emeans`` and ``QuantizedEmeans`` cannot train on
    any device (``NumpyEmeans`` is the CPU path without torch), so the answer is
    None. With ``explain=True`` the result is a pair ``(backend, reason)``:
    ``("triton", None)`` when training would run, or ``(None, "torch is not
    installed")`` and similar when it would be refused.
    """
    if backend not in _BACKENDS:
        raise ValueError("backend must be auto, native, triton or cute")
    name, reason = _supported(device, dtype, spherical, backend, d, k)
    return (name, reason) if explain else name


# Measured on gfx1200 with ROCm 10.1: the first torch.dot allocates a 32 MiB BLAS
# workspace and the first FP32/FP16/BF16 addmm (native assignment) another 80 MiB.
_BLAS_WORKSPACE = 32 * 2**20
_ADDMM_WORKSPACE = 96 * 2**20
_MARGIN = 1.25
_CLOSING_PIECE = 2048  # triton_assignment._CLOSING_PIECE, readable without Triton


def _element_size(dtype):
    return torch.empty(0, dtype=dtype).element_size()


def _balanced_bytes(model, n, given, dtype, compute, backend, device):
    """Bytes EmeansBalanced.train allocates beside its input, before the margin.

    The device path (BF16 or FP16 operands) keeps a whole batch of rows and the cap's
    workspace for the run, so the batch counts in full, not one assignment chunk of it.
    """
    from .balanced_recipe import resolve_balanced_recipe
    from .base import _wide_statistics
    from .device_profile import amd_triton_supported

    if compute not in (torch.bfloat16, torch.float16):
        raise ValueError("memory_estimate covers EmeansBalanced with BF16 or FP16 operands, not %s"
                         % (compute,))
    d, k = int(model.d), int(model.k)
    plan = resolve_balanced_recipe(n, k, model.train_epochs, model.polish_epochs,
                                   model.batch_law, model.batch_size, model.alpha0)
    batch, wide = plan["batch_size"], _wide_statistics(plan["batch_size"])
    native = backend == "native"
    if model.assignment_chunk_size is not None:
        chunk = model.assignment_chunk_size
    else:
        width = max(d, min(k, model.centroid_chunk_size)) if native else d
        chunk = min(2**20, max(8192, 2**26 // width))
    rows = min(batch, chunk)
    stored, computed = _element_size(dtype), _element_size(compute)
    padded = d + -d % 16                              # Triton pads rows and centroids to 16 columns
    pad = computed * padded if not native and d % 16 else 0

    # Held for the whole run.
    total = 8 * n + (8 * n if model.capture_assignments else 0)       # shuffle order, labels
    if n < given:
        total += n * (d * stored + 8) + (8 * given if model.capture_assignments else 0)
    total += k * d * 8                                # the initial and the current centroids
    total += k * (d + 1) * (8 if wide else 4)         # batch sums
    total += k * (computed * padded + 80)             # converted centroids; usage, bias, cap counts
    total += batch * (computed * d + 80)              # gathered rows, labels, distances, cap arrays
    if backend == "cute":
        total += batch * (computed * d + 12)          # FusedCap's bucket buffers
    total += 68 * (plan["train_steps"] + plan["polish_steps"])        # schedule and cap statistics

    # Phases that do not overlap.
    shuffle = 49 * n                                  # torch.randperm, beside the previous order
    prepare = k * (8 * d + pad)                       # FP32 centroids and their squares
    assign = rows * (pad + 12)
    if native:
        assign = rows * (max(8 * d, 8 * min(k, model.centroid_chunk_size)) + 64)
        total += _ADDMM_WORKSPACE
    rank = 48 * batch                                 # torch.sort of the batch's INT64 keys
    if not wide and (amd_triton_supported(device)
                     or not native and (not torch.are_deterministic_algorithms_enabled()
                                        if compute is torch.float16 else 128 <= d <= 4096)):
        # Triton sums: sort a chunk's labels and sum long runs in pieces (AMD: every format and
        # backend, wide rows in slices of 4,096 columns; else BF16 with Triton). Other FP16 sums run in place.
        sums = rows * 48 + 8 * (rows // 256 + 1) * 2 * d + 16 * k
        if d > 4096 and amd_triton_supported(device):
            sums += 4 * 4097 * k                      # the sums of one slice
    else:
        total += rows * (d + 1) * (12 if wide else 4)  # PyTorch sums: FP32 operand, FP64 beside it
        sums = rows * 4 * d
    update = k * (d * (28 if wide else 12) + 64) if native or d > 8192 else 0
    revive = k * (16 * d + 100) if model.unused_threshold > 0 else 0
    tail = n - plan["pass_rows"]                      # rows the batches drop, labelled at the end
    closing = 4 * k * d
    if model.capture_assignments and tail:
        part = min(tail, chunk)
        converted = computed if compute is not dtype else 0
        closing = max(closing, prepare + tail * (stored * d + 20) + part * converted * d
                      + assign * part // rows + part * 24)
    return total + max(shuffle, prepare, assign, rank, sums, update, revive, closing) + _BLAS_WORKSPACE


def memory_estimate(model, n, dtype, device, *, include_input=True):
    """Upper bound in bytes on the GPU memory ``model.train(x)`` needs.

    ``model`` is an untrained ``Emeans`` or ``EmeansBalanced``, or a ``QuantizedEmeans`` with
    ``quantizer=None`` or a ``CastQuantizer``, centered or not. The cast need not be
    trained yet: only its dtype and ``center`` count. The model's own settings
    (``k``, ``d``, ``nepochs``, ``batch_size``, ``batch_law``, chunk sizes,
    ``capture_assignments``, ``closing_handover``, ``unused_threshold``,
    ``max_points_per_centroid``, ``check_finite``, ``assignment_backend``) are used. ``x`` would have ``n``
    rows of ``dtype`` on ``device``; rows that already have the cast's dtype are taken
    as codes, as in training. With ``include_input=False`` the n x d input itself is
    left out, for data already on the GPU.

    The bound adds the input, per-row buffers (shuffle order, captured labels),
    centroid state, the statistics workspace, and the largest of four phases that do
    not overlap: the shuffle of an epoch, one assignment chunk of a batch (gathered and converted rows, native
    distance tiles, revival temporaries), the centroid update or revival split, and the closing
    pass's partial sums. With captured labels, ``closing_handover`` and the default
    revival it adds the records of the revival checks, which grow with the centroids and the
    number of batches. It adds BLAS workspaces measured on
    ROCm, then a 25% margin on everything but the input. A centered cast adds the
    FP32 rows it centers and decodes, one assignment chunk at a time. Fitting the cast
    (``CastQuantizer.train``) happens before ``train`` and is not counted. FP8, INT8 and
    custom quantizers (a ValueError) and several GPUs are not covered.

    ``EmeansBalanced`` has its own sum (``_balanced_bytes``): it keeps a whole batch of rows and
    the capacity cap's arrays for the run. It is covered with BF16 or FP16 operands, which FP32
    rows are converted to where the GPU supports them; FP32 operands raise a ValueError. Graph replay
    is covered with the Triton backend on RX 9000 (gfx120x), where it is the default: the allocated peak
    is the eager one, but the graph pool reserves more, so leave 50% above the estimate there (99 of 100
    capped settings trained; one with an 89 MiB estimate needed twice). Graph replay elsewhere (NVIDIA,
    where it is the default, the PyTorch backend, or another AMD family with EMEANS_ROCM_GRAPH_REPLAY=1) raises a ValueError: pass ``cuda_graphs=False``. As for FP16 rows in general,
    ask with the ``torch.use_deterministic_algorithms`` setting you train with: it changes the batch sums
    (not those of balanced training on AMD GPUs).

    The bound is on allocated bytes (``torch.cuda.max_memory_allocated``). PyTorch's
    allocator reserves more than that: leave 25% above the estimate, or 50% with graph replay. Graph replay (the
    default on NVIDIA and for EmeansBalanced with Triton on RX 9000, otherwise opt-in on ROCm) keeps its own memory pool and CuTe its row
    workspaces; neither is counted. Returns 0 for a CPU device, also without
    PyTorch installed. Raises a RuntimeError where training would refuse the
    representation, including "not supported: torch is not installed" for a GPU device.
    ``dtype`` and ``device`` may be given as strings, as for ``supported``.
    """
    if _device_type(device) != "cuda":
        return 0
    if torch is None:
        raise RuntimeError("not supported: %s; GPU training needs PyTorch" % _NO_TORCH)
    from .base import (_CHECK_UNUSED_EVERY, _FLOAT32_COUNT_LIMIT, _epoch_rows, _resolve_batch_law,
                       _resolve_recipe)
    from .e_means_torch import _HANDOVER_CHUNK

    from .e_means_balanced import EmeansBalanced

    balanced = isinstance(model, EmeansBalanced)
    if balanced and type(model) is not EmeansBalanced:
        raise ValueError("memory_estimate does not cover %s" % type(model).__name__)
    device = torch.device(device)
    named = _as_dtype(dtype)
    dtype = named if named is not None else dtype
    n, d, k = int(n), int(model.d), int(model.k)
    if n < 1:
        raise ValueError("n must be >= 1")
    given = n
    if model.max_points_per_centroid is not None:
        n = min(n, model.max_points_per_centroid * k)  # train copies that many rows
    cast = getattr(model, "quantizer", None)
    if cast is not None:
        from .quantizer import CastQuantizer

        if type(cast) is not CastQuantizer:  # A subclass may encode or decode differently.
            raise ValueError("memory_estimate covers models without a quantizer or with a "
                             "CastQuantizer, not %s" % type(cast).__name__)
        if cast.d != d:
            raise ValueError("the quantizer has d=%d, the model d=%d" % (cast.d, d))
    if not torch.cuda.is_available():
        raise RuntimeError("not supported: torch sees no GPU (a CPU-only build, or none visible)")
    if dtype in _torch_dtypes()[1] and not getattr(model, "_accepts_byte_codes", True):
        raise RuntimeError("%s does not train on %s rows on a GPU; use QuantizedEmeans"
                           % (type(model).__name__, dtype))
    compute = dtype
    automatic = getattr(model, "_automatic", True)
    if cast is not None:
        if dtype not in _torch_dtypes()[0]:
            raise RuntimeError("training with a CastQuantizer takes FP32, FP16 or BF16 rows, "
                               "not %s" % (dtype,))
        compute = cast.dtype
    elif dtype is torch.float32 and automatic:
        from .e_means_torch import _default_cast_supported

        if _default_cast_supported(device, model.assignment_backend):
            compute = torch.bfloat16
    backend, reason = supported(device, compute, spherical=model.spherical,
                                backend=model.assignment_backend, d=d, k=k, explain=True)
    if backend is None:
        raise RuntimeError("training does not support %s rows with assignment_backend=%r "
                           "on this device: %s" % (compute, model.assignment_backend, reason))
    centered = cast is not None and cast.center
    if centered and model.spherical and backend == "cute":
        raise RuntimeError("training does not support a spherical centered CastQuantizer with "
                           "CuTe; use assignment_backend='triton' or 'native'")
    if balanced:
        from .device_profile import balanced_graph_replay_supported, device_profile, is_rocm
        from .torch_backend import TritonBackend

        try:
            TritonBackend(4096).require_training(device)
        except (RuntimeError, ImportError, ValueError) as error:
            raise RuntimeError("balanced training on a GPU needs Triton with every "
                               "assignment_backend: %s" % error) from error
        # Replay with Triton on RDNA4 keeps the eager peak (measured on gfx1200); elsewhere the
        # graph pool is not bounded by the formula.
        if (model.cuda_graphs and balanced_graph_replay_supported(device, backend)
                and not (is_rocm() and backend == "triton" and device_profile(device).family == "rdna4")):
            raise ValueError("memory_estimate does not cover EmeansBalanced with graph replay here "
                             "(only with the Triton backend on RX 9000); use cuda_graphs=False")
        total = _balanced_bytes(model, n, given, dtype, compute, backend, device)
        return int(total * _MARGIN) + (given * d * _element_size(dtype) if include_input else 0)
    law, _ = _resolve_batch_law(model.batch_law, d)
    batch, _ = _resolve_recipe(n, k, model.nepochs, law, model.batch_size, model.alpha0)
    if model.assignment_chunk_size is not None:
        chunk = model.assignment_chunk_size
    else:
        width = max(d, min(k, model.centroid_chunk_size)) if backend == "native" else d
        chunk = min(2**20, max(8192, 2**26 // width))
    rows = min(batch, chunk)
    stored, computed = _element_size(dtype), _element_size(compute)

    total = 4 * 8 * n                                # shuffle order, per-row scratch
    if model.capture_assignments:
        total += 8 * n
    if n < given:
        total += n * (d * stored + 8) + (8 * given if model.capture_assignments else 0)
    total += 8 * k * (d + 1) * 4                      # centroids, stats, sums, readouts
    total += rows * (d + 1) * 4                       # statistics workspace
    width = stored + (computed if compute is not dtype else 0)  # gathered and converted rows
    if centered:
        width += 4                                    # x - shift, then the decoded rows
        if dtype is not torch.float32 and compute is not dtype:
            width += 4 - computed                     # both FP32 operands of x - shift
    if cast is not None and model.unused_threshold == 0:
        # No revival statistics: the rows are decoded to FP32 for the batch sums, and a chunk's
        # decoded rows are still held while the next chunk is prepared and decoded.
        held = 4 if batch > chunk else 0
        width = max(width + held, computed + 4 + held)
    if dtype is _torch_dtypes()[2]:
        width += 4                                    # FP32 copy for the batch sums
    batch_rows = rows * (d * width + 32)              # and distances, labels, norms
    if backend == "native":
        # A block's distance tile is still held while the next block's is computed.
        batch_rows += rows * min(k, 2 * model.centroid_chunk_size) * 4
        total += _ADDMM_WORKSPACE
    if (model.unused_threshold == 0 and cast is None and compute in (torch.float16, torch.bfloat16)
            and (backend == "native" or (torch.are_deterministic_algorithms_enabled()
                                         if compute is torch.float16 else not 128 <= d <= 4096))):
        batch_rows = max(batch_rows, rows * (d * (width + 4) + 32))  # FP32 copy for PyTorch sums
    # TorchBackend.split: 32 bytes per coordinate of the moved centroids, at most half of k.
    update = 16 * k * d
    if (backend == "native" or d > 4096 or dtype in _torch_dtypes()[1]
            or batch > _FLOAT32_COUNT_LIMIT):
        # Revival statistics in PyTorch, not in the fused Triton kernel: three FP32 temporaries
        # beside the rows (_accumulate_removal_rows), then an FP64 axis, its FP64 quotient and the
        # FP32 copy (_apply_statistics; Triton fuses that update up to d = 8,192, not counted apart).
        held = (computed + 4 if centered else computed) + 12
        batch_rows = max(batch_rows, rows * (d * held + 32))
        update = 20 * k * d
    if dtype in _torch_dtypes()[1]:
        total += 12 * k * (d + 1)                     # INT64 sums, and the INT32 batch sums
    if batch > _FLOAT32_COUNT_LIMIT:
        total += 8 * (k + rows) * (d + 1)             # FP64 batch sums and their operand
    closing = records = 0
    if model.capture_assignments and model.closing_handover and model.unused_threshold is None:
        # _close_split_centroids, after the batches' rows are freed: a centered cast stages its
        # rows, and closing_sums holds two FP64 partial sums per piece, at least 2 k pieces.
        part = min(n, _HANDOVER_CHUNK)
        if centered:
            part = min(part, max(1, (32 << 20) // (12 * d)))
            closing += part * d * width
        closing += 2 * 8 * d * (part // _CLOSING_PIECE + 2 * k + 1)
        # Every revival check keeps its (moved, donor) pairs: those of the earlier epochs until the
        # last one starts, its own until the closing pass, which stacks, joins and sorts them (88
        # bytes a pair). The device selector keeps k pairs a check; others at most k / 2, and so do
        # the closing copies unless the split runs on the device too (not with a centered cast).
        steps = [-(-part // batch) for part in _epoch_rows(n, model.nepochs)]
        before = sum(steps[:-1]) // _CHECK_UNUSED_EVERY
        last = sum(steps) // _CHECK_UNUSED_EVERY - before
        selected = backend != "native" and d <= 8192 and compute in (torch.float32, torch.bfloat16)
        pair = 16 * k if selected else 8 * k
        records = pair * max(before, last)
        closing += last * (pair + (88 * k if selected and not centered else 44 * k))
    # torch.randperm peaks at 49 bytes a row (ROCm 10.1), beside the previous epoch's order and the
    # second-nearest labels: 61, of which 32 are counted above.
    shuffle = 29 * n
    total += max(max(batch_rows, update, shuffle) + records, closing) + _BLAS_WORKSPACE
    if model.check_finite and dtype not in _torch_dtypes()[1]:
        # _require_finite, before training: |x| and three masks of one block, FP8 also as FP16.
        block = min(given, max(1, 2**24 // d)) * d
        total = max(total, block * (7 if stored == 1 else stored + 3))
    return int(total * _MARGIN) + (given * d * stored if include_input else 0)
