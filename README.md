# e-means-rocm

AMD GPU (ROCm) support for [e-means](https://github.com/ogaude/e-means-rocm/blob/main/contrib/e_means/README.md).
e-means is Meta FAIR's mini-batch k-means
([paper](https://arxiv.org/abs/2611.09501)), shipped in faiss as `contrib/e_means`.

The goal is that `Emeans(d, k).train(x)` runs on AMD GPUs through the
fast Triton kernels, as it does on NVIDIA, with NVIDIA results unchanged.

E-means needs only a few passes over the data. On four sets of real text embeddings (18k to 900k rows), `Emeans` with 3 passes had a
0.55% to 1.27% lower held-out loss than faiss's k-means with 25 iterations (medians of 3 or 5 seeds, one k-means run at 900k rows;
[table and method](https://github.com/ogaude/e-means-rocm/blob/main/contrib/e_means/README.md#balanced-e-means)).

> **Status: v0.2.16 released (tag `e-means-rocm-v0.2.16`) for RX 9000 (gfx1200), installable with
> `pip install emeans-rocm`; synced with upstream faiss v1.16.1. MI300X follows in v0.3.**
> On an RX 9060 XT (gfx1200, ROCm 10.1) the default `Emeans(d, k).train(x)` uses Triton, every
> data format trains (FP32, FP16, BF16; INT8/UINT8 and FP8 through `QuantizedEmeans`), the whole e-means test suite passes,
> and the rewritten kernels match PyTorch bit for bit in the numerics tests. Triton is 2.7× to 15× faster than
> PyTorch for BF16; FP16 is the fastest format here at 200k rows and INT8 at 1M and 4M rows
> (INT8 trains at 0.91× to 1.60× of BF16's speed, FP8 at 0.90× to 1.30×; see Results). Balanced e-means
> (`EmeansBalanced`) is supported on RX 9000 since v0.2.16. MI300X
> (gfx942) is planned for v0.3; MI350 (gfx950) and RX 7000 (gfx11xx) are compile-checked only.
> **NVIDIA has not been re-run on hardware** (see Known limitations).

## Quick start

Install a ROCm build of PyTorch and Triton in a fresh virtual environment, then the package
`emeans-rocm` from PyPI. For an RX 9000 card (gfx1200) on ROCm 10.1:

```bash
python3 -m venv ~/venvs/emeans-rocm && source ~/venvs/emeans-rocm/bin/activate
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  "torch[device-gfx1200]==2.14.0+rocm10.1.0"     # brings triton 3.8.0+git669b31ac.rocm10.1.0
python -m pip install emeans-rocm
```

torch 2.15.0+rocm10.1.0, which brings Triton 3.9.0, is also tested (v0.2.11).

The wheel extra is named after the GPU target (`device-gfx1200` here; `rocminfo` shows yours).
Install torch first: the package does not list it as a dependency, because pip would then
install the CUDA build from PyPI. The package pulls in `faiss-cpu` and `numpy` (in a conda
environment with `faiss-gpu`, install it with `--no-deps` to keep pip's faiss-cpu out). For the code on
`main` instead of the last release, use `python -m pip install "emeans-rocm @
git+https://github.com/ogaude/e-means-rocm"`, or `python -m pip install .` from a clone.

The package's import name is `emeans_rocm`. It holds the same code as `contrib/e_means` and
sits next to the installed faiss, whose own `faiss.contrib.e_means` (upstream's, without this fork's changes)
it leaves alone:

```python
import torch
from emeans_rocm import Emeans

x = torch.randn(200_000, 64, device="cuda")      # "cuda" also means AMD on ROCm
em = Emeans(64, 1024)
centroids, labels = em.train(x)
print(em.recipe["assignment_backend"])           # expected: "triton" on a supported AMD GPU
```

INT8 and FP8 data go through `QuantizedEmeans` with an `Int8Quantizer` or `Fp8Quantizer`; see
the [e-means README](https://github.com/ogaude/e-means-rocm/blob/main/contrib/e_means/README.md#kernels), whose examples import
`faiss.contrib.e_means` (read `emeans_rocm` with the package).

### Development setup

The tests, benchmarks and tools import `faiss.contrib.e_means`, as upstream's do. To work on
them, clone the repository (`git clone https://github.com/ogaude/e-means-rocm && cd
e-means-rocm`), install torch as above and `python -m pip install faiss-cpu numpy`; inside a
clone, `tools/gpu_session/setup.sh` does the install and the next step for the detected target.

The `faiss-cpu` wheel ships upstream's own copy of `faiss/contrib/e_means`, without this fork's changes, which would shadow
this repository. From the repository root, replace it with a symlink to the working tree (the
wheel's copy is kept aside):

```bash
C=$(python -c "import faiss.contrib, os; print(os.path.dirname(faiss.contrib.__file__))")
mv "$C/e_means" "$C/e_means.pypi-orig"
ln -s "$PWD/contrib/e_means" "$C/e_means"
python -c "import os, faiss.contrib.e_means as m; print(os.path.realpath(m.__file__))"  # this repo
```

The example above then runs with `from faiss.contrib.e_means import Emeans`. Remove the
symlink before reinstalling or uninstalling `faiss-cpu`: pip follows it and can delete or
overwrite files in the clone.

`python -m pip install -e .` does not work: the package maps `contrib/e_means` onto
`emeans_rocm` at build time, which an editable install cannot do, so the build stops with an
error. Reinstall with `python -m pip install .` after changes, or work through the symlink.

## Integrations

[emeans-core](https://github.com/ogaude/emeans-core) is the way to use this port from an application or a
framework. It is a separate package that clusters plain numpy matrices and finds near-duplicate rows, on the
CPU or on a GPU; on AMD GPUs its engine is emeans-rocm. Install a ROCm build of torch first, then:

```bash
pip install "emeans-core[rocm]"
```

These integrations are built on emeans-core, each in its own repository with its own status and install steps:

| Framework | Repository | Adds |
|---|---|---|
| Dify | [emeans-dify](https://github.com/ogaude/emeans-dify) | deduplication, clustering and diversity reranking, through a sidecar service and two plugins |
| LangChain | [emeans-langchain](https://github.com/ogaude/emeans-langchain) | clustering filter, diversity reranker and near-duplicate removal at ingestion |
| LightRAG | [emeans-lightrag](https://github.com/ogaude/emeans-lightrag) | embedding-based entity deduplication and a diversity reranker |
| LlamaIndex | [emeans-llamaindex](https://github.com/ogaude/emeans-llamaindex) | near-duplicate removal and diversity reranking |

See all the [emeans repositories](https://github.com/ogaude?tab=repositories&q=e-means). emeans-core itself is alpha, and
[its README](https://github.com/ogaude/emeans-core#install) states the emeans-rocm versions it accepts. Use emeans-rocm
directly for what emeans-core does not expose, such as tensors already on the GPU or your own training loop.

## Target GPUs

| Family | Architecture | Example GPUs | FP32 / FP16 / BF16 | INT8 | FP8 (E4M3) |
|---|---|---|---|---|---|
| CDNA 3 | gfx942 | MI300X, MI325X | compile-checked; run and tuning in v0.3 (cloud) | compile-checked | refused (no native E4M3) |
| CDNA 4 | gfx950 | MI350 series | compile-checked | compile-checked | compile-checked |
| RDNA 3 | gfx11xx | RX 7000 series, RDNA 3.5 APUs | compile-checked | compile-checked | refused (no native E4M3) |
| RDNA 4 | gfx120x | RX 9000 series | **runs, tuned** (v0.1) | **runs, tuned** (v0.2) | **runs, tuned** (v0.2) |

"Compile-checked" means that every kernel configuration the launcher can pick for that target
compiles within its shared-memory (LDS) budget, checked by GPU-free tests
(`torch_test_e_means_launch_config.py`, `torch_test_e_means_int8_compile.py`), and is selected
automatically, but has not been run. The balanced e-means kernels are part of these checks
(v0.2.14: only the capacity cap's search), except three that only the NVIDIA CuTe backend launches. The compile-checked families use the NVIDIA-fitted tile settings, except that INT8
gets a pipeline depth that fits the family's LDS, gfx950 a 64-row tile and one split-K stage,
and the balanced capacity cap's search 64 × 64 tiles with one stage up to d = 256 on every AMD family
(see the Balanced e-means section of the e-means README). Sibling chips
(gfx1101, gfx1201, ...) are matched by family. Other AMD GPUs fall back to native FP32 through
PyTorch, which upstream already supports.

## Results on RX 9000 (gfx1200)

Measured on an RX 9060 XT (16 GB), ROCm 10.1, torch 2.14.0+rocm10.1.0, triton 3.8.0, on
2026-11-28 (v0.2.9: upstream faiss `b14b3d69`, with cost-based cluster revival as the
default; Triton rows best of three rounds, PyTorch rows one round). Times are warm `train()` runs of 3 epochs on random FP32 data, converted to each format:
BF16 and FP16 by the default path during training, INT8 and FP8 by a calibrated quantizer before
timing (encoding not timed, as when data is stored encoded). "PyTorch" is
`assignment_backend="native"`. `tools/bench_train.py` reproduces these runs; speed-ups below are
computed from the unrounded times.

| Data format | 200k × 64, 1,024 centroids | 1M × 128, 4,096 centroids | 4M × 128, 16,384 centroids |
|---|---|---|---|
| BF16, Triton (the default for FP32 input) | 0.033 s | 0.134 s | 1.149 s |
| BF16, PyTorch | 0.088 s | 1.335 s | 17.211 s |
| FP16, Triton | **0.029 s** | 0.118 s | 1.162 s |
| FP16, PyTorch | 0.089 s | 1.304 s | 16.776 s |
| Native FP32, Triton | 0.047 s | 0.559 s | 7.918 s |
| Native FP32, PyTorch | 0.093 s | 1.245 s | 15.762 s |
| INT8, Triton | 0.036 s | **0.084 s** | **0.855 s** |
| FP8, Triton | 0.036 s | 0.103 s | 0.949 s |

| Speed-up | 200k × 64 | 1M × 128 | 4M × 128 |
|---|---|---|---|
| Triton over PyTorch, BF16 | 2.7× | 10.0× | 15.0× |
| Triton over PyTorch, FP16 | 3.1× | 11.1× | 14.4× |
| Triton over PyTorch, FP32 | 2.0× | 2.2× | 2.0× |
| INT8 over BF16 (Triton) | 0.91× | 1.60× | 1.34× |
| FP8 over BF16 (Triton) | 0.90× | 1.30× | 1.21× |

Final losses: FP16 and FP32 within 0.01% of BF16, INT8 within 0.06%, FP8 within 0.08%.

Re-measured with v0.2.13 (Triton rows, medians of five runs), the times are within 3% of the table at 1M × 128 and 4M × 128, and
0.88× to 1.07× of it at 200k × 64, where runs take 0.03 to 0.05 s. How each release changed the speed is in the
[changelog](https://github.com/ogaude/e-means-rocm/blob/main/CHANGELOG.md).

### What the RDNA4 tuning gains

Assignment kernel, tuned tables against the NVIDIA-fitted settings (`tools/tune_assign.py
--compare`, d = 32 to 768 (FP8: 64 to 768), k = 1,024 to 16,384, re-measured 2026-11-20). INT8
results are identical; for the other formats the tool accepts a configuration when the labels
are the same or, where tie order differs, the distances agree within rtol 1e-5 / atol 1e-4.

| Format | 65,536-row batches | 2,048-row batches |
|---|---|---|
| BF16 / FP16 | 1.06× to 2.80× | 0.95× to 3.45× |
| Native FP32 | 1.16× to 1.40× | 1.04× to 1.34× |
| INT8 | 2.99× to 8.51× | 2.57× to 10.4× |
| FP8 | 1.22× to 2.74× | 0.99× to 2.75× |

Training, each format with its tables on against off (3 warm epochs, v0.2.6; INT8 v0.2.7; FP8 v0.2.8;
`tools/bench_train.py --no-tables` gives the "off" side, all AMD tables cleared, including the
second-output rules below):

| Format | 200k × 64 | 1M × 128 | 4M × 128 |
|---|---|---|---|
| BF16 | 0.97× | 1.42× | 2.05× |
| INT8 | 0.97× | 1.87× | 2.30× |
| FP8 | 1.04× | 1.85× | 2.37× |

The split-K choice (below) does not affect training, whose batches are large.

### Findings

- **Keep BF16 on RX cards.** RDNA has no FP32 matrix instruction, so native FP32 costs 1.4× to
  6.9× the time of BF16 here, more as the problem grows. Triton is still the faster FP32 path,
  so it stays the automatic choice. INT8 (since v0.2.7) and FP8 (since v0.2.8) are faster than
  BF16 at 1M and 4M rows; in v0.2.6 both were slower (next finding but one).
- **The NVIDIA-fitted tile settings are slow on RDNA4** (wave32): mostly from 128-row tiles at
  d > 128, and the stage count and tile shape on the full-row path (64 < d ≤ 128).
- **Cost-based revival changes the INT8/FP8 balance (v0.2.6).** Revival needs every training row's
  second-nearest distance and its decoded value. With the second-nearest output, the FP8 and
  INT8 kernels ran 1.4× to 2.3× slower under the v0.2 tables (d = 64 and 128, k = 4,096). Two
  rules for that output win at every batch size they cover (timed from 2,048 to 262,144 rows,
  k = 1,024 and 16,384): FP8 for 64 < d ≤ 128 from 8,192 rows (1.46× to 2.31×, measured at
  d = 128) and INT8 for d ≤ 64 from 16,384 rows (1.15× to 1.74×, measured at d = 64); the other
  candidates won only on large batches (`tools/tune_assign.py --second`). Upstream computed the encoded rows' revival terms
  with PyTorch scatter-adds (110 ms of GPU time in a 3-epoch INT8 run at 1M × 128, plus the
  decoding); the fused kernels, which now also decode the codes, take 7.5 ms (INT8) and 8.9 ms
  (FP8), of which 5.7 ms and 5.3 ms are the EMA update of the axes (`_removal_update_kernel`).
- **INT8 and FP8 need their own settings even more** (v0.2 measurements, before cost-based
  revival). With the NVIDIA-fitted settings for both,
  INT8 trained 0.83× to 1.27× as fast as BF16; with the tuned ones for both, 1.00× to 1.37×. The largest INT8 kernel gains
  (5× to 10×) are at d ≤ 64, where upstream pads every row to 128. One pipeline stage won on
  every INT8 and FP8 shape swept.
- **Settings tuned at one batch size can lose at another.** The v0.1 BF16 settings for d ≤ 64,
  tuned at 65,536 rows, ranged from 0.55× to 1.72× of upstream's speed between 2,048 and
  262,144 rows (128-row tiles at d ≤ 32 leave work-groups idle on small batches). One
  configuration chosen over that whole range now stays at 0.96× to 1.69×.
- **Split-K pays only on very small row counts on RDNA4.** At 256 rows it is 1.1× to 3.9× faster
  in all but one case (d = 64 with 4,096 centroids: 0.71×, still chosen). At 1,024 and 4,096 rows
  it is 1.6× to 3.8× slower, yet the NVIDIA-fitted rule chose it up to 4,032 rows at d = 64 and
  8,128 rows at d ≥ 128, so RDNA4 now uses it up to 512 rows only (`tools/tune_split_k.py`). The
  cap passes up a 1.02× to 1.14× gain at 1,024 rows with d = 128.
- **FP8 encodes exactly like PyTorch.** Every FP32 value up to 448 in magnitude (2.28 billion)
  gives the same E4M3 code through Triton's conversion as through
  `tensor.to(torch.float8_e4m3fn)` (an opt-in test, `EMEANS_EXHAUSTIVE_TESTS=1`; the default run
  samples), and so do the scaled and affine encodes through a quantizer.
- **Graph replay brings no speed-up on this card** for the non-balanced classes, so they train eagerly
  by default on ROCm; replay is verified and available with `EMEANS_ROCM_GRAPH_REPLAY=1`.
- **Graph replay speeds up balanced training with Triton** on this card: 0.27× to 0.99× of the eager time in 12 cases, bit-identical
  results, same peak memory to within 1 MiB, so `EmeansBalanced` replays by default with the Triton backend on RX 9000 (gfx120x; only
  gfx1200 measured). The graph pool reserves more memory: leave 50% above `memory_estimate` (99 of 100 capped settings trained; one with
  an 89 MiB estimate needed twice).
- **Pitfalls for AMD code in general:** on ROCm `torch.cuda.get_device_capability()` returns gfx
  numbers ((12, 0) here), so a bare `>= (8, 0)` check silently matches AMD;
  `multi_processor_count` is 16 here because RDNA counts work-group processors (two CUs each);
  and `HIP_VISIBLE_DEVICES=-1` aborts ROCm 10.1 (use `ROCR_VISIBLE_DEVICES=` to hide the GPU).

## What this fork changes

Upstream e-means does not use its GPU kernels on AMD. Automatic selection treats ROCm as having
no fast backend, so by default only native FP32 through plain PyTorch works, and the default
FP32 → BF16 conversion makes `Emeans(d, k).train(x)` raise an error; native FP32 needs
`QuantizedEmeans(d, k, quantizer=None)`. An explicit `assignment_backend="triton"` is not
refused, but upstream's NVIDIA inline assembly does not run correctly on AMD. Its INT8 and FP8 tests and part
of its Triton tests are skipped on ROCm.

| Area | Change |
|---|---|
| Kernels | The 10 PTX inline-assembly snippets in the EMA-update, split and FP8-cast kernels are replaced by plain Triton arithmetic. With fusion off, on NVIDIA (sm90) every float multiply, add and subtract compiles to an explicitly rounded `.rn` instruction as the assembly did, with an FMA only in the affine FP8 cast, where the assembly had one; halving now multiplies by 0.5 instead of dividing by 2 (the same value for every input). On the four AMD families it compiles without FMA contraction. Since v1.16.1 upstream's own EMA update is plain Triton arithmetic too, and this fork uses it. |
| Device detection | New `device_profile.py`: tells NVIDIA from AMD (ROCm reports both as `"cuda"`) and maps AMD chips to a family with its wavefront size, LDS budget and matrix-instruction support. |
| Backend selection | `assignment_backend="auto"` picks Triton for FP32, FP16 and BF16 on the four families, so the default BF16 path works. Without Triton, auto falls back to PyTorch there (FP16/BF16 through `torch.addmm(out_dtype=)`, as explicit `native` already could upstream). The default FP32 → BF16 conversion is limited to the four families; other AMD GPUs keep FP32. CuTe and TMA descriptors are never selected on AMD. |
| INT8 (v0.2) | INT8/UINT8 assignment on the four families' integer matrix instructions, with a per-family pipeline depth that fits in 64 KiB of LDS (upstream's three stages need up to 112 KiB outside gfx942). |
| FP8 (v0.2) | FP8 (E4M3) assignment on the families with a native E4M3 matrix instruction, gfx950 and gfx120x. The scaled split's NVIDIA-only `libdevice.ldexp` is replaced on AMD by an exact power-of-two multiply (bit-identical to `torch.ldexp`). gfx942 and gfx11xx refuse FP8 with an error. |
| Upstream sync (v0.2.6) | faiss `b14b3d69` brought new PTX (revival statistics, the FP64 split step), now plain Triton arithmetic with fusion off (bit-equal to PyTorch on gfx1200); 12 new kernels checked for LDS (`tools/rocm_probe/lds_sweep.py`); an NVIDIA "SM90" batch-sum rule that also matched CDNA no longer does; NumPy fallbacks for three faiss C++ helpers missing from faiss-cpu 1.16.0; INT8/FP8 revival statistics in the fused Triton kernel, codes decoded there, instead of PyTorch scatter-adds. |
| Tuning | Per-family settings in `triton_assignment.py`, tuned on RDNA4: `_AMD_DIRECT_CONFIGS` (FP32, FP16/BF16, FP8), `_AMD_INT8_CONFIGS` with `_AMD_INT8_SMALL_CONFIGS` (batches up to 4,096 rows; 2,048 at d = 256), `_AMD_SPLIT_K_MAX_ROW_BLOCKS`, and since v0.2.6 `_AMD_DIRECT_SECOND_CONFIGS` / `_AMD_INT8_SECOND_CONFIGS` for launches that also return the second-nearest distance. gfx950 gets a cap to fit 64 KiB of LDS (`_AMD_DIRECT_CONFIGS["cdna4"]`, `_AMD_SPLIT_K_STAGES`). Other families keep the NVIDIA-fitted settings; `_direct_config` is the one place the launcher's choice is made. Gains are under Results. |
| Pre-flight checks (v0.2.2) | New `capabilities.py`: `supported(device, dtype, ...)` names the backend training would use, or `None` (`explain=True` adds the reason; v0.2.5: answers without torch installed); `memory_estimate(model, n, dtype, device)` bounds the GPU memory of `train` (v0.2.12: also with a `CastQuantizer`; v0.2.14: also `EmeansBalanced`; v0.2.16: also with its replay default on RX 9000). New `check_finite=True` on `Emeans`/`QuantizedEmeans` raises on NaN or infinite input. Upstream has none of these. |
| Upstream sync (v0.2.13) | faiss v1.16.1: balanced kernel launches set `enable_fp_fusion` explicitly, balanced graph replay is opt-in on ROCm and `memory_estimate` refuses `EmeansBalanced` (both the v0.2.13 state; see the next row and Pre-flight checks for today), and its FP16/BF16 tests also run on AMD. |
| Graph replay | Training uses the eager loop on ROCm (same results, only speed differs), except `EmeansBalanced` with the Triton backend on RX 9000, which replays by default; `EMEANS_ROCM_GRAPH_REPLAY=1` turns replay on for every class that supports it (not `DistributedEmeansBalanced`), `=0` off. |
| Tests | Vendor-aware skips replace the ROCm skips; INT8 and FP8 tests run on AMD. New GPU-free tests: no inline assembly and `.rn` arithmetic (four AMD targets plus sm90), NVIDIA-only features fenced off, LDS fit of every launch configuration on four AMD targets, pinned launch configurations (NVIDIA unchanged), rule boundaries. New GPU tests: bit-level checks against PyTorch, the FP8 encodes included.  |

Supported data per GPU and the converters are in the kernel table of the
[e-means README](https://github.com/ogaude/e-means-rocm/blob/main/contrib/e_means/README.md#kernels).

## Known limitations

- **Only RX 9000 (gfx120x) has been run.** MI300 (gfx942), MI350 (gfx950) and RX 7000 (gfx11xx)
  compile and are selected automatically, but are not validated and not tuned. MI300X is
  planned for v0.3.
- **gfx950 (MI350) is capped to fit 64 KiB of LDS, to be tested on hardware.** Its 128-row
  BF16/FP16 tile at d > 128 and two-stage split-K compile to 96 KiB on gfx950, more than the
  64 KiB the device profile assumes until MI350's limit is measured. So gfx950 uses 64-row tiles
  and one split-K stage. **To test on an MI350:** read its LDS limit (`tools/device_facts.py`),
  and if it is larger, raise `lds_bytes` for cdna4, drop the cap and time both.
- **The 64 KiB LDS fit is checked with AMD's ROCm Triton build only.** Compiled with upstream
  Triton from PyPI (3.8.0 and 3.9.0, on 2026-11-23), several launch configurations need 72 or
  96 KiB: gfx950 FP32 at every d, gfx1100 BF16 at d >= 192, and the BF16 split-K kernel on
  gfx1100 and gfx1200. AMD's build (`3.8.0+git669b31ac.rocm10.1.0`) fits them all. A ROCm torch
  that brings an upstream-based Triton (such as PyTorch's own ROCm wheels) is untested and may
  fail to launch these kernels.
- **FP8 runs only where E4M3 is native** (gfx120x, gfx950). MI300 and RX 7000 refuse it;
  emulated FP8 there is a possible v0.4 item.
- **NVIDIA has not been re-run on hardware.** "NVIDIA results unchanged" rests on mocked-device
  tests (backend selection, launch configurations) and on sm90 compiles of the rewritten
  kernels; the bit-level numerics tests have only run on AMD.
- **Several GPUs** (`DistributedEmeans`, `DistributedEmeansBalanced`, sharded centroids) are expected to work on AMD but are
  untested until v0.5; their tests stay skipped on ROCm.
- **Balanced e-means is supported on RX 9000** (`EmeansBalanced`, new in faiss v1.16.1); other AMD families
  and `DistributedEmeansBalanced` stay experimental on AMD (untested, compile checks only). It trains
  on an RX 9060 XT with a loss and a balance like those of the CPU class, on synthetic data and (v0.2.15) real text embeddings. v0.2.13
  stops there with an `OutOfResources` error at d = 129 to 256, and at d = 65 to 128 with up to 128 clusters, when the capacity cap is on (the default);
  this is fixed in v0.2.14. In v0.2.14 and earlier, runs may differ from one to the next (see the reproducibility entry below). Other cards are untested. Details:
  the Balanced e-means section of the [e-means README](https://github.com/ogaude/e-means-rocm/blob/main/contrib/e_means/README.md#balanced-e-means).
  On the CPU, `NumpyEmeansBalanced` needs faiss-cpu 1.16.1 or newer.
- **Fast kernel launch is verified on ROCm with Triton 3.8.x and 3.9.x only** (v0.2.9; 3.9 since
  v0.2.11). There the per-step
  Triton kernels skip Triton's per-launch argument specialization (7.4 µs instead of 9.1 µs per
  launch in a tight loop, measured on 3.8, same compiled kernels, same results); a non-ROCm torch (NVIDIA included) or any other
  Triton version uses Triton's own launch. `EMEANS_ROCM_FAST_LAUNCH=0` turns it off and
  `EMEANS_ROCM_CHECK_FAST_LAUNCH=1` checks every launch against Triton's own lookup.
- **Spherical centered casts** (v0.2.10) run on the Triton and PyTorch (`"native"`) assignment
  backends; CuTe refuses them, so on H100/H200 (where CuTe is the automatic choice) pass
  `assignment_backend="triton"`. They have not been run on NVIDIA. The mean is fitted once by
  `CastQuantizer.train(sample)`; data whose mean drifts far from that sample's is expected to lose
  part of the gain (not measured).
- **`NumpyEmeans` with as many clusters as rows (n == k) often does not return a permutation, and
  k > n without `init_centroids` fails.** With cluster revival on, a one-row cluster can lose its row while the centroids
  move; revival then splits another cluster into it, and a split late in training leaves one cluster
  empty and another with two rows. Upstream behaves the same way (at n = k = 6 with
  threshold 0.1, every run had a revival split, in faiss-cpu 1.16.0 and here; the late-split explanation is our reading). The rates depend on the size and
  the revival mode (100 seeds, d 8, 5 epochs, spherical, clustered data, n == k from 6 to 32). faiss-cpu 1.16.1 and this port (v0.2.13)
  fail equally often in every case: 67% to 100% of runs with `unused_threshold=0.1`, and 26% to 100% with the default
  cost-based revival. In faiss-cpu 1.16.0, 52% to 100% of runs fail with either setting. With revival off (`unused_threshold=0`) no run failed, at n == k nor with n
  slightly above k, so callers that need one row per cluster should turn revival off. With k > n,
  upstream raises an unrelated `IndexError` (NumPy) or tensor shape error (PyTorch) whatever the
  revival setting (facebookresearch/faiss#6017); since v0.2.11 this port raises a `ValueError` that
  says to pass `init_centroids` or use k ≤ n. Training k > n from `init_centroids` works. Reported
  by emeans-dify (v0.2.9); measured 2026-12-01, rates on faiss-cpu 1.16.1 and v0.2.13 on 2026-12-08.
- **Training is not always bit-reproducible by default**, on AMD as upstream on NVIDIA. Since the
  upstream b14b3d69 sync, with the Triton backend and cluster revival on (the default, cost-based or
  mass-based), floating-point batch sums are added from label-sorted rows without atomics, up to
  d = 4,096 and batches of 2^24 rows; with revival off (`unused_threshold=0`), FP32/BF16 sums at d ≥ 128 use a segmented
  reduction without atomics. Other paths (revival off at d < 128, d > 4,096; the PyTorch backend, which
  differs run to run here; encoded rows on the CuTe backend) may sum with atomic additions, so repeated runs can end in different clusterings.
  Measured on the RX 9060 XT (d = 768, k = 1,024, Triton, revival on, default settings): FP32,
  FP16, BF16 and FP8 runs are bit-identical without deterministic mode (v0.2.5: only FP16 and
  FP8). INT8 runs differed in v0.2.6; since v0.2.7 a stock `Int8Quantizer` sums its integer
  codes exactly and decodes once per batch, so INT8 repeats bit for bit too, and since v0.2.8
  FP8 code units are summed from label-sorted rows instead of with atomics. Revival off,
  d < 128 and d > 4,096 are not measured.
  Balanced e-means (`EmeansBalanced`) differs: since v0.2.15, on the four AMD families, its batch sums always come from
  label-sorted rows, with the Triton and PyTorch backends, at any d and for batches up to 2^24 rows,
  and its distances are added in a fixed order.
  `torch.use_deterministic_algorithms(True)` makes runs identical on every path measured,
  including INT8. Re-measured on v0.2.11 with both tested stacks (torch 2.14 with Triton 3.8,
  torch 2.15 with Triton 3.9): all 32 supported configurations of the matrix repeated bit for bit
  (four runs each, two processes, with and without deterministic mode), and Triton 3.9 gave the
  same centroids as 3.8 in every one. The same matrix on v0.2.13 repeated in all 32 on both stacks, with v0.2.11's centroids and labels.

## Development

Recorded development stack: ROCm 10.1.0, Python 3.14, torch 2.14.0+rocm10.1.0,
triton 3.8.0+git669b31ac.rocm10.1.0, faiss-cpu 1.16.0, on an RX 9060 XT (gfx1200, 32 CUs, wave32, 64 KiB
LDS per workgroup, 16 GB). Also tested since v0.2.11: torch 2.15.0+rocm10.1.0 with triton 3.9.0; since v0.2.13: faiss-cpu 1.16.1.

### Running the tests

The tests need `python -m pip install pytest`.

```bash
cd tests
# Everything except the GPU tests, without touching the GPU:
ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= python -m pytest -q $(ls *e_means*.py | grep -v -e utils -e conditions)
# Full run on a GPU (add EMEANS_ROCM_GRAPH_REPLAY=1 to include the graph-replay tests):
python -m pytest -q $(ls *e_means*.py | grep -v -e utils -e conditions)
# The same tests against the installed emeans_rocm package (no symlink needed):
PYTHONPATH=../tools python -m pytest -q -p pkg_alias $(ls *e_means*.py | grep -v -e utils -e conditions)
```

The first two commands need the development setup (see Quick start). The third uses the
`tools/pkg_alias.py` plugin, which maps `faiss.contrib.e_means` imports onto `emeans_rocm`; it
skips the three tests that check the faiss layout itself.

- Hide the GPU with `ROCR_VISIBLE_DEVICES=` (empty). `HIP_VISIBLE_DEVICES=-1` makes ROCm 10.1
  abort at the first `torch.cuda.is_available()`.
- GPU-free checks worth knowing: `torch_test_e_means_ptx_free.py` (no inline assembly, no FMA
  contraction on four AMD targets plus sm90), `torch_test_e_means_amd_fences.py` (NVIDIA-only
  features stay off on AMD; RDNA4 table shape and LDS fit), `torch_test_e_means_int8_compile.py`
  (INT8 LDS fit on four AMD targets), `torch_test_e_means_launch_config.py` (LDS fit of every
  launch configuration on four AMD targets, pinned configurations, rule boundaries),
  `torch_test_e_means_backend_selection.py` and `torch_test_e_means_device_profile.py` (mocked
  devices).
- On the GPU, `torch_test_e_means_triton_numerics.py` checks the rewritten kernels bit for bit
  against PyTorch and correctly rounded references, and `torch_test_e_means_fp8_amd.py` checks
  the FP8 encodes (plain, scaled, affine) and the `ldexp` replacement against PyTorch;
  `EMEANS_EXHAUSTIVE_TESTS=1` adds the encode of every FP32 value up to 448.

### Tools

```bash
# Smoke matrix: every precision x backend, each case in its own process with a timeout
python tools/w0_smoke.py --rows 20000 --k 256          # small, safe on a shared GPU
python tools/w0_smoke.py                               # 200k x 64, k = 1024
EMEANS_ROCM_GRAPH_REPLAY=1 python tools/w0_smoke.py    # same with graph replay

# Training benchmark (the Results tables); add --no-tables for the NVIDIA-fitted settings
python tools/bench_train.py --shapes 1000000x128x4096 --precisions bf16 fp16 fp32 int8 fp8 --replay 0

# Assignment-kernel tuning: sweep tiles, warps and stages, each candidate checked against the
# NVIDIA-fitted configuration's results; --compare times the current table against it
python tools/tune_assign.py --quick --k 1024 16384     # BF16/FP16/FP32 sweep, about two hours
python tools/tune_assign.py --dtypes int8 --quick      # INT8 sweep, about 45 minutes
python tools/tune_assign.py --dtypes fp8 --quick --d 64 128 256 768   # FP8 (d % 64 == 0)
python tools/tune_assign.py --compare                  # add --rows 2048 for small batches
python tools/tune_split_k.py                           # direct vs split-K on small row counts
```

Sweep times are for gfx1200. `tools/rocm_probe/` holds the offline compile probes (no GPU
needed) used to verify the kernel rewrite; `tools/gpu_session/` runs the whole validation and
tuning sequence on a fresh cloud GPU; see their READMEs. `python tools/check_dist.py dist/`
checks a built wheel and sdist before release (package files, nothing local, version).

### Continuous integration

GitHub Actions has no GPU, so CI runs the GPU-free part of the suite; GPU runs stay local.

- `ci.yml`, on every push to `main` and every pull request: the GPU-free tests with a CPU-only
  torch on Python 3.10 to 3.14 (Triton compile checks skip), and the package job: build,
  `tools/check_dist.py`, `twine check`, the package without torch, and the tests against the
  installed package.
  A lint job runs ruff's pyflakes rules (undefined names, redefinitions; unused imports and
  variables only in `tools/`, since the other folders mirror faiss). Locally: `ruff check .`.
- `ci-rocm-stack.yml`, weekly and on demand: the GPU-free tests on AMD's ROCm torch and Triton
  (about 6.6 GB installed), which adds the Triton compile checks for the four AMD targets.

## Releases

The latest release is v0.2.16: balanced e-means is supported on RX 9000 GPUs and replays its training steps as CUDA graphs by default there (0.27× to 0.99× of the eager training time on an RX 9060 XT, same results). Every release is in the [changelog](https://github.com/ogaude/e-means-rocm/blob/main/CHANGELOG.md).

## Roadmap

Planned work; each version needs the hardware it names. v0.3 is waiting for MI300X access. Until then, patch releases of v0.2 ship
what users of the library need.

| Version | Scope | Hardware | Status |
|---|---|---|---|
| v0.3 | MI300X (gfx942) validation and tuning; measure whether a hand-written AMD kernel (the CuTe counterpart) is worth building | MI300X (cloud) | planned; scripts ready; **waiting for cloud access** |
| v0.4 | Optionally emulated FP8 on gfx942 and gfx11xx; the hand-written kernel if v0.3's measurement calls for it | RX 9060 XT and MI300X | planned |
| v0.5 | Several GPUs (`DistributedEmeans`, `DistributedEmeansBalanced`, sharded centroids) | 8× MI300X (cloud) | planned |

The MI300X work was first planned for v0.2; it moved to v0.3 (2026-11-20) so the RX 9000 work
could be released without waiting for cloud access, and the later versions moved up by one.

Not scheduled:

- **Upstream.** Whether faiss would take the ROCm changes into `contrib/e_means` is asked in
  [faiss#6016](https://github.com/facebookresearch/faiss/issues/6016), and a first small change is proposed in
  [faiss#6015](https://github.com/facebookresearch/faiss/pull/6015). The fork keeps faiss's layout so its changes still apply there
  ([Relation to upstream faiss](https://github.com/ogaude/e-means-rocm#relation-to-upstream-faiss)); if they were merged, the package
  could shrink or be retired.
- **NVIDIA hardware run.** NVIDIA paths rest on mocked selection tests and sm90 compiles (see
  Known limitations); a run needs access to an NVIDIA GPU.

**v0.3 plan (needs an MI300X)**

| Item | Plan |
|---|---|
| gfx942 validation | smoke matrix, test suite (eager and replay), INT8 there |
| gfx942 tuning | `cdna3` entries for the BF16, INT8 and split-K tables; graph-replay default decided on measured speed |
| Hand-written backend gate | Triton BF16 assignment against rocBLAS/hipBLASLt GEMM (`tools/gemm_gate.py`); build a FlyDSL backend (v0.4) only if Triton reaches less than about 80% of the GEMM's speed |
| MI350 (gfx950), if the cloud offers one | measure its LDS limit and lift or keep the 64 KiB cap (see Known limitations) |

## Repository layout

```
pyproject.toml        builds contrib/e_means as the package emeans-rocm (import name emeans_rocm)
CHANGELOG.md          every release, newest first
contrib/e_means/      e-means source (upstream + ROCm changes); its README is the user guide
benchs/e_means/       upstream benchmarks and demos
tests/                e-means tests (upstream + new ROCm tests)
tools/rocm_probe/     offline Triton compile probes for AMD targets
tools/w0_smoke.py     precision x backend smoke matrix
tools/bench_train.py  warm train() benchmark: formats, Triton vs PyTorch, eager vs graph replay
tools/tune_assign.py  assignment-kernel tuning sweep and upstream-vs-table comparison
tools/tune_split_k.py direct vs split-K assignment on small row grids
tools/gemm_gate.py    Triton BF16 assignment vs a bare BLAS GEMM (hand-written backend gate)
tools/device_facts.py GPU and stack facts as JSON
tools/pkg_alias.py    pytest plugin: run tests/ against the installed emeans_rocm package
tools/check_dist.py   checks a built wheel and sdist before release
.github/workflows/    CI: GPU-free tests and package checks (see Continuous integration)
tools/gpu_session/    setup + one-shot session runner for a cloud GPU VM (see its README)
```

## Relation to upstream faiss

This repository starts from [facebookresearch/faiss](https://github.com/facebookresearch/faiss)
`main` at commit `14392c952788ca1d6980361cf01d1c8736afc4db` and is synced to
v1.16.1, `44f29b1cbd60a48af764a37d2eacf3fbe3bd004f`. Upstream code enters only through
unmodified import commits: `d6e4215` (the first snapshot of `contrib/e_means`, `benchs/e_means`
and the e-means tests), `7268fac` (the same paths at `b14b3d69`) and `c17cb7f` (at v1.16.1), each merged into `main`. So
`git diff c17cb7f -- contrib benchs tests` shows exactly what this fork changes in faiss's
files. Those paths mirror faiss, so changes to them apply to a faiss checkout at v1.16.1 (`git diff c17cb7f main -- contrib benchs tests > fork.patch`, then `git apply fork.patch`); `README.md`, `CHANGELOG.md`, `pyproject.toml`,
`tools/` and `.gitignore` belong to this fork only. To see what upstream changed since the last sync:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/facebookresearch/faiss.git /tmp/faiss
git -C /tmp/faiss sparse-checkout set contrib/e_means benchs/e_means tests
mkdir -p /tmp/snapshot && git archive c17cb7f contrib/e_means | tar -x -C /tmp/snapshot
diff -r /tmp/snapshot/contrib/e_means /tmp/faiss/contrib/e_means
```

## License

MIT, as faiss; see [LICENSE](https://github.com/ogaude/e-means-rocm/blob/main/LICENSE). The e-means code is by Meta Platforms, Inc. and
affiliates; the ROCm changes in this repository are under the same license.
