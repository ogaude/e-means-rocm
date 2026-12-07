# e-means-rocm

AMD GPU (ROCm) support for [e-means](https://github.com/ogaude/e-means-rocm/blob/main/contrib/e_means/README.md), the mini-batch k-means in
faiss `contrib/e_means`. The goal is that `Emeans(d, k).train(x)` runs on AMD GPUs through the
fast Triton kernels, as it does on NVIDIA, with NVIDIA results unchanged.

> **Status: v0.2.13 released (tag `e-means-rocm-v0.2.13`) for RX 9000 (gfx1200), installable with
> `pip install emeans-rocm`; synced with upstream faiss v1.16.1. MI300X follows in v0.3.**
> On an RX 9060 XT (gfx1200, ROCm 10.1) the default `Emeans(d, k).train(x)` uses Triton, every
> data format trains (FP32, FP16, BF16; INT8/UINT8 and FP8 through `QuantizedEmeans`), the whole e-means test suite passes,
> and the rewritten kernels match PyTorch bit for bit in the numerics tests. Triton is 2.7× to 15× faster than
> PyTorch for BF16; FP16 is the fastest format here at 200k rows and INT8 at 1M and 4M rows
> (INT8 trains at 0.91× to 1.60× of BF16's speed, FP8 at 0.90× to 1.30×; see Results). MI300X
> (gfx942) is planned for v0.3; MI350 (gfx950) and RX 7000 (gfx11xx) are compile-checked only.
> **NVIDIA has not been re-run on hardware** (see Known limitations).

## Quick start

Install a ROCm build of PyTorch and Triton in a fresh virtual environment, then the package
`emeans-rocm` from PyPI. For an RX 9000 card (gfx1200) on ROCm 10.1:

```bash
python3 -m venv ~/venvs/emeans-rocm && source ~/venvs/emeans-rocm/bin/activate
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  "torch[device-gfx1200]==2.14.0+rocm10.1.0"     # brings triton 3.8.0+rocm10.1.0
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
sits next to the installed faiss, whose own `faiss.contrib.e_means` (upstream's, older copy)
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

**In progress:** the framework integrations are being moved onto emeans-core and tuned, so none is listed here for
now. emeans-core itself is alpha. It states the emeans-rocm versions it accepts (0.2.0: `>=0.2.5,<0.3`). Use emeans-rocm directly for what
emeans-core does not expose, such as tensors already on the GPU or your own training loop.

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
automatically, but has not been run. They use the NVIDIA-fitted tile settings, except that INT8
gets a pipeline depth that fits the family's LDS, and gfx950 a 64-row tile and one split-K stage
(see Known limitations). Sibling chips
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

**v0.2.6 compared with v0.2.5** (v0.2.6's run of 2026-11-26 against v0.2.5's tables from 2026-11-20; a run of v0.2.5 on 2026-11-26 reproduced
them within 1.2% at 1M × 128): BF16 and FP16 trained 1.3× to 1.9× faster at the two larger shapes,
and 0.88× (BF16) and 0.95× (FP16) as fast at 200k × 64.
The gain comes from the revival path, which sums each batch in one fused Triton kernel; with
revival off (`unused_threshold=0`), BF16 at 1M × 128 takes 0.235 s, v0.2.5's time. INT8 and FP8 then trained
slower than BF16 (in v0.2.5 they were 1.0× to 1.4× faster), because revival also needs each
row's second-nearest distance and its decoded values. Right after the sync they were 2.2× to
2.6× slower than in v0.2.5 at 1M × 128; v0.2.6 brought that to 1.2× there (1.2× to 1.6×
across the three shapes, the most at 200k × 64) with fused revival statistics, codes decoded in
the kernel, and launch rules for the second-nearest output. At 1M × 128, `unused_threshold=0`
turns revival off and nearly gives back v0.2.5's INT8/FP8 times (v0.2.6: 0.200 s and 0.176 s against
0.193 s and 0.169 s), at a cost in quality: the training objective rose by about 0.9%.

**v0.2.7, INT8.** A stock `Int8Quantizer` now sums its integer codes, exactly, from label-sorted
rows, and decodes each batch once, instead of decoding every row and adding the rows with a float
scatter-add. INT8 trains 2.51× (1M × 128) and 1.58× (4M × 128) faster than v0.2.6 and 2.13× and
1.27× faster than v0.2.5 there (same-day runs of each version); at 200k × 64 it runs at 0.94× of
v0.2.6 and 0.65× of v0.2.5, where BF16 is at 0.79× of v0.2.5 (v0.2.7 runs). Runs now repeat bit
for bit (see Known limitations).

**v0.2.8, FP8.** A stock `Fp8Quantizer`'s batch sums (E4M3 code units) are added from label-sorted
rows instead of with the atomic byte kernel, which took half of an FP8 fit's GPU time at
1M × 128. FP8 trains 1.91× (1M × 128) and 1.48× (4M × 128) faster than v0.2.7 and 1.56× and
1.20× faster than v0.2.5 there; at 200k × 64 it runs at 1.04× of v0.2.7 and 0.63× of v0.2.5.
Results are unchanged bit for bit (all Triton formats at the three shapes against v0.2.7).

**v0.2.8, small shapes.** At 200k × 64 every format stayed slower than v0.2.5 (BF16 0.74×, INT8 0.65×,
FP8 0.63×) although its GPU kernel time is the same or lower: cost-based revival launches about
twice as many small kernels (3,700 to 4,100 per 3-epoch fit against 1,600 to 2,000), and at that
size the GPU waits on the host. (BF16 at 200k × 64 was noisy from round to round: 0.038 to 0.070 s
in v0.2.8's run, 0.036 s in v0.2.7's; its code did not change.) With revival off (`unused_threshold=0`) all three trained
at v0.2.5's speed (25 to 26 ms against 25 to 28 ms for a 3-epoch fit).

**v0.2.9, small shapes.** Two host-side changes, results bit-identical: INT8/FP8 sort each chunk's
labels once instead of twice (20% to 22% fewer kernel launches per fit: 4,069 to 3,253 for INT8,
3,737 to 2,921 for FP8), and the per-step Triton kernels launch through their cached compiled
kernel (inside a 200k-row fit, under a per-launch timer, 22-23 µs to 16-17 µs per launch: 3.4 ms
(INT8) and 2.0 ms (BF16) less launch time per fit; ROCm with Triton 3.8 only). Against v0.2.8 in the same session:
INT8 1.13×, FP8 1.17× and BF16 1.13× at 200k × 64; INT8 1.11× and FP8 1.08× at 1M × 128; 1.00×
to 1.01× at 4M × 128. At 200k × 64, BF16, INT8 and FP8 are still slower than v0.2.5 (0.86×,
0.78×, 0.69×); the rest is probably per-step host work in cost-based revival (a hypothesis; see
the v0.2.9 release history).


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
  INT8 trained 0.83× to 1.27× as fast as BF16; with the tuned ones for both, 1.00× to 1.37×
  (same run as the tuning-gain table). The largest INT8 kernel gains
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
- **Graph replay brings no speed-up on this card** for the non-balanced classes (0.94× and 1.00×), so training runs eagerly
  by default on ROCm; replay is verified and available with `EMEANS_ROCM_GRAPH_REPLAY=1`.
- **Pitfalls for AMD code in general:** on ROCm `torch.cuda.get_device_capability()` returns gfx
  numbers ((12, 0) here), so a bare `>= (8, 0)` check silently matches AMD;
  `multi_processor_count` is 16 here because RDNA counts work-group processors (two CUs each);
  and `HIP_VISIBLE_DEVICES=-1` aborts ROCm 10.1 (use `ROCR_VISIBLE_DEVICES=` to hide the GPU).

## What this fork changes

Upstream e-means does not use its GPU kernels on AMD. Automatic selection treats ROCm as having
no fast backend, so by default only native FP32 through plain PyTorch works, and the default
FP32 → BF16 conversion makes `Emeans(d, k).train(x)` raise an error; native FP32 needs
`QuantizedEmeans(d, k, quantizer=None)`. An explicit `assignment_backend="triton"` is not
refused, but upstream's NVIDIA inline assembly does not run correctly on AMD. Most GPU tests
(Triton, FP16/BF16, INT8, FP8) are skipped on ROCm.

| Area | Change |
|---|---|
| Kernels | The 10 PTX inline-assembly snippets in the EMA-update, split and FP8-cast kernels are replaced by plain Triton arithmetic. With fusion off, on NVIDIA (sm90) every float multiply, add and subtract compiles to an explicitly rounded `.rn` instruction as the assembly did, with an FMA only in the affine FP8 cast, where the assembly had one; halving now multiplies by 0.5 instead of dividing by 2 (the same value for every input). On the four AMD families it compiles without FMA contraction. Since v1.16.1 upstream's own EMA update is plain Triton arithmetic too, and this fork uses it. |
| Device detection | New `device_profile.py`: tells NVIDIA from AMD (ROCm reports both as `"cuda"`) and maps AMD chips to a family with its wavefront size, LDS budget and matrix-instruction support. |
| Backend selection | `assignment_backend="auto"` picks Triton for FP32, FP16 and BF16 on the four families, so the default BF16 path works. Without Triton, auto falls back to PyTorch there (FP16/BF16 through `torch.addmm(out_dtype=)`, as explicit `native` already could upstream). The default FP32 → BF16 conversion is limited to the four families; other AMD GPUs keep FP32. CuTe and TMA descriptors are never selected on AMD. |
| INT8 (v0.2) | INT8/UINT8 assignment on the four families' integer matrix instructions, with a per-family pipeline depth that fits in 64 KiB of LDS (upstream's three stages need up to 112 KiB outside gfx942). |
| FP8 (v0.2) | FP8 (E4M3) assignment on the families with a native E4M3 matrix instruction, gfx950 and gfx120x. The scaled split's NVIDIA-only `libdevice.ldexp` is replaced on AMD by an exact power-of-two multiply (bit-identical to `torch.ldexp`). gfx942 and gfx11xx refuse FP8 with an error. |
| Upstream sync (v0.2.6) | faiss `b14b3d69` brought new PTX (revival statistics, the FP64 split step), now plain Triton arithmetic with fusion off (bit-equal to PyTorch on gfx1200); 12 new kernels checked for LDS (`tools/rocm_probe/lds_sweep.py`); an NVIDIA "SM90" batch-sum rule that also matched CDNA no longer does; NumPy fallbacks for three faiss C++ helpers missing from faiss-cpu 1.16.0; INT8/FP8 revival statistics in the fused Triton kernel, codes decoded there, instead of PyTorch scatter-adds. |
| Tuning | Per-family settings in `triton_assignment.py`, tuned on RDNA4: `_AMD_DIRECT_CONFIGS` (FP32, FP16/BF16, FP8), `_AMD_INT8_CONFIGS` with `_AMD_INT8_SMALL_CONFIGS` (batches up to 4,096 rows; 2,048 at d = 256), `_AMD_SPLIT_K_MAX_ROW_BLOCKS`, and since v0.2.6 `_AMD_DIRECT_SECOND_CONFIGS` / `_AMD_INT8_SECOND_CONFIGS` for launches that also return the second-nearest distance. gfx950 gets a cap to fit 64 KiB of LDS (`_AMD_DIRECT_CONFIGS["cdna4"]`, `_AMD_SPLIT_K_STAGES`). Other families keep the NVIDIA-fitted settings; `_direct_config` is the one place the launcher's choice is made. Gains are under Results. |
| Pre-flight checks (v0.2.2) | New `capabilities.py`: `supported(device, dtype, ...)` names the backend training would use, or `None` (`explain=True` adds the reason; v0.2.5: answers without torch installed); `memory_estimate(model, n, dtype, device)` bounds the GPU memory of `train` (v0.2.12: also with a `CastQuantizer`). New `check_finite=True` on `Emeans`/`QuantizedEmeans` raises on NaN or infinite input. Upstream has none of these. |
| Upstream sync (v0.2.13) | faiss v1.16.1: balanced kernel launches set `enable_fp_fusion` explicitly, balanced graph replay is opt-in on ROCm, `memory_estimate` refuses `EmeansBalanced`, and its FP16/BF16 tests also run on AMD. |
| Graph replay | Training uses the eager loop on ROCm (same results, only speed differs); `EMEANS_ROCM_GRAPH_REPLAY=1` opts in to replay. |
| Tests | Vendor-aware skips replace the ROCm skips; INT8 and FP8 tests run on AMD. New GPU-free tests: no inline assembly and `.rn` arithmetic (four AMD targets plus sm90), NVIDIA-only features fenced off, LDS fit of every launch configuration on four AMD targets, pinned launch configurations (NVIDIA unchanged), rule boundaries. New GPU tests: bit-level checks against PyTorch, the FP8 encodes included. One upstream IVF test made robust to OpenBLAS builds. |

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
- **Balanced e-means is experimental on AMD GPUs** (`EmeansBalanced`, new in faiss v1.16.1). It trains
  on an RX 9060 XT with a loss and a balance like those of the CPU class, on synthetic data only. `memory_estimate`
  refuses it, FP16 runs may differ from run to run, and real data and other cards are untested. Details:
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
  empty and another with two rows. Upstream faiss-cpu 1.16 behaves the same way (at n = k = 6 with
  threshold 0.1, every run had a revival split, in both; the late-split explanation is our reading). The rates depend on the size and
  the revival mode (100 seeds, d 8, 5 epochs, spherical, clustered data, n == k from 6 to 32): with `unused_threshold=0.1`, 52% to 100% of runs upstream and 67%
  to 100% here; with this port's default cost-based revival, 26% to 100% (upstream's default
  behaves as 0.1). With revival off (`unused_threshold=0`) no run failed, at n == k nor with n
  slightly above k, so callers that need one row per cluster should turn revival off. With k > n,
  upstream raises an unrelated `IndexError` (NumPy) or tensor shape error (PyTorch) whatever the
  revival setting (facebookresearch/faiss#6017); since v0.2.11 this port raises a `ValueError` that
  says to pass `init_centroids` or use k ≤ n. Training k > n from `init_centroids` works. Reported
  by emeans-dify (v0.2.9); measured 2026-12-01.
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
  `torch.use_deterministic_algorithms(True)` makes runs identical on every path measured,
  including INT8. Re-measured on v0.2.11 with both tested stacks (torch 2.14 with Triton 3.8,
  torch 2.15 with Triton 3.9): all 32 supported configurations of the matrix repeated bit for bit
  (four runs each, two processes, with and without deterministic mode), and Triton 3.9 gave the
  same centroids as 3.8 in every one.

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
- `torch_test_e_means_ivf.py::TestIVFFlat::test_all_probes_split_tiles_empty_lists_and_ties`
  failed by one rounding step on this torch build, also on the unmodified upstream snapshot:
  the ROCm wheels use OpenBLAS, whose FP32 CPU matmul results depend on the matrix shape, so the
  index's batched products and the test's single product could differ in the last bit. The
  test now requires identical ids and scores within FP32 rounding of the represented operands;
  on the test's data, unrepresented (FP32) operands miss that bound by about 100 times.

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

## Roadmap

The work runs on two tracks. The **GPU track** adds and tunes hardware; each of its versions
needs the hardware it names. The **integration track** ships what callers of the library need,
as patch releases of the current version, and needs no new hardware. Since v0.2.1 only the
integration track has moved: v0.3 is waiting for MI300X access.

**GPU track**

| Version | Scope | Hardware | Status |
|---|---|---|---|
| **v0.1** | Triton as the default AMD path for FP32, FP16 and BF16; validated and tuned on RDNA4 | RX 9060 XT | **released** 2026-11-19 |
| **v0.2** | INT8 on all four families; native FP8 on gfx120x and gfx950; RDNA4 tuning for both, small-batch settings and the split-K choice; the cloud session tooling | RX 9060 XT | **released** 2026-11-20; v0.2.1 (review fixes) the same day |
| v0.3 | MI300X (gfx942) validation and tuning; measure whether a hand-written AMD kernel (the CuTe counterpart) is worth building | MI300X (cloud) | planned; scripts ready; **waiting for cloud access** |
| v0.4 | Optionally emulated FP8 on gfx942 and gfx11xx; the hand-written kernel if v0.3's measurement calls for it | RX 9060 XT and MI300X | planned |
| v0.5 | Several GPUs (`DistributedEmeans`, sharded centroids) | 8× MI300X (cloud) | planned |

The MI300X work was first planned for v0.2; it moved to v0.3 (2026-11-20) so the RX 9000 work
could be released without waiting for cloud access, and the later versions moved up by one.

**Integration track**

These came from projects that use this port. Integration work now goes through emeans-core (see Integrations).

| Release | Scope | Status |
|---|---|---|
| **v0.2.2** | Pre-flight checks: `supported()`, `memory_estimate()`, `check_finite=True` | **released** 2026-11-22 |
| **v0.2.3** | `Emeans` refuses INT8/UINT8 rows on the GPU with an error naming `QuantizedEmeans` | **released** 2026-11-22 |
| **v0.2.4** | Installable package `emeans-rocm` (import name `emeans_rocm`) on PyPI; users no longer need the symlink into faiss-cpu (development still uses it) | **released** 2026-11-23 |
| **v0.2.5** | `supported()` and `memory_estimate()` answer without torch installed; `supported(..., explain=True)` gives the reason; a smaller wheel | **released** 2026-11-23 |
| **v0.2.6** | Synced with upstream faiss `b14b3d69` (cost-based revival by default, fractional epochs, BF16 IVF training and two-nearest IVF search); ROCm work for the new code; INT8/FP8 revival speed; CPU path on faiss-cpu 1.16.0 | **released** 2026-11-26 |
| **v0.2.7** | INT8 training repeats bit for bit and is 1.58× to 2.51× faster at 1M to 4M rows (exact integer code sums from label-sorted rows); determinism measured on AMD | **released** 2026-11-27 |
| **v0.2.8** | FP8 training 1.48× to 1.91× faster at 1M to 4M rows (code-unit sums from label-sorted rows), results unchanged | **released** 2026-11-27 |
| **v0.2.9** | Small shapes: INT8/FP8 1.08× to 1.17× faster at 200k and 1M rows, BF16 1.13× at 200k (one label sort per chunk, fast kernel launch on ROCm), results unchanged | **released** 2026-11-28 |
| **v0.2.10** | Spherical training with a centered `CastQuantizer` for low-contrast (tight-cone) embeddings: 99.8% label agreement with FP32 (BF16 default: 82%) at 1.16× to 1.29× the BF16 default's time, 3.2× to 6.2× faster than FP32; default paths unchanged | **released** 2026-12-01 |
| **v0.2.11** | Triton 3.9 (torch 2.15.0+rocm10.1.0) with fast launch; explicit FP fusion, so the default change Triton 3.9 announces for 3.10 should not change results; a clear error for k > n; results unchanged in Triton's default environment | **released** 2026-12-01 |
| **v0.2.12** | `memory_estimate()` covers `CastQuantizer`, centered or not, and counts memory it missed (many centroids with captured labels, native backend, more than 4,096 dimensions, raw byte and FP8 rows, shuffle, `check_finite`, `max_points_per_centroid`); training unchanged | **released** 2026-12-07 |
| **v0.2.13** | Synced with upstream faiss v1.16.1: balanced e-means (experimental on AMD GPUs); results and Triton training speed of the existing classes unchanged in every configuration compared | **released** 2026-12-07 |

Not scheduled on either track:

- **Upstream.** Whether faiss would take the ROCm changes into `contrib/e_means` has not been
  asked yet. The fork keeps faiss's layout so its changes still apply there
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

### Release history

**v0.2.13 (2026-12-07, tag `e-means-rocm-v0.2.13`)**: synced with upstream faiss v1.16.1; balanced e-means,
experimental on AMD GPUs.
*Changes.* From upstream (`44f29b1c`, 2026-12-04): balanced e-means (`EmeansBalanced`, `NumpyEmeansBalanced` and
their distributed versions), which keeps clusters close to equal in size with one learned bias per cluster, and updates
its centroids from FP64 means and masses for batches above 2^24 rows; `step_batch(rows)`, which trains on one batch you supply and returns
its labels, also on the existing classes; a reorganized training loop; a smaller test suite. Upstream's centroid-update
kernel no longer uses PTX assembly, so this fork's replacement is dropped for upstream's (the same operations in the same
order). For ROCm: every balanced kernel launch sets `enable_fp_fusion` explicitly, balanced training uses graph replay
only with `EMEANS_ROCM_GRAPH_REPLAY=1`, and `memory_estimate` raises a `ValueError` for `EmeansBalanced`, whose GPU memory
has not been measured. `NumpyEmeansBalanced` needs faiss-cpu 1.16.1 and says so on older versions; everything else still
runs on faiss-cpu 1.16.0. This fork's own training tests moved to separate files.
*Integrations.* The README now points to [emeans-core](https://github.com/ogaude/emeans-core) as the one integration path, in place of the
separate emeans-haystack and emeans-dify entries; the framework integrations on top of it are in progress. emeans-core 0.2.0's own tests with this version: 277 passed and 55 skipped on the CPU in
a clean environment (faiss-cpu 1.16.0). On the RX 9060 XT 331 passed and 1 failed, as with v0.2.12: a comparison with recorded CPU results,
which passes in the clean environment; the development environment's faiss uses this repository's e-means instead of the stock copy.
*Results* (RX 9060 XT, ROCm 10.1, torch 2.14 with Triton 3.8 unless stated). The existing classes gave the same results in every
configuration compared: centroid hashes of 12 trainings (FP32, FP16, BF16, spherical BF16, INT8, FP8 at 200k × 64 and 1M × 128, 3 epochs) are
identical to v0.2.12's on Triton 3.8 and 3.9. The determinism matrix (100k × 768 Cohere embeddings, 1,024 clusters) repeats bit
for bit in all 32 supported configurations on both stacks, with the same centroids and labels as v0.2.11. Training time against v0.2.12 (medians
of 5 alternating rounds, fresh processes, Triton backend, graph replay off, 5 formats): 0.998× to 1.009× at 1M × 128, 1M × 768 and 4M × 128;
0.92× to 1.01× at 200k × 64 and 500k × 384, where runs take 0.03 to 0.25 s. `memory_estimate` was never below the
measured peak in 197 new runs (1.01× to 2.96×), six of them with batches above 2^24 rows (existing classes).
Balanced e-means against `NumpyEmeansBalanced` (synthetic data with uneven clusters, 8 epochs of which 4 polish; median
of 5 seeds; loss is the mean squared distance to the assigned centroid):

| Vectors, clusters | Class | Loss | Largest cluster / mean |
|---|---|---|---|
| 60k × 32, 256 | CPU | 36.64 | 1.31 |
| | GPU, BF16 | 36.56 | 1.29 |
| | GPU, FP16 | 36.68 | 1.28 |
| 200k × 128, 1,024 | CPU | 170.9 | 1.36 |
| | GPU, BF16 | 170.7 | 1.36 |
| | GPU, FP16 | 172.9 | 1.34 |

Single seeds vary more: FP16 at 60k × 32 was between 36.62 and 38.53 (CPU: 35.44 to 36.84), and at 200k × 128 between 167.7 and
181.1 (CPU: 166.9 to 176.4). Balance costs loss and time: on the same data (seed 0, BF16) plain `Emeans` had a loss of 29.9
instead of 36.9 and a largest cluster of 1.72 instead of 1.25 times the mean at 60k × 32, and 124.4 instead of 170.7 and 2.02 instead of
1.36 at 200k × 128. It trained in 0.03 and 0.06 s, against about 0.7 s for balanced training (repeated runs in one process).

Tests on gfx1200: 287 passed and 32 skipped with faiss-cpu 1.16.1 (280 and 39 with 1.16.0), 289 and 30 with graph
replay, 287 and 32 on Triton 3.9 with every fast launch checked, and 189 and 129 with the GPU hidden (faiss-cpu 1.16.0). There are fewer tests than in v0.2.12 because upstream
removed many. The v0.2.12 tests, run once against the new code, gave 398 passed, 88 skipped and 17 failures (subtests included). All 17 fail on changed
internals or names (a new kernel argument, a moved private constant, the new public classes), not on a training result; three of them stop before they check one.
*Hypotheses.* Balanced FP16 runs at 200k × 128 differ from run to run probably because some sums use atomic additions;
BF16 runs repeated bit for bit, and so did FP16 with `torch.use_deterministic_algorithms(True)`.
*Issues.* Balanced e-means on AMD was checked on one card with synthetic data only, and its quality and repeatability on Triton 3.8 only (on 3.9 only its
tests ran). FP16 at 200k × 128 gave 4 different results in 5 runs, and 2 in 5 with graph replay. Real data, the other AMD families,
several GPUs and its GPU memory are not measured, and its kernel settings are upstream's, chosen on an H100. Graph replay looked faster for balanced
training (0.19 s against about 0.7 s at 60k × 32, 0.33 to 0.37 s against 0.63 s at 200k × 128), but these are repeated runs in one process, not an
alternating comparison, so it stays opt-in. Upstream's new Triton centroid update for IVF training stays
NVIDIA-only here; AMD GPUs use the PyTorch update there. NVIDIA has not been re-run on hardware.

**v0.2.12 (2026-12-07, tag `e-means-rocm-v0.2.12`)**: `memory_estimate` covers cast quantizers and
counts memory it missed.
*Changes.* `memory_estimate` accepts a `QuantizedEmeans` with a `CastQuantizer`, centered or not. The
cast need not be trained, so the check can run before the data is on the GPU; fitting the cast is not
counted. A centered cast adds the FP32 rows it centers and decodes, one assignment chunk at a time. FP8,
INT8 and custom quantizers (`CastQuantizer` subclasses included) still raise a `ValueError`.
*Fixed.* The estimate is meant as an upper bound, but could be below the real peak. It now also counts:
the closing pass's two FP64 partial-sum buffers (many centroids, with captured assignments and the default
cost-based revival); the second distance tile the native backend holds when k is above
`centroid_chunk_size` (4,096 by default); the temporaries of the revival statistics where they run in
PyTorch instead of the fused Triton kernel (native backend, more than 4,096 dimensions, raw INT8/UINT8
rows); the INT64 sums of raw INT8/UINT8 rows and the FP32 copy of raw FP8 rows; and the FP64 sums of batches
above 2^24 rows. Such batches also run the revival statistics in PyTorch, with Triton too. The temporaries of
a revival split are counted for up to half of the centroids moving in one check. With captured assignments,
`closing_handover` and cost-based revival (all defaults) it counts the records of the revival checks, which were
the largest gap: every check (one per 5 batches) keeps up to 16 bytes per centroid, and the closing pass copies
and sorts them. It also
counts the scratch memory of the epoch shuffle, the decoded rows of a cast with `unused_threshold=0`, the
`check_finite=True` scan and the copy that `max_points_per_centroid` makes. INT8 and UINT8 rows with `Emeans`
now raise a `RuntimeError`, since training refuses them. Most estimates for the settings above go up, so a
caller that compares them with a memory limit may now refuse a run it used to accept. With a small
`max_points_per_centroid` they can go down, because only the subset is trained on. Training code is unchanged.
*Documentation.* The e-means README (Low-contrast data) now has results on real text: with English and
Chinese Wikipedia articles and three embedding models, up to 200k rows, the default BF16 conversion lost no
meaningful deduplication recall (median of three seeds at most 0.002 below the CPU and native FP32). It no
longer says that cosines around 0.95 are common with text embeddings, and it recommends the centered cast for
low-contrast data only, or when the labels disagree with an FP32 assignment, not for deduplication in general.
*Results* (RX 9060 XT, torch 2.14.0+rocm10.1.0, Triton 3.8.0; peak of PyTorch's allocator, input
included, each run in a fresh process). The estimate was never below the peak in 578 runs, 354 with Triton
and 224 native (median 1.21×, range 1.01× to 2.96×; 7 runs above 1.70×):

| Runs | What | Estimate / peak |
|---|---|---|
| 368 | Chosen shapes: up to 1M × 1024, 2M × 384 and 200k × 6144 with Triton, 1M × 1536 and 2M × 384 native; 64 to 65,536 centroids; six with batches of 17 or 18 million rows | 1.04× to 1.64× |
| 150 | Settings drawn at random: 20k to 7.4M vectors, 4 to 3,072 dimensions, 4 to 50,516 centroids, with and without casts, captured assignments, `check_finite` and `max_points_per_centroid` | 1.01× to 1.85× |
| 41 | Revival records, revival off, `check_finite`, subsets | 1.06× to 2.96× |
| 19 | Half of the initial centroids far from the data, so that many move at once; no captured assignments | 1.27× to 1.70× |

The peaks of the first group were measured while the formula was being extended; its estimates were then
recomputed with the final code (training code did not change). v0.2.11 covers 143 of those 368 runs and was too
low in 83, by up to 30%; many of the shapes were chosen to show the gaps. Of the random runs it covers 55 (no
quantizer, no `max_points_per_centroid`) and was too low in 17, by up to 67%. The largest gaps are in the group of
41: up to 90%. Examples with FP32 rows, the first two from that group and the others from the 368:

| Model | Vectors, centroids | Backend | Epochs, batch | v0.2.11 | v0.2.12 | Measured peak |
|---|---|---|---|---|---|---|
| `Emeans` | 1M × 64, 65,536 | Triton | 2, 1,024 | 495 MiB | 2,240 MiB | 1,798 MiB |
| `Emeans` | 1M × 8, 65,536 | Triton | 6, 1,024 | 141 MiB | 1,745 MiB | 1,476 MiB |
| `Emeans` | 400k × 64, 32,768 | Triton | 2, default | 251 MiB | 344 MiB | 288 MiB |
| `Emeans` | 1M × 128, 65,536 | Triton | 2, default | 1,001 MiB | 1,284 MiB | 1,082 MiB |
| `Emeans` | 400k × 64, 32,768 | native | 2, default | 691 MiB | 1,013 MiB | 801 MiB |
| `quantizer=None` | 1M × 1024, 1,000 | native | default | 5,108 MiB | 5,756 MiB | 5,345 MiB |
| `quantizer=None` | 200k × 6144, 500 | Triton | default | 5,495 MiB | 6,455 MiB | 6,099 MiB |

Centroid hashes of 12 trainings (FP32, FP16, BF16, spherical BF16, INT8, FP8 at 200k × 64 and 1M × 128,
3 epochs) are identical to v0.2.11's on Triton 3.8.0 and 3.9.0. Tests: 403 passed and 88 skipped on gfx1200
with Triton 3.8 (407 with graph replay, 295 with the GPU hidden), 403 with Triton 3.9 with every fast
launch checked; seven new tests.
*Hypotheses.* The earlier tests missed the gaps probably because their shapes were small, none combined many
centroids with small batches and captured assignments, and they measure many cases in one process: PyTorch's
32 MiB BLAS workspace is already allocated after the first case and no longer counts in the peak.
*Issues.* The estimate bounds allocated memory. PyTorch's allocator reserves more than that, so a run can fail
with exactly the estimated memory free. With the allocator capped at the estimate, 138 of 158 settings trained (the
150 random ones and 8 chosen); 152 did with 11% more and all 158 with 25% more. The six that needed the 25% have
estimates below 500 MiB. With graph replay, 33 of 57 settings trained at the estimate, 45 with 11% more, 52 with 25%
and all with 50%. With many centroids and small batches the revival
records can dominate; `closing_handover=False` or `capture_assignments=False` avoids them (1M × 64, 65,536
centroids, batches of 1,024: 453 and 446 MiB instead of 1,798). Graph replay (the default on NVIDIA, opt-in on
ROCm) keeps its own memory pool, which is why it needs more, and CuTe keeps row workspaces; neither is counted. The margin is thin in places:
1.01× to 1.02× in two random runs with `max_points_per_centroid`, 1.03× with a cast at 600k × 1024, 1.04× on the native backend at 2M × 384 and
1M × 1536. It is loose where many centroids could move but probably few do: 2.96× with FP16 rows and 2.12× with a centered
cast at 1M × 64, 65,536 centroids and batches of 1,024. With revival off it was up to 1.85× in small runs. The estimate comes from reading the code and from these
measurements, so a setting outside them can still exceed it. All these runs were made with Triton 3.8 only; on
3.9 the test suite checks smaller shapes. Not measured: NVIDIA, CuTe, other AMD GPUs, more than 65,536 centroids,
deterministic mode. FP8 and INT8 quantizers and several GPUs are not covered.

**v0.2.11 (2026-12-01, tag `e-means-rocm-v0.2.11`)**: Triton 3.9, explicit FP fusion, k > n.
*Changes.* Fast kernel launch now also runs with Triton 3.9.x (torch 2.15.0+rocm10.1.0). Triton 3.9
adds the `fpsan_homomorphic_casts` compilation option to every launch: a launch with it set goes
through Triton's own launch. Triton 3.10 is not verified and falls back to Triton's own launch. The 16 Triton
launches that left `enable_fp_fusion` unset now pass `True`. That is the 3.8 and 3.9 default, so
results do not change in Triton's default environment, and 3.9's warning about it is gone; 3.9 warns
that 3.10 will turn the default off, which would change these kernels' rounding. These launches now
also ignore `TRITON_DEFAULT_FP_FUSION=0` (on Triton 3.9, `TRITON_FORCE_DISABLE_FP_FUSION=1` still
turns fusion off). `train()` with fewer rows than centroids raises a `ValueError` naming the fix
(pass `init_centroids`, or k ≤ n) instead of an unrelated `IndexError` or shape error (`NumpyEmeans`,
`Emeans`, `QuantizedEmeans`; `EmeansShardedCentroids` checks the rows on each rank, untested); upstream
has the same crash (facebookresearch/faiss#6017). Known limitations gain a bullet on n == k. Two of
the tests that start GPU child processes free the parent's cached GPU memory first.
*Results* (RX 9060 XT). Centroid hashes of 12 trainings (FP32, FP16, BF16, spherical BF16, INT8, FP8
at 200k × 64 and 1M × 128, 3 epochs) are identical to v0.2.10's on Triton 3.8.0, and identical on
Triton 3.9.0. Fast launch on Triton 3.9 saves as much as on 3.8: 200k × 64, 1,024 centroids, 3 epochs,
median over five rounds (each configuration a fresh process, median of ten warm fits), fast launch off → on, BF16
34.7 → 32.2 ms and INT8 43.8 → 40.7 ms on 3.9 (34.9 → 32.8 ms and 44.1 → 41.8 ms on 3.8); round
medians spread by up to 7 ms, so single runs cannot show the 2-3 ms saving. Tests: 396 passed and 88 skipped on gfx1200 with Triton 3.8 (400 with graph replay, 295 with the GPU hidden), 396 with Triton 3.9 with every fast launch checked and the FP-fusion warning as an error; two new tests.
*Hypotheses.* The hang behind the test change: a child process started while the parent pytest process
held 15.2 GB of VRAM (amd-smi, 36 MB free; read during the session, not logged) waited forever in the
HIP runtime (GPU idle). The parent held that much probably because failed tests keep their GPU
tensors alive through their tracebacks. With one process holding 15,872 MiB on purpose (also not
logged), a second one got out-of-memory errors from PyTorch and hipBLASLt, then made no progress
until its 100 s timeout. That a starved process hangs instead of failing is our reading
of ROCm 10.1's behaviour, not traced inside the runtime.
*Issues.* The first fits after upgrading compile many kernels again: the first whole Triton 3.8 test
suite after the change took 10 min 21 s, the next ones 1 min 44 s. Triton's cache key includes each
kernel's source line (`JITFunction.cache_key`), and the change moved the kernels in
`triton_assignment.py`; that this caused the recompile is likely (the first run printed 2,455
compile-time warnings, the next 8) but not tested on its own. Triton 3.10 is untested, and
fast launch is off there. NVIDIA is not run.

**v0.2.10 (2026-12-01, tag `e-means-rocm-v0.2.10`)**: spherical centered casts.
*Changes.* `QuantizedEmeans(d, k, spherical=True, quantizer=CastQuantizer(d, dtype, center=True))`
is accepted (it used to raise). Rows are rounded as x − m, centroids stay uncentered, and the
kernels' per-centroid term carries −2 m · c in FP32, so the ranked score is still −2 x · c and
`assign` returns x · c. Triton and PyTorch (`"native"`) assignment; CuTe refuses it. Default paths are
unchanged: the new code runs only for this combination. The e-means README explains when the
default BF16 conversion hurts (Low-contrast data) and how to use the centered cast.
*Results* (RX 9060 XT; unit vectors in a tight cone, average pairwise cosine 0.957, d = 384,
k = n / 50, 5 epochs, mean fitted on the first 20k rows; near-duplicate pairs built at cosine 0.951
to 0.961, a few overwritten by later pairs (measured range 0.85 to 0.961); pair recall = the pair found
within the 16 nearest centroids of either row). Label agreement with an FP32 assignment to the
model's own centroids: BF16 default 0.810 / 0.824 / 0.827 at 20k / 100k / 200k rows, centered BF16 0.998 at
all three. Pair recall at the same sizes: BF16 default 0.847 / 0.742 / 0.685, centered BF16
0.902 / 0.786 / 0.725, native FP32 0.896 / 0.783 / 0.727, CPU `NumpyEmeans` 0.891 / 0.786 / 0.731.
Speed (3 epochs, d = 384, k = n / 50, median of three rounds after a warm-up, synchronized):
centered BF16 0.107 s at 200k and 1.17 s at 1M rows, against 0.083 s and 1.01 s for the BF16
default (1.29× and 1.16× slower) and 0.338 s and 7.22 s for native FP32 (3.2× and 6.2× faster).
Two Triton runs with the same seed give bit-identical centroids (BF16 and FP16, 200k × 384); PyTorch
backend runs differ, as for its other paths. Tests: 394 passed and 88 skipped on gfx1200
(three new tests: tight-cone accuracy against FP32 for FP16/BF16 on both backends, the bias formula, the CuTe
refusal); 398 passed with graph replay; 293 passed with the GPU hidden.
*Hypotheses.* The extra 16-29% training time is the separate centering pass when rows are
encoded, decoding the codes for the statistics and the split path on the host (the device split
writer takes uncentered casts only); not profiled.
*Issues.* Not run on NVIDIA or with CuTe. The tight-cone gain was measured on synthetic
data. After the release, emeans-dify measured v0.2.10 on data from the generator of its low-contrast
test, where it had first seen the problem (also synthetic; d = 384, hybrid dedup recall against
exact dedup, one run per size). At 21.5k / 53.75k / 107.5k rows: BF16 default
0.864 / 0.658 / 0.519, centered BF16 0.928 / 0.875 / 0.842, native FP32 0.915 / 0.871 / 0.832, CPU
`NumpyEmeans` 0.933 / 0.878 / 0.829. Larger sizes were not measured. Automatic `Emeans` keeps the
uncentered BF16 default (no mean to fit without a sample), so callers opt in.

**v0.2.9 (2026-11-28, tag `e-means-rocm-v0.2.9`)**: small shapes, host side.
*Changes.* On the INT8/FP8 path, each chunk sorts its labels once, for the revival statistics
and the batch sums, instead of twice. The per-step Triton kernels launch through their cached
compiled kernel on ROCm with Triton 3.8.x (`EMEANS_ROCM_FAST_LAUNCH=0` turns it off).
*Results* (RX 9060 XT, 3-epoch warm fits, best of three rounds, v0.2.8 run in the same session):
INT8 1.13×, FP8 1.17×, BF16 1.13× and FP16 1.09× faster at 200k × 64; INT8 1.11× and FP8 1.08×
at 1M × 128; 0.99× to 1.02× otherwise, except FP32 at 200k × 64 (0.94×, noise; see Issues).
Inside a 200k-row fit, under a per-launch timer, a Triton launch costs 22-23 µs and a fast launch
16-17 µs: 3.4 ms (INT8) and 2.0 ms (BF16) less launch time per fit. Bit-identical to v0.2.8: final objectives of every Triton
format at the three bench shapes (3 + 3 rounds), every determinism-matrix hash (32
configurations) and the centroid hashes of BF16/INT8/FP8 at 200k × 64 and 1M × 128.
*Hypotheses.* The remaining gap to v0.2.5 at 200k × 64 (BF16 0.86×, INT8 0.78×, FP8 0.69×) is
per-step host work in cost-based revival: kernel launches and small PyTorch ops, measured as
counts and profiles, not removed one by one. The per-launch saving inside a fit (5.0 to 6.4 µs) is
larger than in a tight loop (1.7 µs); assumed causes: the kernels in a fit have up to 29
parameters (21 specialized) against the micro-benchmark kernel's 13 (10), and CPU caches are
colder. BF16's 1.13× at 200k × 64 is about twice its measured launch saving; part of it is
probably v0.2.8's noisy BF16 rounds at that shape (0.066, 0.038, 0.037 s). Most of the remaining host time is assumed to be
PyTorch op dispatch (op counts and a cProfile).
*Issues.* Fast launch is verified on Triton 3.8.x only; other versions fall back.
NVIDIA paths are not run on hardware; the fast path is off there. Small shapes remain
slower than v0.2.5. FP32 at 200k × 64 was noisy in both versions (0.047 to 0.094 s
and 0.044 to 0.186 s per round), so its 0.94× is not a measured regression. Tests: 391 passed
and 88 skipped on gfx1200 (395 with graph replay; 391 with every launch checked against
Triton's lookup; 293 with the GPU hidden).

**v0.2.8 (2026-11-27, tag `e-means-rocm-v0.2.8`)**: FP8 batch sums from label-sorted rows. A stock
`Fp8Quantizer` adds its E4M3 code units per centroid from label-sorted rows (no atomics, fixed
order on every run) instead of with the atomic byte kernel, which is kept for d > 4,096. FP8 trains 1.91× and
1.48× faster than v0.2.7 at 1M × 128 and 4M × 128 (1.04× at 200k × 64) and is now faster than BF16
there (1.24× and 1.21×). Results are unchanged bit for bit: final objectives of every Triton
format at the three bench shapes, FP8 centroid hashes on Cohere 300k × 768 (3 seeds, two batch
sizes), and every hash of the determinism matrix equal v0.2.7's. Tests: 388 passed and 88 skipped on gfx1200 (392 passed with
graph replay); one new FP8 test.

**v0.2.7 (2026-11-27, tag `e-means-rocm-v0.2.7`)**: INT8 batch sums are exact. A stock
`Int8Quantizer` sums its integer codes per centroid from label-sorted rows (|code| ≤ 128, so FP32
partial sums stay exact integers up to 131,072 rows per batch, whatever the addition order; the
atomic byte kernel, which gives the same bits, is kept for d > 4,096) and decodes each batch once as `sum · 2^-e + count · shift`; before, every row was decoded and the rows were added with
a float scatter-add, whose rounding depended on the order of the atomic additions. Other
encoded rows on the Triton backend (batches above 131,072 rows up to 2^24, other quantizers,
d ≤ 4,096) are added from label-sorted rows, without atomics, outside deterministic mode. Two
INT8 runs with the same seed now give bit-identical centroids without deterministic mode; INT8
results change in the last bits compared with v0.2.6 (final objective within 0.03% of v0.2.6's runs, which differ among
themselves by up to 0.02%). INT8 trains 2.51× and 1.58× faster than v0.2.6
at 1M × 128 and 4M × 128 (0.94× at 200k × 64); FP32, FP16, BF16 and FP8 results are
unchanged bit for bit on the default paths.
Determinism measured on the RX 9060 XT (see Known limitations): FP32, FP16, BF16, FP8 and now
INT8 Triton runs repeat bit for bit with revival on (v0.2.5: only FP16 and FP8). Tests: 387
passed and 88 skipped on gfx1200 (391 passed with graph replay); two new INT8 tests (the second also checks that both code-sum paths give the same bits).

**v0.2.6 (2026-11-26, tag `e-means-rocm-v0.2.6`)**: synced with upstream faiss `b14b3d69`
(2026-11-25). From upstream: cost-based cluster revival is the default (`unused_threshold=None`;
a number keeps mass-based revival, `0` turns revival off), so the same seed and data give
different centroids than v0.2.5; fractional epochs (`nepochs=1.6`), whose last pass also
reassigns the rows of clusters split during it, so the returned labels match the final centroids
(see Cluster revival in the [e-means README](https://github.com/ogaude/e-means-rocm/blob/main/contrib/e_means/README.md));
BF16 IVF training and a two-nearest IVF search. For ROCm: the new upstream PTX (revival statistics, the FP64 split
step) is plain Triton arithmetic, bit-equal to PyTorch on gfx1200; the 12 new kernels fit 64 KiB
of LDS on the four families; an NVIDIA "SM90" rule no longer matches CDNA; `NumpyEmeans` runs on
faiss-cpu 1.16.0, which lacks three C++ helpers upstream now calls (NumPy fallbacks). Speed on an
RX 9060 XT: BF16/FP16 train 1.3× to 1.9× faster than in v0.2.5 at 1M and 4M rows (0.88× and
0.95× as fast at 200k × 64); INT8 and FP8 train at 0.58× to 0.85× of BF16's speed, because
revival needs each row's second-nearest distance and decoded value. Right after the sync they
were 2.2× to 2.6× slower than in v0.2.5 at 1M × 128; fused revival statistics with in-kernel
decoding and two launch rules for the second-nearest output bring that to 1.2× there (1.2× to
1.6× across the three shapes; see Results). Tests: 385 passed and 88
skipped on gfx1200 (graph replay also passes); GitHub CI passes, including the ROCm-stack run.

**v0.2.5 (2026-11-23, tag `e-means-rocm-v0.2.5`)**: `supported()` and `memory_estimate()` answer
without PyTorch installed, for example on a CPU-only machine that only uses `NumpyEmeans`:
`supported` returns `None`, and `memory_estimate` returns 0 for the CPU and raises a
`RuntimeError` naming the missing torch for a GPU. Both take dtype names (`"bfloat16"`) and
device strings. `supported(..., explain=True)` returns `(backend, reason)`, for example
`(None, "torch is not installed")`. When torch has no GPU, asking about a GPU device raised
instead of answering: on a CPU-only torch build for every backend ("Torch not compiled with CUDA
enabled", torch 2.15 CPU), and on ROCm torch with the GPU hidden for an explicit `native` or
`triton` backend with BF16 ("No CUDA GPUs are available"). It now returns `None` with torch's
reason, and `memory_estimate` raises a `RuntimeError` saying torch sees no GPU. The wheel leaves out the README figures (734 KB to 160 KB),
and `pip install -e .` now stops with an error instead of installing a copy. No other change to
the e-means code. 291 tests passed eager, 295 with graph replay, 232 without a GPU, none failing;
against the package (eager), 288 passed and the 3 that check the faiss layout were skipped. The
capabilities tests also passed on a CPU-only torch 2.15 build.

**v0.2.4 (2026-11-23, tag `e-means-rocm-v0.2.4`)**: the fork installs as a package,
`pip install emeans-rocm`, imported as `emeans_rocm`. Before, using it meant replacing the
`faiss/contrib/e_means` folder inside an installed faiss-cpu, and a reinstall of faiss-cpu
through that symlink could delete files in the clone; the development setup still works that way. `pyproject.toml` builds the wheel straight
from `contrib/e_means`, so the source keeps faiss's layout; `tools/pkg_alias.py` runs the
unchanged tests against the installed package. No change to the e-means code. 285 tests passed
eager, 289 with graph replay, none failing; against the package (eager), 282 passed and the 3
that check the faiss layout were skipped, besides the usual hardware skips.

**v0.2.3 (2026-11-22, tag `e-means-rocm-v0.2.3`)**: `Emeans` refuses INT8/UINT8 rows on the GPU at
the first `train`, `accumulate` or `assign` call, naming `QuantizedEmeans`, instead of failing
inside the Triton launcher with a dtype-mismatch error. `QuantizedEmeans` and the CPU path are
unchanged. 285 tests passed eager, 289 with graph replay, none failing.

**v0.2.2 (2026-11-22, tag `e-means-rocm-v0.2.2`)**: checks a caller can run before training,
asked for by an integration that had to probe with a tiny training run. `supported(device,
dtype, ...)` names the backend training would use, or `None` when it would be refused, from
device facts and installed software (it matched real training in all 96 format × mode ×
backend cases on gfx1200 and the CPU). `memory_estimate(model, n, dtype, device)` bounds the GPU
memory of `train` (1.07× to 1.33× the measured peak on gfx1200, never below). `check_finite=True`
on `Emeans`/`QuantizedEmeans` raises on NaN or infinite input. New test that deterministic mode
gives bit-identical training runs. 284 tests passed eager, 288 with graph replay, none failing.

**v0.2.1 (2026-11-20, tag `e-means-rocm-v0.2.1`)**: fixes from an independent review. gfx950
(MI350) capped to fit 64 KiB of LDS (its BF16/FP16 128-row tile and two-stage split-K needed
96 KiB; to be tested on hardware); a GPU-free test of every launch configuration on all four
AMD families; sm90 compiles of the split and FP8-cast kernels; FP8 quantized-encode parity and
an opt-in exhaustive encode test; a wrong test skip condition fixed; `bench_train.py
--no-tables`; documentation matched to code and tests. 269 tests passed eager, 273 with graph
replay, none failing.

**v0.2 (2026-11-20, tag `e-means-rocm-v0.2`)**, all on RX 9000 (gfx1200):

| Item | Result |
|---|---|
| INT8/UINT8 on the four AMD families | runs on gfx1200, distances exact against a float64 reference; LDS fit compile-checked on the other three |
| FP8 (E4M3) on gfx120x and gfx950 | runs on gfx1200; encode identical to PyTorch for all FP32 values up to 448; `libdevice.ldexp` replaced by an exact power-of-two multiply |
| RDNA4 tuning | INT8 and FP8 tables; BF16/FP16 d ≤ 64 re-chosen for small batches; split-K capped at 512 rows |
| Tests | 253 passed eager, 257 with graph replay, none failing |
| Cloud session tooling | `tools/gpu_session/`, `tools/gemm_gate.py`, `tools/bench_train.py`, `tools/tune_split_k.py`, `tools/device_facts.py`, INT8/FP8 modes in `tools/tune_assign.py` |

**v0.1 (2026-11-19, tag `e-means-rocm-v0.1`)**: PTX inline assembly replaced by plain Triton,
device profile and backend selection, NVIDIA-only Triton features fenced off on AMD, eager
training by default on ROCm, native FP16/BF16 PyTorch fallback, vendor-aware tests, RDNA4
tuning table. Acceptance on gfx1200, as measured then:

| Criterion | Result |
|---|---|
| Default `Emeans(d, k).train(x)` uses Triton | met (`recipe["assignment_backend"] == "triton"`, BF16) |
| Final loss within noise of the PyTorch backend | met (BF16 objectives agree to about 1e-10 relative) |
| EMA update and split bit-equal to PyTorch | met (`torch_test_e_means_triton_numerics.py`) |
| Triton faster than PyTorch for BF16 | met (2.1× to 4.8× at the sizes measured then; 9.3× at 4M × 128 in v0.2) |
| NVIDIA behaviour unchanged | **partly**: selection checked with mocked devices, kernels compiled for sm90 and checked; no run on NVIDIA hardware |

## Repository layout

```
pyproject.toml        builds contrib/e_means as the package emeans-rocm (import name emeans_rocm)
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
`main` at commit `14392c952788ca1d6980361cf01d1c8736afc4db` (2026-11-18) and is synced to
v1.16.1, `44f29b1cbd60a48af764a37d2eacf3fbe3bd004f` (2026-12-04). Upstream code enters only through
unmodified import commits: `d6e4215` (the first snapshot of `contrib/e_means`, `benchs/e_means`
and the e-means tests), `7268fac` (the same paths at `b14b3d69`) and `c17cb7f` (at v1.16.1), each merged into `main`. So
`git diff c17cb7f -- contrib benchs tests` shows exactly what this fork changes in faiss's
files. Those paths mirror faiss, so changes to them apply to a faiss checkout at v1.16.1 (`git diff c17cb7f main -- contrib benchs tests > fork.patch`, then `git apply fork.patch`); `README.md`, `pyproject.toml`,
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
