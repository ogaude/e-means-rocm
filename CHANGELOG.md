# Changelog

Releases of [emeans-rocm](https://github.com/ogaude/e-means-rocm), newest first. Entries from v0.2.9 on give what changed, the
measured results, hypotheses (unmeasured explanations) and known issues in separate parts; older entries are shorter. Numbers are
those measured for that release, unless the text names a later measurement; current results and limitations are in the [README](README.md).

Training speeds in v0.2.6 to v0.2.9 use one benchmark unless an entry says otherwise (`tools/bench_train.py`): warm `train()` runs of 3 epochs
on an RX 9060 XT, on random FP32 data converted to each format (INT8 and FP8 encoded before timing), at three shapes:
200k × 64 with 1,024 centroids, 1M × 128 with 4,096 and 4M × 128 with 16,384.

## v0.2.16 (2026-12-09)

Tag `e-means-rocm-v0.2.16`.

**Summary:** `EmeansBalanced` is no longer experimental on RX 9000 GPUs (tested on an RX 9060 XT); it stays experimental (untested, compile checks only) on the other AMD families. On RX 9000 it replays its training steps as CUDA graphs by default with the Triton backend: 0.27× to 0.99× of the eager training time on an RX 9060 XT, with bit-identical results. `memory_estimate` covers it.

*Changes.* `EmeansBalanced` has its own replay rule, `device_profile.balanced_graph_replay_supported`: on ROCm with `EMEANS_ROCM_GRAPH_REPLAY` unset, replay is on with the Triton backend on RDNA4 (gfx120x) and off otherwise.
`EMEANS_ROCM_GRAPH_REPLAY=1` still turns it on for every class and backend that supports it (`DistributedEmeansBalanced` refuses `cuda_graphs=True`); any other non-empty value now turns it off for balanced training too, and an empty value counts as unset. The rule is read once per run. `Emeans` and `QuantizedEmeans` on ROCm no longer capture revival's removal check as a CUDA graph unless `EMEANS_ROCM_GRAPH_REPLAY=1` (upstream code captured it whatever the replay setting, so they were not fully eager as documented). The "experimental" label of `EmeansBalanced` is dropped on RX 9000 in both READMEs and the class docstring. The other classes, the PyTorch backend, the other AMD families and NVIDIA are unchanged.
`memory_estimate` no longer raises for `EmeansBalanced` with replay and the Triton backend on RX 9000, with an unchanged formula; it still raises with replay on the PyTorch backend, on the other AMD families and on NVIDIA.

*Results* (RX 9060 XT, ROCm 10.1, torch 2.14 with Triton 3.8, synthetic data and Cohere embeddings). Time, 7 alternating rounds in fresh processes, default settings (25 passes), third fit of the process: with Triton, 0.27× to 0.99× of the eager time in 12 cases (FP32 converted to BF16 and FP16, 20k to 1M rows, d = 32 to 768, 64 to 4,096 clusters); the first fit of a process 0.57× to 0.99×.
Results equal bit for bit in all 15 cases (the 3 PyTorch-backend ones included); peak memory equal to within 1 MiB with Triton, reserved memory 10 to 104 MiB higher; with the PyTorch backend (eager by default) the peak was 336 MiB higher.
With torch 2.15 and Triton 3.9, the same 15 cases: 0.27× to 0.99× with Triton, results equal bit for bit, peak memory equal with Triton (480 MiB higher with the PyTorch backend).
Repeatability with the replay default, on both stacks, 8 passes: 10 runs in fresh processes in each of 12 cases (60k × 32, 200k × 128, 100k × 768 and 1M × 64 with 65,536-row batches; FP32, FP16 and BF16) gave one result each, equal to that of 2 eager runs (centroids, labels, bias and `obj`).
`memory_estimate` with the replay default: never below the measured peak in 256 runs (56 chosen and 200 random settings); the 163 runs that replayed were at 1.01× to 1.97×, and none peaked higher than the same setting measured without replay in v0.2.14.
With the allocator capped at the estimate times 1, 1.11, 1.25, 1.5 and 2, 59, 82, 89, 99 and 100 of 100 random settings trained (81, 94, 100, 100 and 100 without replay in v0.2.14); the only one that needed twice the estimate is 306,653 × 8 with 13,276 clusters (an 89 MiB estimate).
The removal check run eagerly against the graph (`Emeans` through `QuantizedEmeans`, Triton backend, 3 passes, 5 alternating rounds in fresh processes; 200k × 64 with 1,024 clusters, 1M × 128 with 4,096, 4M × 128 with 16,384; BF16, FP16, FP32, INT8 and FP8): results equal bit for bit in all 15 cases, time 0.95× to 1.04× (within the run-to-run range); only BF16 and FP32 had used the graph (8 to 14 replays a fit).
Tests on gfx1200 with faiss-cpu 1.16.1: 305 passed and 32 skipped, 307 and 30 with `EMEANS_ROCM_GRAPH_REPLAY=1`, 305 and 32 on Triton 3.9 with every fast launch checked, 205 and 132 with the GPU hidden; the balanced and `memory_estimate` tests with `EMEANS_ROCM_GRAPH_REPLAY=0`: 41 passed.

*Hypotheses.* Replay saves the launch overhead of each step, which matters less as each step's work grows (batch rows × d): the gain fell to 0.99× at 900k × 768 with 16,384-row batches, although it does not follow batch size alone. The graph pool holds memory that the eager loop would free and reuse, so reserved memory grows while the allocated peak does not; small estimates suffer most because the pool's segments do not shrink with them.

*Known issues and untested paths.* The "experimental" label is dropped for RX 9000 only: the other AMD families have compile checks only, `DistributedEmeansBalanced` is untested on AMD, and batches above 2^24 rows are not guaranteed to repeat. Only gfx1200 was measured; the other RX 9000 chips (gfx1201) are untested, for replay and for everything else. `memory_estimate` was measured with Triton 3.8 only. `memory_estimate` bounds allocated memory, not reserved: leave 50% above it with replay (99 of 100 capped settings), more for estimates of about 100 MiB.


## v0.2.15 (2026-12-08)

Tag `e-means-rocm-v0.2.15`.

**Summary:** balanced e-means repeats bit for bit without deterministic mode in every case tested on an RX 9060 XT (batches up to 2^24 rows; the other AMD families use the same code, untested), at 0.90× to 1.07× of v0.2.14's training time with default batch sizes and 0.37× to 0.52× above d = 4,096. On real text embeddings its loss and balance match those of the CPU class.

*Changes.* On the four AMD families, `EmeansBalanced` and `DistributedEmeansBalanced` (untested on AMD) add their batch sums from label-sorted rows with the Triton and PyTorch backends, at any d, for batches up to 2^24 rows. FP16 sums
used atomic additions with the Triton backend; the PyTorch backend, and the Triton one for BF16 below d = 128 and above 4,096, used `index_add_`, which also adds in no fixed order. Rows above 4,096 columns are summed in slices.
On ROCm, the distances of a batch above 2,048 rows are added in a fixed order too; they set `obj` and the size of the bias steps. For the same seed, results can differ from v0.2.14's; for FP32 and BF16 data at d = 128 to 4,096 with the Triton backend,
only through the order of the distances. The non-balanced classes and NVIDIA are unchanged. `memory_estimate` follows the new sums.
The compile tests cover every balanced kernel that AMD GPUs launch, on the four families: at most 32 KiB of shared memory for those added.

*Results* (RX 9060 XT, ROCm 10.1, torch 2.14 with Triton 3.8 and synthetic data unless stated). Repeatability: 10 runs in fresh processes in each of 32 cases (d = 64 to 9,000, batches of 512 to 65,536 rows, FP16 and BF16, Triton and PyTorch backends, rows whose size varies
by a factor of 10,000) gave one result each for centroids, labels, bias and `obj`. v0.2.14 gave 10 different results in 30 of them; BF16 at d = 128 and 768 with Triton repeated.

Training time against v0.2.14 (median of 7 alternating rounds): with default batch sizes (4 shapes, d = 32 to 768), Triton FP16 1.04× to 1.06×, Triton BF16 0.98× to 1.07×, PyTorch backend 0.90× to 1.06×;
with batches of 65,536 rows (1M × 64, 1,024 clusters), 0.67×, 0.59× and 0.88×; at d = 5,000 to 9,000, Triton 0.37× to 0.44× and PyTorch backend 0.45× to 0.52×. The first fit at d = 5,000 and 8,191 compiles for 1.7 to 2.7 s longer.

Real text embeddings, `EmeansBalanced` against `NumpyEmeansBalanced` with the same rows, seeds and default settings (bge-small-en-v1.5 embeddings of book passages, 18k × 384 with 180 clusters; Cohere embeddings of Wikipedia, 100k, 300k and 900k × 768 with 1,000, 1,000 and 4,000; 5 seeds each, 3 at 900k):
the loss on held-out rows is within 0.13% for every seed and 0.05% for the median, with FP32 (converted to BF16), FP16 and the PyTorch backend, and the largest cluster is 1.03 to 1.09 times the average (CPU class: 1.03 to 1.10). Five runs with one seed gave one result in all 12 GPU cases. About a fifth of the book passages overlap another one, so held-out rows there are not independent of the training rows.
Training takes 0.75 s to 3.3 s on the GPU (FP32 data, median) and 10 s to 520 s on a 10-thread CPU.
On the same data, plain `Emeans` with 3 passes has a 0.55% to 1.27% lower held-out loss than faiss's k-means with 25 iterations (nearest-centroid labels, medians; one k-means run at 900k), and 0.73% to 1.37% lower with its default 5 passes.

Old and new sums on the same data (10 seeds at each of 4 shapes, d = 32 to 768, before the change to the distances): the same labels, and centroids at most 1.2e-7 apart.

`memory_estimate` for `EmeansBalanced` was never below the measured peak in 232 new runs, 100 of them with settings drawn at random: median 1.14×, 1.01× to 1.89×.

Tests on gfx1200 with faiss-cpu 1.16.1: 299 passed and 32 skipped, 301 and 30 with graph replay, 299 and 32 on Triton 3.9 with every fast launch checked, 202 and 129 with the GPU hidden.

*Hypotheses.* None. The open question of v0.2.13 and v0.2.14, why balanced FP16 runs differ, is answered: in the traced runs the batch sums differed first, with equal rows, labels and counts.

*Issues.* Batches above 2^24 rows still use FP64 sums in no fixed order: repeatability is not guaranteed there, although 6 runs at 17.5M × 8 with a batch of 17M rows gave one result, with FP16 and with BF16 data. Balanced e-means stays experimental on AMD GPUs: one card; the other families are compile-checked only, and the real data are text embeddings only.

## v0.2.14 (2026-12-08)

Tag `e-means-rocm-v0.2.14`.

**Summary:** Fixes a crash of `EmeansBalanced` on RX 9000 GPUs at d = 129 to 256, and at d = 65 to 128 with up to 128 clusters; `memory_estimate` covers `EmeansBalanced`; results are unchanged in every configuration compared with v0.2.13.

*Fixed.* With the capacity cap on (the default), balanced training in v0.2.13 stopped with Triton's `OutOfResources` error
(67,584 or 133,120 bytes of shared memory needed, 65,536 available) at the sizes above, with every assignment backend. The cause is the
search that gives the rows evicted from over-full clusters a new cluster: its 128 × 128 tiles with two pipeline stages were chosen
upstream on an H100 and need more than the 64 KiB available on RX 9000. By compilation, RX 7000 (gfx1100) is over at the same sizes, gfx950 also at
d = 33 to 64 with up to 128 clusters and at d = 65 to 128 with any number, and gfx942 just fits. On AMD it now uses 64 × 64 tiles with one stage up to d = 256, which need
at most 32 KiB; NVIDIA settings are unchanged, and a test pins them. `cap_mode=None`, which turns the cap off, avoids the error in v0.2.13.

`memory_estimate` was also below the peak for `Emeans` with FP16 rows, `unused_threshold=0` and
`torch.use_deterministic_algorithms(True)` (0.88× in one run). It now counts the FP32 copy of the rows that PyTorch's batch sums make, there and
wherever 16-bit rows take those sums with revival off, so some of these estimates go up.

*Changes.* `memory_estimate` accepts `EmeansBalanced`, which v0.2.13 refused. Balanced training keeps a whole batch of rows and the
cap's arrays for the run, so it has its own formula. It raises a `ValueError` with graph replay (the default on NVIDIA, opt-in on ROCm;
pass `cuda_graphs=False`), and a `RuntimeError` without Triton, which balanced GPU training needs with every backend. For FP16 data, ask with the
`torch.use_deterministic_algorithms` setting you train with.

*Documentation.* Which rows get label -1 with a fractional `nepochs`, and the order of its passes. The `NumpyEmeans`
limitation at n == k now has the rates of faiss-cpu 1.16.1: the same as this port's in all seven cases with n ≥ k (100 seeds each).

*Results* (RX 9060 XT, ROCm 10.1, torch 2.14 with Triton 3.8 unless stated; synthetic data). The 21 settings that crashed in the memory sweeps now train.
Balanced BF16 training gives the same centroids and labels as v0.2.13, bit for bit, at five shapes where v0.2.13 runs (60k × 32 with 256
clusters; 200k × 64, 200k × 128 and 200k × 768 with 1,024; 200k × 128 with 8,192; 8 epochs). Its training time there is 0.98× to 1.05× of v0.2.13's
(medians of 5 alternating rounds, fresh processes, second fit), with overlapping ranges. The changed search alone, timed on 8,192 random BF16 rows, takes
0.065 ms instead of 0.244 ms at d = 128 with 1,024 clusters and 0.943 ms instead of 3.464 ms with 16,384; in a separate check it took 1.14× as long at
d = 32 with 64 clusters. The existing classes' 12 training hashes equal v0.2.13's on Triton 3.8 and 3.9.

`memory_estimate` for `EmeansBalanced` (graph replay off) was never below the measured peak in 260 runs, 200 of them with settings drawn at random and 4 with batches above
2^24 rows: 1.01× to 2.11×, median 1.18×. With PyTorch's allocator capped at the estimate, 81 of 100 random settings trained, 94 with 11% more and all 100 with 25%
more. In deterministic mode, FP16 was checked in four more runs (three balanced, one `Emeans`): 1.14× to 1.23×.

Tests on gfx1200 with faiss-cpu 1.16.1: 292 passed and 32 skipped, 294 and 30 with graph replay, 292 and 32 on Triton 3.9 with every fast launch
checked, and 199 and 125 with the GPU hidden. A new test compiles the changed search, with BF16 and FP16 rows, for four AMD targets (gfx942, gfx950, gfx1100, gfx1200) within their shared memory.

*Hypotheses.* None beyond those of v0.2.13: why balanced FP16 runs differ from run to run is still open.

*Issues.* Balanced e-means stays experimental on AMD GPUs: one card, synthetic data only. Of its kernels, only the changed search is compile-checked for the other AMD
families. With graph replay its memory is not bounded: the peak reached 2.6× of what the formula gives, in a 60,000 × 64 run on the PyTorch backend. The FP16 estimate for
deterministic mode rests on four runs (three balanced, one `Emeans`). NVIDIA has not been re-run on hardware.

## v0.2.13 (2026-12-07)

Tag `e-means-rocm-v0.2.13`.

**Summary:** Synced with upstream faiss v1.16.1: balanced e-means (experimental on AMD GPUs); the existing classes give the same results in every configuration compared, at the same Triton training speed from 1M rows (0.998× to 1.009× of v0.2.12's time) and 0.92× to 1.01× of its time at the smaller shapes.

*Changes.* From upstream (`44f29b1c`, 2026-12-04): balanced e-means (`EmeansBalanced`, `NumpyEmeansBalanced` and
their distributed versions), which keeps clusters close to equal in size with one learned bias per cluster, and updates
its centroids from FP64 means and masses for batches above 2^24 rows; `step_batch(rows)`, which trains on one batch you supply and returns
its labels, also on the existing classes; a reorganized training loop; a smaller test suite. Upstream's centroid-update
kernel no longer uses PTX assembly, so this fork's replacement is dropped for upstream's (the same operations in the same
order). For ROCm: every balanced kernel launch sets `enable_fp_fusion` explicitly, balanced training uses graph replay
only with `EMEANS_ROCM_GRAPH_REPLAY=1`, and `memory_estimate` raises a `ValueError` for `EmeansBalanced`, whose GPU memory
has not been measured. `NumpyEmeansBalanced` needs faiss-cpu 1.16.1 and says so on older versions; everything else still
runs on faiss-cpu 1.16.0. This fork's own training tests moved to separate files.

*Documentation.* The release history moved from the README to this file, and the README's Roadmap lists planned work only.

*Integrations.* The README now points to [emeans-core](https://github.com/ogaude/emeans-core) as the one integration path, in place of the
separate emeans-haystack and emeans-dify entries; the framework integrations on top of it are in progress. emeans-core 0.2.0's own tests with
this version installed: 277 passed and 55 skipped on the CPU in a clean environment (faiss-cpu 1.16.0). On the CPU emeans-core uses faiss's own
e-means, so that run shows only that installing this version next to it breaks nothing. On the RX 9060 XT 331 passed and 1 failed: a
comparison with recorded CPU results, which passes in the clean environment. The likely cause is that the development environment's faiss
uses this repository's e-means instead of the stock copy. The same test failed with the v0.2.12 package installed, but in that same
environment, so this does not show whether v0.2.12's CPU code fails it too.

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
replay, 287 and 32 on Triton 3.9 with every fast launch checked, and 190 and 129 with the GPU hidden (faiss-cpu 1.16.0). There are fewer tests than in v0.2.12 because upstream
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

## v0.2.12 (2026-12-07)

Tag `e-means-rocm-v0.2.12`.

**Summary:** `memory_estimate()` covers `CastQuantizer`, centered or not, and counts memory it missed (many centroids with captured labels, native backend, more than 4,096 dimensions, raw byte and FP8 rows, shuffle, `check_finite`, `max_points_per_centroid`); training unchanged.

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

## v0.2.11 (2026-12-01)

Tag `e-means-rocm-v0.2.11`.

**Summary:** Triton 3.9 (torch 2.15.0+rocm10.1.0) with fast launch; explicit FP fusion, so the default change Triton 3.9 announces for 3.10 should not change results; a clear error for k > n; results unchanged in Triton's default environment.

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
`triton_assignment.py`; that this caused the recompile is likely (the first run printed 2,453
compile-time warnings, the next 8) but not tested on its own. Triton 3.10 is untested, and
fast launch is off there. NVIDIA is not run.

## v0.2.10 (2026-12-01)

Tag `e-means-rocm-v0.2.10`.

**Summary:** Spherical training with a centered `CastQuantizer` for low-contrast (tight-cone) embeddings: 99.8% label agreement with FP32 (BF16 default: 82%) at 1.16× to 1.29× the BF16 default's time, 3.2× to 6.2× faster than FP32; default paths unchanged.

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

## v0.2.9 (2026-11-28)

Tag `e-means-rocm-v0.2.9`.

**Summary:** Small shapes: INT8/FP8 1.08× to 1.17× faster at 200k and 1M rows, BF16 1.13× at 200k (one label sort per chunk, fast kernel launch on ROCm), results unchanged.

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

The single label sort means 20% to 22% fewer kernel launches per fit: 4,069 to 3,253 for INT8, 3,737 to 2,921 for FP8.

## v0.2.8 (2026-11-27)

Tag `e-means-rocm-v0.2.8`.

**Summary:** FP8 training 1.48× to 1.91× faster at 1M to 4M rows (code-unit sums from label-sorted rows), results unchanged.

FP8 batch sums from label-sorted rows. A stock
`Fp8Quantizer` adds its E4M3 code units per centroid from label-sorted rows (no atomics, fixed
order on every run) instead of with the atomic byte kernel, which is kept for d > 4,096. FP8 trains 1.91× and
1.48× faster than v0.2.7 at 1M × 128 and 4M × 128 (1.04× at 200k × 64) and is now faster than BF16
there (1.24× and 1.21×). Results are unchanged bit for bit: final objectives of every Triton
format at the three bench shapes, FP8 centroid hashes on Cohere 300k × 768 (3 seeds, two batch
sizes), and every hash of the determinism matrix equal v0.2.7's. Tests: 388 passed and 88 skipped on gfx1200 (392 passed with
graph replay); one new FP8 test.

Against v0.2.5, FP8 trains 1.56× and 1.20× faster at 1M × 128 and 4M × 128, and runs at 0.63× at 200k × 64. The atomic byte kernel took half of an FP8 fit's GPU
time at 1M × 128.

*Small shapes.* At 200k × 64 every format stayed slower than v0.2.5 (BF16 0.74×, INT8 0.65×,
FP8 0.63×) although its GPU kernel time is the same or lower: cost-based revival launches about
twice as many small kernels (3,700 to 4,100 per 3-epoch fit against 1,600 to 2,000), and at that
size the GPU waits on the host. (BF16 at 200k × 64 was noisy from round to round: 0.038 to 0.070 s
in v0.2.8's run, 0.036 s in v0.2.7's; its code did not change.) With revival off (`unused_threshold=0`) all three trained
at v0.2.5's speed (25 to 26 ms against 25 to 28 ms for a 3-epoch fit).

## v0.2.7 (2026-11-27)

Tag `e-means-rocm-v0.2.7`.

**Summary:** INT8 training repeats bit for bit and is 1.58× to 2.51× faster at 1M to 4M rows (exact integer code sums from label-sorted rows); determinism measured on AMD.

INT8 batch sums are exact. A stock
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
Determinism measured on the RX 9060 XT (see [Known limitations](README.md#known-limitations)): FP32, FP16, BF16, FP8 and now
INT8 Triton runs repeat bit for bit with revival on (v0.2.5: only FP16 and FP8). Tests: 387
passed and 88 skipped on gfx1200 (391 passed with graph replay); two new INT8 tests (the second also checks that both code-sum paths give the same bits).

Against v0.2.5, INT8 trains 2.13× and 1.27× faster at 1M × 128 and 4M × 128 (same-day runs of each version); at 200k × 64 it runs at 0.65× of v0.2.5, where
BF16 is at 0.79× (v0.2.7 runs).

## v0.2.6 (2026-11-26)

Tag `e-means-rocm-v0.2.6`.

**Summary:** Synced with upstream faiss `b14b3d69` (cost-based revival by default, fractional epochs, BF16 IVF training and two-nearest IVF search); ROCm work for the new code; INT8/FP8 revival speed; CPU path on faiss-cpu 1.16.0.

Synced with upstream faiss `b14b3d69`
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
1.6× across the three shapes; see below). Tests: 385 passed and 88
skipped on gfx1200 (graph replay also passes); GitHub CI passes, including the ROCm-stack run.

*Speed against v0.2.5* (v0.2.6's run of 2026-11-26 against v0.2.5's tables from 2026-11-20; a run of v0.2.5 on 2026-11-26 reproduced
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

## v0.2.5 (2026-11-23)

Tag `e-means-rocm-v0.2.5`.

**Summary:** `supported()` and `memory_estimate()` answer without torch installed; `supported(..., explain=True)` gives the reason; a smaller wheel.

`supported()` and `memory_estimate()` answer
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

## v0.2.4 (2026-11-23)

Tag `e-means-rocm-v0.2.4`.

**Summary:** Installable package `emeans-rocm` (import name `emeans_rocm`) on PyPI; users no longer need the symlink into faiss-cpu (development still uses it).

The fork installs as a package,
`pip install emeans-rocm`, imported as `emeans_rocm`. Before, using it meant replacing the
`faiss/contrib/e_means` folder inside an installed faiss-cpu, and a reinstall of faiss-cpu
through that symlink could delete files in the clone; the development setup still works that way. `pyproject.toml` builds the wheel straight
from `contrib/e_means`, so the source keeps faiss's layout; `tools/pkg_alias.py` runs the
unchanged tests against the installed package. No change to the e-means code. 285 tests passed
eager, 289 with graph replay, none failing; against the package (eager), 282 passed and the 3
that check the faiss layout were skipped, besides the usual hardware skips.

## v0.2.3 (2026-11-22)

Tag `e-means-rocm-v0.2.3`.

**Summary:** `Emeans` refuses INT8/UINT8 rows on the GPU with an error naming `QuantizedEmeans`.

`Emeans` refuses INT8/UINT8 rows on the GPU at
the first `train`, `accumulate` or `assign` call, naming `QuantizedEmeans`, instead of failing
inside the Triton launcher with a dtype-mismatch error. `QuantizedEmeans` and the CPU path are
unchanged. 285 tests passed eager, 289 with graph replay, none failing.

## v0.2.2 (2026-11-22)

Tag `e-means-rocm-v0.2.2`.

**Summary:** Pre-flight checks: `supported()`, `memory_estimate()`, `check_finite=True`.

Checks a caller can run before training,
asked for by an integration that had to probe with a tiny training run. `supported(device,
dtype, ...)` names the backend training would use, or `None` when it would be refused, from
device facts and installed software (it matched real training in all 96 format × mode ×
backend cases on gfx1200 and the CPU). `memory_estimate(model, n, dtype, device)` bounds the GPU
memory of `train` (1.07× to 1.33× the measured peak on gfx1200, never below). `check_finite=True`
on `Emeans`/`QuantizedEmeans` raises on NaN or infinite input. New test that deterministic mode
gives bit-identical training runs. 284 tests passed eager, 288 with graph replay, none failing.

## v0.2.1 (2026-11-20)

Tag `e-means-rocm-v0.2.1`.

**Summary:** Fixes from an independent review.

gfx950
(MI350) capped to fit 64 KiB of LDS (its BF16/FP16 128-row tile and two-stage split-K needed
96 KiB; to be tested on hardware); a GPU-free test of every launch configuration on all four
AMD families; sm90 compiles of the split and FP8-cast kernels; FP8 quantized-encode parity and
an opt-in exhaustive encode test; a wrong test skip condition fixed; `bench_train.py
--no-tables`; documentation matched to code and tests. 269 tests passed eager, 273 with graph
replay, none failing.

## v0.2 (2026-11-20)

Tag `e-means-rocm-v0.2`.

**Summary:** INT8 on all four families; native FP8 on gfx120x and gfx950; RDNA4 tuning for both, small-batch settings and the split-K choice; the cloud session tooling.

All on RX 9000 (gfx1200):

| Item | Result |
|---|---|
| INT8/UINT8 on the four AMD families | runs on gfx1200, distances exact against a float64 reference; LDS fit compile-checked on the other three |
| FP8 (E4M3) on gfx120x and gfx950 | runs on gfx1200; encode identical to PyTorch for all FP32 values up to 448; `libdevice.ldexp` replaced by an exact power-of-two multiply |
| RDNA4 tuning | INT8 and FP8 tables; BF16/FP16 d ≤ 64 re-chosen for small batches; split-K capped at 512 rows |
| Tests | 253 passed eager, 257 with graph replay, none failing |
| Cloud session tooling | `tools/gpu_session/`, `tools/gemm_gate.py`, `tools/bench_train.py`, `tools/tune_split_k.py`, `tools/device_facts.py`, INT8/FP8 modes in `tools/tune_assign.py` |

## v0.1 (2026-11-19)

Tag `e-means-rocm-v0.1`.

**Summary:** Triton as the default AMD path for FP32, FP16 and BF16; validated and tuned on RDNA4.

PTX inline assembly replaced by plain Triton,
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
