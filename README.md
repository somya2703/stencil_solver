# stencil-solver

[![CI](https://github.com/somya2703/stencil_solver/actions/workflows/ci.yml/badge.svg)](https://github.com/somya2703/stencil_solver/actions/workflows/ci.yml)

A GPU-accelerated 3D finite-difference stencil solver demonstrating
Nsight-driven optimisation for seismic and heat-diffusion workloads.

Implements the acoustic wave equation and heat diffusion over a 3D grid
using 8th-order finite differences, progressing from a naive global-memory
kernel through shared-memory tiling. A multi-GPU domain-decomposed path
is implemented but has not been run or validated (see `docs/CASE_STUDY.md` section 7).

This is the exact computational pattern underlying seismic RTM/FWI,
reservoir simulation, and power-grid transient solvers.

## TL;DR

**What this is.** A GPU program that simulates a wave (or heat) spreading through a 3D block
of space. I built it to test a famous GPU speed-up trick, *shared-memory tiling*, and measure
whether it really helps.

**What I found.** On my laptop GPU it does not. The simple version already uses about 96% of
the memory bandwidth, so there is almost nothing left to win. My first tiled version was
28% slower than the simple one; after a redesign it is about 12.5% slower (0.875x). Every claim is
backed by hardware counters, and the 15 predictions I got wrong are listed next to the 24 I
got right.
Measured over 10 back-to-back naive/tiled pairs in one session at 512³: tiled runs at **0.875×** of naive (sd 0.001, 95% CI 0.874–0.876; naive 11.49 ms, tiled 13.13 ms).

![A pulse spreading through the middle slice of the 3D grid and reflecting off the walls](docs/media/wave_slice.gif)

*The simulation itself: a pressure pulse starts in the centre, spreads outward, bounces off the
fixed walls and refocuses in the corners. Made on the GPU with `stencil_slice` and `scripts/make_slice_gif.py`; `scripts/reference_slice.py` (NumPy) writes the same files if you have no GPU.*

![Tiled speed relative to naive, by grid size](docs/plots/tiled_vs_naive_by_grid.png)

Three things to take away:

1. **Naive was already near the limit.** It sits about 4.5% above the memory-bandwidth floor,
   so "reduce memory traffic" had little to give.
   ![Time per step vs the DRAM floor](docs/plots/kernel_time_vs_floor.png)
2. **Tiling added waiting, not speed.** Threads spent up to half their time stalled at
   synchronisation barriers; the v2 redesign cut that to about 20% and recovered half the gap.
   ![Where warps wait](docs/plots/stall_breakdown.png)
3. **The method matters more than the number.** Predictions were written down before each run,
   and the ones that failed are kept in the record.
   ![Prediction ledger](docs/plots/prediction_ledger.png)

Where to go next: [docs/CASE_STUDY.md](docs/CASE_STUDY.md) (the evidence),
[BUILD_AND_RUN.md](BUILD_AND_RUN.md) (run it yourself), [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
(the benchmark table).

```bash
# Re-create the animation and charts (no GPU needed)
python3 scripts/reference_slice.py --out results/wave
python3 scripts/make_slice_gif.py --prefix results/wave --out docs/media/wave_slice.gif
python3 scripts/make_story_plots.py --outdir docs/plots
```

---

## Key findings (RTX 4050 Laptop GPU, Ada SM 8.9, CUDA 12.8)

The expected result for this project was "shared-memory tiling beats the naive kernel."
The first tiled kernel (v1) was 0.72x of naive on this GPU, and the investigation explains why.
A redesign aimed at the diagnosed cause (v2, 32 x 8 blocks where every thread owns an output
column) closes about half the gap but still does not beat naive at 512^3.

| | Naive | Tiled v2 (TILE_Y=8, PENCIL_Z=20) |
|---|---|---|
| Time per step, 512^3 | about 11.5 ms | about 13.1 ms (0.87x of naive; v1 was 16.0 ms, 0.72x) |
| Effective bandwidth (compulsory traffic / time) | about 178 GB/s | about 156 GB/s |
| DRAM read per step | 1.59 GB | 1.82 GB for v2 (v1: 1.98 GB) |

- **Naive is already at the DRAM limit.** Nsight Compute reports about 96% of peak DRAM
  throughput, and its time is about 4.5% above the floor at theoretical peak (about 2% at
  the measured read and write rates). Reducing
  redundant reads cannot help much when L2 already absorbs them.
- **The peak is independently checked.** A standalone read-only kernel reaches about
  188 GB/s (98% of the derived 192 GB/s peak).
- **(v1) Tiling moves more DRAM bytes, not fewer**, and spends 33-51% of warp cycles at
  barriers (naive: 0%). Occupancy explains only part of the slowdown.
- **Two kernel edits to v1 were tried and did not help:** replacing a redundant `p_cur`
  reload was neutral, and prefetching `p_prev`/`vel2` before the barrier was about
  5% slower. The two v1 performance steps in the PENCIL_Z sweep were never explained (they are
  absent in v2).
- **v2 kernel (commit 1e178db):** dropping the halo-only threads (256 threads, none idle)
  cut the 512^3 time from 16.0 to 13.7 ms in five alternating pairs, and PENCIL_Z=20 gives
  13.1 ms. The two PENCIL_Z steps seen in v1 disappeared. At 192^3 tiled matches naive
  (1.02x, single run); from 320^3 up naive wins again (0.86-0.88x). That the gain comes from
  removing idle warps is inferred; the one v2 counter capture is consistent with it
  (barrier stalls 47% to 20%, warp instructions 1.26 B to 0.88 B; see CASE_STUDY section 3.8).
- **Limits:** one GPU only (the tiled design targeted A100-class parts and has not
  been run on one); the multi-GPU path was never run.

Details, evidence tags (verified / derived / inferred / unverified) and the full
prediction ledger, including the predictions that failed, are in
[docs/CASE_STUDY.md](docs/CASE_STUDY.md).

**What CI covers.** GitHub Actions runs the format check and the CPU-fallback build
with its 70 unit tests. GPU tests, benchmarks and profiling run locally (no GPU runner);
clang-tidy and coverage jobs are disabled until their findings are triaged.

**Open items / next steps**

- Run the same benchmarks on a datacenter-class GPU (A100 or L4). Whether the
  tiled kernel wins there is untested; the design targeted that class.
- Explain the two v1 PENCIL_Z steps (16 to 20 and 28 to 32). They are absent in the v2
  kernel, so they look tied to the v1 block layout (inferred, not proven). For v1, clocks,
  occupancy, instruction count, DRAM bytes, spills, instruction cache and one prefetch
  edit were excluded.
- Explain intermittent DRAM-clock dips in single-launch Nsight runs: they are real
  memory-clock states (7001 vs 8001 MHz); a separate pre-warm did not remove them
  (see `docs/CASE_STUDY.md` section 3.7).

---

## What's in this repo

| Component | Description |
|-----------|-------------|
| `stencil_naive` | Baseline global-memory kernel — Nsight "before" target |
| `stencil_tiled` | Shared-memory tiled kernel — Nsight "after" target |
| `stencil_multigpu` | MPI + NCCL domain-decomposed solver (implemented, **not validated**) |
| `stencil_slice` | Writes the middle slice of the field every N steps, for animations |
| `bench_naive/tiled/scaling` | Benchmark executables with JSON output |
| `bench_stream` | Standalone STREAM-style DRAM bandwidth test (independent check of the ~192 GB/s peak) |
| `scripts/profile_nsight.sh` | Nsight Compute + Systems wrapper with compare mode |
| `scripts/repeat_bench.py` | Repeats naive-vs-tiled N times; mean, sd and 95% CI |
| `scripts/make_story_plots.py` | The four README charts, regenerated from the measured numbers |
| `scripts/reference_slice.py`, `scripts/make_slice_gif.py` | NumPy reference and GIF maker for the animation |
| `scripts/plot_results.py` | Roofline, throughput, speedup, scaling charts |
| `docs/BENCHMARKS.md` | Naive-vs-tiled benchmark table and plots (RTX 4050 Laptop) |
| `docs/CASE_STUDY.md` | Counter-backed investigation of why tiling loses on this GPU |
| `BUILD_AND_RUN.md` | Step-by-step build/run guide with measured output for every command |
| `docs/nsight_workflow.md` | Step-by-step Nsight profiling guide |

---

## Quick start

### With Docker (recommended)

```bash
# Build the dev image
docker build -f infra/docker/Dockerfile.dev -t stencil-solver:dev .

# Interactive shell with GPU access
docker run --gpus all --rm -it -v $(pwd):/workspace stencil-solver:dev

# Inside the container — build and test
cmake -B build -S . -DSTENCIL_BUILD_TESTS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure --label-regex unit
```

### Local build (requires CUDA ≥ 12.0, CMake ≥ 3.24)

```bash
cmake -B build -S . \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTENCIL_BUILD_TESTS=ON \
    -DSTENCIL_BUILD_BENCHMARKS=ON

cmake --build build --parallel $(nproc)
ctest --test-dir build --output-on-failure --label-regex unit
```

### CPU-only mode (no GPU required)

```bash
cmake -B build -S . \
    -DSTENCIL_CPU_FALLBACK=ON \
    -DSTENCIL_BUILD_TESTS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

---

## The optimisation story

The core of this project is a Nsight-driven before/after comparison
of two kernel implementations of the same stencil:

```
∂²p/∂t² = v²(x) · (∂²p/∂x² + ∂²p/∂y² + ∂²p/∂z²)
```

Discretised as: `p_next = 2·p_cur - p_prev + dt²·v²·∇²p_cur`

### Naive kernel (`src/kernels/stencil_naive.cu`)

Every thread reads all `6R+1 = 25` stencil neighbours directly from
global memory. Adjacent threads in X load overlapping ranges —
each interior point is loaded ~8 times across a warp in the Y/Z directions.

```
Measured Nsight Compute (512³, fp32, RTX 4050 Laptop GPU -- this repo's
actual reference hardware; see docs/CASE_STUDY.md section 3 for the full
counter-backed methodology):
  DRAM reads:          ~1.59 GB/step
  DRAM throughput:     ~95.7% of peak (~192 GB/s, ncu --clock-control none)
  Time per step:       ~11.46 ms
```

The ~14.7 GB/step figure quoted in earlier drafts of this README was a
theoretical worst-case estimate (zero L2 reuse assumed) and was never
measured on any GPU. On this card the L2 cache absorbs most of the
redundant neighbour reads, so actual DRAM traffic is far lower -- naive
is already within ~4.5% of this GPU's practical DRAM-bandwidth floor.
DRAM byte counts like this depend on the GPU's cache behaviour and
won't necessarily transfer to other hardware (e.g. an A100's larger L2).

### Tiled kernel (`src/kernels/stencil_tiled.cu`)

XY plane loaded once into shared memory per tile. Z direction served
from a per-thread register pencil. The design intent is a single global
memory load per cell; measured DRAM reads are higher (see below).

```
Block:   TILE_X × TILE_Y = 32 × 8 = 256 threads (v2; v1 used 40 × 16 = 640)
SMEM:    40 × 16 × 4 B = 2,560 B per block
Pencil:  PENCIL_Z + 2R live values in the sliding window (v1 numbers
         below: PENCIL_Z=12, 48 registers per thread; the v2 default is
         PENCIL_Z=20 with 61 registers) -- see docs/CASE_STUDY.md 3.2, 3.8

Measured Nsight Compute, v1 kernel (before commit 1e178db) (512³, fp32, RTX 4050 Laptop GPU, TILE_Y=8,
PENCIL_Z=12 -- the v1 default; see docs/CASE_STUDY.md 3.2):
  DRAM reads:          ~1.98 GB/step  (MORE than naive's ~1.59 GB, not
                       less -- see the note below)
  L1 hit rate:         ~28.8%
  DRAM throughput:     ~86-89% of peak (the percentage is normalised to the
                       DRAM clock during the launch, which varies; see
                       docs/CASE_STUDY.md 3.7)
  Time per step:       ~16.0 ms  (0.72× of naive -- tiled is SLOWER on
                       this GPU, confirmed across every TILE_Y/PENCIL_Z
                       configuration tested for v1; v2 reaches 0.87x, see 3.8)
```

### Roofline position

```
Arithmetic intensity = 56 FLOP / 16 bytes = 3.5 FLOP/byte (R=4, fp32, compulsory traffic)
```

(Bytes are the compulsory traffic per point, 4 x 4 B; the earlier
no-reuse figure, 112 B, is kept as `model_bandwidth_gbs`. See
BUILD_AND_RUN.md section 6C.)

At AI = 3.5 FLOP/byte the kernel is deep in the memory-bound regime on
any GPU. The tiled kernel was designed for datacenter-class hardware (A100) on
the assumption that it would win by reducing effective DRAM traffic;
that assumption has not been tested on such a GPU. **On this repo's
reference hardware (RTX 4050 Laptop, Ada Lovelace) it does not hold**: tiled reads *more*
DRAM than naive at every configuration tested, and naive is already
near this GPU's practical DRAM-bandwidth ceiling. The measured
slowdown comes with high barrier-stall fractions (33-51% of warp cycles,
naive: 0%) and 1.6-2.4x the warp instructions; attributing it to halo-only warps was inferred for v1, and the v2 redesign that removed
them recovered about half the gap (barrier stalls 47% to 20%), which supports but does
not prove it. See
`docs/CASE_STUDY.md` for the full counter-backed investigation,
including which candidate explanations hold up and which don't.

---

## Profiling

```bash
# Nsight Compute — naive vs tiled comparison (recommended first step)
./scripts/profile_nsight.sh compare ./build/bin/stencil_tiled \
    --nx 512 --ny 512 --nz 512 --steps 1

# Nsight Compute — single kernel, full metric set
./scripts/profile_nsight.sh compute ./build/bin/stencil_naive \
    --nx 512 --steps 1

# Nsight Systems — end-to-end timeline with NVTX annotations
./scripts/profile_nsight.sh systems ./build/bin/stencil_tiled \
    --nx 512 --steps 50 --warmup 10
```

See [docs/nsight_workflow.md](docs/nsight_workflow.md) for the full
step-by-step guide and interpretation notes.

---

## Benchmarks

```bash
# Single-GPU: naive vs tiled across grid sizes
./build/bin/bench/bench_tiled --steps 200 --warmup 20 \
    --output results/bench_tiled.json

# Generate report and plots (peak values are this card's, not the A100
# defaults; see docs/CASE_STUDY.md section 2)
python3 scripts/plot_results.py \
    --naive  results/bench_tiled_naive.json \
    --tiled  results/bench_tiled.json \
    --peak-bw 192 --peak-flops 12 \
    --outdir docs/plots \
    --report docs/BENCHMARKS.md
```

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the latest results.

---

## Multi-GPU scaling

> **Status: implemented, not run or validated.** The only hardware used for this repo is one
> laptop GPU, so this path has never executed on 2 or more GPUs and no scaling results exist.
> The commands below are untested.

```bash
# Build with MPI + NCCL
cmake -B build-mpi -S . \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTENCIL_ENABLE_MPI=ON \
    -DSTENCIL_ENABLE_NCCL=ON
cmake --build build-mpi --parallel

# Weak + strong scaling curves (untested: needs 2+ GPUs)
./scripts/run_scaling.sh --type both --max-gpus 4 --outdir results

# Merge per-GPU JSONs and plot
python3 scripts/merge_scaling.py --indir results \
    --output results/scaling_combined.json
python3 scripts/plot_results.py \
    --scaling results/scaling_combined.json \
    --outdir docs/plots --report docs/BENCHMARKS.md
```

**Decomposition**: Z-slab domain decomposition. Each rank owns
`NZ/nranks` interior Z-planes plus `STENCIL_RADIUS` halo planes on
each face. Halo exchange uses NCCL (GPU-direct, single-node) or
MPI_Sendrecv (multi-node, host-staged or CUDA-aware).

---

## Build options

| Option | Default | Description |
|--------|---------|-------------|
| `STENCIL_BUILD_TESTS` | `ON` | Unit + integration tests |
| `STENCIL_BUILD_BENCHMARKS` | `ON` | Benchmark executables |
| `STENCIL_ENABLE_MPI` | `OFF` | MPI multi-node path |
| `STENCIL_ENABLE_NCCL` | `OFF` | NCCL GPU-direct halo exchange |
| `STENCIL_ENABLE_NVTX` | `ON` | NVTX range markers for Nsight |
| `STENCIL_CPU_FALLBACK` | `OFF` | OpenMP fallback (no GPU needed) |
| `STENCIL_FP64` | `OFF` | Double precision (default: fp32) |
| `STENCIL_TILE_Y` | `8` | Tiled kernel block height (block is 32 × TILE_Y) |
| `STENCIL_PENCIL_Z` | `20` | Tiled kernel register Z-pencil depth |
| `STENCIL_ENABLE_COVERAGE` | `OFF` | gcov/lcov coverage |
| `CMAKE_CUDA_ARCHITECTURES` | `70;75;80;86;90` | Target SM arches. For a single local GPU, `-DCMAKE_CUDA_ARCHITECTURES=native` (CMake ≥ 3.24) builds only for it and is much faster |

---

## CI

`.github/workflows/ci.yml` runs on every push and PR:
1. `clang-format` check
2. CPU-fallback build (no GPU required)
3. Unit tests via CTest (`--label-regex unit`)

Switched off for now (`if: false` in `ci.yml`): GPU integration tests (no self-hosted GPU
runner is registered), the Codecov coverage upload, and `clang-tidy`. GPU tests,
benchmarks and profiling are run locally.

`benchmark.yml` (manual, or on `v*` tags) and `release.yml` (on version tags) also need a
`[self-hosted, gpu, cuda]` runner, so they will not run until one is registered.

---

## Project structure

```
stencil-solver/
├── src/
│   ├── kernels/         naive.cu, tiled.cu, multi_gpu.cu
│   ├── solver/          solver_base, wave_prop, heat_diffusion
│   ├── comm/            nccl_exchange, mpi_halo
│   ├── utils/           grid, timer, io
│   └── main_{naive,tiled,multigpu,slice}.cpp
├── include/stencil/     types, config, grid, timer, kernels, solver, comm, io
├── tests/
│   ├── unit/            test_fd_coeffs, test_grid, test_timer, test_io, test_solver*
│   ├── integration/     test_wave_3d, test_heat_3d, test_kernel_correctness
│   └── perf/            bench_naive, bench_tiled, bench_scaling, bench_stream

├── docs/                BENCHMARKS.md, CASE_STUDY.md, nsight_workflow.md,
│                        PERFORMANCE_ANALYSIS.md (superseded)
├── scripts/             profile_nsight.sh, run_scaling.sh, plot_results.py,
│                        merge_scaling.py, summarize_results.py, format.sh, repeat_bench.py,
│                        make_story_plots.py, reference_slice.py, make_slice_gif.py
├── infra/docker/        Dockerfile.dev, Dockerfile.ci, docker-compose.yml
├── cmake/               FindNCCL.cmake, CUDAArchUtils.cmake
└── .github/workflows/   ci.yml, benchmark.yml, release.yml
```
