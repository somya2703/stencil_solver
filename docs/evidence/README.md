# Evidence index

Text exports of Nsight Compute / Systems output behind the numbers in the README and `docs/CASE_STUDY.md`.
RTX 4050 Laptop GPU, CUDA 12.8, Nsight Compute 2025.1.1, 512^3 fp32. Binary `.ncu-rep` / `.nsys-rep` files are not tracked.

| File | Kernel | Backs |
|---|---|---|
| `8d-naive-details.txt` | naive | 95.56% DRAM throughput, 11.53 ms, 40 registers |
| `ncu-naive.txt` | naive | 1.59 GB DRAM read, 95.68% of peak (earlier capture) |
| `8d-tiled_y8z{12,16,20}-details.txt` | v1 tiled (640 threads) | v1 stall and DRAM figures per PENCIL_Z |
| `ncu-t4z8.txt`, `ncu-t8z16.txt`, `ncu-t8z24.txt`, `ncu-t16z24.txt` | v1 tiled | v1 DRAM read (1.88 GB at 8/16) and barrier stall (44.6%) |
| `ncu-v2-pz20.txt` | v2 tiled (256 threads) | v2 counters: 1.82 GB read, 0.880 B instructions, about 20% barrier stall, about 60% long-scoreboard. Re-captured 2026-12-14; the original capture was not saved |
| `nsys-run.txt` | v1 tiled | Nsight Systems run log |

Caveats:
- The program output printed above the metric block in the `ncu-*.txt` and `nsys-run.txt` files was timed while the profiler replayed
  kernel passes, and it uses the old wrong peak (96 GB/s). Only the Nsight metric blocks are citable; use the benchmark JSONs
  in `results/` for timings.
- Captures use unlocked GPU clocks (`--clock-control none`) and single launches, so expect run-to-run variation of a point or two.
