# Step 15 — Performance benchmark results

Measured 2026-12-07 on the project host. This file records the reproducible
benchmark suite, the pre-optimization baseline, the Step 15 changes, and the
post-change comparison against the authoritative NumPy 2.5.5 oracle.

## Environment

| Item | Value |
|---|---|
| CPU | 13th Gen Intel Core i3-1315U (6 cores / 8 threads, 2 P + 4 E) |
| Caches | L1d 224 KiB total, L2 4.5 MiB, L3 10 MiB |
| RAM | 7.5 GiB |
| OS | Linux 6.8.0-149-generic, x86_64 |
| Mojo | 1.2.0 (`2016d0cd`) |
| Oracle | CPython 3.14.0, NumPy 2.5.5 |
| BLAS in oracle | OpenBLAS 0.3.34.237.2, DYNAMIC_ARCH, Haswell, MAX_THREADS=64 |
| Build | `mojo build -O3 -I src -I benchmarks benchmarks/<name>.mojo -o build/<name>` |

`-O3` is Mojo's default and is passed explicitly for clarity. Both suites run
pinned to one CPU (`taskset -c 2`); the oracle is additionally run with
`OPENBLAS_NUM_THREADS=1` because the v1 Mojo matmul is single-threaded and
pure-Mojo (no BLAS).

## Reproduce

```bash
cd Mojito
./benchmarks/run_benchmarks.sh          # build + run everything
./benchmarks/run_benchmarks.sh --no-build
```

Each binary prints `RESULT|<name>|<min_ns>|<median_ns>|<checksum>` lines; the
script joins them with the oracle output and emits a Markdown table.

## Methodology

* **What is timed:** one full public call — allocation, kernel, and result
  release — mirroring how a NumPy call is timed. The checksum is returned after
  the result is destroyed.
* **Clock:** `time.perf_counter_ns` on the Python side and
  `std.time.perf_counter_ns` in Mojo.
* **Samples:** 5 warmup calls; 51 samples for N < 100k, 31 for N ≤ 1M, 21 for
  larger workloads. The harness reports the minimum and the median; the
  comparison table uses minimum-of-samples (least noise-contaminated) and the
  script checks that both sides returned the same checksum.
* **Noise:** the host is shared (desktop browser/editor), so absolute times
  vary by roughly ±20–30 % between runs. Ratios below come from one back-to-back
  run of both suites; the before/after table uses the recorded baseline and a
  final run under the same pinning. Every Mojo checksum matched NumPy's.

## Final comparison (minimum of samples)

| workload | NumPy min | Mojo min | Mojo/NumPy | checksum |
|---|---:|---:|---:|:--:|
| elementwise.add.f64.1000 | 763 ns | 1.5 µs | 1.96× | same |
| elementwise.mul.f64.1000 | 777 ns | 1.6 µs | 2.10× | same |
| elementwise.sqrt.f64.1000 | 1.3 µs | 1.9 µs | 1.45× | same |
| elementwise.exp.f64.1000 | 3.8 µs | 5.7 µs | 1.48× | same |
| elementwise.add.f32.1000 | 649 ns | 1.8 µs | 2.73× | same |
| elementwise.mul.f32.1000 | 644 ns | 1.7 µs | 2.71× | same |
| elementwise.sqrt.f32.1000 | 717 ns | 1.7 µs | 2.30× | same |
| elementwise.exp.f32.1000 | 1.4 µs | 4.4 µs | 3.22× | same |
| elementwise.add.f64.100000 | 49.5 µs | 43.2 µs | 0.87× | same |
| elementwise.mul.f64.100000 | 49.7 µs | 43.5 µs | 0.87× | same |
| elementwise.sqrt.f64.100000 | 80.7 µs | 80.6 µs | 1.00× | same |
| elementwise.exp.f64.100000 | 318.1 µs | 495.6 µs | 1.56× | same |
| elementwise.add.f32.100000 | 16.2 µs | 19.9 µs | 1.23× | same |
| elementwise.mul.f32.100000 | 16.3 µs | 18.7 µs | 1.15× | same |
| elementwise.sqrt.f32.100000 | 20.5 µs | 20.9 µs | 1.02× | same |
| elementwise.exp.f32.100000 | 75.0 µs | 356.5 µs | 4.75× | same |
| elementwise.add.f64.1000000 | 1.25 ms | 1.17 ms | 0.94× | same |
| elementwise.mul.f64.1000000 | 1.19 ms | 1.11 ms | 0.93× | same |
| elementwise.sqrt.f64.1000000 | 892.9 µs | 834.4 µs | 0.93× | same |
| elementwise.exp.f64.1000000 | 3.18 ms | 4.96 ms | 1.56× | same |
| elementwise.add.f32.1000000 | 390.0 µs | 476.1 µs | 1.22× | same |
| elementwise.mul.f32.1000000 | 476.1 µs | 458.8 µs | 0.96× | same |
| elementwise.sqrt.f32.1000000 | 236.2 µs | 246.3 µs | 1.04× | same |
| elementwise.exp.f32.1000000 | 756.7 µs | 3.59 ms | 4.74× | same |
| elementwise.scalar_add.f64.1000000 | 728.6 µs | 810.6 µs | 1.11× | same |
| strided.transpose_add.f64.512 | 834.0 µs | 609.9 µs | 0.73× | same |
| strided.transpose_add.f64.1024 | 7.42 ms | 2.81 ms | 0.38× | same |
| reduce.sum.f64.1000000 | 219.3 µs | 251.9 µs | 1.15× | same |
| reduce.mean.f64.1000000 | 209.2 µs | 252.8 µs | 1.21× | same |
| reduce.max.f64.1000000 | 159.3 µs | 363.7 µs | 2.28× | same |
| reduce.sum_axis0.f64.1024 | 259.1 µs | 295.7 µs | 1.14× | same |
| view.transpose.f64.100000 | 87 ns | 205 ns | 2.36× | same |
| view.slice.f64.100000 | 151 ns | 400 ns | 2.65× | same |
| view.reshape.f64.100000 | 151 ns | 299 ns | 1.98× | same |
| linalg.matmul.f64.128 | 82.4 µs | 222.4 µs | 2.70× | same |
| linalg.matmul.f32.128 | 41.2 µs | 180.1 µs | 4.37× | same |
| linalg.matmul.f64.256 | 627.9 µs | 1.80 ms | 2.87× | same |
| linalg.matmul.f32.256 | 302.4 µs | 1.32 ms | 4.35× | same |

## Before → after (Mojo minimum, ns)

Baseline was captured with the same harness, pinning and release build before
any Step 15 source change.

| workload | before | after | improvement |
|---|---:|---:|---:|
| elementwise.add.f64.1000 | 3,217 | 1,493 | 2.2× |
| elementwise.add.f64.100000 | 96,549 | 43,222 | 2.2× |
| elementwise.add.f64.1000000 | 1,161,950 | 1,169,262 | ~1.0× |
| elementwise.sqrt.f64.100000 | 1,168,406 | 80,609 | 14× |
| elementwise.sqrt.f64.1000000 | 6,562,240 | 834,352 | 7.9× |
| elementwise.exp.f64.100000 | 1,294,166 | 495,564 | 2.6× |
| elementwise.exp.f64.1000000 | 13,846,094 | 4,964,227 | 2.8× |
| elementwise.sqrt.f32.1000000 | 1,594,722 | 246,316 | 6.5× |
| strided.transpose_add.f64.512 | 1,005,340 | 609,850 | 1.6× |
| strided.transpose_add.f64.1024 | 19,374,744 | 2,812,974 | 6.9× |
| reduce.sum.f64.1000000 | 6,979,084 | 251,899 | 28× |
| reduce.mean.f64.1000000 | 6,981,283 | 252,848 | 28× |
| reduce.max.f64.1000000 | 5,444,546 | 363,712 | 15× |
| reduce.sum_axis0.f64.1024 | 8,085,368 | 295,694 | 27× |
| view.transpose.f64.100000 | 315 | 205 | 1.5× |
| view.slice.f64.100000 | 411 | 400 | ~1.0× |
| view.reshape.f64.100000 | 312 | 299 | ~1.0× |
| linalg.matmul.f64.128 | 620,923 | 222,400 | 2.8× |
| linalg.matmul.f32.128 | 240,760 | 180,130 | 1.3× |
| linalg.matmul.f64.256 | 4,197,922 | 1,802,990 | 2.3× |
| linalg.matmul.f32.256 | 2,312,693 | 1,316,109 | 1.8× |

## Step 15 changes (each backed by the table above)

1. **Aligned scalar fast path** (`scalar.mojo`). `load_scalar`/`store_scalar`
   and the complex pair assembled every element byte-by-byte (8 loads + shifts
   per f64). Aligned addresses now take one typed load/store; unaligned views
   keep the byte-safe fallback. This alone cut `sqrt` 6.56 ms → 1.77 ms and
   `exp` 13.85 ms → 4.98 ms at N = 1M.
2. **Allocation-free pairwise summation** (`reduce.mojo`). The float pairwise
   path materialized a `List[Scalar]` for every contiguous run. It now reads the
   buffer directly (`_pairwise_float_ptr_impl`) with the same 128-element block,
   eight-accumulator tree and split rule, so Step 09 bit-exactness is unchanged.
3. **SIMD lane-parallel pairwise sum** (`reduce.mojo`). NumPy's eight
   accumulators `r0..r7` map onto SIMD lanes (two float64 vectors or one
   float32 vector). Each lane still adds elements `k, k+8, k+16, ...` in the
   original order, then folds with the identical tree — vector throughput with
   scalar-identical bits.
4. **Vectorized prefix-axis sum** (`reduce.mojo`). For a C-contiguous prefix
   reduction (`axis=0` on a 2-D array) each output cell is a contiguous suffix;
   whole output-width vectors are accumulated row by row, preserving each
   cell's addition order. `sum(axis=0)` went from 8.1 ms to ~0.29 ms.
5. **SIMD min/max** (`reduce.mojo`). Contiguous float32/float64 runs use
   vector `gt`/`lt` selects, with the "second operand wins ties" rule so
   signed-zero results keep their exact bit patterns. Any NaN in the run
   triggers the exact scalar sequence, preserving the first NaN's payload.
   `max` at N = 1M went from 5.44 ms to ~0.35 ms.
6. **Hardware SIMD square root** (`ufunc/unary.mojo`). `SqrtOp` is now
   vectorizable; f32/f64 use the IEEE correctly-rounded hardware `sqrt`
   (bit-identical to libm), f16 uses the same promote-to-f32-then-cast rule as
   NumPy.
7. **Cache-blocked transpose add** (`iteration.mojo`). `a + a.T` walked the
   transposed operand with an 8 KiB element stride, one cache line and TLB
   entry per element. A 64×64 tiled kernel keeps 64 lines of the transposed
   operand resident while the contiguous operand and output are consumed row by
   row. The path is only used for disjoint buffers, so A1 aliasing behaviour is
   untouched. 1024×1024 went from 19.4 ms to 2.8 ms (NumPy 12.0 ms).
8. **View/meta trimming** (`array.mojo`). `a.T` now builds its permuted
   geometry directly instead of materializing axes/normalized/seen lists and
   running axis validation. Transpose-view creation dropped 315 ns → 204 ns.
9. **Register-blocked matmul** (`linalg.mojo`). The i-k-j row kernel kept the
   output row in memory across every k step; it now keeps 4 (f64) or 2 (f32)
   SIMD output vectors in registers for the whole k loop and stores once.
   Results stay bit-identical because the per-element add order is unchanged.
   256×256 f64 went from 4.20 ms to 1.80 ms.

## Target assessment (blueprint §17.1)

| Target | Requirement | Measured | Verdict |
|---|---|---|---|
| Contiguous f64 add | within 2–4× of NumPy | 0.87–1.96× (parity at 100k/1M; 1k is call-overhead bound) | **PASS** |
| Contiguous f64 sum | within 2–3× of NumPy | 1.15× | **PASS** |
| Strided transpose add | within 3–5× of NumPy | 0.73× at 512², 0.38× at 1024² (2.6× faster) | **PASS** |
| View creation | same order of magnitude | 1.98–2.65× slower | **PASS** (same order) |
| No per-element dispatch/strings | — | kernels are monomorphized; scalar loads are one instruction on aligned data | **PASS** |

## Notes and deviations

* **Elementwise add is at the memory-system limit.** A 1M-element f64 add moves
  24 MB (read a, read b, write out). NumPy and Mojo both land at ~1.1–1.2 ms
  (~21 GB/s effective) on this host; a plain `np.copy` of the same data is
  faster per byte, so further add speedup would require non-temporal stores or
  a different memory system, not a better inner loop. No bit-changing
  reassociation is used to chase the number.
* **`exp` remains scalar libm.** NumPy ships a vectorized (SVML-derived) exp;
  Mojo's `std.math.exp` on SIMD is a fast approximation (~1e-13 relative error)
  that would violate the ≤2 ULP fixture contract. Keeping the correctly
  rounded scalar loop leaves f64 exp 1.55× and f32 exp 4.7× slower than NumPy.
  A vector exp with ≤2 ULP accuracy is a documented future optimization.
* **Matmul is pure Mojo, no BLAS.** Against single-threaded OpenBLAS Haswell
  the register-blocked kernel is 2.7–2.9× slower for f64 and 4.35–4.37× for f32.
  This is the v1 scope from Step 14 (BLAS explicitly future work); the ratios
  are recorded rather than hidden. f32 could use a larger k-block/AVX-512
  micro-kernel later.
* **Views still allocate more than NumPy's single small block**
  (`ArrayMeta` shape+strides, `IndexPlan` lists, `ArcPointer`). At 1.98–2.65×
  they satisfy "same order of magnitude"; the remaining allocations are
  documented as future work.
* **Cache blocking for large transposes**, listed as deferred in §17.3, is now
  implemented; masked/`where=` fast paths and f16 specializations remain
  deferred.
* **Noise:** absolute numbers on this host move by ±20–30 % between runs due to
  co-tenant load. The runner prints min and median; re-run
  `run_benchmarks.sh` to reproduce the comparison.

---

# v1.1 — FFT & Window Benchmarks (2026-12-09)

Measured with the same host, protocol and pins as Step 15 via
`./benchmarks/run_benchmarks.sh` (NumPy 2.5.5 oracle, CPU 2,
`OPENBLAS_NUM_THREADS=1`).  All four binaries rebuilt `-O3`.
**89/89 workloads match the NumPy checksum** (FFT/window rows use
`tol:1e-09`; v1.0 rows remain exact). Representative rows (minimum time):

| workload | NumPy | Mojito | ratio |
|---|---:|---:|---:|
| fft.f64.64 | 6.4 µs | 2.3 µs | 0.37× |
| fft.f64.1024 | 14.0 µs | 19.1 µs | 1.37× |
| fft.f64.65536 | 752.6 µs | 1.65 ms | 2.20× |
| fft.f64.1048576 | 34.82 ms | 51.11 ms | 1.47× |
| fft.f64.262147 (prime) | 46.85 ms | 134.42 ms | 2.87× |
| fft.f64.64000 (smooth) | 696.4 µs | 9.57 ms | 13.75× |
| rfft.f64.1048576 | 15.66 ms | 50.22 ms | 3.21× |
| irfft.f64.1048576 | 17.45 ms | 57.91 ms | 3.32× |
| irfft2.c128.1024x1024 | 7.63 ms | 17.96 ms | 2.35× |
| irfftn.c128.128x128x128 | 19.87 ms | 39.36 ms | 1.98× |
| fft2.f64.1024x1024 | 32.71 ms | 32.32 ms | 0.99× |
| fftn.f64.128x128x128 | 69.08 ms | 64.94 ms | 0.94× |
| fftshift.f64.1048576 | 1.93 ms | 6.66 ms | 3.44× |
| hanning.f64.1048576 | 9.74 ms | 40.15 ms | 4.12× |
| kaiser.f64.1048576 | 124.11 ms | 94.39 ms | 0.76× |

Notes:

* Worst pow2 f64 ratio is **2.50×** (`fft`, n=16,384), well inside the
  blueprint's 50× pathological threshold.
* Smooth non-power-of-two lengths use Bluestein (three pow2 FFTs) per FFT-D6;
  NumPy's mixed-radix pocketfft is 10–14× faster there.  Primes are 1.1–2.9×.
* `rfft`/`irfft` use the full complex kernel; a packed real transform is
  deferred (plan item 3.5), costing 1.8–4.8× versus NumPy's real path.
* The Hermitian rebuild was tuned in FFT-3 (typed pointer stores instead of
  per-element `set_item_as`, no zero-fill): `irfft2` 1024² went 55.8 → 18.0 ms
  and `irfftn` 128³ 121.6 → 39.4 ms.
