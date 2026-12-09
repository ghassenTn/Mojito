# Benchmarks

Step 15 benchmark suite for `mojito`. Results live in `results.md`
(host, build flags, baseline vs final, target assessment).

## Layout

- `bench_common.mojo` — sample collection, `RESULT|` reporting, median.
- `bench_elementwise.mojo` — f64/f32 add/mul/sqrt/exp at N = 1k/100k/1M,
  scalar broadcast add, transpose add (512×512 and 1024×1024).
- `bench_reduce.mojo` — sum/mean/max over 1M f64, `axis=0` sum over 1024×1024.
- `bench_views_linalg.mojo` — `a.T`, `a[1::2, ::-1]`, `a.reshape` over 100k
  iterations; 128² and 256² f64/f32 matmul.
- `bench_fft.mojo` — FFT, real FFT, N-D transforms and window functions
  (51 workloads, tolerance-compared checksums).
- `bench_numpy_oracle.py` — the same workloads through NumPy 2.5.5.
- `run_benchmarks.sh` — builds with `-O3`, runs both suites pinned to one CPU,
  and joins the `RESULT|` lines into a comparison table.

## Run

```bash
cd Mojito
./benchmarks/run_benchmarks.sh
# or reuse existing build/bench_* binaries:
./benchmarks/run_benchmarks.sh --no-build
```

The oracle uses `OPENBLAS_NUM_THREADS=1`: the Mojo matmul is a single-threaded
pure-Mojo kernel, so a single-threaded BLAS comparison is the meaningful one.
Override `MOJO`, `PYTHON`, `BUILD` or `PIN_CPU` via the environment.

Each binary prints machine-readable lines:

```
RESULT| <name> | <min_ns> | <median_ns> | <checksum>
```

The checksum lets the driver flag any behavioural divergence while comparing
performance. Timings include allocation and release of the result, matching a
full NumPy call.
