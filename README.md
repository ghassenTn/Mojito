<p align="center">
  <img src="public/mojito.svg" alt="Mojito logo" width="460">
</p>

# Mojito (`mojito` v1.4.0)

An architecturally faithful, SIMD-accelerated port of the numeric in-memory subset of
**NumPy 2.5.5** to **Mojo 1.2.0** (`ABI_VERSION = 1`, frozen).

**Mojito** (`import mojito as mj`) implements a type-erased, stride-based `NDArray` backed by reference-counted
shared byte storage (`ArcPointer[Buffer]`) and zero-allocation inline SBO-6 metadata (`ArrayMeta`),
compile-time dtype dispatch over all 14 numeric dtypes, NumPy broadcasting, ufuncs, pairwise reductions,
views, advanced indexing, printing, LAPACK-grade linear algebra (`mojito.linalg`), $O(n \log n)$
sorting / $O(n)$ Introselect, FFT/windows (`mojito.fft`), and AVX2 SIMD random number generation
(`mojito.random`), packed-real/mixed-radix FFT, and NumPy-compatible binary I/O
(`mojito.io`) — differentially tested against **24,134 golden fixtures** generated directly from
NumPy 2.5.5 / CPython 3.14.0, a bidirectional `.npy`/`.npz` cross-oracle, and verified
under AddressSanitizer (`-O3 --sanitize address`).

---

## Feature Summary (v1.4.0)

- **14 numeric dtypes** (`bool`, `int8`/`uint8`, `int16`/`uint16`, `int32`/`uint32`,
  `int64`/`uint64`, `float16`/`float32`/`float64`, `complex64`/`complex128`), full 14×14
  promotion & casting tables, and NEP 50 weak-scalar coercion.
- **Zero-copy views & memory safety:** arbitrary byte strides up to `MAXDIMS = 64` with
  inline Small Buffer Optimization (`SBO_NDIM = 6` embedded by value inside `NDArray`,
  **0 heap allocations** for 0-D–6-D views and shallow copies — **54–75 ns** view creation,
  **1.59×–2.46× faster than NumPy**), C/F/A/K order layouts,
  `OWNDATA`/`WRITEABLE`/`ALIGNED`/`C_CONTIGUOUS`/`F_CONTIGUOUS` flags, O(1) shallow copy
  (`var b = a` / `a.view()`), explicit deep copies (`a.copy()` / `a.deep_copy(order)`),
  bounds-checked borrowed spans (`unsafe_from_span`), unified address-range overlap
  detection (`may_share_memory` / Amendment A1 across owned buffers, external spans, and
  `where=`/`out=` aliasing), and zero-cost ASAP lifetime anchoring (`keep_alive`).
- **Linear Algebra (`mojito.linalg`):** complete pure-Mojo NumPy 2.5.5 parity across all
  31 `numpy.linalg.__all__` functions plus `dot`, `qr_r`, `qr_raw`, and 7 typed return
  structs (`SlogdetResult`, `QRResult`, `QRRawResult`, `SVDResult`, `EigResult`,
  `EighResult`, `LstsqResult`):
  - **BLIS AVX2/FMA Level-3 Engine:** cache-blocked `GEMM` (`4×12` `f64`, `6×16` `f32`,
    split-planar `3×4` `c128` / `3×8` `c64`), `TRSM`, and `SYRK`/`HERK` — reaching up to
    **~55 GFLOP/s (`f64`) / ~113 GFLOP/s (`f32`)** single-threaded (matching or beating
    single-threaded OpenBLAS Haswell through $N = 512$).
  - **Direct Solvers & Factorizations:** blocked `GETRF`/`GETRI` (`solve`, `inv`, `det`,
    `slogdet`), blocked `POTRF` (`cholesky` lower/upper, real & complex), compact-WY
    `GEQRF`/`ORGQR` (`qr`, `qr_r`, `qr_raw`).
  - **Spectral & SVD Solvers:** blocked `SYTRD`/`HETRD` + `STERF`/`STEQR`/Cuppen `STEDC`
    (`eigh`, `eigvalsh`), Osborne `GEBAL` + `GEHRD` + Francis/complex `HSEQR` + `TREVC`
    (`eig`, `eigvals`), `hermitian=True` fast path + Chan's $R$-SVD + blocked `GEBRD` +
    Demmel-Kahan `BDSQR` / Gu-Eisenstat `BDSDC` (`svd`, `svdvals`, `pinv`, `lstsq`,
    `matrix_rank`).
  - **Norms, Condition & Tensor Ops:** overflow-safe 1-pass AVX2 `norm`, `vector_norm`,
    `matrix_norm` (incl. `2`, `-2`, `"nuc"`), 9-norm `cond`, `matrix_power`, `multi_dot`,
    `tensorsolve`, `tensorinv`, `outer`, `matmul` (`@`), `vecdot`, `matrix_transpose`,
    `trace`, `diagonal`, `cross`, `tensordot` (with 100% backwards-compatible top-level
    `mj.dot`, `mj.matmul`, `mj.vecdot`, `mj.trace`).
- **Random (`mojito.random`):** bit-exact NumPy 2.5.5 `default_rng`, `SeedSequence` (with
  Linux `getrandom` OS entropy & `spawn`), `BitGenerator` (type-erased `ArcPointer`-shared
  handle), 4-way leapfrog `PCG64`, 4-way counter-parallel `Philox4x64-10`, and `Generator`
  with all 18 core methods (`random`, `uniform`, `standard_normal`, `normal`,
  `standard_exponential`, `exponential`, `integers` across all 9 int/bool dtypes, `choice`,
  `shuffle`, `permutation`, `permuted` with A1 overlap safety, `standard_gamma`, `gamma`,
  `beta`, `chisquare`, `binomial`, `poisson`, `bytes`), AVX2 rewind-on-miss Ziggurat and
  Lemire SIMD bulk fills (**1.24×–13.96× faster than NumPy 2.5.5** across all 84 random workloads).
- **FFT (`mojito.fft`):** all 18 NumPy 2.5.5 transform/helper names (`fft`, `ifft`,
  `rfft`, `irfft`, `hfft`, `ihfft`, `fft2`, `ifft2`, `fftn`, `ifftn`, `rfft2`,
  `irfft2`, `rfftn`, `irfftn`, `fftshift`, `ifftshift`, `fftfreq`, `rfftfreq`),
  stride-aware SIMD radix-2 DIT for powers of two, a fused Stockham mixed-radix
  `2/3/5` engine for 5-smooth lengths, Bluestein for every remaining length,
  packed half-length even-`n` real transforms (odd `n` uses the verified full
  complex path), exact `n`/`s`/`axes`/`norm`/`out` semantics, plus top-level
  `hanning`, `hamming`, `blackman`, `bartlett`, `kaiser` and `i0`.
- **Binary I/O (`mojito.io`):** `save`, `load`, `savez`, `savez_compressed`,
  typed `NpzFile`/`LoadResult`, and `io` re-exports. `.npy` writing is
  **byte-identical** to NumPy 2.5.5 across all 14 dtypes, arbitrary shapes, and
  C/F order; reading accepts v1/v2/v3 headers. `.npz` reads ZIP32/ZIP64
  archives with STORED/DEFLATED members; `savez_compressed` ships a pure-Mojo
  RFC 1951 fixed-Huffman compressor and a full stored/fixed/dynamic inflater
  (no zlib FFI). Hostile headers, big-endian/object descriptors, CRC failures,
  and truncated streams raise tagged errors.
- **Indexing:** basic indexing (integers, slices, negative steps, `None`/`newaxis`, `...`),
  transpose/`.T`/`swapaxes`/`expand_dims`/`squeeze`, advanced indexing (integer arrays,
  boolean masks, mixed basic/advanced placement, `KEEPORDER` strides), write-through
  assignment, `nonzero`, and 3-argument `where`.
- **Broadcasting & ufuncs:** binary arithmetic, comparison, logical, bitwise, and shift ops;
  46 unary ops (arithmetic, math, rounding, `around`, `clip`, predicates, complex
  transcendentals, `real`/`imag` views); `out=`/`where=` support with overlap/alias safety
  (Amendment A1).
- **Reductions:** `sum`, `prod`, `min`, `max`, `mean`, `var`/`variance`, `std`/`stddev`,
  `any`, `all`, `argmin`, `argmax` with `axis`, `keepdims`, `out=`, `where=`, `initial=`,
  `ddof`, and NumPy's bit-exact pairwise float/complex summation.
- **Shape & creation:** `reshape`, `ravel`, `flatten`, `broadcast_to`, `broadcast_arrays`,
  `as_strided`, `concatenate`, `stack`/`vstack`/`hstack`/`dstack`/`column_stack`,
  `atleast_1d/2d/3d`, `moveaxis`/`rollaxis`, `diagonal`, `repeat`, `tile`; `array`/`asarray`,
  `empty`/`zeros`/`ones`/`full`/`*_like`, `arange`, `linspace`/`logspace`/`geomspace`,
  `eye`/`identity`/`diag`/`tril`/`triu`.
- **Sorting & printing:** $O(n \log n)$ Introsort (`quicksort`), Timsort (`stable`/`mergesort`,
  **1.03×** of NumPy C Timsort at $N = 100,000$), and Heapsort (`heapsort`) for `sort`/`argsort`,
  $O(n)$ Introselect with iterative BFPRT median-of-medians fallback for `partition`/`argpartition`,
  $O(1)$-extra-space `searchsorted` (`sorter=None`), and exact IEEE-754 NaN-last / `-0.0` /
  partial-NaN complex ordering across all 14 dtypes; NumPy-compatible `array_str`/`array_repr`,
  `Writable` integration (`print(a)`, `String(a)`, `repr(a)`), and
  `get_printoptions`/`set_printoptions`/`reset_printoptions`.

---

## Directory Layout

```text
Mojito/
├── README.md                              # this guide
├── LICENSE                                # MIT
├── CONTRIBUTING.md                        # branch model and pull-request workflow
├── src/mojito/                            # importable package (pass -I src or precompile)
│   ├── __init__.mojo                      # VERSION ("1.4.0"), ABI_VERSION (1, frozen), MAXDIMS, exports
│   ├── dtype.mojo                         # DTypeCode/DTypeDesc, 14x14 promotion/casting, NEP 50
│   ├── memory.mojo                        # Buffer, ArcPointer ownership, keep_alive, alignment, spans
│   ├── meta.mojo                          # ArrayMeta (SBO_NDIM=6 inline + heap fallback), contiguity, bounds
│   ├── array.mojo                         # NDArray (inline ArrayMeta), views/copies, may_share_memory, ops
│   ├── scalar.mojo                        # ScalarValue, aligned/unaligned I/O, casts, NestedList
│   ├── indexing.mojo                      # IndexSpec, basic & advanced view planners
│   ├── casting.mojo                       # astype, copyto, C/F/A/K layouts, same_value
│   ├── iteration.mojo                     # Broadcasting, SIMD/tiled/odometer execution loops
│   ├── ufunc/                             # core, binary, unary, compare, logical
│   ├── reduce.mojo                        # Reduction engine, SIMD pairwise/prefix/min-max kernels
│   ├── shape.mojo                         # reshape/ravel/broadcast/as_strided/concatenate/stack/tile
│   ├── creation.mojo                      # array/asarray, arange, lin/log/geomspace, eye/diag/tri
│   ├── printing.mojo                      # FloatFormatter, summarisation, line wrapping, print options
│   ├── fft/                               # 18 transforms/helpers, packed real, mixed-radix 2/3/5
│   ├── io/                                # .npy/.npz, ZIP32/64, pure-Mojo DEFLATE, typed NpzFile
│   ├── random/                            # SeedSequence, PCG64, Philox, BitGenerator, Generator (18 methods)
│   ├── linalg/                            # 13-module acyclic BLIS AVX2/FMA & LAPACK-grade linalg engine
│   └── sorting.mojo                       # O(n log n) Introsort/Timsort/Heapsort, O(n) Introselect, searchsorted
├── tests/                                 # 38 Mojo differential & safety test suites (233 tests)
│   ├── gen_fixtures.py                    # NumPy 2.5.5 / CPython 3.14 golden generator
│   ├── fixture_io.mojo                    # Line-oriented fixture reader
│   ├── test_memory_safety.mojo            # ASAP keep_alive, A1 span/where aliasing, SBO & offset safety
│   ├── fixtures/step00.txt..step21.txt    # 18 files, 24,134 generated oracle test cases
│   ├── fixtures/io/                       # 168 .npy + 7 .npz NumPy 2.5.5 binary fixtures + manifest
│   ├── io_cross_oracle.sh                 # bidirectional NumPy↔Mojito .npy/.npz oracle
│   ├── run_tests.sh                       # Regenerates fixtures, precompiles, parallel LPT runner (JOBS=4)
│   └── run_asan_smoke.sh                  # AddressSanitizer (-O3 & -O1 --sanitize address) smoke suite
├── benchmarks/                            # Reproducible benchmark suite (276 workloads)
│   ├── bench_common.mojo                  # Timing/checksum harness
│   ├── bench_elementwise.mojo             # Elementwise & strided transpose-add benchmarks
│   ├── bench_reduce.mojo                  # Reduction benchmarks
│   ├── bench_views_linalg.mojo            # SBO view creation & core matmul benchmarks
│   ├── bench_fft.mojo                     # FFT, real FFT, N-D transforms and windows
│   ├── bench_random.mojo                  # AVX2 SIMD PRNG, Ziggurat, Lemire & shuffle benchmarks
│   ├── bench_linalg.mojo                  # Full N=16..1024 BLIS & LAPACK decomposition benchmarks
│   ├── bench_sorting.mojo                 # N=100,000 Introsort/Timsort/Heapsort/Introselect benchmarks
│   ├── bench_io.mojo                      # .npy/.npz save/load and DEFLATE benchmarks
│   ├── bench_numpy_oracle.py              # Matching NumPy 2.5.5 oracle runner
│   ├── run_benchmarks.sh                  # Builds (-O3), pins CPU 2, verifies 276/276 checksums
│   └── results.md                         # Full baseline -> optimized tables and environment details
├── docs/
│   ├── KNOWN_DIVERGENCES.md               # consolidated divergence registry
│   └── MOJO_SDK_LIMITATIONS.md            # living Mojo 1.2 SDK limitation watchlist
├── public/
│   ├── mojito.svg                         # full wordmark logo
│   ├── mojito_favicon.svg                 # square icon / favicon
│   └── mojito_social_preview.png          # 1280x640 GitHub social preview
└── build/                                 # git-ignored local binaries and benchmark logs
```

---

## Build, Test, and Benchmark

The runners default to the workspace layout used during development
(`../mojo_sdk/.venv/bin/mojo` and `../numpy_python_version/.venv/bin/python`).
For a standalone clone, point `MOJO` and `PYTHON` at a Mojo 1.2.0 toolchain and a
CPython 3.14 / NumPy 2.5.5 environment:

```bash
export MOJO=/path/to/mojo
export PYTHON=/path/to/python
```

Both runner scripts also export `PYTHONDONTWRITEBYTECODE=1`.

```bash
# 1. Regenerate all 24,134 NumPy 2.5.5 fixtures, precompile, and run all 38 suites (233 tests) in parallel
./tests/run_tests.sh                          # LPT-ordered parallel pool (default JOBS=4, MOJO_THREADS=2)
./tests/run_tests.sh --no-gen                 # skip fixture regeneration for fast inner-loop runs
./tests/run_tests.sh --serial                 # sequential execution (JOBS=1)

# 2. Run AddressSanitizer memory-safety smoke suite (-O3 & -O1 --sanitize address)
./tests/run_asan_smoke.sh

# 3. Precompile mojito once and run a single test suite against committed fixtures
mkdir -p build
$MOJO precompile src/mojito -o build/mojito.mojoc
$MOJO run -I build -I tests tests/test_memory_safety.mojo

# 4. Build and run a standalone Mojo binary against mojito
$MOJO build -O3 -I build tests/test_smoke.mojo -o build/test_smoke
./build/test_smoke

# 5. Build (-O3) and run the 276-workload single-core pinned benchmark suite against NumPy 2.5.5
./benchmarks/run_benchmarks.sh              # full build + pinned comparison (taskset -c 2)
./benchmarks/run_benchmarks.sh --no-build   # re-run existing binaries in build/
```

### Differential-Test Contract

Mojo's embedded Python bridge links CPython 3.10 / NumPy 2.2.6 and cannot load the
project's CPython 3.14 / NumPy 2.5.5 oracle live. Therefore, every behavioral check uses
golden fixture files generated by `tests/gen_fixtures.py` under the `PYTHON` oracle
environment and parsed in Mojo via `tests/fixture_io.mojo`. The generated fixtures are
committed, so individual suites can be run without regenerating them.

---

## Quickstart

Save as `quickstart.mojo` and run with `$MOJO run -I src quickstart.mojo`:

```mojo
import mojito as mj
from mojito.dtype import DTypeCode, DTypeDesc


def main() raises:
    var f64 = DTypeDesc(DTypeCode.FLOAT64)

    # Creation: 0..11 as float64, reshaped to 3x4 (a zero-copy view).
    var a = mj.arange(12, dtype=f64).reshape([3, 4])
    print(a)

    # Views and slicing share a's buffer (O(1), no data copied).
    var row = a[1]            # shape (4,)
    var block = a[0:2, 1:3]   # shape (2, 2), strided
    var at = a.T              # shape (4, 3), transposed strides
    print(row)                # [4. 5. 6. 7.]
    block[...] = -1.0         # writes through into a
    print(a)

    # Indexing every axis returns a 0-D NDArray; use item() for a scalar.
    print(a.item(2, 3).as_float64())  # 11.0

    # Broadcasting ufuncs: (3, 4) * (4,) + Python scalar (NEP 50 weak).
    var w = mj.linspace(0.0, 1.0, 4)
    var c = a * w + 1.0
    print(c)

    # Reductions (pairwise float summation, NumPy-identical bits).
    print(c.sum())            # 40.666666666666664
    print(c.mean(axis=0))     # [1.         1.77777778 2.77777778 8.        ]
    print(c.max(1))           # [ 4.  8. 12.]

    # Matrix multiply: (3, 4) @ (4, 3) -> (3, 3).
    var m = mj.matmul(a, at)
    print(repr(m))
```

Output:

```text
[[ 0.  1.  2.  3.]
 [ 4.  5.  6.  7.]
 [ 8.  9. 10. 11.]]
[4. 5. 6. 7.]
[[ 0. -1. -1.  3.]
 [ 4. -1. -1.  7.]
 [ 8.  9. 10. 11.]]
11.0
[[ 1.          0.66666667  0.33333333  4.        ]
 [ 1.          0.66666667  0.33333333  8.        ]
 [ 1.          4.          7.66666667 12.        ]]
40.666666666666664
[1.         1.77777778 2.77777778 8.        ]
[ 4.  8. 12.]
array([[ 11.,  23.,  14.],
       [ 23.,  67.,  90.],
       [ 14.,  90., 366.]])
```

---

## Performance Summary vs. NumPy 2.5.5

Measured on Intel Core i3-1315U (Linux x86-64, AVX2/FMA3), single-core pinned (`taskset -c 2`),
`OPENBLAS_NUM_THREADS=1`, `-O3` release build. Every workload matches NumPy's checksum
(**276/276**). Representative highlights from the authoritative `v1.4.0` run in `benchmarks/results.md`:

| Workload | NumPy 2.5.5 min | `mojito` min | Mojo / NumPy | Notes |
|---|---:|---:|---:|---|
| `view.slice.f64.100000` | 145 ns | 59 ns | **0.41×** | **2.46× faster** (inline SBO-6 `ArrayMeta`, 0 allocs) |
| `view.reshape.f64.100000` | 144 ns | 75 ns | **0.52×** | **1.92× faster** (inline SBO-6 `ArrayMeta`, 0 allocs) |
| `view.transpose.f64.100000` | 86 ns | 54 ns | **0.63×** | **1.59× faster** (inline SBO-6 `ArrayMeta`, 0 allocs) |
| `linalg.matmul.f64.128` | 82.2 µs | 80.8 µs | **0.98×** | **1.02× faster** (pure-Mojo BLIS `4×12` vs OpenBLAS) |
| `linalg.matmul.f64.512` | 4.87 ms | 4.86 ms | 1.00× | parity with single-thread OpenBLAS (~55 GFLOP/s) |
| `linalg.matmul.f32.512` | 2.35 ms | 2.37 ms | 1.01× | parity with single-thread OpenBLAS (~113 GFLOP/s) |
| `linalg.cholesky.f64.1024` | 17.91 ms | 20.45 ms | 1.14× | pure-Mojo blocked `POTRF` vs OpenBLAS |
| `linalg.inv.f64.512` | 10.34 ms | 10.72 ms | 1.04× | blocked `GETRF` + Level-3 `GETRI` |
| `linalg.inv.f64.1024` | 70.67 ms | 70.22 ms | **0.99×** | **1.01× faster** — near parity with OpenBLAS Haswell |
| `linalg.svd.f64.1024` | 437.4 ms | 654.8 ms | 1.50× | blocked `GEBRD` + Gu-Eisenstat `BDSDC` |
| `linalg.eigh.f64.1024` | 165.5 ms | 288.5 ms | 1.74× | blocked `SYTRD` + Cuppen `STEDC` |
| `linalg.eig.f64.128` | 7.44 ms | 3.23 ms | **0.43×** | **2.30× faster** (`GEBAL`+`GEHRD`+Francis `HSEQR`) |
| `linalg.norm.f32.1024` | 111.8 µs | 69.3 µs | **0.62×** | **1.61× faster** (1-pass AVX2 norm) |
| `random.integers.pcg64.i64_pow2.64` | 2.80 µs | 204 ns | **0.07×** | **13.74× faster** (of 84/84 random wins) |
| `random.random.pcg64.f32.1048576` | 1.95 ms | 556.8 µs | **0.29×** | **3.50× faster** (4-way leapfrog AVX2) |
| `random.random.philox.f32.1048576` | 2.41 ms | 829.1 µs | **0.34×** | **2.91× faster** (4-way counter-parallel) |
| `random.standard_normal.pcg64.f64.1048576` | 9.96 ms | 3.09 ms | **0.31×** | **3.23× faster** (AVX2 Ziggurat) |
| `random.standard_normal.pcg64.f32.1048576` | 9.17 ms | 2.35 ms | **0.26×** | **3.90× faster** (AVX2 Ziggurat width-8) |
| `random.integers.pcg64.i64.1048576` | 2.41 ms | 971.6 µs | **0.40×** | **2.48× faster** (AVX2 Lemire batch) |
| `random.shuffle.pcg64.i64.1048576` | 9.60 ms | 7.38 ms | **0.77×** | **1.30× faster** (typed 8-byte swaps) |
| `sort.stable.f64.100000` | 6.38 ms | 6.46 ms | 1.01× | Timsort — near 1:1 parity with NumPy C Timsort |
| `sort.stable.f64_sorted.100000` | 91.4 µs | 103.5 µs | 1.13× | $O(n)$ Timsort natural-run detection |
| `partition.f64.100000` | 151.0 µs | 651.8 µs | 4.32× | $O(n)$ Introselect with BFPRT fallback |
| `elementwise.add.f64.1000000` | 1.05 ms | 1.05 ms | **1.00×** | memory-bandwidth bound |
| `elementwise.sqrt.f64.1000000` | 812.4 µs | 800.7 µs | **0.99×** | vectorized IEEE `sqrt` |
| `strided.transpose_add.f64.1024` | 3.37 ms | 2.73 ms | **0.81×** | **1.23× faster** (64×64 tiled kernel) |
| `reduce.sum.f64.1000000` | 216.3 µs | 213.9 µs | **0.99×** | **1.01× faster** (bit-exact pairwise SIMD) |
| `fft.fft2.f64.1024x1024` | 26.26 ms | 31.41 ms | 1.20× | SIMD radix-2 DIT; pocketfft short-line kernel gap |

Full 276-workload tables, v1.4 FFT/I/O deltas, SBO & sorting optimization results, and methodology live in
[`benchmarks/results.md`](benchmarks/results.md).

---

## Known Divergences & Roadmap

For the complete list of API ergonomics differences (such as `a[i, j]` returning a 0-D
`NDArray`, `ImplicitlyCopyable` shallow handles, tagged `Error` prefixes, typed `linalg`
return structs, `STRICT_INT_DIV_ZERO`, and `MOJITO_PRINT_*` thread-safety notes),
numeric/algorithmic nuances (`FFT-D1..D18`, `RND-D1..D12`, `LA-D1..D12`, `IO-D1..D12`), and
upcoming roadmap tracks (**v2.0**: multi-threading, thread-safe `PrintContext`, warning
callbacks, optional OpenBLAS FFI, dynamic-Huffman compression, `mojito.polynomial`), see:

- **[`docs/KNOWN_DIVERGENCES.md`](docs/KNOWN_DIVERGENCES.md)** — consolidated divergence registry
- **[`docs/MOJO_SDK_LIMITATIONS.md`](docs/MOJO_SDK_LIMITATIONS.md)** — living Mojo 1.2 (`2016d0cd`)
  SDK limitation watchlist (`MOJO-L1..L12`) with affected files, workarounds, upgrade actions,
  and 5-line probes (verbatim-synced to `agent_handoff/MOJO_SDK_LIMITATIONS.md`)

## License

MIT — see [`LICENSE`](LICENSE).
