<p align="center">
  <img src="public/mojito.svg" alt="Mojito logo" width="460">
</p>

# Mojito (`mojito` v1.3.0)

An architecturally faithful, SIMD-accelerated port of the numeric in-memory subset of
**NumPy 2.5.5** to **Mojo 1.2.0**.

**Mojito** (`import mojito as mj`) implements a type-erased, stride-based `NDArray` backed by reference-counted
shared byte storage (`ArcPointer[Buffer]`), compile-time dtype dispatch over all 14 numeric
dtypes, NumPy broadcasting, ufuncs, pairwise reductions, views, advanced indexing, printing,
LAPACK-grade linear algebra (`mojito.linalg`), sorting, FFT/windows (`mojito.fft`), and AVX2 SIMD
random number generation (`mojito.random`) — differentially tested against **23,723 golden fixtures**
generated directly from NumPy 2.5.5 / CPython 3.14.0.

---

## Feature Summary (v1.3.0)

- **14 numeric dtypes** (`bool`, `int8`/`uint8`, `int16`/`uint16`, `int32`/`uint32`,
  `int64`/`uint64`, `float16`/`float32`/`float64`, `complex64`/`complex128`), full 14×14
  promotion & casting tables, and NEP 50 weak-scalar coercion.
- **Zero-copy views & memory semantics:** arbitrary byte strides up to `MAXDIMS = 64`,
  C/F/A/K order layouts, `OWNDATA`/`WRITEABLE`/`ALIGNED`/`C_CONTIGUOUS`/`F_CONTIGUOUS`
  flags, O(1) shallow copy (`var b = a` / `a.view()`), explicit deep copies (`a.copy()` /
  `a.deep_copy(order)`), and bounds-checked borrowed spans (`unsafe_from_span`).
- **Linear Algebra (`mojito.linalg`):** complete pure-Mojo NumPy 2.5.5 parity across all
  31 `numpy.linalg.__all__` functions plus `dot`, `qr_r`, `qr_raw`, and 7 typed return
  structs (`SlogdetResult`, `QRResult`, `QRRawResult`, `SVDResult`, `EigResult`,
  `EighResult`, `LstsqResult`):
  - **BLIS AVX2/FMA Level-3 Engine:** cache-blocked `GEMM` (`4×12` `f64`, `6×16` `f32`,
    split-planar `3×4` `c128` / `3×8` `c64`), `TRSM`, and `SYRK`/`HERK` — reaching up to
    **54.7 GFLOP/s (`f64`) / 112.8 GFLOP/s (`f32`)** single-threaded (matching or beating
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
  Lemire SIMD bulk fills (**1.2×–16.2× faster than NumPy 2.5.5** across all 84 random workloads).
- **FFT (`mojito.fft`):** all 18 NumPy 2.5.5 transform/helper names (`fft`, `ifft`,
  `rfft`, `irfft`, `hfft`, `ihfft`, `fft2`, `ifft2`, `fftn`, `ifftn`, `rfft2`,
  `irfft2`, `rfftn`, `irfftn`, `fftshift`, `ifftshift`, `fftfreq`, `rfftfreq`),
  stride-aware SIMD radix-2 DIT for powers of two and Bluestein for every other
  length, exact `n`/`s`/`axes`/`norm`/`out` semantics, plus top-level `hanning`,
  `hamming`, `blackman`, `bartlett`, `kaiser` and `i0`.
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
- **Sorting & printing:** `sort`, `argsort`, `partition`, `argpartition`, `searchsorted`;
  NumPy-compatible `array_str`/`array_repr`, `Writable` integration (`print(a)`,
  `String(a)`, `repr(a)`), and `get_printoptions`/`set_printoptions`/`reset_printoptions`.

---

## Directory Layout

```text
Mojito/
├── README.md                              # this guide
├── LICENSE                                # MIT
├── CONTRIBUTING.md                        # branch model and pull-request workflow
├── src/mojito/                            # importable package (pass -I src or precompile)
│   ├── __init__.mojo                      # VERSION ("1.3.0"), MAXDIMS, public re-exports
│   ├── dtype.mojo                         # DTypeCode/DTypeDesc, 14x14 promotion/casting, NEP 50
│   ├── memory.mojo                        # Buffer, ArcPointer ownership, alignment, borrowed spans
│   ├── meta.mojo                          # ArrayMeta, shape/strides, contiguity, byte bounds
│   ├── array.mojo                         # NDArray core, views/copies, indexing, operators, methods
│   ├── scalar.mojo                        # ScalarValue, aligned/unaligned I/O, casts, NestedList
│   ├── indexing.mojo                      # IndexSpec, basic & advanced view planners
│   ├── casting.mojo                       # astype, copyto, C/F/A/K layouts, same_value
│   ├── iteration.mojo                     # Broadcasting, SIMD/tiled/odometer execution loops
│   ├── ufunc/                             # core, binary, unary, compare, logical
│   ├── reduce.mojo                        # Reduction engine, SIMD pairwise/prefix/min-max kernels
│   ├── shape.mojo                         # reshape/ravel/broadcast/as_strided/concatenate/stack/tile
│   ├── creation.mojo                      # array/asarray, arange, lin/log/geomspace, eye/diag/tri
│   ├── printing.mojo                      # FloatFormatter, summarisation, line wrapping, print options
│   ├── fft/                               # 18 transforms/helpers, windows, i0
│   ├── random/                            # SeedSequence, PCG64, Philox, BitGenerator, Generator (18 methods)
│   ├── linalg/                            # 10-module BLIS AVX2/FMA & LAPACK-grade linear algebra engine
│   └── sorting.mojo                       # Total-order sort/argsort/partition/argpartition/searchsorted
├── tests/                                 # 34 Mojo differential test suites (207 tests)
│   ├── gen_fixtures.py                    # NumPy 2.5.5 / CPython 3.14 golden generator
│   ├── fixture_io.mojo                    # Line-oriented fixture reader
│   ├── fixtures/step00.txt..step19.txt    # 17 files, 23,723 generated oracle test cases
│   └── run_tests.sh                       # Regenerates fixtures, precompiles, runs all 34 suites
├── benchmarks/                            # Reproducible benchmark suite (249 workloads)
│   ├── bench_common.mojo                  # Timing/checksum harness
│   ├── bench_elementwise.mojo             # Elementwise & strided transpose-add benchmarks
│   ├── bench_reduce.mojo                  # Reduction benchmarks
│   ├── bench_views_linalg.mojo            # View creation & core matmul benchmarks
│   ├── bench_fft.mojo                     # FFT, real FFT, N-D transforms and windows
│   ├── bench_random.mojo                  # AVX2 SIMD PRNG, Ziggurat, Lemire & shuffle benchmarks
│   ├── bench_linalg.mojo                  # Full N=16..1024 BLIS & LAPACK decomposition benchmarks
│   ├── bench_numpy_oracle.py              # Matching NumPy 2.5.5 oracle runner
│   ├── run_benchmarks.sh                  # Builds (-O3), pins CPU, verifies 249/249 checksums
│   └── results.md                         # Full baseline -> optimized tables and environment details
├── docs/
│   └── KNOWN_DIVERGENCES.md               # consolidated divergence registry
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
# 1. Regenerate all 23,723 NumPy 2.5.5 fixtures, precompile, and run all 34 suites (207 tests)
./tests/run_tests.sh

# 2. Precompile mojito once and run a single test suite against committed fixtures
mkdir -p build
$MOJO precompile src/mojito -o build/mojito.mojoc
$MOJO run -I build -I tests tests/test_linalg_solvers.mojo

# 3. Build and run a standalone Mojo binary against mojito
$MOJO build -O3 -I build tests/test_smoke.mojo -o build/test_smoke
./build/test_smoke

# 4. Build (-O3) and run the 249-workload benchmark suite against NumPy 2.5.5
./benchmarks/run_benchmarks.sh              # full build + pinned comparison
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
(**249/249**). Representative highlights from `benchmarks/results.md`:

| Workload | NumPy 2.5.5 min | `mojito` min | Mojo / NumPy | Notes |
|---|---:|---:|---:|---|
| `linalg.matmul.f64.128` | 82.4 µs | 81.2 µs | **0.98×** | **1.02× faster** (pure-Mojo BLIS `4×12` vs OpenBLAS) |
| `linalg.matmul.f64.512` | 5.13 ms | 4.91 ms | **0.96×** | **1.05× faster** (54.7 GFLOP/s single-thread) |
| `linalg.matmul.f32.512` | 2.42 ms | 2.39 ms | **0.99×** | **1.01× faster** (112.8 GFLOP/s single-thread) |
| `linalg.cholesky.f64.1024` | 23.33 ms | 23.64 ms | **1.01×** | pure-Mojo blocked `POTRF` vs OpenBLAS |
| `linalg.inv.f64.512` | 11.97 ms | 10.69 ms | **0.89×** | **1.12× faster** (blocked `GETRF` + Level-3 `GETRI`) |
| `linalg.inv.f64.1024` | 77.34 ms | 80.75 ms | **1.04×** | near parity with OpenBLAS Haswell |
| `linalg.svd.f64.1024` | 561.18 ms | 751.90 ms | 1.34× | blocked `GEBRD` + Gu-Eisenstat `BDSDC` |
| `linalg.eigh.f64.1024` | 180.31 ms | 333.41 ms | 1.85× | blocked `SYTRD` + Cuppen `STEDC` |
| `linalg.eig.f64.128` | 7.60 ms | 3.25 ms | **0.43×** | **2.34× faster** (`GEBAL`+`GEHRD`+Francis `HSEQR`) |
| `linalg.norm.f64.1024` | 484.1 µs | 305.5 µs | **0.63×** | **1.58× faster** (1-pass AVX2 norm) |
| `random.random.pcg64.f32.1048576` | 1.96 ms | 591.8 µs | **0.30×** | **3.31× faster** (4-way leapfrog AVX2) |
| `random.random.philox.f32.1048576` | 2.41 ms | 822.5 µs | **0.34×** | **2.94× faster** (4-way counter-parallel) |
| `random.standard_normal.pcg64.f64.1048576` | 10.08 ms | 3.13 ms | **0.31×** | **3.22× faster** (AVX2 Ziggurat) |
| `random.standard_normal.pcg64.f32.1048576` | 9.24 ms | 2.34 ms | **0.25×** | **3.95× faster** (AVX2 Ziggurat width-8) |
| `random.integers.pcg64.i64.1048576` | 2.48 ms | 975.2 µs | **0.39×** | **2.54× faster** (AVX2 Lemire batch) |
| `random.shuffle.pcg64.i64.1048576` | 20.97 ms | 8.03 ms | **0.38×** | **2.61× faster** (typed 8-byte swaps) |
| `elementwise.add.f64.1000000` | 1.21 ms | 1.20 ms | **0.99×** | memory-bandwidth bound |
| `elementwise.sqrt.f64.1000000` | 859.9 µs | 903.1 µs | 1.05× | vectorized IEEE `sqrt` |
| `strided.transpose_add.f64.1024` | 7.54 ms | 2.82 ms | **0.37×** | **2.67× faster** (64×64 tiled kernel) |
| `reduce.sum.f64.1000000` | 252.8 µs | 217.0 µs | **0.86×** | **1.16× faster** (bit-exact pairwise SIMD) |
| `fft.fft2.f64.1024x1024` | 37.03 ms | 34.45 ms | **0.93×** | **1.07× faster** (SIMD radix-2 DIT) |

Full 249-workload tables, before/after optimization deltas, and methodology live in
[`benchmarks/results.md`](benchmarks/results.md).

---

## Known Divergences & v1 Scope

For the complete list of API ergonomics differences (such as `a[i, j]` returning a 0-D
`NDArray`, `ImplicitlyCopyable` shallow handles, tagged `Error` prefixes, typed `linalg`
return structs, and `STRICT_INT_DIV_ZERO`), numeric/algorithmic nuances (`FFT-D1..D12`,
`RND-D1..D12`, `LA-D1..D12`), and v2 roadmap hooks (optional OpenBLAS FFI, multi-threading,
O(n log n) sort/introselect, polynomial module), see:

- **[`docs/KNOWN_DIVERGENCES.md`](docs/KNOWN_DIVERGENCES.md)** — consolidated divergence registry

## License

MIT — see [`LICENSE`](LICENSE).
