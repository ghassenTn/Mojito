<p align="center">
  <img src="public/mojito.svg" alt="Mojito logo" width="460">
</p>

# Mojito (`mojito` v1.1.0)

An architecturally faithful, SIMD-accelerated port of the numeric in-memory subset of
**NumPy 2.5.5** to **Mojo 1.2.0**.

**Mojito** (`import mojito as mj`) implements a type-erased, stride-based `NDArray` backed by reference-counted
shared byte storage (`ArcPointer[Buffer]`), compile-time dtype dispatch over all 14 numeric
dtypes, NumPy broadcasting, ufuncs, pairwise reductions, views, advanced indexing, printing,
linear algebra, sorting, FFT and windows — differentially tested against
**17,886 golden fixtures** generated directly from NumPy 2.5.5 / CPython 3.14.0.

---

## Feature Summary (v1.1.0)

- **14 numeric dtypes** (`bool`, `int8`/`uint8`, `int16`/`uint16`, `int32`/`uint32`,
  `int64`/`uint64`, `float16`/`float32`/`float64`, `complex64`/`complex128`), full 14×14
  promotion & casting tables, and NEP 50 weak-scalar coercion.
- **Zero-copy views & memory semantics:** arbitrary byte strides up to `MAXDIMS = 64`,
  C/F/A/K order layouts, `OWNDATA`/`WRITEABLE`/`ALIGNED`/`C_CONTIGUOUS`/`F_CONTIGUOUS`
  flags, O(1) shallow copy (`var b = a` / `a.view()`), explicit deep copies (`a.copy()` /
  `a.deep_copy(order)`), and bounds-checked borrowed spans (`unsafe_from_span`).
- **FFT (`mojito.fft`):** all 18 NumPy 2.5.5 transform/helper names (`fft`, `ifft`,
  `rfft`, `irfft`, `hfft`, `ihfft`, `fft2`, `ifft2`, `fftn`, `ifftn`, `rfft2`,
  `irfft2`, `rfftn`, `irfftn`, `fftshift`, `ifftshift`, `fftfreq`, `rfftfreq`),
  Stride-aware SIMD radix-2 DIT for powers of two and Bluestein for every other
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
- **Linear algebra, sorting & printing:** `dot`, `matmul` (`@`), `vecdot`, `trace`;
  `sort`, `argsort`, `partition`, `argpartition`, `searchsorted`; NumPy-compatible
  `array_str`/`array_repr`, `Writable` integration (`print(a)`, `String(a)`, `repr(a)`),
  and `get_printoptions`/`set_printoptions`/`reset_printoptions`.

---

## Directory Layout

```text
Mojito/
├── README.md                              # this guide
├── LICENSE                                # MIT
├── CONTRIBUTING.md                        # branch model and pull-request workflow
├── src/mojito/                            # importable package (pass -I src)
│   ├── __init__.mojo                      # VERSION ("1.1.0"), MAXDIMS, public re-exports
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
│   ├── linalg.mojo                        # Register-blocked pure-Mojo matmul, dot, vecdot, trace
│   └── sorting.mojo                       # Total-order sort/argsort/partition/argpartition/searchsorted
├── tests/                                 # 22 Mojo differential test suites (164 tests)
│   ├── gen_fixtures.py                    # NumPy 2.5.5 / CPython 3.14 golden generator
│   ├── fixture_io.mojo                    # Line-oriented fixture reader
│   ├── fixtures/step00.txt..step17.txt    # 15 files, 17,886 generated oracle test cases
│   └── run_tests.sh                       # Regenerates fixtures and runs all 22 test suites
├── benchmarks/                            # Reproducible benchmark suite (89 workloads)
│   ├── bench_common.mojo                  # Timing/checksum harness
│   ├── bench_elementwise.mojo             # Elementwise & strided transpose-add benchmarks
│   ├── bench_reduce.mojo                  # Reduction benchmarks
│   ├── bench_views_linalg.mojo            # View creation & matmul benchmarks
│   ├── bench_fft.mojo                     # FFT, real FFT, N-D transforms and windows
│   ├── bench_numpy_oracle.py              # Matching NumPy 2.5.5 oracle runner
│   ├── run_benchmarks.sh                  # Builds (-O3), pins CPU, verifies 89/89 checksums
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
# 1. Regenerate all 17,886 NumPy 2.5.5 fixtures and run all 22 suites (164 tests)
./tests/run_tests.sh

# 2. Run a single test suite against the committed fixtures
$MOJO run -I src -I tests tests/test_linalg_sorting.mojo

# 3. Build and run a standalone Mojo binary against mojito
mkdir -p build
$MOJO build -O3 -I src tests/test_smoke.mojo -o build/test_smoke
./build/test_smoke

# 4. Build (-O3) and run the 89-workload benchmark suite against NumPy 2.5.5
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

Measured on Intel Core i3-1315U (Linux x86-64, AVX2), single-core pinned (`taskset -c 2`),
`OPENBLAS_NUM_THREADS=1`, `-O3` release build. Every workload matches NumPy's checksum
(**89/89**). Representative highlights from `benchmarks/results.md`:

| Workload | NumPy 2.5.5 min | `mojito` min | Mojo / NumPy | Notes |
|---|---:|---:|---:|---|
| `elementwise.add.f64.100000` | 49.5 µs | 43.2 µs | **0.87×** | 1.15× faster |
| `elementwise.add.f64.1000000` | 1.25 ms | 1.17 ms | **0.94×** | memory-bandwidth bound |
| `elementwise.sqrt.f64.1000000` | 892.9 µs | 834.4 µs | **0.93×** | vectorized IEEE `sqrt` |
| `elementwise.exp.f64.1000000` | 3.18 ms | 4.96 ms | 1.56× | scalar libm (upholds ≤2 ULP contract) |
| `strided.transpose_add.f64.512` | 834.0 µs | 609.9 µs | **0.73×** | 64×64 tiled kernel |
| `strided.transpose_add.f64.1024` | 7.42 ms | 2.81 ms | **0.38×** | **2.6× faster** than NumPy |
| `reduce.sum.f64.1000000` | 219.3 µs | 251.9 µs | 1.15× | bit-exact pairwise SIMD |
| `reduce.sum_axis0.f64.1024` | 259.1 µs | 295.7 µs | 1.14× | prefix-axis SIMD |
| `view.transpose.f64.100000` | 87 ns | 205 ns | 2.36× | O(1) zero-copy view |
| `linalg.matmul.f64.128` | 82.4 µs | 222.4 µs | 2.70× | pure Mojo vs. OpenBLAS |
| `linalg.matmul.f64.256` | 627.9 µs | 1.80 ms | 2.87× | pure Mojo vs. OpenBLAS |

Full 89-workload tables, before/after Step 15 optimization deltas, and methodology live in
[`benchmarks/results.md`](benchmarks/results.md).

---

## Known Divergences & v1 Scope

For the complete list of API ergonomics differences (such as `a[i, j]` returning a 0-D
`NDArray`, `ImplicitlyCopyable` shallow handles, tagged `Error` prefixes, and
`STRICT_INT_DIV_ZERO`), numeric/algorithmic nuances, and v2 roadmap hooks (OpenBLAS,
multi-threading, O(n log n) sort/introselect, FFT/random/polynomial modules), see:

- **[`docs/KNOWN_DIVERGENCES.md`](docs/KNOWN_DIVERGENCES.md)** — consolidated divergence registry

## License

MIT — see [`LICENSE`](LICENSE).
