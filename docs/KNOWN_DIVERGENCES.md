# Known Divergences — `mojito` v1.4.0 vs. NumPy 2.5.5

**Oracle:** NumPy 2.5.5 / CPython 3.14.0, x86-64 Linux (AVX2)
**Port:** `mojito` v1.4.0 (`ABI_VERSION = 1`, frozen) on Mojo 1.2.0
**Audited:** 2026-12-10 (v1.4.0 packed-real/mixed-radix FFT & binary I/O release; v1.0–v1.3.1 registries reconciled)

This is the consolidated registry of every known difference between the port and
NumPy. Anything **not** listed here is expected to match NumPy exactly: dtype,
shape, strides, offsets, flags, raw bytes, and error text, as checked by
24,134 differential fixture cases in `tests/fixtures/` (`step00.txt..step21.txt`,
18 files, plus the 187-entry binary I/O manifest in `tests/fixtures/io/`),
the bidirectional NumPy 2.5.5 binary I/O cross-oracle, and 276/276 benchmark
checksum verifications.

Each entry is tagged with its kind:

| Tag | Meaning |
|---|---|
| **API** | A static-typing or language constraint changes how you call it; results are the same. |
| **DELIBERATE** | A choice made on purpose (safety, user directive). Results differ from NumPy. |
| **NUMERIC** | Measured numeric or ordering nuance; bounded, documented, and pinned by tests. |
| **SCOPE** | Not implemented in v1. Raises a clear tagged error or is simply absent. |
| **PERF** | Correct, but performance differs from NumPy in a way users may notice. |

The source column refers to the implementation step that introduced the entry.

---

## 1. Static typing and API ergonomics

| # | NumPy | `mojito` | Kind | Source |
|---|---|---|---|---|
| 1.1 | `a[i, j]` (integers on every axis) returns a NumPy scalar | Returns a **0-D `NDArray` view**. Use `a.item(i, j)` to get a `ScalarValue` (`.as_float64()`, `.as_int64()`, …). | API | Blueprint §19, Step 05 |
| 1.2 | `b = a` binds the same object | `NDArray` is `ImplicitlyCopyable`: `var b = a` makes an **O(1) shallow copy** (new metadata, same buffer, refcount +1). Writes through `b` are visible in `a`. Object identity (`is`) does not exist. | API | A2, Step 03 |
| 1.3 | `a.copy(order=...)` | `a.copy()` is the deep C-order copy. `a.deep_copy(order)` is the version with a checked order (`ORDER_C`/`ORDER_F`). `a.view()` is the explicit O(1) shallow spelling. | API | Blueprint §19, Step 03 |
| 1.4 | `a.T` is a property | `a.T` works through `__getattr__`, because Mojo 1.2 has no `@property`. A misspelled attribute raises `AttributeError: 'NDArray' object has no attribute '…'` at run time instead of failing at compile time. `a.transpose()` is the compile-checked spelling. | API | Step 05 |
| 1.5 | Exception class hierarchy (`ValueError`, `IndexError`, …) | One Mojo `Error` whose message starts with NumPy's class name: `ValueError:`, `TypeError:`, `IndexError:`, `AxisError:`, `OverflowError:`, `ZeroDivisionError:`, `AttributeError:`, `UFuncTypeError:`. The text after the prefix matches NumPy's message exactly. | API | Blueprint §19 |
| 1.6 | Warnings: `ComplexWarning`, `RuntimeWarning` (divide/invalid/overflow, empty mean), `FutureWarning`/`DeprecationWarning` | **No warnings are emitted** and there is no `np.errstate`. Values and raised errors still match. A warning-callback hook is deferred to v2. | SCOPE | Steps 06–14 |
| 1.7 | `a.flags.c_contiguous`, `a.flags.writeable` | Methods: `flags_c()`, `flags_f()`, `flags_writeable()`, `flags_owndata()`, `flags_aligned()`. `setflags(writeable)` is the only mutable flag. | API | Blueprint §19, Step 03 |
| 1.8 | Dynamic `dtype=` objects/strings | `DTypeDesc(DTypeCode.X)` or `dtype_from_name("float64")`. | API | Blueprint §19 |
| 1.9 | Python scalars/sequences | Python scalars become `ScalarValue` or implicit 0-D `NDArray` temporaries (`Bool`, `Int`, `UInt64`, `Float64`, `ComplexSIMD`). They keep NEP 50 "weak scalar" promotion. Nested data is `List[...]` (up to 4-D) or `NestedList`. | API | Steps 04, 07, 11 |
| 1.10 | `a.tolist()` returns nested Python lists | Returns a `NestedList` handle (shape plus flat values) that you walk with `child()`/`value()`. | API | Step 04 |
| 1.11 | `var`, `std` module functions | The module-level names are `variance` / `stddev`, because `var` is a Mojo keyword and `std` is the stdlib root. The `.var()` / `.std()` methods keep NumPy's names. | API | Step 09 |
| 1.12 | `a.reshape(3, 4)` / `a.reshape(12)` | Takes a `List[Int]`: `a.reshape([3, 4])`. | API | Step 10 |
| 1.13 | `a[()]` | Not available as syntax. Use `a[...]` or `get_view` with an empty descriptor list. | API | Step 05 |
| 1.14 | `dot`/`vecdot`/`trace` of vectors return scalars | They return 0-D `NDArray`s (same rule as 1.1). | API | Step 14 |
| 1.15 | `broadcast_arrays`, `concatenate(out=)`, `asarray` return the same objects | They return fresh shallow handles that share the buffer and keep NumPy's flags. Python object identity is not modelled. | API | Steps 10, 11 |
| 1.16 | `Optional[NDArray]` `out=` parameters | Passing an owning array copies the handle, which clears `OWNDATA` on the copy. Move it in (`Optional[NDArray](x^)`) to keep the caller's flag byte. | API | Step 10 |
| 1.17 | `where` with 1 argument | Only the 3-argument `where(cond, x, y)` exists. The 1-argument form is `nonzero`. | API | Step 13 |
| 1.18 | `asarray(..., ndmin=)` | Accepted as a convenience extension. NumPy 2.5.5's `asarray` has no `ndmin`. | API | Step 11 |
| 1.19 | `abs(a)` can raise | `abs(NDArray)` cannot raise, because `Absable.__abs__` is non-raising. An allocation failure aborts instead. | API | Step 08 |
| 1.20 | Print options are module state | Stored in process environment variables (`MOJITO_PRINT_*`) via libc `setenv`/`unsetenv`/`getenv`, because Mojo 1.2 has no mutable module globals. `get_/set_/reset_printoptions` work normally; `formatter=` and `legacy=` are not ported. **Thread-safety caveat:** POSIX `setenv`/`unsetenv`/`getenv` mutate process-global `environ` and are **MT-Unsafe (`const:env`)** — safe under `v1.x`'s single-threaded model, but callers requiring thread-safe formatting should pass explicit `PrintOptions` to `array_str`/`array_repr`. Scheduled in **v2.0** (alongside multithreading) for replacement by a thread-safe `PrintContext` / atomic-guarded option table. | API / SCOPE | Steps 12, 20 |

---

## 2. Numeric and algorithmic nuances

| # | Topic | Behaviour | Kind | Source |
|---|---|---|---|---|
| 2.1 | Integer `//` and `%` by zero | Default `STRICT_INT_DIV_ZERO = True` (`src/mojito/ufunc/core.mojo`) raises `ZeroDivisionError: divide by zero`. Setting it to `False` (a compile-time `comptime` switch) gives NumPy's result value `0`, but **without** the `RuntimeWarning` (see 1.6). Float division follows IEEE (`inf`/`-inf`/`nan`), as in NumPy. | DELIBERATE (A4) | Step 07 |
| 2.2 | `longdouble` / `float128` | **There is no `longdouble` dtype.** `dtype_from_name("longdouble")` raises `TypeError: data type 'longdouble' not understood`. Use `float64`. The blueprint planned an alias `longdouble → float64`, but it was never added, because a silent alias would hide the precision difference from NumPy's 80-bit x87 `longdouble`. | SCOPE | Blueprint §1/§19, Step 01 |
| 2.3 | `float`/`complex → uint32` casts for NaN, ±Inf and out-of-range values | Implements NumPy's **scalar C conversion**, which NumPy uses for 0-D and 1-element arrays. NumPy's AVX2 fast path for longer arrays can give different bits for these undefined inputs, depending on length and hardware. Fixtures pin the scalar path. | NUMERIC | Step 06 |
| 2.4 | Float → int raw casts | x86-64 `cvttsd2si` semantics, matching the oracle host. Other ISAs would need regenerated fixtures (NumPy's results would change there as well). | NUMERIC | Step 04 |
| 2.5 | NaN payloads | Canonicalized on conversion (NumPy sometimes keeps payload bits through same-width casts). Empty or all-masked `mean`/`var`/`std` return the x86 default negative quiet NaN, as NumPy does. Mixed-sign `geomspace` interiors are `nan`; their payload is not compared. | NUMERIC | Steps 04, 09, 11 |
| 2.6 | `exp` (and other libm transcendentals) | Calls scalar libm through `external_call`, keeping the **≤ 2 ULP** fixture contract. NumPy uses SVML vector `exp`, so the port is 1.5× (f64) to 4.7× (f32) slower. Mojo's SIMD `exp` is a ~1e-13-relative approximation, which would break the contract. | NUMERIC / PERF | Steps 08, 15 |
| 2.7 | `logspace`/`geomspace` | Use libm `pow`/`log10`, which match NumPy bit-for-bit on this host. Mojo's SIMD versions differ by several ULP. | NUMERIC | Step 11 |
| 2.8 | `rint` | `std.math.round`, checked to round half to even at f16/f32/f64. Equivalent to NumPy's `nearbyint` in the default rounding mode. | NUMERIC | Step 08 |
| 2.9 | `maximum`/`minimum`/`fmax`/`fmin` signed-zero ties and NaN payloads | Reproduce the oracle host's AVX2 loop split (32-byte vectors, scalar tails, scalar-only float16). NumPy's own output depends on the loop path. A different SIMD ISA would need regenerated fixtures. | NUMERIC | Step 07 |
| 2.10 | Pairwise summation order | Contiguous f32/f64/complex `sum`/`mean` use NumPy's exact pairwise tree (8 accumulators, 128-element blocks), so results match **bit for bit**. Float16 multi-axis reductions and F-order reductions over a non-`None` axis are compared with a 4 / 2 ULP allowance, because NumPy's accumulation order there depends on its iterator layout. | NUMERIC | Steps 09, 15 |
| 2.11 | Complex `mean`/`var` division | Ports NumPy's `rat`/`scl` complex division loop rather than dividing component-wise. Differences are ≤ 1 ULP on large complex128 means. | NUMERIC | Step 09 |
| 2.12 | `partition` / `argpartition` | Uses **$O(n)$ Introselect** (median-of-3 Hoare quickselect with iterative BFPRT median-of-medians fallback and `<= 16` insertion-sort cutoff, plus sorted/deduped multi-`kth` checkpoints). Every `kth` element is placed in its exact sorted position and the partition invariant (`<=` on the left, `>=` on the right) holds; non-`kth` element order is unspecified in NumPy and may differ from NumPy's permutation for `n > 16`. | NUMERIC | Steps 14, 20 |
| 2.13 | `sort` / `argsort` tie order for `kind="quicksort"`/`"heapsort"` | Dispatches per `kind`: **Introsort** (`"quick"`/`None`), **Timsort** (`"stable"`/`"merge"`), and **Heapsort** (`"heap"`), with exact NumPy 2.5.5 NaN-last / `-0.0 == +0.0` / partial-NaN complex ordering (`finite < (finite_re, nan_im) < (nan_re, *)`). Only `"stable"`/`"mergesort"` guarantee tie preservation; `"quicksort"` and `"heapsort"` leave tie order unspecified, matching NumPy. | NUMERIC | Steps 14, 20 |
| 2.14 | `searchsorted(..., sorter=)` out-of-range sorter values | Raises a tagged `IndexError`. NumPy does not check bounds here (undefined behaviour). | DELIBERATE (safety) | Step 14 |
| 2.15 | `as_strided` | Validates the view's byte bounds against the buffer and raises NumPy's own out-of-bounds message. NumPy's unchecked default can create views outside the allocation. | DELIBERATE (safety) | Step 10 |
| 2.16 | `unsafe_from_span` | Rejects geometry that would read outside `[0, nbytes)`. The caller must keep the span alive. | DELIBERATE (safety) | Steps 02, 11 |
| 2.17 | `where=` mask dtype | Requires a safe cast to `bool` and reproduces NumPy's exact safe-cast error. Truthy integer masks are rejected, as in NumPy. | NUMERIC (parity note) | Step 08 |
| 2.18 | Same-buffer & external-span overlap detection (`out=`, `where=`, `copyto`, assignment) | **Resolved in v1.3.1:** unified `buffers_overlap` and public `may_share_memory` fast-exit in $O(1)$ for distinct owned heap buffers and otherwise perform exact half-open unsigned byte-interval intersection `[lo_a, hi_a) & [lo_b, hi_b)`, protecting both shared `Buffer` views and aliased `unsafe_from_span` buffers (as well as `where=` vs `out=` aliasing in ufuncs) while allowing disjoint slices (`x[50:] = x[:50]`) to run directly without temporaries. | DELIBERATE (safety) | Steps 05, 07, 20 |
| 2.19 | `matmul` with an incompatible `out=` batch shape | Rejected with a tagged `ValueError` from `copyto`. NumPy's rarer gufunc messages (`output operand requires a reduction`, `non-broadcastable output operand`) are not reproduced word for word. Core-dimension, read-only and cast errors match exactly. | NUMERIC (error text) | Step 14 |
| 2.20 | Array-valued `linspace` default dtype | Computes in float64. NumPy would infer `float16`/`float32`/`complex64` from same-typed array bounds. Passing `dtype=` explicitly matches NumPy. `geomspace` takes scalar bounds only. | SCOPE | Step 11 |
| 2.21 | Complex `floor_divide`/`remainder`/bitwise and complex `floor`/`ceil`/`trunc`/`cbrt`/`fabs`/`signbit`/`deg2rad`/`rad2deg` | Not supported, the same as NumPy. They raise NumPy's exact `TypeError`/`UFuncTypeError` text. | parity note | Steps 07, 08 |

---

## 3. v1 scope boundaries and v2 roadmap hooks

### 3.1 Supported dtypes (14)

`bool`, `int8`, `uint8`, `int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64`,
`float16`, `float32`, `float64`, `complex64`, `complex128`. The order is `DTypeCode` 0–13,
and the promotion and casting tables cover all 14×14 pairs.

### 3.2 Out of scope (tagged errors)

| Feature | v1 behaviour | Kind |
|---|---|---|
| `object`, `str`/`bytes`/`unicode`, `datetime64`, `timedelta64`, `void`/structured dtypes, `longdouble`/`clongdouble` | `TypeError: data type '…' not understood`, or a clear out-of-scope error at creation | SCOPE |
| Python ints outside the int64/uint64 range (which would need `object`) | Tagged `TypeError`/`OverflowError` | SCOPE |
| `sort(order=)`, structured `searchsorted` | Not available | SCOPE |
| Masked arrays, `recarray`, `numpy.char`, `numpy.matrix`, subclassing | Not available | SCOPE |
| Buffer protocol, `__array_interface__`, the CPython C-API | Not exposed (pure Mojo library) | SCOPE |

### 3.3 Execution model

| Topic | v1.3.1 (frozen `ABI_VERSION = 1`) | v1.4.0 / v2.0 hook |
|---|---|---|
| Threading | Single-threaded. SIMD kernels only, no `parallelize`. | **v2.0:** Split outer loops of `iteration.mojo`, `reduce.mojo`, and `linalg/` across workers (keeping A1 overlap staging serial) and replace `MOJITO_PRINT_*` `setenv`/`getenv` with a thread-safe `PrintContext`. |
| BLAS / LAPACK | Pure-Mojo BLIS AVX2/FMA Level-3 engine (`4×12` f64 ~55 GFLOP/s, `6×16` f32 ~113 GFLOP/s; matches single-threaded OpenBLAS through $N = 512$, 1.06× at $N = 1024$) + full LAPACK-grade `mojito.linalg` across 13 acyclic modules. Zero external C/Fortran dependencies. | **v2.0:** Optional OpenBLAS/MKL FFI binding behind `external_call` for very large matrices and multi-shift `DLAQR0` for `eig` at $N \ge 1024$, keeping the pure-Mojo kernels as default/fallback. |
| Sorting | **$O(n \log n)$ Introsort / Timsort / Heapsort** (`sort`/`argsort`), **$O(n)$ Introselect** with iterative BFPRT median-of-medians fallback (`partition`/`argpartition`), and **$O(1)$-extra-space** `searchsorted` (`sorter=None`). Timsort runs at **1.03×** of NumPy 2.5.5 at $N = 100,000$. | Optional AVX2 vectorized sorting network (`x86-simd-sort`-class) for contiguous `f32`/`f64`/`i32`/`i64` lanes in `quicksort`. |
| Vector transcendentals | Scalar libm (`exp`, `log`, trig, …) preserving ≤ 2 ULP accuracy. | **v2.0:** SLEEF-class vector-math kernels meeting ≤ 2 ULP for `exp`/`log`/`sin`/`cos`. |
| Warnings | None emitted. | **v2.0:** Process-wide warning callback (`ComplexWarning`, divide/invalid/overflow `RuntimeWarning`) plus an `errstate`-style context. |
| Modules | Shipped: core `mojito` (v1.0), `mojito.fft` + windows/`i0` (v1.1), `mojito.random` (v1.2), `mojito.linalg` (v1.3), hardening/SBO/sorting (v1.3.1), packed real + mixed-radix `2/3/5` FFT and `mojito.io` (v1.4.0). | **v2.0:** `mojito.polynomial`, multithreading, `PrintContext`, warnings, optional zlib acceleration, lazy `.npz`. |

### 3.4 Performance caveats (PERF)

| Workload | Status (v1.3.1) |
|---|---|
| `sort` (`kind="quick"`/`"heap"`) & `partition` ($N = 100,000$) | $O(n \log n)$ Introsort (5.51 ms `f64`, 4.93 ms `i64`), Heapsort (8.78 ms), and $O(n)$ Introselect (651 µs) — eliminating v1.3.0's $O(n^2)$ cliff by $> 1,000\times$. Scalar comparison loops are 3.7–13× slower than NumPy 2.5.5's AVX2 `x86-simd-sort` on contiguous numeric arrays; **Timsort (`kind="stable"`) matches NumPy C Timsort at 1.03×** (6.45 ms vs 6.27 ms; 104 µs on presorted arrays). |
| `exp` and other transcendentals | 1.6–4.8× slower than NumPy's SVML (2.6). |
| Small arrays (≈1k elements) | Improved to 1.3–1.7× slower than NumPy (2.3–3.2× for scalar-libm `exp`) after v1.3.1 inline SBO `ArrayMeta`. Parity or faster from ~100k elements up. |
| View creation (`transpose`, `slice`, `reshape`) | **1.59×–2.46× faster than NumPy** (54–75 ns vs NumPy 86–145 ns) via v1.3.1 inline SBO-6 `ArrayMeta` and zero-allocation view builders (improved from 205–400 ns in v1.0–v1.3.0). |
| `max` 1M f64 | 1.80× slower than NumPy. The SIMD select kernel preserves exact signed-zero tie and first-NaN rules (Step 15 §4). |
| Smooth-composite FFTs & `rfft`/`irfft` | Smooth non-pow2 lengths use Bluestein (5.5–13.8× vs pocketfft); `rfft`/`irfft` use full complex FFT (1.8–4.8×). Scheduled for **v1.4.0** (packed real FFT + mixed-radix `2, 3, 5`). |

Full measured comparison: [`benchmarks/results.md`](../benchmarks/results.md) (276/276 checksums match).

---

## 3.5 v1.1 FFT and window divergences (FFT-D1 … FFT-D12)

These entries cover `mojito.fft` (18 names), the five top-level windows and
public `i0`. All transforms were validated differentially against NumPy 2.5.5
within the §5.3 RMS-hybrid budgets; window and `i0` values match to ≈1e-13.

| ID | Divergence | Category | Rationale |
|---|---|---|---|
| FFT-D1 | No `longdouble`/`complex256`; `fft(longdouble)` unsupported | SCOPE | Mojito has 14 dtypes |
| FFT-D2 | Array-like Python lists/scalars are not accepted by transforms; use `mj.array(...)` | API | typed `NDArray` API, consistent with v1.0 |
| FFT-D3 | `fftfreq`/`rfftfreq` omit `device=`; CPU only | API | no device model |
| FFT-D4 | `s`/`axes` entries may not be `None` (deprecated NumPy 2.x form) | SCOPE | `List[Int]` cannot carry `None` |
| FFT-D5 | Python exception classes (`ZeroDivisionError`, `UFuncTypeError`, `AxisError`) become Mojo `Error` with the same textual prefix | ERROR | Mojo has no Python exception classes |
| FFT-D6 | FFT results are tolerance-equal, not bitwise-equal, to pocketfft | NUMERIC | different (but equally valid) butterfly order: radix-2 DIT for powers of two, Bluestein otherwise |
| FFT-D7 | `fftshift`/`ifftshift` accept an `NDArray`, not arbitrary array-like | API | same as FFT-D2 |
| FFT-D8 | `fftfreq(0)`/`rfftfreq(0)`/`d=0` raise a Mojo `Error` whose text is `ZeroDivisionError: division by zero`; NumPy raises the Python exception object | ERROR | FFT-D5 (the roadmap's earlier `ValueError` note was a typo; behaviour was probed against NumPy) |
| FFT-D9 | Exact output strides are matched for C/F/transposed/sliced representative cases, not every exotic view | MEMORY | values/dtype/shape are the parity contract; the K-order helper covers the common cases |
| FFT-D10 | No hidden plan cache; repeated calls rebuild twiddles | PERF | no mutable module globals in Mojo 1.2 |
| FFT-D11 | No multi-threading in v1.1 | PERF | matches v1.0 linalg; future work |
| FFT-D12 | `out=` shape validation checks every axis extent, so a mismatch on a non-transformed axis raises `ValueError: output array has wrong shape.` where NumPy's ufunc raises its broadcast message | ERROR | stricter, still `ValueError`; only message differs |

Benchmark-only nuance: FFT rows in `benchmarks/run_benchmarks.sh` compare the
sum-of-magnitudes checksum with a relative tolerance (`|tol:<rel>`); v1.0 rows
keep the exact string comparison.

---

## 3.6 v1.2 `mojito.random` divergences (RND-D1 … RND-D12)

These entries cover `mojito.random` (`default_rng`, `SeedSequence`,
`BitGenerator`, `PCG64`, `Philox`, `Generator`, and all 18 core methods).

| ID | Divergence | Category | Rationale |
|---|---|---|---|
| RND-D1 | No mutable module-global RNG (`np.random.seed`, `np.random.rand`, `RandomState`, `MT19937`). Always construct an explicit `Generator` via `default_rng(...)` or `Generator(PCG64/Philox(...))`. | API / SCOPE | Mojo 1.2 prohibits mutable module globals; NumPy itself deprecates the legacy global API in favor of `default_rng`. |
| RND-D2 | Scalar draws (`size=None` with scalar parameters) return a **0-D `NDArray`** with the exact requested `dtype` (including `float32` for `random(None, dtype=float32)`). | API | Consistent with Mojito Divergence 1.1 (`NDArray` everywhere; preserves `float32` without Python float64 boxing). |
| RND-D3 | Typed inputs: parameters accept Mojo scalars (`Int`/`UInt64`/`Float64`), `List[Int]` for `size`, or `NDArray` for array-valued parameters / `p` / `a`. Arbitrary Python nested sequences are not accepted; convert with `mj.array(...)`. | API | Matches Mojito v1.0/v1.1 typed API (`FFT-D2`). |
| RND-D4 | State serialization uses typed value structs (`PCG64State`, `PhiloxState`, `SeedSequenceState`) with `.state()` / `.set_state(...)` instead of Python `dict` / `pickle`. | API | Mojo has no dynamic heterogeneous `dict` or Python `pickle`; all fields match NumPy 2.5.5 1-to-1. |
| RND-D5 | Arbitrary-precision Python bigints (`> 2^64`) are replaced by fixed-width Mojo types: `UInt128` (or `(lo, hi)` pair) for `PCG64.advance`, `List[UInt64]` (length 4 / 2) for `Philox` 256-bit `counter`/`advance` and 128-bit `key`, and `List[UInt64]`/`List[Int]` for multi-word `SeedSequence` entropy. | API | Fixed-width Mojo integers; 128-bit and 256-bit overloads preserve full range parity. |
| RND-D6 | `integers` full-width `uint64` exclusive bound `2**64` cannot be passed as a `UInt64`; pass `high=UInt64.MAX` with `endpoint=True` (identical bit stream and range `[0, 2^64-1]`). Similarly for `int64` exclusive `2**63`, use `high=Int64.MAX, endpoint=True`. | API | Fixed 64-bit integer arguments cannot represent `2**64` or `2**63` in signed `Int64`. |
| RND-D7 | `Generator.bytes(length)` returns `List[UInt8]` and raises `ValueError: negative dimensions are not allowed` for `length < 0`. NumPy 2.5.5 wraps `bytes(-1)` to 3 bytes and `bytes(-4)` to `b''`. | DELIBERATE (safety) | Eliminates an unsigned-wrap bug in NumPy's Cython wrapper; consistent with Mojito safety divergences (2.14–2.16). |
| RND-D8 | Python exception classes (`ValueError`, `TypeError`, `AxisError`, `IndexError`, `OverflowError`) become Mojo `Error` with identical class-name prefix and message body. | API | Consistent with Mojito Divergence 1.5 and `FFT-D5`. |
| RND-D9 | `BitGenerator` omits CPython-only FFI attributes (`ctypes`, `cffi`, `capsule`, `lock`, `__reduce__`). | SCOPE | Pure Mojo library; single-threaded v1.2 execution model. |
| RND-D10 | Secondary distributions beyond the v1.2 core 18 methods (`multivariate_normal`, `dirichlet`, `multinomial`, `geometric`, `laplace`, `logistic`, `lognormal`, `gumbel`, `pareto`, `power`, `rayleigh`, `triangular`, `wald`, `weibull`, `vonmises`, `zipf`, `f`, `standard_cauchy`, `standard_t`, `noncentral_*`, `negative_binomial`, `logseries`, `hypergeometric`) and alternate bit generators (`PCG64DXSM`, `SFC64`, `MT19937`) are deferred. | SCOPE | Focused v1.2 deliverable; `multivariate_normal` depends on v1.3 `mojito.linalg`. |
| RND-D11 | Complex distributions (`gamma`, `beta`, `binomial`, `poisson`, weighted `choice(replace=False)`) follow NumPy's exact algorithms and libm calls, matching NumPy bit-for-bit on scalar paths or within ≤ 2 ULP / exact statistical equivalence where intermediate float contraction or RNG consumption differs in rare tail paths. Bit-exact parity is guaranteed and fixture-pinned for `SeedSequence`, `PCG64`, `Philox`, `random`, `uniform`, `standard_normal`, `normal`, `standard_exponential`, `exponential`, `integers`, `bytes`, `shuffle`, `permutation`, `permuted`, and unweighted `choice(replace=True)`. | NUMERIC | Separates guaranteed bitwise-identical streams from complex rejection samplers while keeping all core bulk streams bit-exact. |
| RND-D12 | Single-threaded SIMD execution in v1.2; no background thread pool. Multi-stream parallelism is exposed explicitly via `SeedSequence.spawn()` / `Generator.spawn()` / `BitGenerator.jumped()`. | PERF | Matches v1.0/v1.1 execution model (`std` has no `parallelize`). |

---

## 3.7 v1.3 `mojito.linalg` divergences (LA-D1 … LA-D12)

These entries cover `mojito.linalg` (all 31 functions in `numpy.linalg.__all__`
plus backwards-compatible `dot`, `qr_r`, `qr_raw`, and 7 typed return structs).

| ID | Divergence | Category | Rationale |
|---|---|---|---|
| LA-D1 | Static return types for `qr` and `svd`: `qr(a, mode="reduced"\|"complete")` returns `QRResult(Q, R)`; `mode="r"` is `qr_r(a) -> NDArray`; `mode="raw"` is `qr_raw(a) -> QRRawResult(h, tau)` (deprecated `"full"`/`"economic"` modes are omitted). `svd(a, full_matrices, hermitian)` always returns `SVDResult(U, S, Vh)`; `compute_uv=False` is `svdvals(a, hermitian=...) -> NDArray`. | API | Mojo functions have a single static return type; splitting mode-dependent return shapes avoids dynamic union boxing and matches Array API (`svdvals`). |
| LA-D2 | Typed result structs instead of Python `NamedTuple` / tuples: `SlogdetResult`, `QRResult`, `QRRawResult`, `SVDResult`, `EigResult`, `EighResult`, `LstsqResult` expose identical field names (`Q`/`R`, `U`/`S`/`Vh`, `eigenvalues`/`eigenvectors`, `sign`/`logabsdet`, `x`/`residuals`/`rank`/`s`) with `LstsqResult.rank` as Mojo `Int` (NumPy returns `np.int32` scalar). | API | Mojo has no Python `NamedTuple`; field names match NumPy 2.5.5 1-to-1. |
| LA-D3 | `LinAlgError:` message prefix on Mojo `Error`: Python's `numpy.linalg.LinAlgError` subclass of `ValueError` becomes a Mojo `Error` prefixed with `"LinAlgError: "` (and `ValueError:`, `TypeError:`, `AxisError:` for non-linalg validation errors). | API | Consistent with Divergence 1.5, `FFT-D5`, and `RND-D8`. |
| LA-D4 | 0-D `NDArray` for scalar outputs: `det`, `slogdet` components, `norm`/`vector_norm`/`matrix_norm`, `cond`, `matrix_rank` (for 0D/1D/2D), `trace`, `vecdot`, `tensordot` (full contraction) return 0-D `NDArray`s rather than Python floats/ints. | API | Consistent with Mojito Divergence 1.1, 1.14, and `RND-D2`. |
| LA-D5 | Typed `NDArray` inputs & explicit `ord`/`p` overloads: functions accept `NDArray` (not arbitrary nested Python lists); polymorphic `ord`/`p` arguments use explicit `Int`, `Float64`, and `String` overloads; `pinv`'s 3-state `rtol=None` Array-API default uses `rtol_auto=True` (since Mojo `Optional[Float64]` has 2 states). | API | Consistent with `FFT-D2` and `RND-D3`; avoids Python dynamic typing and sentinel collisions with negative floats. |
| LA-D6 | Decomposition results are tolerance-equal and sign/phase-invariant, not bitwise-identical to OpenBLAS/LAPACK: factorizations (`qr`, `svd`, `eig`, `eigh`) are mathematically unique only up to column sign/unit-modulus phase flips (and arbitrary orthonormal rotations within repeated singular/eigenvalue subspaces, plus unordered eigenvalues in `eig`/`eigvals`). Exact mathematical residuals and canonicalized comparisons are verified. | NUMERIC | Pure-Mojo AVX2/FMA blocked algorithms differ in floating-point contraction order from OpenBLAS/LAPACK reference binaries, consistent with `FFT-D6`. |
| LA-D7 | Working precision for `float32`/`complex64` inputs: `_blas_level3` (`matmul`/`dot`/`vecdot`), `_norms`, `_lu` (`solve`/`inv`/`det`/`slogdet`), `_cholesky`, and `_qr` execute natively in `Float32`/`Complex64` AVX2 (8-wide FMA, 2× throughput; `slogdet` accumulates `log` in `Float64`), matching LAPACK `S*`/`C*` precision. Iterative spectral solvers (`_eig`, `_svd`, `lstsq`, `pinv`, `matrix_rank`, `cond`) promote `f32→f64` / `c64→c128` internally and cast back to `f32`/`c64`, matching NumPy 2.5.5's `_commonType` convergence and `rcond` cutoff semantics. | NUMERIC / PERF | Captures full 2× AVX2 `float32` speedup on BLAS-3/LU/Cholesky/QR while preserving exact NumPy 2.5.5 `f32` rank-deficiency & convergence parity on SVD/eigensolvers. |
| LA-D8 | Overflow-safe Euclidean/Frobenius norm scaling: `norm`/`vector_norm`/`matrix_norm` runs a single-pass AVX2 sum-of-squares fast path, and automatically re-runs a max-scaled pass if intermediate sum-of-squares overflows to `inf` or underflows to `0` on non-zero input, preventing spurious overflow/underflow on values near $10^{\pm 200}$. | NUMERIC | Strict numerical improvement over naive `dot(x, x)` on extreme scales; matches NumPy within ≤ 2 ULP on normal inputs. |
| LA-D9 | No Python `RuntimeWarning` emission: singular `det`/`slogdet`, `0/0` in `cond`, and `NaN` propagations produce exact NumPy values without emitting `RuntimeWarning` (no `np.errstate`). | SCOPE | Consistent with Divergence 1.6. |
| LA-D10 | `mojito.trace` vs `mojito.linalg.trace` default axes: top-level `mojito.trace` and `NDArray.trace` preserve NumPy's `(axis1=0, axis2=1)` default; `mojito.linalg.trace` defaults to Array-API `(axis1=-2, axis2=-1)` while still accepting explicit 6-arg positional calls (`offset, axis1, axis2, dtype, out`) for backwards compatibility with Step 14 tests. `mojito.linalg.dot` also remains re-exported for backwards compatibility. | API | Matches NumPy 2.5.5's split between `np.trace` and `np.linalg.trace` without breaking existing `mojito.linalg` imports. |
| LA-D11 | Single-threaded pure-Mojo execution (no OpenBLAS/MKL FFI, no thread pool): all decompositions run single-threaded on AVX2/FMA SIMD. | PERF | Consistent with Divergence 3.3, `FFT-D11`, and `RND-D12`; Mojo 1.2 `std` has no `parallelize`. |
| LA-D12 | No `np.matrix` subclass wrapping or `object`/`longdouble` dtypes: returns plain `NDArray`; `float16` raises NumPy's exact `TypeError` in LAPACK routines and works in non-LAPACK routines. | SCOPE | Consistent with §3.2 of `KNOWN_DIVERGENCES.md`. |

---

## 3.8 v1.4 FFT divergences (FFT-D13 … FFT-D18)

These entries cover the packed real transforms (`rfft`/`irfft`/`hfft`/`ihfft`),
the mixed-radix `2/3/5` engine, and the routing changes. The v1.1 FFT-D1..D12
entries remain in force.

| ID | Divergence | Category | Rationale |
|---|---|---|---|
| FFT-D13 | Packed real transforms are used only for **even `n`**. For odd `n`, `rfft` runs the full (mixed-radix or Bluestein) complex kernel on the real line and truncates to `(n+1)//2` bins; `irfft`/`hfft` rebuild the full Hermitian spectrum and run the complex inverse. | PERF / SCOPE | A half-length complex packing requires an even split. Odd-`n` real kernels need two different sub-FFT lengths `(n+1)/2` and `(n-1)/2`; the extra complexity is deferred. Results match NumPy within the existing tolerance; the odd path does about 2× the arithmetic of a dedicated odd real kernel. |
| FFT-D14 | Mixed-radix routing covers **5-smooth** lengths `n = 2^a 3^b 5^c`; lengths with a prime factor > 5 (including primes) use Bluestein. NumPy's pocketfft uses a generic mixed-radix with larger radices. | NUMERIC / PERF | Radix-2/3/5 covers the common DSP sizes and the benchmark smooth set. General radices (7, 11, …) add table/code complexity with little v1.4 benefit. Results are tolerance-equal, not bitwise (FFT-D15). |
| FFT-D15 | FFT results remain **tolerance-equal**, not bitwise-equal, to pocketfft. Packed unpacks and mixed-radix butterflies change the floating-point summation order. | NUMERIC | Consistent with FFT-D6. The differential fixtures use the existing RMS-hybrid budgets; DC/Nyquist real components are stored as `+0.0` imaginary like NumPy. |
| FFT-D16 | No plan cache: twiddles, factor tables, and mixed-radix scratch are rebuilt per call. | PERF | Mojo 1.2 has no mutable module globals; consistent with FFT-D10. |
| FFT-D17 | Single-threaded execution; no parallel FFT. | PERF | Consistent with FFT-D11 and the v1.x execution model; v2.0 work. |
| FFT-D18 | `rfft`/`irfft`/`hfft`/`ihfft` keep the v1.3.1 `out=` shape/dtype/writeability contract; `hfft`/`ihfft` fuse the Hermitian conjugation into gather/scatter, so no extra full-size temporary is allocated. | API | No public signature change; `out=` may alias the input because the full line is gathered into scratch before scattering. |

---

## 3.9 v1.4 binary I/O divergences (IO-D1 … IO-D12)

`mojito.io` implements NumPy's `.npy` and `.npz` containers for the 14 supported
dtypes. `.npy` output is byte-identical to NumPy 2.5.5 for every fixture
(14 dtypes × shapes × C/F order); `.npz` output is behavior-compatible and is
validated by loading it back with NumPy 2.5.5 and `zipfile.ZipFile.testzip()`.
`tests/io_cross_oracle.sh` runs both directions against the NumPy oracle.

| ID | Divergence | Category | Rationale |
|---|---|---|---|
| IO-D1 | Path-only API (`String` paths); no file-like objects, `mmap_mode`, `fix_imports`, `encoding`, or `max_header_size` keyword parameters. `save` appends `.npy` when needed, and `load` sniffs the magic bytes instead of trusting the extension. | API | Mojo 1.2 has no Python file protocol; typed paths keep the surface small. |
| IO-D2 | `load` returns a typed `LoadResult`, not a Python union/dict: `.is_npz()`, `.array()` for `.npy`, `.npz()` for `.npz`. | API | Mojo has no dynamic union; the accessors are explicit and type-checked. |
| IO-D3 | `.npz` loading is eager: every member is decompressed/parsed at `load` time, unlike NumPy's lazy `NpzFile`. | PERF / MEMORY | Simpler ownership and no open file handle; large archives use more peak memory. |
| IO-D4 | `savez`/`savez_compressed` take parallel `List[NDArray]`/`List[String]` arguments instead of Python `*args`/`**kwds`; default names are `arr_0..`; duplicate/collision errors use tagged `ValueError` with adjusted text. On read, duplicate archive member names are deduplicated: the first occurrence fixes the position and the last value wins, matching NumPy's dictionary lookup semantics. | API | Mojo lacks Python keyword-argument dictionaries; the typed lists cover the same use cases. |
| IO-D5 | `.npz` writing is behavior-compatible, not byte-identical: fixed 1980-01-01 DOS timestamp, ZIP32 for small members, ZIP64 only when needed, no unconditional `force_zip64`. NumPy/`zipfile` read the output. | DELIBERATE | Deterministic output and simpler headers; the `.npz` format does not require byte identity. |
| IO-D6 | `.npz` reading supports ZIP32/ZIP64, STORED/DEFLATED, data descriptors, UTF-8 and ASCII names, and ignores unknown extra fields. Encrypted entries, methods other than 0/8, and non-ASCII CP437 names raise tagged errors. | SCOPE | Covers NumPy-written archives; exotic ZIP features are out of v1.4 scope. |
| IO-D7 | The pure-Mojo DEFLATE compressor uses fixed Huffman + greedy LZ77; `savez_compressed` ratios are lower than zlib level 6 and speed differs. On the 4×1,048,576 periodic `f64` benchmark arrays the archive is **566,435 B vs zlib's 269,388 B (2.10×)**, wall time is 1.04× zlib. The decompressor supports stored/fixed/dynamic Huffman, so NumPy-written archives load. | PERF | zlib FFI is not viable under `mojo run`; fixed Huffman is correct and compact to implement. Dynamic-Huffman compression is a v2.0 optimization. |
| IO-D8 | The `.npy` writer is byte-identical to NumPy 2.5.5 for the 14 dtypes/orders/shapes; the reader supports v1/v2/v3, little-endian/native/`\|` descriptors. Big-endian `>`, structured, and object descriptors raise tagged errors. | SCOPE | Mojito is native little-endian with 14 scalar dtypes; unsupported descriptors fail loudly rather than misinterpreting bytes. |
| IO-D9 | The `.npy` reader enforces `MAXDIMS = 64`, `max_header_size = 10000`, non-negative shapes, and a checked `product(shape)*itemsize`; oversized/malformed headers raise before allocation. | DELIBERATE (safety) | Prevents overflow/OOM on hostile files; NumPy has the same rank/header limits. |
| IO-D10 | File I/O errors are Mojo `Error` with `Failed to open file '...': ...`, not Python `FileNotFoundError`/`OSError` exception objects. | ERROR | Mojo's `FileHandle` error model; the text is clear and stable. |
| IO-D11 | No `allow_pickle`/object dtype: `\|O` descriptors raise NumPy's "This file contains pickled (object) data…" message; arbitrary garbage at the start of a file raises the same pickled-data error. | SCOPE (safety) | Matches NumPy's default `allow_pickle=False`; avoids executing pickles. |
| IO-D12 | `.npz` non-`.npy` members are exposed via `raw(key)` as `List[UInt8]` (matching NumPy's raw-bytes behavior); `get(key)` raises a tagged error for raw members. Arrays returned by `NpzFile.get` share the archive's buffers; call `.copy()` before mutating. | API | Typed access without Python's dynamic return types; shallow handles match Mojito's `ImplicitlyCopyable` array model. |

---

## 4. Toolchain notes (not user-visible behaviour)

* The bundled `mojo format` (Mojo 1.2.0) cannot parse `where` as an identifier, nor
  `if out and …`. Files that use `where` are formatted with a temporary
  `where → where_mask` rename and restore. `out` guards are written `if dtype and out:`.
* Mojo 1.2 frees values as soon as their last use is reached (ASAP destruction). Raw buffer
  pointers are never held past the last use of their owning `NDArray` or scratch buffer.
  `src/mojito/memory.mojo` provides a zero-cost `keep_alive[T](imm value: T)` helper that
  anchors owner lifetimes across raw-pointer loops.
* `tests/run_asan_smoke.sh` verifies memory safety via `mojo build -O3 --sanitize address`
  (plus `-O1 --sanitize address` on `test_memory_safety.mojo`). Two Mojo 1.2 stdlib ASan
  caveats are handled there: `-O0 --sanitize address` triggers an internal 0-byte store
  abort inside `std::utils::variant::Variant.__init__[_NoneType]` during `TestSuite`
  reporting (and consumes > 4 GiB RAM on large imports), and `ASAN_OPTIONS=detect_container_overflow=0`
  is set to avoid false positives from stdlib `List` inline-capacity instrumentation.
* Fixtures are specific to the oracle host (x86-64 AVX2, glibc libm). Regenerate them with
  `tests/gen_fixtures.py` when moving to another ISA or libm.

---

*End of KNOWN_DIVERGENCES.md*
