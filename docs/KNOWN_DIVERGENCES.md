# Known Divergences — `mojito` v1.1.0 vs. NumPy 2.5.5

**Oracle:** NumPy 2.5.5 / CPython 3.14.0, x86-64 Linux (AVX2)
**Port:** `mojito` v1.1.0 on Mojo 1.2.0
**Audited:** 2026-12-09 (v1.1 FFT/windows audit; v1.0 registry audited 2026-12-07)

This is the consolidated registry of every known difference between the port and
NumPy. Anything **not** listed here is expected to match NumPy exactly: dtype,
shape, strides, offsets, flags, raw bytes, and error text, as checked by
17,886 differential fixture cases in `tests/fixtures/`.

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
| 1.20 | Print options are module state | Stored in process environment variables (`MOJITO_PRINT_*`), because Mojo 1.2 has no mutable module globals. `get_/set_/reset_printoptions` work normally. `formatter=` and `legacy=` are not ported. | API / SCOPE | Step 12 |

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
| 2.12 | `partition` / `argpartition` | Implemented by **fully sorting** each lane. Every `kth` element is correct and the partition rule (`<=` on the left, `>=` on the right) holds. The order of the other elements can differ from NumPy's introselect permutation, which NumPy leaves unspecified. | NUMERIC | Step 14 |
| 2.13 | `sort` tie order for `kind="quicksort"`/`"heapsort"` | Every `kind` uses a stable sort. NumPy leaves the tie order unspecified for these kinds, so this is valid. Only `stable`/`mergesort` tie order is pinned by fixtures. | NUMERIC | Step 14 |
| 2.14 | `searchsorted(..., sorter=)` out-of-range sorter values | Raises a tagged `IndexError`. NumPy does not check bounds here (undefined behaviour). | DELIBERATE (safety) | Step 14 |
| 2.15 | `as_strided` | Validates the view's byte bounds against the buffer and raises NumPy's own out-of-bounds message. NumPy's unchecked default can create views outside the allocation. | DELIBERATE (safety) | Step 10 |
| 2.16 | `unsafe_from_span` | Rejects geometry that would read outside `[0, nbytes)`. The caller must keep the span alive. | DELIBERATE (safety) | Steps 02, 11 |
| 2.17 | `where=` mask dtype | Requires a safe cast to `bool` and reproduces NumPy's exact safe-cast error. Truthy integer masks are rejected, as in NumPy. | NUMERIC (parity note) | Step 08 |
| 2.18 | Same-buffer overlap detection (`out=`, `copyto`, assignment) | Compares buffer identity plus offset and strides (A1). Two different `Buffer`s that alias the same memory through `unsafe_from_span` are not detected. | DELIBERATE | Steps 05, 07 |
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

| Topic | v1 | v2 hook |
|---|---|---|
| Threading | Single-threaded. SIMD kernels only, no `parallelize`. | Split the outer loops of the iteration engine (`src/mojito/iteration.mojo`), the reduction drivers (`reduce.mojo`) and the matmul row loop (`linalg.mojo`) across workers. A1 overlap staging must stay serial. |
| BLAS | Pure-Mojo register-blocked i-k-j `matmul`/`dot`. f64 256² takes 1.80 ms, which is 2.7–2.9× slower than single-threaded OpenBLAS (f32: 4.4×). | Optional OpenBLAS/MKL binding behind `external_call`, selected for contiguous f32/f64 inputs above a size threshold. Keep the pure-Mojo kernel as the fallback, because it fixes the per-element addition order used by the fixtures. |
| Sorting | Stable insertion sort: **O(n²) per lane** (see 3.4). | O(n log n) stable merge sort (or timsort) for `sort`/`argsort`, and introselect for `partition`. A stable sort gives byte-identical output for the stable kinds, so the existing fixtures still apply. |
| Vector transcendentals | Scalar libm (`exp`, `log`, trig, …). | A vector-math library that meets ≤ 2 ULP (SLEEF-class) for `exp`/`log`/`sin`/`cos`. |
| Warnings | None emitted. | A process-wide warning callback (`ComplexWarning`, divide/invalid/overflow `RuntimeWarning`) plus an `errstate`-style context. |
| Modules | `mojito.fft` (18 transforms/helpers) and the top-level windows are implemented in v1.1.0. `numpy.random`, `numpy.polynomial`, and `numpy.linalg` decompositions (`inv`, `solve`, `eig`, `svd`, …) are deferred. | New sibling modules under `src/mojito/` built on `NDArray` + `iteration.mojo`. Most important next: random number generation and an STFT. |

### 3.4 Performance caveats (PERF)

| Workload | Status |
|---|---|
| `sort`/`argsort`/`partition`/`argpartition` | O(n²) insertion sort per lane. Fine up to a few thousand elements per lane, slow on large lanes (timings in the Step 16 log). Results are correct. |
| `exp` and other transcendentals | 1.5–4.7× slower than NumPy's SVML (2.6). |
| Small arrays (≈1k elements) | 2–3× slower than NumPy. Fixed per-call overhead dominates at this size. Parity or better from about 100k elements up. |
| View creation | 2.0–2.7× slower than NumPy (still about 200–400 ns), because metadata takes more small allocations (`ArrayMeta`, `IndexPlan`) than NumPy's single block. |
| `max` 1M f64 | 2.3× slower than NumPy. The SIMD select kernel keeps exact signed-zero tie and first-NaN rules (Step 15 §4). |

Full measured comparison: [`benchmarks/results.md`](../benchmarks/results.md) (89/89 checksums match).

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

## 4. Toolchain notes (not user-visible behaviour)

* The bundled `mojo format` (Mojo 1.2.0) cannot parse `where` as an identifier, nor
  `if out and …`. Files that use `where` are formatted with a temporary
  `where → where_mask` rename and restore. `out` guards are written `if dtype and out:`.
* Mojo 1.2 frees values as soon as their last use is reached (ASAP destruction). Raw buffer
  pointers are never held past the last use of their owning `NDArray`. Hot loops re-read
  `arr._buffer[].ptr` or keep the owner alive explicitly (Steps 02, 10, 11).
* Fixtures are specific to the oracle host (x86-64 AVX2, glibc libm). Regenerate them with
  `tests/gen_fixtures.py` when moving to another ISA or libm.

---

*End of KNOWN_DIVERGENCES.md*
