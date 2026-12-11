# Mojo 1.2 SDK Limitations — Living Watchlist (`MOJO-L1` … `MOJO-L12`)

**Status:** LIVING REFERENCE · **SDK baseline:** Mojo 1.2.0 (`2016d0cd`), Linux x86-64 (AVX2/FMA3, glibc libm)
**Applies to:** `mojito` **v1.0.0 → v1.4.0** (`ABI_VERSION = 1`, frozen) · **Last verified:** 2026-12-11
**Owner:** Mojito core · **Companion registry:** [`KNOWN_DIVERGENCES.md`](KNOWN_DIVERGENCES.md)
**Verbatim mirror:** [`agent_handoff/MOJO_SDK_LIMITATIONS.md`](../../agent_handoff/MOJO_SDK_LIMITATIONS.md)
**Link note:** relative links are canonical to `mojito_version/docs/`; the `agent_handoff/` mirror is byte-for-byte identical, so its links resolve against this canonical location.
**Scope:** language, compiler, formatter, precompiler, sanitizer, and stdlib constraints — **not** Mojito defects.

---

## 1. Why this document exists

Every non-obvious shape in Mojito's source — the single 3,910-line `array.mojo`, the
POSIX `MOJITO_PRINT_*` environment variables, the pure-Mojo DEFLATE codec, the custom
Introsort/Timsort/Introselect, the `SBO_NDIM = 6` inline metadata, the `keep_alive(...)`
anchors — exists because Mojo 1.2 (`2016d0cd`) does not yet provide the primitive that
would make the obvious implementation possible.

This file is the **actionable SDK-upgrade watchlist** for those constraints. It is written
so that a future maintainer can:

1. Re-run one 5-line probe per limitation after an SDK bump.
2. Flip the status from `OPEN` to `RESOLVED` with evidence.
3. Execute the documented upgrade action without re-discovering the constraint.
4. Keep `mojito`'s public API and `ABI_VERSION = 1` stable while doing so.

Nothing here changes user-visible NumPy parity. The numeric/API consequences are tracked
separately in `KNOWN_DIVERGENCES.md`; this document tracks the **SDK cause**.

---

## 2. Status legend

| Status | Meaning |
|---|---|
| **OPEN** | Reproduced on `2016d0cd`; the workaround is still required. |
| **PARTIAL** | The original wording was too broad or one sub-item is resolved; the remaining constraint is still `OPEN`. |
| **RESOLVED** | The probe now passes; delete the workaround and re-run the full gates. |
| **WONTFIX** | Permanent Mojito design choice (safety, ABI, or scope), not SDK-gated. |

**Rule:** a status may only move to `RESOLVED` with a captured probe output, a green
`mojo precompile`, and the full test/ASan/benchmark gates. Update the changelog in §9.

---

## 3. Probe harness

All probes are intentionally tiny and run outside the repository:

```bash
export MOJO=/home/ghassen/mojo/mojo_sdk/.venv/bin/mojo
mkdir -p /tmp/opencode/mojo-sdk-probes
cd /tmp/opencode/mojo-sdk-probes
# write pN_*.mojo from §5, then:
$MOJO run pN_*.mojo
```

For formatter/precompiler/sanitizer probes, use the shell snippets in the corresponding
entries. **Never** run `mojo format` directly on `src/mojito/` to test a quirk — copy the
file to `/tmp/opencode/` first, because `mojo format` rewrites in place.

**Expected-failure discipline:** a probe "passes" (limitation still present) when it fails
for the **documented** reason. A syntax typo, a missing `raises`, or a linker-path problem
is not evidence. Each entry records the exact diagnostic observed on 2026-12-11.

---

## 4. Summary watchlist (`MOJO-L1` … `MOJO-L12`)

| ID | Mojo 1.2 Limitation | Affected Mojito Files | Current Workaround | Upgrade Action When Supported | 5-Line SDK Probe |
|---|---|---|---|---|---|
| **MOJO-L1** | No `std` thread pool / `parallelize`; user code is single-threaded (`mojo -j` parallelizes compiler codegen only). | `iteration.mojo`, `reduce.mojo`, `ufunc/core.mojo`, `linalg/_blas_level3.mojo`, `fft/_execute.mojo`, `random/_generator.mojo` (`FFT-D17`, `LA-D11`, `RND-D12`). | Serial outer loops kept splittable; SIMD-only kernels; explicit `SeedSequence.spawn()` / `jumped()` streams. | Replace serial outer loops with `parallelize`; keep A1 overlap staging serial; re-run 233/233 tests + 276/276 checksum benchmarks. | <code>from std.algorithm import parallelize<br>def main():<br>&nbsp;&nbsp;parallelize[work](0, 8)<br>def work(i: Int): print(i)</code> |
| **MOJO-L2** | No mutable module-level globals; only `comptime` constants. | `printing.mojo` (`MOJITO_PRINT_*`), `fft/_plan.mojo`, `fft/_execute.mojo`, `random/_generator.mojo`, `ufunc/core.mojo`. | POSIX `setenv`/`getenv` env vars; per-call FFT twiddles; explicit `default_rng()`; `comptime STRICT_INT_DIV_ZERO`. | Add a global `PrintContext` with atomic guard; add FFT plan/twiddle cache; keep explicit RNG as the public API. | <code>var GLOBAL: Int = 0<br>def main():<br>&nbsp;&nbsp;GLOBAL += 1<br>&nbsp;&nbsp;print(GLOBAL)</code> |
| **MOJO-L3** | `external_call` JIT-resolves direct symbols only; `-Xlinker -lz` is ignored by `mojo run`; `dlopen`/`dlsym` work but there is no first-class indirect call. | `io/_deflate.mojo`, `io/_inflate.mojo`, `io/_zip.mojo`, `io/_npz.mojo`, `linalg/_blas_level3.mojo`, `linalg/_common.mojo`, `ufunc/unary.mojo`, `printing.mojo` (`IO-D7`). | Pure-Mojo DEFLATE (fixed Huffman + greedy LZ77); direct libm `external_call`; no runtime OpenBLAS/MKL; no warning callbacks. | Optional zlib acceleration behind a build flag; OpenBLAS/MKL FFI; `errstate`-style warning hook. | <code>from std.ffi import external_call<br>def main():<br>&nbsp;&nbsp;print(external_call["compressBound", UInt64](UInt64(1024)))<br># mojo run -Xlinker -lz probe.mojo</code> |
| **MOJO-L4** | A single `struct`'s methods cannot be split across files; no extension methods. | `array.mojo` (`NDArray`), `meta.mojo` (`ArrayMeta`), `io/_npz.mojo` (`NpzFile`, `LoadResult`), plus free-function helpers in `shape.mojo`, `indexing.mojo`, `creation.mojo`. | Keep ~2,520 LOC of `NDArray` methods in one 3,910-line `array.mojo`; helpers are free functions taking `NDArray`. | Split into `array/core.mojo`, `array/indexing.mojo`, `array/reduce.mojo`, …; preserve `ABI_VERSION = 1` and the import DAG. | <code>struct A:<br>&nbsp;&nbsp;var x: Int<br>def A.get_x(self) -&gt; Int:<br>&nbsp;&nbsp;return self.x</code> |
| **MOJO-L5** | No dynamic/open unions or `NamedTuple`; only monomorphic typed variadics (`*args: T`, `var **kw: T`), not Python `**kwds`. | `linalg/_common.mojo` (`SVDResult`, `QRResult`, `EigResult`, …), `io/_npz.mojo` (`LoadResult`, `NpzFile`), `linalg/_norms.mojo` (`ord`/`p` overloads), `random/*` state structs (`RND-D4`). | Typed result structs; explicit `Int`/`Float64`/`String` overloads; parallel `List[NDArray]`/`List[String]` arguments in `savez`; typed state structs. | Adopt `NamedTuple`/union returns; add heterogeneous `savez(**kwds)`; keep the typed structs as compatibility aliases. | <code>from std.collections import NamedTuple<br>def main():<br>&nbsp;&nbsp;var p = NamedTuple(x=1, y=2)<br>&nbsp;&nbsp;print(p.x)</code> |
| **MOJO-L6** | No Python file-like protocol and no `mmap`; `FileHandle` has no `tell()`/size, and its `Span[UInt8]` views die at the next read. | `io/_file.mojo`, `io/_npy.mojo`, `io/_npz.mojo`, `io/__init__.mojo`, `memory.mojo` (`IO-D1`, `IO-D3`, blueprint `IO-D14`). | Path-only `BinaryFile` with a manually tracked `offset`; eager `.npz` loading; owned `List[UInt8]` scratch; every array copied into an owned buffer. | Add `mmap_mode`, lazy `NpzFile`, and file-like `load`/`save`; keep the path API as the default. | <code>from std.io.file import FileHandle<br>def main() raises:<br>&nbsp;&nbsp;var f = FileHandle("/tmp/probe.bin", "r")<br>&nbsp;&nbsp;print(f.mmap())</code> |
| **MOJO-L7** | ASAP destruction: raw `Pointer` / `data_ptr()` accesses do not extend the owner's lifetime. | `memory.mojo`, `array.mojo`, `sorting.mojo`, `shape.mojo`, `creation.mojo`, `reduce.mojo`, `fft/*`, `linalg/_common.mojo` (`ScratchBuf`, `IntScratch`), `io/_file.mojo`, `io/_deflate.mojo`, `io/_inflate.mojo`. | `keep_alive(owner)` after every raw-pointer loop; `Deinitable`/`Movable` `ScratchBuf`/`IntScratch`; owned `List[UInt8]` I/O scratch (`ScratchBytes` was not shipped); explicit `_ = arr.size()` anchors. | If raw pointers become tracked, remove `keep_alive`; retain RAII scratch; keep the ASan destructor-canary suite. | <code>struct C(Deinitable):<br>&nbsp;&nbsp;var x: Int<br>&nbsp;&nbsp;def __init__(out self): self.x = 0<br>&nbsp;&nbsp;def __deinit__(deinit self): print("destroyed")<br>def main(): _ = C(); print("after ctor")</code> |
| **MOJO-L8** | Missing std primitives: `InlineArray`, `List.sort`, `FileHandle.tell()`. | `meta.mojo` (SBO), `sorting.mojo` (Introsort/Timsort/Heapsort/Introselect), `io/_file.mojo` (manual offset), `array.mojo`, `linalg/_eig.mojo`, `linalg/_svd.mojo`. | `Array[Int, 6]` inline SBO (`SBO_NDIM = 6`); custom Introsort/Timsort/Introselect; `BinaryFile.offset`. | Migrate SBO to `InlineArray` if layout-compatible; use `List.sort` only if NaN/tie semantics match NumPy; simplify `BinaryFile` with `tell()`. | <code>from std.collections import List<br>def main():<br>&nbsp;&nbsp;var xs = List[Int](); xs.append(2); xs.append(1)<br>&nbsp;&nbsp;xs.sort()</code> |
| **MOJO-L9** | `mojo format` cannot parse `where` as an identifier or a leading `if out and ...`; the historical inline-conditional `var` quirk no longer reproduces on `2016d0cd`. | `array.mojo` (`imm where:` reduce methods), `__init__.mojo`, `ufunc/*`, `reduce.mojo`, `linalg/*`, `io/*`. | Temporary `where → where_mask` rename + restore; `if dtype and out:` guard ordering; defensive explicit `if`/`else` for risky initializers. | Add `mojo format` idempotence to CI; delete the rename script; keep `where=` keyword arguments and the guard style. | <code>printf 'def f(where: Int):\n&nbsp;&nbsp;pass\n' &gt; /tmp/w.mojo<br>$MOJO format /tmp/w.mojo<br># expected: exit 123, Cannot parse: 1:6</code> |
| **MOJO-L10** | `mojo precompile` warns on lowercase/unpunctuated docstring summaries; `Optional[List[T]].value()` is not implicitly copyable. | Every `src/mojito/**/*.mojo` docstring; `array.mojo`, `ufunc/core.mojo`, `iteration.mojo`, `fft/_nd.mojo`, `random/_distributions.mojo`, `linalg/*` (`.value().copy()`). | Capitalized, period-terminated docstrings on every module/struct/def; explicit `.copy()` at each `Optional[List]` unwrap. | Keep the docstring style if warnings relax; remove `.copy()` only if `List` becomes copyable or unwrap returns an owned value; re-check aliasing. | <code>from std.collections import List<br>def f(x: Optional[List[Int]]) -&gt; List[Int]:<br>&nbsp;&nbsp;return x.value()<br>def main(): pass</code> |
| **MOJO-L11** | `-O0 --sanitize address` aborts in `Variant.__init__[_NoneType]` during `TestSuite` reporting; stdlib `List` inline capacity triggers container-overflow false positives. | `tests/run_asan_smoke.sh`, `tests/test_memory_safety.mojo`, all `tests/test_*.mojo`; `src/mojito/memory.mojo`. | ASan at `-O3` (plus `-O1` for `test_memory_safety.mojo`); `ASAN_OPTIONS=detect_container_overflow=0`. | Restore an `-O0` ASan matrix and `detect_container_overflow=1`; remove the env override; keep `-O1`/`-O3` runs. | <code>$MOJO build -O0 --sanitize address tests/test_memory_safety.mojo -o /tmp/asan0<br>/tmp/asan0<br># expected: Variant[_NoneType] abort in TestSuite.generate_report</code> |
| **MOJO-L12** | No `float128`/`complex256`/`longdouble`; native little-endian only; `.npy` rejects `>f8`, structured, and object descriptors. | `dtype.mojo`, `casting.mojo`, `io/_npy.mojo`, `io/__init__.mojo`, `linalg/*`, `fft/_common.mojo` (`IO-D8`). | 14 `DTypeCode`s; exact NumPy `TypeError`; tagged big-endian rejection; no silent byteswap. | Add f128/c256 codes + 16×16 promotion/casting tables + fixtures; support `>f8` via checked byteswap; keep `float16` LAPACK rejection. | <code>def main():<br>&nbsp;&nbsp;var x: Float128 = 0.0<br>&nbsp;&nbsp;var y: Complex256 = 0.0j<br>&nbsp;&nbsp;print(x, y)</code> |

---

## 5. Detailed entries

### MOJO-L1 — No `std` multithreading / `parallelize`

**Status:** **OPEN** on `2016d0cd` · **Divergences:** `FFT-D17`, `LA-D11`, `RND-D12`, `KNOWN_DIVERGENCES.md` §3.3
**Also blocks:** `FFT-D11`, the v2.0 thread-pool hooks in `iteration.mojo` / `reduce.mojo` / `linalg/`.

**Observed (2026-12-11).** `from std.algorithm import parallelize` fails:

```text
error: package 'algorithm' does not contain 'parallelize'
```

`mojo run --num-threads` / `-j` parallelizes **LLVM codegen**, not user-level loops; it is
not a substitute. The v1.x execution model is therefore single-threaded SIMD only.

**Impact.** BLAS-3, LAPACK decompositions, FFTs, and RNG distributions run one core.
`LA-D11` records the pure-Mojo BLIS engine at ~55 GFLOP/s f64 / ~113 GFLOP/s f32; `RND-D12`
and `FFT-D17` record the same single-threaded bound. This is the largest remaining
performance gap versus OpenBLAS/pocketfft on large workloads.

**Affected Mojito files.**

- `src/mojito/iteration.mojo`, `src/mojito/reduce.mojo`, `src/mojito/ufunc/core.mojo`
- `src/mojito/linalg/_blas_level3.mojo`, `_microkernels.mojo`, `_lu.mojo`, `_qr.mojo`, `_svd.mojo`, `_eig.mojo`, `_eigh.mojo`
- `src/mojito/fft/_execute.mojo`, `_nd.mojo`, `_real.mojo`, `_mixed_radix.mojo`, `_bluestein.mojo`
- `src/mojito/random/_generator.mojo`, `_distributions.mojo`, `_resampling.mojo`

**Current workaround.** Keep every outer loop rectangular and independent so it can be
split later; run SIMD kernels at full width; expose multi-stream randomness explicitly via
`SeedSequence.spawn()`, `Generator.spawn()`, and `BitGenerator.jumped()`.

**Cost / bound.** Single-core only. Benchmarks are pinned to CPU 2
(`taskset -c 2`, `OPENBLAS_NUM_THREADS=1`) so the numbers are honest and reproducible.

**Upgrade action when supported.**

1. Introduce a `parallel_for` shim in `iteration.mojo` so call sites change once.
2. Parallelize the batch/outer loops of `iteration.mojo`, `reduce.mojo`, and `linalg/`;
   **keep A1 overlap staging and `where=`/`out=` aliasing checks serial**.
3. Add a thread-count knob that defaults to 1 for bit-exact fixture parity; only bulk
   reductions/GEMM may change summation order — pin those with the existing ULP budgets.
4. Re-run `tests/run_tests.sh`, `tests/run_asan_smoke.sh`, and the 276/276 benchmark
   checksums; update `benchmarks/results.md`.

**5-line SDK probe.**

```mojo
from std.algorithm import parallelize

def main():
    parallelize[work](0, 8)
def work(i: Int): print(i)
```

**Expected on Mojo 1.2.0.** `package 'algorithm' does not contain 'parallelize'`.

---

### MOJO-L2 — No mutable module-level globals

**Status:** **OPEN** on `2016d0cd` · **Divergences:** `RND-D1`, `FFT-D10`, `FFT-D16`, Divergence `1.20`, §3.3
**Also blocks:** a thread-safe print context, FFT plan caches, and any `np.random.seed`-style global API.

**Observed (2026-12-11).** A file-scope `var` is rejected:

```text
error: global variables are not supported; move this into a function body or use 'comptime' to declare a constant
```

`comptime` constants are allowed and immutable; that is why `STRICT_INT_DIV_ZERO` is a
compile-time switch rather than runtime state.

**Impact.** Three concrete consequences:

1. **Print options** live in process environment variables (`MOJITO_PRINT_*`) written with
   libc `setenv`/`unsetenv` and read with `getenv`. POSIX marks these **MT-Unsafe
   (`const:env`)**: mutating `environ` concurrently with any reader is a data race. Safe
   under v1.x's single-threaded model; documented in `printing.mojo` and `1.20`.
2. **No FFT plan/twiddle cache.** Every `fft`/`rfft` call rebuilds twiddles, factor tables,
   and mixed-radix scratch (`FFT-D10`, `FFT-D16`). The mixed-radix engine is fast enough
   that this is a constant-factor cost, but repeated small transforms pay it each time.
3. **No global RNG.** `np.random.seed`/`rand`/`RandomState` cannot exist; callers must use
   `default_rng(...)` or `Generator(PCG64/Philox(...))` (`RND-D1`). This matches NumPy's
   own modernization direction but is enforced by the language.

**Affected Mojito files.**

- `src/mojito/printing.mojo` (`MOJITO_PRINT_*`, `getenv`/`setenv`/`unsetenv`)
- `src/mojito/fft/_plan.mojo`, `src/mojito/fft/_execute.mojo` (no cache)
- `src/mojito/random/_generator.mojo`, `src/mojito/random/__init__.mojo` (`default_rng`)
- `src/mojito/ufunc/core.mojo` (`comptime STRICT_INT_DIV_ZERO`)

**Current workaround.** Environment variables for print state; per-call twiddle
construction; explicit generator construction; `comptime` for compile-time policy.

**Cost / bound.** `MOJITO_PRINT_*` is MT-Unsafe; callers needing thread safety must pass an
explicit `PrintOptions` to `array_str`/`array_repr`. FFT setup is repeated per call. Users
must thread a `Generator` through their code.

**Upgrade action when supported.**

1. Replace `MOJITO_PRINT_*` with a module-level `PrintContext`; guard writes with an atomic
   or a lock, or make it thread-local. Keep the env-var path as a fallback for one release.
2. Add an FFT plan/twiddle cache keyed by `(n, direction, dtype, real_packing)`; cap it and
   make eviction deterministic so benchmarks stay stable. Re-check `FFT-D10`/`FFT-D16`.
3. Keep `default_rng()` explicit even if a global becomes possible; a hidden global would
   reintroduce NumPy's legacy-state problems and break reproducibility.

**5-line SDK probe.**

```mojo
var GLOBAL_COUNTER: Int = 0

def main():
    GLOBAL_COUNTER += 1
    print(GLOBAL_COUNTER)
```

**Expected on Mojo 1.2.0.** `global variables are not supported; move this into a function body or use 'comptime' to declare a constant`.

---

### MOJO-L3 — No indirect C function-pointer calls (`dlsym`) & `external_call` JIT limits

**Status:** **OPEN** on `2016d0cd` · **Divergences:** `IO-D7`, §3.3, `2.6`, `2.7`, `1.6`, `LA-D9`
**Also blocks:** runtime OpenBLAS/MKL FFI, `np.errstate` callbacks, zlib acceleration.

**Observed (2026-12-11).** A direct `external_call` to a libz symbol under `mojo run`:

```text
warning: could not locate shared library for '-lz' on the linker search path
JIT session error: Symbols not found: [ compressBound ]
```

The same call works in a `mojo build` binary. `dlopen`/`dlsym` themselves succeed, but
Mojo 1.2 has no first-class way to **invoke an indirect function pointer**, so a
runtime-loaded BLAS/zlib entry point cannot be called.

**Impact.**

- **I/O:** `savez_compressed` uses a pure-Mojo DEFLATE compressor (fixed Huffman + greedy
  LZ77) and a full stored/fixed/dynamic-Huffman inflater. `IO-D7` records the cost:
  **566,435 B vs zlib's 269,388 B (2.10×)** on the 4×1,048,576 periodic f64 benchmark, with
  wall time at 1.04× zlib. NumPy-written archives still load because the inflater is complete.
- **Linear algebra:** no runtime OpenBLAS/MKL binding; `linalg/` is the pure-Mojo BLIS
  engine. `LA-D11` and §3.3 keep the optional FFI as a v2.0 hook.
- **Warnings:** no `np.errstate`-style callback hook; `RuntimeWarning`/`ComplexWarning` are
  not emitted (`1.6`, `LA-D9`).
- **Transcendentals:** `exp`/`log`/trig use direct scalar libm `external_call` to preserve
  the ≤ 2 ULP contract (`2.6`, `2.7`); there is no vector-libm FFI path.

**Affected Mojito files.**

- `src/mojito/io/_deflate.mojo`, `_inflate.mojo`, `_zip.mojo`, `_npz.mojo`
- `src/mojito/linalg/_blas_level3.mojo`, `_common.mojo` (direct libm only)
- `src/mojito/ufunc/unary.mojo`, `src/mojito/printing.mojo` (direct `external_call`)
- `src/mojito/ufunc/core.mojo` (no warning callback)

**Current workaround.** Pure-Mojo DEFLATE; direct `external_call` only to libc/libm symbols
that resolve under both `mojo run` and `mojo build`; no runtime BLAS; no warning state.

**Cost / bound.** `IO-D7` archive size 2.10× zlib; no multi-threaded BLAS; no user warning
hooks; scalar libm is 1.6–4.8× slower than SVML (`2.6`).

**Upgrade action when supported.**

1. Add an optional zlib path behind a build flag; default stay pure-Mojo so `mojo run`
   tests keep working. Re-run the zlib raw-stream levels 0/1/6/9 fixtures and the
   bidirectional `.npz` cross-oracle.
2. Bind OpenBLAS/MKL as an **optional** backend for large matrices, keeping the pure-Mojo
   kernels as the fallback and the parity default.
3. Add a process-wide warning callback / `errstate` context; route divide/invalid/overflow
   and singular-linalg warnings through it. Re-check `1.6` and `LA-D9`.
4. If indirect calls become first-class, allow runtime-selected BLAS/zlib backends without
   recompiling Mojito.

**5-line SDK probe.**

```mojo
from std.ffi import external_call

def main():
    print(external_call["compressBound", UInt64](UInt64(1024)))
# run: mojo run -Xlinker -lz probe.mojo
```

**Expected on Mojo 1.2.0.** Linker warning + `JIT session error: Symbols not found: [ compressBound ]`.

---

### MOJO-L4 — No splitting a single `struct`'s methods across multiple files

**Status:** **OPEN** on `2016d0cd` · **Divergences:** architectural; no user-visible entry
**Also blocks:** modularizing `array.mojo`, `meta.mojo`, `NpzFile`, `LoadResult`.

**Observed (2026-12-11).** Defining a method outside its struct:

```text
error: invalid redefinition of 'A'
note: cannot overload with this non-function definition
```

Mojo 1.2 has no extension methods and no partial structs. All methods must appear inside the
single `struct` definition.

**Impact.** `NDArray` is the extreme case: its struct body spans **lines 233–3243** of the
**3,910-line** `src/mojito/array.mojo`, holding **≈2,520 LOC of methods** (constructors,
views, indexing, assignment, reductions, printing, dtype dispatch, overlap checks). Every
new array-level operation either grows that file or becomes a free function in
`shape.mojo` / `indexing.mojo` / `creation.mojo` / `casting.mojo`.

**Affected Mojito files.**

- `src/mojito/array.mojo` (`NDArray`, ~2,520 LOC of methods)
- `src/mojito/meta.mojo` (`ArrayMeta`, 447 lines)
- `src/mojito/io/_npz.mojo` (`NpzFile`, `LoadResult`)
- `src/mojito/shape.mojo`, `src/mojito/indexing.mojo`, `src/mojito/creation.mojo` (free-function helpers)

**Current workaround.** One canonical file per struct; helpers as free functions that take
`NDArray` by value/reference; stable section banners and docstrings inside `array.mojo`.

**Cost / bound.** Large compile unit, merge-conflict hotspot, slower navigation. The
`ABI_VERSION = 1` layout is unaffected because layout is determined by fields, not file
placement.

**Upgrade action when supported.**

1. Split `array.mojo` into `array/core.mojo` (fields, constructors, lifetime), `array/views.mojo`,
   `array/indexing.mojo`, `array/reduce.mojo`, `array/printing.mojo`.
2. Keep `array.mojo` as a thin re-export module so `from mojito.array import NDArray`
   continues to work.
3. Verify no circular imports (`array` ↔ `shape` ↔ `casting` is the risky cycle) and re-run
   `size_of[NDArray]() == 144` / `size_of[ArrayMeta]() == 120` ABI checks.

**5-line SDK probe.**

```mojo
struct A:
    var x: Int
def A.get_x(self) -> Int:
    return self.x
def main(): print(A(1).get_x())
```

**Expected on Mojo 1.2.0.** `invalid redefinition of 'A'`.

---

### MOJO-L5 — No dynamic unions, `NamedTuple`s, or Python-style untyped `*args`/`**kwargs`

**Status:** **PARTIAL** on `2016d0cd` · **Divergences:** `LA-D1`, `LA-D2`, `LA-D5`, `IO-D2`, `IO-D4`, `RND-D4`
**Correction (verified 2026-12-11):** typed variadics **do exist** in Mojo 1.2; the original
"No `*args`/`**kwargs`" wording was too broad. The real gap is **dynamic** variadic forwarding.

**Observed (2026-12-11).** These **compile and run**:

```mojo
def f(*args: Int) -> Int: return len(args)          # 3
def g(var **kwargs: Int) -> Int: return len(kwargs) # 2
```

These do **not**:

```text
error: package 'collections' does not contain 'NamedTuple'
```

The **untyped** spelling `def f(**kwargs: Int)` is also rejected, with a message that points
to the only supported form:

```text
error: variadic keyword arguments only support the 'var' convention; add 'var' before '**'
```

`Variant` is a closed, statically enumerated type: it can model a fixed set of alternatives
but cannot serve as an open `NDArray | NpzFile` return or as a heterogeneous `**kwds` dict.

**Impact.** NumPy APIs whose return shape depends on a flag or whose arguments are
`*args/**kwds` need one of:

- a typed result struct (`SVDResult`, `QRResult`, `QRRawResult`, `SlogdetResult`,
  `EigResult`, `EighResult`, `LstsqResult`);
- a typed accessor wrapper (`LoadResult.is_npz()/array()/npz()`, `NpzFile.get/raw`);
- explicit overloads for polymorphic arguments (`ord`/`p` as `Int`, `Float64`, `String`;
  `pinv`'s `rtol_auto=True` because `Optional[Float64]` has only two states);
- parallel `List[NDArray]` / `List[String]` arguments for `savez`/`savez_compressed`.

**Affected Mojito files.**

- `src/mojito/linalg/_common.mojo` (result structs), `linalg/__init__.mojo`, `_qr.mojo`,
  `_svd.mojo`, `_eig.mojo`, `_eigh.mojo`, `_lu.mojo`, `_norms.mojo`, `_tensor.mojo`
- `src/mojito/io/_npz.mojo` (`LoadResult`, `NpzFile`, `savez` parallel lists), `io/__init__.mojo`
- `src/mojito/random/_pcg64.mojo`, `_philox.mojo`, `_seed_seq.mojo` (typed state structs)

**Current workaround.** Static structs, accessors, explicit overloads, and parallel lists;
field names match NumPy 1-to-1 (`Q`/`R`, `U`/`S`/`Vh`, `sign`/`logabsdet`, `x`/`residuals`/
`rank`/`s`).

**Cost / bound.** Callers cannot tuple-unpack `qr`/`svd`, cannot pass arbitrary keyword
sets to `savez`, and must pick the right overload. `LoadResult` requires an explicit
`.is_npz()` branch.

**Upgrade action when supported.**

1. If `NamedTuple` lands, make `QRResult`/`SVDResult`/… aliases of named tuples while
   preserving field names; keep the structs as deprecated wrappers for one release.
2. If open unions land, collapse `LoadResult` into `NDArray | NpzFile` and keep the
   accessors as extension helpers.
3. If heterogeneous `**kwds` lands, add `savez(**kwds)` on top of the existing parallel-list
   core; do not change the archive format.
4. Keep typed variadics for hot internal paths; they are monomorphic and fast.

**5-line SDK probe.**

```mojo
from std.collections import NamedTuple

def main():
    var pair = NamedTuple(x=1, y=2)
    print(pair.x)
```

**Expected on Mojo 1.2.0.** `package 'collections' does not contain 'NamedTuple'`.
Typed-variadic control probe (should **pass** on 1.2.0): `def f(*args: Int)` / `def g(var **kw: Int)`.

---

### MOJO-L6 — No Python file-like protocol or `mmap` `NDArray` backing

**Status:** **OPEN** on `2016d0cd` · **Divergences:** `IO-D1`, `IO-D3`, blueprint `IO-D14`
**Note:** `IO-D14` is the v1.4 blueprint's internal ID for "no `mmap`; every array is copied
into an owned buffer". The public registry exposes the user-visible parts as `IO-D1`/`IO-D3`.

**Observed (2026-12-11).** `FileHandle` has no `mmap`:

```text
error: 'FileHandle' value has no attribute 'mmap'
```

It also has no `tell()` or size query (see `MOJO-L8`), and `read_bytes()` returns a
`Span[UInt8]` that is invalidated by the next read. There is no Python file-like protocol,
so `load(file_obj)` and `save(file_obj, arr)` cannot be expressed.

**Impact.** `mojito.io` is path-only:

- `load` sniffs magic bytes and returns a typed `LoadResult`; no `mmap_mode`.
- `.npz` loading is **eager**: every member is decompressed/parsed at `load` time (`IO-D3`),
  so large archives use peak memory proportional to the whole archive.
- Arrays always own or share an in-memory `Buffer`; there is no page-backed view of a file.
- `FileHandle` spans cannot be held across reads; `BinaryFile` copies into owned
  `List[UInt8]` scratch.

**Affected Mojito files.**

- `src/mojito/io/_file.mojo` (`BinaryFile`, manual offset, exact-read loops)
- `src/mojito/io/_npy.mojo`, `_npz.mojo`, `io/__init__.mojo`
- `src/mojito/memory.mojo` (`Buffer` ownership; no mmap-backed storage)

**Current workaround.** Path-only API; eager `.npz`; owned byte copies; `BinaryFile` owns
the handle and closes exactly once; `ScratchBytes` was **not** shipped as-built — I/O scratch
is owned `List[UInt8]` inside `_BitWriter`, `_BitReader`, and `_Inflater`.

**Cost / bound.** `IO-D3` peak memory; no zero-copy large-file reads; no file-like streams.
`IO-D1` documents the missing `fix_imports`/`encoding`/`max_header_size` keywords.

**Upgrade action when supported.**

1. Add `mmap_mode` to `load` once a page-backed `Buffer`/span primitive exists; keep the
   eager path as the default for portability.
2. Add lazy `NpzFile` member loading behind `load(...).npz()`; preserve the current eager
   behavior for `.npz()` unless `lazy=True`.
3. Add file-like `load`/`save` overloads once a protocol (or a trait) can accept a handle;
   keep the path API first.
4. Keep `BinaryFile`'s exact-read loops and CRC checks; they are the safety contract.

**5-line SDK probe.**

```mojo
from std.io.file import FileHandle

def main() raises:
    var f = FileHandle("/tmp/probe.bin", "r")
    print(f.mmap())
```

**Expected on Mojo 1.2.0.** `'FileHandle' value has no attribute 'mmap'`.

---

### MOJO-L7 — ASAP destruction semantics on untracked raw pointers (`data_ptr()`)

**Status:** **OPEN** on `2016d0cd` · **Divergences:** `KNOWN_DIVERGENCES.md` §4, Amendment A1, H-1
**Also blocks:** any zero-copy kernel that holds a `Pointer` past the last tracked use of its owner.

**Observed (2026-12-11).** A destructor canary is destroyed **before** the next statement,
because the value is never used again:

```text
destroyed
after ctor
```

Mojo 1.2 destroys locals immediately after their last **tracked** use. Raw `Pointer`
loads/stores are invisible to the lifetime pass. A pointer obtained from `data_ptr()`,
`buffer_ptr()`, or `ScratchBuf.ptr` can therefore outlive its owner if the compiler sees no
later use of the owner.

**Impact.** Every raw-pointer loop is a potential use-after-free. The failure mode is
silent (stale data) or an ASan report, not a compile error. The fix is a zero-cost anchor:

```mojo
keep_alive(owner)   # after the raw-pointer loop
```

`src/mojito/memory.mojo` provides `keep_alive[T](imm value: T)`; the compiler places the
owner's `__deinit__` after the anchor. The linalg scratch structs (`ScratchBuf[dt]`,
`IntScratch`) are `Deinitable, Movable` so exceptions cannot leak aligned allocations.
I/O uses owned `List[UInt8]` scratch (`_BitWriter`, `_BitReader`, `_Inflater`) and never
holds a `FileHandle` span across a read. The blueprint's `ScratchBytes` wrapper is **not**
present in the as-built v1.4.0 tree; the owned-list scratch superseded it.

**Affected Mojito files.**

- `src/mojito/memory.mojo` (`keep_alive`, `Buffer.__deinit__`, ownership counters)
- `src/mojito/array.mojo` (35 `keep_alive` sites), `sorting.mojo` (48), `shape.mojo` (7),
  `creation.mojo` (7), `reduce.mojo` (6), `casting.mojo`, `indexing.mojo`, `printing.mojo`
- `src/mojito/fft/_bluestein.mojo` (15), `_real.mojo` (13), `_mixed_radix.mojo` (8), `_plan.mojo` (7), `_execute.mojo` (4)
- `src/mojito/linalg/_common.mojo` (`ScratchBuf`, `IntScratch`), plus the blocked kernels
- `src/mojito/io/_file.mojo` (3), `_inflate.mojo` (4), `_crc32.mojo` (4), `_deflate.mojo` (3), `_zip.mojo` (2), `_npy.mojo` (8)

**Current workaround.** `keep_alive(owner)` after every raw loop; `_ = arr.size()` in older
call sites; RAII scratch; ASan destructor-canary tests in `tests/test_memory_safety.mojo`.

**Cost / bound.** Discipline and review burden; a missed anchor is invisible until ASan or a
wrong result. The anchor is zero-cost at runtime (it only constrains the lifetime pass).

**Upgrade action when supported.**

1. If raw pointers become tracked, remove `keep_alive` call sites one module at a time and
   keep the ASan canary suite as the regression gate.
2. Retain `ScratchBuf`/`IntScratch` RAII even with tracking — exception safety is orthogonal.
3. Never replace `keep_alive` with a `sleep`, a dummy print, or an `unsafe` block; those are
   not lifetime anchors.

**5-line SDK probe.**

```mojo
struct C(Deinitable):
    var x: Int
    def __init__(out self): self.x = 0
    def __deinit__(deinit self): print("destroyed")
def main(): _ = C(); print("after ctor")
```

**Expected on Mojo 1.2.0.** Prints `destroyed` before `after ctor` (ASAP still active).

---

### MOJO-L8 — Missing `std` primitives (`InlineArray`, `List.sort`, `FileHandle.tell()`)

**Status:** **OPEN** on `2016d0cd` · **Divergences:** architectural; enables `H-1`, `2.12`, `2.13`, `IO-D1`
**Also blocks:** a stdlib-backed SBO, stdlib sorting, and a simpler `BinaryFile`.

**Observed (2026-12-11).**

```text
error: package 'collections' does not contain 'InlineArray'
error: 'List[Int]' value has no attribute 'sort'
error: 'FileHandle' value has no attribute 'tell'
```

Mojo 1.2's fixed-size inline container is `Array[T, N]` (not `InlineArray`); `List` has no
sorting method; `FileHandle` exposes neither `tell()` nor a size query.

**Impact.**

1. **SBO:** `ArrayMeta` uses `Array[Int, 6]` inline shape/strides plus a niche-optimized
   8-byte `Optional[Pointer[Int]]` combined fallback for `ndim > 6`. This gives
   `SBO_NDIM = 6`, zero heap allocations for 0-D–6-D views/shallow copies, `size_of[ArrayMeta]() == 120`,
   `size_of[NDArray]() == 144`, and 54–75 ns view creation.
2. **Sorting:** `sorting.mojo` implements **Introsort** (`quicksort`/`None`), **Timsort**
   (`stable`/`mergesort`), **Heapsort** (`heapsort`), and **Introselect**
   (`partition`/`argpartition`) with exact NumPy 2.5.5 NaN-last, `-0.0 == +0.0`, and
   partial-NaN complex ordering. A stdlib `List.sort` would not know these rules.
3. **I/O:** `BinaryFile` manually tracks `offset` across every read/write/seek because
   `FileHandle` has no `tell()`.

**Affected Mojito files.**

- `src/mojito/meta.mojo` (`SBO_NDIM = 6`, `Array[Int, 6]`), `src/mojito/array.mojo`
- `src/mojito/sorting.mojo` (Introsort/Timsort/Heapsort/Introselect)
- `src/mojito/io/_file.mojo` (`BinaryFile.offset`)
- `src/mojito/linalg/_eig.mojo`, `_svd.mojo` (sorted spectra / singular values)

**Current workaround.** `Array[Int, 6]` inline metadata; hand-written sorts; manual offset.

**Cost / bound.** ~2,660 lines of sorting code to maintain; SBO is capped at rank 6 (heap
fallback above); `BinaryFile` must update `offset` on every operation.

**Upgrade action when supported.**

1. Migrate SBO to `InlineArray[Int, 6]` **only if** `size_of`/layout are identical; otherwise
   keep `Array` to preserve `ABI_VERSION = 1`.
2. Use `List.sort` only for internal, non-NumPy-facing lists; keep the custom sorts for
   `sort`/`argsort`/`partition` because NaN/tie/`-0.0` semantics are part of the contract.
   If `List.sort` gains a comparator with the same guarantees, replace the Introsort core
   only after the 14-dtype fixtures pass.
3. Replace `BinaryFile.offset` with `tell()` if it becomes available, but keep the explicit
   offset for `mojo run` compatibility and exact-read diagnostics.

**5-line SDK probe.**

```mojo
from std.collections import List

def main():
    var xs = List[Int](); xs.append(2); xs.append(1)
    xs.sort()
```

**Expected on Mojo 1.2.0.** `'List[Int]' value has no attribute 'sort'`.

---

### MOJO-L9 — `mojo format` parser quirks

**Status:** **PARTIAL** on `2016d0cd` · **Divergences:** `KNOWN_DIVERGENCES.md` §4
**Open sub-items:** `where` identifier, leading `if out and ...`.
**Resolved sub-item:** inline conditional `var` initializers (see correction below).

**Observed (2026-12-11).**

```text
error: cannot format p9_format.mojo: Cannot parse: 1:6: def f(where: Int) -> Int:
error: cannot format f_out_and.mojo: Cannot parse: 2:7:     if out and out.value() > 0:
```

Both fail with exit code 123. `imm where: Optional[NDArray]` fails the same way, which is
why formatting `array.mojo` directly is not possible.

**Correction (verified 2026-12-11).** The historical "inline conditional `var` initializer"
quirk **does not reproduce** on `2016d0cd` for these shapes:

```mojo
var x = a if c else b
var x: Int = g() if c else g()
var x = List[Int]() if c else List[Int](1)
```

All three format cleanly (exit 0), and `random/_resampling.mojo` — which uses the form —
formats unchanged. The style rule remains a defensive convention, not an active blocker.

**Impact.** `src/mojito/array.mojo` has many `imm where:` reduce parameters; the formatter
cannot parse the file as-is. `__init__.mojo` and other files were formatted through a
temporary `where → where_mask` rename and restore. Leading `if out and ...` guards must be
reordered to `if dtype and out:`.

**Affected Mojito files.**

- `src/mojito/array.mojo` (`imm where:` in `sum`/`prod`/`min`/`max`/`mean`/`var`/`std`/…)
- `src/mojito/__init__.mojo` (documented rename workaround)
- `src/mojito/ufunc/core.mojo`, `ufunc/binary.mojo`, `ufunc/unary.mojo`
- `src/mojito/reduce.mojo`, `src/mojito/linalg/_norms.mojo`, `_tensor.mojo`
- `src/mojito/io/_npy.mojo`, `_npz.mojo` (files with leading `out`/`where` guards)

**Current workaround.**

1. Copy the file to `/tmp/opencode/`, rename `where → where_mask`, run `mojo format`,
   restore the identifier, and diff. Never leave a stray `where_mask`.
2. Write leading guards as `if dtype and out:` instead of `if out and dtype:`.
3. Keep `where=` keyword arguments (they are not the problem); only the bare identifier is.
4. Run `mojo format` on every touched file before committing; check idempotence by running
   it twice.

**Cost / bound.** Manual step; risk of a missed rename or a formatting-only diff. The
v1.4.0 release verified `src/mojito/__init__.mojo` through the workaround with **0 stray
`where_mask`**.

**Upgrade action when supported.**

1. Add `mojo format --check` (or an equivalent) over all `src/mojito/**/*.mojo` to CI.
2. Delete the rename script; format `array.mojo` directly.
3. Keep the `if dtype and out:` guard order for readability even after the parser accepts
   `if out and ...`.

**5-line SDK probe.**

```bash
printf 'def f(where: Int):\n    pass\n' > /tmp/w.mojo
$MOJO format /tmp/w.mojo
# expected on 2016d0cd: exit 123
# error: Cannot parse: 1:6: def f(where: Int):
```

**Expected on Mojo 1.2.0.** Exit 123, `Cannot parse: 1:6`.

---

### MOJO-L10 — `mojo precompile` docstring & `Optional[List]` quirks

**Status:** **OPEN** on `2016d0cd` · **Divergences:** `KNOWN_DIVERGENCES.md` §4; precompile gate in §6
**Also blocks:** a warning-free `mojo precompile` with minimal docstrings; zero-copy
`Optional[List]` returns.

**Observed (2026-12-11).** A lowercase, unpunctuated docstring package:

```text
warning: doc string summary should begin with a capital letter or non-alpha character, but this begins with 'l'
warning: doc string summary should end with a period '.', exclamation mark '!', question mark '?', or backtick '`', but this ends with 'd'
```

The precompiler enforces **capitalized, period-terminated summaries** on modules, structs,
and defs. Separately, returning an `Optional[List[T]].value()`:

```text
error: value of type 'List[Int]' cannot be implicitly copied, it does not conform to 'ImplicitlyCopyable'
note: you can copy it explicitly with '.copy()'
```

Mojo 1.2's `List` is movable but not implicitly copyable, and `Optional.value()` yields a
reference-like value, so a return needs an explicit `.copy()`.

**Impact.**

- Every one of the 62 `.mojo` files must carry capitalized, punctuated docstrings; the
  v1.4.0 `mojo precompile` gate is **exit 0, 0 warnings**.
- **36** `.value().copy()` sites (`size`, `axes`, `s`, batch shapes, loop shapes) unwrap an
  `Optional[List[...]]` before returning or storing it. Examples:
  `array.mojo:1583`, `ufunc/core.mojo:765`, `iteration.mojo:115`, `fft/_nd.mojo:99`,
  `random/_distributions.mojo:1279`, `linalg/_blas_level3.mojo:2018`.

**Affected Mojito files.**

- All `src/mojito/**/*.mojo` for docstrings; specifically `src/mojito/__init__.mojo`
  (capitalized module summary) and the public structs in `array.mojo`/`meta.mojo`.
- `array.mojo`, `ufunc/core.mojo`, `iteration.mojo`, `fft/_nd.mojo`,
  `random/_distributions.mojo`, `random/_resampling.mojo`, `linalg/_lu.mojo`,
  `_tensor.mojo`, `_blas_level3.mojo`, `_svd.mojo`.

**Current workaround.** Style rule + `mojo precompile` gate; explicit `.copy()` at unwrap
sites. The copy is semantically required: the returned list must not alias the caller's
`Optional`.

**Cost / bound.** `.copy()` allocates; for hot paths the list is small (rank ≤ 64), so the
cost is bounded. A missed `.copy()` is a compile error, not a runtime bug — good.

**Upgrade action when supported.**

1. If the docstring warnings relax, keep the style anyway; it is the project convention.
2. If `List` becomes `ImplicitlyCopyable` or `Optional.value()` returns an owned/movable
   value, remove `.copy()` **only** after verifying no aliasing regression; the current
   copy is also an ownership barrier.
3. Keep `mojo precompile ... -o build/mojito.mojoc` as a required gate; re-check 0 warnings
   after every SDK bump.

**5-line SDK probe.**

```mojo
from std.collections import List

def f(x: Optional[List[Int]]) -> List[Int]:
    return x.value()
def main(): pass
```

**Expected on Mojo 1.2.0.** `value of type 'List[Int]' cannot be implicitly copied ... you can copy it explicitly with '.copy()'`.

---

### MOJO-L11 — ASan `-O0` `Variant[_NoneType]` codegen quirk & `List` container-overflow false positives

**Status:** **OPEN** on `2016d0cd` · **Divergences:** `KNOWN_DIVERGENCES.md` §4, `STEP_20_v1_3_1_hardening.md` §35
**Also blocks:** a full `-O0` ASan matrix and `detect_container_overflow=1` runs.

**Observed (verified in the v1.3.1/v1.4.0 ASan campaign).**

- `mojo build -O0 --sanitize address` triggers an internal stdlib abort in
  `std::utils::variant::Variant.__init__[_NoneType]` — a 0-byte store at offset `-1` during
  `TestSuite.generate_report` — and consumes **> 4.3 GiB RAM** on large imports.
- `ASAN_OPTIONS=detect_container_overflow=0` is required because Mojo's stdlib `List`
  inline-capacity instrumentation produces container-overflow false positives.

**Impact.** The ASan gate runs at `-O3` (and `-O1` for `test_memory_safety.mojo`) instead of
`-O0`. This still catches non-constant-folded checks and every raw-pointer/scratch bug in
the Mojito code, but it is not the most aggressive optimization level. The v1.4.0 gate is
**9/9 ASan builds, 71/71 tests PASS, 0 AddressSanitizer errors**.

**Affected Mojito files.**

- `tests/run_asan_smoke.sh` (build matrix, `ASAN_OPTIONS`)
- `tests/test_memory_safety.mojo` (the `-O1` run)
- all `tests/test_*.mojo` that use `TestSuite.generate_report`
- `src/mojito/memory.mojo` (`List`-based diagnostics / counters)

**Current workaround.** `-O3` ASan for all suites; `-O1` for the memory-safety suite;
`ASAN_OPTIONS=detect_container_overflow=0`; keep `-O3`/`-O1` in the smoke script.

**Cost / bound.** Some UB that only manifests at `-O0` could be masked. The destructor
canary and the A1 aliasing tests are run at both `-O3` and `-O1` to compensate.

**Upgrade action when supported.**

1. Restore an `-O0 --sanitize address` job for the full suite.
2. Remove `detect_container_overflow=0` and run with the default `1`.
3. Keep the `-O1`/`-O3` jobs; ASan is most useful as a matrix, not a single point.
4. Re-run the 9/9 build, 71/71 test matrix and the destructor canary before deleting the
   workaround.

**5-line SDK probe.**

```bash
$MOJO build -O0 --sanitize address tests/test_memory_safety.mojo -o /tmp/asan0
/tmp/asan0
# expected on 2016d0cd: Variant[_NoneType] abort in TestSuite.generate_report
# workaround: -O1/-O3 plus ASAN_OPTIONS=detect_container_overflow=0
```

**Expected on Mojo 1.2.0.** Internal `Variant[_NoneType]` abort at `-O0`; `List`
container-overflow false positives with the default ASan options.

---

### MOJO-L12 — Extended precision & big-endian dtypes (`float128`, `complex256`, `>f8`)

**Status:** **OPEN** on `2016d0cd` · **Divergences:** `IO-D8`, `2.2`, `LA-D12`, `FFT-D1`
**Also blocks:** 80-bit/128-bit parity, big-endian `.npy` interchange, structured/object dtypes.

**Observed (2026-12-11).**

```text
error: use of unknown declaration 'Float128'
error: use of unknown declaration 'Complex256'
```

Mojo 1.2 has no `Float128`/`Complex256` scalar types. Mojito deliberately supports
**14 dtypes** (`DTypeCode` 0–13): `bool`, `int8`/`uint8`, `int16`/`uint16`,
`int32`/`uint32`, `int64`/`uint64`, `float16`/`float32`/`float64`,
`complex64`/`complex128`. There is no `longdouble`; `dtype_from_name("longdouble")` raises
`TypeError: data type 'longdouble' not understood` (`2.2`). On x86-64, NumPy's `longdouble`
is 80-bit x87 extended precision, **not** IEEE binary128; Mojito rejects both spellings
rather than silently aliasing them to `float64`.

The `.npy` reader accepts v1/v2/v3, little-endian/native/`|` descriptors, but rejects
big-endian `>`, structured, and object descriptors with tagged errors (`IO-D8`). `float16`
raises NumPy's exact `TypeError` in LAPACK routines and works in non-LAPACK routines
(`LA-D12`).

**Impact.** No 80-bit x87 or 128-bit quad precision; no big-endian file interchange; no
structured/object arrays. Silent byteswapping is intentionally avoided — a wrong-endian
array is worse than a clear error.

**Affected Mojito files.**

- `src/mojito/dtype.mojo` (14 `DTypeCode`s, `DTypeDesc`, `dtype_from_name`)
- `src/mojito/casting.mojo` (14×14 promotion/casting tables)
- `src/mojito/io/_npy.mojo` (descriptor parser, endian handling, `MAXDIMS`/header checks)
- `src/mojito/io/__init__.mojo` (`IO-D8` errors)
- `src/mojito/linalg/*` (`float16` LAPACK rejection, `_common_type` promotion)
- `src/mojito/fft/_common.mojo` (no `longdouble` FFT)

**Current workaround.** 14 dtypes; exact NumPy `TypeError`; tagged big-endian/structured/
object rejection; no silent byteswap; `float16` supported outside LAPACK.

**Cost / bound.** Lower precision ceiling; no big-endian files; no structured arrays.
`IO-D8` is a loud failure, not a correctness bug.

**Upgrade action when supported.**

1. If `Float128`/`Complex256` land, add `DTypeCode` 14/15, a 16×16 promotion/casting table,
   `Scalar`/`SIMD` dispatch, and fixtures generated from NumPy `longdouble`/`clongdouble`.
2. If the stdlib gains a byteswap primitive, add checked big-endian `>f8`/`>i4` reads and
   writes; keep the tagged error for structured/object descriptors.
3. Keep `float16` LAPACK rejection until the decompositions can promote safely; do not
   silently upcast (NumPy raises).
4. Re-run the `.npy` byte-identical writer matrix and the bidirectional cross-oracle.

**5-line SDK probe.**

```mojo
def main():
    var x: Float128 = 0.0
    var y: Complex256 = 0.0j
    print(x, y)
```

**Expected on Mojo 1.2.0.** `use of unknown declaration 'Float128'` / `'Complex256'`.

---

## 6. Divergence → SDK limitation map

Use this table when a `KNOWN_DIVERGENCES.md` entry needs its root cause.

| Divergence ID(s) | SDK limitation | Why the workaround exists |
|---|---|---|
| `FFT-D10`, `FFT-D16`, `1.20`, `RND-D1` | `MOJO-L2` | No mutable module globals → env-var print state, no FFT cache, explicit RNG. |
| `FFT-D11`, `FFT-D17`, `LA-D11`, `RND-D12` | `MOJO-L1` | No `parallelize` → single-threaded SIMD. |
| `IO-D7`, `2.6`, `2.7`, `1.6`, `LA-D9` | `MOJO-L3` | JIT/indirect-call limits → pure-Mojo DEFLATE, scalar libm, no `errstate`. |
| `LA-D1`, `LA-D2`, `LA-D5`, `IO-D2`, `IO-D4`, `RND-D4` | `MOJO-L5` | No `NamedTuple`/open union/`**kwds` → typed structs, overloads, parallel lists. |
| `IO-D1`, `IO-D3`, `IO-D14` | `MOJO-L6`, `MOJO-L8` | No file-like protocol/mmap/tell → path-only eager I/O, manual offset. |
| §4, Amendment A1, `H-1` | `MOJO-L7` | ASAP destruction → `keep_alive`, RAII scratch, ASan canaries. |
| `2.12`, `2.13`, `H-1` | `MOJO-L8` | No `InlineArray`/`List.sort` → `Array[Int, 6]` SBO and custom sorts. |
| `IO-D8`, `2.2`, `LA-D12`, `FFT-D1` | `MOJO-L12` | No `Float128`/`Complex256`/`longdouble`, no big-endian → 14 dtypes, tagged rejection. |
| §4 | `MOJO-L9`, `MOJO-L10`, `MOJO-L11` | Formatter/precompiler/ASan toolchain quirks → rename workaround, docstring style, `.copy()`, `-O1`/`-O3` ASan. |
| architectural | `MOJO-L4` | No partial structs → 3,910-line `array.mojo`, ~2,520 LOC of `NDArray` methods. |

---

## 7. SDK upgrade checklist

Run in this order when bumping the Mojo SDK (record the version/hash in the changelog):

1. **Record the toolchain.** `$MOJO --version`; expected `Mojo 1.2.0 (2016d0cd)` until upgraded.
2. **Run all 12 probes** from §5, capture exit codes and diagnostics in `/tmp/opencode/`.
   Flip statuses in §4 and §5; append a changelog row.
3. **Precompile gate.** `$MOJO precompile src/mojito -o build/mojito.mojoc` → **exit 0, 0 warnings**.
4. **Formatter gate.** `mojo format` on every touched file; idempotence check; no stray `where_mask`.
5. **Full tests.** `./tests/run_tests.sh` → **233/233 PASS, 0 failed, 0 skipped**, 24,134 fixtures.
6. **ASan.** `./tests/run_asan_smoke.sh` → **9/9 builds, 71/71 tests, 0 ASan errors**; add `-O0`
   only when `MOJO-L11` is `RESOLVED`.
7. **Benchmarks.** `./benchmarks/run_benchmarks.sh` (CPU 2, `OPENBLAS_NUM_THREADS=1`, `-O3`) →
   **276/276 checksums**.
8. **ABI guard.** `size_of[NDArray]() == 144`, `size_of[ArrayMeta]() == 120`, `SBO_NDIM = 6`,
   `MAXDIMS = 64`, 14 dtype codes. Do not change `ABI_VERSION = 1` without a major release.
9. **Sync this file verbatim** to `agent_handoff/MOJO_SDK_LIMITATIONS.md`; update the README
   bullet and the `00_MASTER_STATUS.md` file-index row.
10. **Read-only guard.** No writes to `./numpy_python_version/`, `./fortuna_project/`, or
    `./mojo_sdk/`; no `__pycache__` under `./mojito_version/`.

**Do not** mark a limitation `RESOLVED` from a single probe. The acceptance gate is the
probe **plus** the full test/ASan/benchmark matrix, because several SDK changes interact
(e.g., a thread pool changes reduction order; a new `List.sort` changes tie order).

---

## 8. Verification notes & corrected assumptions (2026-12-11)

A living watchlist is only useful if it is honest about what it got wrong. These corrections
were verified live on `2016d0cd` and are reflected above:

1. **`*args`/`**kwargs` are not entirely absent.** `def f(*args: Int)` and
   `def g(var **kwargs: Int)` compile and run. The real limitation is **untyped/dynamic**
   variadic forwarding (heterogeneous `**kwds`), plus no `NamedTuple` and no open union.
   `MOJO-L5` is therefore `PARTIAL`, not `OPEN` in its original wording.
2. **Inline conditional `var` initializers format cleanly.** `var x = a if c else b`,
   annotated forms, and `List`-returning forms all pass `mojo format` (exit 0), and
   `random/_resampling.mojo` formats unchanged. The historical quirk is `RESOLVED` for
   these shapes; keep the explicit style as a convention, not a blocker. `MOJO-L9` is
   `PARTIAL`.
3. **`ScratchBytes` is not in the as-built v1.4.0 tree.** The linalg RAII structs are
   `ScratchBuf`/`IntScratch`; I/O uses owned `List[UInt8]` scratch in `_BitWriter`,
   `_BitReader`, and `_Inflater`. The blueprint's `ScratchBytes` wrapper was not shipped.
4. **`IO-D14` is a blueprint ID, not a public registry entry.** It means "no `mmap`; every
   array is copied into an owned buffer". The user-visible registry entries are `IO-D1`
   (path-only API) and `IO-D3` (eager `.npz`). Both are cited in `MOJO-L6`.
5. **`List.sort` is genuinely absent**, but Mojo's `List` is not the only option: `Array[T, N]`
   exists, which is why the SBO workaround is `Array[Int, 6]`, not `InlineArray`.
6. **`FileHandle.tell()` is genuinely absent**, and `read_bytes()` spans are invalidated by
   the next read. `BinaryFile.offset` is not gratuitous; it is required for correct seeks.

---

## 9. Changelog

| Date | SDK | Change | Evidence |
|---|---|---|---|
| 2026-12-11 | `1.2.0 (2016d0cd)` | Initial living watchlist created for v1.4.0; `MOJO-L1..L12` cataloged; live probes run for L1–L10 and L12; L5/L9 corrected to `PARTIAL`; L11 cited from the v1.3.1/v1.4.0 ASan campaign. | This file §5; `STEP_20_v1_3_1_hardening.md` §35; `STEP_21_v1_4_0_fft_and_io.md`; `KNOWN_DIVERGENCES.md` §3.3–§3.9. |

---

## 10. Evidence index

| Evidence | Location |
|---|---|
| Divergence registry (user-visible effects) | [`KNOWN_DIVERGENCES.md`](KNOWN_DIVERGENCES.md) |
| v1.4.0 as-built release evidence | [`agent_handoff/00_MASTER_STATUS.md` §19](../../agent_handoff/00_MASTER_STATUS.md) |
| v1.4.0 FFT/I/O implementation log | [`agent_handoff/step_logs/STEP_21_v1_4_0_fft_and_io.md`](../../agent_handoff/step_logs/STEP_21_v1_4_0_fft_and_io.md) |
| v1.3.1 ASan/SBO/sorting log | [`agent_handoff/step_logs/STEP_20_v1_3_1_hardening.md`](../../agent_handoff/step_logs/STEP_20_v1_3_1_hardening.md) |
| v1.4 blueprint (zlib/IO-D14 decisions) | [`agent_handoff/mojito/05_V1_4_FFT_AND_IO_BLUEPRINT.md`](../../agent_handoff/mojito/05_V1_4_FFT_AND_IO_BLUEPRINT.md) |
| Benchmark environment & 276/276 checksums | [`../benchmarks/results.md`](../benchmarks/results.md) |

---

*End of MOJO_SDK_LIMITATIONS.md — living document; sync verbatim to `agent_handoff/MOJO_SDK_LIMITATIONS.md`.*
