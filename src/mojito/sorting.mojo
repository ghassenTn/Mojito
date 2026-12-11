"""Sorting, partitioning and searching for mojito (Step 14; v1.3.1 O(n log n) / O(n) rewrite).

Implemented surface (NumPy 2.5.5 semantics):

* ``sort`` / ``NDArray.sort`` and ``argsort`` / ``NDArray.argsort`` with
  ``axis=None`` flattening (module-level only, matching NumPy's ndarray
  method, which rejects ``axis=None``), ``kind=`` dispatch and stability:
  - ``"quick"`` / ``"quicksort"`` (default ``None``): **Introsort** —
    median-of-3 Hoare partition, tail-call iteration, depth limit
    ``2 * floor(log2(n))`` falling back to Heapsort, insertion-sort cutoff at
    ``<= 24`` (guaranteed ``O(n log n)`` worst case, ``O(log n)`` stack);
  - ``"stable"`` / ``"merge"`` / ``"mergesort"``: **Adaptive Natural-Run Merge
    Sort (Timsort)** — detects natural ascending and strictly-descending runs,
    extends short runs to ``minrun`` via binary insertion sort, enforces the
    Timsort stack invariant with trimmed merges into one hoisted scratch buffer
    (``O(n)`` on sorted/reversed inputs, ``O(n log n)`` worst case, stable);
  - ``"heap"`` / ``"heapsort"``: **Heapsort** (``O(n log n)`` worst case,
    ``O(1)`` extra space).
* ``partition`` / ``argpartition`` (scalar or list ``kth``) and the in-place
  ``NDArray.partition``: **Introselect** — sorted/deduplicated ``kth``
  checkpoints, median-of-3 Hoare quickselect with deterministic BFPRT
  median-of-medians fallback on budget exhaustion, and ``<= 16`` insertion-sort
  cutoff (guaranteed ``O(n)`` worst case for single ``kth``).
* ``searchsorted`` with ``side="left" | "right"`` and optional 1-D integer
  ``sorter``: direct ``O(1)``-extra-space binary search when ``sorter=None``,
  virtual bounds-checked index lookup when ``sorter`` is provided.

Total ordering follows NumPy 2.5.5 across all 14 dtypes:

* floating-point NaNs sort after ``+inf`` and compare equal to each other;
  ``-0.0`` and ``+0.0`` compare equal (so stable sorts preserve relative order);
* floating-point lanes perform an ``O(n)`` NaN check and dispatch to a raw
  hardware ``<`` fast path when NaN-free;
* complex values follow NumPy 2.5.5 lexicographic ordering including partial
  NaNs: ``finite < (finite_re, nan_im) < (nan_re, *)``.
"""

from std.collections import Array, List, Optional
from std.complex import ComplexSIMD
from std.memory import Pointer
from std.memory.alloc import unsafe_alloc
from std.sys import align_of, size_of

from mojito.array import FlatIterator, NDArray
from mojito.dtype import (
    DTypeCode,
    DTypeDesc,
    N_DTYPES,
    STORAGE,
    kind_char_of,
    result_type,
)
from mojito.indexing import normalize_axis
from mojito.iteration import shape_size
from mojito.memory import keep_alive
from mojito.scalar import (
    load_complex_scalar,
    load_scalar,
    store_complex_scalar,
    store_scalar,
)
from mojito.shape import _copy_shape, _keep_order_copy


# ---------------------------------------------------------------------------
# Kind tokens, RAII scratch buffer, and small helpers
# ---------------------------------------------------------------------------

comptime _KIND_QUICK = UInt8(0)
comptime _KIND_STABLE = UInt8(1)
comptime _KIND_HEAP = UInt8(2)

comptime _INTROSORT_CUTOFF = 24
comptime _INTROSELECT_CUTOFF = 16


struct _RawBuf[T: ImplicitlyCopyable & Deinitable](Deinitable, Movable):
    """Minimal RAII heap scratch buffer freed on drop (0 allocs when cap==0)."""

    var ptr: Pointer[Self.T, MutUntrackedOrigin]
    var cap: Int

    def __init__(out self, cap: Int):
        if cap > 0:
            self.ptr = unsafe_alloc[Self.T](cap)
            self.cap = cap
        else:
            self.ptr = unsafe_alloc[Self.T](1)
            self.cap = 0

    def __init__(out self, *, deinit move: Self):
        self.ptr = move.ptr
        self.cap = move.cap

    def __deinit__(deinit self):
        self.ptr.unsafe_free()


def _sort_kind(kind: Optional[String]) raises -> UInt8:
    """Validate NumPy's ``kind`` spelling and return a canonical token."""
    if not kind:
        return _KIND_QUICK
    var name = String(kind.value())
    if name == "quick" or name == "quicksort":
        return _KIND_QUICK
    if name == "merge" or name == "mergesort" or name == "stable":
        return _KIND_STABLE
    if name == "heap" or name == "heapsort":
        return _KIND_HEAP
    raise Error(
        String(
            (
                "ValueError: sort kind must be one of 'quick', 'heap', or "
                "'stable' (got '"
            ),
            name,
            "')",
        )
    )


@always_inline
def _floor_log2(n: Int) -> Int:
    var d = 0
    var t = n
    while t > 1:
        t >>= 1
        d += 1
    return d


@always_inline
def _timsort_minrun(n: Int) -> Int:
    var r = 0
    var m = n
    while m >= 64:
        r |= m & 1
        m >>= 1
    return m + r


def _lane_shape(array: NDArray, axis: Int) -> List[Int]:
    var result = List[Int]()
    for i in range(array.ndim()):
        if i != axis:
            result.append(array.shape(i))
    return result^


def _lane_strides(array: NDArray, axis: Int) -> List[Int]:
    var result = List[Int]()
    for i in range(array.ndim()):
        if i != axis:
            result.append(array.stride(i))
    return result^


def _advance(mut index: List[Int], imm shape: List[Int], count: Int):
    var axis = count - 1
    while axis >= 0:
        index[axis] += 1
        if index[axis] < shape[axis]:
            return
        index[axis] = 0
        axis -= 1


def _offset_at(imm index: List[Int], imm strides: List[Int], count: Int) -> Int:
    var offset = 0
    for axis in range(count):
        offset += index[axis] * strides[axis]
    return offset


def _int64_result(imm shape: List[Int]) raises -> NDArray:
    return NDArray(shape, DTypeDesc(DTypeCode.INT64))


# ---------------------------------------------------------------------------
# Total-order comparators (strict weak ordering; CHECK_NAN specialized)
# ---------------------------------------------------------------------------


@always_inline
def _lt_real[dt: DType, check_nan: Bool](a: Scalar[dt], b: Scalar[dt]) -> Bool:
    """Strict weak ordering for real/integer/bool scalars (NaN-last)."""
    comptime if dt == DType.bool:
        return a.cast[DType.uint8]() < b.cast[DType.uint8]()
    elif check_nan and (
        dt == DType.float16 or dt == DType.float32 or dt == DType.float64
    ):
        return (a == a) and ((b != b) or (a < b))
    else:
        return a < b


@always_inline
def _lt_complex[
    dt: DType, check_nan: Bool
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
    """Strict weak ordering for complex scalars matching NumPy 2.5.5.

    Orders ``finite < (finite_re, nan_im) < (nan_re, *)``.
    """
    comptime if not check_nan:
        return (a.re < b.re) or (a.re == b.re and a.im < b.im)
    else:
        var a_rn = a.re != a.re
        var a_in = a.im != a.im
        var b_rn = b.re != b.re
        var b_in = b.im != b.im
        var a_any = a_rn or a_in
        var b_any = b_rn or b_in
        if not a_any and not b_any:
            return (a.re < b.re) or (a.re == b.re and a.im < b.im)
        if not a_any:
            return True
        if not b_any:
            return False
        if not a_rn and b_rn:
            return True
        if a_rn and not b_rn:
            return False
        if not a_rn:
            return a.re < b.re
        return False


def _has_nan_real[
    dt: DType
](ptr: Pointer[Scalar[dt], MutUntrackedOrigin], n: Int) -> Bool:
    """O(n) scan returning True if any floating-point element is NaN."""
    comptime if (
        dt == DType.float16 or dt == DType.float32 or dt == DType.float64
    ):
        for i in range(n):
            var v = ptr[unsafe_offset=i]
            if v != v:
                return True
    return False


def _has_nan_complex[
    dt: DType
](ptr: Pointer[ComplexSIMD[dt, 1], MutUntrackedOrigin], n: Int) -> Bool:
    """O(n) scan returning True if any complex component is NaN."""
    for i in range(n):
        var v = ptr[unsafe_offset=i]
        if v.re != v.re or v.im != v.im:
            return True
    return False


# ---------------------------------------------------------------------------
# Generic value-sorting kernels: Insertion, Heapsort, Introsort, Timsort
# ---------------------------------------------------------------------------


def _insertion_sort[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](a: Pointer[T, MutUntrackedOrigin], lo: Int, hi: Int):
    """Stable insertion sort on ``a[lo..hi)``."""
    for i in range(lo + 1, hi):
        var key = a[unsafe_offset=i]
        var j = i - 1
        while j >= lo and lt(key, a[unsafe_offset=j]):
            a[unsafe_offset=j + 1] = a[unsafe_offset=j]
            j -= 1
        a[unsafe_offset=j + 1] = key


def _binary_insertion_sort[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](a: Pointer[T, MutUntrackedOrigin], lo: Int, hi: Int, start_in: Int):
    """Stable binary insertion sort extending an already-sorted ``[lo, start)``.
    """
    var start = start_in
    if start == lo:
        start += 1
    for i in range(start, hi):
        var pivot = a[unsafe_offset=i]
        var left = lo
        var right = i
        while left < right:
            var mid = left + ((right - left) >> 1)
            if lt(pivot, a[unsafe_offset=mid]):
                right = mid
            else:
                left = mid + 1
        var j = i
        while j > left:
            a[unsafe_offset=j] = a[unsafe_offset=j - 1]
            j -= 1
        a[unsafe_offset=left] = pivot


@always_inline
def _sift_down[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](a: Pointer[T, MutUntrackedOrigin], lo: Int, start: Int, count: Int):
    """Restore max-heap property at ``start`` within ``a[lo..lo+count)``."""
    var root = start
    var val = a[unsafe_offset=lo + root]
    while True:
        var child = (root << 1) + 1
        if child >= count:
            break
        if child + 1 < count and lt(
            a[unsafe_offset=lo + child], a[unsafe_offset=lo + child + 1]
        ):
            child += 1
        if lt(val, a[unsafe_offset=lo + child]):
            a[unsafe_offset=lo + root] = a[unsafe_offset=lo + child]
            root = child
        else:
            break
    a[unsafe_offset=lo + root] = val


def _heapsort[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](a: Pointer[T, MutUntrackedOrigin], lo: Int, hi: Int):
    """In-place O(n log n) heapsort on ``a[lo..hi)``."""
    var n = hi - lo
    if n <= 1:
        return
    var start = (n >> 1) - 1
    while start >= 0:
        _sift_down[T, lt](a, lo, start, n)
        start -= 1
    var end = n - 1
    while end > 0:
        var top = a[unsafe_offset=lo]
        a[unsafe_offset=lo] = a[unsafe_offset=lo + end]
        a[unsafe_offset=lo + end] = top
        _sift_down[T, lt](a, lo, 0, end)
        end -= 1


def _introsort[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](a: Pointer[T, MutUntrackedOrigin], n: Int):
    """Iterative Introsort: median-of-3 Hoare + heapsort fallback + cutoff 24.
    """
    if n <= 1:
        return
    if n <= _INTROSORT_CUTOFF:
        _insertion_sort[T, lt](a, 0, n)
        return

    var lo_stack = Array[Int, 128](fill=0)
    var hi_stack = Array[Int, 128](fill=0)
    var dep_stack = Array[Int, 128](fill=0)
    var sp = 0

    var lo = 0
    var hi = n
    var depth = 2 * _floor_log2(n)

    while True:
        while hi - lo > _INTROSORT_CUTOFF:
            if depth == 0:
                _heapsort[T, lt](a, lo, hi)
                lo = hi
                break
            depth -= 1

            # Median-of-3 pivot placement: a[lo] <= a[mid] <= a[hi - 1].
            var mid = lo + ((hi - lo) >> 1)
            var last = hi - 1
            if lt(a[unsafe_offset=mid], a[unsafe_offset=lo]):
                var t = a[unsafe_offset=lo]
                a[unsafe_offset=lo] = a[unsafe_offset=mid]
                a[unsafe_offset=mid] = t
            if lt(a[unsafe_offset=last], a[unsafe_offset=lo]):
                var t = a[unsafe_offset=lo]
                a[unsafe_offset=lo] = a[unsafe_offset=last]
                a[unsafe_offset=last] = t
            if lt(a[unsafe_offset=last], a[unsafe_offset=mid]):
                var t = a[unsafe_offset=mid]
                a[unsafe_offset=mid] = a[unsafe_offset=last]
                a[unsafe_offset=last] = t

            var pivot = a[unsafe_offset=mid]
            var i = lo
            var j = last
            while True:
                i += 1
                while lt(a[unsafe_offset=i], pivot):
                    i += 1
                j -= 1
                while lt(pivot, a[unsafe_offset=j]):
                    j -= 1
                if i >= j:
                    break
                var t = a[unsafe_offset=i]
                a[unsafe_offset=i] = a[unsafe_offset=j]
                a[unsafe_offset=j] = t

            var split = j + 1
            var left_len = split - lo
            var right_len = hi - split
            if left_len > right_len:
                lo_stack[sp] = lo
                hi_stack[sp] = split
                dep_stack[sp] = depth
                sp += 1
                lo = split
            else:
                lo_stack[sp] = split
                hi_stack[sp] = hi
                dep_stack[sp] = depth
                sp += 1
                hi = split

        if hi - lo > 1:
            _insertion_sort[T, lt](a, lo, hi)

        if sp == 0:
            break
        sp -= 1
        lo = lo_stack[sp]
        hi = hi_stack[sp]
        depth = dep_stack[sp]


# -- Timsort (Adaptive Natural-Run Merge Sort) ------------------------------


@always_inline
def _reverse_slice[
    T: ImplicitlyCopyable & Deinitable
](a: Pointer[T, MutUntrackedOrigin], lo_in: Int, hi_in: Int):
    var lo = lo_in
    var hi = hi_in - 1
    while lo < hi:
        var t = a[unsafe_offset=lo]
        a[unsafe_offset=lo] = a[unsafe_offset=hi]
        a[unsafe_offset=hi] = t
        lo += 1
        hi -= 1


@always_inline
def _upper_bound[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](a: Pointer[T, MutUntrackedOrigin], lo_in: Int, hi_in: Int, key: T) -> Int:
    """First index ``p`` in ``[lo, hi)`` with ``key < a[p]``."""
    var lo = lo_in
    var hi = hi_in
    while lo < hi:
        var mid = lo + ((hi - lo) >> 1)
        if lt(key, a[unsafe_offset=mid]):
            hi = mid
        else:
            lo = mid + 1
    return lo


@always_inline
def _lower_bound[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](a: Pointer[T, MutUntrackedOrigin], lo_in: Int, hi_in: Int, key: T) -> Int:
    """First index ``p`` in ``[lo, hi)`` with ``not (a[p] < key)``."""
    var lo = lo_in
    var hi = hi_in
    while lo < hi:
        var mid = lo + ((hi - lo) >> 1)
        if lt(a[unsafe_offset=mid], key):
            lo = mid + 1
        else:
            hi = mid
    return lo


def _timsort_merge[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    a: Pointer[T, MutUntrackedOrigin],
    tmp: Pointer[T, MutUntrackedOrigin],
    b1_in: Int,
    l1_in: Int,
    b2_in: Int,
    l2_in: Int,
):
    """Stable trimmed merge of adjacent sorted runs ``[b1, b1+l1)`` and ``[b2, b2+l2)``.
    """
    # Quick skip when already in order.
    if not lt(a[unsafe_offset=b2_in], a[unsafe_offset=b2_in - 1]):
        return

    # Trim prefix of run 1 already <= run 2[0].
    var b1 = _upper_bound[T, lt](
        a, b1_in, b1_in + l1_in, a[unsafe_offset=b2_in]
    )
    var l1 = (b1_in + l1_in) - b1
    if l1 == 0:
        return

    # Trim suffix of run 2 already >= run 1[-1].
    var end2 = _lower_bound[T, lt](
        a, b2_in, b2_in + l2_in, a[unsafe_offset=b1 + l1 - 1]
    )
    var l2 = end2 - b2_in
    if l2 == 0:
        return

    var b2 = b2_in
    if l1 <= l2:
        for i in range(l1):
            tmp[unsafe_offset=i] = a[unsafe_offset=b1 + i]
        var i = 0
        var j = b2
        var j_end = b2 + l2
        var dest = b1
        while i < l1 and j < j_end:
            if lt(a[unsafe_offset=j], tmp[unsafe_offset=i]):
                a[unsafe_offset=dest] = a[unsafe_offset=j]
                j += 1
            else:
                a[unsafe_offset=dest] = tmp[unsafe_offset=i]
                i += 1
            dest += 1
        while i < l1:
            a[unsafe_offset=dest] = tmp[unsafe_offset=i]
            i += 1
            dest += 1
    else:
        for j in range(l2):
            tmp[unsafe_offset=j] = a[unsafe_offset=b2 + j]
        var i = b1 + l1 - 1
        var j = l2 - 1
        var dest = b2 + l2 - 1
        while i >= b1 and j >= 0:
            if lt(tmp[unsafe_offset=j], a[unsafe_offset=i]):
                a[unsafe_offset=dest] = a[unsafe_offset=i]
                i -= 1
            else:
                a[unsafe_offset=dest] = tmp[unsafe_offset=j]
                j -= 1
            dest -= 1
        while j >= 0:
            a[unsafe_offset=dest] = tmp[unsafe_offset=j]
            j -= 1
            dest -= 1


def _timsort[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    a: Pointer[T, MutUntrackedOrigin],
    tmp: Pointer[T, MutUntrackedOrigin],
    n: Int,
):
    """Adaptive natural-run merge sort (Timsort); stable, O(n) on sorted runs.
    """
    if n <= 1:
        return
    if n <= 32:
        _insertion_sort[T, lt](a, 0, n)
        return

    var minrun = _timsort_minrun(n)
    var run_base = Array[Int, 85](fill=0)
    var run_len = Array[Int, 85](fill=0)
    var sp = 0

    var lo = 0
    while lo < n:
        var hi = lo + 1
        if hi < n:
            if lt(a[unsafe_offset=hi], a[unsafe_offset=lo]):
                # Strictly descending run: reversing preserves stability.
                hi += 1
                while hi < n and lt(
                    a[unsafe_offset=hi], a[unsafe_offset=hi - 1]
                ):
                    hi += 1
                _reverse_slice[T](a, lo, hi)
            else:
                # Weakly ascending run.
                hi += 1
                while hi < n and not lt(
                    a[unsafe_offset=hi], a[unsafe_offset=hi - 1]
                ):
                    hi += 1
        var rlen = hi - lo
        if rlen == n:
            return
        if rlen < minrun:
            var force = lo + minrun
            if force > n:
                force = n
            _binary_insertion_sort[T, lt](a, lo, force, hi)
            rlen = force - lo
        run_base[sp] = lo
        run_len[sp] = rlen
        sp += 1
        lo += rlen

        # Maintain Timsort stack invariants.
        while sp > 1:
            var k = sp - 2
            var merge_it = False
            if (k > 0 and run_len[k - 1] <= run_len[k] + run_len[k + 1]) or (
                k > 1 and run_len[k - 2] <= run_len[k - 1] + run_len[k]
            ):
                if run_len[k - 1] < run_len[k + 1]:
                    k -= 1
                merge_it = True
            elif run_len[k] <= run_len[k + 1]:
                merge_it = True
            if not merge_it:
                break
            _timsort_merge[T, lt](
                a, tmp, run_base[k], run_len[k], run_base[k + 1], run_len[k + 1]
            )
            run_len[k] += run_len[k + 1]
            if k + 2 < sp:
                run_base[k + 1] = run_base[k + 2]
                run_len[k + 1] = run_len[k + 2]
            sp -= 1

    while sp > 1:
        var k = sp - 2
        if k > 0 and run_len[k - 1] < run_len[k + 1]:
            k -= 1
        _timsort_merge[T, lt](
            a, tmp, run_base[k], run_len[k], run_base[k + 1], run_len[k + 1]
        )
        run_len[k] += run_len[k + 1]
        if k + 2 < sp:
            run_base[k + 1] = run_base[k + 2]
            run_len[k + 1] = run_len[k + 2]
        sp -= 1


# ---------------------------------------------------------------------------
# Generic value-selection kernel: Introselect (Hoare quickselect + BFPRT)
# ---------------------------------------------------------------------------


def _bfprt_select[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](a: Pointer[T, MutUntrackedOrigin], lo_in: Int, hi_in: Int, k_in: Int):
    """Iterative deterministic O(n) median-of-medians fallback for Introselect.
    """
    var lo_s = Array[Int, 64](fill=0)
    var hi_s = Array[Int, 64](fill=0)
    var k_s = Array[Int, 64](fill=0)
    var mid_s = Array[Int, 64](fill=0)
    var ph_s = Array[Int, 64](fill=0)
    var sp = 0
    lo_s[0] = lo_in
    hi_s[0] = hi_in
    k_s[0] = k_in
    ph_s[0] = 0

    while sp >= 0:
        var lo = lo_s[sp]
        var hi = hi_s[sp]
        var k = k_s[sp]
        if ph_s[sp] == 0:
            if hi - lo <= _INTROSELECT_CUTOFF:
                _insertion_sort[T, lt](a, lo, hi)
                sp -= 1
                continue
            var n_groups = 0
            var g_start = lo
            while g_start < hi:
                var g_end = g_start + 5
                if g_end > hi:
                    g_end = hi
                _insertion_sort[T, lt](a, g_start, g_end)
                var med = g_start + ((g_end - g_start) >> 1)
                var tmp = a[unsafe_offset=lo + n_groups]
                a[unsafe_offset=lo + n_groups] = a[unsafe_offset=med]
                a[unsafe_offset=med] = tmp
                n_groups += 1
                g_start = g_end
            var mid_idx = lo + (n_groups >> 1)
            mid_s[sp] = mid_idx
            ph_s[sp] = 1
            sp += 1
            lo_s[sp] = lo
            hi_s[sp] = lo + n_groups
            k_s[sp] = mid_idx
            ph_s[sp] = 0
        else:
            var pivot = a[unsafe_offset=mid_s[sp]]
            var lt_end = lo
            var cur = lo
            var gt_start = hi
            while cur < gt_start:
                var v = a[unsafe_offset=cur]
                if lt(v, pivot):
                    a[unsafe_offset=cur] = a[unsafe_offset=lt_end]
                    a[unsafe_offset=lt_end] = v
                    lt_end += 1
                    cur += 1
                elif lt(pivot, v):
                    gt_start -= 1
                    a[unsafe_offset=cur] = a[unsafe_offset=gt_start]
                    a[unsafe_offset=gt_start] = v
                else:
                    cur += 1
            if k < lt_end:
                hi_s[sp] = lt_end
                ph_s[sp] = 0
            elif k >= gt_start:
                lo_s[sp] = gt_start
                ph_s[sp] = 0
            else:
                sp -= 1


def _introselect_one[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](a: Pointer[T, MutUntrackedOrigin], lo_in: Int, hi_in: Int, k: Int):
    """Select rank ``k`` inside ``a[lo..hi)`` in guaranteed O(hi - lo) time."""
    var lo = lo_in
    var hi = hi_in
    var budget = 2 * _floor_log2(hi - lo + 1) + 4
    while hi - lo > _INTROSELECT_CUTOFF:
        if budget == 0:
            _bfprt_select[T, lt](a, lo, hi, k)
            return
        budget -= 1

        var mid = lo + ((hi - lo) >> 1)
        var last = hi - 1
        if lt(a[unsafe_offset=mid], a[unsafe_offset=lo]):
            var t = a[unsafe_offset=lo]
            a[unsafe_offset=lo] = a[unsafe_offset=mid]
            a[unsafe_offset=mid] = t
        if lt(a[unsafe_offset=last], a[unsafe_offset=lo]):
            var t = a[unsafe_offset=lo]
            a[unsafe_offset=lo] = a[unsafe_offset=last]
            a[unsafe_offset=last] = t
        if lt(a[unsafe_offset=last], a[unsafe_offset=mid]):
            var t = a[unsafe_offset=mid]
            a[unsafe_offset=mid] = a[unsafe_offset=last]
            a[unsafe_offset=last] = t

        var pivot = a[unsafe_offset=mid]
        var i = lo
        var j = last
        while True:
            i += 1
            while lt(a[unsafe_offset=i], pivot):
                i += 1
            j -= 1
            while lt(pivot, a[unsafe_offset=j]):
                j -= 1
            if i >= j:
                break
            var t = a[unsafe_offset=i]
            a[unsafe_offset=i] = a[unsafe_offset=j]
            a[unsafe_offset=j] = t

        if k <= j:
            hi = j + 1
        else:
            lo = j + 1
    _insertion_sort[T, lt](a, lo, hi)


def _introselect_multi[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](a: Pointer[T, MutUntrackedOrigin], n: Int, imm kth_sorted: List[Int]):
    """Partition ``a[0..n)`` around every rank in sorted, deduplicated ``kth_sorted``.
    """
    var nk = len(kth_sorted)
    if nk == 0 or n <= 1:
        return
    if n <= _INTROSELECT_CUTOFF:
        _insertion_sort[T, lt](a, 0, n)
        return
    if nk > 8:
        _introsort[T, lt](a, n)
        return
    var lo = 0
    for idx in range(nk):
        var k = kth_sorted[idx]
        if n - lo <= _INTROSELECT_CUTOFF:
            _insertion_sort[T, lt](a, lo, n)
            return
        _introselect_one[T, lt](a, lo, n, k)
        lo = k + 1


# ---------------------------------------------------------------------------
# Generic index-sorting & index-selection kernels (argsort / argpartition)
# ---------------------------------------------------------------------------


def _insertion_sort_idx[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    vals: Pointer[T, MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    lo: Int,
    hi: Int,
):
    """Stable indirect insertion sort on ``idx[lo..hi)``."""
    for i in range(lo + 1, hi):
        var key_idx = idx[unsafe_offset=i]
        var key_val = vals[unsafe_offset=Int(key_idx)]
        var j = i - 1
        while j >= lo and lt(
            key_val, vals[unsafe_offset=Int(idx[unsafe_offset=j])]
        ):
            idx[unsafe_offset=j + 1] = idx[unsafe_offset=j]
            j -= 1
        idx[unsafe_offset=j + 1] = key_idx


def _binary_insertion_sort_idx[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    vals: Pointer[T, MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    lo: Int,
    hi: Int,
    start_in: Int,
):
    var start = start_in
    if start == lo:
        start += 1
    for i in range(start, hi):
        var pivot_idx = idx[unsafe_offset=i]
        var pivot_val = vals[unsafe_offset=Int(pivot_idx)]
        var left = lo
        var right = i
        while left < right:
            var mid = left + ((right - left) >> 1)
            if lt(pivot_val, vals[unsafe_offset=Int(idx[unsafe_offset=mid])]):
                right = mid
            else:
                left = mid + 1
        var j = i
        while j > left:
            idx[unsafe_offset=j] = idx[unsafe_offset=j - 1]
            j -= 1
        idx[unsafe_offset=left] = pivot_idx


@always_inline
def _sift_down_idx[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    vals: Pointer[T, MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    lo: Int,
    start: Int,
    count: Int,
):
    var root = start
    var r_idx = idx[unsafe_offset=lo + root]
    var r_val = vals[unsafe_offset=Int(r_idx)]
    while True:
        var child = (root << 1) + 1
        if child >= count:
            break
        if child + 1 < count and lt(
            vals[unsafe_offset=Int(idx[unsafe_offset=lo + child])],
            vals[unsafe_offset=Int(idx[unsafe_offset=lo + child + 1])],
        ):
            child += 1
        if lt(r_val, vals[unsafe_offset=Int(idx[unsafe_offset=lo + child])]):
            idx[unsafe_offset=lo + root] = idx[unsafe_offset=lo + child]
            root = child
        else:
            break
    idx[unsafe_offset=lo + root] = r_idx


def _heapsort_idx[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    vals: Pointer[T, MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    lo: Int,
    hi: Int,
):
    var n = hi - lo
    if n <= 1:
        return
    var start = (n >> 1) - 1
    while start >= 0:
        _sift_down_idx[T, lt](vals, idx, lo, start, n)
        start -= 1
    var end = n - 1
    while end > 0:
        var top = idx[unsafe_offset=lo]
        idx[unsafe_offset=lo] = idx[unsafe_offset=lo + end]
        idx[unsafe_offset=lo + end] = top
        _sift_down_idx[T, lt](vals, idx, lo, 0, end)
        end -= 1


def _introsort_idx[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    vals: Pointer[T, MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    n: Int,
):
    if n <= 1:
        return
    if n <= _INTROSORT_CUTOFF:
        _insertion_sort_idx[T, lt](vals, idx, 0, n)
        return

    var lo_stack = Array[Int, 128](fill=0)
    var hi_stack = Array[Int, 128](fill=0)
    var dep_stack = Array[Int, 128](fill=0)
    var sp = 0

    var lo = 0
    var hi = n
    var depth = 2 * _floor_log2(n)

    while True:
        while hi - lo > _INTROSORT_CUTOFF:
            if depth == 0:
                _heapsort_idx[T, lt](vals, idx, lo, hi)
                lo = hi
                break
            depth -= 1

            var mid = lo + ((hi - lo) >> 1)
            var last = hi - 1
            if lt(
                vals[unsafe_offset=Int(idx[unsafe_offset=mid])],
                vals[unsafe_offset=Int(idx[unsafe_offset=lo])],
            ):
                var t = idx[unsafe_offset=lo]
                idx[unsafe_offset=lo] = idx[unsafe_offset=mid]
                idx[unsafe_offset=mid] = t
            if lt(
                vals[unsafe_offset=Int(idx[unsafe_offset=last])],
                vals[unsafe_offset=Int(idx[unsafe_offset=lo])],
            ):
                var t = idx[unsafe_offset=lo]
                idx[unsafe_offset=lo] = idx[unsafe_offset=last]
                idx[unsafe_offset=last] = t
            if lt(
                vals[unsafe_offset=Int(idx[unsafe_offset=last])],
                vals[unsafe_offset=Int(idx[unsafe_offset=mid])],
            ):
                var t = idx[unsafe_offset=mid]
                idx[unsafe_offset=mid] = idx[unsafe_offset=last]
                idx[unsafe_offset=last] = t

            var pivot = vals[unsafe_offset=Int(idx[unsafe_offset=mid])]
            var i = lo
            var j = last
            while True:
                i += 1
                while lt(vals[unsafe_offset=Int(idx[unsafe_offset=i])], pivot):
                    i += 1
                j -= 1
                while lt(pivot, vals[unsafe_offset=Int(idx[unsafe_offset=j])]):
                    j -= 1
                if i >= j:
                    break
                var t = idx[unsafe_offset=i]
                idx[unsafe_offset=i] = idx[unsafe_offset=j]
                idx[unsafe_offset=j] = t

            var split = j + 1
            if split - lo > hi - split:
                lo_stack[sp] = lo
                hi_stack[sp] = split
                dep_stack[sp] = depth
                sp += 1
                lo = split
            else:
                lo_stack[sp] = split
                hi_stack[sp] = hi
                dep_stack[sp] = depth
                sp += 1
                hi = split

        if hi - lo > 1:
            _insertion_sort_idx[T, lt](vals, idx, lo, hi)

        if sp == 0:
            break
        sp -= 1
        lo = lo_stack[sp]
        hi = hi_stack[sp]
        depth = dep_stack[sp]


@always_inline
def _upper_bound_idx[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    vals: Pointer[T, MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    lo_in: Int,
    hi_in: Int,
    key: T,
) -> Int:
    var lo = lo_in
    var hi = hi_in
    while lo < hi:
        var mid = lo + ((hi - lo) >> 1)
        if lt(key, vals[unsafe_offset=Int(idx[unsafe_offset=mid])]):
            hi = mid
        else:
            lo = mid + 1
    return lo


@always_inline
def _lower_bound_idx[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    vals: Pointer[T, MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    lo_in: Int,
    hi_in: Int,
    key: T,
) -> Int:
    var lo = lo_in
    var hi = hi_in
    while lo < hi:
        var mid = lo + ((hi - lo) >> 1)
        if lt(vals[unsafe_offset=Int(idx[unsafe_offset=mid])], key):
            lo = mid + 1
        else:
            hi = mid
    return lo


def _timsort_merge_idx[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    vals: Pointer[T, MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    tmp: Pointer[Int64, MutUntrackedOrigin],
    b1_in: Int,
    l1_in: Int,
    b2_in: Int,
    l2_in: Int,
):
    if not lt(
        vals[unsafe_offset=Int(idx[unsafe_offset=b2_in])],
        vals[unsafe_offset=Int(idx[unsafe_offset=b2_in - 1])],
    ):
        return

    var b1 = _upper_bound_idx[T, lt](
        vals,
        idx,
        b1_in,
        b1_in + l1_in,
        vals[unsafe_offset=Int(idx[unsafe_offset=b2_in])],
    )
    var l1 = (b1_in + l1_in) - b1
    if l1 == 0:
        return

    var end2 = _lower_bound_idx[T, lt](
        vals,
        idx,
        b2_in,
        b2_in + l2_in,
        vals[unsafe_offset=Int(idx[unsafe_offset=b1 + l1 - 1])],
    )
    var l2 = end2 - b2_in
    if l2 == 0:
        return

    var b2 = b2_in
    if l1 <= l2:
        for i in range(l1):
            tmp[unsafe_offset=i] = idx[unsafe_offset=b1 + i]
        var i = 0
        var j = b2
        var j_end = b2 + l2
        var dest = b1
        while i < l1 and j < j_end:
            if lt(
                vals[unsafe_offset=Int(idx[unsafe_offset=j])],
                vals[unsafe_offset=Int(tmp[unsafe_offset=i])],
            ):
                idx[unsafe_offset=dest] = idx[unsafe_offset=j]
                j += 1
            else:
                idx[unsafe_offset=dest] = tmp[unsafe_offset=i]
                i += 1
            dest += 1
        while i < l1:
            idx[unsafe_offset=dest] = tmp[unsafe_offset=i]
            i += 1
            dest += 1
    else:
        for j in range(l2):
            tmp[unsafe_offset=j] = idx[unsafe_offset=b2 + j]
        var i = b1 + l1 - 1
        var j = l2 - 1
        var dest = b2 + l2 - 1
        while i >= b1 and j >= 0:
            if lt(
                vals[unsafe_offset=Int(tmp[unsafe_offset=j])],
                vals[unsafe_offset=Int(idx[unsafe_offset=i])],
            ):
                idx[unsafe_offset=dest] = idx[unsafe_offset=i]
                i -= 1
            else:
                idx[unsafe_offset=dest] = tmp[unsafe_offset=j]
                j -= 1
            dest -= 1
        while j >= 0:
            idx[unsafe_offset=dest] = tmp[unsafe_offset=j]
            j -= 1
            dest -= 1


def _timsort_idx[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    vals: Pointer[T, MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    tmp: Pointer[Int64, MutUntrackedOrigin],
    n: Int,
):
    if n <= 1:
        return
    if n <= 32:
        _insertion_sort_idx[T, lt](vals, idx, 0, n)
        return

    var minrun = _timsort_minrun(n)
    var run_base = Array[Int, 85](fill=0)
    var run_len = Array[Int, 85](fill=0)
    var sp = 0

    var lo = 0
    while lo < n:
        var hi = lo + 1
        if hi < n:
            if lt(
                vals[unsafe_offset=Int(idx[unsafe_offset=hi])],
                vals[unsafe_offset=Int(idx[unsafe_offset=lo])],
            ):
                hi += 1
                while hi < n and lt(
                    vals[unsafe_offset=Int(idx[unsafe_offset=hi])],
                    vals[unsafe_offset=Int(idx[unsafe_offset=hi - 1])],
                ):
                    hi += 1
                _reverse_slice[Int64](idx, lo, hi)
            else:
                hi += 1
                while hi < n and not lt(
                    vals[unsafe_offset=Int(idx[unsafe_offset=hi])],
                    vals[unsafe_offset=Int(idx[unsafe_offset=hi - 1])],
                ):
                    hi += 1
        var rlen = hi - lo
        if rlen == n:
            return
        if rlen < minrun:
            var force = lo + minrun
            if force > n:
                force = n
            _binary_insertion_sort_idx[T, lt](vals, idx, lo, force, hi)
            rlen = force - lo
        run_base[sp] = lo
        run_len[sp] = rlen
        sp += 1
        lo += rlen

        while sp > 1:
            var k = sp - 2
            var merge_it = False
            if (k > 0 and run_len[k - 1] <= run_len[k] + run_len[k + 1]) or (
                k > 1 and run_len[k - 2] <= run_len[k - 1] + run_len[k]
            ):
                if run_len[k - 1] < run_len[k + 1]:
                    k -= 1
                merge_it = True
            elif run_len[k] <= run_len[k + 1]:
                merge_it = True
            if not merge_it:
                break
            _timsort_merge_idx[T, lt](
                vals,
                idx,
                tmp,
                run_base[k],
                run_len[k],
                run_base[k + 1],
                run_len[k + 1],
            )
            run_len[k] += run_len[k + 1]
            if k + 2 < sp:
                run_base[k + 1] = run_base[k + 2]
                run_len[k + 1] = run_len[k + 2]
            sp -= 1

    while sp > 1:
        var k = sp - 2
        if k > 0 and run_len[k - 1] < run_len[k + 1]:
            k -= 1
        _timsort_merge_idx[T, lt](
            vals,
            idx,
            tmp,
            run_base[k],
            run_len[k],
            run_base[k + 1],
            run_len[k + 1],
        )
        run_len[k] += run_len[k + 1]
        if k + 2 < sp:
            run_base[k + 1] = run_base[k + 2]
            run_len[k + 1] = run_len[k + 2]
        sp -= 1


def _bfprt_select_idx[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    vals: Pointer[T, MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    lo_in: Int,
    hi_in: Int,
    k_in: Int,
):
    var lo_s = Array[Int, 64](fill=0)
    var hi_s = Array[Int, 64](fill=0)
    var k_s = Array[Int, 64](fill=0)
    var mid_s = Array[Int, 64](fill=0)
    var ph_s = Array[Int, 64](fill=0)
    var sp = 0
    lo_s[0] = lo_in
    hi_s[0] = hi_in
    k_s[0] = k_in
    ph_s[0] = 0

    while sp >= 0:
        var lo = lo_s[sp]
        var hi = hi_s[sp]
        var k = k_s[sp]
        if ph_s[sp] == 0:
            if hi - lo <= _INTROSELECT_CUTOFF:
                _insertion_sort_idx[T, lt](vals, idx, lo, hi)
                sp -= 1
                continue
            var n_groups = 0
            var g_start = lo
            while g_start < hi:
                var g_end = g_start + 5
                if g_end > hi:
                    g_end = hi
                _insertion_sort_idx[T, lt](vals, idx, g_start, g_end)
                var med = g_start + ((g_end - g_start) >> 1)
                var tmp = idx[unsafe_offset=lo + n_groups]
                idx[unsafe_offset=lo + n_groups] = idx[unsafe_offset=med]
                idx[unsafe_offset=med] = tmp
                n_groups += 1
                g_start = g_end
            var mid_pos = lo + (n_groups >> 1)
            mid_s[sp] = mid_pos
            ph_s[sp] = 1
            sp += 1
            lo_s[sp] = lo
            hi_s[sp] = lo + n_groups
            k_s[sp] = mid_pos
            ph_s[sp] = 0
        else:
            var pivot = vals[unsafe_offset=Int(idx[unsafe_offset=mid_s[sp]])]
            var lt_end = lo
            var cur = lo
            var gt_start = hi
            while cur < gt_start:
                var cur_idx = idx[unsafe_offset=cur]
                var v = vals[unsafe_offset=Int(cur_idx)]
                if lt(v, pivot):
                    idx[unsafe_offset=cur] = idx[unsafe_offset=lt_end]
                    idx[unsafe_offset=lt_end] = cur_idx
                    lt_end += 1
                    cur += 1
                elif lt(pivot, v):
                    gt_start -= 1
                    idx[unsafe_offset=cur] = idx[unsafe_offset=gt_start]
                    idx[unsafe_offset=gt_start] = cur_idx
                else:
                    cur += 1
            if k < lt_end:
                hi_s[sp] = lt_end
                ph_s[sp] = 0
            elif k >= gt_start:
                lo_s[sp] = gt_start
                ph_s[sp] = 0
            else:
                sp -= 1


def _introselect_one_idx[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    vals: Pointer[T, MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    lo_in: Int,
    hi_in: Int,
    k: Int,
):
    var lo = lo_in
    var hi = hi_in
    var budget = 2 * _floor_log2(hi - lo + 1) + 4
    while hi - lo > _INTROSELECT_CUTOFF:
        if budget == 0:
            _bfprt_select_idx[T, lt](vals, idx, lo, hi, k)
            return
        budget -= 1

        var mid = lo + ((hi - lo) >> 1)
        var last = hi - 1
        if lt(
            vals[unsafe_offset=Int(idx[unsafe_offset=mid])],
            vals[unsafe_offset=Int(idx[unsafe_offset=lo])],
        ):
            var t = idx[unsafe_offset=lo]
            idx[unsafe_offset=lo] = idx[unsafe_offset=mid]
            idx[unsafe_offset=mid] = t
        if lt(
            vals[unsafe_offset=Int(idx[unsafe_offset=last])],
            vals[unsafe_offset=Int(idx[unsafe_offset=lo])],
        ):
            var t = idx[unsafe_offset=lo]
            idx[unsafe_offset=lo] = idx[unsafe_offset=last]
            idx[unsafe_offset=last] = t
        if lt(
            vals[unsafe_offset=Int(idx[unsafe_offset=last])],
            vals[unsafe_offset=Int(idx[unsafe_offset=mid])],
        ):
            var t = idx[unsafe_offset=mid]
            idx[unsafe_offset=mid] = idx[unsafe_offset=last]
            idx[unsafe_offset=last] = t

        var pivot = vals[unsafe_offset=Int(idx[unsafe_offset=mid])]
        var i = lo
        var j = last
        while True:
            i += 1
            while lt(vals[unsafe_offset=Int(idx[unsafe_offset=i])], pivot):
                i += 1
            j -= 1
            while lt(pivot, vals[unsafe_offset=Int(idx[unsafe_offset=j])]):
                j -= 1
            if i >= j:
                break
            var t = idx[unsafe_offset=i]
            idx[unsafe_offset=i] = idx[unsafe_offset=j]
            idx[unsafe_offset=j] = t

        if k <= j:
            hi = j + 1
        else:
            lo = j + 1
    _insertion_sort_idx[T, lt](vals, idx, lo, hi)


def _introselect_multi_idx[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    vals: Pointer[T, MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    n: Int,
    imm kth_sorted: List[Int],
):
    var nk = len(kth_sorted)
    if nk == 0 or n <= 1:
        return
    if n <= _INTROSELECT_CUTOFF:
        _insertion_sort_idx[T, lt](vals, idx, 0, n)
        return
    if nk > 8:
        _introsort_idx[T, lt](vals, idx, n)
        return
    var lo = 0
    for pos in range(nk):
        var k = kth_sorted[pos]
        if n - lo <= _INTROSELECT_CUTOFF:
            _insertion_sort_idx[T, lt](vals, idx, lo, n)
            return
        _introselect_one_idx[T, lt](vals, idx, lo, n, k)
        lo = k + 1


# ---------------------------------------------------------------------------
# Kind-dispatched buffer drivers (with NaN-free fast path for floats/complex)
# ---------------------------------------------------------------------------


def _run_sort_buf[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    buf: Pointer[T, MutUntrackedOrigin],
    tmp: Pointer[T, MutUntrackedOrigin],
    n: Int,
    kind: UInt8,
):
    if kind == _KIND_STABLE:
        _timsort[T, lt](buf, tmp, n)
    elif kind == _KIND_HEAP:
        _heapsort[T, lt](buf, 0, n)
    else:
        _introsort[T, lt](buf, n)


def _run_argsort_buf[
    T: ImplicitlyCopyable & Deinitable,
    lt: def(T, T) thin -> Bool,
](
    vals: Pointer[T, MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    tmp: Pointer[Int64, MutUntrackedOrigin],
    n: Int,
    kind: UInt8,
):
    if kind == _KIND_STABLE:
        _timsort_idx[T, lt](vals, idx, tmp, n)
    elif kind == _KIND_HEAP:
        _heapsort_idx[T, lt](vals, idx, 0, n)
    else:
        _introsort_idx[T, lt](vals, idx, n)


def _sort_buf_real[
    dt: DType
](
    buf: Pointer[Scalar[dt], MutUntrackedOrigin],
    tmp: Pointer[Scalar[dt], MutUntrackedOrigin],
    n: Int,
    kind: UInt8,
):
    comptime is_fp = (
        dt == DType.float16 or dt == DType.float32 or dt == DType.float64
    )
    comptime if is_fp:
        if _has_nan_real[dt](buf, n):
            _run_sort_buf[Scalar[dt], _lt_real[dt, True]](buf, tmp, n, kind)
            return
    _run_sort_buf[Scalar[dt], _lt_real[dt, False]](buf, tmp, n, kind)


def _sort_buf_complex[
    dt: DType
](
    buf: Pointer[ComplexSIMD[dt, 1], MutUntrackedOrigin],
    tmp: Pointer[ComplexSIMD[dt, 1], MutUntrackedOrigin],
    n: Int,
    kind: UInt8,
):
    if _has_nan_complex[dt](buf, n):
        _run_sort_buf[ComplexSIMD[dt, 1], _lt_complex[dt, True]](
            buf, tmp, n, kind
        )
    else:
        _run_sort_buf[ComplexSIMD[dt, 1], _lt_complex[dt, False]](
            buf, tmp, n, kind
        )


def _argsort_buf_real[
    dt: DType
](
    vals: Pointer[Scalar[dt], MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    tmp: Pointer[Int64, MutUntrackedOrigin],
    n: Int,
    kind: UInt8,
):
    comptime is_fp = (
        dt == DType.float16 or dt == DType.float32 or dt == DType.float64
    )
    comptime if is_fp:
        if _has_nan_real[dt](vals, n):
            _run_argsort_buf[Scalar[dt], _lt_real[dt, True]](
                vals, idx, tmp, n, kind
            )
            return
    _run_argsort_buf[Scalar[dt], _lt_real[dt, False]](vals, idx, tmp, n, kind)


def _argsort_buf_complex[
    dt: DType
](
    vals: Pointer[ComplexSIMD[dt, 1], MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    tmp: Pointer[Int64, MutUntrackedOrigin],
    n: Int,
    kind: UInt8,
):
    if _has_nan_complex[dt](vals, n):
        _run_argsort_buf[ComplexSIMD[dt, 1], _lt_complex[dt, True]](
            vals, idx, tmp, n, kind
        )
    else:
        _run_argsort_buf[ComplexSIMD[dt, 1], _lt_complex[dt, False]](
            vals, idx, tmp, n, kind
        )


def _partition_buf_real[
    dt: DType
](
    buf: Pointer[Scalar[dt], MutUntrackedOrigin],
    n: Int,
    imm kth_sorted: List[Int],
):
    comptime is_fp = (
        dt == DType.float16 or dt == DType.float32 or dt == DType.float64
    )
    comptime if is_fp:
        if _has_nan_real[dt](buf, n):
            _introselect_multi[Scalar[dt], _lt_real[dt, True]](
                buf, n, kth_sorted
            )
            return
    _introselect_multi[Scalar[dt], _lt_real[dt, False]](buf, n, kth_sorted)


def _partition_buf_complex[
    dt: DType
](
    buf: Pointer[ComplexSIMD[dt, 1], MutUntrackedOrigin],
    n: Int,
    imm kth_sorted: List[Int],
):
    if _has_nan_complex[dt](buf, n):
        _introselect_multi[ComplexSIMD[dt, 1], _lt_complex[dt, True]](
            buf, n, kth_sorted
        )
    else:
        _introselect_multi[ComplexSIMD[dt, 1], _lt_complex[dt, False]](
            buf, n, kth_sorted
        )


def _argpartition_buf_real[
    dt: DType
](
    vals: Pointer[Scalar[dt], MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    n: Int,
    imm kth_sorted: List[Int],
):
    comptime is_fp = (
        dt == DType.float16 or dt == DType.float32 or dt == DType.float64
    )
    comptime if is_fp:
        if _has_nan_real[dt](vals, n):
            _introselect_multi_idx[Scalar[dt], _lt_real[dt, True]](
                vals, idx, n, kth_sorted
            )
            return
    _introselect_multi_idx[Scalar[dt], _lt_real[dt, False]](
        vals, idx, n, kth_sorted
    )


def _argpartition_buf_complex[
    dt: DType
](
    vals: Pointer[ComplexSIMD[dt, 1], MutUntrackedOrigin],
    idx: Pointer[Int64, MutUntrackedOrigin],
    n: Int,
    imm kth_sorted: List[Int],
):
    if _has_nan_complex[dt](vals, n):
        _introselect_multi_idx[ComplexSIMD[dt, 1], _lt_complex[dt, True]](
            vals, idx, n, kth_sorted
        )
    else:
        _introselect_multi_idx[ComplexSIMD[dt, 1], _lt_complex[dt, False]](
            vals, idx, n, kth_sorted
        )


# ---------------------------------------------------------------------------
# Lane drivers (hoisted scratch + contiguous aligned zero-copy fast path)
# ---------------------------------------------------------------------------


def _sort_lanes_real[dt: DType](mut array: NDArray, axis: Int, kind: UInt8):
    var axis_dim = array.shape(axis)
    if axis_dim <= 1:
        return
    var axis_stride = array.stride(axis)
    var outer_shape = _lane_shape(array, axis)
    var outer_strides = _lane_strides(array, axis)
    var outer_count = shape_size(outer_shape)
    if outer_count == 0:
        return
    var outer_ndim = len(outer_shape)
    var index = List[Int](length=outer_ndim, fill=0)
    var ptr = array.buffer_ptr()
    var base = array.offset()

    comptime itemsize = Int(size_of[Scalar[dt]]())
    comptime alignment = Int(align_of[Scalar[dt]]())
    var need_merge = kind == _KIND_STABLE
    var tmp_buf = _RawBuf[Scalar[dt]](axis_dim if need_merge else 0)
    var lane_buf = _RawBuf[Scalar[dt]](
        0 if axis_stride == itemsize else axis_dim
    )

    for _ in range(outer_count):
        var lane_base = base + _offset_at(index, outer_strides, outer_ndim)
        if axis_stride == itemsize and (Int(ptr) + lane_base) % alignment == 0:
            var typed = ptr.unsafe_offset(lane_base).unsafe_bitcast[
                Scalar[dt]
            ]()
            _sort_buf_real[dt](typed, tmp_buf.ptr, axis_dim, kind)
        else:
            var lptr = lane_buf.ptr
            if lane_buf.cap == 0:
                # Contiguous but unaligned lane: allocate temporary fallback.
                var unaligned = _RawBuf[Scalar[dt]](axis_dim)
                for i in range(axis_dim):
                    unaligned.ptr[unsafe_offset=i] = load_scalar[dt](
                        ptr, lane_base + i * axis_stride
                    )
                _sort_buf_real[dt](unaligned.ptr, tmp_buf.ptr, axis_dim, kind)
                for i in range(axis_dim):
                    store_scalar[dt](
                        ptr,
                        lane_base + i * axis_stride,
                        unaligned.ptr[unsafe_offset=i],
                    )
                keep_alive(unaligned)
            else:
                for i in range(axis_dim):
                    lptr[unsafe_offset=i] = load_scalar[dt](
                        ptr, lane_base + i * axis_stride
                    )
                _sort_buf_real[dt](lptr, tmp_buf.ptr, axis_dim, kind)
                for i in range(axis_dim):
                    store_scalar[dt](
                        ptr,
                        lane_base + i * axis_stride,
                        lptr[unsafe_offset=i],
                    )
        if outer_ndim > 0:
            _advance(index, outer_shape, outer_ndim)
    keep_alive(tmp_buf)
    keep_alive(lane_buf)
    keep_alive(array)


def _sort_lanes_complex[dt: DType](mut array: NDArray, axis: Int, kind: UInt8):
    var axis_dim = array.shape(axis)
    if axis_dim <= 1:
        return
    var axis_stride = array.stride(axis)
    var outer_shape = _lane_shape(array, axis)
    var outer_strides = _lane_strides(array, axis)
    var outer_count = shape_size(outer_shape)
    if outer_count == 0:
        return
    var outer_ndim = len(outer_shape)
    var index = List[Int](length=outer_ndim, fill=0)
    var ptr = array.buffer_ptr()
    var base = array.offset()

    var need_merge = kind == _KIND_STABLE
    var lane_buf = _RawBuf[ComplexSIMD[dt, 1]](axis_dim)
    var tmp_buf = _RawBuf[ComplexSIMD[dt, 1]](axis_dim if need_merge else 0)
    var lptr = lane_buf.ptr

    for _ in range(outer_count):
        var lane_base = base + _offset_at(index, outer_strides, outer_ndim)
        for i in range(axis_dim):
            lptr[unsafe_offset=i] = load_complex_scalar[dt](
                ptr, lane_base + i * axis_stride
            )
        _sort_buf_complex[dt](lptr, tmp_buf.ptr, axis_dim, kind)
        for i in range(axis_dim):
            store_complex_scalar[dt](
                ptr, lane_base + i * axis_stride, lptr[unsafe_offset=i]
            )
        if outer_ndim > 0:
            _advance(index, outer_shape, outer_ndim)
    keep_alive(tmp_buf)
    keep_alive(lane_buf)
    keep_alive(array)


def _sort_lanes_dispatch(mut array: NDArray, axis: Int, kind: UInt8) raises:
    var code = array.dtype().code
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _sort_lanes_complex[dt](array, axis, kind)
            else:
                _sort_lanes_real[dt](array, axis, kind)
            return
    raise Error("TypeError: unsupported dtype for sort")


def _argsort_lanes_real[
    dt: DType
](imm array: NDArray, mut out: NDArray, axis: Int, kind: UInt8):
    var axis_dim = array.shape(axis)
    var axis_stride = array.stride(axis)
    var outer_shape = _lane_shape(array, axis)
    var outer_strides = _lane_strides(array, axis)
    var out_outer_strides = _lane_strides(out, axis)
    var out_axis_stride = out.stride(axis)
    var outer_count = shape_size(outer_shape)
    if outer_count == 0 or axis_dim == 0:
        return
    var outer_ndim = len(outer_shape)
    var index = List[Int](length=outer_ndim, fill=0)
    var ptr = array.buffer_ptr()
    var out_ptr = out.buffer_ptr()
    var base = array.offset()

    comptime itemsize = Int(size_of[Scalar[dt]]())
    comptime alignment = Int(align_of[Scalar[dt]]())
    var need_merge = kind == _KIND_STABLE
    var val_buf = _RawBuf[Scalar[dt]](
        0 if axis_stride == itemsize else axis_dim
    )
    var idx_buf = _RawBuf[Int64](0 if out_axis_stride == 8 else axis_dim)
    var tmp_idx = _RawBuf[Int64](axis_dim if need_merge else 0)

    for _ in range(outer_count):
        var lane_base = base + _offset_at(index, outer_strides, outer_ndim)
        var out_base = out.offset() + _offset_at(
            index, out_outer_strides, outer_ndim
        )
        var direct_val = (
            axis_stride == itemsize and (Int(ptr) + lane_base) % alignment == 0
        )
        var direct_out = (
            out_axis_stride == 8 and (Int(out_ptr) + out_base) % 8 == 0
        )

        var iptr: Pointer[Int64, MutUntrackedOrigin]
        if direct_out:
            iptr = out_ptr.unsafe_offset(out_base).unsafe_bitcast[Int64]()
        else:
            iptr = idx_buf.ptr
        for i in range(axis_dim):
            iptr[unsafe_offset=i] = Int64(i)

        if direct_val:
            var vptr = ptr.unsafe_offset(lane_base).unsafe_bitcast[Scalar[dt]]()
            _argsort_buf_real[dt](vptr, iptr, tmp_idx.ptr, axis_dim, kind)
        elif val_buf.cap > 0:
            var vptr = val_buf.ptr
            for i in range(axis_dim):
                vptr[unsafe_offset=i] = load_scalar[dt](
                    ptr, lane_base + i * axis_stride
                )
            _argsort_buf_real[dt](vptr, iptr, tmp_idx.ptr, axis_dim, kind)
        else:
            var unaligned = _RawBuf[Scalar[dt]](axis_dim)
            for i in range(axis_dim):
                unaligned.ptr[unsafe_offset=i] = load_scalar[dt](
                    ptr, lane_base + i * axis_stride
                )
            _argsort_buf_real[dt](
                unaligned.ptr, iptr, tmp_idx.ptr, axis_dim, kind
            )
            keep_alive(unaligned)

        if not direct_out:
            for i in range(axis_dim):
                store_scalar[DType.int64](
                    out_ptr,
                    out_base + i * out_axis_stride,
                    iptr[unsafe_offset=i],
                )
        if outer_ndim > 0:
            _advance(index, outer_shape, outer_ndim)
    keep_alive(val_buf)
    keep_alive(idx_buf)
    keep_alive(tmp_idx)
    keep_alive(array)
    keep_alive(out)


def _argsort_lanes_complex[
    dt: DType
](imm array: NDArray, mut out: NDArray, axis: Int, kind: UInt8):
    var axis_dim = array.shape(axis)
    var axis_stride = array.stride(axis)
    var outer_shape = _lane_shape(array, axis)
    var outer_strides = _lane_strides(array, axis)
    var out_outer_strides = _lane_strides(out, axis)
    var out_axis_stride = out.stride(axis)
    var outer_count = shape_size(outer_shape)
    if outer_count == 0 or axis_dim == 0:
        return
    var outer_ndim = len(outer_shape)
    var index = List[Int](length=outer_ndim, fill=0)
    var ptr = array.buffer_ptr()
    var out_ptr = out.buffer_ptr()
    var base = array.offset()

    var need_merge = kind == _KIND_STABLE
    var val_buf = _RawBuf[ComplexSIMD[dt, 1]](axis_dim)
    var idx_buf = _RawBuf[Int64](0 if out_axis_stride == 8 else axis_dim)
    var tmp_idx = _RawBuf[Int64](axis_dim if need_merge else 0)
    var vptr = val_buf.ptr

    for _ in range(outer_count):
        var lane_base = base + _offset_at(index, outer_strides, outer_ndim)
        var out_base = out.offset() + _offset_at(
            index, out_outer_strides, outer_ndim
        )
        var direct_out = (
            out_axis_stride == 8 and (Int(out_ptr) + out_base) % 8 == 0
        )
        var iptr: Pointer[Int64, MutUntrackedOrigin]
        if direct_out:
            iptr = out_ptr.unsafe_offset(out_base).unsafe_bitcast[Int64]()
        else:
            iptr = idx_buf.ptr
        for i in range(axis_dim):
            vptr[unsafe_offset=i] = load_complex_scalar[dt](
                ptr, lane_base + i * axis_stride
            )
            iptr[unsafe_offset=i] = Int64(i)
        _argsort_buf_complex[dt](vptr, iptr, tmp_idx.ptr, axis_dim, kind)
        if not direct_out:
            for i in range(axis_dim):
                store_scalar[DType.int64](
                    out_ptr,
                    out_base + i * out_axis_stride,
                    iptr[unsafe_offset=i],
                )
        if outer_ndim > 0:
            _advance(index, outer_shape, outer_ndim)
    keep_alive(val_buf)
    keep_alive(idx_buf)
    keep_alive(tmp_idx)
    keep_alive(array)
    keep_alive(out)


def _argsort_lanes_dispatch(
    imm array: NDArray, mut out: NDArray, axis: Int, kind: UInt8
) raises:
    var code = array.dtype().code
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _argsort_lanes_complex[dt](array, out, axis, kind)
            else:
                _argsort_lanes_real[dt](array, out, axis, kind)
            return
    raise Error("TypeError: unsupported dtype for argsort")


def _partition_lanes_real[
    dt: DType
](mut array: NDArray, axis: Int, imm kth_sorted: List[Int]):
    var axis_dim = array.shape(axis)
    if axis_dim <= 1 or len(kth_sorted) == 0:
        return
    var axis_stride = array.stride(axis)
    var outer_shape = _lane_shape(array, axis)
    var outer_strides = _lane_strides(array, axis)
    var outer_count = shape_size(outer_shape)
    if outer_count == 0:
        return
    var outer_ndim = len(outer_shape)
    var index = List[Int](length=outer_ndim, fill=0)
    var ptr = array.buffer_ptr()
    var base = array.offset()

    comptime itemsize = Int(size_of[Scalar[dt]]())
    comptime alignment = Int(align_of[Scalar[dt]]())
    var lane_buf = _RawBuf[Scalar[dt]](
        0 if axis_stride == itemsize else axis_dim
    )

    for _ in range(outer_count):
        var lane_base = base + _offset_at(index, outer_strides, outer_ndim)
        if axis_stride == itemsize and (Int(ptr) + lane_base) % alignment == 0:
            var typed = ptr.unsafe_offset(lane_base).unsafe_bitcast[
                Scalar[dt]
            ]()
            _partition_buf_real[dt](typed, axis_dim, kth_sorted)
        elif lane_buf.cap > 0:
            var lptr = lane_buf.ptr
            for i in range(axis_dim):
                lptr[unsafe_offset=i] = load_scalar[dt](
                    ptr, lane_base + i * axis_stride
                )
            _partition_buf_real[dt](lptr, axis_dim, kth_sorted)
            for i in range(axis_dim):
                store_scalar[dt](
                    ptr, lane_base + i * axis_stride, lptr[unsafe_offset=i]
                )
        else:
            var unaligned = _RawBuf[Scalar[dt]](axis_dim)
            for i in range(axis_dim):
                unaligned.ptr[unsafe_offset=i] = load_scalar[dt](
                    ptr, lane_base + i * axis_stride
                )
            _partition_buf_real[dt](unaligned.ptr, axis_dim, kth_sorted)
            for i in range(axis_dim):
                store_scalar[dt](
                    ptr,
                    lane_base + i * axis_stride,
                    unaligned.ptr[unsafe_offset=i],
                )
            keep_alive(unaligned)
        if outer_ndim > 0:
            _advance(index, outer_shape, outer_ndim)
    keep_alive(lane_buf)
    keep_alive(array)


def _partition_lanes_complex[
    dt: DType
](mut array: NDArray, axis: Int, imm kth_sorted: List[Int]):
    var axis_dim = array.shape(axis)
    if axis_dim <= 1 or len(kth_sorted) == 0:
        return
    var axis_stride = array.stride(axis)
    var outer_shape = _lane_shape(array, axis)
    var outer_strides = _lane_strides(array, axis)
    var outer_count = shape_size(outer_shape)
    if outer_count == 0:
        return
    var outer_ndim = len(outer_shape)
    var index = List[Int](length=outer_ndim, fill=0)
    var ptr = array.buffer_ptr()
    var base = array.offset()

    var lane_buf = _RawBuf[ComplexSIMD[dt, 1]](axis_dim)
    var lptr = lane_buf.ptr
    for _ in range(outer_count):
        var lane_base = base + _offset_at(index, outer_strides, outer_ndim)
        for i in range(axis_dim):
            lptr[unsafe_offset=i] = load_complex_scalar[dt](
                ptr, lane_base + i * axis_stride
            )
        _partition_buf_complex[dt](lptr, axis_dim, kth_sorted)
        for i in range(axis_dim):
            store_complex_scalar[dt](
                ptr, lane_base + i * axis_stride, lptr[unsafe_offset=i]
            )
        if outer_ndim > 0:
            _advance(index, outer_shape, outer_ndim)
    keep_alive(lane_buf)
    keep_alive(array)


def _partition_lanes_dispatch(
    mut array: NDArray, axis: Int, imm kth_sorted: List[Int]
) raises:
    var code = array.dtype().code
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _partition_lanes_complex[dt](array, axis, kth_sorted)
            else:
                _partition_lanes_real[dt](array, axis, kth_sorted)
            return
    raise Error("TypeError: unsupported dtype for partition")


def _argpartition_lanes_real[
    dt: DType
](imm array: NDArray, mut out: NDArray, axis: Int, imm kth_sorted: List[Int],):
    var axis_dim = array.shape(axis)
    var axis_stride = array.stride(axis)
    var outer_shape = _lane_shape(array, axis)
    var outer_strides = _lane_strides(array, axis)
    var out_outer_strides = _lane_strides(out, axis)
    var out_axis_stride = out.stride(axis)
    var outer_count = shape_size(outer_shape)
    if outer_count == 0 or axis_dim == 0:
        return
    var outer_ndim = len(outer_shape)
    var index = List[Int](length=outer_ndim, fill=0)
    var ptr = array.buffer_ptr()
    var out_ptr = out.buffer_ptr()
    var base = array.offset()

    comptime itemsize = Int(size_of[Scalar[dt]]())
    comptime alignment = Int(align_of[Scalar[dt]]())
    var val_buf = _RawBuf[Scalar[dt]](
        0 if axis_stride == itemsize else axis_dim
    )
    var idx_buf = _RawBuf[Int64](0 if out_axis_stride == 8 else axis_dim)

    for _ in range(outer_count):
        var lane_base = base + _offset_at(index, outer_strides, outer_ndim)
        var out_base = out.offset() + _offset_at(
            index, out_outer_strides, outer_ndim
        )
        var direct_val = (
            axis_stride == itemsize and (Int(ptr) + lane_base) % alignment == 0
        )
        var direct_out = (
            out_axis_stride == 8 and (Int(out_ptr) + out_base) % 8 == 0
        )
        var iptr: Pointer[Int64, MutUntrackedOrigin]
        if direct_out:
            iptr = out_ptr.unsafe_offset(out_base).unsafe_bitcast[Int64]()
        else:
            iptr = idx_buf.ptr
        for i in range(axis_dim):
            iptr[unsafe_offset=i] = Int64(i)

        if len(kth_sorted) > 0:
            if direct_val:
                var vptr = ptr.unsafe_offset(lane_base).unsafe_bitcast[
                    Scalar[dt]
                ]()
                _argpartition_buf_real[dt](vptr, iptr, axis_dim, kth_sorted)
            elif val_buf.cap > 0:
                var vptr = val_buf.ptr
                for i in range(axis_dim):
                    vptr[unsafe_offset=i] = load_scalar[dt](
                        ptr, lane_base + i * axis_stride
                    )
                _argpartition_buf_real[dt](vptr, iptr, axis_dim, kth_sorted)
            else:
                var unaligned = _RawBuf[Scalar[dt]](axis_dim)
                for i in range(axis_dim):
                    unaligned.ptr[unsafe_offset=i] = load_scalar[dt](
                        ptr, lane_base + i * axis_stride
                    )
                _argpartition_buf_real[dt](
                    unaligned.ptr, iptr, axis_dim, kth_sorted
                )
                keep_alive(unaligned)

        if not direct_out:
            for i in range(axis_dim):
                store_scalar[DType.int64](
                    out_ptr,
                    out_base + i * out_axis_stride,
                    iptr[unsafe_offset=i],
                )
        if outer_ndim > 0:
            _advance(index, outer_shape, outer_ndim)
    keep_alive(val_buf)
    keep_alive(idx_buf)
    keep_alive(array)
    keep_alive(out)


def _argpartition_lanes_complex[
    dt: DType
](imm array: NDArray, mut out: NDArray, axis: Int, imm kth_sorted: List[Int],):
    var axis_dim = array.shape(axis)
    var axis_stride = array.stride(axis)
    var outer_shape = _lane_shape(array, axis)
    var outer_strides = _lane_strides(array, axis)
    var out_outer_strides = _lane_strides(out, axis)
    var out_axis_stride = out.stride(axis)
    var outer_count = shape_size(outer_shape)
    if outer_count == 0 or axis_dim == 0:
        return
    var outer_ndim = len(outer_shape)
    var index = List[Int](length=outer_ndim, fill=0)
    var ptr = array.buffer_ptr()
    var out_ptr = out.buffer_ptr()
    var base = array.offset()

    var val_buf = _RawBuf[ComplexSIMD[dt, 1]](axis_dim)
    var idx_buf = _RawBuf[Int64](0 if out_axis_stride == 8 else axis_dim)
    var vptr = val_buf.ptr

    for _ in range(outer_count):
        var lane_base = base + _offset_at(index, outer_strides, outer_ndim)
        var out_base = out.offset() + _offset_at(
            index, out_outer_strides, outer_ndim
        )
        var direct_out = (
            out_axis_stride == 8 and (Int(out_ptr) + out_base) % 8 == 0
        )
        var iptr: Pointer[Int64, MutUntrackedOrigin]
        if direct_out:
            iptr = out_ptr.unsafe_offset(out_base).unsafe_bitcast[Int64]()
        else:
            iptr = idx_buf.ptr
        for i in range(axis_dim):
            vptr[unsafe_offset=i] = load_complex_scalar[dt](
                ptr, lane_base + i * axis_stride
            )
            iptr[unsafe_offset=i] = Int64(i)
        if len(kth_sorted) > 0:
            _argpartition_buf_complex[dt](vptr, iptr, axis_dim, kth_sorted)
        if not direct_out:
            for i in range(axis_dim):
                store_scalar[DType.int64](
                    out_ptr,
                    out_base + i * out_axis_stride,
                    iptr[unsafe_offset=i],
                )
        if outer_ndim > 0:
            _advance(index, outer_shape, outer_ndim)
    keep_alive(val_buf)
    keep_alive(idx_buf)
    keep_alive(array)
    keep_alive(out)


def _argpartition_lanes_dispatch(
    imm array: NDArray,
    mut out: NDArray,
    axis: Int,
    imm kth_sorted: List[Int],
) raises:
    var code = array.dtype().code
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _argpartition_lanes_complex[dt](array, out, axis, kth_sorted)
            else:
                _argpartition_lanes_real[dt](array, out, axis, kth_sorted)
            return
    raise Error("TypeError: unsupported dtype for argpartition")


# ---------------------------------------------------------------------------
# Public sort / argsort
# ---------------------------------------------------------------------------


def sort(
    a: NDArray,
    axis: Optional[Int] = -1,
    kind: Optional[String] = None,
) raises -> NDArray:
    """Return a sorted copy (NumPy ``np.sort``)."""
    var token = _sort_kind(kind)
    if not axis:
        var result = a.flatten("C")
        _sort_lanes_dispatch(result, 0, token)
        return result^
    var ax = normalize_axis(axis.value(), a.ndim())
    var result = _keep_order_copy(a)
    _sort_lanes_dispatch(result, ax, token)
    return result^


def sort_inplace(
    mut a: NDArray,
    axis: Int = -1,
    kind: Optional[String] = None,
) raises:
    """Sort ``a`` in place (``NDArray.sort``)."""
    var token = _sort_kind(kind)
    var ax = normalize_axis(axis, a.ndim())
    if not a.flags_writeable():
        raise Error("ValueError: sort array is read-only")
    _sort_lanes_dispatch(a, ax, token)


def argsort(
    a: NDArray,
    axis: Optional[Int] = -1,
    kind: Optional[String] = None,
) raises -> NDArray:
    """Return int64 indices that sort each lane (NumPy ``np.argsort``)."""
    var token = _sort_kind(kind)
    if a.ndim() == 0:
        if axis:
            _ = normalize_axis(axis.value(), 1)
        var flat = List[Int]()
        flat.append(1)
        var result = _int64_result(flat)
        store_scalar[DType.int64](result.data_ptr(), 0, Scalar[DType.int64](0))
        keep_alive(result)
        return result^
    if not axis:
        var shape = List[Int]()
        shape.append(a.size())
        var result = _int64_result(shape)
        var values = a.flatten("C")
        _argsort_lanes_dispatch(values, result, 0, token)
        return result^
    var ax = normalize_axis(axis.value(), a.ndim())
    var result = _int64_result(_copy_shape(a))
    _argsort_lanes_dispatch(a, result, ax, token)
    return result^


# ---------------------------------------------------------------------------
# Public partition / argpartition
# ---------------------------------------------------------------------------


def _normalize_kth(kth: Int, dim: Int) raises -> Int:
    var value = kth
    if value < 0:
        value += dim
    if value < 0 or value >= dim:
        raise Error(
            String(
                "ValueError: kth(=",
                value,
                ") out of bounds (",
                dim,
                ")",
            )
        )
    return value


def _normalize_sort_dedup_kth(imm kth: List[Int], dim: Int) raises -> List[Int]:
    """Validate every ``kth`` against ``dim``, returning sorted unique ranks."""
    var raw = List[Int]()
    for i in range(len(kth)):
        raw.append(_normalize_kth(kth[i], dim))
    # Sort normalized kth values ascending.
    for i in range(1, len(raw)):
        var key = raw[i]
        var j = i - 1
        while j >= 0 and raw[j] > key:
            raw[j + 1] = raw[j]
            j -= 1
        raw[j + 1] = key
    var dedup = List[Int]()
    for i in range(len(raw)):
        if i == 0 or raw[i] != raw[i - 1]:
            dedup.append(raw[i])
    return dedup^


def _partition_impl(
    a: NDArray, imm kth: List[Int], axis: Optional[Int]
) raises -> NDArray:
    if not axis:
        var dim = a.size()
        var norm_kth = List[Int]()
        if dim > 0:
            norm_kth = _normalize_sort_dedup_kth(kth, dim)
        var result = a.flatten("C")
        if dim > 0 and len(norm_kth) > 0:
            _partition_lanes_dispatch(result, 0, norm_kth)
        return result^
    var ax = normalize_axis(axis.value(), a.ndim())
    var dim = a.shape(ax)
    var norm_kth = List[Int]()
    if dim > 0:
        norm_kth = _normalize_sort_dedup_kth(kth, dim)
    var result = _keep_order_copy(a)
    if dim > 0 and len(norm_kth) > 0:
        _partition_lanes_dispatch(result, ax, norm_kth)
    return result^


def partition(a: NDArray, kth: Int, axis: Optional[Int] = -1) raises -> NDArray:
    """Return a partitioned copy (NumPy ``np.partition``)."""
    var values = List[Int]()
    values.append(kth)
    return _partition_impl(a, values, axis)


def partition(
    a: NDArray, kth: List[Int], axis: Optional[Int] = -1
) raises -> NDArray:
    return _partition_impl(a, kth, axis)


def partition_inplace(mut a: NDArray, kth: Int, axis: Int = -1) raises:
    """In-place ``NDArray.partition`` around ``kth``."""
    var ax = normalize_axis(axis, a.ndim())
    var dim = a.shape(ax)
    var norm_kth = List[Int]()
    if dim > 0:
        norm_kth.append(_normalize_kth(kth, dim))
    if not a.flags_writeable():
        raise Error("ValueError: partition array is read-only")
    if dim > 0:
        _partition_lanes_dispatch(a, ax, norm_kth)


def partition_inplace_list(
    mut a: NDArray, kth: List[Int], axis: Int = -1
) raises:
    """In-place ``NDArray.partition`` around every entry in ``kth``."""
    var ax = normalize_axis(axis, a.ndim())
    var dim = a.shape(ax)
    var norm_kth = List[Int]()
    if dim > 0:
        norm_kth = _normalize_sort_dedup_kth(kth, dim)
    if not a.flags_writeable():
        raise Error("ValueError: partition array is read-only")
    if dim > 0 and len(norm_kth) > 0:
        _partition_lanes_dispatch(a, ax, norm_kth)


def _argpartition_impl(
    a: NDArray, imm kth: List[Int], axis: Optional[Int]
) raises -> NDArray:
    if a.ndim() == 0 and axis:
        _ = normalize_axis(axis.value(), 1)
        for i in range(len(kth)):
            _ = _normalize_kth(kth[i], 1)
        var flat_shape = List[Int]()
        flat_shape.append(1)
        var out = _int64_result(flat_shape)
        store_scalar[DType.int64](out.data_ptr(), 0, Scalar[DType.int64](0))
        keep_alive(out)
        return out^
    if not axis:
        var dim = a.size()
        var norm_kth = List[Int]()
        if dim > 0:
            norm_kth = _normalize_sort_dedup_kth(kth, dim)
        var shape = List[Int]()
        shape.append(dim)
        var result = _int64_result(shape)
        if dim > 0:
            var values = a.flatten("C")
            _argpartition_lanes_dispatch(values, result, 0, norm_kth)
        return result^
    var ax = normalize_axis(axis.value(), a.ndim())
    var dim = a.shape(ax)
    var norm_kth = List[Int]()
    if dim > 0:
        norm_kth = _normalize_sort_dedup_kth(kth, dim)
    var result = _int64_result(_copy_shape(a))
    if dim > 0:
        _argpartition_lanes_dispatch(a, result, ax, norm_kth)
    return result^


def argpartition(
    a: NDArray, kth: Int, axis: Optional[Int] = -1
) raises -> NDArray:
    var values = List[Int]()
    values.append(kth)
    return _argpartition_impl(a, values, axis)


def argpartition(
    a: NDArray, kth: List[Int], axis: Optional[Int] = -1
) raises -> NDArray:
    return _argpartition_impl(a, kth, axis)


# ---------------------------------------------------------------------------
# searchsorted (O(1) extra space when sorter=None)
# ---------------------------------------------------------------------------


def _side_token(side: String) raises -> Bool:
    if side == "left":
        return False
    if side == "right":
        return True
    raise Error(
        String(
            "ValueError: search side must be 'left' or 'right' (got '",
            side,
            "')",
        )
    )


def _check_sorter(a: NDArray, sorter: NDArray) raises:
    if sorter.ndim() != 1:
        raise Error("TypeError: could not parse sorter argument")
    var code = sorter.dtype().code
    var kind = kind_char_of(code)
    if kind != "i" and kind != "u":
        raise Error("TypeError: sorter must only contain integers")
    if code == DTypeCode.UINT64:
        raise Error("ValueError: could not parse sorter argument")
    if sorter.size() != a.size():
        raise Error("ValueError: sorter.size must equal a.size")


def _build_sorter_offsets(a: NDArray, sorter: NDArray) raises -> _RawBuf[Int64]:
    """Validate virtual sorter indices and precompute byte offsets into ``a``.
    """
    var count = a.size()
    var stride = a.stride(0)
    var base = a.offset()
    var buf = _RawBuf[Int64](count)
    var indices = sorter.astype(
        DTypeDesc(DTypeCode.INT64), order="C", casting="unsafe", copy=True
    )
    var ptr = indices.data_ptr().unsafe_bitcast[Int64]()
    for i in range(count):
        var idx = Int(ptr[unsafe_offset=i])
        if idx < 0 or idx >= count:
            keep_alive(indices)
            raise Error(
                String(
                    "IndexError: index ",
                    idx,
                    " is out of bounds for axis 0 with size ",
                    count,
                )
            )
        buf.ptr[unsafe_offset=i] = Int64(base + idx * stride)
    keep_alive(indices)
    return buf^


def _search_real_direct[
    dt: DType
](
    a: NDArray,
    v: NDArray,
    out_ptr: Pointer[Int64, MutUntrackedOrigin],
    right: Bool,
) raises:
    var n = a.size()
    var a_ptr = a.buffer_ptr()
    var a_base = a.offset()
    var a_stride = a.stride(0)
    var v_ptr = v.buffer_ptr()
    var total_v = v.size()

    if v.flags_c():
        var v_base = v.offset()
        var v_item = v.itemsize()
        for cell in range(total_v):
            var value = load_scalar[dt](v_ptr, v_base + cell * v_item)
            var lo = 0
            var hi = n
            while lo < hi:
                var mid = lo + ((hi - lo) >> 1)
                var probe = load_scalar[dt](a_ptr, a_base + mid * a_stride)
                var go_right: Bool
                if right:
                    go_right = not _lt_real[dt, True](value, probe)
                else:
                    go_right = _lt_real[dt, True](probe, value)
                if go_right:
                    lo = mid + 1
                else:
                    hi = mid
            out_ptr[unsafe_offset=cell] = Int64(lo)
    else:
        var it = FlatIterator(v)
        for cell in range(total_v):
            var v_off = it.__next__()
            var value = load_scalar[dt](v_ptr, v_off)
            var lo = 0
            var hi = n
            while lo < hi:
                var mid = lo + ((hi - lo) >> 1)
                var probe = load_scalar[dt](a_ptr, a_base + mid * a_stride)
                var go_right: Bool
                if right:
                    go_right = not _lt_real[dt, True](value, probe)
                else:
                    go_right = _lt_real[dt, True](probe, value)
                if go_right:
                    lo = mid + 1
                else:
                    hi = mid
            out_ptr[unsafe_offset=cell] = Int64(lo)
    keep_alive(a)
    keep_alive(v)


def _search_complex_direct[
    dt: DType
](
    a: NDArray,
    v: NDArray,
    out_ptr: Pointer[Int64, MutUntrackedOrigin],
    right: Bool,
) raises:
    var n = a.size()
    var a_ptr = a.buffer_ptr()
    var a_base = a.offset()
    var a_stride = a.stride(0)
    var v_ptr = v.buffer_ptr()
    var total_v = v.size()
    var it = FlatIterator(v)
    for cell in range(total_v):
        var v_off = it.__next__()
        var value = load_complex_scalar[dt](v_ptr, v_off)
        var lo = 0
        var hi = n
        while lo < hi:
            var mid = lo + ((hi - lo) >> 1)
            var probe = load_complex_scalar[dt](a_ptr, a_base + mid * a_stride)
            var go_right: Bool
            if right:
                go_right = not _lt_complex[dt, True](value, probe)
            else:
                go_right = _lt_complex[dt, True](probe, value)
            if go_right:
                lo = mid + 1
            else:
                hi = mid
        out_ptr[unsafe_offset=cell] = Int64(lo)
    keep_alive(a)
    keep_alive(v)


def _search_real_sorted[
    dt: DType
](
    a: NDArray,
    positions: Pointer[Int64, MutUntrackedOrigin],
    n: Int,
    v: NDArray,
    out_ptr: Pointer[Int64, MutUntrackedOrigin],
    right: Bool,
) raises:
    var a_ptr = a.buffer_ptr()
    var v_ptr = v.buffer_ptr()
    var total_v = v.size()
    var it = FlatIterator(v)
    for cell in range(total_v):
        var v_off = it.__next__()
        var value = load_scalar[dt](v_ptr, v_off)
        var lo = 0
        var hi = n
        while lo < hi:
            var mid = lo + ((hi - lo) >> 1)
            var probe = load_scalar[dt](
                a_ptr, Int(positions[unsafe_offset=mid])
            )
            var go_right: Bool
            if right:
                go_right = not _lt_real[dt, True](value, probe)
            else:
                go_right = _lt_real[dt, True](probe, value)
            if go_right:
                lo = mid + 1
            else:
                hi = mid
        out_ptr[unsafe_offset=cell] = Int64(lo)
    keep_alive(a)
    keep_alive(v)


def _search_complex_sorted[
    dt: DType
](
    a: NDArray,
    positions: Pointer[Int64, MutUntrackedOrigin],
    n: Int,
    v: NDArray,
    out_ptr: Pointer[Int64, MutUntrackedOrigin],
    right: Bool,
) raises:
    var a_ptr = a.buffer_ptr()
    var v_ptr = v.buffer_ptr()
    var total_v = v.size()
    var it = FlatIterator(v)
    for cell in range(total_v):
        var v_off = it.__next__()
        var value = load_complex_scalar[dt](v_ptr, v_off)
        var lo = 0
        var hi = n
        while lo < hi:
            var mid = lo + ((hi - lo) >> 1)
            var probe = load_complex_scalar[dt](
                a_ptr, Int(positions[unsafe_offset=mid])
            )
            var go_right: Bool
            if right:
                go_right = not _lt_complex[dt, True](value, probe)
            else:
                go_right = _lt_complex[dt, True](probe, value)
            if go_right:
                lo = mid + 1
            else:
                hi = mid
        out_ptr[unsafe_offset=cell] = Int64(lo)
    keep_alive(a)
    keep_alive(v)


def searchsorted(
    a: NDArray,
    v: NDArray,
    side: String = "left",
    sorter: Optional[NDArray] = None,
) raises -> NDArray:
    """NumPy ``searchsorted(a, v, side='left', sorter=None)``."""
    var right = _side_token(side)
    if a.ndim() != 1:
        raise Error("ValueError: object too deep for desired array")
    if sorter:
        _check_sorter(a, sorter.value())

    var code = result_type(a.dtype().code, v.dtype().code)
    var a_work = a.astype(
        DTypeDesc(code), order="K", casting="unsafe", copy=False
    )
    var v_work = v.astype(
        DTypeDesc(code), order="K", casting="unsafe", copy=False
    )
    var result = _int64_result(_copy_shape(v))
    var out_ptr = result.data_ptr().unsafe_bitcast[Int64]()

    if sorter:
        var positions = _build_sorter_offsets(a_work, sorter.value())
        var n = a_work.size()
        comptime for i in range(N_DTYPES):
            if Int(code.value) == i:
                comptime dt = STORAGE[i]
                comptime if i == 12 or i == 13:
                    _search_complex_sorted[dt](
                        a_work, positions.ptr, n, v_work, out_ptr, right
                    )
                else:
                    _search_real_sorted[dt](
                        a_work, positions.ptr, n, v_work, out_ptr, right
                    )
                keep_alive(positions)
                keep_alive(result)
                return result^
    else:
        comptime for i in range(N_DTYPES):
            if Int(code.value) == i:
                comptime dt = STORAGE[i]
                comptime if i == 12 or i == 13:
                    _search_complex_direct[dt](a_work, v_work, out_ptr, right)
                else:
                    _search_real_direct[dt](a_work, v_work, out_ptr, right)
                keep_alive(result)
                return result^

    raise Error("TypeError: unsupported dtype for searchsorted")
