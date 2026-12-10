"""Fisher-Yates resampling and sampling kernels for ``mojito.random``.

Implements:

* ``shuffle(x, axis=0)`` — in-place Fisher-Yates using NumPy's exact masked
  ``_random_interval`` (bit-exact with NumPy 2.5.5);
* ``permutation(x, axis=0)`` — integer range or copied array shuffle
  (bit-exact with NumPy 2.5.5);
* ``permuted(x, axis=None, out=None)`` — flat or per-lane independent shuffle
  with K-order preservation and Amendment A1 overlap safety (bit-exact with
  NumPy 2.5.5);
* ``choice(a, size, replace, p, axis, shuffle)`` — all 4 sampling modes
  (replace x weighted), N-D axis gathering across all 14 dtypes, and exact
  NumPy 2.5.5 probability validation.
"""

from std.bit import count_leading_zeros
from std.collections import Dict, List
from std.math import abs, isfinite, isnan
from std.memory import Pointer

from mojito.array import NDArray, copyto, empty
from mojito.casting import ORDER_C
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.iteration import array_shape
from mojito.random._bitgen import BitGenerator
from mojito.random._common import (
    PROB_SUM_TOL,
    allocate_k_order,
    buffers_share,
    index_error,
    normalize_axis_checked,
    same_layout_exact,
    type_error,
    validate_permuted_out,
    validate_shape,
    value_error,
)
from mojito.random._distributions import dist_random, dist_standard_exponential
from mojito.random._integers import dist_integers_scalar
from mojito.scalar import load_scalar_value


# ---------------------------------------------------------------------------
# Masked random_interval (100% bit-exact with NumPy 2.5.5 shuffle/permuted)
# ---------------------------------------------------------------------------


@always_inline
def _random_interval(bg: BitGenerator, max_val: UInt64) -> UInt64:
    """Draw uniform ``UInt64`` in ``[0, max_val]`` via masked rejection (NumPy ``random_interval``).
    """
    if max_val == 0:
        return UInt64(0)
    var clz = count_leading_zeros(max_val)
    var mask = UInt64(0xFFFFFFFFFFFFFFFF) >> clz
    if max_val <= UInt64(0xFFFFFFFF):
        var mask32 = UInt32(mask)
        var max32 = UInt32(max_val)
        while True:
            var v = bg.next_uint32() & mask32
            if v <= max32:
                return UInt64(v)
    while True:
        var v = bg.next_uint64() & mask
        if v <= max_val:
            return v


# ---------------------------------------------------------------------------
# Byte / typed element swap helpers
# ---------------------------------------------------------------------------


@always_inline
def _swap_bytes(
    ptr: Pointer[UInt8, MutUntrackedOrigin],
    off_a: Int,
    off_b: Int,
    nbytes: Int,
):
    if off_a == off_b:
        return
    if nbytes == 8:
        var pa = ptr.unsafe_offset(off_a).unsafe_bitcast[UInt64]()
        var pb = ptr.unsafe_offset(off_b).unsafe_bitcast[UInt64]()
        var tmp = pa.unsafe_load(0)
        pa.unsafe_store(0, pb.unsafe_load(0))
        pb.unsafe_store(0, tmp)
        return
    if nbytes == 4:
        var pa = ptr.unsafe_offset(off_a).unsafe_bitcast[UInt32]()
        var pb = ptr.unsafe_offset(off_b).unsafe_bitcast[UInt32]()
        var tmp = pa.unsafe_load(0)
        pa.unsafe_store(0, pb.unsafe_load(0))
        pb.unsafe_store(0, tmp)
        return
    if nbytes == 2:
        var pa = ptr.unsafe_offset(off_a).unsafe_bitcast[UInt16]()
        var pb = ptr.unsafe_offset(off_b).unsafe_bitcast[UInt16]()
        var tmp = pa.unsafe_load(0)
        pa.unsafe_store(0, pb.unsafe_load(0))
        pb.unsafe_store(0, tmp)
        return
    if nbytes == 1:
        var tmp = ptr.unsafe_load(off_a)
        ptr.unsafe_store(off_a, ptr.unsafe_load(off_b))
        ptr.unsafe_store(off_b, tmp)
        return
    for k in range(nbytes):
        var tmp = ptr.unsafe_load(off_a + k)
        ptr.unsafe_store(off_a + k, ptr.unsafe_load(off_b + k))
        ptr.unsafe_store(off_b + k, tmp)


def _shuffle_1d_contiguous(
    bg: BitGenerator,
    ptr: Pointer[UInt8, MutUntrackedOrigin],
    n: Int,
    itemsize: Int,
):
    """Fast typed 1-D contiguous Fisher-Yates shuffle (monomorphized by itemsize).
    """
    if n <= 1:
        return
    if itemsize == 8:
        var p = ptr.unsafe_bitcast[UInt64]()
        var i = n - 1
        while i >= 1:
            var j = Int(_random_interval(bg, UInt64(i)))
            var tmp = p.unsafe_load(i)
            p.unsafe_store(i, p.unsafe_load(j))
            p.unsafe_store(j, tmp)
            i -= 1
        return
    if itemsize == 4:
        var p = ptr.unsafe_bitcast[UInt32]()
        var i = n - 1
        while i >= 1:
            var j = Int(_random_interval(bg, UInt64(i)))
            var tmp = p.unsafe_load(i)
            p.unsafe_store(i, p.unsafe_load(j))
            p.unsafe_store(j, tmp)
            i -= 1
        return
    if itemsize == 2:
        var p = ptr.unsafe_bitcast[UInt16]()
        var i = n - 1
        while i >= 1:
            var j = Int(_random_interval(bg, UInt64(i)))
            var tmp = p.unsafe_load(i)
            p.unsafe_store(i, p.unsafe_load(j))
            p.unsafe_store(j, tmp)
            i -= 1
        return
    if itemsize == 1:
        var i = n - 1
        while i >= 1:
            var j = Int(_random_interval(bg, UInt64(i)))
            var tmp = ptr.unsafe_load(i)
            ptr.unsafe_store(i, ptr.unsafe_load(j))
            ptr.unsafe_store(j, tmp)
            i -= 1
        return
    # 16-byte (complex128)
    var p = ptr.unsafe_bitcast[UInt64]()
    var i = n - 1
    while i >= 1:
        var j = Int(_random_interval(bg, UInt64(i)))
        var ia = i * 2
        var jb = j * 2
        var t0 = p.unsafe_load(ia)
        var t1 = p.unsafe_load(ia + 1)
        p.unsafe_store(ia, p.unsafe_load(jb))
        p.unsafe_store(ia + 1, p.unsafe_load(jb + 1))
        p.unsafe_store(jb, t0)
        p.unsafe_store(jb + 1, t1)
        i -= 1


def _shuffle_1d_strided(
    bg: BitGenerator,
    base: Pointer[UInt8, MutUntrackedOrigin],
    start_off: Int,
    n: Int,
    stride: Int,
    itemsize: Int,
):
    """In-place Fisher-Yates along a single strided 1-D lane."""
    var i = n - 1
    while i >= 1:
        var j = Int(_random_interval(bg, UInt64(i)))
        if i != j:
            _swap_bytes(
                base, start_off + i * stride, start_off + j * stride, itemsize
            )
        i -= 1


def _advance_other_axes(
    mut coords: List[Int], imm shape: List[Int], skip_axis: Int
) -> Bool:
    var ax = len(shape) - 1
    while ax >= 0:
        if ax != skip_axis:
            coords[ax] += 1
            if coords[ax] < shape[ax]:
                return True
            coords[ax] = 0
        ax -= 1
    return False


# ---------------------------------------------------------------------------
# shuffle, permutation, permuted
# ---------------------------------------------------------------------------


def dist_shuffle(bg: BitGenerator, x: NDArray, axis: Int = 0) raises:
    """Implement ``Generator.shuffle(x, axis=0)`` in place."""
    if x.ndim() == 0:
        raise type_error("len() of unsized object")
    if not x.flags_writeable():
        raise value_error("array is read-only")
    var ax = normalize_axis_checked(axis, x.ndim())
    var n = x.shape(ax)
    if n <= 1 or x.size() == 0:
        return
    var itemsize = x.itemsize()

    if x.ndim() == 1:
        if x.flags_c():
            _shuffle_1d_contiguous(bg, x.data_ptr(), n, itemsize)
        else:
            _shuffle_1d_strided(
                bg, x._buffer[].ptr, x.offset(), n, x.stride(0), itemsize
            )
        _ = x.size()
        return

    # General N-D shuffle: draw ONE permutation along ax, swap full sub-slices.
    var ndim = x.ndim()
    var shape = array_shape(x)
    var strides = List[Int](capacity=ndim)
    for k in range(ndim):
        strides.append(x.stride(k))
    var ax_stride = strides[ax]
    var base = x._buffer[].ptr
    var base_off = x.offset()

    # Fast path: axis == 0 and C-contiguous -> contiguous row blocks!
    if ax == 0 and x.flags_c():
        var row_bytes = (x.size() // n) * itemsize
        var i = n - 1
        while i >= 1:
            var j = Int(_random_interval(bg, UInt64(i)))
            if i != j:
                var oa = base_off + i * row_bytes
                var ob = base_off + j * row_bytes
                var b = 0
                while b + 8 <= row_bytes:
                    var pa = base.unsafe_offset(oa + b).unsafe_bitcast[UInt64]()
                    var pb = base.unsafe_offset(ob + b).unsafe_bitcast[UInt64]()
                    var tmp = pa.unsafe_load(0)
                    pa.unsafe_store(0, pb.unsafe_load(0))
                    pb.unsafe_store(0, tmp)
                    b += 8
                while b < row_bytes:
                    var tmp = base.unsafe_load(oa + b)
                    base.unsafe_store(oa + b, base.unsafe_load(ob + b))
                    base.unsafe_store(ob + b, tmp)
                    b += 1
            i -= 1
        _ = x.size()
        return

    # General strided N-D swap per Fisher-Yates step.
    var other_total = x.size() // n
    var i = n - 1
    while i >= 1:
        var j = Int(_random_interval(bg, UInt64(i)))
        if i != j:
            var coords = List[Int](length=ndim, fill=0)
            for _ in range(other_total):
                var off = base_off
                for k in range(ndim):
                    if k != ax:
                        off += coords[k] * strides[k]
                _swap_bytes(
                    base, off + i * ax_stride, off + j * ax_stride, itemsize
                )
                _ = _advance_other_axes(coords, shape, ax)
        i -= 1
    _ = x.size()


def dist_permutation_int(bg: BitGenerator, x: Int) raises -> NDArray:
    """Implement ``Generator.permutation(n: Int)``."""
    var n = x if x > 0 else 0
    var shape = List[Int](length=1, fill=n)
    var arr = empty(shape, DTypeDesc(DTypeCode.INT64))
    var ptr = arr.data_ptr().unsafe_bitcast[Int64]()
    for i in range(n):
        ptr.unsafe_store(i, Int64(i))
    if n > 1:
        _shuffle_1d_contiguous(bg, arr.data_ptr(), n, 8)
    _ = arr.size()
    return arr^


def dist_permutation_array(
    bg: BitGenerator, x: NDArray, axis: Int = 0
) raises -> NDArray:
    """Implement ``Generator.permutation(x: NDArray, axis=0)``."""
    var ax = normalize_axis_checked(axis, x.ndim())
    var out: NDArray
    if ax == 0:
        out = x.deep_copy(ORDER_C)
    else:
        out = allocate_k_order(x, array_shape(x), x.dtype())
        copyto(out, x, "unsafe")
    dist_shuffle(bg, out, ax)
    return out^


def dist_permuted(
    bg: BitGenerator,
    x: NDArray,
    axis: Optional[Int] = None,
    out_opt: Optional[NDArray] = None,
) raises -> NDArray:
    """Implement ``Generator.permuted(x, axis=None, out=None)`` with A1 alias safety.
    """
    if x.ndim() == 0:
        raise type_error("len() of unsized object")
    var has_axis = Bool(axis)
    var ax = 0
    if has_axis:
        ax = normalize_axis_checked(axis.value(), x.ndim())
    validate_permuted_out(x, out_opt)

    var dst: NDArray
    var copy_back_out: Optional[NDArray] = None
    if out_opt:
        var target = out_opt.value()
        if same_layout_exact(x, target):
            # Exact in-place alias (e.g. permuted(a, out=a)).
            dst = target
        elif buffers_share(x, target):
            # Partial / transposed overlap (Amendment A1): stage in private copy.
            dst = allocate_k_order(x, array_shape(x), target.dtype())
            copyto(dst, x, "safe")
            copy_back_out = target
        else:
            copyto(target, x, "safe")
            dst = target
    else:
        dst = allocate_k_order(x, array_shape(x), x.dtype())
        copyto(dst, x, "unsafe")

    var total = dst.size()
    if total > 1:
        if not has_axis:
            if dst.flags_c() or dst.flags_f():
                _shuffle_1d_contiguous(
                    bg, dst.data_ptr(), total, dst.itemsize()
                )
            else:
                var flat = dst.deep_copy(ORDER_C)
                _shuffle_1d_contiguous(
                    bg, flat.data_ptr(), total, flat.itemsize()
                )
                copyto(dst, flat, "unsafe")
        else:
            var n = dst.shape(ax)
            if n > 1:
                var ndim = dst.ndim()
                var shape = array_shape(dst)
                var strides = List[Int](capacity=ndim)
                for k in range(ndim):
                    strides.append(dst.stride(k))
                var ax_stride = strides[ax]
                var base = dst._buffer[].ptr
                var base_off = dst.offset()
                var itemsize = dst.itemsize()
                var n_lanes = total // n
                var coords = List[Int](length=ndim, fill=0)
                for _ in range(n_lanes):
                    var off = base_off
                    for k in range(ndim):
                        if k != ax:
                            off += coords[k] * strides[k]
                    _shuffle_1d_strided(bg, base, off, n, ax_stride, itemsize)
                    _ = _advance_other_axes(coords, shape, ax)
    _ = dst.size()
    if copy_back_out:
        var final_out = copy_back_out.value()
        copyto(final_out, dst, "unsafe")
        return final_out
    return dst^


# ---------------------------------------------------------------------------
# choice() helpers and public entry points
# ---------------------------------------------------------------------------


def _validate_p(p: NDArray, pop_size: Int) raises -> Tuple[List[Float64], Int]:
    """Validate probability vector ``p`` in exact NumPy 2.5.5 error order."""
    if p.ndim() == 0:
        raise type_error("len() of unsized object")
    if p.ndim() != 1:
        raise value_error("p must be 1-dimensional")
    if p.size() != pop_size:
        raise value_error("a and p must have same size")
    var vals = List[Float64](capacity=pop_size)
    var total = 0.0
    var nnz = 0
    var has_nan_or_inf = False
    var has_neg = False
    var base = p._buffer[].ptr
    var base_off = p.offset()
    var st = p.stride(0)
    for i in range(pop_size):
        var v = load_scalar_value(
            base, base_off + i * st, p.dtype()
        ).as_float64()
        if isnan(v) or not isfinite(v):
            has_nan_or_inf = True
        if v < 0.0:
            has_neg = True
        if v > 0.0:
            nnz += 1
        total += v
        vals.append(v)
    _ = p.size()
    if has_nan_or_inf:
        raise value_error("Probabilities contain NaN")
    if has_neg:
        raise value_error("Probabilities are not non-negative")
    if abs(total - 1.0) > PROB_SUM_TOL:
        raise value_error(
            "Probabilities do not sum to 1. See Notes section of docstring for"
            " more information."
        )
    return (vals^, nnz)


def _binary_search_right(imm cdf: List[Float64], u: Float64) -> Int:
    """Return smallest index ``i`` with ``cdf[i] > u`` (clamped to ``len(cdf) - 1``).
    """
    var lo = 0
    var hi = len(cdf) - 1
    while lo < hi:
        var mid = lo + ((hi - lo) >> 1)
        if cdf[mid] <= u:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _quicksort_pairs(
    mut keys: List[Float64], mut indices: List[Int], lo_in: Int, hi_in: Int
):
    """Iterative introsort/quicksort on ``(keys, indices)`` ascending by ``keys``.
    """
    var stack_lo = List[Int]()
    var stack_hi = List[Int]()
    stack_lo.append(lo_in)
    stack_hi.append(hi_in)
    while len(stack_lo) > 0:
        var lo = stack_lo.pop()
        var hi = stack_hi.pop()
        while lo < hi:
            if hi - lo <= 16:
                for i in range(lo + 1, hi + 1):
                    var k = keys[i]
                    var idx = indices[i]
                    var j = i - 1
                    while j >= lo and keys[j] > k:
                        keys[j + 1] = keys[j]
                        indices[j + 1] = indices[j]
                        j -= 1
                    keys[j + 1] = k
                    indices[j + 1] = idx
                break
            var mid = lo + ((hi - lo) >> 1)
            # Median-of-three pivot
            if keys[mid] < keys[lo]:
                var tk = keys[lo]
                keys[lo] = keys[mid]
                keys[mid] = tk
                var ti = indices[lo]
                indices[lo] = indices[mid]
                indices[mid] = ti
            if keys[hi] < keys[lo]:
                var tk = keys[lo]
                keys[lo] = keys[hi]
                keys[hi] = tk
                var ti = indices[lo]
                indices[lo] = indices[hi]
                indices[hi] = ti
            if keys[hi] < keys[mid]:
                var tk = keys[mid]
                keys[mid] = keys[hi]
                keys[hi] = tk
                var ti = indices[mid]
                indices[mid] = indices[hi]
                indices[hi] = ti
            var pivot = keys[mid]
            var i = lo
            var j = hi
            while i <= j:
                while keys[i] < pivot:
                    i += 1
                while keys[j] > pivot:
                    j -= 1
                if i <= j:
                    var tk = keys[i]
                    keys[i] = keys[j]
                    keys[j] = tk
                    var ti = indices[i]
                    indices[i] = indices[j]
                    indices[j] = ti
                    i += 1
                    j -= 1
            # Push larger partition to keep stack O(log n)
            if j - lo > hi - i:
                if lo < j:
                    stack_lo.append(lo)
                    stack_hi.append(j)
                lo = i
            else:
                if i < hi:
                    stack_lo.append(i)
                    stack_hi.append(hi)
                hi = j


def _choice_indices(
    bg: BitGenerator,
    pop_size: Int,
    out_shape: List[Int],
    replace: Bool,
    p_opt: Optional[NDArray],
    shuffle: Bool,
    is_int_a: Bool,
) raises -> NDArray:
    """Generate flat/shaped ``int64`` index draws for ``Generator.choice``."""
    var sample_count = validate_shape(out_shape)

    # Validate p even if sample_count == 0 (matches NumPy: choice(0, 0, p=[]) fails sum check).
    var has_p = Bool(p_opt)
    var p_vals = List[Float64]()
    var nnz = 0
    if has_p:
        var res = _validate_p(p_opt.value(), pop_size)
        p_vals = res[0].copy()
        nnz = res[1]

    if pop_size <= 0 and sample_count > 0:
        if is_int_a:
            raise value_error(
                "a must be a positive integer unless no samples are taken"
            )
        raise value_error("a cannot be empty unless no samples are taken")

    if not replace:
        if sample_count > pop_size:
            raise value_error(
                "Cannot take a larger sample than population when replace is"
                " False"
            )
        if has_p and nnz < sample_count:
            raise value_error("Fewer non-zero entries in p than size")

    if sample_count == 0:
        return empty(out_shape, DTypeDesc(DTypeCode.INT64))

    # Mode 1: replace=True, unweighted -> bit-exact Generator.integers(0, pop_size)
    if replace and not has_p:
        return dist_integers_scalar(
            bg, 0, pop_size, out_shape.copy(), DTypeDesc(DTypeCode.INT64), False
        )

    var dst = empty(out_shape, DTypeDesc(DTypeCode.INT64))
    var ptr = dst.data_ptr().unsafe_bitcast[Int64]()

    # Mode 2: replace=True, weighted -> CDF binary search (bit-exact with NumPy!)
    if replace and has_p:
        var cdf = List[Float64](length=pop_size, fill=0.0)
        var acc = 0.0
        for i in range(pop_size):
            acc += p_vals[i]
            cdf[i] = acc
        var inv_total = 1.0 / acc
        for i in range(pop_size):
            cdf[i] *= inv_total
        cdf[pop_size - 1] = 1.0
        var u_shape = List[Int](length=1, fill=sample_count)
        var uniforms = dist_random(
            bg, u_shape^, DTypeDesc(DTypeCode.FLOAT64), None
        )
        var u_ptr = uniforms.data_ptr().unsafe_bitcast[Float64]()
        for i in range(sample_count):
            ptr.unsafe_store(
                i, Int64(_binary_search_right(cdf, u_ptr.unsafe_load(i)))
            )
        _ = uniforms.size()
        _ = dst.size()
        return dst^

    # Mode 3: replace=False, unweighted
    if not replace and not has_p:
        if pop_size > 10000 and sample_count < pop_size // 20:
            # O(k) sparse Fisher-Yates via Dict swap map (handles pop_size = 10^9!)
            var swaps = Dict[Int, Int]()
            for i in range(sample_count):
                var rem = pop_size - 1 - i
                var j = Int(_random_interval(bg, UInt64(rem)))
                var val_j = swaps.get(j, j)
                var val_end = swaps.get(rem, rem)
                swaps[j] = val_end
                ptr.unsafe_store(i, Int64(val_j))
        else:
            var pool = List[Int64](length=pop_size, fill=Int64(0))
            for i in range(pop_size):
                pool[i] = Int64(i)
            if not shuffle and sample_count == pop_size:
                for i in range(sample_count):
                    ptr.unsafe_store(i, pool[i])
            else:
                # Partial Fisher-Yates from the back (or full shuffle)
                var k = 0
                while k < sample_count:
                    var rem = pop_size - 1 - k
                    var j = Int(_random_interval(bg, UInt64(rem)))
                    var chosen = pool[j]
                    pool[j] = pool[rem]
                    ptr.unsafe_store(k, chosen)
                    k += 1
        _ = dst.size()
        return dst^

    # Mode 4: replace=False, weighted -> Efraimidis-Spirakis exponential keys (E_i / p_i)
    var keys = List[Float64](capacity=nnz)
    var idx_pool = List[Int](capacity=nnz)
    var exp_shape = List[Int](length=1, fill=nnz)
    var exps = dist_standard_exponential(
        bg, exp_shape^, DTypeDesc(DTypeCode.FLOAT64), "zig", None
    )
    var e_ptr = exps.data_ptr().unsafe_bitcast[Float64]()
    var pos = 0
    for i in range(pop_size):
        if p_vals[i] > 0.0:
            keys.append(e_ptr.unsafe_load(pos) / p_vals[i])
            idx_pool.append(i)
            pos += 1
    _ = exps.size()
    if nnz > 1:
        _quicksort_pairs(keys, idx_pool, 0, nnz - 1)
    for i in range(sample_count):
        ptr.unsafe_store(i, Int64(idx_pool[i]))
    _ = dst.size()
    return dst^


def dist_choice_int(
    bg: BitGenerator,
    a: Int,
    size: Optional[List[Int]],
    replace: Bool,
    p: Optional[NDArray],
    shuffle: Bool,
) raises -> NDArray:
    """Implement ``Generator.choice(a: Int, ...)``."""
    var out_shape = size.value().copy() if size else List[Int]()
    return _choice_indices(bg, a, out_shape, replace, p, shuffle, True)


def dist_choice_array(
    bg: BitGenerator,
    a: NDArray,
    size: Optional[List[Int]],
    replace: Bool,
    p: Optional[NDArray],
    axis: Int,
    shuffle: Bool,
) raises -> NDArray:
    """Implement ``Generator.choice(a: NDArray, ...)`` across all 14 dtypes and N-D axes.
    """
    var ndim = a.ndim()
    if ndim == 0:
        # NumPy accepts 0-D integer array as scalar `a`, rejects float/other 0-D arrays.
        var c = a.dtype().code
        if (
            c == DTypeCode.INT8
            or c == DTypeCode.INT16
            or c == DTypeCode.INT32
            or c == DTypeCode.INT64
        ):
            var iv = Int(
                load_scalar_value(
                    a._buffer[].ptr, a.offset(), a.dtype()
                ).as_int64()
            )
            return dist_choice_int(bg, iv, size, replace, p, shuffle)
        if (
            c == DTypeCode.UINT8
            or c == DTypeCode.UINT16
            or c == DTypeCode.UINT32
            or c == DTypeCode.UINT64
        ):
            var uv = Int(
                load_scalar_value(
                    a._buffer[].ptr, a.offset(), a.dtype()
                ).as_uint64()
            )
            return dist_choice_int(bg, uv, size, replace, p, shuffle)
        raise value_error(
            "a must be a sequence or an integer, not <class 'numpy.ndarray'>"
        )

    var ax = axis + ndim if axis < 0 else axis
    if ax < 0 or ax >= ndim:
        raise index_error("tuple index out of range")

    var pop_size = a.shape(ax)
    var size_shape = size.value().copy() if size else List[Int]()
    var idx_arr = _choice_indices(
        bg, pop_size, size_shape, replace, p, shuffle, False
    )

    # Assemble result shape: a.shape[:ax] + size_shape + a.shape[ax+1:]
    var out_shape = List[Int](capacity=ndim - 1 + len(size_shape))
    for k in range(ax):
        out_shape.append(a.shape(k))
    for k in range(len(size_shape)):
        out_shape.append(size_shape[k])
    for k in range(ax + 1, ndim):
        out_shape.append(a.shape(k))

    var dst = empty(out_shape, a.dtype())
    var total_out = dst.size()
    if total_out == 0:
        return dst^

    var itemsize = a.itemsize()
    var idx_count = idx_arr.size()
    var idx_ptr = idx_arr.data_ptr().unsafe_bitcast[Int64]()
    var src_base = a._buffer[].ptr
    var src_off0 = a.offset()
    var dst_base = dst._buffer[].ptr

    # Fast path for 1-D array (most common case)
    if ndim == 1:
        var s0 = a.stride(0)
        for i in range(idx_count):
            var src_pos = src_off0 + Int(idx_ptr.unsafe_load(i)) * s0
            var dst_pos = i * itemsize
            for b in range(itemsize):
                dst_base.unsafe_store(
                    dst_pos + b, src_base.unsafe_load(src_pos + b)
                )
        _ = a.size()
        _ = idx_arr.size()
        _ = dst.size()
        return dst^

    # General N-D gather: outer = prod(a.shape[:ax]), inner = prod(a.shape[ax+1:])
    var outer_shape = List[Int]()
    var outer_strides = List[Int]()
    var outer_total = 1
    for k in range(ax):
        outer_shape.append(a.shape(k))
        outer_strides.append(a.stride(k))
        outer_total *= a.shape(k)

    var inner_shape = List[Int]()
    var inner_strides = List[Int]()
    var inner_total = 1
    for k in range(ax + 1, ndim):
        inner_shape.append(a.shape(k))
        inner_strides.append(a.stride(k))
        inner_total *= a.shape(k)

    var ax_stride = a.stride(ax)
    var dst_pos = 0
    var o_coords = List[Int](length=len(outer_shape), fill=0)
    for _ in range(outer_total):
        var o_off = src_off0
        for k in range(len(outer_shape)):
            o_off += o_coords[k] * outer_strides[k]
        for s_i in range(idx_count):
            var mid_off = o_off + Int(idx_ptr.unsafe_load(s_i)) * ax_stride
            var i_coords = List[Int](length=len(inner_shape), fill=0)
            for _ in range(inner_total):
                var src_pos = mid_off
                for k in range(len(inner_shape)):
                    src_pos += i_coords[k] * inner_strides[k]
                for b in range(itemsize):
                    dst_base.unsafe_store(
                        dst_pos + b, src_base.unsafe_load(src_pos + b)
                    )
                dst_pos += itemsize
                # Advance inner_coords
                var ia = len(inner_shape) - 1
                while ia >= 0:
                    i_coords[ia] += 1
                    if i_coords[ia] < inner_shape[ia]:
                        break
                    i_coords[ia] = 0
                    ia -= 1
        # Advance outer_coords
        var oa = len(outer_shape) - 1
        while oa >= 0:
            o_coords[oa] += 1
            if o_coords[oa] < outer_shape[oa]:
                break
            o_coords[oa] = 0
            oa -= 1

    _ = a.size()
    _ = idx_arr.size()
    _ = dst.size()
    return dst^
