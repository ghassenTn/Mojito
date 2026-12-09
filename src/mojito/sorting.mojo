"""Sorting, partitioning and searching for mojito (Step 14).

Implemented surface (NumPy 2.5.5 semantics):

* ``sort`` / ``NDArray.sort`` and ``argsort`` / ``NDArray.argsort`` with
  ``axis=None`` flattening (module-level only, matching NumPy's ndarray
  method, which rejects ``axis=None``), ``kind=`` validation and stable
  ordering;
* ``partition`` / ``argpartition`` (scalar or list ``kth``) and the in-place
  ``NDArray.partition``;
* ``searchsorted`` with ``side=`` and a 1-D integer ``sorter`` that is applied
  virtually (the source array is never copied for the search).

Total ordering follows NumPy:

* floating-point NaNs sort after ``+inf`` and all NaNs compare equal, so a
  stable sort keeps their relative input order; ``-0.0`` and ``+0.0`` compare
  equal;
* complex values compare lexicographically by ``(real, imag)``, with any NaN
  component sorting to the end;
* ``"stable"``/``"mergesort"`` preserve the input order of equal elements.

The insertion sort used here is stable for every ``kind``.
For ``"quick"``/``"heap"`` NumPy does not promise a tie order, so this is a
valid (and deliberately safer) choice; the differential fixtures pin tie
behaviour only for ``"stable"``.  Full-lane sorting is also used to implement
``partition``: every requested ``kth`` position is guaranteed correct, with
``<=`` elements to its left and ``>=`` elements to its right.  The insertion
sort is O(n^2) per lane; an O(n log n) merge sort / introselect is a v2 item
(see ``docs/KNOWN_DIVERGENCES.md``).
"""

from std.collections import List
from std.complex import ComplexSIMD
from std.memory import Pointer

from mojito.array import (
    ALIGNED,
    FlatIterator,
    NDArray,
    OWNDATA,
    WRITEABLE,
)
from mojito.dtype import (
    DTypeCode,
    DTypeDesc,
    N_DTYPES,
    STORAGE,
    kind_char_of,
    result_type,
)
from mojito.indexing import normalize_axis
from mojito.iteration import array_shape, shape_size, shape_text
from mojito.meta import ORDER_C
from mojito.scalar import (
    load_complex_scalar,
    load_scalar,
    store_complex_scalar,
    store_scalar,
)
from mojito.shape import (
    _copy_shape,
    _copy_strides,
    _keep_order_copy,
)


# ---------------------------------------------------------------------------
# Kind parsing and small helpers
# ---------------------------------------------------------------------------


def _sort_kind(kind: Optional[String]) raises -> String:
    """Validate NumPy's ``kind`` spelling and return a canonical token."""
    if not kind:
        return String("quick")
    var name = String(kind.value())
    if name == "quick" or name == "quicksort":
        return String("quick")
    if name == "merge" or name == "mergesort":
        return String("merge")
    if name == "heap" or name == "heapsort":
        return String("heap")
    if name == "stable":
        return String("stable")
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
# Total-order comparators
# ---------------------------------------------------------------------------


@always_inline
def _is_nan_f64(value: Float64) -> Bool:
    return value != value


@always_inline
def _cmp_real[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Int:
    comptime if (
        dt == DType.float16 or dt == DType.float32 or dt == DType.float64
    ):
        var af = Float64(a)
        var bf = Float64(b)
        var a_nan = _is_nan_f64(af)
        var b_nan = _is_nan_f64(bf)
        if a_nan:
            return 0 if b_nan else 1
        if b_nan:
            return -1
        if af < bf:
            return -1
        if af > bf:
            return 1
        return 0
    elif dt == DType.bool:
        var ai = a.cast[DType.uint8]()
        var bi = b.cast[DType.uint8]()
        if ai < bi:
            return -1
        if ai > bi:
            return 1
        return 0
    else:
        if a < b:
            return -1
        if a > b:
            return 1
        return 0


@always_inline
def _cmp_complex[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Int:
    var ar = Float64(a.re)
    var ai = Float64(a.im)
    var br = Float64(b.re)
    var bi = Float64(b.im)
    var a_nan = _is_nan_f64(ar) or _is_nan_f64(ai)
    var b_nan = _is_nan_f64(br) or _is_nan_f64(bi)
    if a_nan:
        return 0 if b_nan else 1
    if b_nan:
        return -1
    if ar < br:
        return -1
    if ar > br:
        return 1
    if ai < bi:
        return -1
    if ai > bi:
        return 1
    return 0


# ---------------------------------------------------------------------------
# Stable insertion sort
# ---------------------------------------------------------------------------


def _sort_values_real[dt: DType](mut values: List[Scalar[dt]]):
    for i in range(1, len(values)):
        var key = values[i]
        var j = i - 1
        while j >= 0 and _cmp_real[dt](values[j], key) > 0:
            values[j + 1] = values[j]
            j -= 1
        values[j + 1] = key


def _sort_values_complex[dt: DType](mut values: List[ComplexSIMD[dt, 1]]):
    for i in range(1, len(values)):
        var key = values[i]
        var j = i - 1
        while j >= 0 and _cmp_complex[dt](values[j], key) > 0:
            values[j + 1] = values[j]
            j -= 1
        values[j + 1] = key


def _sort_indices_real[
    dt: DType
](imm values: List[Scalar[dt]], mut indices: List[Int]):
    for i in range(1, len(indices)):
        var key = indices[i]
        var j = i - 1
        while j >= 0 and _cmp_real[dt](values[indices[j]], values[key]) > 0:
            indices[j + 1] = indices[j]
            j -= 1
        indices[j + 1] = key


def _sort_indices_complex[
    dt: DType
](imm values: List[ComplexSIMD[dt, 1]], mut indices: List[Int]):
    for i in range(1, len(indices)):
        var key = indices[i]
        var j = i - 1
        while j >= 0 and _cmp_complex[dt](values[indices[j]], values[key]) > 0:
            indices[j + 1] = indices[j]
            j -= 1
        indices[j + 1] = key


# ---------------------------------------------------------------------------
# Lane extraction / write-back
# ---------------------------------------------------------------------------


def _sort_lanes_real[dt: DType](mut array: NDArray, axis: Int):
    var axis_dim = array.shape(axis)
    var axis_stride = array.stride(axis)
    var outer_shape = _lane_shape(array, axis)
    var outer_strides = _lane_strides(array, axis)
    var outer_count = shape_size(outer_shape)
    var outer_ndim = len(outer_shape)
    var index = List[Int](length=outer_ndim, fill=0)
    var ptr = array.data_ptr()
    var base = array.offset()
    for _ in range(outer_count):
        var lane_base = base + _offset_at(index, outer_strides, outer_ndim)
        var values = List[Scalar[dt]]()
        for i in range(axis_dim):
            values.append(load_scalar[dt](ptr, lane_base + i * axis_stride))
        _sort_values_real[dt](values)
        for i in range(axis_dim):
            store_scalar[dt](ptr, lane_base + i * axis_stride, values[i])
        if outer_ndim > 0:
            _advance(index, outer_shape, outer_ndim)
    _ = array.size()


def _sort_lanes_complex[dt: DType](mut array: NDArray, axis: Int):
    var axis_dim = array.shape(axis)
    var axis_stride = array.stride(axis)
    var outer_shape = _lane_shape(array, axis)
    var outer_strides = _lane_strides(array, axis)
    var outer_count = shape_size(outer_shape)
    var outer_ndim = len(outer_shape)
    var index = List[Int](length=outer_ndim, fill=0)
    var ptr = array.data_ptr()
    var base = array.offset()
    for _ in range(outer_count):
        var lane_base = base + _offset_at(index, outer_strides, outer_ndim)
        var values = List[ComplexSIMD[dt, 1]]()
        for i in range(axis_dim):
            values.append(
                load_complex_scalar[dt](ptr, lane_base + i * axis_stride)
            )
        _sort_values_complex[dt](values)
        for i in range(axis_dim):
            store_complex_scalar[dt](
                ptr, lane_base + i * axis_stride, values[i]
            )
        if outer_ndim > 0:
            _advance(index, outer_shape, outer_ndim)
    _ = array.size()


def _sort_lanes_dispatch(mut array: NDArray, axis: Int) raises:
    var code = array.dtype().code
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _sort_lanes_complex[dt](array, axis)
            else:
                _sort_lanes_real[dt](array, axis)
            return
    raise Error("TypeError: unsupported dtype for sort")


def _argsort_lanes_real[
    dt: DType
](imm array: NDArray, mut out: NDArray, axis: Int):
    var axis_dim = array.shape(axis)
    var axis_stride = array.stride(axis)
    var outer_shape = _lane_shape(array, axis)
    var outer_strides = _lane_strides(array, axis)
    var out_outer_strides = _lane_strides(out, axis)
    var out_axis_stride = out.stride(axis)
    var outer_count = shape_size(outer_shape)
    var outer_ndim = len(outer_shape)
    var index = List[Int](length=outer_ndim, fill=0)
    var ptr = array.data_ptr()
    var out_ptr = out.data_ptr()
    var base = array.offset()
    for _ in range(outer_count):
        var lane_base = base + _offset_at(index, outer_strides, outer_ndim)
        var out_base = out.offset() + _offset_at(
            index, out_outer_strides, outer_ndim
        )
        var values = List[Scalar[dt]]()
        var indices = List[Int]()
        for i in range(axis_dim):
            values.append(load_scalar[dt](ptr, lane_base + i * axis_stride))
            indices.append(i)
        _sort_indices_real[dt](values, indices)
        for i in range(axis_dim):
            store_scalar[DType.int64](
                out_ptr,
                out_base + i * out_axis_stride,
                Scalar[DType.int64](indices[i]),
            )
        if outer_ndim > 0:
            _advance(index, outer_shape, outer_ndim)
    _ = array.size()
    _ = out.size()


def _argsort_lanes_complex[
    dt: DType
](imm array: NDArray, mut out: NDArray, axis: Int):
    var axis_dim = array.shape(axis)
    var axis_stride = array.stride(axis)
    var outer_shape = _lane_shape(array, axis)
    var outer_strides = _lane_strides(array, axis)
    var out_outer_strides = _lane_strides(out, axis)
    var out_axis_stride = out.stride(axis)
    var outer_count = shape_size(outer_shape)
    var outer_ndim = len(outer_shape)
    var index = List[Int](length=outer_ndim, fill=0)
    var ptr = array.data_ptr()
    var out_ptr = out.data_ptr()
    var base = array.offset()
    for _ in range(outer_count):
        var lane_base = base + _offset_at(index, outer_strides, outer_ndim)
        var out_base = out.offset() + _offset_at(
            index, out_outer_strides, outer_ndim
        )
        var values = List[ComplexSIMD[dt, 1]]()
        var indices = List[Int]()
        for i in range(axis_dim):
            values.append(
                load_complex_scalar[dt](ptr, lane_base + i * axis_stride)
            )
            indices.append(i)
        _sort_indices_complex[dt](values, indices)
        for i in range(axis_dim):
            store_scalar[DType.int64](
                out_ptr,
                out_base + i * out_axis_stride,
                Scalar[DType.int64](indices[i]),
            )
        if outer_ndim > 0:
            _advance(index, outer_shape, outer_ndim)
    _ = array.size()
    _ = out.size()


def _argsort_lanes_dispatch(
    imm array: NDArray, mut out: NDArray, axis: Int
) raises:
    var code = array.dtype().code
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _argsort_lanes_complex[dt](array, out, axis)
            else:
                _argsort_lanes_real[dt](array, out, axis)
            return
    raise Error("TypeError: unsupported dtype for argsort")


# ---------------------------------------------------------------------------
# Flattened helpers (axis=None)
# ---------------------------------------------------------------------------


def _flat_load_real[
    dt: DType
](imm array: NDArray, mut values: List[Scalar[dt]]):
    var ptr = array.data_ptr()
    var iterator = FlatIterator(array)
    while True:
        try:
            var offset = iterator.__next__()
            values.append(load_scalar[dt](ptr, offset))
        except StopIteration:
            break
    _ = array.size()


def _flat_load_complex[
    dt: DType
](imm array: NDArray, mut values: List[ComplexSIMD[dt, 1]]):
    var ptr = array.data_ptr()
    var iterator = FlatIterator(array)
    while True:
        try:
            var offset = iterator.__next__()
            values.append(load_complex_scalar[dt](ptr, offset))
        except StopIteration:
            break
    _ = array.size()


def _flat_sort_dispatch(mut array: NDArray) raises:
    var code = array.dtype().code
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _sort_lanes_complex[dt](array, 0)
            else:
                _sort_lanes_real[dt](array, 0)
            return
    raise Error("TypeError: unsupported dtype for sort")


def _flat_argsort_dispatch(imm array: NDArray, mut out: NDArray) raises:
    var code = array.dtype().code
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _argsort_lanes_complex[dt](array, out, 0)
            else:
                _argsort_lanes_real[dt](array, out, 0)
            return
    raise Error("TypeError: unsupported dtype for argsort")


# ---------------------------------------------------------------------------
# Public sort / argsort
# ---------------------------------------------------------------------------


def sort(
    a: NDArray,
    axis: Optional[Int] = -1,
    kind: Optional[String] = None,
) raises -> NDArray:
    """Return a sorted copy (NumPy ``np.sort``)."""
    _ = _sort_kind(kind)
    if not axis:
        var result = a.flatten("C")
        _flat_sort_dispatch(result)
        return result^
    var ax = normalize_axis(axis.value(), a.ndim())
    var result = _keep_order_copy(a)
    _sort_lanes_dispatch(result, ax)
    return result^


def sort_inplace(
    mut a: NDArray,
    axis: Int = -1,
    kind: Optional[String] = None,
) raises:
    """Sort ``a`` in place (``NDArray.sort``)."""
    _ = _sort_kind(kind)
    var ax = normalize_axis(axis, a.ndim())
    if not a.flags_writeable():
        raise Error("ValueError: sort array is read-only")
    _sort_lanes_dispatch(a, ax)


def argsort(
    a: NDArray,
    axis: Optional[Int] = -1,
    kind: Optional[String] = None,
) raises -> NDArray:
    """Return int64 indices that sort each lane (NumPy ``np.argsort``)."""
    _ = _sort_kind(kind)
    if a.ndim() == 0:
        # NumPy promotes a 0-D input to a length-1 axis before normalizing.
        if axis:
            _ = normalize_axis(axis.value(), 1)
        var flat = List[Int]()
        flat.append(1)
        var result = _int64_result(flat)
        store_scalar[DType.int64](result.data_ptr(), 0, Scalar[DType.int64](0))
        _ = result.size()
        return result^
    if not axis:
        var shape = List[Int]()
        shape.append(a.size())
        var result = _int64_result(shape)
        var values = a.flatten("C")
        _flat_argsort_dispatch(values, result)
        return result^
    var ax = normalize_axis(axis.value(), a.ndim())
    var result = _int64_result(_copy_shape(a))
    _argsort_lanes_dispatch(a, result, ax)
    return result^


# ---------------------------------------------------------------------------
# Partition / argpartition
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


def _normalize_kth_list(imm kth: List[Int], dim: Int) raises -> List[Int]:
    var result = List[Int]()
    for i in range(len(kth)):
        result.append(_normalize_kth(kth[i], dim))
    return result^


def _partition_impl(
    a: NDArray, imm kth: List[Int], axis: Optional[Int]
) raises -> NDArray:
    if not axis:
        var dim = a.size()
        if dim > 0:
            for i in range(len(kth)):
                _ = _normalize_kth(kth[i], dim)
        var result = a.flatten("C")
        if dim > 0 and len(kth) > 0:
            _flat_sort_dispatch(result)
        return result^
    var ax = normalize_axis(axis.value(), a.ndim())
    var dim = a.shape(ax)
    if dim > 0:
        for i in range(len(kth)):
            _ = _normalize_kth(kth[i], dim)
    var result = _keep_order_copy(a)
    if dim > 0 and len(kth) > 0:
        _sort_lanes_dispatch(result, ax)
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
    """In-place ``NDArray.partition`` (full-lane ordering is sufficient)."""
    var ax = normalize_axis(axis, a.ndim())
    var dim = a.shape(ax)
    if dim > 0:
        _ = _normalize_kth(kth, dim)
    if not a.flags_writeable():
        raise Error("ValueError: partition array is read-only")
    if dim > 0:
        _sort_lanes_dispatch(a, ax)


def partition_inplace_list(
    mut a: NDArray, kth: List[Int], axis: Int = -1
) raises:
    """In-place ``NDArray.partition`` with every requested ``kth``."""
    var ax = normalize_axis(axis, a.ndim())
    var dim = a.shape(ax)
    if dim > 0:
        _ = _normalize_kth_list(kth, dim)
    if not a.flags_writeable():
        raise Error("ValueError: partition array is read-only")
    if dim > 0:
        _sort_lanes_dispatch(a, ax)


def _argpartition_impl(
    a: NDArray, imm kth: List[Int], axis: Optional[Int]
) raises -> NDArray:
    if a.ndim() == 0 and axis:
        # NumPy promotes a 0-D input to a length-1 axis before normalizing.
        _ = normalize_axis(axis.value(), 1)
        for i in range(len(kth)):
            _ = _normalize_kth(kth[i], 1)
        var flat_shape = List[Int]()
        flat_shape.append(1)
        var out = _int64_result(flat_shape)
        store_scalar[DType.int64](out.data_ptr(), 0, Scalar[DType.int64](0))
        _ = out.size()
        return out^
    if not axis:
        var dim = a.size()
        if dim > 0:
            for i in range(len(kth)):
                _ = _normalize_kth(kth[i], dim)
        var shape = List[Int]()
        shape.append(dim)
        var result = _int64_result(shape)
        if dim > 0:
            var values = a.flatten("C")
            _flat_argsort_dispatch(values, result)
        return result^
    var ax = normalize_axis(axis.value(), a.ndim())
    var dim = a.shape(ax)
    if dim > 0:
        for i in range(len(kth)):
            _ = _normalize_kth(kth[i], dim)
    var result = _int64_result(_copy_shape(a))
    if dim > 0:
        _argsort_lanes_dispatch(a, result, ax)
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
# searchsorted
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


def _search_positions(
    a: NDArray, sorter: Optional[NDArray]
) raises -> List[Int]:
    var count = a.size()
    var stride = a.stride(0)
    var base = a.offset()
    var result = List[Int]()
    if sorter:
        var indices = sorter.value().astype(
            DTypeDesc(DTypeCode.INT64), order="K", casting="unsafe", copy=True
        )
        var ptr = indices.data_ptr()
        for i in range(count):
            var idx = Int(load_scalar[DType.int64](ptr, i * 8))
            if idx < 0 or idx >= count:
                raise Error(
                    String(
                        "IndexError: index ",
                        idx,
                        " is out of bounds for axis 0 with size ",
                        count,
                    )
                )
            result.append(base + idx * stride)
        _ = indices.size()
    else:
        for i in range(count):
            result.append(base + i * stride)
    _ = a.size()
    return result^


def _search_real[
    dt: DType
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    imm positions: List[Int],
    v_ptr: Pointer[UInt8, MutUntrackedOrigin],
    imm v_offsets: List[Int],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    right: Bool,
):
    var n = len(positions)
    for cell in range(len(v_offsets)):
        var value = load_scalar[dt](v_ptr, v_offsets[cell])
        var lo = 0
        var hi = n
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            var probe = load_scalar[dt](a_ptr, positions[mid])
            var cmp = _cmp_real[dt](probe, value)
            if cmp < 0 or (right and cmp == 0):
                lo = mid + 1
            else:
                hi = mid
        store_scalar[DType.int64](out_ptr, cell * 8, Scalar[DType.int64](lo))


def _search_complex[
    dt: DType
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    imm positions: List[Int],
    v_ptr: Pointer[UInt8, MutUntrackedOrigin],
    imm v_offsets: List[Int],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    right: Bool,
):
    var n = len(positions)
    for cell in range(len(v_offsets)):
        var value = load_complex_scalar[dt](v_ptr, v_offsets[cell])
        var lo = 0
        var hi = n
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            var probe = load_complex_scalar[dt](a_ptr, positions[mid])
            var cmp = _cmp_complex[dt](probe, value)
            if cmp < 0 or (right and cmp == 0):
                lo = mid + 1
            else:
                hi = mid
        store_scalar[DType.int64](out_ptr, cell * 8, Scalar[DType.int64](lo))


def _search_dispatch(
    code: DTypeCode,
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    imm positions: List[Int],
    v_ptr: Pointer[UInt8, MutUntrackedOrigin],
    imm v_offsets: List[Int],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    right: Bool,
) raises:
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _search_complex[dt](
                    a_ptr, positions, v_ptr, v_offsets, out_ptr, right
                )
            else:
                _search_real[dt](
                    a_ptr, positions, v_ptr, v_offsets, out_ptr, right
                )
            return
    raise Error("TypeError: unsupported dtype for searchsorted")


def _v_offsets(v: NDArray) -> List[Int]:
    var result = List[Int]()
    var iterator = FlatIterator(v)
    while True:
        try:
            result.append(iterator.__next__())
        except StopIteration:
            break
    _ = v.size()
    return result^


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
    var positions = _search_positions(a_work, sorter)
    var offsets = _v_offsets(v_work)
    var result = _int64_result(_copy_shape(v))
    var out_ptr = result.data_ptr()
    _search_dispatch(
        code,
        a_work.data_ptr(),
        positions,
        v_work.data_ptr(),
        offsets,
        out_ptr,
        right,
    )
    _ = a_work.size()
    _ = v_work.size()
    _ = result.size()
    return result^
