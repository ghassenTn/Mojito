"""Array creation and conversion (Step 11).

This module owns NumPy's construction surface:

* ``array`` / ``asarray`` from Python-style nested data, scalars and existing
  ``NDArray`` objects, including the NumPy 2.x ``copy=`` contract, order
  resolution (``C``/``F``/``A``/``K``) and ``ndmin``;
* ``arange`` / ``linspace`` / ``logspace`` / ``geomspace``;
* ``eye`` / ``identity`` / ``diag`` / ``tril`` / ``triu``;
* ``empty_like`` / ``zeros_like`` / ``ones_like`` / ``full_like`` and ``ones``;
* ``unsafe_from_span`` for caller-owned memory (Amendment A5).

Nested Python sequences are represented by the existing
:class:`mojito.scalar.NestedList` (shape + flat C-order values) or by the
statically typed ``List[...]`` overloads.  The typed overloads perform the
rectangularity walk and raise NumPy 2.5.5's exact inhomogeneous-shape
``ValueError``; ``NestedList`` inputs are already rectangular by construction.

Value semantics follow the rest of the port: a zero-copy conversion returns a
fresh shallow ``NDArray`` handle whose flag byte is restored to the source's,
mirroring NumPy returning the identical object for ``asarray``/``copy=False``.
"""

from std.collections import List
from std.complex import ComplexSIMD
from std.ffi import external_call
from std.math import ceil as math_ceil
from std.math import floor as math_floor
from std.memory import ArcPointer, Pointer

from mojito import MAXDIMS
from mojito.array import (
    ALIGNED,
    NDArray,
    OWNDATA,
    WRITEABLE,
    FlatIterator,
    _flags_preserving_copy,
    empty,
    full,
    zeros,
)
from mojito.casting import (
    ORDER_A,
    ORDER_K,
    astype_order_from_name,
    layout_strides,
)
from mojito.dtype import (
    DTypeCode,
    DTypeDesc,
    is_boolean,
    is_complex,
    is_float,
    is_integer,
    is_signed,
    is_unsigned,
    promote,
)
from mojito.memory import Buffer, keep_alive
from mojito.meta import (
    ORDER_C,
    ORDER_F,
    ArrayMeta,
    shape_size,
    validate_shape,
)
from mojito.scalar import (
    NestedList,
    SCALAR_BIG,
    SCALAR_BOOL,
    SCALAR_COMPLEX,
    SCALAR_FLOAT,
    SCALAR_INT,
    SCALAR_RAW,
    SCALAR_UINT,
    ScalarValue,
    _python_float_value,
    convert_fill,
    convert_full,
    load_scalar_value,
    python_from_raw,
    store_scalar_value,
)
from mojito.shape import (
    _contiguous_view_strides,
    _keep_order_copy,
    _new_owned,
    broadcast_arrays,
    diagonal as _diagonal_view,
    moveaxis,
)


# ---------------------------------------------------------------------------
# Small validation / formatting helpers
# ---------------------------------------------------------------------------


def _libm_pow(base: Float64, exponent: Float64) -> Float64:
    """Call libm ``pow`` so values match NumPy's ``npy_pow`` bit for bit."""
    return external_call["pow", Float64, Float64, Float64](base, exponent)


def _libm_log10(value: Float64) -> Float64:
    """Call libm ``log10`` (NumPy's ``npy_log10`` on this platform)."""
    return external_call["log10", Float64, Float64](value)


def _parse_ndmin(ndmin: Int) raises -> Int:
    """Clamp negative ``ndmin`` to zero and enforce NumPy's 64-rank cap."""
    if ndmin <= 0:
        return 0
    if ndmin > MAXDIMS:
        raise Error("ValueError: ndmin must be <= ndmax (64)")
    return ndmin


def _tuple_text(imm values: List[Int]) -> String:
    """Render a shape-like tuple: ``()``, ``(3,)`` or ``(2, 3)``."""
    if len(values) == 0:
        return String("()")
    if len(values) == 1:
        return String("(", values[0], ",)")
    var text = String("(", values[0])
    for i in range(1, len(values)):
        text += String(", ", values[i])
    return text + String(")")


def _raise_ragged(dimension: Int, imm detected: List[Int]) raises:
    """NumPy 2.5.5's inhomogeneous-shape ValueError."""
    raise Error(
        String(
            (
                "ValueError: setting an array element with a sequence. The"
                " requested array has an inhomogeneous shape after "
            ),
            dimension,
            " dimensions. The detected shape was ",
            _tuple_text(detected),
            " + inhomogeneous part.",
        )
    )


def _optional_dtype_text(dtype: Optional[DTypeDesc]) -> DTypeDesc:
    """Internal helper: return ``dtype`` or the default float64."""
    if dtype:
        return dtype.value()
    return DTypeDesc(DTypeCode.FLOAT64)


# ---------------------------------------------------------------------------
# Dtype inference for nested Python data
# ---------------------------------------------------------------------------


def infer_dtype(values: List[ScalarValue]) raises -> DTypeDesc:
    """Infer NumPy 2.5.5's dtype for a flat sequence of Python-style values.

    The hierarchy implemented here is the supported numeric subset:

    ``bool`` < ``int64`` < ``uint64`` (ints above ``INT64_MAX``) <
    ``float64`` < ``complex128``.  An empty sequence infers ``float64``.
    Raw typed scalars keep their exact dtype and fold through promotion.
    Python integers outside ``[-2**63, 2**64-1]`` would infer object dtype and
    raise a clear out-of-scope ``TypeError``.
    """
    if len(values) == 0:
        return DTypeDesc(DTypeCode.FLOAT64)

    var code = DTypeCode.BOOL
    var saw_value = False
    for i in range(len(values)):
        ref value = values[i]
        var kind = value.tag
        if kind == SCALAR_RAW:
            var raw_code = value.dtype.code
            code = raw_code if not saw_value else promote(code, raw_code)
            saw_value = True
            continue
        if kind == SCALAR_BOOL:
            var candidate = DTypeCode.BOOL
            code = candidate if not saw_value else promote(code, candidate)
            saw_value = True
            continue
        if kind == SCALAR_BIG:
            raise Error(
                "TypeError: Python int too large for the supported numeric"
                " dtypes; object dtype arrays are outside Step 11 scope"
            )
        if kind == SCALAR_INT:
            var candidate = DTypeCode.INT64
            code = candidate if not saw_value else promote(code, candidate)
            saw_value = True
            continue
        if kind == SCALAR_UINT:
            var candidate = DTypeCode.UINT64
            code = candidate if not saw_value else promote(code, candidate)
            saw_value = True
            continue
        if kind == SCALAR_FLOAT:
            var candidate = DTypeCode.FLOAT64
            code = candidate if not saw_value else promote(code, candidate)
            saw_value = True
            continue
        var candidate = DTypeCode.COMPLEX128
        code = candidate if not saw_value else promote(code, candidate)
        saw_value = True
    return DTypeDesc(code)


# ---------------------------------------------------------------------------
# Flat construction
# ---------------------------------------------------------------------------


def _flat_to_array(
    imm shape: List[Int],
    values: List[ScalarValue],
    dtype: DTypeDesc,
    order: UInt8,
) raises -> NDArray:
    """Build a new array from flat C-order values with PyArray_Pack coercion."""
    var result = NDArray(shape, dtype, order)
    var expected = shape_size(shape)
    if expected != len(values):
        # ``NestedList`` callers hand us a claimed shape; a mismatch is the
        # same class of error as a ragged Python sequence.
        raise Error(
            String(
                (
                    "ValueError: setting an array element with a sequence. The"
                    " requested array has an inhomogeneous shape after 1"
                    " dimensions. The detected shape was "
                ),
                _tuple_text(shape),
                " + inhomogeneous part.",
            )
        )
    if expected == 0:
        return result^

    var ptr = result._buffer[].ptr
    var iterator = FlatIterator(result)
    var index = 0
    while True:
        try:
            var offset = iterator.__next__()
            store_scalar_value(
                ptr, offset, dtype, convert_fill(values[index], dtype)
            )
            index += 1
        except StopIteration:
            break
    return result^


def _prepend_ones(array: NDArray, extra: Int) raises -> NDArray:
    """Return ``array`` as a view with ``extra`` size-1 axes prepended.

    NumPy's ``ndmin`` expansion produces an ``OWNDATA=False`` view even when
    the underlying data was just created.  Strides for the new leading axes
    follow the source's dominant order: for C layout the first existing stride
    multiplied by the first extent, for F layout the innermost stride, and for
    a 0-D source the itemsize.
    """
    if extra <= 0:
        return _flags_preserving_copy(array)

    var ndim = array.ndim()
    var new_shape = List[Int](length=extra, fill=1)
    var new_strides = List[Int](length=extra, fill=0)
    for axis in range(ndim):
        new_shape.append(array.shape(axis))
        new_strides.append(array.stride(axis))

    var leading = array.itemsize()
    if ndim > 0:
        if array.flags_c():
            leading = array.shape(0) * array.stride(0)
        elif array.flags_f():
            leading = array.stride(0)
    for axis in range(extra):
        new_strides[axis] = leading

    var meta = ArrayMeta.from_shape_strides(
        new_shape, new_strides, array.dtype()
    )
    var buffer = array._buffer.copy()
    var result = NDArray.unsafe_from_parts(
        buffer^,
        meta^,
        array.offset(),
        (WRITEABLE if array.flags_writeable() else UInt8(0))
        | (ALIGNED if array.flags_aligned() else UInt8(0)),
    )
    return result^


# ---------------------------------------------------------------------------
# Nested-list flattening with rectangularity validation
# ---------------------------------------------------------------------------


def _flatten_1d(
    values: List[ScalarValue],
) -> Tuple[List[Int], List[ScalarValue]]:
    var shape = List[Int]()
    shape.append(len(values))
    return (shape^, values.copy())


def _flatten_2d(
    values: List[List[ScalarValue]],
) raises -> Tuple[List[Int], List[ScalarValue]]:
    var rows = len(values)
    if rows == 0:
        var empty_shape = List[Int]()
        empty_shape.append(0)
        return (empty_shape^, List[ScalarValue]())
    var cols = len(values[0])
    for i in range(rows):
        if len(values[i]) != cols:
            var detected = List[Int]()
            detected.append(rows)
            _raise_ragged(1, detected)
    var shape = List[Int]()
    shape.append(rows)
    shape.append(cols)
    var flat = List[ScalarValue]()
    for i in range(rows):
        for j in range(cols):
            flat.append(values[i][j])
    return (shape^, flat^)


def _flatten_3d(
    values: List[List[List[ScalarValue]]],
) raises -> Tuple[List[Int], List[ScalarValue]]:
    var outer = len(values)
    if outer == 0:
        var shape = List[Int]()
        shape.append(0)
        return (shape^, List[ScalarValue]())

    var middle = len(values[0])
    for i in range(outer):
        if len(values[i]) != middle:
            var detected = List[Int]()
            detected.append(outer)
            _raise_ragged(1, detected)

    if middle == 0:
        var shape = List[Int]()
        shape.append(outer)
        shape.append(0)
        return (shape^, List[ScalarValue]())

    var inner = len(values[0][0])
    for i in range(outer):
        for j in range(middle):
            if len(values[i][j]) != inner:
                var detected = List[Int]()
                detected.append(outer)
                detected.append(middle)
                _raise_ragged(2, detected)

    var shape = List[Int]()
    shape.append(outer)
    shape.append(middle)
    shape.append(inner)
    var flat = List[ScalarValue]()
    for i in range(outer):
        for j in range(middle):
            for k in range(inner):
                flat.append(values[i][j][k])
    return (shape^, flat^)


def _flatten_4d(
    values: List[List[List[List[ScalarValue]]]],
) raises -> Tuple[List[Int], List[ScalarValue]]:
    var d0 = len(values)
    if d0 == 0:
        var shape = List[Int]()
        shape.append(0)
        return (shape^, List[ScalarValue]())

    var d1 = len(values[0])
    for i in range(d0):
        if len(values[i]) != d1:
            var detected = List[Int]()
            detected.append(d0)
            _raise_ragged(1, detected)

    if d1 == 0:
        var shape = List[Int]()
        shape.append(d0)
        shape.append(0)
        return (shape^, List[ScalarValue]())

    var d2 = len(values[0][0])
    for i in range(d0):
        for j in range(d1):
            if len(values[i][j]) != d2:
                var detected = List[Int]()
                detected.append(d0)
                detected.append(d1)
                _raise_ragged(2, detected)

    if d2 == 0:
        var shape = List[Int]()
        shape.append(d0)
        shape.append(d1)
        shape.append(0)
        return (shape^, List[ScalarValue]())

    var d3 = len(values[0][0][0])
    for i in range(d0):
        for j in range(d1):
            for k in range(d2):
                if len(values[i][j][k]) != d3:
                    var detected = List[Int]()
                    detected.append(d0)
                    detected.append(d1)
                    detected.append(d2)
                    _raise_ragged(3, detected)

    var shape = List[Int]()
    shape.append(d0)
    shape.append(d1)
    shape.append(d2)
    shape.append(d3)
    var flat = List[ScalarValue]()
    for i in range(d0):
        for j in range(d1):
            for k in range(d2):
                for l in range(d3):
                    flat.append(values[i][j][k][l])
    return (shape^, flat^)


# ---------------------------------------------------------------------------
# array / asarray from nested Python data
# ---------------------------------------------------------------------------


def _array_from_flat(
    shape: List[Int],
    values: List[ScalarValue],
    dtype: Optional[DTypeDesc],
    order: String,
    ndmin: Int,
    copy: Bool = True,
) raises -> NDArray:
    if not copy:
        raise Error(
            "ValueError: Unable to avoid copy while creating an array as"
            " requested."
        )
    var rank = _parse_ndmin(ndmin)
    var token = astype_order_from_name(order)
    if token == ORDER_A:
        token = ORDER_C
    if token == ORDER_K:
        token = ORDER_C
    var resolved = dtype.value() if dtype else infer_dtype(values)
    var result = _flat_to_array(shape, values, resolved, token)
    if rank > result.ndim():
        return _prepend_ones(result, rank - result.ndim())
    return result^


def array(
    nested: NestedList,
    dtype: Optional[DTypeDesc] = None,
    copy: Bool = True,
    order: String = "K",
    ndmin: Int = 0,
) raises -> NDArray:
    """Create an array from a rectangular nested sequence (NumPy ``array``).

    Fresh nested data must be materialized, so ``copy=False`` raises NumPy
    2.x's "Unable to avoid copy" ValueError.  ``asarray`` copies the same
    data silently; only the ``NDArray`` overloads can avoid a copy.
    """
    var shape = List[Int]()
    for axis in range(nested.ndim()):
        shape.append(nested.shape(axis))
    return _array_from_flat(
        shape, nested.to_flat_list(), dtype, order, ndmin, copy
    )


def array(
    value: ScalarValue,
    dtype: Optional[DTypeDesc] = None,
    copy: Bool = True,
    order: String = "K",
    ndmin: Int = 0,
) raises -> NDArray:
    """Create a 0-D array from one Python scalar."""
    var values = List[ScalarValue]()
    values.append(value)
    var shape = List[Int]()
    return _array_from_flat(shape, values, dtype, order, ndmin, copy)


def array(
    values: List[ScalarValue],
    dtype: Optional[DTypeDesc] = None,
    copy: Bool = True,
    order: String = "K",
    ndmin: Int = 0,
) raises -> NDArray:
    """Create a 1-D array from a flat list of Python-style scalars."""
    var pair = _flatten_1d(values)
    return _array_from_flat(pair[0], pair[1], dtype, order, ndmin, copy)


def array(
    values: List[List[ScalarValue]],
    dtype: Optional[DTypeDesc] = None,
    copy: Bool = True,
    order: String = "K",
    ndmin: Int = 0,
) raises -> NDArray:
    """Create a 2-D array, rejecting ragged rows with NumPy's exact text."""
    var pair = _flatten_2d(values)
    return _array_from_flat(pair[0], pair[1], dtype, order, ndmin, copy)


def array(
    values: List[List[List[ScalarValue]]],
    dtype: Optional[DTypeDesc] = None,
    copy: Bool = True,
    order: String = "K",
    ndmin: Int = 0,
) raises -> NDArray:
    """Create a 3-D array, validating each nesting level separately."""
    var pair = _flatten_3d(values)
    return _array_from_flat(pair[0], pair[1], dtype, order, ndmin, copy)


def array(
    values: List[List[List[List[ScalarValue]]]],
    dtype: Optional[DTypeDesc] = None,
    copy: Bool = True,
    order: String = "K",
    ndmin: Int = 0,
) raises -> NDArray:
    """Create a 4-D array, validating each nesting level separately."""
    var pair = _flatten_4d(values)
    return _array_from_flat(pair[0], pair[1], dtype, order, ndmin, copy)


# ---------------------------------------------------------------------------
# array / asarray from an existing NDArray
# ---------------------------------------------------------------------------


def _order_ok(array: NDArray, token: UInt8) -> Bool:
    if token == ORDER_C:
        return array.flags_c()
    if token == ORDER_F:
        return array.flags_f()
    if token == ORDER_A:
        return array.flags_c() or array.flags_f()
    return True


def _copy_in_order(array: NDArray, token: UInt8) raises -> NDArray:
    """Deep copy honouring ``C``/``F``/``A``/``K`` allocation order."""
    if token == ORDER_C:
        return array.deep_copy(ORDER_C)
    if token == ORDER_F:
        return array.deep_copy(ORDER_F)
    if token == ORDER_A:
        if array.flags_f() and not array.flags_c():
            return array.deep_copy(ORDER_F)
        return array.deep_copy(ORDER_C)
    return _keep_order_copy(array)


def _array_from_ndarray(
    source: NDArray,
    dtype: Optional[DTypeDesc],
    copy: Bool,
    order: String,
    ndmin: Int,
    allow_copy: Bool,
) raises -> NDArray:
    """Shared ``array``/``asarray`` conversion for an NDArray input.

    ``allow_copy`` is ``False`` for ``array(copy=False)`` (raise when a copy is
    unavoidable) and ``True`` for ``asarray`` (copy silently).
    """
    var rank = _parse_ndmin(ndmin)
    var token = astype_order_from_name(order)
    var wants_dtype = dtype and dtype.value() != source.dtype()
    var order_ok = _order_ok(source, token)

    if not copy and not allow_copy and (wants_dtype or not order_ok):
        raise Error(
            "ValueError: Unable to avoid copy while creating an array as"
            " requested."
        )

    var result: NDArray
    if not copy and not wants_dtype and order_ok:
        result = _flags_preserving_copy(source)
    elif wants_dtype:
        var target = dtype.value()
        var order_text = "K"
        if token == ORDER_C:
            order_text = "C"
        elif token == ORDER_F:
            order_text = "F"
        elif token == ORDER_A:
            order_text = "A"
        result = source.astype(target, order_text, "unsafe", True)
    else:
        result = _copy_in_order(source, token)

    if rank > result.ndim():
        return _prepend_ones(result, rank - result.ndim())
    return result^


def array(
    source: NDArray,
    dtype: Optional[DTypeDesc] = None,
    copy: Bool = True,
    order: String = "K",
    ndmin: Int = 0,
) raises -> NDArray:
    """NumPy 2.x ``array(ndarray, ...)`` with the ``copy=False`` contract."""
    return _array_from_ndarray(source, dtype, copy, order, ndmin, False)


def asarray(
    source: NDArray,
    dtype: Optional[DTypeDesc] = None,
    order: String = "K",
    ndmin: Int = 0,
) raises -> NDArray:
    """Return a view when possible, copying only when dtype/order require it.

    NumPy 2.5.5's ``asarray`` has no ``ndmin`` keyword; this port accepts it
    as a deliberate convenience extension while keeping the same copy rules.
    """
    return _array_from_ndarray(source, dtype, False, order, ndmin, True)


def asarray(
    nested: NestedList,
    dtype: Optional[DTypeDesc] = None,
    order: String = "K",
    ndmin: Int = 0,
) raises -> NDArray:
    var shape = List[Int]()
    for axis in range(nested.ndim()):
        shape.append(nested.shape(axis))
    return _array_from_flat(
        shape, nested.to_flat_list(), dtype, order, ndmin, True
    )


def asarray(
    value: ScalarValue,
    dtype: Optional[DTypeDesc] = None,
    order: String = "K",
    ndmin: Int = 0,
) raises -> NDArray:
    var values = List[ScalarValue]()
    values.append(value)
    var shape = List[Int]()
    return _array_from_flat(shape, values, dtype, order, ndmin, True)


def asarray(
    values: List[ScalarValue],
    dtype: Optional[DTypeDesc] = None,
    order: String = "K",
    ndmin: Int = 0,
) raises -> NDArray:
    var pair = _flatten_1d(values)
    return _array_from_flat(pair[0], pair[1], dtype, order, ndmin, True)


def asarray(
    values: List[List[ScalarValue]],
    dtype: Optional[DTypeDesc] = None,
    order: String = "K",
    ndmin: Int = 0,
) raises -> NDArray:
    var pair = _flatten_2d(values)
    return _array_from_flat(pair[0], pair[1], dtype, order, ndmin, True)


def asarray(
    values: List[List[List[ScalarValue]]],
    dtype: Optional[DTypeDesc] = None,
    order: String = "K",
    ndmin: Int = 0,
) raises -> NDArray:
    var pair = _flatten_3d(values)
    return _array_from_flat(pair[0], pair[1], dtype, order, ndmin, True)


# ---------------------------------------------------------------------------
# arange
# ---------------------------------------------------------------------------


def _arange_length_int(start: Int, stop: Int, step: Int) raises -> Int:
    if step == 0:
        raise Error("ZeroDivisionError: division by zero")
    var length = 0
    if step > 0:
        if start < stop:
            length = (stop - start + step - 1) // step
    else:
        if start > stop:
            var magnitude = -step
            length = (start - stop + magnitude - 1) // magnitude
    return length


def _arange_length_float(
    start: Float64, stop: Float64, step: Float64
) raises -> Int:
    if step == 0.0:
        raise Error("ZeroDivisionError: division by zero")
    var ratio = (stop - start) / step
    if ratio != ratio:
        raise Error("ValueError: arange: cannot compute length")
    var length = Int(math_ceil(ratio))
    if length < 0:
        length = 0
    return length


def _arange_store_int(
    mut result: NDArray,
    start: Int,
    step: Int,
    length: Int,
    dtype: DTypeDesc,
) raises:
    var ptr = result._buffer[].ptr
    var offset = 0
    var value = start
    for _ in range(length):
        store_scalar_value(ptr, offset, dtype, ScalarValue.from_int(value))
        value += step
        offset += result.itemsize()


def _arange_store_float(
    mut result: NDArray,
    start: Float64,
    step: Float64,
    length: Int,
    dtype: DTypeDesc,
) raises:
    """Reproduce NumPy's ``@TYPE@_fill`` second-value algorithm.

    NumPy stores ``start`` and ``start + step`` in the destination dtype and
    then uses their difference as the increment, which is why values such as
    ``arange(1, 2, 0.1)[-1]`` are ``1.9000000000000008`` rather than ``1.9``.
    """
    var ptr = result._buffer[].ptr
    var offset = 0
    if is_integer(dtype.code) or is_boolean(dtype.code):
        var first = Int(start)
        var second = Int(start + step)
        var delta = second - first
        for i in range(length):
            store_scalar_value(
                ptr,
                offset,
                dtype,
                ScalarValue.from_int(first + i * delta),
            )
            offset += result.itemsize()
        return
    var first = start
    var second = start + step
    var delta = second - first
    for i in range(length):
        store_scalar_value(
            ptr,
            offset,
            dtype,
            ScalarValue.from_float(first + Float64(i) * delta),
        )
        offset += result.itemsize()


def _validate_arange_bound(value: ScalarValue, dtype: DTypeDesc) raises:
    """NumPy converts ``start``/``step`` to an explicit integer dtype first."""
    if is_integer(dtype.code) or is_boolean(dtype.code):
        _ = convert_fill(value, dtype)


def _arange_int(
    start: Int,
    stop: Int,
    step: Int,
    dtype: Optional[DTypeDesc],
) raises -> NDArray:
    var length = _arange_length_int(start, stop, step)
    var target = dtype.value() if dtype else DTypeDesc(DTypeCode.INT64)
    if dtype:
        _validate_arange_bound(ScalarValue.from_int(start), target)
        _validate_arange_bound(ScalarValue.from_int(step), target)
    if is_boolean(target.code) and length > 2:
        raise Error(
            "TypeError: arange() is only supported for booleans when the"
            " result has at most length 2."
        )
    var shape = List[Int]()
    shape.append(length)
    var result = NDArray(shape, target, ORDER_C)
    _arange_store_int(result, start, step, length, target)
    return result^


def _arange_float(
    start: Float64,
    stop: Float64,
    step: Float64,
    dtype: Optional[DTypeDesc],
) raises -> NDArray:
    var length = _arange_length_float(start, stop, step)
    var target = dtype.value() if dtype else DTypeDesc(DTypeCode.FLOAT64)
    if is_boolean(target.code) and length > 2:
        raise Error(
            "TypeError: arange() is only supported for booleans when the"
            " result has at most length 2."
        )
    var shape = List[Int]()
    shape.append(length)
    var result = NDArray(shape, target, ORDER_C)
    _arange_store_float(result, start, step, length, target)
    return result^


def arange(stop: Int, dtype: Optional[DTypeDesc] = None) raises -> NDArray:
    return _arange_int(0, stop, 1, dtype)


def arange(stop: Float64, dtype: Optional[DTypeDesc] = None) raises -> NDArray:
    return _arange_float(0.0, stop, 1.0, dtype)


def arange(
    start: Int, stop: Int, step: Int = 1, dtype: Optional[DTypeDesc] = None
) raises -> NDArray:
    return _arange_int(start, stop, step, dtype)


def arange(
    start: Float64,
    stop: Float64,
    step: Float64 = 1.0,
    dtype: Optional[DTypeDesc] = None,
) raises -> NDArray:
    return _arange_float(start, stop, step, dtype)


def arange(
    start: Int,
    stop: Float64,
    step: Float64 = 1.0,
    dtype: Optional[DTypeDesc] = None,
) raises -> NDArray:
    return _arange_float(Float64(start), stop, step, dtype)


def arange(
    start: Float64,
    stop: Int,
    step: Float64 = 1.0,
    dtype: Optional[DTypeDesc] = None,
) raises -> NDArray:
    return _arange_float(start, Float64(stop), step, dtype)


# ---------------------------------------------------------------------------
# linspace / logspace / geomspace
# ---------------------------------------------------------------------------


def _linspace_dtype(
    dtype: Optional[DTypeDesc], complex_input: Bool = False
) -> DTypeDesc:
    if dtype:
        return dtype.value()
    if complex_input:
        return DTypeDesc(DTypeCode.COMPLEX128)
    return DTypeDesc(DTypeCode.FLOAT64)


def _cast_linspace_value(value: Float64, dtype: DTypeDesc) -> ScalarValue:
    if is_integer(dtype.code) or is_boolean(dtype.code):
        return ScalarValue.from_float(math_floor(value))
    return ScalarValue.from_float(value)


def _linspace_axis_result(result: NDArray, target: DTypeDesc) raises -> NDArray:
    """Apply NumPy's final ``axis``/``astype`` ownership rules for scalar input.

    NumPy moves the sample axis first and only then casts (``astype(copy=False)``).
    A float64 cast is a no-op and keeps the ``OWNDATA=False`` moveaxis view; any
    other target dtype makes an owning K-order copy.
    """
    var moved = moveaxis(result, 0, -1)
    if target.code != DTypeCode.FLOAT64:
        return _keep_order_copy(moved)
    return moved^


def linspace(
    start: Float64,
    stop: Float64,
    num: Int = 50,
    endpoint: Bool = True,
    dtype: Optional[DTypeDesc] = None,
    axis: Int = 0,
) raises -> NDArray:
    """Evenly spaced samples over ``[start, stop]`` (NumPy ``linspace``)."""
    if num < 0:
        raise Error(
            String(
                "ValueError: Number of samples, ",
                num,
                ", must be non-negative.",
            )
        )
    if axis != 0 and axis != -1:
        raise Error(
            String(
                "AxisError: destination: axis ",
                axis,
                " is out of bounds for array of dimension 1",
            )
        )
    var target = _linspace_dtype(dtype)
    var shape = List[Int]()
    shape.append(num)
    var result = NDArray(shape, target, ORDER_C)
    if num == 0:
        if axis == -1:
            return _linspace_axis_result(result, target)
        return result^
    result._buffer[].zero_fill()

    var ptr = result._buffer[].ptr
    var step = Float64(0.0)
    if endpoint:
        if num > 1:
            step = (stop - start) / Float64(num - 1)
    else:
        step = (stop - start) / Float64(num)

    if target.code == DTypeCode.FLOAT64:
        # NumPy computes ``y = arange(num) * step`` and then ``y += start`` in
        # two separate passes.  Keeping the product rounded before the add is
        # observable (e.g. ``linspace(-1, 1, 7)[3]`` is exactly 0.0), so do not
        # let the compiler contract the multiply-add into an FMA.
        var itemsize = result.itemsize()
        for i in range(num):
            var product = Float64(i) * step
            store_scalar_value(
                ptr,
                i * itemsize,
                target,
                convert_fill(ScalarValue.from_float(product), target),
            )
        for i in range(num):
            var raw = load_scalar_value(
                ptr, i * itemsize, DTypeDesc(DTypeCode.FLOAT64)
            )
            var value = _python_float_value(python_from_raw(raw)) + start
            if endpoint and num > 1 and i == num - 1:
                value = stop
            store_scalar_value(
                ptr,
                i * itemsize,
                target,
                convert_fill(ScalarValue.from_float(value), target),
            )
    else:
        for i in range(num):
            var value = start + Float64(i) * step
            if endpoint and num > 1 and i == num - 1:
                value = stop
            store_scalar_value(
                ptr,
                i * result.itemsize(),
                target,
                convert_fill(_cast_linspace_value(value, target), target),
            )

    if axis == -1:
        return _linspace_axis_result(result, target)
    # NumPy's float64/default scalar path returns a view of an internal
    # temporary (OWNDATA=False) for every non-trivial size.
    if (not dtype or dtype.value().code == DTypeCode.FLOAT64) and (
        num >= 2 or (num == 1 and not endpoint)
    ):
        var view = NDArray(copy=result)
        view._flags = view._flags & UInt8(0xFD)
        return view^
    return result^


def linspace(
    start: Int,
    stop: Int,
    num: Int = 50,
    endpoint: Bool = True,
    dtype: Optional[DTypeDesc] = None,
    axis: Int = 0,
) raises -> NDArray:
    return linspace(Float64(start), Float64(stop), num, endpoint, dtype, axis)


def linspace(
    start: Int,
    stop: Float64,
    num: Int = 50,
    endpoint: Bool = True,
    dtype: Optional[DTypeDesc] = None,
    axis: Int = 0,
) raises -> NDArray:
    return linspace(Float64(start), stop, num, endpoint, dtype, axis)


def linspace(
    start: Float64,
    stop: Int,
    num: Int = 50,
    endpoint: Bool = True,
    dtype: Optional[DTypeDesc] = None,
    axis: Int = 0,
) raises -> NDArray:
    return linspace(start, Float64(stop), num, endpoint, dtype, axis)


def _flat_float_values(array: NDArray) raises -> List[Float64]:
    """Logical C-order values of ``array`` coerced to Python floats."""
    var casted = array.astype(DTypeDesc(DTypeCode.FLOAT64), "C", "unsafe", True)
    var result = List[Float64]()
    var raw = casted.to_flat_list()
    for i in range(len(raw)):
        result.append(_python_float_value(python_from_raw(raw[i])))
    return result^


def linspace(
    start: NDArray,
    stop: NDArray,
    num: Int = 50,
    endpoint: Bool = True,
    dtype: Optional[DTypeDesc] = None,
    axis: Int = 0,
) raises -> NDArray:
    """Array-valued ``linspace`` with NumPy's ``axis`` placement."""
    if num < 0:
        raise Error(
            String(
                "ValueError: Number of samples, ",
                num,
                ", must be non-negative.",
            )
        )

    var inputs = List[NDArray]()
    inputs.append(start)
    inputs.append(stop)
    var pair = broadcast_arrays(inputs)
    var start_b = pair[0]
    var stop_b = pair[1]
    var base_ndim = start_b.ndim()
    var out_ndim = base_ndim + 1
    var normalized = axis + out_ndim if axis < 0 else axis
    if normalized < 0 or normalized >= out_ndim:
        raise Error(
            String(
                "AxisError: destination: axis ",
                axis,
                " is out of bounds for array of dimension ",
                out_ndim,
            )
        )

    var target = _linspace_dtype(dtype)
    var base_shape = List[Int]()
    base_shape.append(num)
    for i in range(base_ndim):
        base_shape.append(start_b.shape(i))

    var base = NDArray(base_shape, target, ORDER_C)
    if num == 0:
        if normalized == 0:
            return base^
        return moveaxis(base, 0, normalized)

    var starts = _flat_float_values(start_b)
    var stops = _flat_float_values(stop_b)
    var count = len(starts)
    var div = num - 1 if endpoint else num

    # NumPy computes ``y = arange(num) * step`` and only then ``y += start``.
    # The intermediate product is observable (e.g. ``linspace(-1, 1, 7)`` has
    # an exact 0.0 at the midpoint), so keep the two passes separate.  A
    # float64 scratch buffer also prevents the compiler from contracting the
    # multiply-add into an FMA when the destination dtype is not float64.
    # Access ``work`` through its ArcPointer each time instead of hoisting a
    # raw pointer: ASAP destruction would otherwise free the scratch buffer as
    # soon as the pointer is formed (the Step 10 lifetime hazard).
    var work = NDArray(base_shape, DTypeDesc(DTypeCode.FLOAT64), ORDER_C)
    var work_itemsize = work.itemsize()
    for i in range(num):
        for j in range(count):
            var step = Float64(0.0)
            if num > 1:
                step = (stops[j] - starts[j]) / Float64(div)
            store_scalar_value(
                work._buffer[].ptr,
                (i * count + j) * work_itemsize,
                DTypeDesc(DTypeCode.FLOAT64),
                ScalarValue.from_float(Float64(i) * step),
            )

    var ptr = base._buffer[].ptr
    var itemsize = base.itemsize()
    # Base array is C order with shape (num, *input_shape); index maps directly
    # to the flattened input coordinate.
    for i in range(num):
        var last = endpoint and num > 1 and i == num - 1
        for j in range(count):
            var raw = load_scalar_value(
                work._buffer[].ptr,
                (i * count + j) * work_itemsize,
                DTypeDesc(DTypeCode.FLOAT64),
            )
            var value = _python_float_value(python_from_raw(raw)) + starts[j]
            if last:
                value = stops[j]
            var offset = (i * count + j) * itemsize
            store_scalar_value(
                ptr,
                offset,
                target,
                convert_fill(_cast_linspace_value(value, target), target),
            )
    keep_alive(work)
    keep_alive(base)

    if normalized == 0:
        return base^
    var moved = moveaxis(base, 0, normalized)
    # The final ``astype(dtype, copy=False)`` copies for any target other than
    # float64, and that copy keeps the source's K-order strides while owning
    # its data.  float64 keeps the OWNDATA=False moveaxis view.
    if target.code != DTypeCode.FLOAT64:
        return _keep_order_copy(moved)
    return moved^


def logspace(
    start: Float64,
    stop: Float64,
    num: Int = 50,
    endpoint: Bool = True,
    base: Float64 = 10.0,
    dtype: Optional[DTypeDesc] = None,
    axis: Int = 0,
) raises -> NDArray:
    """``base ** linspace(start, stop, ...)`` for scalar bounds."""
    var exponents = linspace(start, stop, num, endpoint, None, axis)
    var target = _linspace_dtype(dtype)
    var shape = List[Int]()
    for i in range(exponents.ndim()):
        shape.append(exponents.shape(i))
    var result = NDArray(shape, target, ORDER_C)
    var raw = exponents.to_flat_list()
    var ptr = result._buffer[].ptr
    for i in range(len(raw)):
        var exponent = _python_float_value(python_from_raw(raw[i]))
        store_scalar_value(
            ptr,
            i * result.itemsize(),
            target,
            convert_fill(
                ScalarValue.from_float(_libm_pow(base, exponent)), target
            ),
        )
    return result^


def logspace(
    start: Int,
    stop: Int,
    num: Int = 50,
    endpoint: Bool = True,
    base: Float64 = 10.0,
    dtype: Optional[DTypeDesc] = None,
    axis: Int = 0,
) raises -> NDArray:
    return logspace(
        Float64(start), Float64(stop), num, endpoint, base, dtype, axis
    )


def geomspace(
    start: Float64,
    stop: Float64,
    num: Int = 50,
    endpoint: Bool = True,
    dtype: Optional[DTypeDesc] = None,
    axis: Int = 0,
) raises -> NDArray:
    """Geometric progression between two non-zero scalar bounds.

    NumPy rotates negative bounds to positive, interpolates in log space and
    rotates back; mixed-sign bounds are therefore *not* rejected (the interior
    samples become ``nan``), matching NumPy 2.5.5.
    """
    if start == 0.0 or stop == 0.0:
        raise Error("ValueError: Geometric sequence cannot include zero")
    var out_sign = Float64(-1.0) if start < 0.0 else Float64(1.0)
    var positive_start = abs(start)
    var positive_stop = stop / out_sign
    var first = _libm_log10(positive_start)
    var last = _libm_log10(positive_stop)
    var exponents = linspace(first, last, num, endpoint, None, axis)
    var target = _linspace_dtype(dtype)
    var shape = List[Int]()
    for i in range(exponents.ndim()):
        shape.append(exponents.shape(i))
    var result = NDArray(shape, target, ORDER_C)
    var raw = exponents.to_flat_list()
    var ptr = result._buffer[].ptr
    var itemsize = result.itemsize()
    for i in range(len(raw)):
        var exponent = _python_float_value(python_from_raw(raw[i]))
        var value = _libm_pow(10.0, exponent) * out_sign
        if i == 0:
            value = positive_start * out_sign
        if endpoint and num > 1 and i == len(raw) - 1:
            value = positive_stop * out_sign
        store_scalar_value(
            ptr,
            i * itemsize,
            target,
            convert_fill(ScalarValue.from_float(value), target),
        )
    return result^


def geomspace(
    start: Int,
    stop: Int,
    num: Int = 50,
    endpoint: Bool = True,
    dtype: Optional[DTypeDesc] = None,
    axis: Int = 0,
) raises -> NDArray:
    return geomspace(Float64(start), Float64(stop), num, endpoint, dtype, axis)


# ---------------------------------------------------------------------------
# eye / identity
# ---------------------------------------------------------------------------


def eye(
    n: Int,
    m: Optional[Int] = None,
    k: Int = 0,
    dtype: Optional[DTypeDesc] = None,
    order: UInt8 = ORDER_C,
) raises -> NDArray:
    """Return a 2-D identity-like array with a shifted diagonal."""
    var cols = m.value() if m else n
    if n < 0 or cols < 0:
        raise Error("ValueError: negative dimensions are not allowed")
    var shape = List[Int]()
    shape.append(n)
    shape.append(cols)
    var target = dtype.value() if dtype else DTypeDesc(DTypeCode.FLOAT64)
    var result = NDArray(shape, target, order)
    if n == 0 or cols == 0:
        return result^
    result._buffer[].zero_fill()

    var one = convert_full(ScalarValue.from_int(1), target)
    var ptr = result._buffer[].ptr
    var stride0 = result.stride(0)
    var stride1 = result.stride(1)
    for row in range(n):
        var col = row + k
        if col < 0 or col >= cols:
            continue
        store_scalar_value(ptr, row * stride0 + col * stride1, target, one)
    return result^


def identity(n: Int, dtype: Optional[DTypeDesc] = None) raises -> NDArray:
    """Return the ``n x n`` identity matrix."""
    var size = Optional[Int](n)
    return eye(n, size, 0, dtype, ORDER_C)


# ---------------------------------------------------------------------------
# diag / tril / triu
# ---------------------------------------------------------------------------


def diag(array: NDArray, k: Int = 0) raises -> NDArray:
    """Extract a diagonal (2-D input) or build one (1-D input)."""
    var ndim = array.ndim()
    if ndim == 0 or ndim > 2:
        raise Error("ValueError: Input must be 1- or 2-d.")

    if ndim == 2:
        return _diagonal_view(array, k, 0, 1)

    var n = array.shape(0)
    var size = n + abs(k)
    var shape = List[Int]()
    shape.append(size)
    shape.append(size)
    var result = NDArray(shape, array.dtype(), ORDER_C)
    if size == 0 or n == 0:
        return result^
    result._buffer[].zero_fill()

    var src_ptr = array._buffer[].ptr
    var src_offset = array.offset()
    var src_stride = array.stride(0)
    var dst_ptr = result._buffer[].ptr
    var dst_stride0 = result.stride(0)
    var dst_stride1 = result.stride(1)
    var itemsize = result.itemsize()
    var row_start = -k if k < 0 else 0
    var col_start = k if k > 0 else 0
    for i in range(n):
        var src_at = src_offset + i * src_stride
        var dst_at = (row_start + i) * dst_stride0 + (
            col_start + i
        ) * dst_stride1
        for b in range(itemsize):
            dst_ptr.unsafe_store(dst_at + b, src_ptr.unsafe_load(src_at + b))
    keep_alive(array)
    keep_alive(result)
    return result^


def _tri_mask_tril(row: Int, col: Int, k: Int) -> Bool:
    return col - row <= k


def _tri_mask_triu(row: Int, col: Int, k: Int) -> Bool:
    return col - row >= k


def _tri(array: NDArray, k: Int, lower: Bool) raises -> NDArray:
    var ndim = array.ndim()
    if ndim == 0:
        raise Error(
            "TypeError: tri() missing 1 required positional argument: 'N'"
        )
    if ndim == 1:
        var n = array.shape(0)
        var shape = List[Int]()
        shape.append(n)
        shape.append(n)
        var result = NDArray(shape, array.dtype(), ORDER_C)
        if n == 0:
            return result^
        result._buffer[].zero_fill()
        var src = array.to_flat_list()
        var ptr = result._buffer[].ptr
        var itemsize = result.itemsize()
        for row in range(n):
            for col in range(n):
                var keep = _tri_mask_tril(
                    row, col, k
                ) if lower else _tri_mask_triu(row, col, k)
                if keep:
                    store_scalar_value(
                        ptr,
                        (row * n + col) * itemsize,
                        result.dtype(),
                        src[col],
                    )
        return result^

    var shape = List[Int]()
    for axis in range(ndim):
        shape.append(array.shape(axis))
    var result = NDArray(shape, array.dtype(), ORDER_C)
    if array.size() == 0:
        return result^
    result._buffer[].zero_fill()

    var rows = array.shape(ndim - 2)
    var cols = array.shape(ndim - 1)
    var board = rows * cols
    var outer = array.size() // board
    var src_ptr = array._buffer[].ptr
    var dst_ptr = result._buffer[].ptr
    var itemsize = array.itemsize()
    for block in range(outer):
        var dst_block = block * board * itemsize
        # Decode the outer coordinate from the C-order block index.
        var remaining = block
        var src_extra = array.offset()
        for axis in range(ndim - 2):
            var axis_index = 0
            if ndim - 2 - axis > 0:
                var divisor = 1
                for tail in range(axis + 1, ndim - 2):
                    divisor *= array.shape(tail)
                axis_index = remaining // divisor
                remaining = remaining % divisor
            src_extra += axis_index * array.stride(axis)
        var src_block = src_extra
        for row in range(rows):
            for col in range(cols):
                var keep = _tri_mask_tril(
                    row, col, k
                ) if lower else _tri_mask_triu(row, col, k)
                if not keep:
                    continue
                var src_at = (
                    src_block
                    + row * array.stride(ndim - 2)
                    + col * array.stride(ndim - 1)
                )
                var dst_at = dst_block + (row * cols + col) * itemsize
                for b in range(itemsize):
                    dst_ptr.unsafe_store(
                        dst_at + b, src_ptr.unsafe_load(src_at + b)
                    )
    keep_alive(array)
    keep_alive(result)
    return result^


def tril(array: NDArray, k: Int = 0) raises -> NDArray:
    """Lower triangle with NumPy's 1-D broadcasting behaviour."""
    return _tri(array, k, True)


def triu(array: NDArray, k: Int = 0) raises -> NDArray:
    """Upper triangle with NumPy's 1-D broadcasting behaviour."""
    return _tri(array, k, False)


# ---------------------------------------------------------------------------
# ones and *_like constructors
# ---------------------------------------------------------------------------


def ones(
    imm shape: List[Int],
    dtype: DTypeDesc = DTypeDesc(DTypeCode.FLOAT64),
    order: UInt8 = ORDER_C,
) raises -> NDArray:
    """Return an array filled with ones (NumPy ``np.ones``)."""
    return full(shape, 1, dtype, order)


def _like_layout(
    array: NDArray, dtype: DTypeDesc, order: UInt8
) raises -> NDArray:
    """Allocate an owning array with ``PyArray_NewLikeArray`` geometry."""
    var shape = List[Int]()
    var prototype = List[Int]()
    for axis in range(array.ndim()):
        shape.append(array.shape(axis))
        prototype.append(array.stride(axis))
    var strides = layout_strides(
        shape,
        Int(dtype.itemsize),
        order,
        prototype,
        array.flags_c(),
        array.flags_f(),
    )
    return _new_owned(shape, strides, dtype)


def empty_like(
    array: NDArray,
    dtype: Optional[DTypeDesc] = None,
    order: UInt8 = ORDER_K,
) raises -> NDArray:
    """Uninitialized array with the input's shape/dtype/layout."""
    var target = dtype.value() if dtype else array.dtype()
    return _like_layout(array, target, order)


def zeros_like(
    array: NDArray,
    dtype: Optional[DTypeDesc] = None,
    order: UInt8 = ORDER_K,
) raises -> NDArray:
    """Zero-filled array with the input's shape/dtype/layout."""
    var result = empty_like(array, dtype, order)
    result._buffer[].zero_fill()
    return result^


def ones_like(
    array: NDArray,
    dtype: Optional[DTypeDesc] = None,
    order: UInt8 = ORDER_K,
) raises -> NDArray:
    """One-filled array with the input's shape/dtype/layout."""
    var target = dtype.value() if dtype else array.dtype()
    return full_like(array, ScalarValue.from_int(1), target, order)


def full_like(
    array: NDArray,
    fill_value: ScalarValue,
    dtype: Optional[DTypeDesc] = None,
    order: UInt8 = ORDER_K,
) raises -> NDArray:
    """Filled array with the input's shape/dtype/layout."""
    var target = dtype.value() if dtype else array.dtype()
    var result = _like_layout(array, target, order)
    var converted = convert_full(fill_value, target)
    var ptr = result._buffer[].ptr
    var iterator = FlatIterator(result)
    while True:
        try:
            var offset = iterator.__next__()
            store_scalar_value(ptr, offset, target, converted)
        except StopIteration:
            break
    return result^


# ---------------------------------------------------------------------------
# Borrowed spans (Amendment A5)
# ---------------------------------------------------------------------------


def unsafe_from_span(
    ptr: Pointer[UInt8, MutUntrackedOrigin],
    nbytes: Int,
    shape: List[Int],
    strides: Optional[List[Int]] = None,
    dtype: DTypeDesc = DTypeDesc(DTypeCode.FLOAT64),
    writeable: Bool = True,
) raises -> NDArray:
    """Wrap caller-owned memory as a non-owning array.

    The full strided address range must lie inside ``[0, nbytes)``; the
    out-of-bounds diagnostics mirror ``as_strided``.
    """
    validate_shape(shape)
    var use_strides: List[Int]
    if strides:
        use_strides = strides.value().copy()
    else:
        use_strides = _contiguous_view_strides(shape, dtype, ORDER_C)
    if len(shape) != len(use_strides):
        raise Error("ValueError: mismatch in length of strides and shape")

    var meta = ArrayMeta.from_shape_strides(shape, use_strides, dtype)
    var bounds = meta.byte_bounds(0, Int(dtype.itemsize))
    if bounds[0] < 0:
        raise Error(
            String(
                (
                    "ValueError: Given shape and strides would access memory"
                    " out of bounds. View starts "
                ),
                0 - bounds[0],
                " bytes before lowest address",
            )
        )
    if bounds[1] > nbytes:
        raise Error(
            String(
                (
                    "ValueError: Given shape and strides would access memory"
                    " out of bounds. View ends "
                ),
                bounds[1] - nbytes,
                " bytes after highest address",
            )
        )

    var buffer = Buffer.unsafe_from_span(ptr, nbytes)
    var flags = ALIGNED if buffer.is_aligned(Int(dtype.alignment)) else UInt8(0)
    if writeable:
        flags = flags | WRITEABLE
    var result = NDArray.unsafe_from_parts(ArcPointer(buffer^), meta^, 0, flags)
    return result^
