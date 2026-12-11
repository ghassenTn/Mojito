"""Shape operations for mojito (Step 10).

This module implements NumPy 2.5.5's shape-manipulation surface on top of
``NDArray``:

* ``reshape`` / ``ravel`` / ``flatten`` with ``C``/``F``/``A``/``K`` order
  handling, ``-1`` inference and NumPy's zero-copy-view versus copy rules;
* ``broadcast_to`` / ``broadcast_arrays`` and the ``as_strided`` escape hatch;
* ``concatenate``, ``stack`` and the ``vstack``/``hstack``/``dstack``/
  ``column_stack`` wrappers, including ``out=``/``dtype=``/``casting=``;
* ``atleast_1d``/``2d``/``3d``, ``moveaxis``, ``rollaxis``, ``diagonal``,
  ``repeat`` and ``tile``.

All shared-buffer results are created through ``NDArray._new_view`` so they
carry ``OWNDATA=False`` and a recomputed ``ALIGNED`` bit.  Results that NumPy
materializes as fresh owning arrays carry ``OWNDATA=True`` and
``WRITEABLE=True``.  ``as_strided`` additionally validates its byte range
against the underlying buffer, a deliberate safety improvement over NumPy's
default unchecked behaviour.
"""

from std.collections import List
from std.memory import ArcPointer, Pointer

from mojito.array import (
    ALIGNED,
    NDArray,
    OWNDATA,
    WRITEABLE,
    _contiguous_view_strides,
    _flags_preserving_copy,
    _raise_invalid_cast,
    buffers_overlap,
)
from mojito.casting import copy_pair
from mojito.dtype import (
    CastingRule,
    DTypeCode,
    DTypeDesc,
    can_cast,
    result_type,
)
from mojito.indexing import IndexPlan, normalize_axis, normalize_swap_axis
from mojito.iteration import (
    array_shape,
    array_strides,
    shape_text,
    try_broadcast_shapes,
)
from mojito.memory import Buffer, keep_alive
from mojito.meta import (
    ArrayMeta,
    ORDER_C,
    ORDER_F,
    SBO_NDIM,
    order_name,
    shape_size,
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _copy_shape(array: NDArray) -> List[Int]:
    """Return ``array.shape`` as a fresh ``List[Int]``."""
    return array_shape(array)


def _copy_strides(array: NDArray) -> List[Int]:
    """Return ``array.strides`` as a fresh ``List[Int]``."""
    return array_strides(array)


def _same_shape(imm a: List[Int], imm b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for axis in range(len(a)):
        if a[axis] != b[axis]:
            return False
    return True


def _view(
    array: NDArray,
    imm shape: List[Int],
    imm strides: List[Int],
    offset: Int,
    writeable: Bool,
) raises -> NDArray:
    """Build an O(1) shared-buffer view with explicit geometry."""
    var plan = IndexPlan(offset)
    plan.shape = shape.copy()
    plan.strides = strides.copy()
    return array._new_view(plan, writeable)


def _new_owned(
    imm shape: List[Int],
    imm strides: List[Int],
    dtype: DTypeDesc,
) raises -> NDArray:
    """Allocate an owning array with explicit shape and byte strides."""
    var meta = ArrayMeta.from_shape_strides(shape, strides, dtype)
    var buffer = Buffer(unsafe_nbytes=shape_size(shape) * Int(dtype.itemsize))
    return NDArray(
        buffer=ArcPointer(buffer^),
        meta=meta^,
        offset=0,
        flags=WRITEABLE | OWNDATA | ALIGNED,
    )


def _c_element_strides(imm shape: List[Int]) -> List[Int]:
    """C-order strides measured in elements (innermost is 1)."""
    var result = List[Int](length=len(shape), fill=0)
    var step = 1
    for axis in range(len(shape) - 1, -1, -1):
        result[axis] = step
        step *= shape[axis]
    return result^


def _copy_bytes(
    src_ptr: Pointer[UInt8, MutUntrackedOrigin],
    src_offset: Int,
    dst_ptr: Pointer[UInt8, MutUntrackedOrigin],
    dst_offset: Int,
    itemsize: Int,
):
    """Copy one element's raw bytes (same-dtype movement)."""
    for b in range(itemsize):
        dst_ptr.unsafe_store(
            dst_offset + b, src_ptr.unsafe_load(src_offset + b)
        )


def _sorted_stride_perm(array: NDArray) -> List[Int]:
    """Stable stride permutation sorted by descending absolute stride.

    Mirrors NumPy's ``PyArray_CreateSortedStridePerm``: ties are broken by
    original axis order, because C order is the default in ambiguous cases.
    """
    var ndim = array.ndim()
    var perm = List[Int](length=ndim, fill=0)
    var keys = List[Int](length=ndim, fill=0)
    for axis in range(ndim):
        perm[axis] = axis
        keys[axis] = abs(array.stride(axis))
    # Stable insertion sort: largest absolute stride first, ties keep axis
    # order (insert only when strictly greater).
    for i in range(1, ndim):
        var key = keys[i]
        var value = perm[i]
        var j = i - 1
        while j >= 0 and keys[j] < key:
            keys[j + 1] = keys[j]
            perm[j + 1] = perm[j]
            j -= 1
        keys[j + 1] = key
        perm[j + 1] = value
    return perm^


def _validate_shape_name(name: String) raises -> String:
    """Validate an order string and return it uppercased.

    NumPy reports the original spelling in the error message, so the caller
    passes the raw text through here before dispatch.
    """
    if (
        name == "C"
        or name == "c"
        or name == "F"
        or name == "f"
        or name == "A"
        or name == "a"
        or name == "K"
        or name == "k"
    ):
        return String(name.upper())
    raise Error(
        String(
            "ValueError: order must be one of 'C', 'F', 'A', or 'K' (got '",
            name,
            "')",
        )
    )


def _reshape_shape_text(imm shape: List[Int]) -> String:
    """NumPy's ``convert_shape_to_string`` for reshape size mismatches.

    Leading negative dimensions are dropped ("newaxis"), later negatives are
    printed as ``newaxis``, and an all-negative shape prints as ``()``.
    """
    var start = 0
    while start < len(shape) and shape[start] < 0:
        start += 1
    if start == len(shape):
        return String("()")

    var text = String(shape[start])
    for axis in range(start + 1, len(shape)):
        if shape[axis] < 0:
            text += String(",newaxis")
        else:
            text += String(",", shape[axis])
    if len(shape) - start == 1:
        return String("(", text, ",)")
    return String("(", text, ")")


def _fix_unknown_dimension(
    imm newshape: List[Int], old_size: Int
) raises -> List[Int]:
    """NumPy's ``_fix_unknown_dimension``: infer at most one negative dim."""
    var shape = newshape.copy()
    var unknown = -1
    var known = 1
    for axis in range(len(shape)):
        if shape[axis] < 0:
            if unknown == -1:
                unknown = axis
            else:
                raise Error(
                    "ValueError: can only specify one unknown dimension"
                )
        else:
            known *= shape[axis]

    if unknown >= 0:
        if known == 0 or old_size % known != 0:
            raise Error(
                String(
                    "ValueError: cannot reshape array of size ",
                    old_size,
                    " into shape ",
                    _reshape_shape_text(newshape),
                )
            )
        shape[unknown] = old_size // known
    elif old_size != known:
        raise Error(
            String(
                "ValueError: cannot reshape array of size ",
                old_size,
                " into shape ",
                _reshape_shape_text(newshape),
            )
        )
    return shape^


def _attempt_nocopy_reshape(
    imm old_shape: List[Int],
    imm old_strides: List[Int],
    imm new_shape: List[Int],
    itemsize: Int,
    fortran: Bool,
) -> Tuple[Bool, List[Int]]:
    """Port of NumPy 2.5.5 ``_attempt_nocopy_reshape`` for C or F order."""
    var old_dims = List[Int]()
    var old_stride_list = List[Int]()
    for axis in range(len(old_shape)):
        if old_shape[axis] != 1:
            old_dims.append(old_shape[axis])
            old_stride_list.append(old_strides[axis])

    var new_strides = List[Int](length=len(new_shape), fill=0)
    var oi = 0
    var oj = 1
    var ni = 0
    var nj = 1

    while ni < len(new_shape) and oi < len(old_dims):
        var np = new_shape[ni]
        var op = old_dims[oi]

        while np != op:
            if np < op:
                if nj >= len(new_shape):
                    return (False, List[Int]())
                np *= new_shape[nj]
                nj += 1
            else:
                if oj >= len(old_dims):
                    return (False, List[Int]())
                op *= old_dims[oj]
                oj += 1

        for ok in range(oi, oj - 1):
            if fortran:
                if old_stride_list[ok + 1] != (
                    old_dims[ok] * old_stride_list[ok]
                ):
                    return (False, List[Int]())
            else:
                if old_stride_list[ok] != (
                    old_dims[ok + 1] * old_stride_list[ok + 1]
                ):
                    return (False, List[Int]())

        if fortran:
            new_strides[ni] = old_stride_list[oi]
            for nk in range(ni + 1, nj):
                new_strides[nk] = new_strides[nk - 1] * new_shape[nk - 1]
        else:
            new_strides[nj - 1] = old_stride_list[oj - 1]
            var nk = nj - 1
            while nk > ni:
                new_strides[nk - 1] = new_strides[nk] * new_shape[nk]
                nk -= 1

        ni = nj
        nj += 1
        oi = oj
        oj += 1

    var last_stride = itemsize
    if ni >= 1:
        last_stride = new_strides[ni - 1]
    if fortran and ni >= 1:
        last_stride *= new_shape[ni - 1]
    for nk in range(ni, len(new_shape)):
        new_strides[nk] = last_stride

    return (True, new_strides^)


# ---------------------------------------------------------------------------
# reshape
# ---------------------------------------------------------------------------


def reshape(
    array: NDArray, imm newshape: List[Int], order: String = "C"
) raises -> NDArray:
    """Return ``array`` with a new shape (NumPy ``reshape``).

    ``order`` accepts ``C``/``F``/``A`` (case-insensitive).  ``K`` is
    rejected with NumPy's reshape-specific message.  At most one negative
    dimension is allowed and is inferred from the array size.
    """
    var token = _validate_shape_name(order)
    if token == "K":
        raise Error("ValueError: order 'K' is not permitted for reshaping")

    # NumPy resolves ANYORDER before the quick same-shape check.
    var fortran = token == "F"
    if token == "A":
        fortran = array.flags_f() and not array.flags_c()

    # SBO zero-alloc fast path: when newshape fits inline (<= SBO_NDIM),
    # contains no negative dimension, and either matches shape identically or
    # reshapes an already-contiguous array in the requested order.
    var new_ndim = len(newshape)
    if new_ndim <= SBO_NDIM:
        var same_shape = new_ndim == array.ndim()
        var has_neg = False
        var prod = 1
        for axis in range(new_ndim):
            var d = newshape[axis]
            if d < 0:
                has_neg = True
                same_shape = False
                break
            if same_shape and d != array.shape(axis):
                same_shape = False
            prod *= d
        if same_shape:
            return array._new_view_meta(
                array._meta.copy(), array.offset(), array.flags_writeable()
            )
        if (
            not has_neg
            and prod == array.size()
            and (
                (not fortran and array.flags_c())
                or (fortran and array.flags_f())
            )
        ):
            var meta = ArrayMeta(new_ndim, array.dtype())
            var step = array.itemsize()
            if fortran:
                for axis in range(new_ndim):
                    var d = newshape[axis]
                    meta.set_shape_at(axis, d)
                    meta.set_stride_at(axis, step)
                    if d != 0:
                        step *= d
            else:
                for axis in range(new_ndim - 1, -1, -1):
                    var d = newshape[axis]
                    meta.set_shape_at(axis, d)
                    meta.set_stride_at(axis, step)
                    if d != 0:
                        step *= d
            return array._new_view_meta(
                meta^, array.offset(), array.flags_writeable()
            )

    var old_shape = _copy_shape(array)
    var old_strides = _copy_strides(array)

    # Quick path: identical rank and dimensions return a view with the
    # source geometry, regardless of the requested order.
    if _same_shape(newshape, old_shape):
        return _view(
            array,
            old_shape,
            old_strides,
            array.offset(),
            array.flags_writeable(),
        )

    var shape = _fix_unknown_dimension(newshape, array.size())

    var strides: List[Int]
    if (not fortran and not array.flags_c()) or (
        fortran and not array.flags_f()
    ):
        var attempt = _attempt_nocopy_reshape(
            old_shape, old_strides, shape, array.itemsize(), fortran
        )
        if attempt[0]:
            strides = attempt[1].copy()
            return _view(
                array,
                shape,
                strides,
                array.offset(),
                array.flags_writeable(),
            )
        # NumPy copies, then returns a view of that fresh owning copy.
        var copied = array.deep_copy(ORDER_F if fortran else ORDER_C)
        var order_token = ORDER_F if fortran else ORDER_C
        var contiguous = _contiguous_view_strides(
            shape, array.dtype(), order_token
        )
        return _view(copied, shape, contiguous, 0, True)

    var contiguous = _contiguous_view_strides(
        shape, array.dtype(), ORDER_F if fortran else ORDER_C
    )
    return _view(
        array, shape, contiguous, array.offset(), array.flags_writeable()
    )


# ---------------------------------------------------------------------------
# ravel / flatten
# ---------------------------------------------------------------------------


def _flatten_order_name(order: String) raises -> String:
    """Validate a ravel/flatten order; ``A`` resolves like NumPy."""
    var token = _validate_shape_name(order)
    return token^


def _flatten_copy(array: NDArray, order: String) raises -> NDArray:
    """Fresh 1-D owning copy in C, F or K traversal order."""
    var size = array.size()
    var result = NDArray(List[Int](length=1, fill=size), array.dtype(), ORDER_C)
    if size == 0:
        return result^

    # Build the axes from fastest-varying to slowest-varying.
    var fast = List[Int]()
    if order == "C":
        for axis in range(array.ndim() - 1, -1, -1):
            fast.append(axis)
    elif order == "F":
        for axis in range(array.ndim()):
            fast.append(axis)
    else:
        var perm = _sorted_stride_perm(array)
        for i in range(len(perm) - 1, -1, -1):
            fast.append(perm[i])

    var index = List[Int](length=array.ndim(), fill=0)
    var src_ptr = array._buffer[].ptr
    var dst_ptr = result._buffer[].ptr
    var itemsize = array.itemsize()
    var dst_off = 0
    for _ in range(size):
        var src_off = array.offset()
        for axis in range(array.ndim()):
            src_off += index[axis] * array.stride(axis)
        _copy_bytes(src_ptr, src_off, dst_ptr, dst_off, itemsize)
        dst_off += itemsize

        # Odometer advance in fastest-to-slowest order.
        for position in range(len(fast)):
            var axis = fast[position]
            index[axis] += 1
            if index[axis] < array.shape(axis):
                break
            index[axis] = 0
    return result^


def ravel(array: NDArray, order: String = "C") raises -> NDArray:
    """Return a 1-D array, as a view when the layout permits (``ravel``)."""
    var token = _flatten_order_name(order)
    if token == "A":
        token = "F" if array.flags_f() and not array.flags_c() else "C"

    if token == "K":
        if array.flags_c():
            token = "C"
        elif array.flags_f():
            token = "F"

    if token == "C" and array.flags_c():
        return reshape(array, List[Int](length=1, fill=-1), "C")
    if token == "F" and array.flags_f():
        return reshape(array, List[Int](length=1, fill=-1), "F")

    if token == "K":
        var perm = _sorted_stride_perm(array)
        var stride = array.itemsize()
        var axis = len(perm) - 1
        while axis >= 0:
            var source_axis = perm[axis]
            if array.shape(source_axis) != 1:
                if array.stride(source_axis) != stride:
                    break
                stride *= array.shape(source_axis)
            axis -= 1
        if axis < 0:
            var shape = List[Int](length=1, fill=array.size())
            var strides = List[Int](length=1, fill=array.itemsize())
            return _view(
                array, shape, strides, array.offset(), array.flags_writeable()
            )
        return _flatten_copy(array, "K")

    return _flatten_copy(array, token)


def flatten(array: NDArray, order: String = "C") raises -> NDArray:
    """Return a fresh 1-D owning copy (NumPy ``ndarray.flatten``)."""
    var token = _flatten_order_name(order)
    if token == "A":
        token = "F" if array.flags_f() and not array.flags_c() else "C"
    return _flatten_copy(array, token)


# ---------------------------------------------------------------------------
# atleast_* helpers
# ---------------------------------------------------------------------------


def _atleast_1d_one(imm array: NDArray) raises -> NDArray:
    if array.ndim() == 0:
        return reshape(array, List[Int](length=1, fill=1), "C")
    return _flags_preserving_copy(array)


def _atleast_2d_one(imm array: NDArray) raises -> NDArray:
    if array.ndim() == 0:
        return reshape(array, List[Int](length=2, fill=1), "C")
    if array.ndim() == 1:
        var shape = List[Int]()
        shape.append(1)
        shape.append(array.shape(0))
        var strides = List[Int]()
        strides.append(0)
        strides.append(array.stride(0))
        return _view(
            array, shape, strides, array.offset(), array.flags_writeable()
        )
    return _flags_preserving_copy(array)


def _atleast_3d_one(imm array: NDArray) raises -> NDArray:
    if array.ndim() == 0:
        return reshape(array, List[Int](length=3, fill=1), "C")
    if array.ndim() == 1:
        var shape = List[Int]()
        shape.append(1)
        shape.append(array.shape(0))
        shape.append(1)
        var strides = List[Int]()
        strides.append(0)
        strides.append(array.stride(0))
        strides.append(0)
        return _view(
            array, shape, strides, array.offset(), array.flags_writeable()
        )
    if array.ndim() == 2:
        var shape = _copy_shape(array)
        shape.append(1)
        var strides = _copy_strides(array)
        strides.append(0)
        return _view(
            array, shape, strides, array.offset(), array.flags_writeable()
        )
    return _flags_preserving_copy(array)


def atleast_1d(imm array: NDArray) raises -> NDArray:
    """View ``array`` with at least one dimension (NumPy ``atleast_1d``)."""
    return _atleast_1d_one(array)


def atleast_2d(imm array: NDArray) raises -> NDArray:
    """View ``array`` with at least two dimensions (NumPy ``atleast_2d``)."""
    return _atleast_2d_one(array)


def atleast_3d(imm array: NDArray) raises -> NDArray:
    """View ``array`` with at least three dimensions (NumPy ``atleast_3d``)."""
    return _atleast_3d_one(array)


# ---------------------------------------------------------------------------
# broadcast_to / broadcast_arrays / as_strided
# ---------------------------------------------------------------------------


def _broadcast_strides(
    imm array: NDArray, imm shape: List[Int]
) raises -> List[Int]:
    """Compute broadcast byte strides with NumPy's exact validation."""
    if len(shape) == 0 and array.ndim() != 0:
        raise Error(
            "ValueError: cannot broadcast a non-scalar to a scalar array"
        )
    for axis in range(len(shape)):
        if shape[axis] < 0:
            raise Error(
                "ValueError: all elements of broadcast shape must be "
                "non-negative"
            )
    if array.ndim() > len(shape):
        raise Error(
            "ValueError: input operand has more dimensions than allowed by "
            "the axis remapping"
        )

    var shift = len(shape) - array.ndim()
    var strides = List[Int](length=len(shape), fill=0)
    for axis in range(len(shape)):
        var source_axis = axis - shift
        if source_axis < 0:
            strides[axis] = 0
            continue
        var source_dim = array.shape(source_axis)
        if source_dim == 1:
            strides[axis] = 0
        elif source_dim != shape[axis]:
            raise Error(
                String(
                    (
                        "ValueError: operands could not be broadcast together "
                        "with remapped shapes [original->remapped]: "
                    ),
                    shape_text(_copy_shape(array)),
                    "  and requested shape ",
                    shape_text(shape),
                )
            )
        else:
            strides[axis] = array.stride(source_axis)
    return strides^


def broadcast_to(array: NDArray, imm shape: List[Int]) raises -> NDArray:
    """Return a read-only zero-copy broadcast view (NumPy ``broadcast_to``)."""
    var strides = _broadcast_strides(array, shape)
    return _view(array, shape, strides, array.offset(), False)


def _python_shape_text(imm shape: List[Int]) -> String:
    """Python tuple repr used by ``np.broadcast``'s mismatch message."""
    var text = String("(")
    for axis in range(len(shape)):
        if axis > 0:
            text += String(", ")
        text += String(shape[axis])
    if len(shape) == 1:
        text += String(",")
    text += String(")")
    return text^


def _broadcast_shape_of(imm arrays: List[NDArray]) raises -> List[Int]:
    """Incremental ``np.broadcast`` shape with NumPy's mismatch message.

    The message names the argument that established the first conflicting
    dimension and the argument that conflicts with it.
    """
    var result = _copy_shape(arrays[0])
    var owners = List[Int](length=len(result), fill=0)
    for i in range(1, len(arrays)):
        var other = _copy_shape(arrays[i])
        var ndim = max(len(result), len(other))
        while len(result) < ndim:
            result.insert(0, 1)
            owners.insert(0, -1)
        var shift = ndim - len(other)
        for axis in range(ndim):
            var source_axis = axis - shift
            var value = 1
            if source_axis >= 0:
                value = other[source_axis]
            var current = result[axis]
            if value == 1:
                continue
            if current == 1:
                result[axis] = value
                owners[axis] = i
            elif current != value:
                var owner = owners[axis]
                if owner < 0:
                    owner = 0
                raise Error(
                    String(
                        (
                            "ValueError: shape mismatch: objects cannot be "
                            "broadcast to a single shape.  Mismatch is between "
                            "arg "
                        ),
                        owner,
                        " with shape ",
                        _python_shape_text(_copy_shape(arrays[owner])),
                        " and arg ",
                        i,
                        " with shape ",
                        _python_shape_text(other),
                        ".",
                    )
                )
    return result^


def broadcast_arrays(imm arrays: List[NDArray]) raises -> List[NDArray]:
    """Broadcast several arrays against each other (``broadcast_arrays``).

    Matching arrays are returned unchanged (flags preserved); promoted arrays
    are writeable views whose stretched axes have stride zero.
    """
    var result = List[NDArray]()
    if len(arrays) == 0:
        return result^
    var shape = _broadcast_shape_of(arrays)
    for i in range(len(arrays)):
        ref array = arrays[i]
        if _same_shape(_copy_shape(array), shape):
            result.append(_flags_preserving_copy(array))
        else:
            var strides = _broadcast_strides(array, shape)
            result.append(
                _view(
                    array,
                    shape,
                    strides,
                    array.offset(),
                    array.flags_writeable(),
                )
            )
    return result^


def as_strided(
    array: NDArray,
    shape: Optional[List[Int]] = None,
    strides: Optional[List[Int]] = None,
    writeable: Bool = True,
) raises -> NDArray:
    """Create a view with explicit shape and strides (``as_strided``).

    Unlike NumPy's default unchecked behaviour, the requested geometry must
    fit inside the underlying byte buffer; out-of-bounds requests raise a
    clean ``ValueError``.
    """
    var new_shape = _copy_shape(array)
    if shape:
        new_shape = shape.value().copy()
    var new_strides = _copy_strides(array)
    if strides:
        new_strides = strides.value().copy()
    if len(new_shape) != len(new_strides):
        raise Error("ValueError: mismatch in length of strides and shape")

    var meta = ArrayMeta.from_shape_strides(
        new_shape, new_strides, array.dtype()
    )
    var bounds = meta.byte_bounds(array.offset(), array.itemsize())
    var buffer_nbytes = array._buffer[].nbytes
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
    if bounds[1] > buffer_nbytes:
        raise Error(
            String(
                (
                    "ValueError: Given shape and strides would access memory"
                    " out of bounds. View ends "
                ),
                bounds[1] - buffer_nbytes,
                " bytes after highest address",
            )
        )

    return _view(
        array,
        new_shape,
        new_strides,
        array.offset(),
        array.flags_writeable() and writeable,
    )


# ---------------------------------------------------------------------------
# concatenate
# ---------------------------------------------------------------------------

comptime _CONCAT_CASTING_NAMES = ("no", "equiv", "safe", "same_kind", "unsafe")


def _concatenate_casting(name: String) raises -> CastingRule:
    """Parse NumPy's concatenate ``casting=`` with its exact message."""
    comptime for i in range(5):
        if String(_CONCAT_CASTING_NAMES[i]) == name:
            return CastingRule(UInt8(i))
    raise Error(
        String(
            (
                "ValueError: casting must be one of 'no', 'equiv', 'safe', "
                "'same_kind', 'unsafe' (got '"
            ),
            name,
            "')",
        )
    )


def _concatenation_dtype(
    imm arrays: List[NDArray], dtype: Optional[DTypeDesc]
) -> DTypeDesc:
    if dtype:
        return dtype.value()
    var code = arrays[0].dtype().code
    for i in range(1, len(arrays)):
        code = result_type(code, arrays[i].dtype().code)
    return DTypeDesc(code)


def _multi_sorted_stride_perm(
    imm arrays: List[NDArray], ndim: Int
) -> List[Int]:
    """Port of NumPy's ``PyArray_CreateMultiSortedStridePerm``."""
    var perm = List[Int](length=ndim, fill=0)
    for axis in range(ndim):
        perm[axis] = axis

    for i0 in range(1, ndim):
        var ipos = i0
        var ax_j0 = perm[i0]
        for i1 in range(i0 - 1, -1, -1):
            var ambiguous = True
            var should_swap = False
            var ax_j1 = perm[i1]
            for iarrays in range(len(arrays)):
                var arr = arrays[iarrays]
                if arr.shape(ax_j0) != 1 and arr.shape(ax_j1) != 1:
                    if abs(arr.stride(ax_j0)) <= abs(arr.stride(ax_j1)):
                        should_swap = False
                    elif ambiguous:
                        should_swap = True
                    ambiguous = False
            if not ambiguous:
                if should_swap:
                    ipos = i1
                else:
                    break
        if ipos != i0:
            var value = perm[i0]
            var i1 = i0
            while i1 > ipos:
                perm[i1] = perm[i1 - 1]
                i1 -= 1
            perm[ipos] = value
    return perm^


def _concatenate_result_strides(
    imm arrays: List[NDArray], imm shape: List[Int], itemsize: Int
) -> List[Int]:
    var ndim = len(shape)
    var strides = List[Int](length=ndim, fill=0)
    if shape_size(shape) == 0:
        return strides^
    var perm = _multi_sorted_stride_perm(arrays, ndim)
    var step = itemsize
    for idim in range(ndim - 1, -1, -1):
        var iperm = perm[idim]
        strides[iperm] = step
        step *= shape[iperm]
    return strides^


def _copy_window(
    result: NDArray,
    src: NDArray,
    dst_offset: Int,
    imm window_shape: List[Int],
    imm window_strides: List[Int],
    rule: CastingRule,
) raises:
    """Cast-copy ``src`` into one shaped window of ``result``."""
    if not can_cast(src.dtype().code, result.dtype().code, rule):
        _raise_invalid_cast(src, result.dtype(), rule, src.ndim() == 0)
    if src.size() == 0:
        return
    var src_strides = _copy_strides(src)

    var dst_meta = ArrayMeta.from_shape_strides(
        window_shape, window_strides, result.dtype()
    )
    copy_pair(
        src.dtype().code,
        result.dtype().code,
        src._buffer[].ptr,
        src.offset(),
        src_strides,
        result._buffer[].ptr,
        dst_offset,
        dst_meta,
        src.dtype() == result.dtype(),
    )
    keep_alive(src)
    keep_alive(result)


def _concatenate_overlaps(
    imm arrays: List[NDArray], candidate: NDArray
) -> Bool:
    """True when any input overlaps ``candidate`` (Amendment A1)."""
    for i in range(len(arrays)):
        if buffers_overlap(arrays[i], candidate):
            return True
    return False


def _concatenate_flat(
    imm arrays: List[NDArray],
    imm out: Optional[NDArray],
    dtype: Optional[DTypeDesc],
    rule: CastingRule,
) raises -> NDArray:
    var total = 0
    for i in range(len(arrays)):
        total += arrays[i].size()

    var result: NDArray
    var target: NDArray
    var staged = False
    if out:
        ref candidate = out.value()
        if candidate.ndim() != 1:
            raise Error("ValueError: Output array must be 1D")
        if candidate.size() != total:
            raise Error("ValueError: Output array is the wrong size")
        candidate._require_writeable()
        result = _flags_preserving_copy(candidate)
        if _concatenate_overlaps(arrays, candidate):
            target = NDArray(
                List[Int](length=1, fill=total),
                candidate.dtype(),
                ORDER_C,
            )
            staged = True
        else:
            target = result
    else:
        var result_dtype = _concatenation_dtype(arrays, dtype)
        result = NDArray(List[Int](length=1, fill=total), result_dtype, ORDER_C)
        target = result

    var running = 0
    var stride0 = target.stride(0) if target.ndim() == 1 else 0
    for i in range(len(arrays)):
        var src = arrays[i]
        var window_shape = _copy_shape(src)
        var element_strides = _c_element_strides(window_shape)
        var window_strides = List[Int](length=len(window_shape), fill=0)
        for axis in range(len(window_shape)):
            window_strides[axis] = element_strides[axis] * stride0
        _copy_window(
            target,
            src,
            target.offset() + running,
            window_shape,
            window_strides,
            rule,
        )
        running += src.size() * stride0

    if staged:
        var out_shape = List[Int](length=1, fill=total)
        var out_strides = _copy_strides(result)
        _copy_window(
            result,
            target,
            result.offset(),
            out_shape,
            out_strides,
            rule,
        )
    return result^


def _concatenate_axis(
    imm arrays: List[NDArray],
    axis: Int,
    imm out: Optional[NDArray],
    dtype: Optional[DTypeDesc],
    rule: CastingRule,
) raises -> NDArray:
    var ndim = arrays[0].ndim()
    if ndim == 0:
        raise Error(
            "ValueError: zero-dimensional arrays cannot be concatenated"
        )
    var ax = normalize_axis(axis, ndim)

    var shape = _copy_shape(arrays[0])
    for i in range(1, len(arrays)):
        if arrays[i].ndim() != ndim:
            raise Error(
                String(
                    (
                        "ValueError: all the input arrays must have same number"
                        " of dimensions, but the array at index 0 has "
                    ),
                    ndim,
                    " dimension(s) and the array at index ",
                    i,
                    " has ",
                    arrays[i].ndim(),
                    " dimension(s)",
                )
            )
        for idim in range(ndim):
            var src_dim = arrays[i].shape(idim)
            if idim == ax:
                shape[idim] += src_dim
            elif shape[idim] != src_dim:
                raise Error(
                    String(
                        (
                            "ValueError: all the input array dimensions except"
                            " for the concatenation axis must match exactly,"
                            " but along dimension "
                        ),
                        idim,
                        ", the array at index 0 has size ",
                        shape[idim],
                        " and the array at index ",
                        i,
                        " has size ",
                        src_dim,
                    )
                )

    var result: NDArray
    var target: NDArray
    var staged = False
    if out:
        ref candidate = out.value()
        if candidate.ndim() != ndim:
            raise Error("ValueError: Output array has wrong dimensionality")
        if not _same_shape(_copy_shape(candidate), shape):
            raise Error("ValueError: Output array is the wrong shape")
        candidate._require_writeable()
        result = _flags_preserving_copy(candidate)
        if _concatenate_overlaps(arrays, candidate):
            target = _new_owned(shape, _copy_strides(result), result.dtype())
            staged = True
        else:
            target = result
    else:
        var result_dtype = _concatenation_dtype(arrays, dtype)
        var strides = _concatenate_result_strides(
            arrays, shape, Int(result_dtype.itemsize)
        )
        result = _new_owned(shape, strides, result_dtype)
        target = result

    var running = 0
    var result_strides = _copy_strides(target)
    for i in range(len(arrays)):
        var src = arrays[i]
        _copy_window(
            target,
            src,
            target.offset() + running,
            _copy_shape(src),
            result_strides,
            rule,
        )
        running += src.shape(ax) * target.stride(ax)

    if staged:
        _copy_window(
            result,
            target,
            result.offset(),
            shape,
            _copy_strides(result),
            rule,
        )
    return result^


def concatenate(
    imm arrays: List[NDArray],
    axis: Optional[Int] = 0,
    imm out: Optional[NDArray] = None,
    dtype: Optional[DTypeDesc] = None,
    casting: String = "same_kind",
) raises -> NDArray:
    """Join arrays along an existing axis (NumPy ``concatenate``)."""
    var rule = _concatenate_casting(casting)
    if dtype and out:
        raise Error(
            "TypeError: concatenate() only takes `out` or `dtype` as an "
            "argument, but both were provided."
        )
    if len(arrays) == 0:
        raise Error("ValueError: need at least one array to concatenate")
    if not axis:
        return _concatenate_flat(arrays, out, dtype, rule)
    return _concatenate_axis(arrays, axis.value(), out, dtype, rule)


# ---------------------------------------------------------------------------
# stack and friends
# ---------------------------------------------------------------------------


def _insert_axis_view(array: NDArray, axis: Int) raises -> NDArray:
    """New extent-1 axis with stride 0 (NumPy ``a[..., None, ...]``)."""
    var shape = _copy_shape(array)
    var strides = _copy_strides(array)
    shape.insert(axis, 1)
    strides.insert(axis, 0)
    return _view(array, shape, strides, array.offset(), array.flags_writeable())


def stack(
    imm arrays: List[NDArray],
    axis: Int = 0,
    imm out: Optional[NDArray] = None,
    dtype: Optional[DTypeDesc] = None,
    casting: String = "same_kind",
) raises -> NDArray:
    """Join arrays along a new axis (NumPy ``stack``)."""
    if len(arrays) == 0:
        raise Error("ValueError: need at least one array to stack")
    var shape = _copy_shape(arrays[0])
    for i in range(1, len(arrays)):
        if not _same_shape(shape, _copy_shape(arrays[i])):
            raise Error("ValueError: all input arrays must have the same shape")
    var result_ndim = arrays[0].ndim() + 1
    var ax = normalize_axis(axis, result_ndim)
    var expanded = List[NDArray]()
    for i in range(len(arrays)):
        expanded.append(_insert_axis_view(arrays[i], ax))
    return concatenate(expanded, ax, out, dtype, casting)


def _atleast_2d_all(imm arrays: List[NDArray]) raises -> List[NDArray]:
    var result = List[NDArray]()
    for i in range(len(arrays)):
        result.append(_atleast_2d_one(arrays[i]))
    return result^


def _atleast_1d_all(imm arrays: List[NDArray]) raises -> List[NDArray]:
    var result = List[NDArray]()
    for i in range(len(arrays)):
        result.append(_atleast_1d_one(arrays[i]))
    return result^


def _atleast_3d_all(imm arrays: List[NDArray]) raises -> List[NDArray]:
    var result = List[NDArray]()
    for i in range(len(arrays)):
        result.append(_atleast_3d_one(arrays[i]))
    return result^


def vstack(
    imm arrays: List[NDArray],
    dtype: Optional[DTypeDesc] = None,
    casting: String = "same_kind",
) raises -> NDArray:
    """Stack arrays vertically (NumPy ``vstack``)."""
    return concatenate(_atleast_2d_all(arrays), 0, None, dtype, casting)


def hstack(
    imm arrays: List[NDArray],
    dtype: Optional[DTypeDesc] = None,
    casting: String = "same_kind",
) raises -> NDArray:
    """Stack arrays horizontally (NumPy ``hstack``)."""
    var promoted = _atleast_1d_all(arrays)
    var axis = 0
    if len(promoted) > 0 and promoted[0].ndim() > 1:
        axis = 1
    return concatenate(promoted, axis, None, dtype, casting)


def dstack(imm arrays: List[NDArray]) raises -> NDArray:
    """Stack arrays depth-wise (NumPy ``dstack``)."""
    return concatenate(_atleast_3d_all(arrays), 2)


def column_stack(imm arrays: List[NDArray]) raises -> NDArray:
    """Stack 1-D arrays as columns (NumPy ``column_stack``)."""
    var promoted = List[NDArray]()
    for i in range(len(arrays)):
        var arr = arrays[i]
        if arr.ndim() < 2:
            var shape = List[Int]()
            if arr.ndim() == 0:
                shape.append(1)
                shape.append(1)
            else:
                shape.append(1)
                shape.append(arr.shape(0))
            promoted.append(reshape(arr, shape, "A").transpose())
        else:
            promoted.append(_flags_preserving_copy(arr))
    return concatenate(promoted, 1)


# ---------------------------------------------------------------------------
# moveaxis / rollaxis
# ---------------------------------------------------------------------------


def _normalize_axis_list(
    imm axes: List[Int], ndim: Int, label: String
) raises -> List[Int]:
    var result = List[Int]()
    for i in range(len(axes)):
        var value = normalize_swap_axis(axes[i], ndim, label)
        for j in range(len(result)):
            if result[j] == value:
                raise Error(
                    String(
                        "ValueError: repeated axis in `", label, "` argument"
                    )
                )
        result.append(value)
    return result^


def moveaxis(
    array: NDArray, source: List[Int], destination: List[Int]
) raises -> NDArray:
    """Move axes to new positions (NumPy ``moveaxis``); always a view."""
    var ndim = array.ndim()
    var src = _normalize_axis_list(source, ndim, "source")
    var dst = _normalize_axis_list(destination, ndim, "destination")
    if len(src) != len(dst):
        raise Error(
            "ValueError: `source` and `destination` arguments must have the "
            "same number of elements"
        )

    var order = List[Int]()
    for axis in range(ndim):
        var removed = False
        for i in range(len(src)):
            if src[i] == axis:
                removed = True
        if not removed:
            order.append(axis)

    # Python sorts (destination, source) pairs by destination.
    var dests = dst.copy()
    var sources = src.copy()
    for i in range(1, len(dests)):
        var dkey = dests[i]
        var skey = sources[i]
        var j = i - 1
        while j >= 0 and dests[j] > dkey:
            dests[j + 1] = dests[j]
            sources[j + 1] = sources[j]
            j -= 1
        dests[j + 1] = dkey
        sources[j + 1] = skey

    for i in range(len(dests)):
        order.insert(dests[i], sources[i])
    return array.transpose(order)


def moveaxis(array: NDArray, source: Int, destination: Int) raises -> NDArray:
    """Scalar-axis ``moveaxis`` overload."""
    var src = List[Int]()
    src.append(source)
    var dst = List[Int]()
    dst.append(destination)
    return moveaxis(array, src, dst)


def rollaxis(array: NDArray, axis: Int, start: Int = 0) raises -> NDArray:
    """Roll ``axis`` backwards until it lies at ``start`` (``rollaxis``)."""
    var n = array.ndim()
    var ax = normalize_axis(axis, n)
    var position = start
    if position < 0:
        position += n
    if position < 0 or position >= n + 1:
        raise Error(
            String(
                "AxisError: 'start' arg requires ",
                -n,
                " <= start < ",
                n + 1,
                ", but ",
                position,
                " was passed in",
            )
        )
    if ax < position:
        position -= 1
    if ax == position:
        return _view(
            array,
            _copy_shape(array),
            _copy_strides(array),
            array.offset(),
            array.flags_writeable(),
        )

    var order = List[Int]()
    for i in range(n):
        if i != ax:
            order.append(i)
    order.insert(position, ax)
    return array.transpose(order)


# ---------------------------------------------------------------------------
# diagonal
# ---------------------------------------------------------------------------


def diagonal(
    array: NDArray, offset: Int = 0, axis1: Int = 0, axis2: Int = 1
) raises -> NDArray:
    """Return a read-only diagonal view (NumPy ``diagonal``)."""
    var ndim = array.ndim()
    if ndim < 2:
        raise Error(
            "ValueError: diag requires an array of at least two dimensions"
        )
    var ax1 = normalize_swap_axis(axis1, ndim, "axis1")
    var ax2 = normalize_swap_axis(axis2, ndim, "axis2")
    if ax1 == ax2:
        raise Error("ValueError: axis1 and axis2 cannot be the same")

    var dim1 = array.shape(ax1)
    var dim2 = array.shape(ax2)
    var stride1 = array.stride(ax1)
    var stride2 = array.stride(ax2)

    var data_delta = 0
    var delta = offset
    if offset >= 0:
        dim2 -= offset
    else:
        delta = -offset
        dim1 += offset
    var diag_size = dim2 if dim2 < dim1 else dim1
    if diag_size < 0:
        diag_size = 0
    else:
        data_delta = delta * (stride2 if offset >= 0 else stride1)

    var shape = List[Int]()
    var strides = List[Int]()
    for axis in range(ndim):
        if axis != ax1 and axis != ax2:
            shape.append(array.shape(axis))
            strides.append(array.stride(axis))
    shape.append(diag_size)
    strides.append(stride1 + stride2)

    return _view(
        array,
        shape,
        strides,
        array.offset() + data_delta,
        False,
    )


# ---------------------------------------------------------------------------
# repeat / tile
# ---------------------------------------------------------------------------


def _repeat_impl(
    array: NDArray,
    imm counts: List[Int],
    broadcast: Bool,
    axis: Optional[Int],
) raises -> NDArray:
    var work = array
    var axis_value: Int
    if not axis or array.ndim() == 0:
        if array.ndim() != 1:
            work = ravel(array, "C")
        if axis:
            axis_value = axis.value()
        else:
            axis_value = work.ndim() - 1
    else:
        axis_value = axis.value()
        # NumPy's PyArray_CheckAxis asks for a C-contiguous array.
        if not work.flags_c():
            work = work.deep_copy(ORDER_C)

    var ax = normalize_axis(axis_value, work.ndim())
    var n = work.shape(ax)

    var total = 0
    if broadcast:
        if counts[0] < 0:
            raise Error("ValueError: negative dimensions are not allowed")
        total = counts[0] * n
    else:
        if len(counts) != n:
            raise Error(
                String(
                    (
                        "ValueError: operands could not be broadcast together "
                        "with shape ("
                    ),
                    n,
                    ",) (",
                    len(counts),
                    ",)",
                )
            )
        for i in range(n):
            if counts[i] < 0:
                raise Error(
                    "ValueError: repeats may not contain negative values."
                )
            total += counts[i]

    var shape = _copy_shape(work)
    shape[ax] = total
    var result = NDArray(shape, work.dtype(), ORDER_C)
    if total == 0 or n == 0:
        return result^

    # The axis is C-contiguous after NumPy's CheckAxis (which ravels in C
    # order and materializes a C copy when needed), so each repeated group is
    # one contiguous byte range.
    var nel = 1
    for i in range(ax + 1, work.ndim()):
        nel *= work.shape(i)
    var n_outer = 1
    for i in range(ax):
        n_outer *= work.shape(i)

    var src_ptr = work._buffer[].ptr
    var dst_ptr = result._buffer[].ptr
    var chunk = nel * work.itemsize()
    var src_axis_start = work.offset()
    var dst_axis_start = result.offset()
    for outer in range(n_outer):
        var src_off = src_axis_start + outer * n * chunk
        var dst_off = dst_axis_start + outer * total * chunk
        for i in range(n):
            var count = counts[0] if broadcast else counts[i]
            for _ in range(count):
                for b in range(chunk):
                    dst_ptr.unsafe_store(
                        dst_off + b,
                        src_ptr.unsafe_load(src_off + b),
                    )
                dst_off += chunk
            src_off += chunk
    keep_alive(work)
    keep_alive(result)
    return result^


def repeat(
    array: NDArray, repeats: Int, axis: Optional[Int] = None
) raises -> NDArray:
    """Repeat each element ``repeats`` times (NumPy ``repeat``)."""
    var counts = List[Int]()
    counts.append(repeats)
    return _repeat_impl(array, counts, True, axis)


def repeat(
    array: NDArray, repeats: List[Int], axis: Optional[Int] = None
) raises -> NDArray:
    """Repeat elements with per-position counts (NumPy ``repeat``)."""
    var broadcast = len(repeats) == 1
    return _repeat_impl(array, repeats, broadcast, axis)


def _all_ones(imm reps: List[Int]) -> Bool:
    for i in range(len(reps)):
        if reps[i] != 1:
            return False
    return True


def _keep_order_copy(array: NDArray) raises -> NDArray:
    """Owning copy with axes ordered by ascending absolute source stride.

    This mirrors ``np.array(array, copy=True)`` (order ``K``): the destination
    strides follow the source's memory layout rather than C/F order.
    """
    if array.flags_c():
        return array.deep_copy(ORDER_C)
    if array.flags_f():
        return array.deep_copy(ORDER_F)

    var ndim = array.ndim()
    var perm = _sorted_stride_perm(array)
    var shape = _copy_shape(array)
    var strides = List[Int](length=ndim, fill=0)
    var step = array.itemsize()
    # ``perm`` is descending; assigning from the back yields ascending strides.
    for i in range(ndim - 1, -1, -1):
        var axis = perm[i]
        strides[axis] = step
        step *= shape[axis]

    var result = _new_owned(shape, strides, array.dtype())
    var size = array.size()
    if size == 0:
        return result^

    var index = List[Int](length=ndim, fill=0)
    var src_ptr = array._buffer[].ptr
    var dst_ptr = result._buffer[].ptr
    var itemsize = array.itemsize()
    for _ in range(size):
        var src_off = array.offset()
        var dst_off = 0
        for axis in range(ndim):
            src_off += index[axis] * array.stride(axis)
            dst_off += index[axis] * strides[axis]
        _copy_bytes(src_ptr, src_off, dst_ptr, dst_off, itemsize)

        var axis = ndim - 1
        while axis >= 0:
            index[axis] += 1
            if index[axis] < shape[axis]:
                break
            index[axis] = 0
            axis -= 1
    keep_alive(array)
    keep_alive(result)
    return result^


def tile(array: NDArray, reps: List[Int]) raises -> NDArray:
    """Repeat the whole array along each axis (NumPy ``tile``)."""
    var d = len(reps)
    if _all_ones(reps):
        var copied = _keep_order_copy(array)
        if d > array.ndim():
            var shape = List[Int](length=d - array.ndim(), fill=1)
            for axis in range(array.ndim()):
                shape.append(array.shape(axis))
            return reshape(copied, shape, "A")
        return copied^

    # np.array(A, copy=None, ndmin=d): no copy when d <= ndim.
    var current = array
    if d > array.ndim():
        var shape = List[Int](length=d - array.ndim(), fill=1)
        for axis in range(array.ndim()):
            shape.append(array.shape(axis))
        current = reshape(array, shape, "A")

    var tup = reps.copy()
    if d < current.ndim():
        var padded = List[Int](length=current.ndim() - d, fill=1)
        for i in range(d):
            padded.append(tup[i])
        tup = padded^

    var shape_out = List[Int]()
    for axis in range(current.ndim()):
        shape_out.append(current.shape(axis) * tup[axis])

    var dims = _copy_shape(current)
    var n = current.size()
    if n > 0:
        for axis in range(len(dims)):
            var dim_in = dims[axis]
            var nrep = tup[axis]
            if nrep != 1:
                var two = List[Int]()
                two.append(-1)
                two.append(n)
                current = reshape(current, two, "C")
                current = repeat(current, nrep, 0)
            n //= dim_in
    return reshape(current, shape_out, "C")


def tile(array: NDArray, reps: Int) raises -> NDArray:
    """Scalar-reps ``tile`` overload."""
    var values = List[Int]()
    values.append(reps)
    return tile(array, values)
