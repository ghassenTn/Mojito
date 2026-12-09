"""Casting, ``astype`` layout and element conversion kernels (Step 06).

This module owns the array-free half of NumPy's casting machinery:

* validation/parsing for ``ndarray.astype``'s ``order`` and ``casting``
  arguments, including NumPy 2.5.5's ``same_value`` mode;
* allocation-order planning (``C``/``F``/``A``/``K``) matching
  ``PyArray_NewLikeArray``;
* resolved ``(src, dst)`` dtype-pair element kernels.  The pair is selected
  once per array assignment by a compile-time dispatch, so the hot loop never
  performs a runtime dtype switch;
* NumPy's ``same_value`` value checks, with the exact scalar type names and
  error text used by ``arraytypes.c.src``/``lowlevel_strided_loops.c.src``.

The array object itself lives in :mod:`mojito.array`; keeping this module
free of ``NDArray`` breaks the potential import cycle and mirrors blueprint
§5.2's casting/compute separation.

Float-to-integer conversion follows x86-64 ``cvttsd2si`` semantics rather than
a simple clamp (constraint C7).  In particular NaN and out-of-range values map
to the destination's C conversion result, which differs per integer width; see
:func:`mojito.scalar._cvt_i32`/:func:`_cvt_u32`/:func:`_cvt_u64`.
"""

from std.collections import List
from std.memory import Pointer, bitcast

from mojito.dtype import (
    CastingRule,
    DTypeCode,
    DTypeDesc,
    ITEMSIZE,
    N_DTYPES,
)
from mojito.memory import Buffer, DEFAULT_ALIGNMENT
from mojito.meta import (
    ORDER_C,
    ORDER_F,
    ArrayMeta,
)
from mojito.scalar import (
    _cvt_i32,
    _cvt_i64,
    _cvt_u32,
    _cvt_u64,
    load_complex_scalar,
    load_scalar,
)

# ---------------------------------------------------------------------------
# Parsing and layouts
# ---------------------------------------------------------------------------

comptime ORDER_A = UInt8(2)
"""NumPy's ``order='A'`` token (Fortran if F-only contiguous, else C)."""

comptime ORDER_K = UInt8(3)
"""NumPy's ``order='K'`` token (keep the prototype's stride order)."""

comptime CASTING_NAMES_5 = (
    "no",
    "equiv",
    "safe",
    "same_kind",
    "unsafe",
)
comptime CASTING_NAMES_6 = (
    "no",
    "equiv",
    "safe",
    "same_kind",
    "unsafe",
    "same_value",
)

comptime SAME_VALUE = CastingRule(5)
"""``astype(casting='same_value')``; not part of :func:`dtype.can_cast`."""


def astype_order_from_name(name: String) raises -> UInt8:
    """Parse NumPy's ``astype(order=...)`` argument (case-insensitive)."""
    if name == "C" or name == "c":
        return ORDER_C
    if name == "F" or name == "f":
        return ORDER_F
    if name == "A" or name == "a":
        return ORDER_A
    if name == "K" or name == "k":
        return ORDER_K
    raise Error(
        String(
            "ValueError: order must be one of 'C', 'F', 'A', or 'K' (got '",
            name,
            "')",
        )
    )


def astype_casting_from_name(name: String) raises -> CastingRule:
    """Parse ``astype(casting=...)``; accepts all six NumPy rules."""
    comptime for i in range(6):
        if String(CASTING_NAMES_6[i]) == name:
            return CastingRule(UInt8(i))
    raise Error(
        String(
            (
                "ValueError: casting must be one of 'no', 'equiv', 'safe', "
                "'same_kind', 'unsafe', 'same_value' (got '"
            ),
            name,
            "')",
        )
    )


def copyto_casting_from_name(name: String) raises -> CastingRule:
    """Parse ``np.copyto(casting=...)``; NumPy's converter rejects same_value.
    """
    comptime for i in range(5):
        if String(CASTING_NAMES_5[i]) == name:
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


def _is_contiguous_order(order: UInt8) -> Bool:
    return order == ORDER_C or order == ORDER_F


def can_share_astype(
    order: UInt8,
    c_contiguous: Bool,
    f_contiguous: Bool,
) -> Bool:
    """The order half of ``astype(copy=False)``'s zero-copy test."""
    if order == ORDER_K:
        return True
    if order == ORDER_C:
        return c_contiguous
    if order == ORDER_F:
        return f_contiguous
    return c_contiguous or f_contiguous


def layout_strides(
    imm shape: List[Int],
    itemsize: Int,
    order: UInt8,
    imm prototype_strides: List[Int],
    c_contiguous: Bool,
    f_contiguous: Bool,
) -> List[Int]:
    """Return the strides ``PyArray_NewLikeArray`` would allocate.

    ``order`` must already have been validated.  ``A`` resolves to Fortran only
    for an F-contiguous, non-C-contiguous prototype; ``K`` reproduces NumPy's
    stable descending-absolute-stride axis permutation.
    """
    var ndim = len(shape)
    var total = 1
    for axis in range(ndim):
        total *= shape[axis]

    if order == ORDER_A:
        var resolved = ORDER_F if f_contiguous and not c_contiguous else ORDER_C
        return _contiguous_strides(shape, itemsize, resolved)
    if _is_contiguous_order(order):
        return _contiguous_strides(shape, itemsize, order)

    # KEEPORDER
    var result = List[Int](length=ndim, fill=0)
    if total == 0:
        return result^

    var perm = List[Int](length=ndim, fill=0)
    for axis in range(ndim):
        perm[axis] = axis
    # Stable insertion sort by |stride| descending, ties by original axis.
    for i in range(1, ndim):
        var value = perm[i]
        var value_stride = abs(prototype_strides[value])
        var j = i - 1
        while j >= 0:
            var other = perm[j]
            var other_stride = abs(prototype_strides[other])
            if other_stride > value_stride:
                break
            if other_stride == value_stride and other < value:
                break
            perm[j + 1] = other
            j -= 1
        perm[j + 1] = value

    var stride = itemsize
    for position in range(ndim - 1, -1, -1):
        var axis = perm[position]
        result[axis] = stride
        stride *= shape[axis]
    return result^


def _contiguous_strides(
    imm shape: List[Int], itemsize: Int, order: UInt8
) -> List[Int]:
    var ndim = len(shape)
    var result = List[Int](length=ndim, fill=0)
    var total = 1
    for axis in range(ndim):
        total *= shape[axis]
    if total == 0:
        return result^

    var stride = itemsize
    if order == ORDER_C:
        for axis in range(ndim - 1, -1, -1):
            result[axis] = stride
            stride *= shape[axis]
    else:
        for axis in range(ndim):
            result[axis] = stride
            stride *= shape[axis]
    return result^


def allocate_layout(
    imm shape: List[Int],
    dtype: DTypeDesc,
    order: UInt8,
    imm prototype_strides: List[Int],
    c_contiguous: Bool,
    f_contiguous: Bool,
) raises -> Tuple[Buffer, ArrayMeta]:
    """Allocate an owning buffer plus matching contiguous/keep-order metadata.
    """
    var strides = layout_strides(
        shape,
        Int(dtype.itemsize),
        order,
        prototype_strides,
        c_contiguous,
        f_contiguous,
    )
    var meta = ArrayMeta.from_shape_strides(shape, strides, dtype)
    var buffer = Buffer(
        unsafe_nbytes=meta.nbytes(), alignment=DEFAULT_ALIGNMENT
    )
    return (buffer^, meta^)


# ---------------------------------------------------------------------------
# same_value scalar checks
# ---------------------------------------------------------------------------

comptime CAST_SCALAR_NAMES = (
    "bool",
    "byte",
    "ubyte",
    "short",
    "ushort",
    "int",
    "uint",
    "long",
    "ulong",
    "half",
    "float",
    "double",
    "cfloat",
    "cdouble",
)

comptime DBL_MAX = 1.7976931348623157e308
comptime FLT_MAX = 3.4028234663852886e38
comptime HALF_SAME_VALUE_MAX = 65500.0


def _same_value_name(index: Int) -> String:
    comptime for i in range(N_DTYPES):
        if index == i:
            return String(CAST_SCALAR_NAMES[i])
    return String("?")


def _same_value_fail(src: Int, dst: Int, imag: Bool = False) raises:
    var message = String(
        "ValueError: could not cast 'same_value' ",
        _same_value_name(src),
        " to ",
        _same_value_name(dst),
    )
    if imag:
        message += ": imag is not 0"
    raise Error(message)


@always_inline
def _is_finite(x: Float64) -> Bool:
    return x == x and x <= DBL_MAX and x >= -DBL_MAX


@always_inline
def _dest_int_bounds(index: Int) -> Tuple[Float64, Float64]:
    """``(min, max)`` exactly as the C same-value macro spells them."""
    if index == 1:
        return (-128.0, 127.0)
    if index == 2:
        return (0.0, 255.0)
    if index == 3:
        return (-32768.0, 32767.0)
    if index == 4:
        return (0.0, 65535.0)
    if index == 5:
        return (-2147483648.0, 2147483647.0)
    if index == 6:
        return (0.0, 4294967295.0)
    if index == 7:
        return (-9223372036854775808.0, 9223372036854775807.0)
    return (0.0, 18446744073709551615.0)


@always_inline
def _dest_float_max(index: Int) -> Float64:
    """``type2max`` for the destination's component float type."""
    if index == 9:
        return HALF_SAME_VALUE_MAX
    if index == 10 or index == 12:
        return FLT_MAX
    return DBL_MAX


@always_inline
def _float_component_type(index: Int) -> Int:
    """Map a float/complex destination code to its component float code."""
    if index == 9:
        return 9
    if index == 10 or index == 12:
        return 10
    return 11


@always_inline
def _round_to_int(index: Int, x: Float64) -> Float64:
    """``(rtype1)((type2)x)`` for the same-value round-trip test."""
    if index == 1 or index == 2 or index == 3 or index == 4 or index == 5:
        return Float64(_cvt_i32(x))
    if index == 6:
        return Float64(_cvt_u32(x))
    if index == 7:
        return Float64(_cvt_i64(x))
    return Float64(_cvt_u64(x))


@always_inline
def _round_to_float(index: Int, x: Float64) -> Float64:
    var component = _float_component_type(index)
    if component == 9:
        return Float64(Scalar[DType.float16](x))
    if component == 10:
        return Float64(Scalar[DType.float32](x))
    return x


@always_inline
def _is_unsigned_dtype(index: Int) -> Bool:
    return index == 2 or index == 4 or index == 6 or index == 8


@always_inline
def _dst_int_min(dst: Int) -> Int64:
    if dst == 1:
        return Int64(-128)
    if dst == 3:
        return Int64(-32768)
    if dst == 5:
        return Int64(-2147483648)
    if dst == 7:
        return Int64(-9223372036854775807) - Int64(1)
    return Int64(0)


@always_inline
def _dst_int_max(dst: Int) -> Int64:
    if dst == 1:
        return Int64(127)
    if dst == 2:
        return Int64(255)
    if dst == 3:
        return Int64(32767)
    if dst == 4:
        return Int64(65535)
    if dst == 5:
        return Int64(2147483647)
    if dst == 6:
        return Int64(4294967295)
    if dst == 7:
        return Int64(9223372036854775807)
    return Int64(9223372036854775807)  # uint64: handled separately


@always_inline
def _integer_fits_dst(
    src_index: Int,
    dst: Int,
    signed_value: Int64,
    unsigned_value: UInt64,
) -> Bool:
    """Exact integer range test (no float rounding at the boundaries)."""
    var src_unsigned = _is_unsigned_dtype(src_index)
    if dst == 8:
        # uint64 holds every unsigned value and every non-negative signed one.
        if src_unsigned:
            return True
        return signed_value >= 0
    var minimum = _dst_int_min(dst)
    var maximum = _dst_int_max(dst)
    if src_unsigned:
        return unsigned_value <= UInt64(maximum)
    return signed_value >= minimum and signed_value <= maximum


@always_inline
def _integer_roundtrip_ok(
    src_index: Int,
    dst: Int,
    signed_value: Int64,
    unsigned_value: UInt64,
) -> Bool:
    """Exact ``(rtype1)((dtype2)x)`` equality for an integer source."""
    var value: Float64
    if _is_unsigned_dtype(src_index):
        value = Float64(unsigned_value)
    else:
        value = Float64(signed_value)
    var rounded = _round_to_float(dst, value)
    if src_index == 1:
        return (
            Int64(bitcast[DType.int8](UInt8(_cvt_i32(rounded)))) == signed_value
        )
    if src_index == 2:
        return UInt64(UInt8(_cvt_u32(rounded))) == unsigned_value
    if src_index == 3:
        return (
            Int64(bitcast[DType.int16](UInt16(_cvt_i32(rounded))))
            == signed_value
        )
    if src_index == 4:
        return UInt64(UInt16(_cvt_u32(rounded))) == unsigned_value
    if src_index == 5:
        return Int64(_cvt_i32(rounded)) == signed_value
    if src_index == 6:
        return UInt64(_cvt_u32(rounded)) == unsigned_value
    if src_index == 7:
        return Int64(_cvt_i64(rounded)) == signed_value
    return UInt64(_cvt_u64(rounded)) == unsigned_value


def _check_float_component_same_value(
    src_index: Int, dst_index: Int, x: Float64
) raises:
    """One float component of NumPy's ``same_value`` algorithm."""
    # 1. NaN/Infs survive only when the destination is float or complex.
    if not _is_finite(x):
        if dst_index >= 9:
            return
        _same_value_fail(src_index, dst_index)

    # 2. Overflow of the destination type.
    if dst_index >= 1 and dst_index <= 8:
        var bounds = _dest_int_bounds(dst_index)
        if x > bounds[1] or x < bounds[0]:
            _same_value_fail(src_index, dst_index)
    else:
        var limit = _dest_float_max(dst_index)
        if x > limit or x < -limit:
            _same_value_fail(src_index, dst_index)

    # 3. Exact round trip.
    if dst_index >= 1 and dst_index <= 8:
        if _round_to_int(dst_index, x) != x:
            _same_value_fail(src_index, dst_index)
    else:
        if _round_to_float(dst_index, x) != x:
            _same_value_fail(src_index, dst_index)


def _check_integer_source_same_value(
    src_index: Int,
    dst_index: Int,
    signed_value: Int64,
    unsigned_value: UInt64,
) raises:
    """NumPy's exact range + round-trip checks for integer sources."""
    if dst_index >= 1 and dst_index <= 8:
        if not _integer_fits_dst(
            src_index, dst_index, signed_value, unsigned_value
        ):
            _same_value_fail(src_index, dst_index)
        return

    var value: Float64
    var negative = signed_value < 0
    if _is_unsigned_dtype(src_index):
        value = Float64(unsigned_value)
        negative = False
    else:
        value = Float64(signed_value)

    # 2. Overflow of the destination's component float type.
    var limit = _dest_float_max(dst_index)
    if value > limit:
        _same_value_fail(src_index, dst_index)
    if negative and value < -limit:
        _same_value_fail(src_index, dst_index)

    # 3. Exact round trip back to the source integer type.
    if not _integer_roundtrip_ok(
        src_index, dst_index, signed_value, unsigned_value
    ):
        _same_value_fail(src_index, dst_index)


# ---------------------------------------------------------------------------
# Resolved-pair element kernels
# ---------------------------------------------------------------------------


struct _Source(Copyable):
    """Canonical source element with both integer and floating views."""

    var bits: UInt64
    var signed_value: Int64
    var unsigned_value: UInt64
    var float_value: Float64
    var real_value: Float64
    var imag_value: Float64
    var boolean: Bool

    def __init__(out self):
        self.bits = 0
        self.signed_value = 0
        self.unsigned_value = 0
        self.float_value = 0.0
        self.real_value = 0.0
        self.imag_value = 0.0
        self.boolean = False


@always_inline
def _load_source[
    src: Int
](ptr: Pointer[UInt8, MutUntrackedOrigin], offset: Int) -> _Source:
    var result = _Source()
    comptime if src == 0:
        var value = load_scalar[DType.bool](ptr, offset)
        result.boolean = value.cast[DType.uint8]() != 0
        result.bits = UInt64(1) if result.boolean else UInt64(0)
        result.unsigned_value = result.bits
    elif src == 1:
        var value = Int64(load_scalar[DType.int8](ptr, offset))
        result.signed_value = value
        result.bits = UInt64(bitcast[DType.uint64](value))
    elif src == 2:
        var value = UInt64(load_scalar[DType.uint8](ptr, offset))
        result.unsigned_value = value
        result.bits = value
    elif src == 3:
        var value = Int64(load_scalar[DType.int16](ptr, offset))
        result.signed_value = value
        result.bits = UInt64(bitcast[DType.uint64](value))
    elif src == 4:
        var value = UInt64(load_scalar[DType.uint16](ptr, offset))
        result.unsigned_value = value
        result.bits = value
    elif src == 5:
        var value = Int64(load_scalar[DType.int32](ptr, offset))
        result.signed_value = value
        result.bits = UInt64(bitcast[DType.uint64](value))
    elif src == 6:
        var value = UInt64(load_scalar[DType.uint32](ptr, offset))
        result.unsigned_value = value
        result.bits = value
    elif src == 7:
        var value = Int64(load_scalar[DType.int64](ptr, offset))
        result.signed_value = value
        result.bits = UInt64(bitcast[DType.uint64](value))
    elif src == 8:
        var value = UInt64(load_scalar[DType.uint64](ptr, offset))
        result.unsigned_value = value
        result.bits = value
    elif src == 9:
        var value = Float64(load_scalar[DType.float16](ptr, offset))
        result.float_value = value
        result.real_value = value
        result.bits = UInt64(bitcast[DType.uint64](value))
    elif src == 10:
        var value = Float64(load_scalar[DType.float32](ptr, offset))
        result.float_value = value
        result.real_value = value
        result.bits = UInt64(bitcast[DType.uint64](value))
    elif src == 11:
        var value = Float64(load_scalar[DType.float64](ptr, offset))
        result.float_value = value
        result.real_value = value
        result.bits = UInt64(bitcast[DType.uint64](value))
    elif src == 12:
        var value = load_complex_scalar[DType.float32](ptr, offset)
        result.real_value = Float64(value.re)
        result.imag_value = Float64(value.im)
        result.float_value = result.real_value
    else:
        var value = load_complex_scalar[DType.float64](ptr, offset)
        result.real_value = Float64(value.re)
        result.imag_value = Float64(value.im)
        result.float_value = result.real_value
    return result^


@always_inline
def _store_bits_le(
    ptr: Pointer[UInt8, MutUntrackedOrigin],
    offset: Int,
    value: UInt64,
    nbytes: Int,
):
    for i in range(nbytes):
        ptr.unsafe_store(
            offset + i,
            UInt8((value >> UInt64(8 * i)) & UInt64(0xFF)),
        )


@always_inline
def _source_truth[src: Int](source: _Source) -> Bool:
    comptime if src == 0:
        return source.boolean
    elif src <= 8:
        if src % 2 == 1:
            return source.signed_value != 0
        return source.unsigned_value != 0
    elif src <= 11:
        return source.float_value != 0.0
    else:
        return source.real_value != 0.0 or source.imag_value != 0.0


@always_inline
def _source_as_float[src: Int](source: _Source) -> Float64:
    comptime if src == 0:
        return Float64(1.0) if source.boolean else Float64(0.0)
    elif src <= 8:
        if src % 2 == 1:
            return Float64(source.signed_value)
        return Float64(source.unsigned_value)
    elif src <= 11:
        return source.float_value
    else:
        return source.real_value


@always_inline
def _source_integer_bits[src: Int](source: _Source) -> UInt64:
    return source.bits


@always_inline
def _float_to_int_bits[dst: Int](x: Float64) -> UInt64:
    """x86-64/C float-to-integer conversion for destination code ``dst``."""
    if dst == 1 or dst == 2 or dst == 3 or dst == 4 or dst == 5:
        return UInt64(bitcast[DType.uint32](_cvt_i32(x)))
    if dst == 6:
        return UInt64(_cvt_u32(x))
    if dst == 7:
        return UInt64(bitcast[DType.uint64](_cvt_i64(x)))
    return _cvt_u64(x)


@always_inline
def _same_value_check[src: Int, dst: Int](source: _Source) raises:
    """Throw NumPy's exact same-value error when this element cannot survive."""
    comptime if dst == 0 or src == 0:
        # Bool destinations skip value checks; bool sources always pass.
        return
    comptime if src >= 9 and src <= 11:
        _check_float_component_same_value(src, dst, source.float_value)
    elif src >= 12:
        # Each complex component follows the float algorithm independently.
        _check_float_component_same_value(src, dst, source.real_value)
        comptime if dst >= 12:
            _check_float_component_same_value(src, dst, source.imag_value)
        else:
            if source.imag_value != 0.0:
                _same_value_fail(src, dst, imag=True)
    else:
        var signed_value = source.signed_value
        var unsigned_value = source.unsigned_value
        if _is_unsigned_dtype(src):
            signed_value = Int64(bitcast[DType.int64](source.unsigned_value))
        _check_integer_source_same_value(src, dst, signed_value, unsigned_value)


@always_inline
def _cast_one[
    src: Int, dst: Int
](
    src_ptr: Pointer[UInt8, MutUntrackedOrigin],
    src_offset: Int,
    dst_ptr: Pointer[UInt8, MutUntrackedOrigin],
    dst_offset: Int,
    same_value: Bool,
) raises:
    var source = _load_source[src](src_ptr, src_offset)
    comptime if src != dst:
        if same_value:
            _same_value_check[src, dst](source)

    comptime if dst == 0:
        _store_bits_le(
            dst_ptr,
            dst_offset,
            UInt64(1) if _source_truth[src](source) else UInt64(0),
            1,
        )
    elif dst <= 8:
        var bits: UInt64
        comptime if src >= 9:
            var value = source.real_value if src >= 12 else source.float_value
            bits = _float_to_int_bits[dst](value)
        else:
            bits = _source_integer_bits[src](source)
        _store_bits_le(dst_ptr, dst_offset, bits, Int(ITEMSIZE[dst]))
    elif dst <= 11:
        var value = _source_as_float[src](source)
        comptime if dst == 9:
            var converted = Scalar[DType.float16](value)
            _store_bits_le(
                dst_ptr,
                dst_offset,
                UInt64(bitcast[DType.uint16](converted)),
                2,
            )
        elif dst == 10:
            var converted = Scalar[DType.float32](value)
            _store_bits_le(
                dst_ptr,
                dst_offset,
                UInt64(bitcast[DType.uint32](converted)),
                4,
            )
        else:
            _store_bits_le(
                dst_ptr,
                dst_offset,
                UInt64(bitcast[DType.uint64](value)),
                8,
            )
    else:
        var real = _source_as_float[src](source)
        var imag: Float64
        comptime if src >= 12:
            imag = source.imag_value
        else:
            imag = Float64(0.0)
        comptime if dst == 12:
            var re32 = Scalar[DType.float32](real)
            var im32 = Scalar[DType.float32](imag)
            var bits = UInt64(bitcast[DType.uint32](re32)) | (
                UInt64(bitcast[DType.uint32](im32)) << 32
            )
            _store_bits_le(dst_ptr, dst_offset, bits, 8)
        else:
            _store_bits_le(
                dst_ptr,
                dst_offset,
                UInt64(bitcast[DType.uint64](real)),
                8,
            )
            _store_bits_le(
                dst_ptr,
                dst_offset + 8,
                UInt64(bitcast[DType.uint64](imag)),
                8,
            )


def copy_contiguous_pair[
    src: Int, dst: Int
](
    src_ptr: Pointer[UInt8, MutUntrackedOrigin],
    src_offset: Int,
    src_itemsize: Int,
    dst_ptr: Pointer[UInt8, MutUntrackedOrigin],
    dst_offset: Int,
    dst_itemsize: Int,
    count: Int,
    same_value: Bool,
) raises:
    """Tight 1-D contiguous loop; one resolved conversion per element."""
    var src_at = src_offset
    var dst_at = dst_offset
    for _ in range(count):
        _cast_one[src, dst](src_ptr, src_at, dst_ptr, dst_at, same_value)
        src_at += src_itemsize
        dst_at += dst_itemsize


def copy_strided_pair[
    src: Int, dst: Int
](
    src_ptr: Pointer[UInt8, MutUntrackedOrigin],
    src_offset: Int,
    src_strides: List[Int],
    dst_ptr: Pointer[UInt8, MutUntrackedOrigin],
    dst_offset: Int,
    dst_shape: Pointer[Int, MutUntrackedOrigin],
    dst_strides: Pointer[Int, MutUntrackedOrigin],
    ndim: Int,
    same_value: Bool,
) raises:
    """Broadcast/strided loop over an already aligned destination shape."""
    var total = 1
    for axis in range(ndim):
        total *= dst_shape.unsafe_load(axis)
    if total == 0:
        return
    if total == 1:
        _cast_one[src, dst](
            src_ptr, src_offset, dst_ptr, dst_offset, same_value
        )
        return
    if ndim == 1:
        var src_stride = src_strides[0]
        var dst_stride = dst_strides.unsafe_load(0)
        var src_at = src_offset
        var dst_at = dst_offset
        for _ in range(total):
            _cast_one[src, dst](src_ptr, src_at, dst_ptr, dst_at, same_value)
            src_at += src_stride
            dst_at += dst_stride
        return

    var index = List[Int](length=ndim, fill=0)
    for _ in range(total):
        var src_at = src_offset
        var dst_at = dst_offset
        for axis in range(ndim):
            var coordinate = index[axis]
            src_at += coordinate * src_strides[axis]
            dst_at += coordinate * dst_strides.unsafe_load(axis)
        _cast_one[src, dst](src_ptr, src_at, dst_ptr, dst_at, same_value)
        var axis = ndim - 1
        while axis >= 0:
            index[axis] += 1
            if index[axis] < dst_shape.unsafe_load(axis):
                break
            index[axis] = 0
            axis -= 1


def copy_pair(
    src_code: DTypeCode,
    dst_code: DTypeCode,
    src_ptr: Pointer[UInt8, MutUntrackedOrigin],
    src_offset: Int,
    src_strides: List[Int],
    dst_ptr: Pointer[UInt8, MutUntrackedOrigin],
    dst_offset: Int,
    dst_shape: Pointer[Int, MutUntrackedOrigin],
    dst_strides: Pointer[Int, MutUntrackedOrigin],
    ndim: Int,
    same_value: Bool = False,
) raises:
    """Resolve ``(src, dst)`` once, then run the pair-specialized kernel."""
    comptime for src in range(N_DTYPES):
        if src_code.value == UInt8(src):
            comptime for dst in range(N_DTYPES):
                if dst_code.value == UInt8(dst):
                    copy_strided_pair[src, dst](
                        src_ptr,
                        src_offset,
                        src_strides,
                        dst_ptr,
                        dst_offset,
                        dst_shape,
                        dst_strides,
                        ndim,
                        same_value,
                    )
                    return
    raise Error(
        String(
            "TypeError: unsupported cast between dtype codes ",
            Int(src_code.value),
            " and ",
            Int(dst_code.value),
        )
    )


def copy_pair_contiguous(
    src_code: DTypeCode,
    dst_code: DTypeCode,
    src_ptr: Pointer[UInt8, MutUntrackedOrigin],
    src_offset: Int,
    src_itemsize: Int,
    dst_ptr: Pointer[UInt8, MutUntrackedOrigin],
    dst_offset: Int,
    dst_itemsize: Int,
    count: Int,
    same_value: Bool = False,
) raises:
    """Resolve the pair once for a C-contiguous flat copy."""
    comptime for src in range(N_DTYPES):
        if src_code.value == UInt8(src):
            comptime for dst in range(N_DTYPES):
                if dst_code.value == UInt8(dst):
                    copy_contiguous_pair[src, dst](
                        src_ptr,
                        src_offset,
                        src_itemsize,
                        dst_ptr,
                        dst_offset,
                        dst_itemsize,
                        count,
                        same_value,
                    )
                    return
    raise Error(
        String(
            "TypeError: unsupported cast between dtype codes ",
            Int(src_code.value),
            " and ",
            Int(dst_code.value),
        )
    )
