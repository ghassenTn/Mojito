"""Scalar values and element-level byte I/O for mojito (Step 04).

This module is the runtime scalar layer under :class:`mojito.array.NDArray`:

* :class:`ScalarValue` is a small tagged scalar container.  It can hold a
  Python-style bool / int / float / complex value or a "raw" typed scalar that
  remembers its exact NumPy dtype and bit pattern.
* ``load_scalar`` / ``store_scalar`` move one typed scalar between a byte
  address and a Mojo ``Scalar[dt]``.  They assemble and disassemble bytes one
  at a time, so unaligned addresses (``ALIGNED == False`` views) are safe.
* ``load_scalar_value`` / ``store_scalar_value`` are the runtime-dtype
  counterparts used by ``item``/``fill``/``tolist``.
* ``convert_fill`` implements NumPy's ``PyArray_Pack`` conversion used by
  ``ndarray.fill`` and ``a[index] = value``; ``convert_full`` implements the
  subtly different ``np.full``/``copyto(casting='unsafe')`` path.

The conversion rules were derived from NumPy 2.5.5's ``arraytypes.c.src``,
``array_coercion.c``, ``lowlevel_strided_loops.c.src`` and verified against a
201-entry oracle matrix (see ``tests/test_element_access.mojo``).
Only little-endian hosts are supported; the project oracle and all probes are
x86-64 Linux.
"""

from std.collections import List
from std.complex import ComplexSIMD
from std.memory import Pointer, bitcast
from std.sys import align_of, size_of

from mojito.dtype import (
    DTypeCode,
    DTypeDesc,
    N_DTYPES,
    is_boolean,
    is_complex,
    is_float,
    is_integer,
    is_signed,
    is_unsigned,
    name_of,
    storage_dtype_of,
)

# ---------------------------------------------------------------------------
# Tags and small numeric helpers
# ---------------------------------------------------------------------------

comptime SCALAR_BOOL = UInt8(0)
comptime SCALAR_INT = UInt8(1)
comptime SCALAR_UINT = UInt8(2)
comptime SCALAR_FLOAT = UInt8(3)
comptime SCALAR_COMPLEX = UInt8(4)
comptime SCALAR_RAW = UInt8(5)
comptime SCALAR_BIG = UInt8(6)
"""Python ``int`` outside ``[-2**63, 2**64-1]``: ``_bool``=sign, ``_uint``=magnitude."""

comptime INT64_MAX_MAG = UInt64(9223372036854775807)
comptime INT64_MIN_MAG = UInt64(9223372036854775808)
comptime UINT64_MAX_MAG = UInt64(18446744073709551615)


def _raise_c_long() raises:
    raise Error("OverflowError: Python int too large to convert to C long")


def _raise_int_bounds(
    code: DTypeCode, negative: Bool, magnitude: UInt64
) raises:
    if negative:
        raise Error(
            String(
                "OverflowError: Python integer -",
                magnitude,
                " out of bounds for ",
                name_of(code),
            )
        )
    raise Error(
        String(
            "OverflowError: Python integer ",
            magnitude,
            " out of bounds for ",
            name_of(code),
        )
    )


def _signed_max_mag(code: DTypeCode) -> UInt64:
    if code == DTypeCode.INT8:
        return UInt64(127)
    if code == DTypeCode.INT16:
        return UInt64(32767)
    if code == DTypeCode.INT32:
        return UInt64(2147483647)
    return INT64_MAX_MAG


def _signed_min_mag(code: DTypeCode) -> UInt64:
    if code == DTypeCode.INT8:
        return UInt64(128)
    if code == DTypeCode.INT16:
        return UInt64(32768)
    if code == DTypeCode.INT32:
        return UInt64(2147483648)
    return INT64_MIN_MAG


def _unsigned_max_mag(code: DTypeCode) -> UInt64:
    if code == DTypeCode.UINT8:
        return UInt64(255)
    if code == DTypeCode.UINT16:
        return UInt64(65535)
    if code == DTypeCode.UINT32:
        return UInt64(4294967295)
    return UINT64_MAX_MAG


def _int_magnitude(value: Int64) -> Tuple[Bool, UInt64]:
    """Return ``(negative, magnitude)`` for a signed host integer."""
    if value < 0:
        var bits = UInt64(bitcast[DType.uint64](value))
        return (True, (~bits) + UInt64(1))
    return (False, UInt64(value))


def dtype_code_of_scalar[dt: DType]() -> DTypeCode:
    """Map a Mojo scalar dtype to the matching numeric dtype code.

    Complex component dtypes are intentionally excluded: use
    ``item_as_complex``/``set_item_complex_as`` for complex elements.
    """
    comptime if dt == DType.bool:
        return DTypeCode.BOOL
    elif dt == DType.int8:
        return DTypeCode.INT8
    elif dt == DType.uint8:
        return DTypeCode.UINT8
    elif dt == DType.int16:
        return DTypeCode.INT16
    elif dt == DType.uint16:
        return DTypeCode.UINT16
    elif dt == DType.int32:
        return DTypeCode.INT32
    elif dt == DType.uint32:
        return DTypeCode.UINT32
    elif dt == DType.int64:
        return DTypeCode.INT64
    elif dt == DType.uint64:
        return DTypeCode.UINT64
    elif dt == DType.float16:
        return DTypeCode.FLOAT16
    elif dt == DType.float32:
        return DTypeCode.FLOAT32
    else:
        return DTypeCode.FLOAT64


def _bits_of_scalar[dt: DType](value: Scalar[dt]) -> UInt64:
    comptime if dt == DType.bool:
        return UInt64(value.cast[DType.uint8]())
    elif dt == DType.int8:
        return UInt64(bitcast[DType.uint8](value))
    elif dt == DType.uint8:
        return UInt64(value)
    elif dt == DType.int16:
        return UInt64(bitcast[DType.uint16](value))
    elif dt == DType.uint16:
        return UInt64(value)
    elif dt == DType.int32:
        return UInt64(bitcast[DType.uint32](value))
    elif dt == DType.uint32:
        return UInt64(value)
    elif dt == DType.int64:
        return UInt64(bitcast[DType.uint64](value))
    elif dt == DType.uint64:
        return UInt64(value)
    elif dt == DType.float16:
        return UInt64(bitcast[DType.uint16](value))
    elif dt == DType.float32:
        return UInt64(bitcast[DType.uint32](value))
    else:
        return UInt64(bitcast[DType.uint64](value))


# ---------------------------------------------------------------------------
# ScalarValue
# ---------------------------------------------------------------------------


struct ScalarValue(Copyable, ImplicitlyCopyable):
    """A tagged scalar: Python-style value or exact typed (raw) value."""

    var dtype: DTypeDesc
    """Source dtype.  Python-style values use their inferred NumPy dtype."""

    var tag: UInt8
    """``SCALAR_BOOL`` / ``INT`` / ``UINT`` / ``FLOAT`` / ``COMPLEX`` / ``RAW``."""

    var _bool: Bool
    var _int: Int64
    var _uint: UInt64
    var _float: Float64
    var _complex: ComplexSIMD[DType.float64, 1]
    var _raw_lo: UInt64
    var _raw_hi: UInt64

    def __init__(out self):
        self.dtype = DTypeDesc(DTypeCode.INT64)
        self.tag = SCALAR_INT
        self._bool = False
        self._int = 0
        self._uint = 0
        self._float = 0.0
        self._complex = ComplexSIMD[DType.float64, 1](0.0, 0.0)
        self._raw_lo = 0
        self._raw_hi = 0

    # -- Python-style constructors ---------------------------------------

    @staticmethod
    def from_bool(value: Bool) -> Self:
        var result = Self()
        result.dtype = DTypeDesc(DTypeCode.BOOL)
        result.tag = SCALAR_BOOL
        result._bool = value
        result._raw_lo = UInt64(1) if value else UInt64(0)
        return result^

    @staticmethod
    def from_int(value: Int64) -> Self:
        var result = Self()
        result.dtype = DTypeDesc(DTypeCode.INT64)
        result.tag = SCALAR_INT
        result._int = value
        result._raw_lo = UInt64(bitcast[DType.uint64](value))
        return result^

    @staticmethod
    def from_int(value: Int) -> Self:
        """Host-``Int`` convenience overload (Mojo ``Int`` is 64-bit)."""
        return Self.from_int(Int64(value))

    @staticmethod
    def from_python_big(negative: Bool, magnitude: UInt64) -> Self:
        """Python int that does not fit the int64/uint64 host window.

        ``fill``/``set_item`` treat this as an arbitrary-precision Python int
        (``PyNumber_Long`` then ``safe_pyint_setitem``); ``np.full`` infers
        object dtype, which this project does not support.
        """
        var result = Self()
        result.dtype = DTypeDesc(DTypeCode.INT64)
        result.tag = SCALAR_BIG
        result._bool = negative
        result._uint = magnitude
        result._raw_lo = magnitude
        return result^

    @staticmethod
    def from_uint(value: UInt64) -> Self:
        """Python int from an unsigned host value (int64 if it fits)."""
        var result = Self()
        if value <= INT64_MAX_MAG:
            result.dtype = DTypeDesc(DTypeCode.INT64)
            result.tag = SCALAR_INT
            result._int = Int64(value)
            result._raw_lo = value
        else:
            result.dtype = DTypeDesc(DTypeCode.UINT64)
            result.tag = SCALAR_UINT
            result._uint = value
            result._raw_lo = value
        return result^

    @staticmethod
    def from_python_int(negative: Bool, magnitude: UInt64) -> Self:
        """Construct a Python int from sign + magnitude without overflow."""
        var result = Self()
        if negative:
            result.dtype = DTypeDesc(DTypeCode.INT64)
            result.tag = SCALAR_INT
            var bits = (~magnitude) + UInt64(1)
            result._int = Int64(bitcast[DType.int64](bits))
            result._raw_lo = bits
        elif magnitude <= INT64_MAX_MAG:
            result.dtype = DTypeDesc(DTypeCode.INT64)
            result.tag = SCALAR_INT
            result._int = Int64(magnitude)
            result._raw_lo = magnitude
        else:
            result.dtype = DTypeDesc(DTypeCode.UINT64)
            result.tag = SCALAR_UINT
            result._uint = magnitude
            result._raw_lo = magnitude
        return result^

    @staticmethod
    def from_float(value: Float64) -> Self:
        var result = Self()
        result.dtype = DTypeDesc(DTypeCode.FLOAT64)
        result.tag = SCALAR_FLOAT
        result._float = value
        result._raw_lo = UInt64(bitcast[DType.uint64](value))
        return result^

    @staticmethod
    def from_complex(value: ComplexSIMD[DType.float64, 1]) -> Self:
        var result = Self()
        result.dtype = DTypeDesc(DTypeCode.COMPLEX128)
        result.tag = SCALAR_COMPLEX
        result._complex = value
        result._raw_lo = UInt64(bitcast[DType.uint64](value.re))
        result._raw_hi = UInt64(bitcast[DType.uint64](value.im))
        return result^

    # -- typed (raw) constructors ----------------------------------------

    @staticmethod
    def from_scalar[dt: DType](value: Scalar[dt]) -> Self:
        var result = Self()
        result.dtype = DTypeDesc(dtype_code_of_scalar[dt]())
        result.tag = SCALAR_RAW
        result._raw_lo = _bits_of_scalar[dt](value)
        result._raw_hi = 0
        comptime if dt == DType.bool:
            result._bool = value.cast[DType.uint8]() != 0
        elif dt == DType.int8:
            result._int = Int64(bitcast[DType.int8](UInt8(result._raw_lo)))
        elif dt == DType.uint8:
            result._uint = UInt64(UInt8(result._raw_lo))
        elif dt == DType.int16:
            result._int = Int64(bitcast[DType.int16](UInt16(result._raw_lo)))
        elif dt == DType.uint16:
            result._uint = UInt64(UInt16(result._raw_lo))
        elif dt == DType.int32:
            result._int = Int64(bitcast[DType.int32](UInt32(result._raw_lo)))
        elif dt == DType.uint32:
            result._uint = UInt64(UInt32(result._raw_lo))
        elif dt == DType.int64:
            result._int = Int64(bitcast[DType.int64](result._raw_lo))
        elif dt == DType.uint64:
            result._uint = result._raw_lo
        elif dt == DType.float16:
            result._float = Float64(
                bitcast[DType.float16](UInt16(result._raw_lo))
            )
        elif dt == DType.float32:
            result._float = Float64(
                bitcast[DType.float32](UInt32(result._raw_lo))
            )
        else:
            result._float = Float64(bitcast[DType.float64](result._raw_lo))
        return result^

    @staticmethod
    def from_complex_scalar[dt: DType](value: ComplexSIMD[dt, 1]) -> Self:
        var result = Self()
        comptime if dt == DType.float32:
            result.dtype = DTypeDesc(DTypeCode.COMPLEX64)
            var re_bits = UInt64(bitcast[DType.uint32](value.re))
            var im_bits = UInt64(bitcast[DType.uint32](value.im))
            result._raw_lo = re_bits | (im_bits << 32)
            result._complex = ComplexSIMD[DType.float64, 1](
                Float64(value.re), Float64(value.im)
            )
        else:
            result.dtype = DTypeDesc(DTypeCode.COMPLEX128)
            result._raw_lo = UInt64(bitcast[DType.uint64](value.re))
            result._raw_hi = UInt64(bitcast[DType.uint64](value.im))
            result._complex = ComplexSIMD[DType.float64, 1](
                Float64(value.re), Float64(value.im)
            )
        result.tag = SCALAR_RAW
        return result^

    @staticmethod
    def raw_from_bits(dtype: DTypeDesc, lo: UInt64, hi: UInt64) -> Self:
        var result = Self()
        result.dtype = dtype
        result.tag = SCALAR_RAW
        result._raw_lo = lo
        result._raw_hi = hi
        if dtype.code == DTypeCode.BOOL:
            result._bool = lo != 0
        elif dtype.code == DTypeCode.INT8:
            result._int = Int64(bitcast[DType.int8](UInt8(lo)))
        elif dtype.code == DTypeCode.UINT8:
            result._uint = UInt64(UInt8(lo))
        elif dtype.code == DTypeCode.INT16:
            result._int = Int64(bitcast[DType.int16](UInt16(lo)))
        elif dtype.code == DTypeCode.UINT16:
            result._uint = UInt64(UInt16(lo))
        elif dtype.code == DTypeCode.INT32:
            result._int = Int64(bitcast[DType.int32](UInt32(lo)))
        elif dtype.code == DTypeCode.UINT32:
            result._uint = UInt64(UInt32(lo))
        elif dtype.code == DTypeCode.INT64:
            result._int = Int64(bitcast[DType.int64](lo))
        elif dtype.code == DTypeCode.UINT64:
            result._uint = lo
        elif dtype.code == DTypeCode.FLOAT16:
            result._float = Float64(bitcast[DType.float16](UInt16(lo)))
        elif dtype.code == DTypeCode.FLOAT32:
            result._float = Float64(bitcast[DType.float32](UInt32(lo)))
        elif dtype.code == DTypeCode.FLOAT64:
            result._float = Float64(bitcast[DType.float64](lo))
        elif dtype.code == DTypeCode.COMPLEX64:
            result._complex = ComplexSIMD[DType.float64, 1](
                Float64(bitcast[DType.float32](UInt32(lo))),
                Float64(bitcast[DType.float32](UInt32(lo >> 32))),
            )
        else:
            result._complex = ComplexSIMD[DType.float64, 1](
                Float64(bitcast[DType.float64](lo)),
                Float64(bitcast[DType.float64](hi)),
            )
        return result^

    # -- accessors --------------------------------------------------------

    def is_raw(self) -> Bool:
        return self.tag == SCALAR_RAW

    def as_bool(self) -> Bool:
        return _truthy(self)

    def as_int64(self) -> Int64:
        return self._int

    def as_uint64(self) -> UInt64:
        return self._uint

    def as_float64(self) -> Float64:
        return self._float

    def as_complex128(self) -> ComplexSIMD[DType.float64, 1]:
        return self._complex

    def as_complex64(self) -> ComplexSIMD[DType.float32, 1]:
        return ComplexSIMD[DType.float32, 1](
            Scalar[DType.float32](self._complex.re),
            Scalar[DType.float32](self._complex.im),
        )

    def raw_lo(self) -> UInt64:
        return self._raw_lo

    def raw_hi(self) -> UInt64:
        return self._raw_hi


def _value_kind(value: ScalarValue) -> UInt8:
    """Effective scalar kind (maps RAW values through their dtype)."""
    if value.tag != SCALAR_RAW:
        return value.tag
    if is_boolean(value.dtype.code):
        return SCALAR_BOOL
    if is_signed(value.dtype.code):
        return SCALAR_INT
    if is_unsigned(value.dtype.code):
        return SCALAR_UINT
    if is_float(value.dtype.code):
        return SCALAR_FLOAT
    return SCALAR_COMPLEX


def _truthy(value: ScalarValue) -> Bool:
    var kind = _value_kind(value)
    if kind == SCALAR_BOOL:
        return value._bool
    if kind == SCALAR_INT:
        return value._int != 0
    if kind == SCALAR_UINT:
        return value._uint != 0
    if kind == SCALAR_BIG:
        return value._uint != 0
    if kind == SCALAR_FLOAT:
        return value._float != 0.0
    return value._complex.re != 0.0 or value._complex.im != 0.0


def python_from_raw(value: ScalarValue) -> ScalarValue:
    """Convert a RAW typed scalar to the Python scalar NumPy ``item()`` returns.
    """
    if value.tag != SCALAR_RAW:
        return value
    var code = value.dtype.code
    if is_boolean(code):
        return ScalarValue.from_bool(value._bool)
    if is_signed(code):
        return ScalarValue.from_int(value._int)
    if is_unsigned(code):
        return ScalarValue.from_uint(value._uint)
    if is_float(code):
        return ScalarValue.from_float(value._float)
    return ScalarValue.from_complex(value._complex)


# ---------------------------------------------------------------------------
# Scalar byte load/store (unaligned-safe)
# ---------------------------------------------------------------------------


@always_inline
def _load_uint_le(
    ptr: Pointer[UInt8, MutUntrackedOrigin], byte_offset: Int, nbytes: Int
) -> UInt64:
    var result = UInt64(0)
    for i in range(nbytes):
        result |= UInt64(ptr.unsafe_load(byte_offset + i)) << UInt64(8 * i)
    return result


@always_inline
def _store_uint_le(
    ptr: Pointer[UInt8, MutUntrackedOrigin],
    byte_offset: Int,
    value: UInt64,
    nbytes: Int,
):
    for i in range(nbytes):
        ptr.unsafe_store(
            byte_offset + i, UInt8((value >> UInt64(8 * i)) & UInt64(0xFF))
        )


@always_inline
def load_scalar[
    dt: DType
](ptr: Pointer[UInt8, MutUntrackedOrigin], byte_offset: Int) -> Scalar[dt]:
    """Load one scalar of dtype ``dt`` from ``ptr + byte_offset``.

    Aligned addresses (the overwhelmingly common case for array storage and
    views with itemsize-multiple offsets) take a single typed load; unaligned
    addresses fall back to byte assembly so ``ALIGNED == False`` views remain
    safe.  Step 15 measured the byte-assembly-only path as the dominant
    scalar-loop cost (8 loads + shifts per float64 element).
    """
    comptime if dt == DType.bool:
        var byte = ptr.unsafe_load(byte_offset)
        return Scalar[dt](UInt8(1) if byte != UInt8(0) else UInt8(0))
    comptime size = Int(size_of[dt]())
    comptime alignment = Int(align_of[dt]())
    if (Int(ptr) + byte_offset) % alignment == 0:
        return ptr.unsafe_bitcast[Scalar[dt]]().unsafe_load(byte_offset // size)
    comptime if dt == DType.int8 or dt == DType.uint8:
        return bitcast[dt](UInt8(_load_uint_le(ptr, byte_offset, 1)))
    elif dt == DType.int16 or dt == DType.uint16:
        return bitcast[dt](UInt16(_load_uint_le(ptr, byte_offset, 2)))
    elif dt == DType.int32 or dt == DType.uint32:
        return bitcast[dt](UInt32(_load_uint_le(ptr, byte_offset, 4)))
    elif dt == DType.int64 or dt == DType.uint64:
        return bitcast[dt](_load_uint_le(ptr, byte_offset, 8))
    elif dt == DType.float16:
        return bitcast[dt](UInt16(_load_uint_le(ptr, byte_offset, 2)))
    elif dt == DType.float32:
        return bitcast[dt](UInt32(_load_uint_le(ptr, byte_offset, 4)))
    else:
        return bitcast[dt](_load_uint_le(ptr, byte_offset, 8))


@always_inline
def store_scalar[
    dt: DType
](
    ptr: Pointer[UInt8, MutUntrackedOrigin],
    byte_offset: Int,
    value: Scalar[dt],
):
    """Store one scalar of dtype ``dt`` at ``ptr + byte_offset``.

    Mirrors :func:`load_scalar`: aligned stores use one typed store, unaligned
    stores keep the byte-safe fallback.
    """
    comptime if dt == DType.bool:
        var byte = value.cast[DType.uint8]()
        ptr.unsafe_store(
            byte_offset,
            UInt8(1) if byte != UInt8(0) else UInt8(0),
        )
        return
    comptime size = Int(size_of[dt]())
    comptime alignment = Int(align_of[dt]())
    if (Int(ptr) + byte_offset) % alignment == 0:
        ptr.unsafe_bitcast[Scalar[dt]]().unsafe_store(
            byte_offset // size, value
        )
    else:
        comptime if dt == DType.int8 or dt == DType.uint8:
            _store_uint_le(ptr, byte_offset, _bits_of_scalar[dt](value), 1)
        elif dt == DType.int16 or dt == DType.uint16:
            _store_uint_le(ptr, byte_offset, _bits_of_scalar[dt](value), 2)
        elif dt == DType.int32 or dt == DType.uint32:
            _store_uint_le(ptr, byte_offset, _bits_of_scalar[dt](value), 4)
        elif dt == DType.float16:
            _store_uint_le(ptr, byte_offset, _bits_of_scalar[dt](value), 2)
        elif (
            dt == DType.int64
            or dt == DType.uint64
            or dt == DType.float32
            or dt == DType.float64
        ):
            _store_uint_le(
                ptr,
                byte_offset,
                _bits_of_scalar[dt](value),
                8 if dt != DType.float32 else 4,
            )
        else:
            _store_uint_le(ptr, byte_offset, _bits_of_scalar[dt](value), 8)


@always_inline
def load_complex_scalar[
    dt: DType
](ptr: Pointer[UInt8, MutUntrackedOrigin], byte_offset: Int) -> ComplexSIMD[
    dt, 1
]:
    """Load a complex scalar whose component dtype is ``float32``/``float64``.

    Aligned component addresses use two typed loads; unaligned views keep the
    byte-assembly fallback.
    """
    comptime size = Int(size_of[dt]())
    comptime alignment = Int(align_of[dt]())
    if (Int(ptr) + byte_offset) % alignment == 0:
        var typed = ptr.unsafe_bitcast[Scalar[dt]]()
        var index = byte_offset // size
        return ComplexSIMD[dt, 1](
            typed.unsafe_load(index), typed.unsafe_load(index + 1)
        )
    comptime if dt == DType.float32:
        var re = bitcast[DType.float32](
            UInt32(_load_uint_le(ptr, byte_offset, 4))
        )
        var im = bitcast[DType.float32](
            UInt32(_load_uint_le(ptr, byte_offset + 4, 4))
        )
        return ComplexSIMD[dt, 1](Scalar[dt](re), Scalar[dt](im))
    else:
        var re = bitcast[DType.float64](_load_uint_le(ptr, byte_offset, 8))
        var im = bitcast[DType.float64](_load_uint_le(ptr, byte_offset + 8, 8))
        return ComplexSIMD[dt, 1](Scalar[dt](re), Scalar[dt](im))


@always_inline
def store_complex_scalar[
    dt: DType
](
    ptr: Pointer[UInt8, MutUntrackedOrigin],
    byte_offset: Int,
    value: ComplexSIMD[dt, 1],
):
    """Store a complex scalar whose component dtype is ``float32``/``float64``.
    """
    comptime size = Int(size_of[dt]())
    comptime alignment = Int(align_of[dt]())
    if (Int(ptr) + byte_offset) % alignment == 0:
        var typed = ptr.unsafe_bitcast[Scalar[dt]]()
        var index = byte_offset // size
        typed.unsafe_store(index, value.re)
        typed.unsafe_store(index + 1, value.im)
    else:
        comptime if dt == DType.float32:
            _store_uint_le(
                ptr, byte_offset, UInt64(bitcast[DType.uint32](value.re)), 4
            )
            _store_uint_le(
                ptr, byte_offset + 4, UInt64(bitcast[DType.uint32](value.im)), 4
            )
        else:
            _store_uint_le(
                ptr, byte_offset, UInt64(bitcast[DType.uint64](value.re)), 8
            )
            _store_uint_le(
                ptr, byte_offset + 8, UInt64(bitcast[DType.uint64](value.im)), 8
            )


def load_scalar_value(
    ptr: Pointer[UInt8, MutUntrackedOrigin],
    byte_offset: Int,
    dtype: DTypeDesc,
) -> ScalarValue:
    """Load one element of runtime dtype ``dtype`` as a RAW ScalarValue."""
    var lo: UInt64
    var hi = UInt64(0)
    var code = dtype.code
    if (
        code == DTypeCode.BOOL
        or code == DTypeCode.INT8
        or code == DTypeCode.UINT8
    ):
        lo = _load_uint_le(ptr, byte_offset, 1)
    elif (
        code == DTypeCode.INT16
        or code == DTypeCode.UINT16
        or code == DTypeCode.FLOAT16
    ):
        lo = _load_uint_le(ptr, byte_offset, 2)
    elif (
        code == DTypeCode.INT32
        or code == DTypeCode.UINT32
        or code == DTypeCode.FLOAT32
    ):
        lo = _load_uint_le(ptr, byte_offset, 4)
    elif (
        code == DTypeCode.INT64
        or code == DTypeCode.UINT64
        or code == DTypeCode.FLOAT64
    ):
        lo = _load_uint_le(ptr, byte_offset, 8)
    elif code == DTypeCode.COMPLEX64:
        lo = _load_uint_le(ptr, byte_offset, 8)
    else:
        lo = _load_uint_le(ptr, byte_offset, 8)
        hi = _load_uint_le(ptr, byte_offset + 8, 8)
    return ScalarValue.raw_from_bits(dtype, lo, hi)


def store_scalar_value(
    ptr: Pointer[UInt8, MutUntrackedOrigin],
    byte_offset: Int,
    dtype: DTypeDesc,
    value: ScalarValue,
):
    """Store a ScalarValue as runtime dtype ``dtype``.

    If the value already has ``dtype`` and is RAW, its exact bit pattern is
    written (preserving NaN payloads and -0.0).  Otherwise the value is
    raw-cast to ``dtype`` first.
    """
    var stored = value
    if stored.dtype != dtype or stored.tag != SCALAR_RAW:
        stored = cast_raw(stored, dtype)
    var code = dtype.code
    if (
        code == DTypeCode.BOOL
        or code == DTypeCode.INT8
        or code == DTypeCode.UINT8
    ):
        _store_uint_le(ptr, byte_offset, stored._raw_lo, 1)
    elif (
        code == DTypeCode.INT16
        or code == DTypeCode.UINT16
        or code == DTypeCode.FLOAT16
    ):
        _store_uint_le(ptr, byte_offset, stored._raw_lo, 2)
    elif (
        code == DTypeCode.INT32
        or code == DTypeCode.UINT32
        or code == DTypeCode.FLOAT32
    ):
        _store_uint_le(ptr, byte_offset, stored._raw_lo, 4)
    elif (
        code == DTypeCode.INT64
        or code == DTypeCode.UINT64
        or code == DTypeCode.FLOAT64
        or code == DTypeCode.COMPLEX64
    ):
        _store_uint_le(ptr, byte_offset, stored._raw_lo, 8)
    else:
        _store_uint_le(ptr, byte_offset, stored._raw_lo, 8)
        _store_uint_le(ptr, byte_offset + 8, stored._raw_hi, 8)


# ---------------------------------------------------------------------------
# Raw unsafe casts (NumPy copyto(casting='unsafe') semantics)
# ---------------------------------------------------------------------------


@always_inline
def _cvt_i32(x: Float64) -> Int32:
    """x86-64 ``cvttsd2si`` to 32 bits, including NaN/out-of-range -> INT_MIN.
    """
    if x != x:
        return Int32(-2147483648)
    if x < -2147483648.0 or x >= 2147483648.0:
        return Int32(-2147483648)
    return Int32(x)


@always_inline
def _cvt_i64(x: Float64) -> Int64:
    """x86-64 ``cvttsd2si`` to 64 bits, including NaN/out-of-range -> INT64_MIN.
    """
    if x != x:
        return Int64(-9223372036854775807) - Int64(1)
    if x < -9223372036854775808.0 or x >= 9223372036854775808.0:
        return Int64(-9223372036854775807) - Int64(1)
    return Int64(x)


@always_inline
def _cvt_u32(x: Float64) -> UInt32:
    """x86-64 ``float -> uint32`` scalar conversion.

    GCC/Clang lower ``(uint32_t)x`` to a signed 64-bit ``cvttsd2si`` followed
    by truncation: large finite values keep their low 32 bits, while NaN,
    infinities and values outside the signed 64-bit range all become zero
    (the low bits of ``INT64_MIN``).
    """
    return UInt32(UInt64(bitcast[DType.uint64](_cvt_i64(x))))


@always_inline
def _cvt_u64(x: Float64) -> UInt64:
    """x86-64 float64 -> uint64 conversion (the two-branch cvttsd2si sequence).
    """
    if x >= 9223372036854775808.0:
        var low = _cvt_i64(x - 9223372036854775808.0)
        return UInt64(bitcast[DType.uint64](low)) + UInt64(9223372036854775808)
    return UInt64(bitcast[DType.uint64](_cvt_i64(x)))


def _to_i32_bits(value: ScalarValue) -> UInt32:
    var kind = _value_kind(value)
    if kind == SCALAR_BOOL:
        return UInt32(1) if value._bool else UInt32(0)
    if kind == SCALAR_INT:
        return UInt32(UInt64(bitcast[DType.uint64](value._int)))
    if kind == SCALAR_UINT:
        return UInt32(value._uint)
    if kind == SCALAR_FLOAT:
        return UInt32(bitcast[DType.uint32](_cvt_i32(value._float)))
    return UInt32(bitcast[DType.uint32](_cvt_i32(value._complex.re)))


def _to_i64_bits(value: ScalarValue) -> UInt64:
    var kind = _value_kind(value)
    if kind == SCALAR_BOOL:
        return UInt64(1) if value._bool else UInt64(0)
    if kind == SCALAR_INT:
        return UInt64(bitcast[DType.uint64](value._int))
    if kind == SCALAR_UINT:
        return value._uint
    if kind == SCALAR_FLOAT:
        return UInt64(bitcast[DType.uint64](_cvt_i64(value._float)))
    return UInt64(bitcast[DType.uint64](_cvt_i64(value._complex.re)))


def _to_u64_bits(value: ScalarValue) -> UInt64:
    var kind = _value_kind(value)
    if kind == SCALAR_BOOL:
        return UInt64(1) if value._bool else UInt64(0)
    if kind == SCALAR_INT:
        return UInt64(bitcast[DType.uint64](value._int))
    if kind == SCALAR_UINT:
        return value._uint
    if kind == SCALAR_FLOAT:
        return _cvt_u64(value._float)
    return _cvt_u64(value._complex.re)


def _to_f16(value: ScalarValue) -> Scalar[DType.float16]:
    var kind = _value_kind(value)
    if kind == SCALAR_BOOL:
        return Scalar[DType.float16](
            Scalar[DType.float32](Float64(1.0) if value._bool else Float64(0.0))
        )
    if kind == SCALAR_INT:
        return Scalar[DType.float16](Scalar[DType.float32](value._int))
    if kind == SCALAR_UINT:
        return Scalar[DType.float16](Scalar[DType.float32](value._uint))
    if kind == SCALAR_FLOAT:
        return Scalar[DType.float16](value._float)
    return Scalar[DType.float16](value._complex.re)


def _to_f32(value: ScalarValue) -> Scalar[DType.float32]:
    var kind = _value_kind(value)
    if kind == SCALAR_BOOL:
        return Scalar[DType.float32](
            Float64(1.0) if value._bool else Float64(0.0)
        )
    if kind == SCALAR_INT:
        return Scalar[DType.float32](value._int)
    if kind == SCALAR_UINT:
        return Scalar[DType.float32](value._uint)
    if kind == SCALAR_FLOAT:
        return Scalar[DType.float32](value._float)
    return Scalar[DType.float32](value._complex.re)


def _to_f64(value: ScalarValue) -> Float64:
    var kind = _value_kind(value)
    if kind == SCALAR_BOOL:
        return Float64(1.0) if value._bool else Float64(0.0)
    if kind == SCALAR_INT:
        return Float64(value._int)
    if kind == SCALAR_UINT:
        return Float64(value._uint)
    if kind == SCALAR_FLOAT:
        return value._float
    return value._complex.re


def _to_complex64(
    value: ScalarValue,
) -> ComplexSIMD[DType.float32, 1]:
    var kind = _value_kind(value)
    if kind == SCALAR_COMPLEX:
        return ComplexSIMD[DType.float32, 1](
            Scalar[DType.float32](value._complex.re),
            Scalar[DType.float32](value._complex.im),
        )
    return ComplexSIMD[DType.float32, 1](
        _to_f32(value), Scalar[DType.float32](Float64(0.0))
    )


def _to_complex128(
    value: ScalarValue,
) -> ComplexSIMD[DType.float64, 1]:
    var kind = _value_kind(value)
    if kind == SCALAR_COMPLEX:
        return value._complex
    return ComplexSIMD[DType.float64, 1](_to_f64(value), Float64(0.0))


def cast_raw(value: ScalarValue, dst: DTypeDesc) -> ScalarValue:
    """NumPy ``copyto(..., casting='unsafe')`` scalar conversion."""
    if value.tag == SCALAR_RAW and value.dtype == dst:
        return ScalarValue.raw_from_bits(dst, value._raw_lo, value._raw_hi)

    var code = dst.code
    if code == DTypeCode.BOOL:
        return ScalarValue.raw_from_bits(
            dst, UInt64(1) if _truthy(value) else UInt64(0), 0
        )
    if code == DTypeCode.INT8:
        return ScalarValue.raw_from_bits(
            dst, UInt64(UInt8(_to_i32_bits(value))), 0
        )
    if code == DTypeCode.UINT8:
        return ScalarValue.raw_from_bits(
            dst, UInt64(UInt8(_to_i32_bits(value))), 0
        )
    if code == DTypeCode.INT16:
        return ScalarValue.raw_from_bits(
            dst, UInt64(UInt16(_to_i32_bits(value))), 0
        )
    if code == DTypeCode.UINT16:
        return ScalarValue.raw_from_bits(
            dst, UInt64(UInt16(_to_i32_bits(value))), 0
        )
    if code == DTypeCode.INT32:
        return ScalarValue.raw_from_bits(dst, UInt64(_to_i32_bits(value)), 0)
    if code == DTypeCode.UINT32:
        var kind = _value_kind(value)
        var bits: UInt32
        if kind == SCALAR_BOOL:
            bits = UInt32(1) if value._bool else UInt32(0)
        elif kind == SCALAR_INT:
            bits = UInt32(UInt64(bitcast[DType.uint64](value._int)))
        elif kind == SCALAR_UINT:
            bits = UInt32(value._uint)
        elif kind == SCALAR_FLOAT:
            bits = _cvt_u32(value._float)
        else:
            bits = _cvt_u32(value._complex.re)
        return ScalarValue.raw_from_bits(dst, UInt64(bits), 0)
    if code == DTypeCode.INT64:
        return ScalarValue.raw_from_bits(dst, _to_i64_bits(value), 0)
    if code == DTypeCode.UINT64:
        return ScalarValue.raw_from_bits(dst, _to_u64_bits(value), 0)
    if code == DTypeCode.FLOAT16:
        return ScalarValue.raw_from_bits(
            dst, UInt64(bitcast[DType.uint16](_to_f16(value))), 0
        )
    if code == DTypeCode.FLOAT32:
        return ScalarValue.raw_from_bits(
            dst, UInt64(bitcast[DType.uint32](_to_f32(value))), 0
        )
    if code == DTypeCode.FLOAT64:
        return ScalarValue.raw_from_bits(
            dst, UInt64(bitcast[DType.uint64](_to_f64(value))), 0
        )
    if code == DTypeCode.COMPLEX64:
        var c64 = _to_complex64(value)
        var lo = UInt64(bitcast[DType.uint32](c64.re)) | (
            UInt64(bitcast[DType.uint32](c64.im)) << 32
        )
        return ScalarValue.raw_from_bits(dst, lo, 0)
    var c128 = _to_complex128(value)
    return ScalarValue.raw_from_bits(
        dst,
        UInt64(bitcast[DType.uint64](c128.re)),
        UInt64(bitcast[DType.uint64](c128.im)),
    )


# ---------------------------------------------------------------------------
# PyArray_Pack conversion (fill / setitem semantics)
# ---------------------------------------------------------------------------


@always_inline
def _positive_float_to_u64(x: Float64) -> UInt64:
    """Truncate ``x`` in ``[0, 2**64)`` to an unsigned integer."""
    if x < 9223372036854775808.0:
        return UInt64(Int64(x))
    return _cvt_u64(x)


def _py_int_from_float(x: Float64) raises -> Tuple[Bool, UInt64, Bool]:
    """Python ``int(float)`` as ``(negative, magnitude, too_big)``.

    CPython builds an arbitrary-precision integer, so the destination dtype
    (not this conversion) decides whether the result is in range.  Magnitudes
    at or above ``2**64`` are saturated with ``too_big == True`` because every
    NumPy destination rejects them with the same C-long overflow error.
    """
    if x != x:
        raise Error("ValueError: cannot convert float NaN to integer")
    if x > 1.7976931348623157e308 or x < -1.7976931348623157e308:
        raise Error("OverflowError: cannot convert float infinity to integer")
    if x >= 18446744073709551616.0 or x <= -18446744073709551616.0:
        return (x < 0.0, UInt64(0), True)
    if x < 0.0:
        return (True, _positive_float_to_u64(-x), False)
    return (False, _positive_float_to_u64(x), False)


def _python_int_parts(
    value: ScalarValue,
) raises -> Tuple[Bool, UInt64, Bool]:
    """Python ``int(value)`` then ``(negative, magnitude, too_big)``."""
    var kind = _value_kind(value)
    if kind == SCALAR_BOOL:
        return (False, UInt64(1) if value._bool else UInt64(0), False)
    if kind == SCALAR_INT:
        var parts = _int_magnitude(value._int)
        return (parts[0], parts[1], False)
    if kind == SCALAR_UINT:
        return (False, value._uint, False)
    if kind == SCALAR_BIG:
        return (value._bool, value._uint, False)
    if kind == SCALAR_FLOAT:
        return _py_int_from_float(value._float)
    raise Error(
        "TypeError: int() argument must be a string, a bytes-like object or a"
        " real number, not 'complex'"
    )


def _raw_long_parts(
    value: ScalarValue,
) raises -> Tuple[Bool, UInt64, Bool]:
    """NumPy scalar -> Python int path used by signed-integer destinations."""
    var kind = _value_kind(value)
    if kind == SCALAR_BOOL:
        return (False, UInt64(1) if value._bool else UInt64(0), False)
    if kind == SCALAR_INT:
        var parts = _int_magnitude(value._int)
        return (parts[0], parts[1], False)
    if kind == SCALAR_UINT:
        return (False, value._uint, False)
    if kind == SCALAR_BIG:
        return (value._bool, value._uint, False)
    if kind == SCALAR_FLOAT:
        return _py_int_from_float(value._float)
    return _py_int_from_float(value._complex.re)


def _python_float_value(value: ScalarValue) raises -> Float64:
    var kind = _value_kind(value)
    if kind == SCALAR_BOOL:
        return Float64(1.0) if value._bool else Float64(0.0)
    if kind == SCALAR_INT:
        return Float64(value._int)
    if kind == SCALAR_UINT:
        return Float64(value._uint)
    if kind == SCALAR_BIG:
        var magnitude = Float64(value._uint)
        return -magnitude if value._bool else magnitude
    if kind == SCALAR_FLOAT:
        return value._float
    raise Error(
        "TypeError: float() argument must be a string or a real number, not"
        " 'complex'"
    )


def safe_pyint_setitem(
    code: DTypeCode, negative: Bool, magnitude: UInt64, too_big: Bool
) raises -> ScalarValue:
    """Exact ``safe_pyint_setitem`` behavior for a Python int destination."""
    var dst = DTypeDesc(code)
    if too_big:
        _raise_c_long()
    if is_boolean(code):
        return ScalarValue.raw_from_bits(
            dst, UInt64(1) if magnitude != 0 else UInt64(0), 0
        )

    if is_signed(code):
        if negative:
            if magnitude > INT64_MIN_MAG:
                _raise_c_long()
            if magnitude > _signed_min_mag(code):
                _raise_int_bounds(code, True, magnitude)
            return ScalarValue.raw_from_bits(dst, (~magnitude) + UInt64(1), 0)
        if magnitude > INT64_MAX_MAG:
            _raise_c_long()
        if magnitude > _signed_max_mag(code):
            _raise_int_bounds(code, False, magnitude)
        return ScalarValue.raw_from_bits(dst, magnitude, 0)

    if code == DTypeCode.UINT8 or code == DTypeCode.UINT16:
        if negative:
            if magnitude > INT64_MIN_MAG:
                _raise_c_long()
            _raise_int_bounds(code, True, magnitude)
        if magnitude > INT64_MAX_MAG:
            _raise_c_long()
        if magnitude > _unsigned_max_mag(code):
            _raise_int_bounds(code, False, magnitude)
        return ScalarValue.raw_from_bits(dst, magnitude, 0)

    if code == DTypeCode.UINT32:
        if negative:
            if magnitude > INT64_MIN_MAG:
                _raise_c_long()
            _raise_int_bounds(code, True, magnitude)
        if magnitude > _unsigned_max_mag(code):
            _raise_int_bounds(code, False, magnitude)
        return ScalarValue.raw_from_bits(dst, magnitude, 0)

    # uint64
    if negative:
        if magnitude > INT64_MIN_MAG:
            _raise_c_long()
        _raise_int_bounds(code, True, magnitude)
    return ScalarValue.raw_from_bits(dst, magnitude, 0)


def convert_fill(value: ScalarValue, dst: DTypeDesc) raises -> ScalarValue:
    """Convert ``value`` for ``ndarray.fill`` / ``a[index] = value``."""
    if value.tag == SCALAR_RAW and value.dtype == dst:
        return ScalarValue.raw_from_bits(dst, value._raw_lo, value._raw_hi)

    if value.tag == SCALAR_RAW:
        if is_signed(dst.code):
            var parts = _raw_long_parts(value)
            return safe_pyint_setitem(dst.code, parts[0], parts[1], parts[2])
        return cast_raw(value, dst)

    if is_boolean(dst.code):
        return ScalarValue.raw_from_bits(
            dst, UInt64(1) if _truthy(value) else UInt64(0), 0
        )

    if is_signed(dst.code) or is_unsigned(dst.code):
        var parts = _python_int_parts(value)
        return safe_pyint_setitem(dst.code, parts[0], parts[1], parts[2])

    if is_float(dst.code):
        var f = _python_float_value(value)
        if dst.code == DTypeCode.FLOAT16:
            return ScalarValue.raw_from_bits(
                dst,
                UInt64(bitcast[DType.uint16](Scalar[DType.float16](f))),
                0,
            )
        if dst.code == DTypeCode.FLOAT32:
            return ScalarValue.raw_from_bits(
                dst,
                UInt64(bitcast[DType.uint32](Scalar[DType.float32](f))),
                0,
            )
        return ScalarValue.raw_from_bits(
            dst, UInt64(bitcast[DType.uint64](f)), 0
        )

    var re: Float64
    var im: Float64
    if _value_kind(value) == SCALAR_COMPLEX:
        re = value._complex.re
        im = value._complex.im
    else:
        re = _python_float_value(value)
        im = Float64(0.0)
    if dst.code == DTypeCode.COMPLEX64:
        var c64 = ComplexSIMD[DType.float32, 1](
            Scalar[DType.float32](re), Scalar[DType.float32](im)
        )
        var lo = UInt64(bitcast[DType.uint32](c64.re)) | (
            UInt64(bitcast[DType.uint32](c64.im)) << 32
        )
        return ScalarValue.raw_from_bits(dst, lo, 0)
    var c128 = ComplexSIMD[DType.float64, 1](re, im)
    return ScalarValue.raw_from_bits(
        dst,
        UInt64(bitcast[DType.uint64](c128.re)),
        UInt64(bitcast[DType.uint64](c128.im)),
    )


def _weak_common(dst: DTypeDesc, tag: UInt8) -> DTypeDesc:
    """Common dtype chosen by ``npy_find_descr_for_scalar`` for Python scalars.
    """
    var kind = tag
    if kind == SCALAR_UINT or kind == SCALAR_BIG:
        kind = SCALAR_INT
    if kind == SCALAR_BOOL:
        return dst
    if kind == SCALAR_INT:
        if is_boolean(dst.code):
            return DTypeDesc(DTypeCode.INT64)
        return dst
    if kind == SCALAR_FLOAT:
        if is_boolean(dst.code) or is_integer(dst.code):
            return DTypeDesc(DTypeCode.FLOAT64)
        return dst
    if is_boolean(dst.code) or is_integer(dst.code) or is_float(dst.code):
        return DTypeDesc(DTypeCode.COMPLEX128)
    return dst


def convert_full(value: ScalarValue, dst: DTypeDesc) raises -> ScalarValue:
    """Convert ``value`` for ``np.full(..., dtype=dst)``."""
    if value.tag == SCALAR_RAW:
        return cast_raw(value, dst)
    var common = _weak_common(dst, value.tag)
    if common == dst:
        return convert_fill(value, dst)
    var packed = convert_fill(value, common)
    return cast_raw(packed, dst)


def infer_full_dtype(value: ScalarValue) raises -> DTypeDesc:
    """Default dtype of ``np.full(shape, value)``."""
    if value.tag == SCALAR_RAW:
        return value.dtype
    if value.tag == SCALAR_BOOL:
        return DTypeDesc(DTypeCode.BOOL)
    if value.tag == SCALAR_INT:
        return DTypeDesc(DTypeCode.INT64)
    if value.tag == SCALAR_UINT:
        return DTypeDesc(DTypeCode.UINT64)
    if value.tag == SCALAR_BIG:
        raise Error(
            "TypeError: np.full would infer object dtype for this Python int;"
            " object arrays are outside Step 04 scope"
        )
    if value.tag == SCALAR_FLOAT:
        return DTypeDesc(DTypeCode.FLOAT64)
    return DTypeDesc(DTypeCode.COMPLEX128)


# ---------------------------------------------------------------------------
# Nested tolist representation (shape + flat C-order values)
# ---------------------------------------------------------------------------


def _format_scalar(value: ScalarValue) -> String:
    """Python-like repr used by ``NestedList.to_string`` (diagnostics only)."""
    var kind = _value_kind(value)
    if kind == SCALAR_BOOL:
        return "True" if value._bool else "False"
    if kind == SCALAR_INT:
        return String(value._int)
    if kind == SCALAR_UINT:
        return String(value._uint)
    if kind == SCALAR_BIG:
        return String("-", value._uint) if value._bool else String(value._uint)
    if kind == SCALAR_FLOAT:
        return String(value._float)
    return String(value._complex)


def _shape_structure(imm shape: List[Int], axis: Int) -> String:
    if axis >= len(shape):
        return "L"
    var result = String("[")
    for i in range(shape[axis]):
        if i > 0:
            result += ","
        result += _shape_structure(shape, axis + 1)
    result += "]"
    return result^


def _hex_u64(value: UInt64) -> String:
    """Lowercase 16-digit hexadecimal rendering (fixture/debug format)."""
    var digits = String("0123456789abcdef")
    var result = String()
    for i in range(16):
        var shift = UInt64(4 * (15 - i))
        var nibble = Int((value >> shift) & UInt64(0xF))
        result += digits[byte=nibble]
    return result^


def _hex_u64_le(value: UInt64) -> String:
    """16 hex digits in little-endian byte order (``struct.pack('<Q')``).

    Fixture expectations record floating-point bit patterns with Python's
    ``struct.pack("<d", value).hex()``, i.e. least-significant byte first.
    """
    var digits = String("0123456789abcdef")
    var result = String()
    for i in range(8):
        var byte = Int((value >> UInt64(8 * i)) & UInt64(0xFF))
        result += digits[byte=byte >> 4]
        result += digits[byte=byte & 0x0F]
    return result^


def tagged_scalar(value: ScalarValue) -> String:
    """Canonical fixture token for a Python-style scalar.

    ``b:0/1``, ``i:<int>``, ``u:<uint>``, ``f:<16 hex digits>`` and
    ``c:<re hex>,<im hex>``.
    """
    var kind = _value_kind(value)
    if kind == SCALAR_BOOL:
        return String("b:1") if value._bool else String("b:0")
    if kind == SCALAR_INT:
        return String("i:", value._int)
    if kind == SCALAR_UINT:
        return String("u:", value._uint)
    if kind == SCALAR_BIG:
        return String("i:-", value._uint) if value._bool else String(
            "u:", value._uint
        )
    if kind == SCALAR_FLOAT:
        return String(
            "f:", _hex_u64_le(UInt64(bitcast[DType.uint64](value._float)))
        )
    return String(
        "c:",
        _hex_u64_le(UInt64(bitcast[DType.uint64](value._complex.re))),
        ",",
        _hex_u64_le(UInt64(bitcast[DType.uint64](value._complex.im))),
    )


def _tagged_render(
    imm shape: List[Int],
    axis: Int,
    imm values: List[ScalarValue],
    mut cursor: List[Int],
) -> String:
    if axis >= len(shape):
        var index = cursor[0]
        cursor[0] = index + 1
        return tagged_scalar(values[index])
    var result = String("[")
    for i in range(shape[axis]):
        if i > 0:
            result += ","
        result += _tagged_render(shape, axis + 1, values, cursor)
    result += "]"
    return result^


def _shape_render(
    imm shape: List[Int],
    axis: Int,
    imm values: List[ScalarValue],
    mut cursor: List[Int],
) -> String:
    if axis >= len(shape):
        var index = cursor[0]
        cursor[0] = index + 1
        return _format_scalar(values[index])
    var result = String("[")
    for i in range(shape[axis]):
        if i > 0:
            result += ", "
        result += _shape_render(shape, axis + 1, values, cursor)
    result += "]"
    return result^


def _shape_size(imm shape: List[Int], start: Int) -> Int:
    var result = 1
    for i in range(start, len(shape)):
        result *= shape[i]
    return result


struct NestedList(Movable):
    """A compact nested-list result: shape plus flat C-order scalar values.

    ``tolist()`` returns one of these.  It is a nested list semantically; the
    shape/flat representation keeps ownership simple and makes empty shapes
    such as ``(0,)`` and ``(2, 0, 3)`` exact without recursive pointers.
    """

    var _shape: List[Int]
    var _values: List[ScalarValue]

    def __init__(out self, imm shape: List[Int], imm values: List[ScalarValue]):
        self._shape = shape.copy()
        self._values = values.copy()

    def ndim(self) -> Int:
        return len(self._shape)

    def shape(self, axis: Int) -> Int:
        return self._shape[axis]

    def is_scalar(self) -> Bool:
        return len(self._shape) == 0

    def children_count(self) -> Int:
        if len(self._shape) == 0:
            return 0
        return self._shape[0]

    def value(self) -> ScalarValue:
        return self._values[0]

    def child(self, index: Int) -> Self:
        var subshape = List[Int]()
        for axis in range(1, len(self._shape)):
            subshape.append(self._shape[axis])
        var subsize = _shape_size(subshape, 0)
        var start = index * subsize
        var subvalues = List[ScalarValue]()
        for i in range(subsize):
            subvalues.append(self._values[start + i])
        return Self(subshape, subvalues)

    def to_flat_list(self) -> List[ScalarValue]:
        return self._values.copy()

    def structure(self) -> String:
        return _shape_structure(self._shape, 0)

    def to_string(self) -> String:
        var cursor = List[Int](length=1, fill=0)
        return _shape_render(self._shape, 0, self._values, cursor)

    def tagged_string(self) -> String:
        """Canonical fixture token for the whole nested structure."""
        var cursor = List[Int](length=1, fill=0)
        return _tagged_render(self._shape, 0, self._values, cursor)
