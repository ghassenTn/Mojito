"""NumPy ``.npy`` binary engine for ``mojito.io`` (Step V14-3a).

The writer reproduces NumPy 2.5.5 byte-for-byte: sorted header keys
(``descr``, ``fortran_order``, ``shape``), the growth-spaces trick, 64-byte
data alignment, and version 1 unless the header field exceeds 65535 bytes.
The reader accepts versions 1/2/3, little-endian and byte-order-free
descriptors, C and Fortran order, and every one of Mojito's 14 dtypes.

Big-endian, structured, and object descriptors are rejected with tagged errors
(``IO-D8``/``IO-D11``); rank, shape, and byte-count overflow are checked before
any allocation (``IO-D9``).
"""

from std.collections import List
from std.memory import ArcPointer, Pointer

from mojito.array import ALIGNED, NDArray, OWNDATA, WRITEABLE, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.io._file import BinaryFile
from mojito.memory import DEFAULT_ALIGNMENT, Buffer, keep_alive
from mojito.meta import ArrayMeta, ORDER_C, ORDER_F


comptime MAX_HEADER_SIZE = 10000
"""NumPy's ``_MAX_HEADER_SIZE``; larger header fields are rejected."""

comptime GROWTH_AXIS_MAX_DIGITS = 21
"""NumPy's growth-axis digit ceiling for header padding."""

comptime INT_MAX = 0x7FFF_FFFF_FFFF_FFFF
"""Largest ``Int`` value, used for checked shape products."""

comptime PICKLED_MESSAGE = (
    "This file contains pickled (object) data. If you trust the file you can"
    " load it unsafely using the `allow_pickle=` keyword argument or"
    " `pickle.load()`."
)
"""NumPy's default-``allow_pickle=False`` refusal text."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _value_error(message: String) raises:
    """Raise one tagged ``ValueError``."""
    raise Error(String("ValueError: ", message))


def _pickled_error() raises:
    """Raise NumPy's pickled/object-data refusal."""
    raise Error(String("ValueError: ", PICKLED_MESSAGE))


def _bytes_to_string(bytes: List[UInt8]) -> String:
    """Copy an ASCII/UTF-8 byte list into an owned ``String``."""
    if len(bytes) == 0:
        return String()
    var span = Span(unsafe_ptr=bytes.unsafe_ptr(), length=len(bytes))
    var result = String(unsafe_from_utf8=span)
    keep_alive(bytes)
    return result^


def descr_for_code(code: DTypeCode) raises -> String:
    """Return NumPy's ``dtype.str`` descriptor for one Mojito dtype code."""
    if code == DTypeCode.BOOL:
        return "|b1"
    if code == DTypeCode.INT8:
        return "|i1"
    if code == DTypeCode.UINT8:
        return "|u1"
    if code == DTypeCode.INT16:
        return "<i2"
    if code == DTypeCode.UINT16:
        return "<u2"
    if code == DTypeCode.INT32:
        return "<i4"
    if code == DTypeCode.UINT32:
        return "<u4"
    if code == DTypeCode.INT64:
        return "<i8"
    if code == DTypeCode.UINT64:
        return "<u8"
    if code == DTypeCode.FLOAT16:
        return "<f2"
    if code == DTypeCode.FLOAT32:
        return "<f4"
    if code == DTypeCode.FLOAT64:
        return "<f8"
    if code == DTypeCode.COMPLEX64:
        return "<c8"
    if code == DTypeCode.COMPLEX128:
        return "<c16"
    raise Error(String("TypeError: unsupported dtype code ", Int(code.value)))


def code_for_descr(descr: String) raises -> DTypeCode:
    """Map a NumPy descriptor string to a Mojito dtype code.

    Args:
        descr: A descriptor such as ``'<f8'``, ``'|b1'``, or ``'=i4'``.

    Returns:
        The matching dtype code.

    Raises:
        Error: Tagged ``ValueError`` for big-endian, object, structured, or
            unknown descriptors.
    """
    var bytes = descr.as_bytes()
    var n = len(bytes)
    if n < 2:
        _value_error(
            String("descr is not a valid dtype descriptor: '", descr, "'")
        )
    var first = bytes[0]
    if first == UInt8(62):
        _value_error(
            String(
                "big-endian dtype descriptor '",
                descr,
                "' is not supported (IO-D8)",
            )
        )
    if first == UInt8(91) or first == UInt8(40):
        _value_error("structured dtype descriptors are not supported")
    if first == UInt8(60) or first == UInt8(124) or first == UInt8(61):
        pass
    else:
        _value_error(
            String("descr is not a valid dtype descriptor: '", descr, "'")
        )
    var kind = bytes[1]
    if kind == UInt8(79):
        _pickled_error()
    var size = 0
    var digits = 0
    var index = 2
    while index < n:
        var byte = bytes[index]
        if byte < UInt8(48) or byte > UInt8(57):
            _value_error(
                String("descr is not a valid dtype descriptor: '", descr, "'")
            )
        size = size * 10 + Int(byte) - 48
        digits += 1
        index += 1
    if digits == 0:
        _value_error(
            String("descr is not a valid dtype descriptor: '", descr, "'")
        )
    var code = DTypeCode.FLOAT64
    var matched = True
    if kind == UInt8(98) or kind == UInt8(63):
        if size != 1:
            matched = False
        else:
            code = DTypeCode.BOOL
    elif kind == UInt8(105):
        if size == 1:
            code = DTypeCode.INT8
        elif size == 2:
            code = DTypeCode.INT16
        elif size == 4:
            code = DTypeCode.INT32
        elif size == 8:
            code = DTypeCode.INT64
        else:
            matched = False
    elif kind == UInt8(117):
        if size == 1:
            code = DTypeCode.UINT8
        elif size == 2:
            code = DTypeCode.UINT16
        elif size == 4:
            code = DTypeCode.UINT32
        elif size == 8:
            code = DTypeCode.UINT64
        else:
            matched = False
    elif kind == UInt8(102):
        if size == 2:
            code = DTypeCode.FLOAT16
        elif size == 4:
            code = DTypeCode.FLOAT32
        elif size == 8:
            code = DTypeCode.FLOAT64
        else:
            matched = False
    elif kind == UInt8(99):
        if size == 8:
            code = DTypeCode.COMPLEX64
        elif size == 16:
            code = DTypeCode.COMPLEX128
        else:
            matched = False
    else:
        matched = False
    if not matched:
        _value_error(
            String("descr is not a valid dtype descriptor: '", descr, "'")
        )
    if first == UInt8(124) and size > 1:
        _value_error(
            String("descr is not a valid dtype descriptor: '", descr, "'")
        )
    if Int(DTypeDesc(code).itemsize) != size:
        _value_error(
            String("descr is not a valid dtype descriptor: '", descr, "'")
        )
    return code^


def _array_shape(a: NDArray) -> List[Int]:
    """Copy an array's shape into a ``List[Int]``."""
    var shape = List[Int]()
    for i in range(a.ndim()):
        shape.append(a.shape(i))
    return shape^


def _shape_repr(imm shape: List[Int]) -> String:
    """Format a shape exactly like Python's ``repr(tuple)``."""
    if len(shape) == 0:
        return "()"
    if len(shape) == 1:
        return String("(", shape[0], ",)")
    var result = String("(")
    for i in range(len(shape)):
        result += String(shape[i])
        if i + 1 < len(shape):
            result += ", "
    result += ")"
    return result^


def _checked_count(imm shape: List[Int]) raises -> Int:
    """Return ``product(shape)`` with non-negativity and overflow checks."""
    var count = 1
    for i in range(len(shape)):
        var extent = shape[i]
        if extent < 0:
            _value_error(String("shape is not valid: negative extent ", extent))
        if extent == 0:
            count = 0
        elif count > 0:
            if count > INT_MAX // extent:
                _value_error("array byte count overflows Int")
            count *= extent
    return count


def _checked_nbytes(imm shape: List[Int], code: DTypeCode) raises -> Int:
    """Return ``product(shape) * itemsize`` with overflow checks."""
    var count = _checked_count(shape)
    var itemsize = Int(DTypeDesc(code).itemsize)
    if count > 0 and count > INT_MAX // itemsize:
        _value_error("array byte count overflows Int")
    return count * itemsize


# ---------------------------------------------------------------------------
# Header parsing
# ---------------------------------------------------------------------------


struct _NpyHeader(Movable):
    """Parsed ``.npy`` header plus the absolute data offset."""

    var code: DTypeCode
    """Element dtype."""

    var shape: List[Int]
    """Array extents."""

    var fortran: Bool
    """``True`` when the payload is Fortran ordered."""

    var data_offset: Int
    """Absolute byte offset of the first payload byte."""

    def __init__(out self):
        """Create an empty header (parser fills every field)."""
        self.code = DTypeCode.FLOAT64
        self.shape = List[Int]()
        self.fortran = False
        self.data_offset = 0


def _skip_ws(data: List[UInt8], mut index: Int):
    """Advance past ASCII whitespace."""
    var n = len(data)
    while index < n:
        var byte = data[index]
        if (
            byte == UInt8(32)
            or byte == UInt8(9)
            or byte == UInt8(10)
            or byte == UInt8(13)
        ):
            index += 1
        else:
            break


def _parse_quoted(data: List[UInt8], mut index: Int) raises -> String:
    """Parse a single- or double-quoted ASCII string literal."""
    _skip_ws(data, index)
    if index >= len(data):
        _value_error("Cannot parse header: unterminated string")
    var quote = data[index]
    if quote != UInt8(39) and quote != UInt8(34):
        _value_error("Cannot parse header: expected a quoted string")
    index += 1
    var bytes = List[UInt8]()
    while index < len(data):
        var byte = data[index]
        if byte == quote:
            index += 1
            var result = _bytes_to_string(bytes)
            return result^
        bytes.append(byte)
        index += 1
    _value_error("Cannot parse header: unterminated string")
    return String()


def _parse_ident(data: List[UInt8], mut index: Int) raises -> String:
    """Parse a bare identifier (``True``/``False``)."""
    _skip_ws(data, index)
    var bytes = List[UInt8]()
    while index < len(data):
        var byte = data[index]
        var is_alpha = (byte >= UInt8(65) and byte <= UInt8(90)) or (
            byte >= UInt8(97) and byte <= UInt8(122)
        )
        if not is_alpha:
            break
        bytes.append(byte)
        index += 1
    if len(bytes) == 0:
        _value_error("Cannot parse header: expected an identifier")
    var result = _bytes_to_string(bytes)
    return result^


def _parse_int(data: List[UInt8], mut index: Int) raises -> Int:
    """Parse a non-negative decimal integer with overflow checks."""
    _skip_ws(data, index)
    var value = 0
    var digits = 0
    while index < len(data):
        var byte = data[index]
        if byte < UInt8(48) or byte > UInt8(57):
            break
        var digit = Int(byte) - 48
        if value > (INT_MAX - digit) // 10:
            _value_error("shape is not valid: integer overflow")
        value = value * 10 + digit
        digits += 1
        index += 1
    if digits == 0:
        _value_error("shape is not valid: expected an integer")
    return value


def _parse_shape(data: List[UInt8], mut index: Int) raises -> List[Int]:
    """Parse a Python tuple of non-negative integers."""
    _skip_ws(data, index)
    if index >= len(data) or data[index] != UInt8(40):
        _value_error("shape is not valid: expected a tuple")
    index += 1
    var shape = List[Int]()
    _skip_ws(data, index)
    if index < len(data) and data[index] == UInt8(41):
        index += 1
        return shape^
    while True:
        shape.append(_parse_int(data, index))
        _skip_ws(data, index)
        if index >= len(data):
            _value_error("shape is not valid: unterminated tuple")
        var byte = data[index]
        if byte == UInt8(44):
            index += 1
            _skip_ws(data, index)
            if index < len(data) and data[index] == UInt8(41):
                index += 1
                return shape^
            continue
        if byte == UInt8(41):
            index += 1
            return shape^
        _value_error("shape is not valid: expected ',' or ')'")


def parse_npy_header(
    data: List[UInt8], major: Int, data_offset: Int
) raises -> _NpyHeader:
    """Parse the ASCII header field of a ``.npy`` file.

    Args:
        data: Header field bytes (text plus padding and newline).
        major: Format major version (1, 2, or 3).
        data_offset: Absolute offset where the payload begins.

    Returns:
        The parsed header.

    Raises:
        Error: Tagged ``ValueError`` for malformed or unsupported headers.
    """
    var index = 0
    _skip_ws(data, index)
    if index >= len(data) or data[index] != UInt8(123):
        _value_error("Header is not a dictionary")
    index += 1
    var keys = List[String]()
    var descr = String()
    var fortran = False
    var shape = List[Int]()
    while True:
        _skip_ws(data, index)
        if index >= len(data):
            _value_error("Cannot parse header: unterminated dictionary")
        var byte = data[index]
        if byte == UInt8(125):
            index += 1
            break
        if byte == UInt8(44):
            index += 1
            continue
        var key = _parse_quoted(data, index)
        keys.append(key)
        _skip_ws(data, index)
        if index >= len(data) or data[index] != UInt8(58):
            _value_error("Cannot parse header: expected ':'")
        index += 1
        _skip_ws(data, index)
        if key == "descr":
            descr = _parse_quoted(data, index)
        elif key == "fortran_order":
            var ident = _parse_ident(data, index)
            if ident == "True":
                fortran = True
            elif ident == "False":
                fortran = False
            else:
                _value_error(
                    String("fortran_order is not a valid bool: '", ident, "'")
                )
        elif key == "shape":
            shape = _parse_shape(data, index)
        else:
            _value_error("Header does not contain the correct keys")
        _skip_ws(data, index)
        if index < len(data) and data[index] == UInt8(44):
            index += 1
    if len(keys) != 3:
        var listing = String("[")
        for i in range(len(keys)):
            if i > 0:
                listing += ", "
            listing += String("'", keys[i], "'")
        listing += "]"
        _value_error(
            String("Header does not contain the correct keys: ", listing)
        )
    if not (keys[0] == "descr" or keys[1] == "descr" or keys[2] == "descr"):
        _value_error("Header does not contain the correct keys")
    var header = _NpyHeader()
    header.code = code_for_descr(descr)
    header.shape = shape^
    header.fortran = fortran
    header.data_offset = data_offset
    return header^


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def npy_bytes(a: NDArray) raises -> List[UInt8]:
    """Serialize ``a`` as a NumPy ``.npy`` byte stream (exact writer)."""
    var source = a
    var fortran = (not a.flags_c()) and a.flags_f()
    if not a.flags_c() and not a.flags_f():
        source = a.deep_copy(ORDER_C)
    var descr = descr_for_code(source.dtype().code)
    var shape_text = _shape_repr(_array_shape(source))
    var header = String(
        "{'descr': '",
        descr,
        "', 'fortran_order': ",
        "True" if fortran else "False",
        ", 'shape': ",
        shape_text,
        ", }",
    )
    if source.ndim() > 0:
        var growth = source.shape(
            source.ndim() - 1
        ) if fortran else source.shape(0)
        var spaces = GROWTH_AXIS_MAX_DIGITS - String(growth).byte_length()
        for _ in range(max(spaces, 0)):
            header += " "
    var major = 1
    var fmt_size = 2
    var hlen = header.byte_length() + 1
    var padlen = 64 - ((8 + fmt_size + hlen) % 64)
    var field_len = hlen + padlen
    if field_len > 65535:
        major = 2
        fmt_size = 4
        padlen = 64 - ((8 + fmt_size + hlen) % 64)
        field_len = hlen + padlen
    var out = List[UInt8]()
    out.append(UInt8(0x93))
    for byte in "NUMPY".as_bytes():
        out.append(byte)
    out.append(UInt8(major))
    out.append(UInt8(0))
    if major == 1:
        out.append(UInt8(field_len & 0xFF))
        out.append(UInt8((field_len >> 8) & 0xFF))
    else:
        for shift in range(4):
            out.append(UInt8((field_len >> (8 * shift)) & 0xFF))
    for byte in header.as_bytes():
        out.append(byte)
    for _ in range(padlen):
        out.append(UInt8(32))
    out.append(UInt8(10))
    var nbytes = source.nbytes()
    var start = len(out)
    out.resize(start + nbytes, 0)
    if nbytes > 0:
        var src = source.data_ptr()
        var dst = out.unsafe_ptr()
        for i in range(nbytes):
            dst.unsafe_store(start + i, src.unsafe_load(i))
    keep_alive(source)
    keep_alive(out)
    return out^


def write_npy(path: String, a: NDArray, allow_pickle: Bool = False) raises:
    """Write ``a`` to ``path`` (caller has already appended ``.npy``)."""
    _ = allow_pickle
    var payload = npy_bytes(a)
    var file = BinaryFile(path, "w")
    if len(payload) > 0:
        file.write_all(payload.unsafe_ptr(), len(payload))
    file.close()
    keep_alive(payload)


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


def _validate_version(major: Int, minor: Int) raises:
    """Reject format versions other than (1,0)/(2,0)/(3,0)."""
    if minor != 0 or (major < 1 or major > 3):
        raise Error(
            String(
                (
                    "ValueError: we only support format version (1,0), (2,0),"
                    " and (3,0), not ("
                ),
                major,
                ", ",
                minor,
                ")",
            )
        )


def _large_header_error(field_len: Int) raises:
    """Raise NumPy's large-header safety message."""
    raise Error(
        String(
            "ValueError: Header info length (",
            field_len,
            (
                ") is large and may not be safe to load securely.\nTo allow"
                " loading, adjust `max_header_size` or fully trust the `.npy`"
                " file using `allow_pickle=True`.\nFor safety against large"
                " resource use or crashes, sandboxing may be necessary."
            ),
        )
    )


def _magic_ok(prefix: List[UInt8]) -> Bool:
    """Return ``True`` when ``prefix`` starts with ``\\x93NUMPY``."""
    if len(prefix) < 6:
        return False
    if prefix[0] != UInt8(0x93):
        return False
    var text = "NUMPY"
    for i in range(5):
        if prefix[i + 1] != text.as_bytes()[i]:
            return False
    return True


def _allocate_from_header(header: _NpyHeader) raises -> NDArray:
    """Allocate the payload array described by ``header``."""
    if len(header.shape) > 64:
        _value_error(
            String("array rank exceeds MAXDIMS=64: ", len(header.shape))
        )
    var dtype = DTypeDesc(header.code)
    var order = ORDER_F if header.fortran else ORDER_C
    var meta = ArrayMeta.from_shape(header.shape, dtype, order)
    var buffer = Buffer(meta.nbytes(), alignment=DEFAULT_ALIGNMENT)
    var array = NDArray(
        buffer=ArcPointer(buffer^),
        meta=meta^,
        offset=0,
        flags=WRITEABLE | OWNDATA | ALIGNED,
    )
    keep_alive(array)
    return array^


def read_npy_file(path: String, allow_pickle: Bool = False) raises -> NDArray:
    """Read one ``.npy`` file, ignoring trailing bytes (NumPy semantics)."""
    _ = allow_pickle
    var file = BinaryFile(path, "r")
    var size = file.size()
    if size == 0:
        file.close()
        raise Error(String("EOFError: No data left in file"))
    var prefix = file.read_up_to(8)
    if not _magic_ok(prefix):
        file.close()
        _pickled_error()
    if len(prefix) < 8:
        file.close()
        _pickled_error()
    var major = Int(prefix[6])
    var minor = Int(prefix[7])
    _validate_version(major, minor)
    var fmt_size = 2 if major == 1 else 4
    var length_bytes = List[UInt8](length=fmt_size, fill=0)
    file.read_exact(length_bytes.unsafe_ptr(), fmt_size, "array header")
    var field_len = 0
    for i in range(fmt_size):
        field_len |= Int(length_bytes[i]) << (8 * i)
    if field_len > MAX_HEADER_SIZE:
        file.close()
        _large_header_error(field_len)
    var header_bytes = List[UInt8](length=field_len, fill=0)
    file.read_exact(header_bytes.unsafe_ptr(), field_len, "array header")
    var header = parse_npy_header(header_bytes, major, 8 + fmt_size + field_len)
    var array = _allocate_from_header(header)
    var nbytes = array.nbytes()
    if nbytes > 0:
        file.read_exact(array.data_ptr(), nbytes, "array data")
    file.close()
    keep_alive(array)
    return array^


def read_npy_bytes(
    data: List[UInt8], allow_pickle: Bool = False
) raises -> NDArray:
    """Read one in-memory ``.npy`` payload (used by ``.npz`` members)."""
    _ = allow_pickle
    var size = len(data)
    if size == 0:
        raise Error(String("EOFError: No data left in file"))
    var prefix = List[UInt8]()
    for i in range(min(size, 8)):
        prefix.append(data[i])
    if not _magic_ok(prefix):
        _pickled_error()
    if size < 8:
        _pickled_error()
    var major = Int(data[6])
    var minor = Int(data[7])
    _validate_version(major, minor)
    var fmt_size = 2 if major == 1 else 4
    if size < 8 + fmt_size:
        _value_error("EOF: reading array header, expected 0 bytes got 0")
    var field_len = 0
    for i in range(fmt_size):
        field_len |= Int(data[8 + i]) << (8 * i)
    if field_len > MAX_HEADER_SIZE:
        _large_header_error(field_len)
    var header_start = 8 + fmt_size
    if header_start + field_len > size:
        raise Error(
            String(
                "ValueError: EOF: reading array header, expected ",
                field_len,
                " bytes got ",
                size - header_start,
            )
        )
    var header_bytes = List[UInt8]()
    for i in range(field_len):
        header_bytes.append(data[header_start + i])
    var header = parse_npy_header(header_bytes, major, header_start + field_len)
    var array = _allocate_from_header(header)
    var nbytes = array.nbytes()
    if header.data_offset + nbytes > size:
        raise Error(
            String(
                "ValueError: EOF: reading array data, expected ",
                nbytes,
                " bytes got ",
                size - header.data_offset,
            )
        )
    if nbytes > 0:
        var dst = array.data_ptr()
        for i in range(nbytes):
            dst.unsafe_store(i, data[header.data_offset + i])
    keep_alive(array)
    return array^
