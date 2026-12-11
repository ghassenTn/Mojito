"""Minimal ZIP container engine for ``mojito.io`` (Step V14-3b).

Writer: deterministic ZIP32 with a fixed 1980-01-01 DOS timestamp, STORED or
DEFLATED members, CRC-32, and no data descriptors.  Output loads in NumPy
2.5.5 and Python's ``zipfile``; byte identity with NumPy is not a goal
(``IO-D5``).

Reader: ZIP32 and ZIP64 central directories, local headers written with
``force_zip64=True`` (version 45, ``0xFFFFFFFF`` sizes, extra field ``0x0001``),
STORED and DEFLATED members, data descriptors, UTF-8 and ASCII names.  Every
offset and size is validated against the archive length before slicing
(``IO-D6``/``IO-D15``).
"""

from std.collections import List
from std.memory import Pointer

from mojito.io._crc32 import crc32
from mojito.io._deflate import deflate
from mojito.io._file import BinaryFile
from mojito.io._inflate import inflate
from mojito.memory import keep_alive


comptime ZIP_LOCAL_SIG = 0x04034B50
"""Local file header signature ``PK\x03\x04``."""

comptime ZIP_CENTRAL_SIG = 0x02014B50
"""Central directory entry signature ``PK\x01\x02``."""

comptime ZIP_EOCD_SIG = 0x06054B50
"""End-of-central-directory signature ``PK\x05\x06``."""

comptime ZIP64_EOCD_SIG = 0x06064B50
"""ZIP64 end-of-central-directory signature ``PK\x06\x06``."""

comptime ZIP64_LOCATOR_SIG = 0x07064B50
"""ZIP64 end-of-central-directory locator signature ``PK\x06\x07``."""

comptime U32_MAX = 0xFFFF_FFFF
"""ZIP32 sentinel for sizes and offsets."""

comptime U16_MAX = 0xFFFF
"""ZIP32 sentinel for entry counts."""


def _zip_error(message: String) raises:
    """Raise one tagged ``ValueError``."""
    raise Error(String("ValueError: ", message))


def _need(data: List[UInt8], pos: Int, count: Int) raises:
    """Validate that ``[pos, pos+count)`` lies inside ``data``."""
    if pos < 0 or count < 0 or pos > len(data) - count:
        _zip_error("truncated ZIP archive")


def _u16(data: List[UInt8], pos: Int) -> Int:
    """Read a little-endian ``uint16`` (caller checked bounds)."""
    return Int(data[pos]) | (Int(data[pos + 1]) << 8)


def _u32(data: List[UInt8], pos: Int) -> Int:
    """Read a little-endian ``uint32`` (caller checked bounds)."""
    return (
        Int(data[pos])
        | (Int(data[pos + 1]) << 8)
        | (Int(data[pos + 2]) << 16)
        | (Int(data[pos + 3]) << 24)
    )


def _u64(data: List[UInt8], pos: Int) -> Int:
    """Read a little-endian ``uint64`` (caller checked bounds)."""
    var value = 0
    for i in range(8):
        value |= Int(data[pos + i]) << (8 * i)
    return value


def _write_u16(mut file: BinaryFile, value: Int) raises:
    """Append one little-endian ``uint16``."""
    var bytes = List[UInt8](length=2, fill=0)
    bytes[0] = UInt8(value & 0xFF)
    bytes[1] = UInt8((value >> 8) & 0xFF)
    file.write_all(bytes.unsafe_ptr(), 2)


def _write_u32(mut file: BinaryFile, value: Int) raises:
    """Append one little-endian ``uint32``."""
    var bytes = List[UInt8](length=4, fill=0)
    for i in range(4):
        bytes[i] = UInt8((value >> (8 * i)) & 0xFF)
    file.write_all(bytes.unsafe_ptr(), 4)


def _name_is_ascii(name: String) -> Bool:
    """Return ``True`` when every name byte is ASCII."""
    var bytes = name.as_bytes()
    for i in range(len(bytes)):
        if bytes[i] >= UInt8(0x80):
            return False
    return True


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def write_zip(
    path: String,
    names: List[String],
    payloads: List[List[UInt8]],
    compressed: Bool,
) raises:
    """Write one ZIP32 archive with the given members.

    Args:
        path: Destination path (already ending in ``.npz``).
        names: Member names (``.npy`` suffix already appended by the caller).
        payloads: Uncompressed member bytes.
        compressed: Use DEFLATE (method 8) instead of STORED (method 0).

    Raises:
        Error: Tagged ``OverflowError`` when ZIP64 would be required.
    """
    var count = len(names)
    if count != len(payloads):
        _zip_error("savez names and arrays have different lengths")
    if count > U16_MAX:
        raise Error("OverflowError: ZIP64 archives are not written (IO-D5)")
    var file = BinaryFile(path, "w")
    var offsets = List[Int](length=count, fill=0)
    var comp_sizes = List[Int](length=count, fill=0)
    var raw_sizes = List[Int](length=count, fill=0)
    var crcs = List[UInt32](length=count, fill=0)
    var methods = List[Int](length=count, fill=0)
    var packed_list = List[List[UInt8]]()
    for i in range(count):
        var payload = payloads[i].copy()
        var raw_size = len(payload)
        var packed = List[UInt8]()
        var method = 0
        if compressed:
            packed = deflate(payload)
            method = 8
        var comp_size = len(packed) if method == 8 else raw_size
        if raw_size > U32_MAX or comp_size > U32_MAX:
            file.close()
            raise Error("OverflowError: ZIP64 archives are not written (IO-D5)")
        var offset = file.offset
        if offset > U32_MAX:
            file.close()
            raise Error("OverflowError: ZIP64 archives are not written (IO-D5)")
        offsets[i] = offset
        comp_sizes[i] = comp_size
        raw_sizes[i] = raw_size
        crcs[i] = crc32(payload)
        methods[i] = method
        packed_list.append(packed^)
        var name = names[i]
        var name_bytes = name.as_bytes()
        var flags = 0x0000 if _name_is_ascii(name) else 0x0800
        _write_u32(file, ZIP_LOCAL_SIG)
        _write_u16(file, 20)
        _write_u16(file, flags)
        _write_u16(file, method)
        _write_u16(file, 0)
        _write_u16(file, 0x0021)
        _write_u32(file, Int(crcs[i]))
        _write_u32(file, comp_size)
        _write_u32(file, raw_size)
        _write_u16(file, len(name_bytes))
        _write_u16(file, 0)
        if len(name_bytes) > 0:
            file.write_all(name_bytes.unsafe_ptr(), len(name_bytes))
        if method == 8:
            if comp_size > 0:
                file.write_all(packed_list[i].unsafe_ptr(), comp_size)
        elif raw_size > 0:
            file.write_all(payload.unsafe_ptr(), raw_size)
    var central_offset = file.offset
    for i in range(count):
        var name = names[i]
        var name_bytes = name.as_bytes()
        var flags = 0x0000 if _name_is_ascii(name) else 0x0800
        _write_u32(file, ZIP_CENTRAL_SIG)
        _write_u16(file, 20)
        _write_u16(file, 20)
        _write_u16(file, flags)
        _write_u16(file, methods[i])
        _write_u16(file, 0)
        _write_u16(file, 0x0021)
        _write_u32(file, Int(crcs[i]))
        _write_u32(file, comp_sizes[i])
        _write_u32(file, raw_sizes[i])
        _write_u16(file, len(name_bytes))
        _write_u16(file, 0)
        _write_u16(file, 0)
        _write_u16(file, 0)
        _write_u16(file, 0)
        _write_u32(file, 0)
        _write_u32(file, offsets[i])
        if len(name_bytes) > 0:
            file.write_all(name_bytes.unsafe_ptr(), len(name_bytes))
    var central_size = file.offset - central_offset
    if central_size > U32_MAX:
        file.close()
        raise Error("OverflowError: ZIP64 archives are not written (IO-D5)")
    _write_u32(file, ZIP_EOCD_SIG)
    _write_u16(file, 0)
    _write_u16(file, 0)
    _write_u16(file, count)
    _write_u16(file, count)
    _write_u32(file, central_size)
    _write_u32(file, central_offset)
    _write_u16(file, 0)
    file.close()
    keep_alive(packed_list)


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


struct ZipEntry(Movable):
    """One extracted archive member with its decompressed payload."""

    var name: String
    """Member name as stored (UTF-8/ASCII)."""

    var method: Int
    """Compression method (0 or 8)."""

    var crc: UInt32
    """Declared CRC-32 of the uncompressed payload."""

    var payload: List[UInt8]
    """Decompressed member bytes."""

    def __init__(out self):
        """Create an empty entry (the reader fills every field)."""
        self.name = String()
        self.method = 0
        self.crc = UInt32(0)
        self.payload = List[UInt8]()


def _parse_zip64_extra(
    data: List[UInt8],
    extra_pos: Int,
    extra_end: Int,
    mut uncompressed: Int,
    mut compressed: Int,
    mut local_offset: Int,
) raises:
    """Apply ZIP64 sizes/offsets from an extra-field block."""
    var pos = extra_pos
    while pos + 4 <= extra_end:
        var field_id = _u16(data, pos)
        var field_size = _u16(data, pos + 2)
        var body = pos + 4
        if body + field_size > extra_end:
            _zip_error("malformed ZIP extra field")
        if field_id == 0x0001:
            var cursor = body
            var end = body + field_size
            if uncompressed == U32_MAX:
                if cursor + 8 > end:
                    _zip_error("malformed ZIP64 extra field")
                uncompressed = _u64(data, cursor)
                cursor += 8
            if compressed == U32_MAX:
                if cursor + 8 > end:
                    _zip_error("malformed ZIP64 extra field")
                compressed = _u64(data, cursor)
                cursor += 8
            if local_offset == U32_MAX:
                if cursor + 8 > end:
                    _zip_error("malformed ZIP64 extra field")
                local_offset = _u64(data, cursor)
                cursor += 8
        pos = body + field_size


def _decode_name(
    data: List[UInt8], pos: Int, length: Int, flags: Int
) raises -> String:
    """Decode a member name (UTF-8 when flag bit 11, else ASCII)."""
    _need(data, pos, length)
    var utf8 = (flags & 0x0800) != 0
    for i in range(length):
        var byte = data[pos + i]
        if not utf8 and byte >= UInt8(0x80):
            _zip_error("non-ASCII CP437 member names are not supported (IO-D6)")
    if length == 0:
        return String()
    var span = Span(
        unsafe_ptr=data.unsafe_ptr().unsafe_offset(pos), length=length
    )
    var name = String(unsafe_from_utf8=span)
    return name^


def read_zip(data: List[UInt8]) raises -> List[ZipEntry]:
    """Extract every member of a ZIP32/ZIP64 archive held in memory."""
    var size = len(data)
    if size < 22:
        _zip_error("File is not a zip file")
    var lower = max(0, size - 65557)
    var eocd = -1
    var scan = size - 22
    while scan >= lower:
        if _u32(data, scan) == ZIP_EOCD_SIG:
            eocd = scan
            break
        scan -= 1
    if eocd < 0:
        _zip_error("File is not a zip file")
    var entries = _u16(data, eocd + 10)
    var central_size = _u32(data, eocd + 12)
    var central_offset = _u32(data, eocd + 16)
    if (
        entries == U16_MAX
        or central_size == U32_MAX
        or central_offset == U32_MAX
    ):
        if eocd < 20:
            _zip_error("missing ZIP64 locator")
        var locator = eocd - 20
        if _u32(data, locator) != ZIP64_LOCATOR_SIG:
            _zip_error("missing ZIP64 locator")
        var eocd64 = _u64(data, locator + 8)
        if eocd64 + 56 > size or _u32(data, eocd64) != ZIP64_EOCD_SIG:
            _zip_error("missing ZIP64 end-of-central-directory record")
        entries = _u64(data, eocd64 + 32)
        central_size = _u64(data, eocd64 + 40)
        central_offset = _u64(data, eocd64 + 48)
    if central_offset > size or central_size > size - central_offset:
        _zip_error("central directory out of bounds")
    var result = List[ZipEntry]()
    var pos = central_offset
    for _ in range(entries):
        _need(data, pos, 46)
        if _u32(data, pos) != ZIP_CENTRAL_SIG:
            _zip_error("bad central directory entry signature")
        var flags = _u16(data, pos + 8)
        var method = _u16(data, pos + 10)
        var crc = UInt32(_u32(data, pos + 16))
        var compressed = _u32(data, pos + 20)
        var uncompressed = _u32(data, pos + 24)
        var name_length = _u16(data, pos + 28)
        var extra_length = _u16(data, pos + 30)
        var comment_length = _u16(data, pos + 32)
        var local_offset = _u32(data, pos + 42)
        var name_pos = pos + 46
        _need(data, name_pos, name_length + extra_length + comment_length)
        if (
            compressed == U32_MAX
            or uncompressed == U32_MAX
            or local_offset == U32_MAX
        ):
            _parse_zip64_extra(
                data,
                name_pos + name_length,
                name_pos + name_length + extra_length,
                uncompressed,
                compressed,
                local_offset,
            )
        if (flags & 0x0001) != 0:
            _zip_error("encrypted ZIP members are not supported")
        if method != 0 and method != 8:
            _zip_error(String("unsupported ZIP compression method ", method))
        var name = _decode_name(data, name_pos, name_length, flags)
        _need(data, local_offset, 30)
        if _u32(data, local_offset) != ZIP_LOCAL_SIG:
            _zip_error("bad local file header signature")
        var local_name = _u16(data, local_offset + 26)
        var local_extra = _u16(data, local_offset + 28)
        var data_offset = local_offset + 30 + local_name + local_extra
        if data_offset > size or compressed > size - data_offset:
            _zip_error("member data out of bounds")
        var entry = ZipEntry()
        entry.name = name^
        entry.method = method
        entry.crc = crc
        if method == 0:
            if compressed != uncompressed:
                _zip_error("stored member sizes disagree")
            var payload = List[UInt8](length=compressed, fill=0)
            for i in range(compressed):
                payload[i] = data[data_offset + i]
            entry.payload = payload^
        else:
            var packed = List[UInt8](length=compressed, fill=0)
            for i in range(compressed):
                packed[i] = data[data_offset + i]
            entry.payload = inflate(packed^, uncompressed)
        if crc32(entry.payload) != entry.crc:
            raise Error(
                String(
                    "ValueError: CRC-32 mismatch for ZIP member '",
                    entry.name,
                    "'",
                )
            )
        result.append(entry^)
        pos = name_pos + name_length + extra_length + comment_length
    return result^


def read_zip_file(path: String) raises -> List[ZipEntry]:
    """Read and extract a ZIP archive from disk."""
    var file = BinaryFile(path, "r")
    var size = file.size()
    file.seek_to(0)
    var data = file.read_into_list(size)
    file.close()
    return read_zip(data)
