"""Hostile ``.npy`` / ``.npz`` input tests (v1.4.0, blueprint §5.6/§5.8).

Every malformed case is built byte-by-byte in the test, so the exact failure
path is exercised: magic, version, header dictionary, descriptor, truncation,
ZIP signatures, CRC-32, method, encryption flag, missing keys, and savez name
validation.  The header-size boundary (10000 accepted, 10001 rejected) is
covered here as well.
"""

from std.collections import List
from std.io.file import FileHandle

from std.testing import assert_equal, assert_true, TestSuite

from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.io import load, read_npy_file
from mojito.io._npz import savez, savez_compressed
from mojito.io._npy import npy_bytes
from mojito.io._zip import read_zip_file, write_zip
from mojito.memory import keep_alive


comptime BUILD_DIR = "build/"

comptime PICKLED = (
    "ValueError: This file contains pickled (object) data. If you trust the"
    " file you can load it unsafely using the `allow_pickle=` keyword argument"
    " or `pickle.load()`."
)

comptime LARGE_HEADER_PREFIX = (
    "ValueError: Header info length (20000) is large and may not be safe to"
    " load securely."
)


def _write_bytes(path: String, data: List[UInt8]) raises:
    """Write one byte list to ``path``."""
    var file = FileHandle(path, "w")
    if len(data) > 0:
        file.write_bytes(Span(unsafe_ptr=data.unsafe_ptr(), length=len(data)))
    file.close()


def _read_bytes(path: String) raises -> List[UInt8]:
    """Read one whole file into an owned byte list."""
    var file = FileHandle(path, "r")
    var size = Int(file.seek(0, 2))
    _ = file.seek(0, 0)
    var data = List[UInt8](length=size, fill=0)
    var got = 0
    while got < size:
        var span = Span(
            unsafe_ptr=data.unsafe_ptr().unsafe_offset(got), length=size - got
        )
        var read = file.read(span)
        if read == 0:
            break
        got += read
    file.close()
    keep_alive(data)
    return data^


def _append(mut out: List[UInt8], text: String):
    """Append ASCII bytes."""
    for byte in text.as_bytes():
        out.append(byte)


def _v1_header(field_len: Int) raises -> List[UInt8]:
    """Build a valid 0-D float64 ``.npy`` v1 file with a chosen header length.
    """
    var text = "{'descr': '<f8', 'fortran_order': False, 'shape': (), }"
    var out = List[UInt8]()
    out.append(UInt8(0x93))
    _append(out, "NUMPY")
    out.append(UInt8(1))
    out.append(UInt8(0))
    out.append(UInt8(field_len & 0xFF))
    out.append(UInt8((field_len >> 8) & 0xFF))
    _append(out, text)
    var pad = field_len - text.byte_length() - 1
    if pad < 0:
        raise Error("test: header field too short")
    for _ in range(pad):
        out.append(UInt8(32))
    out.append(UInt8(10))
    for _ in range(8):
        out.append(UInt8(0))
    return out^


def _header_file(field_text: String, major: Int) -> List[UInt8]:
    """Wrap a raw header dictionary in a version 1/2/3 file envelope."""
    var out = List[UInt8]()
    out.append(UInt8(0x93))
    _append(out, "NUMPY")
    out.append(UInt8(major))
    out.append(UInt8(0))
    var hlen = field_text.byte_length() + 1
    var pad = 64 - ((8 + (2 if major == 1 else 4) + hlen) % 64)
    var field_len = hlen + pad
    if major == 1:
        out.append(UInt8(field_len & 0xFF))
        out.append(UInt8((field_len >> 8) & 0xFF))
    else:
        for shift in range(4):
            out.append(UInt8((field_len >> (8 * shift)) & 0xFF))
    _append(out, field_text)
    for _ in range(pad):
        out.append(UInt8(32))
    out.append(UInt8(10))
    for _ in range(8):
        out.append(UInt8(0))
    return out^


def _u32_at(data: List[UInt8], pos: Int) -> Int:
    """Read a little-endian uint32 for test assertions."""
    return (
        Int(data[pos])
        | (Int(data[pos + 1]) << 8)
        | (Int(data[pos + 2]) << 16)
        | (Int(data[pos + 3]) << 24)
    )


def _find_central(data: List[UInt8]) raises -> Int:
    """Return the offset of the first central-directory entry."""
    var pos = 0
    while pos + 4 <= len(data):
        if _u32_at(data, pos) == 0x02014B50:
            return pos
        pos += 1
    raise Error("test: central directory not found")


def _make_valid_npz(path: String) raises -> List[UInt8]:
    """Write a one-member DEFLATE ``.npz`` and return its bytes."""
    var shape = List[Int](length=1, fill=3)
    var a = empty(shape, DTypeDesc(DTypeCode.FLOAT64))
    for i in range(3):
        a.set_item(Float64(i) + 0.5, i)
    var payloads = List[List[UInt8]]()
    payloads.append(npy_bytes(a))
    var names = List[String]()
    names.append("x.npy")
    write_zip(path, names, payloads, True)
    keep_alive(a)
    var data = _read_bytes(path)
    keep_alive(data)
    return data^


def _check_error(label: String, expected_prefix: String, actual: String) raises:
    """Assert the captured message starts with the expected prefix."""
    assert_true(
        actual.startswith(expected_prefix),
        String(label, ": expected '", expected_prefix, "' got '", actual, "'"),
    )


def _expect_npy_error(
    label: String, path: String, expected_prefix: String
) raises:
    """Assert ``read_npy_file`` raises with the expected message prefix."""
    var caught = False
    var message = String("no error")
    try:
        var _ = read_npy_file(path)
    except e:
        caught = True
        message = String(e)
    assert_true(caught, String(label, ": ", message))
    _check_error(label, expected_prefix, message)


def _expect_npz_error(
    label: String, path: String, expected_prefix: String
) raises:
    """Assert ``read_zip_file`` raises with the expected message prefix."""
    var caught = False
    var message = String("no error")
    try:
        var _ = read_zip_file(path)
    except e:
        caught = True
        message = String(e)
    assert_true(caught, String(label, ": ", message))
    _check_error(label, expected_prefix, message)


def test_npy_header_errors() raises:
    """Magic, version, descriptor, key, and header-size failures."""
    # Empty file.
    var empty_bytes = List[UInt8]()
    _write_bytes(String(BUILD_DIR, "io_empty.npy"), empty_bytes)
    _expect_npy_error(
        "empty",
        String(BUILD_DIR, "io_empty.npy"),
        "EOFError: No data left in file",
    )

    # Garbage magic.
    var garbage = List[UInt8]()
    _append(garbage, "not a numpy file")
    _write_bytes(String(BUILD_DIR, "io_garbage.npy"), garbage)
    _expect_npy_error("garbage", String(BUILD_DIR, "io_garbage.npy"), PICKLED)

    # Valid magic, unsupported version 9.0.
    var bad_version = _v1_header(118)
    bad_version[6] = UInt8(9)
    _write_bytes(String(BUILD_DIR, "io_badver.npy"), bad_version)
    _expect_npy_error(
        "bad version",
        String(BUILD_DIR, "io_badver.npy"),
        (
            "ValueError: we only support format version (1,0), (2,0), and"
            " (3,0), not (9, 0)"
        ),
    )

    # Object descriptor.
    var object_header = _header_file(
        "{'descr': '|O', 'fortran_order': False, 'shape': (0,), }", 1
    )
    _write_bytes(String(BUILD_DIR, "io_object.npy"), object_header)
    _expect_npy_error("object", String(BUILD_DIR, "io_object.npy"), PICKLED)

    # Big-endian descriptor is rejected with the tagged divergence.
    var big_endian = _header_file(
        "{'descr': '>f8', 'fortran_order': False, 'shape': (1,), }", 1
    )
    _write_bytes(String(BUILD_DIR, "io_bigendian.npy"), big_endian)
    _expect_npy_error(
        "big endian",
        String(BUILD_DIR, "io_bigendian.npy"),
        (
            "ValueError: big-endian dtype descriptor '>f8' is not supported"
            " (IO-D8)"
        ),
    )

    # Missing shape key.
    var missing = _header_file("{'descr': '<f8', 'fortran_order': False, }", 1)
    _write_bytes(String(BUILD_DIR, "io_missing.npy"), missing)
    _expect_npy_error(
        "missing key",
        String(BUILD_DIR, "io_missing.npy"),
        (
            "ValueError: Header does not contain the correct keys:"
            " ['descr', 'fortran_order']"
        ),
    )

    # Oversized header (20000 bytes).
    var huge = List[UInt8]()
    huge.append(UInt8(0x93))
    _append(huge, "NUMPY")
    huge.append(UInt8(2))
    huge.append(UInt8(0))
    for shift in range(4):
        huge.append(UInt8((20000 >> (8 * shift)) & 0xFF))
    for _ in range(20000):
        huge.append(UInt8(32))
    _write_bytes(String(BUILD_DIR, "io_huge.npy"), huge)
    _expect_npy_error(
        "huge header", String(BUILD_DIR, "io_huge.npy"), LARGE_HEADER_PREFIX
    )

    # Truncated header field.
    var truncated_header = _v1_header(118)
    var short_header = List[UInt8]()
    for i in range(30):
        short_header.append(truncated_header[i])
    _write_bytes(String(BUILD_DIR, "io_trunchdr.npy"), short_header)
    _expect_npy_error(
        "truncated header",
        String(BUILD_DIR, "io_trunchdr.npy"),
        "ValueError: EOF: reading array header, expected 118 bytes got 20",
    )

    # Truncated payload.
    var truncated_data = _v1_header(118)
    var short_data = List[UInt8]()
    for i in range(len(truncated_data) - 8):
        short_data.append(truncated_data[i])
    _write_bytes(String(BUILD_DIR, "io_truncdata.npy"), short_data)
    _expect_npy_error(
        "truncated data",
        String(BUILD_DIR, "io_truncdata.npy"),
        "ValueError: EOF: reading array data, expected 8 bytes got 0",
    )


def test_header_size_boundary() raises:
    """A 10000-byte header field loads; a 10001-byte one is rejected."""
    var accepted = _v1_header(10000)
    _write_bytes(String(BUILD_DIR, "io_hdr_10000.npy"), accepted)
    var array = read_npy_file(String(BUILD_DIR, "io_hdr_10000.npy"))
    assert_equal(array.ndim(), 0, "10000-byte header rank")
    assert_equal(array.item().as_float64(), 0.0, "10000-byte header payload")
    var rejected = _v1_header(10001)
    _write_bytes(String(BUILD_DIR, "io_hdr_10001.npy"), rejected)
    _expect_npy_error(
        "10001-byte header",
        String(BUILD_DIR, "io_hdr_10001.npy"),
        (
            "ValueError: Header info length (10001) is large and may not be"
            " safe to load securely."
        ),
    )
    keep_alive(array)


def test_versions_and_trailing_bytes() raises:
    """Version 2/3 headers load and trailing bytes are ignored like NumPy."""
    var text = "{'descr': '<i4', 'fortran_order': False, 'shape': (2,), }"
    var versions = List[Int]()
    versions.append(1)
    versions.append(2)
    versions.append(3)
    for version_index in range(len(versions)):
        var major = versions[version_index]
        var data = _header_file(text, major)
        var path = String(BUILD_DIR, "io_ver", major, ".npy")
        _write_bytes(path, data)
        var array = read_npy_file(path)
        assert_equal(array.ndim(), 1, "versioned rank")
        assert_equal(array.size(), 2, "versioned size")
        keep_alive(array)
    var trailing = _v1_header(118)
    _append(trailing, "garbage")
    _write_bytes(String(BUILD_DIR, "io_trailing.npy"), trailing)
    var array2 = read_npy_file(String(BUILD_DIR, "io_trailing.npy"))
    assert_equal(array2.ndim(), 0, "trailing bytes rank")
    keep_alive(array2)


def test_zip_errors() raises:
    """Signature, CRC, method, encryption, and truncation failures."""
    var not_zip = List[UInt8]()
    _append(not_zip, "this is definitely not a zip archive at all")
    _write_bytes(String(BUILD_DIR, "io_notzip.npz"), not_zip)
    _expect_npz_error(
        "not zip",
        String(BUILD_DIR, "io_notzip.npz"),
        "ValueError: File is not a zip file",
    )

    var valid = _make_valid_npz(String(BUILD_DIR, "io_valid.npz"))
    var entries = read_zip_file(String(BUILD_DIR, "io_valid.npz"))
    assert_equal(len(entries), 1, "valid zip member count")
    assert_equal(entries[0].name, "x.npy", "valid zip member name")

    # Truncate the end-of-central-directory record.
    var cut = List[UInt8]()
    for i in range(len(valid) - 10):
        cut.append(valid[i])
    _write_bytes(String(BUILD_DIR, "io_truncated.npz"), cut)
    _expect_npz_error(
        "truncated zip",
        String(BUILD_DIR, "io_truncated.npz"),
        "ValueError: File is not a zip file",
    )

    # Corrupt the CRC in the central directory.
    var central = _find_central(valid)
    var bad_crc = valid.copy()
    bad_crc[central + 16] = UInt8(Int(bad_crc[central + 16]) ^ 0xFF)
    _write_bytes(String(BUILD_DIR, "io_badcrc.npz"), bad_crc)
    _expect_npz_error(
        "bad crc",
        String(BUILD_DIR, "io_badcrc.npz"),
        "ValueError: CRC-32 mismatch for ZIP member 'x.npy'",
    )

    # Rewrite the central-directory method to 12 (bzip2).
    var bad_method = valid.copy()
    bad_method[central + 10] = UInt8(12)
    bad_method[central + 11] = UInt8(0)
    _write_bytes(String(BUILD_DIR, "io_badmethod.npz"), bad_method)
    _expect_npz_error(
        "bad method",
        String(BUILD_DIR, "io_badmethod.npz"),
        "ValueError: unsupported ZIP compression method 12",
    )

    # Set the encrypted flag in the central directory.
    var encrypted = valid.copy()
    encrypted[central + 8] = UInt8(Int(encrypted[central + 8]) | 1)
    _write_bytes(String(BUILD_DIR, "io_encrypted.npz"), encrypted)
    _expect_npz_error(
        "encrypted",
        String(BUILD_DIR, "io_encrypted.npz"),
        "ValueError: encrypted ZIP members are not supported",
    )


def test_npz_lookup_and_load_result() raises:
    """Missing keys, raw/array confusion, and tagged ``LoadResult`` misuse."""
    var shape = List[Int](length=1, fill=2)
    var a = empty(shape, DTypeDesc(DTypeCode.FLOAT64))
    a.set_item(1.0, 0)
    a.set_item(2.0, 1)
    var payloads = List[List[UInt8]]()
    payloads.append(npy_bytes(a))
    var names = List[String]()
    names.append("x.npy")
    write_zip(String(BUILD_DIR, "io_lookup.npz"), names, payloads, False)
    var result = load(String(BUILD_DIR, "io_lookup.npz"))
    assert_true(result.is_npz(), "lookup is npz")
    var archive = result.npz()

    var caught = False
    var message = String("no error")
    try:
        var _ = archive.get("nope")
    except e:
        caught = True
        message = String(e)
    assert_true(caught, "missing key must raise")
    assert_equal(
        message, "KeyError: nope is not a file in the archive", "missing"
    )

    caught = False
    try:
        var _ = archive.raw("x")
    except e:
        caught = True
        message = String(e)
    assert_true(caught, "raw on array must raise")
    assert_equal(
        message,
        "KeyError: x is an array member; use get() to read it",
        "raw on array",
    )

    caught = False
    try:
        var _ = result.array()
    except e:
        caught = True
        message = String(e)
    assert_true(caught, "array() on npz must raise")
    assert_equal(
        message,
        "ValueError: load() returned an .npz archive; call .npz()",
        "array on npz",
    )

    var npy_result = load("tests/fixtures/io/npy_float64_4_C.npy")
    assert_true(not npy_result.is_npz(), "npy result")
    caught = False
    try:
        var _ = npy_result.npz()
    except e:
        caught = True
        message = String(e)
    assert_true(caught, "npz() on npy must raise")
    assert_equal(
        message,
        "ValueError: load() returned a single .npy array; call .array()",
        "npz on npy",
    )
    keep_alive(a)
    keep_alive(archive)
    keep_alive(npy_result)


def test_savez_validation() raises:
    """Name count, duplicate, and default-name collisions are rejected."""
    var shape = List[Int](length=1, fill=1)
    var a = empty(shape, DTypeDesc(DTypeCode.FLOAT64))
    a.set_item(3.0, 0)
    var arrays = List[NDArray]()
    arrays.append(a)

    var caught = False
    var message = String("no error")
    var two_names = List[String]()
    two_names.append("a")
    two_names.append("b")
    try:
        savez(String(BUILD_DIR, "io_badnames"), arrays, two_names)
    except e:
        caught = True
        message = String(e)
    assert_true(caught, "name count must raise")
    assert_equal(
        message,
        "ValueError: savez names and arrays have different lengths",
        "name count",
    )

    var duplicate = List[String]()
    duplicate.append("x")
    duplicate.append("x")
    var two_arrays = List[NDArray]()
    two_arrays.append(a)
    two_arrays.append(a)
    caught = False
    try:
        savez(String(BUILD_DIR, "io_dupname"), two_arrays, duplicate)
    except e:
        caught = True
        message = String(e)
    assert_true(caught, "duplicate name must raise")
    assert_equal(message, "ValueError: Duplicate name x in savez", "duplicate")

    var defaults = List[String]()
    defaults.append("arr_0")
    defaults.append("arr_0")
    caught = False
    try:
        savez_compressed(
            String(BUILD_DIR, "io_dupdefault"), two_arrays, defaults
        )
    except e:
        caught = True
        message = String(e)
    assert_true(caught, "duplicate default must raise")
    assert_equal(
        message,
        "ValueError: Cannot use un-named variables and keyword arr_0",
        "duplicate default",
    )
    keep_alive(a)
    keep_alive(arrays)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
