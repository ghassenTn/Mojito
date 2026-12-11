"""NumPy ``.npy`` / ``.npz`` differential tests (v1.4.0, blueprint §5.6).

Every binary fixture under ``tests/fixtures/io/`` was written by NumPy 2.5.5
through ``tests/gen_fixtures.py::_generate_step21``.  The manifest records the
logical C-order payload, dtype, shape, and storage order.

The suite asserts three things for every ``.npy`` fixture:

1. the reader reproduces dtype, shape, order, and payload bytes;
2. the writer reproduces the NumPy file **byte for byte** (``IO-D1``);
3. an in-memory round-trip through ``read_npy_bytes`` agrees with the file.

For ``.npz`` it checks member names, every array member, raw members, duplicate
name resolution (last wins, as in NumPy), and ZIP64 local headers.
"""

from std.collections import List
from std.io.file import FileHandle

from std.testing import assert_equal, assert_true, TestSuite

from mojito.array import NDArray
from mojito.dtype import DTypeCode, DTypeDesc, dtype_from_name, name_of
from mojito.io import load, read_npy_file
from mojito.io._npy import npy_bytes, read_npy_bytes
from mojito.memory import keep_alive
from fixture_io import parse_int_list


comptime IO_DIR = "tests/fixtures/io/"


def _read_file(path: String) raises -> List[UInt8]:
    """Read one whole file into an owned byte list."""
    var handle = FileHandle(path, "r")
    var size = Int(handle.seek(0, 2))
    _ = handle.seek(0, 0)
    var data = List[UInt8](length=size, fill=0)
    var got = 0
    while got < size:
        var span = Span(
            unsafe_ptr=data.unsafe_ptr().unsafe_offset(got), length=size - got
        )
        var read = handle.read(span)
        if read == 0:
            break
        got += read
    handle.close()
    keep_alive(data)
    return data^


def _read_text(path: String) raises -> String:
    """Read one whole UTF-8 file into a ``String``."""
    var data = _read_file(path)
    if len(data) == 0:
        return String()
    var span = Span(unsafe_ptr=data.unsafe_ptr(), length=len(data))
    var text = String(unsafe_from_utf8=span)
    keep_alive(data)
    return text^


def _parse_hex(text: String) raises -> List[UInt8]:
    """Decode an even-length lowercase hex string."""
    var bytes = text.as_bytes()
    if len(bytes) % 2 != 0:
        raise Error("fixture: odd hex payload length")
    var result = List[UInt8]()
    var index = 0
    while index < len(bytes):
        var high = _hex_digit(bytes[index])
        var low = _hex_digit(bytes[index + 1])
        result.append(UInt8((high << 4) | low))
        index += 2
    return result^


def _hex_digit(byte: UInt8) raises -> Int:
    """Decode one ASCII hex digit."""
    if byte >= UInt8(48) and byte <= UInt8(57):
        return Int(byte) - 48
    if byte >= UInt8(97) and byte <= UInt8(102):
        return Int(byte) - 87
    if byte >= UInt8(65) and byte <= UInt8(70):
        return Int(byte) - 55
    raise Error("fixture: invalid hex digit")


def _c_order_bytes(a: NDArray) raises -> List[UInt8]:
    """Copy an array's logical payload into C-order raw bytes."""
    var source = a
    if not a.flags_c():
        source = a.deep_copy()
    var nbytes = source.nbytes()
    var result = List[UInt8](length=nbytes, fill=0)
    if nbytes > 0:
        var src = source.data_ptr()
        var dst = result.unsafe_ptr()
        for i in range(nbytes):
            dst.unsafe_store(i, src.unsafe_load(i))
    keep_alive(source)
    keep_alive(result)
    return result^


def _assert_bytes(
    label: String, got: List[UInt8], expected: List[UInt8]
) raises:
    """Assert two byte lists are identical, reporting the first difference."""
    if len(got) != len(expected):
        raise Error(
            String(
                label,
                ": length mismatch got ",
                len(got),
                " expected ",
                len(expected),
            )
        )
    for i in range(len(got)):
        if got[i] != expected[i]:
            raise Error(
                String(
                    label,
                    ": byte ",
                    i,
                    " got ",
                    Int(got[i]),
                    " expected ",
                    Int(expected[i]),
                )
            )


def _shape_matches(a: NDArray, shape: List[Int]) -> Bool:
    """Return ``True`` when the array rank/extents match ``shape``."""
    if a.ndim() != len(shape):
        return False
    for i in range(len(shape)):
        if a.shape(i) != shape[i]:
            return False
    return True


def _check_npy_case(
    file: String,
    dtype_name: String,
    shape_text: String,
    order: String,
    hex_text: String,
) raises:
    """Validate one ``npy|`` manifest row."""
    var label = String("npy ", file)
    var path = String(IO_DIR, file)
    var shape = parse_int_list(shape_text)
    var array = read_npy_file(path)
    assert_equal(name_of(array.dtype().code), dtype_name, label)
    assert_true(_shape_matches(array, shape), String(label, ": shape"))
    if order == "F":
        assert_true(
            array.flags_f() and not array.flags_c(), String(label, ": F")
        )
    else:
        assert_true(array.flags_c(), String(label, ": C"))
    _assert_bytes(label, _c_order_bytes(array), _parse_hex(hex_text))

    # The writer must reproduce NumPy's file byte for byte.
    var written = npy_bytes(array)
    var original = _read_file(path)
    _assert_bytes(String(label, " byte identity"), written, original)

    # The in-memory reader must agree with the file reader.
    var memory_array = read_npy_bytes(original)
    assert_equal(
        name_of(memory_array.dtype().code), dtype_name, String(label, " bytes")
    )
    assert_true(
        _shape_matches(memory_array, shape), String(label, " bytes shape")
    )
    _assert_bytes(
        String(label, " bytes payload"),
        _c_order_bytes(memory_array),
        _parse_hex(hex_text),
    )
    keep_alive(array)
    keep_alive(memory_array)
    keep_alive(written)
    keep_alive(original)


def _check_npz_entry(
    archive_name: String,
    key: String,
    dtype_name: String,
    shape_text: String,
    hex_text: String,
) raises:
    """Validate one ``npz_entry|`` manifest row."""
    var label = String("npz ", archive_name, ":", key)
    var result = load(String(IO_DIR, archive_name))
    var archive = result.npz()
    var shape = parse_int_list(shape_text)
    var array = archive.get(key)
    assert_equal(name_of(array.dtype().code), dtype_name, label)
    assert_true(_shape_matches(array, shape), String(label, ": shape"))
    _assert_bytes(label, _c_order_bytes(array), _parse_hex(hex_text))
    keep_alive(array)
    keep_alive(archive)


def _names_of(text: String) -> List[String]:
    """Split a comma-separated manifest name list (empty string = none)."""
    var names = List[String]()
    if text.byte_length() == 0:
        return names^
    for part in text.split(","):
        names.append(String(String(part).strip()))
    return names^


def _check_npz_files(archive_name: String, names_text: String) raises:
    """Validate one ``npz_files|`` manifest row."""
    var result = load(String(IO_DIR, archive_name))
    var archive = result.npz()
    var expected = _names_of(names_text)
    var actual = archive.files()
    assert_equal(
        len(actual), len(expected), String(archive_name, " member count")
    )
    for i in range(len(expected)):
        assert_equal(
            actual[i], expected[i], String(archive_name, " member ", i)
        )
    keep_alive(archive)


def test_npy_manifest() raises:
    """Every NumPy ``.npy`` fixture reads exactly and rewrites byte-identically.
    """
    var text = _read_text(String(IO_DIR, "manifest.txt"))
    var count = 0
    for raw_line in text.split("\n"):
        var line = String(raw_line)
        if line.byte_length() == 0 or line.as_bytes()[0] == UInt8(35):
            continue
        var parts = line.split("|")
        if parts[0] == "npy":
            _check_npy_case(
                String(parts[1]),
                String(parts[2]),
                String(parts[3]),
                String(parts[4]),
                String(parts[5]),
            )
            count += 1
    assert_true(count >= 160, String("npy fixture count ", count))


def test_npz_manifest() raises:
    """Every NumPy ``.npz`` fixture reads with the expected members and values.
    """
    var text = _read_text(String(IO_DIR, "manifest.txt"))
    var archives = 0
    var entries = 0
    var raws = 0
    for raw_line in text.split("\n"):
        var line = String(raw_line)
        if line.byte_length() == 0 or line.as_bytes()[0] == UInt8(35):
            continue
        var parts = line.split("|")
        if parts[0] == "npz_files":
            _check_npz_files(String(parts[1]), String(parts[2]))
            archives += 1
        elif parts[0] == "npz_entry":
            _check_npz_entry(
                String(parts[1]),
                String(parts[2]),
                String(parts[3]),
                String(parts[4]),
                String(parts[5]),
            )
            entries += 1
        elif parts[0] == "npz_raw":
            var result = load(String(IO_DIR, String(parts[1])))
            var archive = result.npz()
            _assert_bytes(
                String("raw ", parts[2]),
                archive.raw(String(parts[2])),
                _parse_hex(String(parts[3])),
            )
            keep_alive(archive)
            raws += 1
    assert_true(archives >= 7, String("npz archive count ", archives))
    assert_true(entries >= 10, String("npz entry count ", entries))
    assert_true(raws >= 2, String("npz raw count ", raws))


def test_save_load_extension_and_sniffing() raises:
    """``save`` appends ``.npy`` and ``load`` sniffs content, not extension."""
    from mojito import save
    from mojito.array import empty

    var shape = List[Int](length=1, fill=4)
    var a = empty(shape, DTypeDesc(DTypeCode.FLOAT64))
    for i in range(4):
        a.set_item(Float64(i) * 1.5 - 2.0, i)
    save("/tmp/mojito_io_ext", a)
    var result = load("/tmp/mojito_io_ext.npy")
    assert_true(not result.is_npz(), "save/load npy sniff")
    var back = result.array()
    assert_equal(back.size(), 4, "save/load size")
    for i in range(4):
        assert_equal(back.item(i).as_float64(), a.item(i).as_float64(), "value")
    keep_alive(a)
    keep_alive(back)


def test_savez_roundtrip() raises:
    """Mojito ``.npz`` archives round-trip through the eager ``NpzFile``."""
    from mojito import savez, savez_compressed
    from mojito.array import empty

    var shape = List[Int](length=2, fill=0)
    shape[0] = 2
    shape[1] = 3
    var x = empty(shape, DTypeDesc(DTypeCode.FLOAT64))
    for i in range(6):
        x.set_item(Float64(i), i)
    var y = empty(shape, DTypeDesc(DTypeCode.INT32))
    for i in range(6):
        y.set_item(Int(i) * 3, i)
    var arrays = List[NDArray]()
    arrays.append(x)
    arrays.append(y)
    var names = List[String]()
    names.append("x")
    names.append("y")
    savez("/tmp/mojito_io_round", arrays, names)
    savez_compressed("/tmp/mojito_io_round_c", arrays, names)
    var round_paths = List[String]()
    round_paths.append("/tmp/mojito_io_round.npz")
    round_paths.append("/tmp/mojito_io_round_c.npz")
    for round_index in range(len(round_paths)):
        var result = load(round_paths[round_index])
        assert_true(result.is_npz(), "npz sniff")
        var archive = result.npz()
        var files = archive.files()
        assert_equal(len(files), 2, "npz member count")
        assert_equal(files[0], "x", "npz name x")
        assert_equal(files[1], "y", "npz name y")
        var back_x = archive.get("x")
        var back_y = archive.get("y")
        assert_equal(back_x.size(), 6, "npz x size")
        assert_equal(back_y.size(), 6, "npz y size")
        for i in range(6):
            assert_equal(back_x.item(i).as_float64(), Float64(i), "npz x value")
            assert_equal(
                Int(back_y.item(i).as_int64()), Int(i) * 3, "npz y value"
            )
        keep_alive(archive)
        keep_alive(back_x)
        keep_alive(back_y)
    keep_alive(x)
    keep_alive(y)
    keep_alive(arrays)


def test_default_names() raises:
    """Unnamed ``savez`` members use NumPy's ``arr_0..arr_N`` convention."""
    from mojito import savez
    from mojito.array import empty

    var shape = List[Int](length=1, fill=2)
    var a = empty(shape, DTypeDesc(DTypeCode.FLOAT64))
    a.set_item(1.0, 0)
    a.set_item(2.0, 1)
    var arrays = List[NDArray]()
    arrays.append(a)
    savez("/tmp/mojito_io_default", arrays)
    var archive = load("/tmp/mojito_io_default.npz").npz()
    var files = archive.files()
    assert_equal(len(files), 1, "default member count")
    assert_equal(files[0], "arr_0", "default member name")
    keep_alive(archive)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
