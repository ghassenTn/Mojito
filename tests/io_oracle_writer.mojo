"""Cross-oracle writer: reproduce the NumPy case set with Mojito (v1.4.0).

Reads ``build/io_oracle/write_cases.txt`` (``npy|name|dtype|shape|order|hex``
rows) plus the array payloads in ``build/io_oracle/expected.txt`` (for the
``npzwrite|archive|compressed|keys`` rows), then writes every ``.npy`` with
:func:`mojito.save` and every ``.npz`` with :func:`mojito.savez` /
:func:`mojito.savez_compressed` into ``build/io_oracle/mojito/``.

The shell driver creates that directory; ``tests/verify_io_oracle.py`` then
loads each output with NumPy 2.5.5 and requires byte identity for ``.npy``.

Build/run from the repository root::

    mojo run -I src -I tests tests/io_oracle_writer.mojo
"""

from std.collections import List
from std.io.file import FileHandle

from fixture_io import parse_int_list
from mojito import save, savez, savez_compressed
from mojito.array import NDArray, empty
from mojito.casting import ORDER_F
from mojito.dtype import DTypeDesc, dtype_from_name
from mojito.memory import keep_alive


comptime ORACLE_DIR = "build/io_oracle/"
comptime OUT_DIR = "build/io_oracle/mojito/"


def _read_text(path: String) raises -> String:
    """Read one UTF-8 text file into an owned ``String``."""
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
    if size == 0:
        return String()
    var span = Span(unsafe_ptr=data.unsafe_ptr(), length=size)
    var text = String(unsafe_from_utf8=span)
    keep_alive(data)
    return text^


def _hex_value(byte: UInt8) raises -> Int:
    """Decode one ASCII hex digit."""
    if byte >= UInt8(48) and byte <= UInt8(57):
        return Int(byte) - 48
    if byte >= UInt8(97) and byte <= UInt8(102):
        return Int(byte) - 87
    if byte >= UInt8(65) and byte <= UInt8(70):
        return Int(byte) - 55
    raise Error("oracle writer: invalid hex digit")


def _decode_hex(text: String) raises -> List[UInt8]:
    """Decode an even-length lowercase hex string."""
    var bytes = text.as_bytes()
    if len(bytes) % 2 != 0:
        raise Error("oracle writer: odd hex payload")
    var result = List[UInt8](length=len(bytes) // 2, fill=0)
    for i in range(len(result)):
        var high = _hex_value(bytes[2 * i])
        var low = _hex_value(bytes[2 * i + 1])
        result[i] = UInt8((high << 4) | low)
    return result^


def _array_from_row(
    dtype_name: String, shape_text: String, order: String, payload: String
) raises -> NDArray:
    """Rebuild one owning array from a manifest row."""
    var code = dtype_from_name(dtype_name)
    var shape = parse_int_list(shape_text)
    var data = _decode_hex(payload)
    var array = empty(shape, DTypeDesc(code))
    if len(data) != array.nbytes():
        raise Error(
            String(
                "oracle writer: payload length ",
                len(data),
                " != nbytes ",
                array.nbytes(),
            )
        )
    if len(data) > 0:
        var dst = array.data_ptr()
        for i in range(len(data)):
            dst.unsafe_store(i, data[i])
    keep_alive(array)
    keep_alive(data)
    if order == "F" and array.ndim() > 1:
        return array.deep_copy(ORDER_F)
    return array^


struct _Entry(Movable):
    """One parsed ``npz_entry`` row used by the archive writer."""

    var key: String
    """Member key (stripped)."""

    var dtype_name: String
    """Canonical dtype name."""

    var shape_text: String
    """Shape grammar text."""

    var payload: String
    """Logical C-order payload hex."""

    def __init__(out self):
        """Create an empty lookup entry."""
        self.key = String()
        self.dtype_name = String()
        self.shape_text = String()
        self.payload = String()


def _load_entries() raises -> List[_Entry]:
    """Parse every ``npz_entry`` row from the expected manifest."""
    var text = _read_text(String(ORACLE_DIR, "expected.txt"))
    var entries = List[_Entry]()
    for raw_line in text.split("\n"):
        var line = String(raw_line)
        if line.byte_length() == 0:
            continue
        var parts = line.split("|")
        if String(parts[0]) != "npz_entry":
            continue
        var entry = _Entry()
        entry.key = String(parts[2])
        entry.dtype_name = String(parts[3])
        entry.shape_text = String(parts[4])
        entry.payload = String(parts[5])
        entries.append(entry^)
    return entries^


def _find_entry(imm entries: List[_Entry], key: String) -> Int:
    """Return the index of ``key`` (or ``-1``)."""
    for i in range(len(entries)):
        if entries[i].key == key:
            return i
    return -1


def _write_npz(
    archive: String, compressed: Bool, keys: List[String], imm entries: List[_Entry]
) raises:
    """Build one archive from expected-manifest entries and save it."""
    var arrays = List[NDArray]()
    var names = List[String]()
    for i in range(len(keys)):
        var index = _find_entry(entries, keys[i])
        if index < 0:
            raise Error(String("oracle writer: missing key '", keys[i], "'"))
        var array = _array_from_row(
            entries[index].dtype_name,
            entries[index].shape_text,
            "C",
            entries[index].payload,
        )
        arrays.append(array^)
        names.append(keys[i])
    var path = String(OUT_DIR, archive)
    if compressed:
        savez_compressed(path, arrays, names)
    else:
        savez(path, arrays, names)
    keep_alive(arrays)


def main() raises:
    """Write every Mojito-side oracle case."""
    var cases = _read_text(String(ORACLE_DIR, "write_cases.txt"))
    var entries = _load_entries()
    var npy_count = 0
    var npz_count = 0
    for raw_line in cases.split("\n"):
        var line = String(raw_line)
        if line.byte_length() == 0:
            continue
        var parts = line.split("|")
        if String(parts[0]) == "npy":
            var array = _array_from_row(
                String(parts[2]),
                String(parts[3]),
                String(parts[4]),
                String(parts[5]),
            )
            save(String(OUT_DIR, String(parts[1])), array)
            keep_alive(array)
            npy_count += 1
        elif String(parts[0]) == "npzwrite":
            var keys = List[String]()
            var joined = String(parts[4])
            if joined.byte_length() > 0:
                for raw_key in joined.split(","):
                    keys.append(String(String(raw_key).strip()))
            _write_npz(
                String(parts[1]),
                String(parts[3]) == "1",
                keys,
                entries,
            )
            npz_count += 1
        else:
            raise Error(String("oracle writer: bad row '", line, "'"))
    print("mojito wrote", npy_count, "npy and", npz_count, "npz cases")
