"""Cross-oracle reader: load every NumPy-written case with Mojito (v1.4.0).

Reads ``build/io_oracle/read_cases.txt`` (``npy|name`` / ``npz|name`` rows),
loads each file through the public :func:`mojito.load` entry point (content
sniffing, no extension hints), and writes the canonical manifest
``build/io_oracle/mojito_read.txt`` for ``tests/verify_io_oracle.py``.

Build/run from the repository root::

    mojo run -I src -I tests tests/io_oracle_reader.mojo
"""

from std.collections import List
from std.io.file import FileHandle

from mojito import load
from mojito.array import NDArray
from mojito.dtype import name_of
from mojito.memory import keep_alive


comptime ORACLE_DIR = "build/io_oracle/"
comptime NUMPY_DIR = "build/io_oracle/numpy/"
comptime HEX_DIGITS = "0123456789abcdef"
"""Lowercase hex alphabet for manifest payloads."""


def _bytes_text(bytes: List[UInt8]) -> String:
    """Copy an owned byte list into a ``String``."""
    if len(bytes) == 0:
        return String()
    var span = Span(unsafe_ptr=bytes.unsafe_ptr(), length=len(bytes))
    var text = String(unsafe_from_utf8=span)
    keep_alive(bytes)
    return text^


def _encode_hex(data: List[UInt8]) -> String:
    """Encode bytes as lowercase hex text."""
    var digits = HEX_DIGITS.as_bytes()
    var out = List[UInt8]()
    for i in range(len(data)):
        var byte = data[i]
        out.append(digits[Int(byte) >> 4])
        out.append(digits[Int(byte) & 15])
    return _bytes_text(out)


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


def _write_text(path: String, text: String) raises:
    """Write one UTF-8 string to ``path``."""
    var file = FileHandle(path, "w")
    var bytes = text.as_bytes()
    if len(bytes) > 0:
        file.write_bytes(Span(unsafe_ptr=bytes.unsafe_ptr(), length=len(bytes)))
    file.close()


def _shape_text(a: NDArray) -> String:
    """Render extents exactly like the generator (``()`/``2,3``)."""
    if a.ndim() == 0:
        return "()"
    var text = String()
    for i in range(a.ndim()):
        if i > 0:
            text += ","
        text += String(a.shape(i))
    return text^


def _hex(a: NDArray) raises -> String:
    """Encode the logical C-order payload as lowercase hex."""
    var source = a
    if not a.flags_c():
        source = a.deep_copy()
    var bytes = List[UInt8](length=source.nbytes(), fill=0)
    var ptr = source.data_ptr()
    for i in range(len(bytes)):
        bytes[i] = ptr.unsafe_load(i)
    var result = _encode_hex(bytes)
    keep_alive(source)
    keep_alive(bytes)
    return result^


def _order_text(a: NDArray) -> String:
    """Return ``F`` only for strictly Fortran-ordered arrays."""
    if a.flags_f() and not a.flags_c():
        return "F"
    return "C"


def _emit_npy(mut lines: List[String], name: String) raises:
    """Append one ``npy|`` manifest row."""
    var result = load(String(NUMPY_DIR, name))
    var a = result.array()
    lines.append(
        String(
            "npy|",
            name,
            "|",
            name_of(a.dtype().code),
            "|",
            _shape_text(a),
            "|",
            _order_text(a),
            "|",
            _hex(a),
        )
    )
    keep_alive(a)


def _emit_npz(mut lines: List[String], name: String) raises:
    """Append the ``npz_*`` manifest rows for one archive."""
    var result = load(String(NUMPY_DIR, name))
    var archive = result.npz()
    var keys = archive.files()
    var joined = String()
    for i in range(len(keys)):
        if i > 0:
            joined += ","
        joined += keys[i]
    lines.append(String("npz_files|", name, "|", joined))
    for i in range(len(keys)):
        var key = keys[i]
        var is_array = False
        try:
            var array = archive.get(key)
            lines.append(
                String(
                    "npz_entry|",
                    name,
                    "|",
                    key,
                    "|",
                    name_of(array.dtype().code),
                    "|",
                    _shape_text(array),
                    "|",
                    _hex(array),
                )
            )
            keep_alive(array)
            is_array = True
        except e:
            _ = e
        if not is_array:
            var raw = archive.raw(key)
            var encoded = _encode_hex(raw)
            lines.append(String("npz_raw|", name, "|", key, "|", encoded))
            keep_alive(raw)
    keep_alive(archive)


def main() raises:
    """Read every oracle case and write the Mojito manifest."""
    var cases = _read_text(String(ORACLE_DIR, "read_cases.txt"))
    var lines = List[String]()
    for raw_line in cases.split("\n"):
        var line = String(raw_line)
        if line.byte_length() == 0:
            continue
        var parts = line.split("|")
        if parts[0] == "npy":
            _emit_npy(lines, String(parts[1]))
        elif parts[0] == "npz":
            _emit_npz(lines, String(parts[1]))
        else:
            raise Error(String("oracle reader: bad case row '", line, "'"))
    var text = String()
    for i in range(len(lines)):
        text += lines[i]
        text += "\n"
    _write_text(String(ORACLE_DIR, "mojito_read.txt"), text)
    print("mojito read", len(lines), "manifest rows")
