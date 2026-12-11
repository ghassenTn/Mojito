"""Cross-oracle error gate: corrupt inputs must raise tagged errors (v1.4.0).

Runs inside ``build/io_oracle/`` only: corrupts copies of the NumPy reference
files and asserts the exact Mojito refusal prefix.  Full error-path coverage
lives in ``tests/test_io_errors.mojo``; this program keeps the cross-oracle
script self-contained (blueprint §5.9 step 6).

Build/run from the repository root::

    mojo run -I src -I tests tests/io_oracle_errors.mojo
"""

from std.collections import List
from std.io.file import FileHandle

from mojito import load
from mojito.io import read_npy_file
from mojito.memory import keep_alive


comptime ORACLE_DIR = "build/io_oracle/"
comptime ERROR_DIR = "build/io_oracle/errors/"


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


def _write_bytes(path: String, data: List[UInt8]) raises:
    """Write one byte list to ``path``."""
    var file = FileHandle(path, "w")
    if len(data) > 0:
        file.write_bytes(Span(unsafe_ptr=data.unsafe_ptr(), length=len(data)))
    file.close()


def _u32(data: List[UInt8], pos: Int) -> Int:
    """Little-endian uint32 for signature scanning."""
    return (
        Int(data[pos])
        | (Int(data[pos + 1]) << 8)
        | (Int(data[pos + 2]) << 16)
        | (Int(data[pos + 3]) << 24)
    )


def _find_central(data: List[UInt8]) raises -> Int:
    """Locate the first central-directory entry."""
    var pos = 0
    while pos + 4 <= len(data):
        if _u32(data, pos) == 0x02014B50:
            return pos
        pos += 1
    raise Error("oracle errors: central directory not found")


def _expect(label: String, expected: String, actual: String, caught: Bool) raises:
    """Assert a failure was raised with the expected prefix."""
    if not caught:
        raise Error(String(label, ": expected an error, got none"))
    if not actual.startswith(expected):
        raise Error(
            String(
                label,
                ": expected prefix '",
                expected,
                "', got '",
                actual,
                "'",
            )
        )


def main() raises:
    """Build corrupt cases and assert every refusal."""
    var reference = _read_bytes(String(ORACLE_DIR, "numpy/ver2_f8.npy"))

    var bad_magic = reference.copy()
    bad_magic[1] = UInt8(88)
    var bad_magic_path = String(ERROR_DIR, "bad_magic.npy")
    _write_bytes(bad_magic_path, bad_magic)

    var bad_version = reference.copy()
    bad_version[6] = UInt8(9)
    var bad_version_path = String(ERROR_DIR, "bad_version.npy")
    _write_bytes(bad_version_path, bad_version)

    var truncated = List[UInt8]()
    for i in range(len(reference) - 8):
        truncated.append(reference[i])
    var truncated_path = String(ERROR_DIR, "truncated.npy")
    _write_bytes(truncated_path, truncated)

    var caught = False
    var message = String("no error")
    try:
        var _ = read_npy_file(bad_magic_path)
    except e:
        caught = True
        message = String(e)
    _expect(
        "bad magic",
        (
            "ValueError: This file contains pickled (object) data. If you"
            " trust the file you can load it unsafely using the"
            " `allow_pickle=` keyword argument or `pickle.load()`."
        ),
        message,
        caught,
    )

    caught = False
    try:
        var _ = read_npy_file(bad_version_path)
    except e:
        caught = True
        message = String(e)
    _expect(
        "bad version",
        (
            "ValueError: we only support format version (1,0), (2,0), and"
            " (3,0), not (9, 0)"
        ),
        message,
        caught,
    )

    caught = False
    try:
        var _ = read_npy_file(truncated_path)
    except e:
        caught = True
        message = String(e)
    _expect(
        "truncated payload",
        "ValueError: EOF: reading array data, expected",
        message,
        caught,
    )

    var archive = _read_bytes(String(ORACLE_DIR, "numpy/stored.npz"))
    var central = _find_central(archive)
    var bad_crc = archive.copy()
    bad_crc[central + 16] = UInt8(Int(bad_crc[central + 16]) ^ 0xFF)
    var bad_crc_path = String(ERROR_DIR, "bad_crc.npz")
    _write_bytes(bad_crc_path, bad_crc)

    caught = False
    try:
        var _ = load(bad_crc_path).npz()
    except e:
        caught = True
        message = String(e)
    _expect(
        "bad crc",
        "ValueError: CRC-32 mismatch for ZIP member",
        message,
        caught,
    )

    caught = False
    var lookup = load(String(ORACLE_DIR, "numpy/stored.npz")).npz()
    try:
        var _ = lookup.get("nope")
    except e:
        caught = True
        message = String(e)
    _expect("missing key", "KeyError: nope is not a file in the archive", message, caught)
    keep_alive(lookup)
    print("oracle error cases OK")
