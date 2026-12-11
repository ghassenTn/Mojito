"""NumPy ``.npz`` archives and the public ``save``/``load`` API (v1.4.0).

``save``/``load`` sniff the file magic rather than the extension, matching
NumPy: ``\\x93NUMPY`` is a single ``.npy`` array and ``PK\\x03\\x04`` /
``PK\\x05\\x06`` is a ZIP archive.  ``LoadResult`` carries either the parsed
array or an eager :class:`NpzFile` (``IO-D2``/``IO-D3``).

``savez`` and ``savez_compressed`` accept parallel ``List[NDArray]`` /
``List[String]`` arguments instead of Python's ``*args``/``**kwds``
(``IO-D4``), default to ``arr_0..arr_N``, and delegate the container to the
pure-Mojo ZIP engine.
"""

from std.collections import List
from std.memory import ArcPointer

from mojito.array import NDArray
from mojito.io._file import BinaryFile
from mojito.io._npy import (
    _magic_ok,
    _pickled_error,
    npy_bytes,
    read_npy_bytes,
    read_npy_file,
    write_npy,
)
from mojito.io._zip import read_zip, write_zip


def _value_error(message: String) raises:
    """Raise one tagged ``ValueError``."""
    raise Error(String("ValueError: ", message))


def _key_error(message: String) raises:
    """Raise one tagged ``KeyError``."""
    raise Error(String("KeyError: ", message))


def _strip_npy_suffix(name: String) -> String:
    """Drop one trailing ``.npy`` from a member name."""
    if not name.endswith(".npy"):
        return name
    var length = name.byte_length() - 4
    if length <= 0:
        return String()
    var span = Span(unsafe_ptr=name.as_bytes().unsafe_ptr(), length=length)
    return String(unsafe_from_utf8=span)


def _looks_like_zip(prefix: List[UInt8]) -> Bool:
    """Return ``True`` for a local header or an empty-archive EOCD."""
    if len(prefix) < 4:
        return False
    if prefix[0] != UInt8(80) or prefix[1] != UInt8(75):
        return False
    if prefix[2] == UInt8(3) and prefix[3] == UInt8(4):
        return True
    return prefix[2] == UInt8(5) and prefix[3] == UInt8(6)


# ---------------------------------------------------------------------------
# NpzFile
# ---------------------------------------------------------------------------


struct _NpzData(Movable):
    """Immutable archive contents shared by every ``NpzFile`` handle."""

    var keys: List[String]
    """Stripped lookup names (``.npy`` removed)."""

    var raw_names: List[String]
    """Original member names."""

    var arrays: List[Optional[NDArray]]
    """Parsed ``.npy`` members (offset-aligned with :attr:`keys`)."""

    var raws: List[List[UInt8]]
    """Raw bytes for non-``.npy`` members."""

    var is_array: List[Bool]
    """``True`` for parsed members, ``False`` for raw members."""

    def __init__(out self):
        """Create empty archive contents."""
        self.keys = List[String]()
        self.raw_names = List[String]()
        self.arrays = List[Optional[NDArray]]()
        self.raws = List[List[UInt8]]()
        self.is_array = List[Bool]()


struct NpzFile(Copyable, ImplicitlyCopyable, Movable):
    """Eager, typed view of a ``.npz`` archive (``IO-D3``)."""

    var _impl: ArcPointer[_NpzData]
    """Shared archive contents."""

    def __init__(out self, var data: _NpzData):
        """Take ownership of freshly parsed archive contents."""
        self._impl = ArcPointer(data^)

    def __init__(out self, *, copy: Self):
        """O(1) shallow copy sharing the archive contents."""
        self._impl = copy._impl.copy()

    def length(self) -> Int:
        """Return the number of members."""
        return len(self._impl[].keys)

    def __len__(self) -> Int:
        """Return the number of members."""
        return len(self._impl[].keys)

    def files(self) -> List[String]:
        """Return lookup names with any ``.npy`` suffix removed."""
        return self._impl[].keys.copy()

    def _find(self, name: String) -> Int:
        """Return the last index matching a stripped or raw name (``-1``)."""
        var index = len(self._impl[].keys) - 1
        while index >= 0:
            if (
                self._impl[].keys[index] == name
                or self._impl[].raw_names[index] == name
            ):
                return index
            index -= 1
        return -1

    def __contains__(self, name: String) -> Bool:
        """Return ``True`` when ``name`` is a member (stripped or raw)."""
        return self._find(name) >= 0

    def get(self, name: String) raises -> NDArray:
        """Return a parsed array member by stripped or raw name.

        Raises:
            Error: Tagged ``KeyError`` when the member is missing or raw.
        """
        var index = self._find(name)
        if index < 0:
            _key_error(String(name, " is not a file in the archive"))
        if not self._impl[].is_array[index]:
            _key_error(
                String(name, " is a raw member; use raw() to read its bytes")
            )
        return self._impl[].arrays[index].value()

    def raw(self, name: String) raises -> List[UInt8]:
        """Return the bytes of a raw (non-``.npy``) member.

        Raises:
            Error: Tagged ``KeyError`` when the member is missing or array-like.
        """
        var index = self._find(name)
        if index < 0:
            _key_error(String(name, " is not a file in the archive"))
        if self._impl[].is_array[index]:
            _key_error(
                String(name, " is an array member; use get() to read it")
            )
        return self._impl[].raws[index].copy()


def read_npz_bytes(
    data: List[UInt8], allow_pickle: Bool = False
) raises -> NpzFile:
    """Parse an in-memory ``.npz`` archive into an eager :class:`NpzFile`."""
    _ = allow_pickle
    var entries = read_zip(data)
    var contents = _NpzData()
    for i in range(len(entries)):
        var name = entries[i].name
        var array_like = name.endswith(".npy")
        if not array_like and len(entries[i].payload) >= 6:
            var prefix = List[UInt8]()
            for k in range(6):
                prefix.append(entries[i].payload[k])
            array_like = _magic_ok(prefix)
        var key = _strip_npy_suffix(name)
        var existing = -1
        for j in range(len(contents.keys)):
            if contents.keys[j] == key:
                existing = j
                break
        if array_like:
            var array = read_npy_bytes(entries[i].payload)
            if existing >= 0:
                contents.arrays[existing] = Optional(array^)
                contents.raws[existing] = List[UInt8]()
                contents.is_array[existing] = True
                contents.raw_names[existing] = name
            else:
                contents.arrays.append(Optional(array^))
                contents.raws.append(List[UInt8]())
                contents.is_array.append(True)
                contents.raw_names.append(name)
                contents.keys.append(key)
        else:
            if existing >= 0:
                contents.arrays[existing] = None
                contents.raws[existing] = entries[i].payload.copy()
                contents.is_array[existing] = False
                contents.raw_names[existing] = name
            else:
                contents.arrays.append(None)
                contents.raws.append(entries[i].payload.copy())
                contents.is_array.append(False)
                contents.raw_names.append(name)
                contents.keys.append(key)
    var result = NpzFile(contents^)
    return result^


def read_npz_file(path: String, allow_pickle: Bool = False) raises -> NpzFile:
    """Read and parse a ``.npz`` archive from disk."""
    _ = allow_pickle
    var file = BinaryFile(path, "r")
    var size = file.size()
    file.seek_to(0)
    var data = file.read_into_list(size)
    file.close()
    return read_npz_bytes(data)


# ---------------------------------------------------------------------------
# LoadResult
# ---------------------------------------------------------------------------


struct LoadResult(Movable):
    """Typed result of :func:`load` (``IO-D2``)."""

    var _array: Optional[NDArray]
    """Parsed array for a ``.npy`` file."""

    var _npz: Optional[NpzFile]
    """Parsed archive for a ``.npz`` file."""

    def __init__(out self):
        """Create an empty result (callers set exactly one payload)."""
        self._array = None
        self._npz = None

    def is_npz(self) -> Bool:
        """Return ``True`` when the result is an ``.npz`` archive."""
        if case .Some(_) = self._npz:
            return True
        return False

    def array(self) raises -> NDArray:
        """Return the ``.npy`` array.

        Raises:
            Error: Tagged ``ValueError`` when this is an ``.npz`` result.
        """
        if case .Some(a) = self._array:
            return a
        _value_error("load() returned an .npz archive; call .npz()")
        return self._array.value()

    def npz(self) raises -> NpzFile:
        """Return the ``.npz`` archive.

        Raises:
            Error: Tagged ``ValueError`` when this is a ``.npy`` result.
        """
        if case .Some(n) = self._npz:
            return n
        _value_error("load() returned a single .npy array; call .array()")
        return self._npz.value()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _with_suffix(path: String, suffix: String) -> String:
    """Append ``suffix`` unless ``path`` already ends with it."""
    if path.endswith(suffix):
        return path
    return String(path, suffix)


def save(path: String, a: NDArray, allow_pickle: Bool = False) raises:
    """Save one array to ``path`` (``.npy`` appended when missing)."""
    write_npy(_with_suffix(path, ".npy"), a, allow_pickle)


def load(path: String, allow_pickle: Bool = False) raises -> LoadResult:
    """Load ``path`` by content sniffing, ignoring the extension."""
    var file = BinaryFile(path, "r")
    var size = file.size()
    if size == 0:
        file.close()
        raise Error(String("EOFError: No data left in file"))
    var prefix = file.read_up_to(8)
    file.close()
    var result = LoadResult()
    if _magic_ok(prefix):
        result._array = read_npy_file(path, allow_pickle)
        return result^
    if _looks_like_zip(prefix):
        result._npz = read_npz_file(path, allow_pickle)
        return result^
    _pickled_error()
    return result^


def _is_default_name(name: String) -> Bool:
    """Return ``True`` for ``arr_<digits>`` (NumPy's collision class)."""
    if not name.startswith("arr_"):
        return False
    var bytes = name.as_bytes()
    if len(bytes) <= 4:
        return False
    for i in range(4, len(bytes)):
        if bytes[i] < UInt8(48) or bytes[i] > UInt8(57):
            return False
    return True


def _member_names(count: Int, names: List[String]) raises -> List[String]:
    """Validate explicit names or build ``arr_0..arr_N`` defaults."""
    var result = List[String]()
    if count != len(names):
        _value_error("savez names and arrays have different lengths")
    for i in range(count):
        var name = names[i]
        for j in range(i):
            if result[j] == name:
                if _is_default_name(name):
                    raise Error(
                        String(
                            (
                                "ValueError: Cannot use un-named variables and"
                                " keyword "
                            ),
                            name,
                        )
                    )
                raise Error(
                    String("ValueError: Duplicate name ", name, " in savez")
                )
        result.append(name)
    return result^


def _default_names(count: Int) -> List[String]:
    """Build the NumPy default names ``arr_0..arr_{count-1}``."""
    var result = List[String]()
    for i in range(count):
        result.append(String("arr_", i))
    return result^


def _savez_impl(
    path: String,
    arrays: List[NDArray],
    names: List[String],
    compressed: Bool,
) raises:
    """Serialize every array and write one `.npz` archive."""
    var payloads = List[List[UInt8]]()
    for i in range(len(arrays)):
        payloads.append(npy_bytes(arrays[i]))
    var members = List[String]()
    for i in range(len(names)):
        members.append(String(names[i], ".npy"))
    write_zip(_with_suffix(path, ".npz"), members, payloads, compressed)


def savez(path: String, arrays: List[NDArray]) raises:
    """Save arrays to an uncompressed ``.npz`` with default names."""
    var names = _default_names(len(arrays))
    _savez_impl(path, arrays, names, False)


def savez(path: String, arrays: List[NDArray], names: List[String]) raises:
    """Save arrays to an uncompressed ``.npz`` with explicit names."""
    var validated = _member_names(len(arrays), names)
    _savez_impl(path, arrays, validated, False)


def savez_compressed(path: String, arrays: List[NDArray]) raises:
    """Save arrays to a DEFLATE-compressed ``.npz`` with default names."""
    var names = _default_names(len(arrays))
    _savez_impl(path, arrays, names, True)


def savez_compressed(
    path: String, arrays: List[NDArray], names: List[String]
) raises:
    """Save arrays to a DEFLATE-compressed ``.npz`` with explicit names."""
    var validated = _member_names(len(arrays), names)
    _savez_impl(path, arrays, validated, True)


def write_npz(
    path: String,
    arrays: List[NDArray],
    names: List[String],
    compressed: Bool = False,
) raises:
    """Serialize arrays with explicit names (lower-level ``savez`` engine)."""
    var validated = _member_names(len(arrays), names)
    _savez_impl(path, arrays, validated, compressed)
