"""Binary file helpers for ``mojito.io`` (Step V14-3a).

``std.io.FileHandle`` has no ``tell``/``size`` and returns ``Span[UInt8]``
views that become invalid at the next read.  :class:`BinaryFile` wraps a
handle with a manually tracked absolute offset, exact-read loops, and owned
byte copies, so no caller ever holds a span across a subsequent I/O call.

All failures are tagged ``ValueError`` strings with NumPy's ``_read_bytes``
text for short reads (``EOF: reading <label>, expected <n> bytes got <m>``);
open failures keep the native Mojo message
``Failed to open file '<path>': No such file or directory``.
"""

from std.collections import List
from std.io.file import FileHandle
from std.memory import Pointer

from mojito.memory import keep_alive


comptime _READ_CHUNK = 1 << 20
"""Largest single ``FileHandle.read`` request used by :class:`BinaryFile`."""


struct BinaryFile(Movable):
    """Owned file handle with a manually tracked absolute byte offset.

    ``FileHandle`` exposes neither ``tell`` nor a size query, so every read,
    write, and seek updates :attr:`offset` explicitly.  The handle is closed
    exactly once, either through :meth:`close` or in ``__deinit__``.
    """

    var handle: FileHandle
    """Underlying Mojo file handle."""

    var offset: Int
    """Current absolute byte offset from the start of the file."""

    var _is_open: Bool
    """``True`` until :meth:`close` runs (guards the destructor)."""

    def __init__(out self, path: String, mode: String) raises:
        """Open ``path`` in the requested mode (``"r"``, ``"w"``, ``"rw"``).

        Raises:
            Error: The native Mojo open failure message.
        """
        self.handle = FileHandle(path, mode)
        self.offset = 0
        self._is_open = True

    def __init__(out self, *, deinit move: Self):
        """Transfer the handle and offset from ``move``."""
        self.handle = move.handle^
        self.offset = move.offset
        self._is_open = move._is_open

    def __deinit__(deinit self):
        """Release owned fields; ``FileHandle`` closes itself on destruction."""
        pass

    def close(mut self) raises:
        """Close the handle explicitly; safe to call more than once.

        Raises:
            Error: If the underlying close fails.
        """
        if self._is_open:
            self.handle.close()
            self._is_open = False

    def size(mut self) raises -> Int:
        """Return the total file size in bytes without moving the offset.

        Raises:
            Error: If the underlying seek fails.
        """
        var current = Int(self.handle.seek(0, 1))
        var end = Int(self.handle.seek(0, 2))
        var restored = Int(self.handle.seek(current, 0))
        self.offset = restored
        return end

    def seek_to(mut self, offset: Int) raises:
        """Seek to an absolute non-negative byte offset.

        Raises:
            Error: Tagged ``ValueError`` for a negative offset or a seek that
                does not land on the requested position.
        """
        if offset < 0:
            raise Error(String("ValueError: negative file offset ", offset))
        var landed = Int(self.handle.seek(offset, 0))
        self.offset = landed
        if landed != offset:
            raise Error(
                String(
                    "ValueError: seek to ",
                    offset,
                    " landed at ",
                    landed,
                )
            )

    def read_exact[
        origin: Origin[mut=True]
    ](mut self, dst: Pointer[UInt8, origin], n: Int, label: String) raises:
        """Read exactly ``n`` bytes into ``dst`` or raise NumPy's EOF error.

        Args:
            dst: Destination pointer with room for ``n`` bytes.
            n: Number of bytes to read; must be non-negative.
            label: NumPy ``_read_bytes`` label (``"array header"``).

        Raises:
            Error: Tagged ``ValueError`` when the file ends early.
        """
        if n < 0:
            raise Error(String("ValueError: negative read size ", n))
        var total = 0
        while total < n:
            var want = min(n - total, _READ_CHUNK)
            var chunk = Span(unsafe_ptr=dst.unsafe_offset(total), length=want)
            var got = self.handle.read(chunk)
            if got == 0:
                raise Error(
                    String(
                        "ValueError: EOF: reading ",
                        label,
                        ", expected ",
                        n,
                        " bytes got ",
                        total,
                    )
                )
            total += got
        self.offset += total

    def read_into_list(mut self, n: Int) raises -> List[UInt8]:
        """Read exactly ``n`` bytes into a freshly owned ``List[UInt8]``.

        Raises:
            Error: Tagged ``ValueError`` when the file ends early.
        """
        var result = List[UInt8](length=n, fill=0)
        if n == 0:
            return result^
        self.read_exact(result.unsafe_ptr(), n, "array data")
        keep_alive(result)
        return result^

    def read_up_to(mut self, n: Int) raises -> List[UInt8]:
        """Read up to ``n`` bytes, returning a shorter list only at EOF.

        Raises:
            Error: If the underlying read fails.
        """
        if n < 0:
            raise Error(String("ValueError: negative read size ", n))
        var result = List[UInt8](length=n, fill=0)
        var total = 0
        while total < n:
            var want = min(n - total, _READ_CHUNK)
            var chunk = Span(
                unsafe_ptr=result.unsafe_ptr().unsafe_offset(total), length=want
            )
            var got = self.handle.read(chunk)
            if got == 0:
                break
            total += got
        keep_alive(result)
        result.resize(total, 0)
        self.offset += total
        return result^

    def write_all[
        origin: Origin[mut=True]
    ](mut self, src: Pointer[UInt8, origin], n: Int) raises:
        """Write exactly ``n`` bytes from ``src`` and advance the offset.

        Raises:
            Error: Tagged ``ValueError`` for a negative size.
        """
        if n < 0:
            raise Error(String("ValueError: negative write size ", n))
        if n == 0:
            return
        var total = 0
        while total < n:
            var want = min(n - total, _READ_CHUNK)
            var chunk = Span(unsafe_ptr=src.unsafe_offset(total), length=want)
            self.handle.write_bytes(chunk)
            total += want
        self.offset += total
