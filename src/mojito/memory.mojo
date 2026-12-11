"""Byte storage for mojito (Step 02).

NumPy arrays share one byte buffer across views; this module provides that
storage primitive:

* :class:`Buffer` owns (or borrows) a contiguous, aligned byte range,
* :class:`ArcPointer[Buffer]` is the shared-ownership handle used by every
  ``NDArray`` view (Step 03+),
* :func:`is_valid_alignment` validates the power-of-two alignment contract.

Amendment A5 (binding)
----------------------

Owned buffers always allocate ``max(nbytes, 1)`` bytes, so ``ptr`` is **never
null**, even when the logical size is zero.  ``nbytes`` keeps the true logical
size (``0`` for an empty array).  Non-owning buffers are created only through
:meth:`Buffer.unsafe_from_span`, which sets ``owned = False`` so
``__deinit__`` never frees caller-owned memory.

Mojo 1.2 ownership note
-----------------------

``Buffer`` is move-only and deliberately **not** ``Copyable``.  It defines an
explicit move constructor so ownership travels with the byte range; do not add
``Copyable`` to ``Buffer``; share it via ``ArcPointer`` instead.

Toolchain pitfall: in Mojo 1.2, returning a locally constructed
``ArcPointer[Buffer]`` from a helper function can run the moved-from
``Buffer`` destructor early and free the bytes while the returned handle still
points at them.  Construct the ``ArcPointer`` at its final use site (or store
it in an owning struct) rather than returning it from a factory function.  The
Step 02 tests build their handles inline for this reason.

Alignment
---------

The default alignment is :comptime:`DEFAULT_ALIGNMENT` (64 bytes, sufficient
for AVX-512 loads).  Any positive power of two is accepted.  NumPy's default
malloc alignment is 16 bytes, but exposing 64 is safe and keeps the ``ALIGNED``
flag true for every supported dtype.
"""

from std.collections import Optional
from std.memory import ArcPointer, Pointer
from std.memory.alloc import unsafe_alloc


comptime DEFAULT_ALIGNMENT = 64
"""Default byte alignment for owned buffers (AVX-512 friendly)."""


@always_inline
def keep_alive[T: AnyType](imm value: T):
    """Anchor ``value``'s ASAP lifetime until at least this point (zero cost).

    Mojo 1.2 destroys locals immediately after their last tracked use; loading
    or storing through an untracked raw ``Pointer`` obtained from
    ``data_ptr()``, ``buffer_ptr()``, or ``ScratchBuf.ptr`` does not extend the
    owner's lifetime. Calling ``keep_alive(owner)`` after the raw-pointer loop
    forces Mojo's lifetime pass to place ``__deinit__`` after all raw accesses.
    """
    var p = Pointer(to=value)
    _ = p


def is_valid_alignment(alignment: Int) -> Bool:
    """Return whether ``alignment`` is a positive power of two.

    ``0``, negative values, and non-powers-of-two (3, 12, 48, ...) are invalid.
    """
    return alignment > 0 and (alignment & (alignment - 1)) == 0


def _validate_buffer_args(nbytes: Int, alignment: Int) raises:
    """Validate the A5 constructor contract, raising tagged ``ValueError``."""
    if nbytes < 0:
        raise Error(
            String("ValueError: Buffer nbytes must be >= 0, got ", nbytes)
        )
    if not is_valid_alignment(alignment):
        raise Error(
            String(
                (
                    "ValueError: Buffer alignment must be a positive power of"
                    " two, got "
                ),
                alignment,
            )
        )


struct Buffer(Deinitable, Movable):
    """Owned or borrowed contiguous byte storage.

    Owned construction allocates ``max(nbytes, 1)`` bytes with the requested
    alignment, so the A5 invariants hold:

    * ``ptr`` is non-null for every owned buffer, including ``nbytes == 0``;
    * ``nbytes`` is the true logical byte count (may be zero);
    * ``owned`` controls whether ``__deinit__`` releases the memory.

    The buffer is normally wrapped in ``ArcPointer[Buffer]`` immediately after
    construction.  It is move-only; see the module docstring.
    """

    var ptr: Pointer[UInt8, MutUntrackedOrigin]
    """Start of the byte range; non-null for owned buffers."""

    var nbytes: Int
    """Logical byte count (the true allocation size may be one byte larger)."""

    var owned: Bool
    """``True`` for ``Buffer(...)``, ``False`` for ``unsafe_from_span(...)``."""

    var alignment: Int
    """Guaranteed alignment of ``ptr`` in bytes."""

    var writable: Bool
    """Root writeability state shared by every view of this buffer.

    An owning ``NDArray`` clears this when its ``WRITEABLE`` flag is cleared;
    views use it to decide whether ``setflags(writeable=True)`` is legal.
    """

    var destructor_probe: Optional[Pointer[Int, MutUntrackedOrigin]]
    """Test/diagnostic hook: incremented once from ``__deinit__``."""

    def __init__(
        out self, nbytes: Int, alignment: Int = DEFAULT_ALIGNMENT
    ) raises:
        """Allocate an owned buffer of ``nbytes`` bytes.

        Args:
            nbytes: Logical byte count; must be ``>= 0``.
            alignment: Positive power-of-two byte alignment (default 64).

        Raises:
            Error: Tagged ``ValueError`` if ``nbytes`` is negative or
                ``alignment`` is not a positive power of two.
        """
        _validate_buffer_args(nbytes, alignment)
        # A5: allocate at least one byte so `ptr` is never null.  The logical
        # size stored below remains exactly `nbytes` (0 for empty arrays).
        self.ptr = unsafe_alloc[UInt8](max(nbytes, 1), alignment=alignment)
        self.nbytes = nbytes
        self.owned = True
        self.alignment = alignment
        self.writable = True
        self.destructor_probe = None

    def __init__(
        out self,
        *,
        unsafe_nbytes: Int,
        alignment: Int = DEFAULT_ALIGNMENT,
    ):
        """Internal non-raising allocation for already-validated sizes.

        ``NDArray.copy()`` must be non-raising to override ``Copyable.copy()``;
        its byte count is derived from validated metadata and can never be
        negative.  Prefer the checked ``Buffer(nbytes, ...)`` constructor for
        all user-facing allocation.
        """
        self.ptr = unsafe_alloc[UInt8](
            max(unsafe_nbytes, 1), alignment=alignment
        )
        self.nbytes = unsafe_nbytes
        self.owned = True
        self.alignment = alignment
        self.writable = True
        self.destructor_probe = None

    def __init__(
        out self,
        *,
        unsafe_borrowed_ptr: Pointer[UInt8, MutUntrackedOrigin],
        nbytes: Int,
        alignment: Int,
    ) raises:
        """Internal borrowing constructor; use :meth:`unsafe_from_span`."""
        _validate_buffer_args(nbytes, alignment)
        if Int(unsafe_borrowed_ptr) % alignment != 0:
            raise Error(
                String(
                    "ValueError: Buffer borrowed pointer is not aligned to ",
                    alignment,
                    " bytes",
                )
            )
        self.ptr = unsafe_borrowed_ptr
        self.nbytes = nbytes
        self.owned = False
        self.alignment = alignment
        self.writable = True
        self.destructor_probe = None

    def __init__(out self, *, deinit move: Self):
        """Transfer ownership from ``move`` (Mojo 1.2 move constructor)."""
        self.ptr = move.ptr
        self.nbytes = move.nbytes
        self.owned = move.owned
        self.alignment = move.alignment
        self.writable = move.writable
        self.destructor_probe = move.destructor_probe

    @staticmethod
    def unsafe_from_span(
        ptr: Pointer[UInt8, MutUntrackedOrigin],
        nbytes: Int,
        alignment: Int = 1,
    ) raises -> Self:
        """Wrap caller-owned memory without taking ownership.

        Amendment A5: this is the only non-owning constructor, and its name
        marks the lifetime contract.  The caller guarantees that ``ptr`` stays
        valid and writable for at least ``nbytes`` bytes for the entire
        lifetime of every ``NDArray`` view that references this buffer.

        Args:
            ptr: Start of the borrowed byte range (non-null by type).
            nbytes: Logical byte count; must be ``>= 0``.
            alignment: Known alignment of ``ptr`` (default 1).

        Returns:
            A ``Buffer`` with ``owned = False``.

        Raises:
            Error: Tagged ``ValueError`` for invalid sizes, alignment, or a
                pointer that does not satisfy the claimed alignment.
        """
        return Buffer(
            unsafe_borrowed_ptr=ptr, nbytes=nbytes, alignment=alignment
        )

    def is_aligned(self, alignment: Int, byte_offset: Int = 0) -> Bool:
        """Return whether ``ptr + byte_offset`` is aligned to ``alignment``.

        Invalid alignments (zero, negative, non-power-of-two) return ``False``
        instead of performing an undefined modulo.  ``byte_offset`` accounts
        for a view's byte offset when checking later ``NDArray`` views.
        """
        if not is_valid_alignment(alignment):
            return False
        return (Int(self.ptr) + byte_offset) % alignment == 0

    def zero_fill(mut self):
        """Zero exactly ``self.nbytes`` bytes (no-op when ``nbytes == 0``).

        This is the primitive later used by ``zeros()`` creation.  It respects
        the logical size: the extra A5 sentinel byte of a zero-length buffer is
        left untouched.
        """
        if self.nbytes > 0:
            for i in range(self.nbytes):
                self.ptr.unsafe_store(i, UInt8(0))

    def set_destructor_probe(
        mut self, counter: Pointer[Int, MutUntrackedOrigin]
    ):
        """Install an external counter incremented once by ``__deinit__``.

        The counter must live outside this buffer's memory (tests allocate it
        separately).  Production code leaves the probe unset.
        """
        self.destructor_probe = Optional(counter)

    def __deinit__(deinit self):
        """Free owned memory (never borrowed memory) and fire the probe."""
        if self.owned:
            self.ptr.unsafe_free()
        if case .Some(counter) = self.destructor_probe:
            counter.unsafe_store(0, counter.unsafe_load(0) + 1)
