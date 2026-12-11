"""Step 02 gate: memory / Buffer tests.

Coverage:
* 64-byte default and 16/32-byte custom pointer alignment at runtime;
* A5 zero-size owned allocation: non-null pointer, logical ``nbytes == 0``,
  clean drop, and ``zero_fill`` not touching the sentinel byte;
* ``zero_fill`` writes exactly ``nbytes`` zero bytes;
* ``ArcPointer[Buffer]`` shared ownership: multiple clones share the exact
  pointer, mutations are visible across clones, dropping intermediate clones
  keeps the buffer alive, and the last drop calls ``Buffer.__deinit__`` once
  (tracked by an external counter probe);
* ``Buffer.unsafe_from_span``: borrowed buffers have ``owned == False`` and
  their destruction never frees caller-owned memory;
* invalid sizes / alignments raise tagged ``ValueError``.

Mojo 1.2 note: returning a locally constructed ``ArcPointer[Buffer]`` from a
helper function can destroy the moved-from ``Buffer`` early and free the bytes
while the returned handle still points at them.  These tests therefore build
the ``ArcPointer`` inline in the test body, and use ``_consume`` to drop clones
explicitly at a deterministic point.
"""

from std.memory import ArcPointer
from std.memory.alloc import unsafe_alloc
from std.testing import assert_equal, assert_false, assert_true, TestSuite

from mojito.memory import (
    Buffer,
    DEFAULT_ALIGNMENT,
    is_valid_alignment,
    keep_alive,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _consume(var arc: ArcPointer[Buffer]) -> Int:
    """Read the refcount, then drop this reference at function exit."""
    return Int(arc.count())


def _assert_value_error(message: String, must_contain: String) raises:
    assert_true(message.startswith("ValueError: "), message)
    assert_true(message.find(must_contain) >= 0, message)


# ---------------------------------------------------------------------------
# Alignment and zero-size behavior
# ---------------------------------------------------------------------------


def test_allocator_alignment() raises:
    var default_buffer = Buffer(64)
    assert_equal(default_buffer.alignment, DEFAULT_ALIGNMENT)
    assert_equal(DEFAULT_ALIGNMENT, 64)
    assert_true(default_buffer.is_aligned(64))
    assert_true(Int(default_buffer.ptr) % 64 == 0)
    assert_true(default_buffer.is_aligned(64, 64))
    assert_true(default_buffer.is_aligned(16, 16))
    assert_true(default_buffer.is_aligned(8, 8))
    assert_false(default_buffer.is_aligned(16, 1))
    assert_false(default_buffer.is_aligned(8, 4))
    assert_false(default_buffer.is_aligned(0))
    assert_false(default_buffer.is_aligned(-64))
    assert_false(default_buffer.is_aligned(3))

    for alignment in [16, 32]:
        var buffer = Buffer(37, alignment=alignment)
        assert_equal(buffer.alignment, alignment)
        assert_true(buffer.is_aligned(alignment))
        assert_true(Int(buffer.ptr) % alignment == 0)
        assert_true(buffer.is_aligned(alignment, alignment))

    assert_true(is_valid_alignment(1))
    assert_true(is_valid_alignment(16))
    assert_true(is_valid_alignment(32))
    assert_true(is_valid_alignment(64))
    assert_false(is_valid_alignment(0))
    assert_false(is_valid_alignment(-16))
    assert_false(is_valid_alignment(3))
    assert_false(is_valid_alignment(48))


def test_zero_size_allocation_is_non_null() raises:
    var buffer = Buffer(0)
    assert_equal(buffer.nbytes, 0)
    assert_true(buffer.owned)
    assert_equal(buffer.alignment, DEFAULT_ALIGNMENT)
    assert_true(Int(buffer.ptr) != 0)
    assert_true(buffer.is_aligned(64))

    # A5 allocates one byte for a zero-length buffer, so this store is safe.
    buffer.ptr.unsafe_store(0, UInt8(0x5A))
    assert_equal(buffer.ptr.unsafe_load(0), UInt8(0x5A))

    # zero_fill must respect the logical size 0: the sentinel byte is untouched.
    buffer.zero_fill()
    assert_equal(buffer.ptr.unsafe_load(0), UInt8(0x5A))
    keep_alive(buffer)


def test_zero_fill() raises:
    var buffer = Buffer(37)
    for i in range(buffer.nbytes):
        buffer.ptr.unsafe_store(i, UInt8(0xFF))

    buffer.zero_fill()
    for i in range(buffer.nbytes):
        assert_equal(buffer.ptr.unsafe_load(i), UInt8(0))

    # Idempotent.
    buffer.zero_fill()
    assert_equal(buffer.ptr.unsafe_load(0), UInt8(0))
    keep_alive(buffer)


# ---------------------------------------------------------------------------
# Shared ownership / destructor verification
# ---------------------------------------------------------------------------


def test_arcpointer_shared_ownership_and_single_destructor() raises:
    var probe = unsafe_alloc[Int](1)
    probe.unsafe_store(0, 0)

    # --- First buffer: clones share one allocation and one destructor run. ---
    var buffer = Buffer(64)
    buffer.set_destructor_probe(probe)
    buffer.ptr.unsafe_store(0, UInt8(0xA5))

    var first = ArcPointer(buffer^)
    var data = first[].ptr
    var address = Int(data)
    assert_true(address != 0)
    assert_equal(Int(first.count()), 1)
    assert_equal(probe.unsafe_load(0), 0)
    assert_equal(data.unsafe_load(0), UInt8(0xA5))

    # Clone 1: same allocation, refcount 2, writes visible through the original.
    var clone_one = first.copy()
    assert_equal(Int(first.count()), 2)
    assert_equal(Int(clone_one.count()), 2)
    assert_equal(Int(clone_one[].ptr), address)
    data.unsafe_store(1, UInt8(0x3C))
    assert_equal(data.unsafe_load(1), UInt8(0x3C))
    assert_equal(probe.unsafe_load(0), 0)

    # Clone 2: refcount 3; all handles still point at the same bytes.
    var clone_two = first.copy()
    assert_equal(Int(first.count()), 3)
    assert_equal(Int(clone_two.count()), 3)
    assert_equal(Int(clone_two[].ptr), address)
    assert_equal(data.unsafe_load(1), UInt8(0x3C))

    # Drop clone 1.  The payload must survive: count 3 -> 2, probe still 0.
    assert_equal(_consume(clone_one^), 3)
    assert_equal(Int(first.count()), 2)
    assert_equal(probe.unsafe_load(0), 0)
    assert_equal(data.unsafe_load(1), UInt8(0x3C))

    # Drop clone 2.  Count 2 -> 1, payload still alive.
    assert_equal(_consume(clone_two^), 2)
    assert_equal(Int(first.count()), 1)
    assert_equal(probe.unsafe_load(0), 0)
    assert_equal(data.unsafe_load(1), UInt8(0x3C))

    # Mutation through the last handle is still valid.
    data.unsafe_store(2, UInt8(0x5A))
    assert_equal(data.unsafe_load(2), UInt8(0x5A))
    assert_equal(probe.unsafe_load(0), 0)

    # Explicitly drop the last reference: __deinit__ runs exactly once.
    assert_equal(_consume(first^), 1)
    assert_equal(probe.unsafe_load(0), 1)

    # --- Second buffer: independent allocation, one more destructor run. ---
    var buffer_two = Buffer(64)
    buffer_two.set_destructor_probe(probe)
    var second = ArcPointer(buffer_two^)
    var second_data = second[].ptr
    assert_true(Int(second_data) != address)
    assert_equal(Int(second.count()), 1)
    second_data.unsafe_store(0, UInt8(0x11))
    assert_equal(second_data.unsafe_load(0), UInt8(0x11))
    assert_equal(probe.unsafe_load(0), 1)

    assert_equal(_consume(second^), 1)
    assert_equal(probe.unsafe_load(0), 2)

    probe.unsafe_free()


def test_unsafe_from_span_borrowed_drop_does_not_free() raises:
    var raw = unsafe_alloc[UInt8](16, alignment=64)
    raw.unsafe_store(0, UInt8(0xAA))
    raw.unsafe_store(15, UInt8(0xBB))

    var probe = unsafe_alloc[Int](1)
    probe.unsafe_store(0, 0)

    var borrowed = Buffer.unsafe_from_span(raw, 16, alignment=64)
    assert_false(borrowed.owned)
    assert_equal(borrowed.nbytes, 16)
    assert_equal(borrowed.alignment, 64)
    assert_true(borrowed.is_aligned(64))
    assert_equal(Int(borrowed.ptr), Int(raw))
    borrowed.set_destructor_probe(probe)

    var arc = ArcPointer(borrowed^)
    var data = arc[].ptr
    data.unsafe_store(0, UInt8(0x11))
    data.unsafe_store(15, UInt8(0x22))

    # Buffer.__deinit__ runs once for the borrowed buffer but must not free
    # the caller's memory.
    assert_equal(_consume(arc^), 1)
    assert_equal(probe.unsafe_load(0), 1)
    assert_equal(raw.unsafe_load(0), UInt8(0x11))
    assert_equal(raw.unsafe_load(15), UInt8(0x22))

    raw.unsafe_free()
    probe.unsafe_free()


def test_unsafe_from_span_zero_size() raises:
    var raw = unsafe_alloc[UInt8](1, alignment=64)
    raw.unsafe_store(0, UInt8(0x7E))

    var borrowed = Buffer.unsafe_from_span(raw, 0, alignment=64)
    assert_false(borrowed.owned)
    assert_equal(borrowed.nbytes, 0)
    assert_equal(Int(borrowed.ptr), Int(raw))
    borrowed.zero_fill()
    assert_equal(raw.unsafe_load(0), UInt8(0x7E))

    raw.unsafe_free()


# ---------------------------------------------------------------------------
# Invalid inputs
# ---------------------------------------------------------------------------


def test_invalid_nbytes_raise_value_error() raises:
    var caught = False
    try:
        var buffer = Buffer(-1)
        assert_equal(buffer.nbytes, -1)
    except e:
        caught = True
        _assert_value_error(String(e), "nbytes")
    assert_true(caught, "Buffer(-1) must raise ValueError")

    var raw = unsafe_alloc[UInt8](8, alignment=64)
    caught = False
    try:
        var borrowed = Buffer.unsafe_from_span(raw, -1)
        assert_equal(borrowed.nbytes, -1)
    except e:
        caught = True
        _assert_value_error(String(e), "nbytes")
    assert_true(caught, "unsafe_from_span(..., -1) must raise ValueError")
    raw.unsafe_free()


def test_invalid_alignment_raise_value_error() raises:
    for alignment in [-64, -1, 0, 3, 12, 48]:
        var caught = False
        try:
            var buffer = Buffer(8, alignment=alignment)
            assert_equal(buffer.alignment, alignment)
        except e:
            caught = True
            _assert_value_error(String(e), "alignment")
        assert_true(caught, "Buffer(8, bad alignment) must raise ValueError")

    var raw = unsafe_alloc[UInt8](8, alignment=64)
    for alignment in [-1, 0, 3, 12, 48]:
        var caught = False
        try:
            var borrowed = Buffer.unsafe_from_span(raw, 8, alignment=alignment)
            assert_equal(borrowed.alignment, alignment)
        except e:
            caught = True
            _assert_value_error(String(e), "alignment")
        assert_true(
            caught, "unsafe_from_span(..., bad alignment) must raise ValueError"
        )

    # A pointer that does not satisfy the claimed alignment is rejected.
    var misaligned = raw.unsafe_offset(1)
    var caught = False
    try:
        var borrowed = Buffer.unsafe_from_span(misaligned, 4, alignment=64)
        assert_equal(borrowed.alignment, 64)
    except e:
        caught = True
        _assert_value_error(String(e), "aligned")
    assert_true(caught, "misaligned borrowed pointer must raise ValueError")

    raw.unsafe_free()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
