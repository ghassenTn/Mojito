"""CRC-32 (IEEE 802.3) for ``mojito.io`` ZIP members (Step V14-3b).

The implementation uses the standard reflected polynomial ``0xEDB88320``,
initial state ``0xFFFFFFFF``, and a final XOR.  The reference vector is
``crc32(b"123456789") == 0xCBF43926``.

The 256-entry table is rebuilt per call rather than cached in a module global:
Mojo 1.2 forbids mutable global state, and one 1 KiB allocation per CRC call
is negligible compared with the payload scan itself.
"""

from std.collections import List
from std.memory import Pointer

from mojito.memory import keep_alive


comptime CRC32_POLYNOMIAL = UInt32(0xEDB88320)
"""Reflected IEEE 802.3 polynomial."""

comptime CRC32_INITIAL = UInt32(0xFFFFFFFF)
"""Initial CRC register (pre-inverted)."""

comptime CRC32_XOR_OUT = UInt32(0xFFFFFFFF)
"""Final XOR applied to the register."""


def _crc32_table() -> List[UInt32]:
    """Build the standard 256-entry reflected CRC-32 lookup table."""
    var table = List[UInt32](length=256, fill=0)
    for i in range(256):
        var value = UInt32(i)
        for _ in range(8):
            if (value & UInt32(1)) != 0:
                value = (value >> 1) ^ CRC32_POLYNOMIAL
            else:
                value >>= 1
        table[i] = value
    keep_alive(table)
    return table^


def crc32(data: List[UInt8]) -> UInt32:
    """Return the ZIP/IEEE CRC-32 of ``data``.

    Args:
        data: Bytes to checksum.

    Returns:
        The unsigned 32-bit CRC.
    """
    var table = _crc32_table()
    var crc = CRC32_INITIAL
    var count = len(data)
    var ptr = data.unsafe_ptr()
    for i in range(count):
        var index = Int((crc ^ UInt32(ptr.unsafe_load(i))) & UInt32(0xFF))
        crc = (crc >> 8) ^ table[index]
    keep_alive(table)
    return crc ^ CRC32_XOR_OUT


def crc32_update[
    origin: Origin[mut=True]
](state: UInt32, ptr: Pointer[UInt8, origin], n: Int) -> UInt32:
    """Return ``crc32(prefix ++ ptr[0..n])`` given the running ``state``.

    Args:
        state: A previously returned CRC value (before final XOR semantics are
            reapplied internally).
        ptr: Start of the extra bytes.
        n: Number of extra bytes.

    Returns:
        The updated CRC.
    """
    var table = _crc32_table()
    var crc = state ^ CRC32_XOR_OUT
    for i in range(n):
        var index = Int((crc ^ UInt32(ptr.unsafe_load(i))) & UInt32(0xFF))
        crc = (crc >> 8) ^ table[index]
    keep_alive(table)
    return crc ^ CRC32_XOR_OUT
