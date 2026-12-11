"""Pure-Mojo DEFLATE (RFC 1951) compressor for ``mojito.io`` (Step V14-3c).

The encoder emits a single final fixed-Huffman block (``BFINAL=1``,
``BTYPE=01``) driven by a greedy hash-chain LZ77 matcher over a 32 KiB window.
Fixed Huffman keeps the compressor small and deterministic; the inflater covers
the full format (stored/fixed/dynamic), so NumPy-written ``savez_compressed``
archives always load (``IO-D7``).

No zlib FFI and no ``dlopen``: the bit writer, code tables, and match finder
are all native Mojo.
"""

from std.collections import List

from mojito.memory import keep_alive


comptime _WINDOW = 32768
"""Maximum backward match distance (RFC 1951)."""

comptime _MIN_MATCH = 3
"""Shortest accepted LZ77 match."""

comptime _MAX_MATCH = 258
"""Longest encodable LZ77 match."""

comptime _MAX_CHAIN = 128
"""Hash-chain candidates examined per position."""

comptime _NICE_LENGTH = 128
"""Stop searching once a match this long is found."""

comptime _HASH_BITS = 15
"""Hash table width; 32K buckets keeps chains short for float payloads."""

comptime _HASH_SIZE = 1 << _HASH_BITS
"""Number of hash buckets."""


# ---------------------------------------------------------------------------
# Fixed Huffman tables (RFC 1951 §3.2.6)
# ---------------------------------------------------------------------------


def _reverse_bits(code: Int, nbits: Int) -> UInt32:
    """Reverse the low ``nbits`` of ``code`` (canonical codes are MSB-first)."""
    var result = UInt32(0)
    var value = UInt32(code)
    for _ in range(nbits):
        result = (result << 1) | (value & UInt32(1))
        value >>= 1
    return result


def _length_symbol(length: Int) -> Int:
    """Return the RFC 1951 length code (257..285) for ``length``."""
    if length <= 10:
        return 257 + (length - 3)
    if length <= 18:
        return 265 + (length - 11) // 2
    if length <= 34:
        return 269 + (length - 19) // 4
    if length <= 66:
        return 273 + (length - 35) // 8
    if length <= 130:
        return 277 + (length - 67) // 16
    if length <= 257:
        return 281 + (length - 131) // 32
    return 285


def _length_extra_bits(symbol: Int) -> Int:
    """Number of extra length bits carried by ``symbol``."""
    if symbol <= 264:
        return 0
    if symbol <= 268:
        return 1
    if symbol <= 272:
        return 2
    if symbol <= 276:
        return 3
    if symbol <= 280:
        return 4
    if symbol <= 284:
        return 5
    return 0


def _length_base(symbol: Int) -> Int:
    """Base length encoded by ``symbol`` before adding extra bits."""
    if symbol <= 264:
        return 3 + (symbol - 257)
    if symbol <= 268:
        return 11 + 2 * (symbol - 265)
    if symbol <= 272:
        return 19 + 4 * (symbol - 269)
    if symbol <= 276:
        return 35 + 8 * (symbol - 273)
    if symbol <= 280:
        return 67 + 16 * (symbol - 277)
    if symbol <= 284:
        return 131 + 32 * (symbol - 281)
    return 258


def _distance_symbol(distance: Int) -> Int:
    """Return the RFC 1951 distance code (0..29) for ``distance``."""
    if distance <= 4:
        return distance - 1
    if distance <= 8:
        return 4 + (distance - 5) // 2
    if distance <= 16:
        return 6 + (distance - 9) // 4
    if distance <= 32:
        return 8 + (distance - 17) // 8
    if distance <= 64:
        return 10 + (distance - 33) // 16
    if distance <= 128:
        return 12 + (distance - 65) // 32
    if distance <= 256:
        return 14 + (distance - 129) // 64
    if distance <= 512:
        return 16 + (distance - 257) // 128
    if distance <= 1024:
        return 18 + (distance - 513) // 256
    if distance <= 2048:
        return 20 + (distance - 1025) // 512
    if distance <= 4096:
        return 22 + (distance - 2049) // 1024
    if distance <= 8192:
        return 24 + (distance - 4097) // 2048
    if distance <= 16384:
        return 26 + (distance - 8193) // 4096
    return 28 + (distance - 16385) // 8192


def _distance_extra_bits(symbol: Int) -> Int:
    """Number of extra distance bits carried by ``symbol``."""
    if symbol < 4:
        return 0
    return 1 + (symbol - 4) // 2


def _distance_base(symbol: Int) -> Int:
    """Base distance encoded by ``symbol`` before adding extra bits."""
    if symbol < 4:
        return symbol + 1
    var k = 1 + (symbol - 4) // 2
    var t = (symbol - 4) % 2
    return (1 << (k + 1)) + 1 + t * (1 << k)


# ---------------------------------------------------------------------------
# LSB-first bit writer
# ---------------------------------------------------------------------------


struct _BitWriter(Movable):
    """Append-only LSB-first bit stream with a growable byte buffer."""

    var buf: List[UInt8]
    """Completed bytes plus the partially filled accumulator."""

    var acc: UInt64
    """Pending low-order bits (LSB first)."""

    var count: Int
    """Number of valid bits in :attr:`acc` (``0..7`` after each flush)."""

    def __init__(out self):
        """Create an empty bit stream."""
        self.buf = List[UInt8]()
        self.acc = 0
        self.count = 0

    def write_bits(mut self, value: UInt32, nbits: Int):
        """Append ``nbits`` low bits of ``value``, least significant first."""
        self.acc |= UInt64(value) << UInt64(self.count)
        self.count += nbits
        while self.count >= 8:
            self.buf.append(UInt8(self.acc & UInt64(0xFF)))
            self.acc >>= 8
            self.count -= 8

    def write_code(mut self, code: Int, nbits: Int):
        """Append one canonical Huffman code, reversing it for the stream."""
        self.write_bits(_reverse_bits(code, nbits), nbits)

    def finish(mut self) -> List[UInt8]:
        """Zero-pad to a byte boundary and return the owned byte list."""
        if self.count > 0:
            self.buf.append(UInt8(self.acc & UInt64(0xFF)))
            self.acc = 0
            self.count = 0
        return self.buf.copy()


# ---------------------------------------------------------------------------
# Fixed-Huffman symbol emission
# ---------------------------------------------------------------------------


def _emit_symbol(mut writer: _BitWriter, symbol: Int):
    """Emit one literal/length/EOB symbol with the fixed Huffman code."""
    if symbol < 144:
        writer.write_code(0x30 + symbol, 8)
    elif symbol < 256:
        writer.write_code(0x190 + (symbol - 144), 9)
    elif symbol < 280:
        writer.write_code(symbol - 256, 7)
    else:
        writer.write_code(0xC0 + (symbol - 280), 8)


def _emit_match(mut writer: _BitWriter, length: Int, distance: Int):
    """Emit one LZ77 ``(length, distance)`` pair."""
    var symbol = _length_symbol(length)
    _emit_symbol(writer, symbol)
    var extra = _length_extra_bits(symbol)
    if extra > 0:
        writer.write_bits(UInt32(length - _length_base(symbol)), extra)
    var dsymbol = _distance_symbol(distance)
    writer.write_code(dsymbol, 5)
    var dextra = _distance_extra_bits(dsymbol)
    if dextra > 0:
        writer.write_bits(UInt32(distance - _distance_base(dsymbol)), dextra)


# ---------------------------------------------------------------------------
# Hash-chain matcher
# ---------------------------------------------------------------------------


def _hash3[
    origin: Origin[mut=False]
](ptr: Pointer[UInt8, origin], pos: Int) -> Int:
    """Hash the three bytes starting at ``pos`` into ``[0, _HASH_SIZE)``."""
    var a = Int(ptr.unsafe_load(pos))
    var b = Int(ptr.unsafe_load(pos + 1))
    var c = Int(ptr.unsafe_load(pos + 2))
    return ((a << 10) ^ (b << 5) ^ c) & (_HASH_SIZE - 1)


def _insert[
    origin: Origin[mut=False]
](
    ptr: Pointer[UInt8, origin],
    pos: Int,
    count: Int,
    mut head: List[Int],
    mut prev: List[Int],
):
    """Insert ``pos`` into the hash chain when a full 3-byte hash exists."""
    if pos + 2 < count:
        var h = _hash3(ptr, pos)
        prev[pos] = head[h]
        head[h] = pos


def deflate(data: List[UInt8]) -> List[UInt8]:
    """Compress ``data`` as one fixed-Huffman DEFLATE block.

    Args:
        data: Raw bytes to compress.

    Returns:
        The raw DEFLATE stream (no zlib/gzip wrapper).
    """
    var count = len(data)
    var writer = _BitWriter()
    writer.write_bits(1, 1)
    writer.write_bits(1, 2)
    if count == 0:
        _emit_symbol(writer, 256)
        return writer.finish()
    var ptr = data.unsafe_ptr()
    var head = List[Int](length=_HASH_SIZE, fill=-1)
    var prev = List[Int](length=count, fill=-1)
    var pos = 0
    while pos < count:
        var best_len = 0
        var best_dist = 0
        if pos + _MIN_MATCH <= count:
            var h = _hash3(ptr, pos)
            var candidate = head[h]
            var chain = 0
            var limit = min(_MAX_MATCH, count - pos)
            while candidate >= 0 and chain < _MAX_CHAIN:
                var distance = pos - candidate
                if distance > _WINDOW:
                    break
                var length = 0
                while length < limit and ptr.unsafe_load(
                    candidate + length
                ) == ptr.unsafe_load(pos + length):
                    length += 1
                if length > best_len:
                    best_len = length
                    best_dist = distance
                    if length >= _NICE_LENGTH:
                        break
                candidate = prev[candidate]
                chain += 1
        if best_len >= _MIN_MATCH:
            _emit_match(writer, best_len, best_dist)
            var end = pos + best_len
            var insert_at = pos
            while insert_at < end:
                _insert(ptr, insert_at, count, head, prev)
                insert_at += 1
            pos = end
        else:
            _emit_symbol(writer, Int(ptr.unsafe_load(pos)))
            _insert(ptr, pos, count, head, prev)
            pos += 1
    _emit_symbol(writer, 256)
    keep_alive(head)
    keep_alive(prev)
    return writer.finish()
