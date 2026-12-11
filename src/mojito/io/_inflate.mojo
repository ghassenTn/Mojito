"""Pure-Mojo DEFLATE (RFC 1951) decompressor for ``mojito.io`` (Step V14-3c).

The decoder covers every block type required by NumPy/zlib streams:

- ``BTYPE=00`` stored blocks (with ``NLEN`` validation),
- ``BTYPE=01`` fixed Huffman blocks,
- ``BTYPE=10`` dynamic Huffman blocks with the repeat symbols 16/17/18.

Decoding uses a direct 15-bit lookup table per alphabet.  Every distance and
match length is checked against the bytes produced so far, and the output is
allocated at exactly the ZIP member's declared uncompressed size, so a
malformed stream can never write out of bounds (``IO-D15``).
"""

from std.collections import List

from mojito.memory import keep_alive


comptime _TABLE_BITS = 15
"""Direct lookup width (maximum DEFLATE code length)."""

comptime _TABLE_SIZE = 1 << _TABLE_BITS
"""Entries in one direct decode table."""

comptime _CODE_LENGTH_ORDER = (
    16,
    17,
    18,
    0,
    8,
    7,
    9,
    6,
    10,
    5,
    11,
    4,
    12,
    3,
    13,
    2,
    14,
    1,
    15,
)
"""RFC 1951 §3.2.7 order for the code-length alphabet."""


def _reverse_bits(code: Int, nbits: Int) -> Int:
    """Reverse the low ``nbits`` of ``code``."""
    var result = 0
    var value = code
    for _ in range(nbits):
        result = (result << 1) | (value & 1)
        value >>= 1
    return result


def _length_base(symbol: Int) -> Int:
    """Base length encoded by ``symbol`` (257..285)."""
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


def _length_extra_bits(symbol: Int) -> Int:
    """Extra length bits carried by ``symbol``."""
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


def _distance_base(symbol: Int) -> Int:
    """Base distance encoded by ``symbol`` (0..29)."""
    if symbol < 4:
        return symbol + 1
    var k = 1 + (symbol - 4) // 2
    var t = (symbol - 4) % 2
    return (1 << (k + 1)) + 1 + t * (1 << k)


def _distance_extra_bits(symbol: Int) -> Int:
    """Extra distance bits carried by ``symbol``."""
    if symbol < 4:
        return 0
    return 1 + (symbol - 4) // 2


def _invalid(reason: String) raises:
    """Raise the tagged ``invalid deflate stream`` error."""
    raise Error(String("ValueError: invalid deflate stream: ", reason))


# ---------------------------------------------------------------------------
# LSB-first bit reader
# ---------------------------------------------------------------------------


struct _BitReader(Movable):
    """LSB-first bit reader over an owned byte list."""

    var data: List[UInt8]
    """Compressed bytes (owned for the reader's lifetime)."""

    var pos: Int
    """Next byte index to pull into the accumulator."""

    var size: Int
    """Total number of compressed bytes."""

    var acc: UInt64
    """Buffered bits, least significant first."""

    var count: Int
    """Number of valid bits in :attr:`acc`."""

    def __init__(out self, var data: List[UInt8]):
        """Take ownership of ``data`` and prepare to decode it."""
        self.data = data^
        self.pos = 0
        self.size = len(self.data)
        self.acc = 0
        self.count = 0

    def fill(mut self, nbits: Int):
        """Buffer at least ``nbits`` bits when input bytes remain."""
        while self.count < nbits and self.pos < self.size:
            self.acc |= UInt64(self.data[self.pos]) << UInt64(self.count)
            self.pos += 1
            self.count += 8

    def read_bits(mut self, nbits: Int) raises -> Int:
        """Consume and return ``nbits`` bits, raising on truncation."""
        self.fill(nbits)
        if self.count < nbits:
            _invalid("truncated stream")
        var mask = (UInt64(1) << UInt64(nbits)) - 1
        var value = self.acc & mask
        self.acc >>= UInt64(nbits)
        self.count -= nbits
        return Int(value)

    def align_to_byte(mut self):
        """Discard the remaining bits of the current partial byte."""
        var drop = self.count % 8
        self.acc >>= UInt64(drop)
        self.count -= drop


# ---------------------------------------------------------------------------
# Direct Huffman table
# ---------------------------------------------------------------------------


struct _HuffTable(Movable):
    """Direct 15-bit decode table; each entry packs ``(symbol, length)``.

    The low 16 bits hold the symbol and the high 16 bits hold the code length
    (zero marks an unused slot).  Entries are ``Int32`` so one table costs
    128 KiB, rebuilt only once per block.
    """

    var table: List[Int32]
    """``2^15`` packed entries."""

    var has_codes: Bool
    """``False`` for an alphabet with no symbols (empty distance tree)."""

    def __init__(out self):
        """Create an empty table."""
        self.table = List[Int32](length=_TABLE_SIZE, fill=0)
        self.has_codes = False

    def build(
        mut self,
        lengths: List[Int],
        start: Int,
        count: Int,
        allow_incomplete: Bool,
    ) raises:
        """Populate the table from ``lengths[start:start+count]``.

        Args:
            lengths: Per-symbol code lengths in ``0..15``.
            start: First symbol index to read.
            count: Number of symbols in this alphabet.
            allow_incomplete: Permit a single one-bit distance code.

        Raises:
            Error: Tagged ``ValueError`` for invalid or over-subscribed codes.
        """
        var counts = List[Int](length=16, fill=0)
        var total = 0
        for i in range(count):
            var length = lengths[start + i]
            if length < 0 or length > _TABLE_BITS:
                _invalid("code length out of range")
            if length > 0:
                counts[length] += 1
                total += 1
        if total == 0:
            self.has_codes = False
            return
        var filled = 0
        for length in range(1, _TABLE_BITS + 1):
            filled += counts[length] << (_TABLE_BITS - length)
        if filled != _TABLE_SIZE:
            if not (allow_incomplete and total == 1 and counts[1] == 1):
                _invalid("incomplete or over-subscribed Huffman tree")
        var next_code = List[Int](length=16, fill=0)
        var code = 0
        for length in range(1, _TABLE_BITS + 1):
            code = (code + counts[length - 1]) << 1
            next_code[length] = code
        for symbol in range(count):
            var length = lengths[start + symbol]
            if length == 0:
                continue
            var current = next_code[length]
            next_code[length] = current + 1
            var reversed = _reverse_bits(current, length)
            var step = 1 << length
            var packed = Int32((symbol & 0xFFFF) | (length << 16))
            var index = reversed
            while index < _TABLE_SIZE:
                self.table[index] = packed
                index += step
        self.has_codes = True
        keep_alive(self.table)

    def build_fixed_literal(mut self) raises:
        """Populate the RFC 1951 fixed literal/length alphabet."""
        var lengths = List[Int](length=288, fill=0)
        for i in range(288):
            if i < 144:
                lengths[i] = 8
            elif i < 256:
                lengths[i] = 9
            elif i < 280:
                lengths[i] = 7
            else:
                lengths[i] = 8
        self.build(lengths, 0, 288, False)

    def build_fixed_distance(mut self) raises:
        """Populate the RFC 1951 fixed distance alphabet (32 five-bit codes)."""
        var lengths = List[Int](length=32, fill=5)
        self.build(lengths, 0, 32, False)

    def decode(self, mut reader: _BitReader) raises -> Int:
        """Decode one symbol, consuming its code length from ``reader``."""
        if not self.has_codes:
            _invalid("missing Huffman tree")
        reader.fill(_TABLE_BITS)
        if reader.count < 1:
            _invalid("truncated stream")
        var entry = Int(self.table[Int(reader.acc & UInt64(0x7FFF))])
        var length = entry >> 16
        if length == 0:
            _invalid("invalid Huffman code")
        if length > reader.count:
            _invalid("truncated Huffman code")
        reader.acc >>= UInt64(length)
        reader.count -= length
        return entry & 0xFFFF


# ---------------------------------------------------------------------------
# Block decoding
# ---------------------------------------------------------------------------


struct _Inflater(Movable):
    """Stateful block decoder writing into an exactly-sized output list."""

    var reader: _BitReader
    """Bit stream over the compressed member bytes."""

    var out: List[UInt8]
    """Output buffer, exactly ``expected`` bytes."""

    var out_pos: Int
    """Number of bytes produced so far."""

    var expected: Int
    """Declared uncompressed size from the ZIP directory."""

    def __init__(out self, var data: List[UInt8], expected: Int) raises:
        """Prepare an inflater for exactly ``expected`` output bytes."""
        if expected < 0:
            raise Error(String("ValueError: negative output size ", expected))
        self.reader = _BitReader(data^)
        self.out = List[UInt8](length=expected, fill=0)
        self.out_pos = 0
        self.expected = expected

    def emit(mut self, byte: UInt8) raises:
        """Append one literal byte."""
        if self.out_pos >= self.expected:
            _invalid("output larger than declared size")
        self.out[self.out_pos] = byte
        self.out_pos += 1

    def copy_match(mut self, distance: Int, length: Int) raises:
        """Copy ``length`` bytes from ``distance`` back, allowing overlap."""
        if distance < 1 or distance > self.out_pos:
            _invalid("distance beyond produced output")
        var end = self.out_pos + length
        if end > self.expected:
            _invalid("output larger than declared size")
        var index = self.out_pos
        while index < end:
            self.out[index] = self.out[index - distance]
            index += 1
        self.out_pos = end

    def decode_compressed(mut self, lit: _HuffTable, dist: _HuffTable) raises:
        """Decode one fixed or dynamic Huffman block."""
        while True:
            var symbol = lit.decode(self.reader)
            if symbol < 256:
                self.emit(UInt8(symbol))
            elif symbol == 256:
                return
            elif symbol <= 285:
                var length = _length_base(symbol)
                var extra = _length_extra_bits(symbol)
                if extra > 0:
                    length += self.reader.read_bits(extra)
                var dsymbol = dist.decode(self.reader)
                if dsymbol > 29:
                    _invalid("invalid distance code")
                var distance = _distance_base(dsymbol)
                var dextra = _distance_extra_bits(dsymbol)
                if dextra > 0:
                    distance += self.reader.read_bits(dextra)
                self.copy_match(distance, length)
            else:
                _invalid("invalid length code")

    def read_dynamic_tables(
        mut self, mut lit: _HuffTable, mut dist: _HuffTable
    ) raises:
        """Parse one dynamic-block header and build its two alphabets."""
        var hlit = self.reader.read_bits(5) + 257
        var hdist = self.reader.read_bits(5) + 1
        var hclen = self.reader.read_bits(4) + 4
        var order = List[Int](length=19, fill=0)
        order[0] = 16
        order[1] = 17
        order[2] = 18
        order[3] = 0
        order[4] = 8
        order[5] = 7
        order[6] = 9
        order[7] = 6
        order[8] = 10
        order[9] = 5
        order[10] = 11
        order[11] = 4
        order[12] = 12
        order[13] = 3
        order[14] = 13
        order[15] = 2
        order[16] = 14
        order[17] = 1
        order[18] = 15
        var cl_lengths = List[Int](length=19, fill=0)
        for i in range(hclen):
            cl_lengths[order[i]] = self.reader.read_bits(3)
        var code_table = _HuffTable()
        code_table.build(cl_lengths, 0, 19, False)
        var total = hlit + hdist
        var lengths = List[Int](length=total, fill=0)
        var index = 0
        while index < total:
            var symbol = code_table.decode(self.reader)
            if symbol < 16:
                lengths[index] = symbol
                index += 1
            elif symbol == 16:
                if index == 0:
                    _invalid("repeat with no previous length")
                var repeat = self.reader.read_bits(2) + 3
                if index + repeat > total:
                    _invalid("code-length repeat overflow")
                var previous = lengths[index - 1]
                for _ in range(repeat):
                    lengths[index] = previous
                    index += 1
            elif symbol == 17:
                var repeat = self.reader.read_bits(3) + 3
                if index + repeat > total:
                    _invalid("code-length repeat overflow")
                index += repeat
            else:
                var repeat = self.reader.read_bits(7) + 11
                if index + repeat > total:
                    _invalid("code-length repeat overflow")
                index += repeat
        if lengths[256] == 0:
            _invalid("missing end-of-block code")
        lit.build(lengths, 0, hlit, False)
        dist.build(lengths, hlit, hdist, True)

    def run(mut self) raises:
        """Decode blocks until ``BFINAL`` and verify the exact output size."""
        var fixed_lit = _HuffTable()
        fixed_lit.build_fixed_literal()
        var fixed_dist = _HuffTable()
        fixed_dist.build_fixed_distance()
        var final = False
        while not final:
            final = self.reader.read_bits(1) == 1
            var btype = self.reader.read_bits(2)
            if btype == 0:
                self.reader.align_to_byte()
                var length = self.reader.read_bits(16)
                var nlength = self.reader.read_bits(16)
                if (length ^ 0xFFFF) != nlength:
                    _invalid("stored block NLEN mismatch")
                for _ in range(length):
                    self.emit(UInt8(self.reader.read_bits(8)))
            elif btype == 1:
                self.decode_compressed(fixed_lit, fixed_dist)
            elif btype == 2:
                var lit = _HuffTable()
                var dist = _HuffTable()
                self.read_dynamic_tables(lit, dist)
                self.decode_compressed(lit, dist)
            else:
                _invalid("reserved block type")
        if self.out_pos != self.expected:
            _invalid("output size differs from declared size")
        keep_alive(self.out)
        keep_alive(self.reader.data)


def inflate(var data: List[UInt8], expected_size: Int) raises -> List[UInt8]:
    """Decompress one raw DEFLATE stream to exactly ``expected_size`` bytes.

    Args:
        data: Raw DEFLATE bytes (no zlib/gzip wrapper).
        expected_size: Declared uncompressed size.

    Returns:
        The decompressed bytes.

    Raises:
        Error: Tagged ``ValueError`` for malformed or truncated streams.
    """
    var inflater = _Inflater(data^, expected_size)
    inflater.run()
    return inflater.out.copy()
