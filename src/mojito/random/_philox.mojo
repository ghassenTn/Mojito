"""Bit-exact ``Philox`` (``Philox4x64-10``) counter-based bit generator.

Matches NumPy 2.5.5 ``numpy.random.Philox`` bit-for-bit across seeding,
explicit ``counter`` / ``key`` initialization, pre-increment 256-bit counter
refill semantics, ``buffer_pos`` (1..4), ``advance(delta)``, and
``jumped(jumps)``.

Bulk fills evaluate four consecutive 256-bit counters in parallel (16 ``uint64``
words = 128 bytes per pass) using either 4-way unrolled native ``UInt128``
``mulx`` streams or AVX2 ``SIMD[DType.uint64, 4]`` emulation (A/B selectable),
always emitting the exact NumPy bit stream.
"""

from std.collections import Array, List
from std.memory import ArcPointer

from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.random._common import validate_shape, value_error
from mojito.random._seed_seq import SeedSequence


comptime PHILOX_M4x64_0: UInt64 = 0xD2E7470EE14C6C93
comptime PHILOX_M4x64_1: UInt64 = 0xCA5A826395121157
comptime PHILOX_W64_0: UInt64 = 0x9E3779B97F4A7C15
comptime PHILOX_W64_1: UInt64 = 0xBB67AE8584CAA73B
comptime _INV_2_53: Float64 = 1.0 / 9007199254740992.0
comptime _INV_2_24: Float32 = Float32(1.0 / 16777216.0)


@always_inline
def _philox4x64_10_scalar(
    in_c0: UInt64,
    in_c1: UInt64,
    in_c2: UInt64,
    in_c3: UInt64,
    in_k0: UInt64,
    in_k1: UInt64,
) -> SIMD[DType.uint64, 4]:
    """Compute one 10-round ``Philox4x64-10`` block."""
    var c0 = in_c0
    var c1 = in_c1
    var c2 = in_c2
    var c3 = in_c3
    var k0 = in_k0
    var k1 = in_k1
    comptime for _ in range(10):
        var p0 = UInt128(PHILOX_M4x64_0) * UInt128(c0)
        var p1 = UInt128(PHILOX_M4x64_1) * UInt128(c2)
        var hi0 = UInt64(p0 >> 64)
        var lo0 = UInt64(p0)
        var hi1 = UInt64(p1 >> 64)
        var lo1 = UInt64(p1)
        c0 = hi1 ^ c1 ^ k0
        c1 = lo1
        c2 = hi0 ^ c3 ^ k1
        c3 = lo0
        k0 += PHILOX_W64_0
        k1 += PHILOX_W64_1
    return SIMD[DType.uint64, 4](c0, c1, c2, c3)


@always_inline
def _mulhilo64_vec4(
    a: SIMD[DType.uint64, 4], b: SIMD[DType.uint64, 4]
) -> Tuple[SIMD[DType.uint64, 4], SIMD[DType.uint64, 4]]:
    """AVX2-emulated 4-lane 64x64->128 unsigned multiply returning ``(hi, lo)``.
    """
    var mask32 = SIMD[DType.uint64, 4](0xFFFFFFFF)
    var a_lo = a & mask32
    var a_hi = a >> 32
    var b_lo = b & mask32
    var b_hi = b >> 32

    var p0 = a_lo * b_lo
    var p1 = a_lo * b_hi
    var p2 = a_hi * b_lo
    var p3 = a_hi * b_hi

    var mid = (p0 >> 32) + (p1 & mask32) + (p2 & mask32)
    var lo = (p0 & mask32) | (mid << 32)
    var hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32)
    return (hi, lo)


@always_inline
def _philox4x64_10_4blocks_simd(
    base_c0: UInt64,
    c1_s: UInt64,
    c2_s: UInt64,
    c3_s: UInt64,
    in_k0: UInt64,
    in_k1: UInt64,
) -> Tuple[
    SIMD[DType.uint64, 4],
    SIMD[DType.uint64, 4],
    SIMD[DType.uint64, 4],
    SIMD[DType.uint64, 4],
]:
    """Evaluate 4 consecutive ``Philox4x64-10`` blocks in AVX2 ``SIMD[uint64, 4]``.
    """
    var c0 = SIMD[DType.uint64, 4](
        base_c0, base_c0 + 1, base_c0 + 2, base_c0 + 3
    )
    var c1 = SIMD[DType.uint64, 4](c1_s)
    var c2 = SIMD[DType.uint64, 4](c2_s)
    var c3 = SIMD[DType.uint64, 4](c3_s)
    var k0 = SIMD[DType.uint64, 4](in_k0)
    var k1 = SIMD[DType.uint64, 4](in_k1)
    var m0 = SIMD[DType.uint64, 4](PHILOX_M4x64_0)
    var m1 = SIMD[DType.uint64, 4](PHILOX_M4x64_1)
    var w0 = SIMD[DType.uint64, 4](PHILOX_W64_0)
    var w1 = SIMD[DType.uint64, 4](PHILOX_W64_1)

    comptime for _ in range(10):
        var p0 = _mulhilo64_vec4(m0, c0)
        var p1 = _mulhilo64_vec4(m1, c2)
        c0 = p1[0] ^ c1 ^ k0
        c1 = p1[1]
        c2 = p0[0] ^ c3 ^ k1
        c3 = p0[1]
        k0 += w0
        k1 += w1

    # Transpose 4x4 so each output vector is one complete sequential block.
    var b0 = SIMD[DType.uint64, 4](c0[0], c1[0], c2[0], c3[0])
    var b1 = SIMD[DType.uint64, 4](c0[1], c1[1], c2[1], c3[1])
    var b2 = SIMD[DType.uint64, 4](c0[2], c1[2], c2[2], c3[2])
    var b3 = SIMD[DType.uint64, 4](c0[3], c1[3], c2[3], c3[3])
    return (b0, b1, b2, b3)


@always_inline
def _philox4x64_10_4blocks_unrolled(
    base_c0: UInt64,
    c1_s: UInt64,
    c2_s: UInt64,
    c3_s: UInt64,
    k0: UInt64,
    k1: UInt64,
) -> Tuple[
    SIMD[DType.uint64, 4],
    SIMD[DType.uint64, 4],
    SIMD[DType.uint64, 4],
    SIMD[DType.uint64, 4],
]:
    """Evaluate 4 consecutive ``Philox4x64-10`` blocks with 4-way ``UInt128`` ILP.
    """
    var b0 = _philox4x64_10_scalar(base_c0, c1_s, c2_s, c3_s, k0, k1)
    var b1 = _philox4x64_10_scalar(base_c0 + 1, c1_s, c2_s, c3_s, k0, k1)
    var b2 = _philox4x64_10_scalar(base_c0 + 2, c1_s, c2_s, c3_s, k0, k1)
    var b3 = _philox4x64_10_scalar(base_c0 + 3, c1_s, c2_s, c3_s, k0, k1)
    return (b0, b1, b2, b3)


def _ctr_add_256(mut ctr: Array[UInt64, 4], delta: Array[UInt64, 4]):
    """Add 256-bit little-endian ``delta`` to ``ctr`` modulo 2^256."""
    var carry: UInt128 = 0
    for i in range(4):
        var total = UInt128(ctr[i]) + UInt128(delta[i]) + carry
        ctr[i] = UInt64(total)
        carry = total >> 64


@always_inline
def _ctr_inc_1(mut ctr: Array[UInt64, 4]):
    """Increment 256-bit little-endian ``ctr`` by 1 modulo 2^256."""
    ctr[0] += 1
    if ctr[0] != 0:
        return
    ctr[1] += 1
    if ctr[1] != 0:
        return
    ctr[2] += 1
    if ctr[2] != 0:
        return
    ctr[3] += 1


struct PhiloxState(Copyable, Movable):
    """Serializable state snapshot for :class:`Philox`."""

    var bit_generator: String
    var counter: List[UInt64]
    var key: List[UInt64]
    var buffer: List[UInt64]
    var buffer_pos: Int
    var has_uint32: Int
    var uinteger: UInt32

    def __init__(
        out self,
        imm counter: List[UInt64],
        imm key: List[UInt64],
        imm buffer: List[UInt64],
        buffer_pos: Int = 4,
        has_uint32: Int = 0,
        uinteger: UInt32 = 0,
        bit_generator: String = "Philox",
    ):
        """Construct a ``PhiloxState`` snapshot."""
        self.bit_generator = bit_generator
        self.counter = counter.copy()
        self.key = key.copy()
        self.buffer = buffer.copy()
        self.buffer_pos = buffer_pos
        self.has_uint32 = has_uint32
        self.uinteger = uinteger

    def __init__(out self, *, copy: Self):
        """Copy a ``PhiloxState`` snapshot."""
        self.bit_generator = copy.bit_generator
        self.counter = copy.counter.copy()
        self.key = copy.key.copy()
        self.buffer = copy.buffer.copy()
        self.buffer_pos = copy.buffer_pos
        self.has_uint32 = copy.has_uint32
        self.uinteger = copy.uinteger


struct _PhiloxCore(Deinitable, Movable):
    """Shared internal Philox4x64-10 state (pure values; no raw heap pointers).
    """

    var ctr: Array[UInt64, 4]
    var key: Array[UInt64, 2]
    var buffer: Array[UInt64, 4]
    var buffer_pos: Int
    var has_uint32: Bool
    var uinteger: UInt32
    var seed_seq: SeedSequence

    def __init__(
        out self,
        ctr: Array[UInt64, 4],
        key: Array[UInt64, 2],
        buffer: Array[UInt64, 4],
        buffer_pos: Int,
        has_uint32: Bool,
        uinteger: UInt32,
        seed_seq: SeedSequence,
    ):
        self.ctr = ctr.copy()
        self.key = key.copy()
        self.buffer = buffer.copy()
        self.buffer_pos = buffer_pos
        self.has_uint32 = has_uint32
        self.uinteger = uinteger
        self.seed_seq = seed_seq

    def __deinit__(deinit self):
        pass

    @always_inline
    def _refill(mut self):
        """Pre-increment counter by 1 and compute the next 4 ``uint64`` words.
        """
        _ctr_inc_1(self.ctr)
        var block = _philox4x64_10_scalar(
            self.ctr[0],
            self.ctr[1],
            self.ctr[2],
            self.ctr[3],
            self.key[0],
            self.key[1],
        )
        self.buffer[0] = block[0]
        self.buffer[1] = block[1]
        self.buffer[2] = block[2]
        self.buffer[3] = block[3]
        self.buffer_pos = 0

    @always_inline
    def next_uint64(mut self) -> UInt64:
        """Emit the next 64-bit output from the 4-word Philox buffer."""
        if self.buffer_pos >= 4:
            self._refill()
        var v = self.buffer[self.buffer_pos]
        self.buffer_pos += 1
        return v

    @always_inline
    def next_uint32(mut self) -> UInt32:
        """Emit the next 32-bit output using NumPy's lo-then-hi 64-bit buffer.
        """
        if self.has_uint32:
            self.has_uint32 = False
            return self.uinteger
        var v = self.next_uint64()
        self.uinteger = UInt32(v >> 32)
        self.has_uint32 = True
        return UInt32(v & UInt64(0xFFFFFFFF))

    @always_inline
    def next_double(mut self) -> Float64:
        """Emit the next uniform float64 in ``[0.0, 1.0)``."""
        return Float64(self.next_uint64() >> 11) * _INV_2_53

    @always_inline
    def next_float(mut self) -> Float32:
        """Emit the next uniform float32 in ``[0.0, 1.0)``."""
        return Float32(self.next_uint32() >> 8) * _INV_2_24

    def fill_uint64[
        use_simd_mul: Bool = False
    ](mut self, dst: Pointer[UInt64, MutUntrackedOrigin], count: Int):
        """Fill ``count`` contiguous ``UInt64`` outputs using 4-way counter-parallel blocks.
        """
        var i = 0
        # Drain any partial block so bulk loop begins on a clean block boundary.
        while i < count and self.buffer_pos < 4:
            dst.unsafe_store(i, self.buffer[self.buffer_pos])
            self.buffer_pos += 1
            i += 1

        var k0 = self.key[0]
        var k1 = self.key[1]
        # 4 blocks (16 uint64s) per iteration when no 64-bit carry in ctr[0].
        var max_no_carry = UInt64(0xFFFFFFFFFFFFFFFB)  # UInt64.MAX - 4
        while count - i >= 16 and self.ctr[0] <= max_no_carry:
            var base_c0 = self.ctr[0] + 1
            var c1 = self.ctr[1]
            var c2 = self.ctr[2]
            var c3 = self.ctr[3]
            var blocks: Tuple[
                SIMD[DType.uint64, 4],
                SIMD[DType.uint64, 4],
                SIMD[DType.uint64, 4],
                SIMD[DType.uint64, 4],
            ]
            comptime if use_simd_mul:
                blocks = _philox4x64_10_4blocks_simd(
                    base_c0, c1, c2, c3, k0, k1
                )
            else:
                blocks = _philox4x64_10_4blocks_unrolled(
                    base_c0, c1, c2, c3, k0, k1
                )
            dst.unsafe_store[width=4](i, blocks[0])
            dst.unsafe_store[width=4](i + 4, blocks[1])
            dst.unsafe_store[width=4](i + 8, blocks[2])
            dst.unsafe_store[width=4](i + 12, blocks[3])
            self.ctr[0] += 4
            i += 16

        # Single full blocks (4 uint64s)
        while count - i >= 4:
            _ctr_inc_1(self.ctr)
            var b = _philox4x64_10_scalar(
                self.ctr[0],
                self.ctr[1],
                self.ctr[2],
                self.ctr[3],
                k0,
                k1,
            )
            dst.unsafe_store[width=4](i, b)
            i += 4

        # Remainder (< 4) leaves buffer + buffer_pos bit-identical to scalar NumPy.
        while i < count:
            dst.unsafe_store(i, self.next_uint64())
            i += 1


struct Philox(Copyable, ImplicitlyCopyable, Movable):
    """Bit-exact NumPy 2.5.5 ``Philox`` (``Philox4x64-10``) BitGenerator."""

    var _impl: ArcPointer[_PhiloxCore]

    def __init__(out self) raises:
        """Create a ``Philox`` seeded from 128 bits of OS entropy."""
        var ss = SeedSequence()
        var kw = ss._generate_u64_words(2)
        var ctr = Array[UInt64, 4](fill=UInt64(0))
        var key: Array[UInt64, 2] = [kw[0], kw[1]]
        var buf = Array[UInt64, 4](fill=UInt64(0))
        self._impl = ArcPointer(
            _PhiloxCore(ctr, key, buf, 4, False, UInt32(0), ss)
        )

    def __init__(
        out self,
        seed: Int,
        *,
        counter: Optional[List[UInt64]] = None,
        key: Optional[List[UInt64]] = None,
    ) raises:
        """Create a ``Philox`` seeded from a non-negative integer with optional ``counter``.
        """
        if key:
            raise value_error("seed and key cannot be both used")
        var ss = SeedSequence(seed)
        var kw = ss._generate_u64_words(2)
        var ctr = Array[UInt64, 4](fill=UInt64(0))
        if counter:
            var c = counter.value().copy()
            if len(c) != 4:
                raise value_error(
                    "counter must have 4 elements when using array form"
                )
            for i in range(4):
                ctr[i] = c[i]
        var key_arr: Array[UInt64, 2] = [kw[0], kw[1]]
        var buf = Array[UInt64, 4](fill=UInt64(0))
        self._impl = ArcPointer(
            _PhiloxCore(ctr, key_arr, buf, 4, False, UInt32(0), ss)
        )

    def __init__(out self, seed: UInt64) raises:
        """Create a ``Philox`` seeded from an unsigned 64-bit integer."""
        var ss = SeedSequence(seed)
        var kw = ss._generate_u64_words(2)
        var ctr = Array[UInt64, 4](fill=UInt64(0))
        var key: Array[UInt64, 2] = [kw[0], kw[1]]
        var buf = Array[UInt64, 4](fill=UInt64(0))
        self._impl = ArcPointer(
            _PhiloxCore(ctr, key, buf, 4, False, UInt32(0), ss)
        )

    def __init__(out self, imm seed: List[Int]) raises:
        """Create a ``Philox`` seeded from a list of non-negative integers."""
        var ss = SeedSequence(seed)
        var kw = ss._generate_u64_words(2)
        var ctr = Array[UInt64, 4](fill=UInt64(0))
        var key: Array[UInt64, 2] = [kw[0], kw[1]]
        var buf = Array[UInt64, 4](fill=UInt64(0))
        self._impl = ArcPointer(
            _PhiloxCore(ctr, key, buf, 4, False, UInt32(0), ss)
        )

    def __init__(out self, seed: SeedSequence):
        """Create a ``Philox`` seeded from an explicit :class:`SeedSequence`."""
        var kw = seed._generate_u64_words(2)
        var ctr = Array[UInt64, 4](fill=UInt64(0))
        var key: Array[UInt64, 2] = [kw[0], kw[1]]
        var buf = Array[UInt64, 4](fill=UInt64(0))
        self._impl = ArcPointer(
            _PhiloxCore(ctr, key, buf, 4, False, UInt32(0), seed)
        )

    def __init__(
        out self,
        *,
        seed: Optional[SeedSequence] = None,
        counter: Optional[List[UInt64]] = None,
        key: Optional[List[UInt64]] = None,
    ) raises:
        """Create a ``Philox`` with optional explicit ``counter`` (4 x u64) and ``key`` (2 x u64).
        """
        if seed and key:
            raise value_error("seed and key cannot be both used")
        var ss: SeedSequence
        var key_arr = Array[UInt64, 2](fill=UInt64(0))
        if key:
            var k = key.value().copy()
            if len(k) != 2:
                raise value_error(
                    "key must have 2 elements when using array form"
                )
            key_arr[0] = k[0]
            key_arr[1] = k[1]
            ss = SeedSequence(0)
        else:
            if seed:
                ss = seed.value()
            else:
                ss = SeedSequence()
            var kw = ss._generate_u64_words(2)
            key_arr[0] = kw[0]
            key_arr[1] = kw[1]

        var ctr_arr = Array[UInt64, 4](fill=UInt64(0))
        if counter:
            var c = counter.value().copy()
            if len(c) != 4:
                raise value_error(
                    "counter must have 4 elements when using array form"
                )
            for idx in range(4):
                ctr_arr[idx] = c[idx]

        var buf = Array[UInt64, 4](fill=UInt64(0))
        self._impl = ArcPointer(
            _PhiloxCore(ctr_arr, key_arr, buf, 4, False, UInt32(0), ss)
        )

    def __init__(out self, *, var core: ArcPointer[_PhiloxCore]):
        """Internal assembly from an existing shared core."""
        self._impl = core^

    def __init__(out self, *, copy: Self):
        """O(1) shallow copy sharing the underlying PRNG state."""
        self._impl = copy._impl.copy()

    def seed_seq(self) -> SeedSequence:
        """Return the underlying :class:`SeedSequence` handle."""
        return self._impl[].seed_seq

    def state(self) -> PhiloxState:
        """Return a serializable :class:`PhiloxState` snapshot."""
        var c = List[UInt64](capacity=4)
        var b = List[UInt64](capacity=4)
        for i in range(4):
            c.append(self._impl[].ctr[i])
            b.append(self._impl[].buffer[i])
        var k = List[UInt64](capacity=2)
        k.append(self._impl[].key[0])
        k.append(self._impl[].key[1])
        return PhiloxState(
            c,
            k,
            b,
            self._impl[].buffer_pos,
            1 if self._impl[].has_uint32 else 0,
            self._impl[].uinteger,
            "Philox",
        )

    def set_state(self, imm value: PhiloxState) raises:
        """Restore the internal state from a :class:`PhiloxState` snapshot."""
        if value.bit_generator != "Philox":
            raise value_error("state must be for a Philox PRNG")
        if value.buffer_pos < 1 or value.buffer_pos > 4:
            raise value_error("buffer_pos must be between 1 and 4")
        if len(value.counter) != 4:
            raise value_error(
                "counter must have 4 elements when using array form"
            )
        if len(value.key) != 2:
            raise value_error("key must have 2 elements when using array form")
        if len(value.buffer) != 4:
            raise value_error("buffer must have 4 elements")
        for i in range(4):
            self._impl[].ctr[i] = value.counter[i]
            self._impl[].buffer[i] = value.buffer[i]
        self._impl[].key[0] = value.key[0]
        self._impl[].key[1] = value.key[1]
        self._impl[].buffer_pos = value.buffer_pos
        self._impl[].has_uint32 = value.has_uint32 != 0
        self._impl[].uinteger = value.uinteger

    def random_raw(self) -> UInt64:
        """Return the next raw 64-bit unsigned integer."""
        return self._impl[].next_uint64()

    def random_raw(
        self, size: Int, output: Bool = True
    ) raises -> Optional[NDArray]:
        """Draw ``size`` raw ``uint64`` outputs (or discard when ``output=False``).
        """
        var shape = List[Int](length=1, fill=size)
        return self.random_raw(shape, output)

    def random_raw(
        self, imm size: List[Int], output: Bool = True
    ) raises -> Optional[NDArray]:
        """Draw an ``NDArray`` of raw ``uint64`` outputs with shape ``size``."""
        var total = validate_shape(size)
        if not output:
            for _ in range(total):
                _ = self._impl[].next_uint64()
            return None
        var arr = empty(size, DTypeDesc(DTypeCode.UINT64))
        if total > 0:
            var ptr = arr.data_ptr().unsafe_bitcast[UInt64]()
            self._impl[].fill_uint64(ptr, total)
        _ = arr.size()
        return Optional[NDArray](arr^)

    def advance(self, delta: Int) -> Philox:
        """Advance the 256-bit counter by signed ``delta`` blocks (mod 2^256).
        """
        var d = Array[UInt64, 4](fill=UInt64(0))
        if delta >= 0:
            d[0] = UInt64(delta)
        else:
            d[0] = UInt64(delta)
            d[1] = UInt64(0xFFFFFFFFFFFFFFFF)
            d[2] = UInt64(0xFFFFFFFFFFFFFFFF)
            d[3] = UInt64(0xFFFFFFFFFFFFFFFF)
        _ctr_add_256(self._impl[].ctr, d)
        self._impl[].buffer_pos = 4
        self._impl[].has_uint32 = False
        self._impl[].uinteger = 0
        return self

    def advance(self, imm delta: List[UInt64]) raises -> Philox:
        """Advance the 256-bit counter by a 4-element little-endian ``UInt64`` delta.
        """
        if len(delta) != 4:
            raise value_error("delta must have 4 uint64 elements")
        var d = Array[UInt64, 4](fill=UInt64(0))
        for i in range(4):
            d[i] = delta[i]
        _ctr_add_256(self._impl[].ctr, d)
        self._impl[].buffer_pos = 4
        self._impl[].has_uint32 = False
        self._impl[].uinteger = 0
        return self

    def jumped(self, jumps: Int = 1) -> Philox:
        """Return a new ``Philox`` with ``counter`` advanced by ``jumps * 2^128`` blocks.
        """
        var new_ctr = self._impl[].ctr.copy()
        var d = Array[UInt64, 4](fill=UInt64(0))
        if jumps >= 0:
            d[2] = UInt64(jumps)
        else:
            d[2] = UInt64(jumps)
            d[3] = UInt64(0xFFFFFFFFFFFFFFFF)
        _ctr_add_256(new_ctr, d)
        var new_buf = Array[UInt64, 4](fill=UInt64(0))
        return Philox(
            core=ArcPointer(
                _PhiloxCore(
                    new_ctr,
                    self._impl[].key.copy(),
                    new_buf,
                    4,
                    False,
                    UInt32(0),
                    self._impl[].seed_seq,
                )
            )
        )

    def spawn(self, n_children: Int) raises -> List[Philox]:
        """Spawn ``n_children`` independent ``Philox`` bit generators."""
        var child_seqs = self._impl[].seed_seq.spawn(n_children)
        var out = List[Philox](capacity=n_children)
        for i in range(n_children):
            out.append(Philox(child_seqs[i]))
        return out^
