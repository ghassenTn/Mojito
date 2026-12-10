"""Bit-exact ``PCG64`` (PCG-XSL-RR-128/64) bit generator with 4-way leapfrog SIMD.

Matches NumPy 2.5.5 ``numpy.random.PCG64`` bit-for-bit across seeding, raw
``uint64`` streams, ``next_uint32`` lo-then-hi buffering, ``advance(delta)``
(modular 128-bit LCG squaring), and ``jumped(jumps)``.

Bulk fills use the exact 4-step affine LCG recurrence ``(A4, C4)`` across four
independent ``UInt128`` state lanes to break the 128-bit serial multiply-add
dependency chain while producing the exact same bit stream as scalar NumPy.
"""

from std.collections import List
from std.memory import ArcPointer

from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.random._common import validate_shape, value_error
from mojito.random._seed_seq import SeedSequence


comptime PCG64_MULT: UInt128 = (UInt128(2549297995355413924) << 64) | UInt128(
    4865540595714422341
)
"""Standard 128-bit PCG64 LCG multiplier."""

comptime PCG64_JUMP_STEP: UInt128 = (
    UInt128(0x9E3779B97F4A7C15) << 64
) | UInt128(0xF39CC0605CEDC835)
"""Exact NumPy 2.5.5 ``PCG64.jumped(1)`` step ``int(phi * 2**128) | 1``."""

comptime _PCG64_MULT2: UInt128 = PCG64_MULT * PCG64_MULT
comptime _PCG64_MULT3: UInt128 = _PCG64_MULT2 * PCG64_MULT

comptime PCG64_MULT4: UInt128 = _PCG64_MULT2 * _PCG64_MULT2
"""Exact 4-step LCG multiplier ``a^4 mod 2^128`` for 4-way leapfrog bulk fills."""

comptime PCG64_ADD4_FACTOR: UInt128 = (
    UInt128(1) + PCG64_MULT + _PCG64_MULT2 + _PCG64_MULT3
)
"""Factor ``(1 + a + a^2 + a^3) mod 2^128`` so ``C4 = inc * PCG64_ADD4_FACTOR``."""

comptime INV_2_53: Float64 = 1.0 / 9007199254740992.0
comptime INV_2_24: Float32 = Float32(1.0 / 16777216.0)


@always_inline
def _pcg64_output(state: UInt128) -> UInt64:
    """Apply the XSL-RR-128/64 output permutation to a 128-bit state word."""
    var xorshifted = UInt64(state >> 64) ^ UInt64(state)
    var rot = UInt64(state >> 122)
    return (xorshifted >> rot) | (
        xorshifted << ((UInt64(64) - rot) & UInt64(63))
    )


@always_inline
def _pcg64_advance_state(
    state: UInt128, inc: UInt128, delta: UInt128
) -> UInt128:
    """Advance a 128-bit LCG state by ``delta mod 2^128`` in O(log delta) steps.
    """
    var cur_mult = PCG64_MULT
    var cur_plus = inc
    var acc_mult = UInt128(1)
    var acc_plus = UInt128(0)
    var d = delta
    while d > UInt128(0):
        if (d & UInt128(1)) != UInt128(0):
            acc_mult *= cur_mult
            acc_plus = acc_plus * cur_mult + cur_plus
        cur_plus = (cur_mult + UInt128(1)) * cur_plus
        cur_mult *= cur_mult
        d >>= 1
    return acc_mult * state + acc_plus


def _pcg64_seed_from_seq(seed_seq: SeedSequence) -> Tuple[UInt128, UInt128]:
    """Compute initial ``(state, inc)`` from ``seed_seq`` matching NumPy 2.5.5.
    """
    var w = seed_seq._generate_u64_words(4)
    var initstate = (UInt128(w[0]) << 64) | UInt128(w[1])
    var initseq = (UInt128(w[2]) << 64) | UInt128(w[3])
    var inc = (initseq << 1) | UInt128(1)
    var st = UInt128(0)
    st = st * PCG64_MULT + inc
    st += initstate
    st = st * PCG64_MULT + inc
    return (st, inc)


struct PCG64State(Copyable, Movable):
    """Serializable state snapshot for :class:`PCG64`."""

    var bit_generator: String
    var state: UInt128
    var inc: UInt128
    var has_uint32: Int
    var uinteger: UInt32

    def __init__(
        out self,
        state: UInt128,
        inc: UInt128,
        has_uint32: Int = 0,
        uinteger: UInt32 = 0,
        bit_generator: String = "PCG64",
    ):
        """Construct a ``PCG64State`` snapshot."""
        self.bit_generator = bit_generator
        self.state = state
        self.inc = inc
        self.has_uint32 = has_uint32
        self.uinteger = uinteger

    def __init__(out self, *, copy: Self):
        """Copy a ``PCG64State`` snapshot."""
        self.bit_generator = copy.bit_generator
        self.state = copy.state
        self.inc = copy.inc
        self.has_uint32 = copy.has_uint32
        self.uinteger = copy.uinteger


struct _PCG64Core(Deinitable, Movable):
    """Shared internal PCG64 state (pure values only; no raw heap pointers)."""

    var state: UInt128
    var inc: UInt128
    var has_uint32: Bool
    var uinteger: UInt32
    var seed_seq: SeedSequence

    def __init__(
        out self,
        state: UInt128,
        inc: UInt128,
        has_uint32: Bool,
        uinteger: UInt32,
        seed_seq: SeedSequence,
    ):
        self.state = state
        self.inc = inc
        self.has_uint32 = has_uint32
        self.uinteger = uinteger
        self.seed_seq = seed_seq

    def __deinit__(deinit self):
        pass

    @always_inline
    def next_uint64(mut self) -> UInt64:
        """Advance state by 1 step and emit the next 64-bit output."""
        self.state = self.state * PCG64_MULT + self.inc
        return _pcg64_output(self.state)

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
        return Float64(self.next_uint64() >> 11) * INV_2_53

    @always_inline
    def next_float(mut self) -> Float32:
        """Emit the next uniform float32 in ``[0.0, 1.0)``."""
        return Float32(self.next_uint32() >> 8) * INV_2_24

    def advance_u128(mut self, delta: UInt128):
        """Advance state by ``delta mod 2^128`` and clear the 32-bit buffer."""
        self.state = _pcg64_advance_state(self.state, self.inc, delta)
        self.has_uint32 = False
        self.uinteger = 0

    def fill_uint64(
        mut self, dst: Pointer[UInt64, MutUntrackedOrigin], count: Int
    ):
        """Fill ``count`` contiguous ``UInt64`` outputs using 4-way leapfrog ILP.
        """
        var i = 0
        if count >= 4:
            var inc = self.inc
            var c4 = inc * PCG64_ADD4_FACTOR
            var s1 = self.state * PCG64_MULT + inc
            var s2 = s1 * PCG64_MULT + inc
            var s3 = s2 * PCG64_MULT + inc
            var s4 = s3 * PCG64_MULT + inc
            var limit = count - 4
            while i <= limit:
                var v = SIMD[DType.uint64, 4](
                    _pcg64_output(s1),
                    _pcg64_output(s2),
                    _pcg64_output(s3),
                    _pcg64_output(s4),
                )
                dst.unsafe_store[width=4](i, v)
                i += 4
                if i <= limit:
                    s1 = s1 * PCG64_MULT4 + c4
                    s2 = s2 * PCG64_MULT4 + c4
                    s3 = s3 * PCG64_MULT4 + c4
                    s4 = s4 * PCG64_MULT4 + c4
            self.state = s4
        while i < count:
            dst.unsafe_store(i, self.next_uint64())
            i += 1


struct PCG64(Copyable, ImplicitlyCopyable, Movable):
    """Bit-exact NumPy 2.5.5 ``PCG64`` (PCG-XSL-RR-128/64) BitGenerator.

    Copying a ``PCG64`` handle is O(1) and shares the underlying generator
    state via ``ArcPointer``, matching NumPy's reference semantics when passing
    a ``PCG64`` into :class:`Generator` or :func:`default_rng`.
    """

    var _impl: ArcPointer[_PCG64Core]

    def __init__(out self) raises:
        """Create a ``PCG64`` seeded from 128 bits of OS entropy."""
        var ss = SeedSequence()
        var init_pair = _pcg64_seed_from_seq(ss)
        self._impl = ArcPointer(
            _PCG64Core(init_pair[0], init_pair[1], False, UInt32(0), ss)
        )

    def __init__(out self, seed: Int) raises:
        """Create a ``PCG64`` seeded from a non-negative integer."""
        var ss = SeedSequence(seed)
        var init_pair = _pcg64_seed_from_seq(ss)
        self._impl = ArcPointer(
            _PCG64Core(init_pair[0], init_pair[1], False, UInt32(0), ss)
        )

    def __init__(out self, seed: UInt64) raises:
        """Create a ``PCG64`` seeded from an unsigned 64-bit integer."""
        var ss = SeedSequence(seed)
        var init_pair = _pcg64_seed_from_seq(ss)
        self._impl = ArcPointer(
            _PCG64Core(init_pair[0], init_pair[1], False, UInt32(0), ss)
        )

    def __init__(out self, imm seed: List[Int]) raises:
        """Create a ``PCG64`` seeded from a list of non-negative integers."""
        var ss = SeedSequence(seed)
        var init_pair = _pcg64_seed_from_seq(ss)
        self._impl = ArcPointer(
            _PCG64Core(init_pair[0], init_pair[1], False, UInt32(0), ss)
        )

    def __init__(out self, imm seed: List[UInt64]) raises:
        """Create a ``PCG64`` seeded from a list of unsigned 64-bit integers."""
        var ss = SeedSequence(seed)
        var init_pair = _pcg64_seed_from_seq(ss)
        self._impl = ArcPointer(
            _PCG64Core(init_pair[0], init_pair[1], False, UInt32(0), ss)
        )

    def __init__(out self, seed: SeedSequence):
        """Create a ``PCG64`` seeded from an explicit :class:`SeedSequence`."""
        var init_pair = _pcg64_seed_from_seq(seed)
        self._impl = ArcPointer(
            _PCG64Core(init_pair[0], init_pair[1], False, UInt32(0), seed)
        )

    def __init__(out self, *, var core: ArcPointer[_PCG64Core]):
        """Internal assembly from an existing shared core."""
        self._impl = core^

    def __init__(out self, *, copy: Self):
        """O(1) shallow copy sharing the underlying PRNG state."""
        self._impl = copy._impl.copy()

    def seed_seq(self) -> SeedSequence:
        """Return the underlying :class:`SeedSequence` handle."""
        return self._impl[].seed_seq

    def state(self) -> PCG64State:
        """Return a serializable :class:`PCG64State` snapshot."""
        return PCG64State(
            self._impl[].state,
            self._impl[].inc,
            1 if self._impl[].has_uint32 else 0,
            self._impl[].uinteger,
            "PCG64",
        )

    def set_state(self, imm value: PCG64State) raises:
        """Restore the internal state from a :class:`PCG64State` snapshot."""
        if value.bit_generator != "PCG64":
            raise value_error("state must be for a PCG64 PRNG")
        self._impl[].state = value.state
        self._impl[].inc = value.inc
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

    def advance(self, delta: UInt128) -> PCG64:
        """Advance state in place by ``delta mod 2^128`` and return ``self``."""
        self._impl[].advance_u128(delta)
        return self

    def advance(self, delta: Int) -> PCG64:
        """Advance state in place by signed ``delta mod 2^128`` and return ``self``.
        """
        var udelta: UInt128
        if delta >= 0:
            udelta = UInt128(delta)
        else:
            # Handle Int.MIN safely via unsigned magnitude negation.
            var mag = UInt64(0) - UInt64(delta)
            udelta = UInt128(0) - UInt128(mag)
        self._impl[].advance_u128(udelta)
        return self

    def advance_signed(
        self, delta_lo: UInt64, delta_hi: UInt64, negative: Bool = False
    ) -> PCG64:
        """Advance state in place by a signed 128-bit magnitude ``(lo, hi)``."""
        var mag = (UInt128(delta_hi) << 64) | UInt128(delta_lo)
        var udelta = (UInt128(0) - mag) if negative else mag
        self._impl[].advance_u128(udelta)
        return self

    def jumped(self, jumps: Int = 1) -> PCG64:
        """Return a new ``PCG64`` instance jumped forward by ``jumps`` golden-ratio steps.
        """
        var step: UInt128
        if jumps >= 0:
            step = UInt128(jumps) * PCG64_JUMP_STEP
        else:
            var mag = UInt64(0) - UInt64(jumps)
            step = UInt128(0) - (UInt128(mag) * PCG64_JUMP_STEP)
        var next_state = _pcg64_advance_state(
            self._impl[].state, self._impl[].inc, step
        )
        return PCG64(
            core=ArcPointer(
                _PCG64Core(
                    next_state,
                    self._impl[].inc,
                    False,
                    UInt32(0),
                    self._impl[].seed_seq,
                )
            )
        )

    def spawn(self, n_children: Int) raises -> List[PCG64]:
        """Spawn ``n_children`` independent ``PCG64`` bit generators."""
        var child_seqs = self._impl[].seed_seq.spawn(n_children)
        var out = List[PCG64](capacity=n_children)
        for i in range(n_children):
            out.append(PCG64(child_seqs[i]))
        return out^
