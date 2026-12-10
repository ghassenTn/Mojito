"""NumPy 2.5.5 bit-exact ``SeedSequence`` implementation for ``mojito.random``.

Implements Melissa O'Neill's ``SeedSequence`` mixing algorithm (matching
``numpy.random.SeedSequence`` bit-for-bit across all reference vectors,
zero-padding rules, spawn keys, and ``uint32`` / ``uint64`` ``generate_state``
outputs).
"""

from std.collections import List
from std.ffi import external_call
from std.io.file import FileHandle
from std.memory import ArcPointer, Pointer

from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.random._common import value_error


comptime _INIT_A: UInt32 = 0x43B0D7E5
comptime _MULT_A: UInt32 = 0x931E8875
comptime _INIT_B: UInt32 = 0x8B51F9DD
comptime _MULT_B: UInt32 = 0x58F38DED
comptime _MIX_MULT_L: UInt32 = 0xCA01F9DD
comptime _MIX_MULT_R: UInt32 = 0x4973F715
comptime _XSHIFT: UInt32 = 16
comptime _DEFAULT_POOL_SIZE: Int = 4


# ---------------------------------------------------------------------------
# OS cryptographic entropy (128 bits = 4 x UInt32)
# ---------------------------------------------------------------------------


def _os_entropy_u32() raises -> List[UInt32]:
    """Read 128 bits of OS cryptographic entropy via ``getrandom`` (fallback ``/dev/urandom``).
    """
    var buf = SIMD[DType.uint32, 4](0)
    var n = external_call["getrandom", Int](Pointer(to=buf), Int(16), Int32(0))
    var out = List[UInt32](capacity=4)
    if n == 16:
        out.append(buf[0])
        out.append(buf[1])
        out.append(buf[2])
        out.append(buf[3])
        return out^
    # Fallback to /dev/urandom
    var fh = FileHandle("/dev/urandom", "rb")
    var raw = fh.read_bytes(16)
    fh.close()
    if len(raw) < 16:
        raise value_error("failed to read 16 bytes of OS entropy")
    for w in range(4):
        var base = w * 4
        var word = (
            UInt32(raw[base])
            | (UInt32(raw[base + 1]) << 8)
            | (UInt32(raw[base + 2]) << 16)
            | (UInt32(raw[base + 3]) << 24)
        )
        out.append(word)
    return out^


# ---------------------------------------------------------------------------
# Entropy coercion and mixing helpers
# ---------------------------------------------------------------------------


def _append_u64_words(mut out: List[UInt32], value: UInt64):
    """Append ``value`` in little-endian 32-bit chunks (at least one word)."""
    var lo = UInt32(value & UInt64(0xFFFFFFFF))
    var hi = UInt32(value >> 32)
    out.append(lo)
    if hi != 0:
        out.append(hi)


def _coerce_int_to_words(value: Int) raises -> List[UInt32]:
    """Validate a non-negative ``Int`` and convert it to little-endian ``UInt32`` words.
    """
    if value < 0:
        raise value_error("expected non-negative integer")
    var out = List[UInt32](capacity=2)
    _append_u64_words(out, UInt64(value))
    return out^


def _coerce_int_list_to_words(imm values: List[Int]) raises -> List[UInt32]:
    """Validate a list of non-negative ``Int`` values into ``UInt32`` words."""
    var out = List[UInt32](capacity=len(values))
    for i in range(len(values)):
        var v = values[i]
        if v < 0:
            raise value_error("expected non-negative integer")
        _append_u64_words(out, UInt64(v))
    return out^


def _coerce_u64_list_to_words(imm values: List[UInt64]) -> List[UInt32]:
    """Convert a list of ``UInt64`` values into little-endian ``UInt32`` words.
    """
    var out = List[UInt32](capacity=len(values) * 2)
    for i in range(len(values)):
        _append_u64_words(out, values[i])
    return out^


@always_inline
def _hashmix(value: UInt32, mut hash_const: UInt32) -> UInt32:
    var v = value ^ hash_const
    hash_const *= _MULT_A
    v *= hash_const
    v ^= v >> _XSHIFT
    return v


@always_inline
def _mix(x: UInt32, y: UInt32) -> UInt32:
    var result = _MIX_MULT_L * x - _MIX_MULT_R * y
    result ^= result >> _XSHIFT
    return result


def _build_pool(
    imm entropy_words: List[UInt32],
    imm spawn_words: List[UInt32],
    pool_size: Int,
) raises -> List[UInt32]:
    """Assemble and mix the ``SeedSequence`` entropy pool (exact NumPy 2.5.5 order).
    """
    if pool_size < _DEFAULT_POOL_SIZE:
        raise value_error("The size of the entropy pool should be at least 4")
    var run = entropy_words.copy()
    if len(run) < pool_size and len(spawn_words) > 0:
        while len(run) < pool_size:
            run.append(UInt32(0))
    for i in range(len(spawn_words)):
        run.append(spawn_words[i])

    var pool = List[UInt32](length=pool_size, fill=UInt32(0))
    var hash_const = _INIT_A

    # Stage 1: add initial entropy up to pool_size.
    for i in range(pool_size):
        var word = run[i] if i < len(run) else UInt32(0)
        pool[i] = _hashmix(word, hash_const)

    # Stage 2: mix all pool words together.
    for i_src in range(pool_size):
        for i_dst in range(pool_size):
            if i_src != i_dst:
                var mixed = _hashmix(pool[i_src], hash_const)
                pool[i_dst] = _mix(pool[i_dst], mixed)

    # Stage 3: fold any overflow entropy / spawn_key words into every slot.
    for i_src in range(pool_size, len(run)):
        for i_dst in range(pool_size):
            var mixed = _hashmix(run[i_src], hash_const)
            pool[i_dst] = _mix(pool[i_dst], mixed)

    return pool^


# ---------------------------------------------------------------------------
# Public state struct and SeedSequence
# ---------------------------------------------------------------------------


struct SeedSequenceState(Copyable, Movable):
    """Serializable state snapshot for :class:`SeedSequence`."""

    var entropy: List[UInt32]
    var spawn_key: List[UInt32]
    var pool_size: Int
    var n_children_spawned: Int

    def __init__(
        out self,
        imm entropy: List[UInt32],
        imm spawn_key: List[UInt32],
        pool_size: Int = _DEFAULT_POOL_SIZE,
        n_children_spawned: Int = 0,
    ):
        """Construct a ``SeedSequenceState`` snapshot."""
        self.entropy = entropy.copy()
        self.spawn_key = spawn_key.copy()
        self.pool_size = pool_size
        self.n_children_spawned = n_children_spawned

    def __init__(out self, *, copy: Self):
        """Deep-copy a ``SeedSequenceState`` snapshot."""
        self.entropy = copy.entropy.copy()
        self.spawn_key = copy.spawn_key.copy()
        self.pool_size = copy.pool_size
        self.n_children_spawned = copy.n_children_spawned


struct _SeedSeqCore(Deinitable, Movable):
    """Shared internal payload for ``SeedSequence`` (pure values, no raw pointers).
    """

    var entropy: List[UInt32]
    var spawn_key: List[UInt32]
    var pool_size: Int
    var n_children_spawned: Int
    var pool: List[UInt32]

    def __init__(
        out self,
        var entropy: List[UInt32],
        var spawn_key: List[UInt32],
        pool_size: Int,
        n_children_spawned: Int,
        var pool: List[UInt32],
    ):
        self.entropy = entropy^
        self.spawn_key = spawn_key^
        self.pool_size = pool_size
        self.n_children_spawned = n_children_spawned
        self.pool = pool^

    def __deinit__(deinit self):
        pass


struct SeedSequence(Copyable, ImplicitlyCopyable, Movable):
    """Mixes user or OS entropy into reproducible, independent PRNG initial states.

    Handles share an ``ArcPointer`` payload so ``spawn()`` counters stay
    synchronized across ``SeedSequence``, ``BitGenerator``, and ``Generator``
    handles, matching NumPy 2.5.5.
    """

    var _impl: ArcPointer[_SeedSeqCore]

    def __init__(
        out self,
        *,
        var entropy_words: List[UInt32],
        var spawn_words: List[UInt32],
        pool_size: Int,
        n_children_spawned: Int,
    ) raises:
        """Internal assembly from validated 32-bit word lists."""
        var pool = _build_pool(entropy_words, spawn_words, pool_size)
        self._impl = ArcPointer(
            _SeedSeqCore(
                entropy_words^,
                spawn_words^,
                pool_size,
                n_children_spawned,
                pool^,
            )
        )

    def __init__(
        out self,
        *,
        spawn_key: List[Int] = List[Int](),
        pool_size: Int = _DEFAULT_POOL_SIZE,
        n_children_spawned: Int = 0,
    ) raises:
        """Create a ``SeedSequence`` seeded from 128 bits of OS entropy."""
        var ent_words = _os_entropy_u32()
        var sk_words = _coerce_int_list_to_words(spawn_key)
        var pool = _build_pool(ent_words, sk_words, pool_size)
        self._impl = ArcPointer(
            _SeedSeqCore(
                ent_words^,
                sk_words^,
                pool_size,
                n_children_spawned,
                pool^,
            )
        )

    def __init__(
        out self,
        entropy: Int,
        *,
        spawn_key: List[Int] = List[Int](),
        pool_size: Int = _DEFAULT_POOL_SIZE,
        n_children_spawned: Int = 0,
    ) raises:
        """Create a ``SeedSequence`` from a non-negative ``Int`` seed."""
        var ent_words = _coerce_int_to_words(entropy)
        var sk_words = _coerce_int_list_to_words(spawn_key)
        var pool = _build_pool(ent_words, sk_words, pool_size)
        self._impl = ArcPointer(
            _SeedSeqCore(
                ent_words^,
                sk_words^,
                pool_size,
                n_children_spawned,
                pool^,
            )
        )

    def __init__(
        out self,
        entropy: UInt64,
        *,
        spawn_key: List[Int] = List[Int](),
        pool_size: Int = _DEFAULT_POOL_SIZE,
        n_children_spawned: Int = 0,
    ) raises:
        """Create a ``SeedSequence`` from unsigned 64-bit integer entropy."""
        var ent_words = List[UInt32](capacity=2)
        _append_u64_words(ent_words, entropy)
        var sk_words = _coerce_int_list_to_words(spawn_key)
        var pool = _build_pool(ent_words, sk_words, pool_size)
        self._impl = ArcPointer(
            _SeedSeqCore(
                ent_words^,
                sk_words^,
                pool_size,
                n_children_spawned,
                pool^,
            )
        )

    def __init__(
        out self,
        imm entropy: List[Int],
        *,
        spawn_key: List[Int] = List[Int](),
        pool_size: Int = _DEFAULT_POOL_SIZE,
        n_children_spawned: Int = 0,
    ) raises:
        """Create a ``SeedSequence`` from a sequence of non-negative ``Int`` seeds.
        """
        var ent_words = _coerce_int_list_to_words(entropy)
        var sk_words = _coerce_int_list_to_words(spawn_key)
        var pool = _build_pool(ent_words, sk_words, pool_size)
        self._impl = ArcPointer(
            _SeedSeqCore(
                ent_words^,
                sk_words^,
                pool_size,
                n_children_spawned,
                pool^,
            )
        )

    def __init__(
        out self,
        imm entropy: List[UInt64],
        *,
        spawn_key: List[Int] = List[Int](),
        pool_size: Int = _DEFAULT_POOL_SIZE,
        n_children_spawned: Int = 0,
    ) raises:
        """Create a ``SeedSequence`` from a sequence of ``UInt64`` seeds."""
        var ent_words = _coerce_u64_list_to_words(entropy)
        var sk_words = _coerce_int_list_to_words(spawn_key)
        var pool = _build_pool(ent_words, sk_words, pool_size)
        self._impl = ArcPointer(
            _SeedSeqCore(
                ent_words^,
                sk_words^,
                pool_size,
                n_children_spawned,
                pool^,
            )
        )

    def __init__(out self, imm state: SeedSequenceState) raises:
        """Restore a ``SeedSequence`` from a :class:`SeedSequenceState` snapshot.
        """
        var ent_words = state.entropy.copy()
        var sk_words = state.spawn_key.copy()
        var pool = _build_pool(ent_words, sk_words, state.pool_size)
        self._impl = ArcPointer(
            _SeedSeqCore(
                ent_words^,
                sk_words^,
                state.pool_size,
                state.n_children_spawned,
                pool^,
            )
        )

    def __init__(out self, *, copy: Self):
        """Shallow handle copy sharing the underlying spawn counter."""
        self._impl = copy._impl.copy()

    def pool_size(self) -> Int:
        """Return the configured entropy pool size (at least 4)."""
        return self._impl[].pool_size

    def n_children_spawned(self) -> Int:
        """Return the number of child sequences spawned so far."""
        return self._impl[].n_children_spawned

    def entropy(self) -> List[UInt32]:
        """Return a copy of the 32-bit entropy word sequence."""
        return self._impl[].entropy.copy()

    def spawn_key(self) -> List[UInt32]:
        """Return a copy of the 32-bit spawn key tuple."""
        return self._impl[].spawn_key.copy()

    def state(self) -> SeedSequenceState:
        """Return a serializable :class:`SeedSequenceState` snapshot."""
        return SeedSequenceState(
            self._impl[].entropy,
            self._impl[].spawn_key,
            self._impl[].pool_size,
            self._impl[].n_children_spawned,
        )

    def pool(self) raises -> NDArray:
        """Return the mixed ``uint32`` entropy pool as a 1-D ``NDArray``."""
        var ps = self._impl[].pool_size
        var shape = List[Int](length=1, fill=ps)
        var arr = empty(shape, DTypeDesc(DTypeCode.UINT32))
        var ptr = arr.data_ptr().unsafe_bitcast[UInt32]()
        for i in range(ps):
            ptr.unsafe_store(i, self._impl[].pool[i])
        _ = arr.size()
        return arr^

    def _generate_u32_words(self, n_u32: Int) -> List[UInt32]:
        """Generate ``n_u32`` mixed 32-bit state words without allocating an ``NDArray``.
        """
        var out = List[UInt32](length=n_u32, fill=UInt32(0))
        var ps = self._impl[].pool_size
        var hash_const = _INIT_B
        for i in range(n_u32):
            var v = self._impl[].pool[i % ps] ^ hash_const
            hash_const *= _MULT_B
            v *= hash_const
            v ^= v >> _XSHIFT
            out[i] = v
        return out^

    def _generate_u64_words(self, n_u64: Int) -> List[UInt64]:
        """Generate ``n_u64`` little-endian 64-bit state words for bit-generator seeding.
        """
        var words32 = self._generate_u32_words(n_u64 * 2)
        var out = List[UInt64](length=n_u64, fill=UInt64(0))
        for i in range(n_u64):
            var lo = UInt64(words32[2 * i])
            var hi = UInt64(words32[2 * i + 1])
            out[i] = lo | (hi << 32)
        return out^

    def generate_state(
        self,
        n_words: Int,
        dtype: DTypeDesc = DTypeDesc(DTypeCode.UINT32),
    ) raises -> NDArray:
        """Generate ``n_words`` initial state words of ``uint32`` or ``uint64`` dtype.
        """
        if dtype.code != DTypeCode.UINT32 and dtype.code != DTypeCode.UINT64:
            raise value_error("only support uint32 or uint64")
        if n_words < 0:
            raise value_error("negative dimensions are not allowed")
        var shape = List[Int](length=1, fill=n_words)
        var arr = empty(shape, dtype)
        if n_words == 0:
            return arr^
        if dtype.code == DTypeCode.UINT32:
            var words = self._generate_u32_words(n_words)
            var ptr = arr.data_ptr().unsafe_bitcast[UInt32]()
            for i in range(n_words):
                ptr.unsafe_store(i, words[i])
        else:
            var words = self._generate_u64_words(n_words)
            var ptr = arr.data_ptr().unsafe_bitcast[UInt64]()
            for i in range(n_words):
                ptr.unsafe_store(i, words[i])
        _ = arr.size()
        return arr^

    def spawn(self, n_children: Int) raises -> List[SeedSequence]:
        """Spawn ``n_children`` independent child ``SeedSequence`` objects."""
        if n_children < 0:
            raise value_error("n_children must be non-negative")
        var children = List[SeedSequence](capacity=n_children)
        var start = self._impl[].n_children_spawned
        self._impl[].n_children_spawned = start + n_children
        for i in range(n_children):
            var child_key = self._impl[].spawn_key.copy()
            _append_u64_words(child_key, UInt64(start + i))
            var child_ent = self._impl[].entropy.copy()
            var child = SeedSequence(
                entropy_words=child_ent^,
                spawn_words=child_key^,
                pool_size=self._impl[].pool_size,
                n_children_spawned=0,
            )
            children.append(child)
        return children^
