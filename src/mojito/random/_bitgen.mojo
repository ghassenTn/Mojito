"""Type-erased ``BitGenerator`` handle wrapping ``PCG64`` and ``Philox``.

Follows Mojito's D1/D3 design: concrete handle with O(1) ``ArcPointer`` sharing
and single-branch dispatch at operation boundaries into monomorphized AVX2
kernels.
"""

from std.collections import List

from mojito.array import NDArray
from mojito.random._common import type_error
from mojito.random._pcg64 import PCG64
from mojito.random._philox import Philox
from mojito.random._seed_seq import SeedSequence


comptime BITGEN_PCG64: UInt8 = 0
comptime BITGEN_PHILOX: UInt8 = 1


struct BitGenerator(Copyable, ImplicitlyCopyable, Movable):
    """Type-erased handle to a supported bit generator (``PCG64`` or ``Philox``).

    Shares the underlying PRNG core via ``ArcPointer`` so state mutations
    performed through :class:`Generator` are immediately visible through the
    original ``PCG64`` or ``Philox`` handle.
    """

    var _kind: UInt8
    var _pcg: Optional[PCG64]
    var _philox: Optional[Philox]

    @implicit
    def __init__(out self, bg: PCG64):
        """Wrap a :class:`PCG64` handle."""
        self._kind = BITGEN_PCG64
        self._pcg = bg
        self._philox = None

    @implicit
    def __init__(out self, bg: Philox):
        """Wrap a :class:`Philox` handle."""
        self._kind = BITGEN_PHILOX
        self._pcg = None
        self._philox = bg

    def __init__(out self, *, copy: Self):
        """O(1) shallow copy sharing the underlying bit generator state."""
        self._kind = copy._kind
        self._pcg = copy._pcg
        self._philox = copy._philox

    def name(self) -> String:
        """Return the bit generator class name (``"PCG64"`` or ``"Philox"``)."""
        if self._kind == BITGEN_PCG64:
            return String("PCG64")
        return String("Philox")

    def is_pcg64(self) -> Bool:
        """Return True when backed by ``PCG64``."""
        return self._kind == BITGEN_PCG64

    def is_philox(self) -> Bool:
        """Return True when backed by ``Philox``."""
        return self._kind == BITGEN_PHILOX

    def as_pcg64(self) raises -> PCG64:
        """Extract the underlying :class:`PCG64` handle (shares state)."""
        if self._kind != BITGEN_PCG64:
            raise type_error(
                String("BitGenerator is ", self.name(), ", not PCG64")
            )
        return self._pcg.value()

    def as_philox(self) raises -> Philox:
        """Extract the underlying :class:`Philox` handle (shares state)."""
        if self._kind != BITGEN_PHILOX:
            raise type_error(
                String("BitGenerator is ", self.name(), ", not Philox")
            )
        return self._philox.value()

    def seed_seq(self) -> SeedSequence:
        """Return the underlying :class:`SeedSequence` handle."""
        if self._kind == BITGEN_PCG64:
            return self._pcg.value().seed_seq()
        return self._philox.value().seed_seq()

    @always_inline
    def next_uint64(self) -> UInt64:
        """Emit the next raw 64-bit unsigned integer."""
        if self._kind == BITGEN_PCG64:
            return self._pcg.value()._impl[].next_uint64()
        return self._philox.value()._impl[].next_uint64()

    @always_inline
    def next_uint32(self) -> UInt32:
        """Emit the next 32-bit unsigned integer."""
        if self._kind == BITGEN_PCG64:
            return self._pcg.value()._impl[].next_uint32()
        return self._philox.value()._impl[].next_uint32()

    @always_inline
    def next_double(self) -> Float64:
        """Emit the next uniform float64 in ``[0.0, 1.0)``."""
        if self._kind == BITGEN_PCG64:
            return self._pcg.value()._impl[].next_double()
        return self._philox.value()._impl[].next_double()

    @always_inline
    def next_float(self) -> Float32:
        """Emit the next uniform float32 in ``[0.0, 1.0)``."""
        if self._kind == BITGEN_PCG64:
            return self._pcg.value()._impl[].next_float()
        return self._philox.value()._impl[].next_float()

    def random_raw(self) -> UInt64:
        """Return the next raw 64-bit unsigned integer."""
        return self.next_uint64()

    def random_raw(
        self, size: Int, output: Bool = True
    ) raises -> Optional[NDArray]:
        """Draw ``size`` raw ``uint64`` outputs."""
        if self._kind == BITGEN_PCG64:
            return self._pcg.value().random_raw(size, output)
        return self._philox.value().random_raw(size, output)

    def random_raw(
        self, imm size: List[Int], output: Bool = True
    ) raises -> Optional[NDArray]:
        """Draw an ``NDArray`` of raw ``uint64`` outputs with shape ``size``."""
        if self._kind == BITGEN_PCG64:
            return self._pcg.value().random_raw(size, output)
        return self._philox.value().random_raw(size, output)

    def advance(self, delta: Int) -> BitGenerator:
        """Advance state in place by ``delta`` and return ``self``."""
        if self._kind == BITGEN_PCG64:
            _ = self._pcg.value().advance(delta)
            return self
        _ = self._philox.value().advance(delta)
        return self

    def jumped(self, jumps: Int = 1) -> BitGenerator:
        """Return a new jumped ``BitGenerator`` of the same concrete kind."""
        if self._kind == BITGEN_PCG64:
            return BitGenerator(self._pcg.value().jumped(jumps))
        return BitGenerator(self._philox.value().jumped(jumps))

    def spawn(self, n_children: Int) raises -> List[BitGenerator]:
        """Spawn ``n_children`` independent ``BitGenerator`` handles."""
        var out = List[BitGenerator](capacity=n_children)
        if self._kind == BITGEN_PCG64:
            var kids = self._pcg.value().spawn(n_children)
            for i in range(n_children):
                out.append(BitGenerator(kids[i]))
            return out^
        var kids = self._philox.value().spawn(n_children)
        for i in range(n_children):
            out.append(BitGenerator(kids[i]))
        return out^
