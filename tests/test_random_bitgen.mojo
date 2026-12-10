"""RND-1 tests: SeedSequence, PCG64, Philox, BitGenerator, default_rng, and bit-exact streams."""

from std.collections import List
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from mojito.array import NDArray, empty
from mojito.casting import ORDER_F
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.random import (
    BitGenerator,
    Generator,
    PCG64,
    Philox,
    SeedSequence,
    default_rng,
)


def _fnv1a_update(mut h: UInt64, imm arr: NDArray):
    """Fold every raw byte of a contiguous ``NDArray`` into an FNV-1a 64-bit hash.
    """
    var ptr = arr.data_ptr()
    var n = arr.nbytes()
    for i in range(n):
        h ^= UInt64(ptr.unsafe_load(i))
        h *= UInt64(0x100000001B3)
    _ = arr.size()


def _fnv1a_update_bytes(mut h: UInt64, imm data: List[UInt8]):
    for i in range(len(data)):
        h ^= UInt64(data[i])
        h *= UInt64(0x100000001B3)


def _fnv1a(imm arr: NDArray) -> UInt64:
    var h = UInt64(0xCBF29CE484222325)
    _fnv1a_update(h, arr)
    return h


def test_seed_sequence_reference_vectors() raises:
    """Verify NumPy 2.5.5 C++ reference vectors, zero-padding, and spawning."""
    var s0 = SeedSequence(42)
    var st42 = s0.generate_state(4, DTypeDesc(DTypeCode.UINT32))
    assert_equal(st42.item_as[DType.uint32](0), UInt32(3444837047))
    assert_equal(st42.item_as[DType.uint32](1), UInt32(2669555309))
    assert_equal(st42.item_as[DType.uint32](2), UInt32(2046530742))
    assert_equal(st42.item_as[DType.uint32](3), UInt32(3581440988))

    var ref_seed: List[Int] = [3735928559, 195939070, 229505742, 305419896]
    var ss = SeedSequence(ref_seed)
    var g32 = ss.generate_state(4, DTypeDesc(DTypeCode.UINT32))
    assert_equal(g32.item_as[DType.uint32](0), UInt32(3914649087))
    assert_equal(g32.item_as[DType.uint32](1), UInt32(576849849))
    assert_equal(g32.item_as[DType.uint32](2), UInt32(3593928901))
    assert_equal(g32.item_as[DType.uint32](3), UInt32(2229911004))

    var g64 = ss.generate_state(2, DTypeDesc(DTypeCode.UINT64))
    assert_equal(g64.item_as[DType.uint64](0), UInt64(2477551240072187391))
    assert_equal(g64.item_as[DType.uint64](1), UInt64(9577394838764454085))

    # Zero-padding distinction: 42 vs 42 << 32 and spawn_key=(0,)
    var s_hi = SeedSequence(UInt64(42) << 32)
    assert_true(
        s_hi.generate_state(4).item_as[DType.uint32](0)
        != st42.item_as[DType.uint32](0)
    )
    var sk0: List[Int] = [0]
    var s_sk = SeedSequence(42, spawn_key=sk0)
    assert_true(
        s_sk.generate_state(4).item_as[DType.uint32](0)
        != st42.item_as[DType.uint32](0)
    )

    # State snapshot round-trip + OS entropy uniqueness
    var kids = s0.spawn(3)
    assert_equal(len(kids), 3)
    assert_equal(s0.n_children_spawned(), 3)
    var restored = SeedSequence(s0.state())
    assert_equal(restored.n_children_spawned(), 3)
    assert_equal(
        restored.generate_state(4).item_as[DType.uint32](0),
        s0.generate_state(4).item_as[DType.uint32](0),
    )

    var os1 = SeedSequence()
    var os2 = SeedSequence()
    assert_true(
        os1.generate_state(4).item_as[DType.uint32](0)
        != os2.generate_state(4).item_as[DType.uint32](0)
    )


def test_pcg64_bit_exact_streams_and_advance() raises:
    """Verify bit-exact parity with NumPy 2.5.5 pcg64-testset-1 & testset-2."""
    var bg1 = PCG64(UInt64(0xDEADBEAF))
    var raw1 = bg1.random_raw(1000).value()
    assert_equal(_fnv1a(raw1), UInt64(0xDD1E93A226CAB1CE))
    assert_equal(raw1.item_as[DType.uint64](0), UInt64(0x60D24054E17A0698))
    assert_equal(raw1.item_as[DType.uint64](999), UInt64(0xA5CB380B8DE10D10))

    var bg2 = PCG64(0)
    var raw2 = bg2.random_raw(1000).value()
    assert_equal(_fnv1a(raw2), UInt64(0xFCEDA8D4D292858A))
    assert_equal(raw2.item_as[DType.uint64](0), UInt64(0xA30FEBCFD9C2825F))
    assert_equal(raw2.item_as[DType.uint64](999), UInt64(0x6148329042F743B0))

    # Advance large (test_direct.py::TestPCG64::test_advance_large)
    var bg_adv = PCG64(UInt64(38219308213743))
    var delta_u128 = (
        (UInt128(1) << 96)
        + (UInt128(1) << 64)
        + (UInt128(1) << 32)
        + (UInt128(1) << 16)
        + (UInt128(1) << 8)
        + (UInt128(1) << 4)
        + (UInt128(1) << 2)
        + (UInt128(1) << 1)
    )
    _ = bg_adv.advance(delta_u128)
    var lo_part = UInt64(bg_adv.state().state)
    var hi_part = UInt64(bg_adv.state().state >> 64)
    assert_equal(hi_part, UInt64(7333303051557551291))
    assert_equal(lo_part, UInt64(3679263924632699135))

    # Advance forward + backward symmetry & jumped(2) == jumped(1).jumped(1)
    var bg_sym = PCG64(UInt64(0xDEADBEAF))
    var st0 = bg_sym.state()
    _ = bg_sym.advance(123)
    var w123 = bg_sym.random_raw()
    bg_sym.set_state(st0)
    _ = bg_sym.advance(200)
    _ = bg_sym.advance(-77)
    assert_equal(bg_sym.random_raw(), w123)

    var j2 = PCG64(UInt64(0xDEADBEAF)).jumped(2)
    var j1_1 = PCG64(UInt64(0xDEADBEAF)).jumped(1).jumped(1)
    assert_equal(j2.state().state, j1_1.state().state)


def test_philox_bit_exact_streams_and_advance() raises:
    """Verify bit-exact parity with NumPy 2.5.5 philox-testset-1 & testset-2."""
    var bg1 = Philox(UInt64(0xDEADBEAF))
    var raw1 = bg1.random_raw(1000).value()
    assert_equal(_fnv1a(raw1), UInt64(0x19B5127AD4A45DF5))
    assert_equal(raw1.item_as[DType.uint64](0), UInt64(0xEDC95200E2BD66A5))
    assert_equal(raw1.item_as[DType.uint64](999), UInt64(0x1F83A32D4ADFD2ED))

    var bg2 = Philox(0)
    var raw2 = bg2.random_raw(1000).value()
    assert_equal(_fnv1a(raw2), UInt64(0xF534DB6DDDC3BC9C))
    assert_equal(raw2.item_as[DType.uint64](0), UInt64(0x0399E5B222B82FA9))
    assert_equal(raw2.item_as[DType.uint64](999), UInt64(0x57C05F47FF62380D))

    # Key/counter explicit init matches seeded state
    var st = Philox(UInt64(0xDEADBEAF)).state()
    var keyed = Philox(counter=st.counter.copy(), key=st.key.copy())
    assert_equal(keyed.random_raw(), UInt64(0xEDC95200E2BD66A5))

    # Advance 1 block == skip 4 raw uint64s; jumped(3) adds 3 to counter[2]
    var pa = Philox(UInt64(0xDEADBEAF))
    _ = pa.advance(1)
    assert_equal(pa.random_raw(), UInt64(0x38A7D2AE422F2E2C))
    var pj = Philox(UInt64(0xDEADBEAF)).jumped(3)
    assert_equal(pj.state().counter[2], UInt64(3))
    assert_equal(pj.state().buffer_pos, 4)


def test_shared_state_passthrough_and_spawning() raises:
    """Verify shared ArcPointer semantics across PCG64/Philox, BitGenerator, and Generator.
    """
    var bg = Philox(42)
    var rng = default_rng(bg)
    var rng2 = default_rng(rng)
    assert_equal(String(rng), "Generator(Philox)")
    assert_equal(rng.bit_generator().name(), "Philox")

    # Advancing through rng2 updates bg immediately
    _ = rng2.random(4)
    assert_equal(bg.state().counter[0], UInt64(1))
    assert_equal(bg.state().buffer_pos, 4)

    # Synchronized spawn counters: seq -> bg -> rng
    var r = default_rng(7)
    var seq = r.bit_generator().seed_seq()
    var s_kids = seq.spawn(5)
    var bg_kids = r.bit_generator().spawn(5)
    var g_kids = r.spawn(5)
    assert_equal(s_kids[4].spawn_key()[0], UInt32(4))
    assert_equal(bg_kids[0].seed_seq().spawn_key()[0], UInt32(5))
    assert_equal(
        g_kids[0].bit_generator().seed_seq().spawn_key()[0], UInt32(10)
    )
    assert_equal(
        g_kids[4].bit_generator().seed_seq().spawn_key()[0], UInt32(14)
    )


def test_rnd1_10k_bit_exact_streams() raises:
    """Verify 10,000-element bit-exact parity for random/normal/exponential (f64 & f32, PCG64 & Philox).
    """
    var f64 = DTypeDesc(DTypeCode.FLOAT64)
    var f32 = DTypeDesc(DTypeCode.FLOAT32)

    # PCG64 f64
    assert_equal(
        _fnv1a(Generator(PCG64(42)).random(10000, dtype=f64)),
        UInt64(0xE23D7C5E93992095),
    )
    assert_equal(
        _fnv1a(Generator(PCG64(42)).standard_normal(10000, dtype=f64)),
        UInt64(0x16B9F02121EEBB2B),
    )
    assert_equal(
        _fnv1a(Generator(PCG64(42)).standard_exponential(10000, dtype=f64)),
        UInt64(0x86E340E67CFE76C6),
    )
    assert_equal(
        _fnv1a(
            Generator(PCG64(42)).standard_exponential(
                10000, dtype=f64, method="inv"
            )
        ),
        UInt64(0x65283B2249301FED),
    )

    # PCG64 f32
    assert_equal(
        _fnv1a(Generator(PCG64(42)).random(10000, dtype=f32)),
        UInt64(0xF79F7DA0A85FB853),
    )
    assert_equal(
        _fnv1a(Generator(PCG64(42)).standard_normal(10000, dtype=f32)),
        UInt64(0xC352CD52DEB9E83D),
    )
    assert_equal(
        _fnv1a(Generator(PCG64(42)).standard_exponential(10000, dtype=f32)),
        UInt64(0x5407895168260AD7),
    )
    assert_equal(
        _fnv1a(
            Generator(PCG64(42)).standard_exponential(
                10000, dtype=f32, method="inv"
            )
        ),
        UInt64(0xC307CA6F02AD89BF),
    )

    # Philox f64
    assert_equal(
        _fnv1a(Generator(Philox(42)).random(10000, dtype=f64)),
        UInt64(0x80D902569F1A141D),
    )
    assert_equal(
        _fnv1a(Generator(Philox(42)).standard_normal(10000, dtype=f64)),
        UInt64(0x92EB94B12840A364),
    )
    assert_equal(
        _fnv1a(Generator(Philox(42)).standard_exponential(10000, dtype=f64)),
        UInt64(0xFAC20395CB1B03E4),
    )
    assert_equal(
        _fnv1a(
            Generator(Philox(42)).standard_exponential(
                10000, dtype=f64, method="inv"
            )
        ),
        UInt64(0x091323957CA38575),
    )

    # Philox f32
    assert_equal(
        _fnv1a(Generator(Philox(42)).random(10000, dtype=f32)),
        UInt64(0x9D4276C6AA740003),
    )
    assert_equal(
        _fnv1a(Generator(Philox(42)).standard_normal(10000, dtype=f32)),
        UInt64(0x22849F7D1CA2D4B0),
    )
    assert_equal(
        _fnv1a(Generator(Philox(42)).standard_exponential(10000, dtype=f32)),
        UInt64(0x2B4C7F350CEBC2D8),
    )
    assert_equal(
        _fnv1a(
            Generator(Philox(42)).standard_exponential(
                10000, dtype=f32, method="inv"
            )
        ),
        UInt64(0x8E78F3EB3AB8F124),
    )


def test_rnd1_mixed_state_transitions() raises:
    """Verify bit-exact mixed f32/f64/bytes/uniform/normal/exponential sequence.
    """
    var f32 = DTypeDesc(DTypeCode.FLOAT32)
    var gp = Generator(PCG64(12345))
    var a1 = gp.random(1, dtype=f32)
    assert_equal(_fnv1a(a1), UInt64(0xFBA7B6B8AFCE55DA))
    var a2 = gp.random(100, dtype=f32)
    assert_equal(_fnv1a(a2), UInt64(0x8E2F92A50B0A7213))
    var a3 = gp.standard_normal(101, dtype=f32)
    assert_equal(_fnv1a(a3), UInt64(0x5BFD5CDCA996CF6B))
    var a4 = gp.standard_exponential(101, dtype=f32)
    assert_equal(_fnv1a(a4), UInt64(0x5D2DE62500C3D12D))
    var a5 = gp.bytes(33)
    var h5 = UInt64(0xCBF29CE484222325)
    _fnv1a_update_bytes(h5, a5)
    assert_equal(h5, UInt64(0x89A601BADAB4CB14))
    var a6 = gp.uniform(-2.5, 7.5, 1000)
    assert_equal(_fnv1a(a6), UInt64(0xBB462B77A3F370E9))
    var a7 = gp.normal(3.0, 2.0, 1000)
    assert_equal(_fnv1a(a7), UInt64(0x29EED442BDE4D8F3))
    var a8 = gp.exponential(2.5, 1000)
    assert_equal(_fnv1a(a8), UInt64(0xA340660DA363354A))

    var gx = Generator(Philox(12345))
    var x1 = gx.random(1, dtype=f32)
    assert_equal(_fnv1a(x1), UInt64(0x459D0B4CBE3C88B9))
    var x2 = gx.random(100, dtype=f32)
    assert_equal(_fnv1a(x2), UInt64(0x60F0CF5A341B26FC))
    var x3 = gx.standard_normal(101, dtype=f32)
    assert_equal(_fnv1a(x3), UInt64(0x2C2E938F32280C45))
    var x4 = gx.standard_exponential(101, dtype=f32)
    assert_equal(_fnv1a(x4), UInt64(0xF3BD2CDB41842D69))
    var x5 = gx.bytes(33)
    var hx5 = UInt64(0xCBF29CE484222325)
    _fnv1a_update_bytes(hx5, x5)
    assert_equal(hx5, UInt64(0x8454337BEBC91D25))
    var x6 = gx.uniform(-2.5, 7.5, 1000)
    assert_equal(_fnv1a(x6), UInt64(0x012F9EB04EE0F2C9))
    var x7 = gx.normal(3.0, 2.0, 1000)
    assert_equal(_fnv1a(x7), UInt64(0xF2332DE62B756BCC))
    var x8 = gx.exponential(2.5, 1000)
    assert_equal(_fnv1a(x8), UInt64(0x15DF79EBC8B58085))

    # Verify out= (both C and F contiguous) fills destination in place
    var f_out = empty([2, 3], DTypeDesc(DTypeCode.FLOAT64), ORDER_F)
    var g_out = default_rng(99)
    var ret = g_out.random(out=f_out)
    assert_true(ret.flags_f())
    assert_false(ret.flags_c())
    assert_equal(f_out.item(0, 0).as_float64(), ret.item(0, 0).as_float64())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
