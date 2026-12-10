"""RND-3 golden fixture runner executing all 2,765 NumPy 2.5.5 cases in step18.txt."""

from std.collections import List
from std.testing import TestSuite, assert_equal, assert_true

from fixture_io import FixtureCase, load_fixtures, parse_decimal
from mojito import arange
from mojito.array import NDArray, empty
from mojito.casting import ORDER_C, ORDER_F
from mojito.dtype import DTypeCode, DTypeDesc, dtype_from_name
from mojito.indexing import IndexSpec, SliceSpec
from mojito.random import (
    BitGenerator,
    Generator,
    PCG64,
    Philox,
    SeedSequence,
    default_rng,
)


def _parse_u64(text: String) raises -> UInt64:
    var s = String(String(text).strip())
    var acc = UInt64(0)
    for i in range(s.byte_length()):
        var c = ord(s[byte=i])
        if c < 48 or c > 57:
            raise Error(String("invalid u64: ", s))
        acc = acc * UInt64(10) + UInt64(c - 48)
    return acc


def _parse_u128(text: String) raises -> UInt128:
    var s = String(String(text).strip())
    var acc = UInt128(0)
    for i in range(s.byte_length()):
        var c = ord(s[byte=i])
        if c < 48 or c > 57:
            raise Error(String("invalid u128: ", s))
        acc = acc * UInt128(10) + UInt128(c - 48)
    return acc


def _parse_i64(text: String) raises -> Int:
    var s = String(String(text).strip())
    if s == "-9223372036854775808":
        return -9223372036854775807 - 1
    return Int(s)


def _parse_hex_u64(text: String) raises -> UInt64:
    var s = String(String(text).strip())
    var acc = UInt64(0)
    for i in range(s.byte_length()):
        var c = ord(s[byte=i])
        var v: UInt64
        if c >= 48 and c <= 57:
            v = UInt64(c - 48)
        elif c >= 97 and c <= 102:
            v = UInt64(c - 87)
        elif c >= 65 and c <= 70:
            v = UInt64(c - 55)
        else:
            raise Error(String("invalid hex: ", s))
        acc = (acc << 4) | v
    return acc


def _bytes_to_hex(ptr: Pointer[UInt8, MutUntrackedOrigin], n: Int) -> String:
    var digits = String("0123456789abcdef")
    var out = String("")
    for i in range(n):
        var b = Int(ptr.unsafe_load(i))
        out += String(digits[byte=(b >> 4) & 0xF])
        out += String(digits[byte=b & 0xF])
    return out


def _fnv1a_bytes(ptr: Pointer[UInt8, MutUntrackedOrigin], n: Int) -> UInt64:
    var h = UInt64(0xCBF29CE484222325)
    for i in range(n):
        h ^= UInt64(ptr.unsafe_load(i))
        h *= UInt64(0x100000001B3)
    return h


def _fnv1a_list(imm data: List[UInt8]) -> UInt64:
    var h = UInt64(0xCBF29CE484222325)
    for i in range(len(data)):
        h ^= UInt64(data[i])
        h *= UInt64(0x100000001B3)
    return h


def _list_to_hex(imm data: List[UInt8]) -> String:
    var digits = String("0123456789abcdef")
    var out = String("")
    for i in range(len(data)):
        var b = Int(data[i])
        out += String(digits[byte=(b >> 4) & 0xF])
        out += String(digits[byte=b & 0xF])
    return out


def _shape_str(imm arr: NDArray) -> String:
    if arr.ndim() == 0:
        return "()"
    var out = String("")
    for ax in range(arr.ndim()):
        if ax > 0:
            out += ","
        out += String(arr.shape(ax))
    return out


def _parse_shape_opt(tok: String) raises -> Optional[List[Int]]:
    if tok == "none":
        return None
    var sh = List[Int]()
    for part in tok.split("x"):
        sh.append(Int(String(part)))
    return Optional[List[Int]](sh^)


def _parse_int_csv(tok: String) raises -> List[Int]:
    var out = List[Int]()
    if tok == "none" or tok.byte_length() == 0:
        return out^
    for part in tok.split(","):
        out.append(Int(String(part)))
    return out^


def _parse_u64_csv(tok: String) raises -> List[UInt64]:
    var out = List[UInt64]()
    if tok.byte_length() == 0:
        return out^
    for part in tok.split(","):
        out.append(_parse_u64(String(part)))
    return out^


def _arr_f64(imm vals: List[Float64]) raises -> NDArray:
    var sh = List[Int](length=1, fill=len(vals))
    var a = empty(sh, DTypeDesc(DTypeCode.FLOAT64))
    var p = a.data_ptr().unsafe_bitcast[Float64]()
    for i in range(len(vals)):
        p.unsafe_store(i, vals[i])
    _ = a.size()
    return a^


def _arr_i64(imm vals: List[Int]) raises -> NDArray:
    var sh = List[Int](length=1, fill=len(vals))
    var a = empty(sh, DTypeDesc(DTypeCode.INT64))
    var p = a.data_ptr().unsafe_bitcast[Int64]()
    for i in range(len(vals)):
        p.unsafe_store(i, Int64(vals[i]))
    _ = a.size()
    return a^


def _dt(name: String) raises -> DTypeDesc:
    return DTypeDesc(dtype_from_name(name))


def _mk_ss(seed_tok: String, sk_tok: String, ps: Int) raises -> SeedSequence:
    var sk = _parse_int_csv(sk_tok)
    if seed_tok.startswith("list:"):
        var body = String(seed_tok[byte=5:])
        var words = _parse_u64_csv(body)
        return SeedSequence(words, spawn_key=sk, pool_size=ps)
    var u = _parse_u64(seed_tok)
    return SeedSequence(u, spawn_key=sk, pool_size=ps)


def _mk_rng(bg_name: String, seed_tok: String) raises -> Generator:
    var u = _parse_u64(seed_tok)
    if bg_name == "pcg64":
        return Generator(PCG64(u))
    return Generator(Philox(u))


def _assert_arr_case(
    imm fc: FixtureCase, imm arr: NDArray, label: String
) raises:
    assert_equal(
        arr.dtype().name(),
        fc.expect_value("expect_dtype"),
        String(label, " dtype"),
    )
    assert_equal(
        _shape_str(arr),
        fc.expect_value("expect_shape"),
        String(label, " shape"),
    )
    var c_arr = arr if arr.flags_c() else arr.deep_copy(ORDER_C)
    var got_hash = _fnv1a_bytes(c_arr.data_ptr(), c_arr.nbytes())
    var want_hash = _parse_hex_u64(fc.expect_value("expect_hash"))
    assert_equal(got_hash, want_hash, String(label, " hash"))
    if fc.expect_count("expect_hex") > 0:
        var got_hex = _bytes_to_hex(c_arr.data_ptr(), c_arr.nbytes())
        assert_equal(
            got_hex, fc.expect_value("expect_hex"), String(label, " hex")
        )
    _ = c_arr.size()


def _run_rand_err(tag: String) raises -> String:
    var r = default_rng(42)
    var nan_v = Float64(0.0) / Float64(0.0)
    var inf_v = Float64(1.0) / Float64(0.0)
    var sh22: List[Int] = [2, 2]
    var sh23: List[Int] = [2, 3]
    var sh44: List[Int] = [4, 4]
    var f64 = DTypeDesc(DTypeCode.FLOAT64)
    var f32 = DTypeDesc(DTypeCode.FLOAT32)
    var i64 = DTypeDesc(DTypeCode.INT64)
    try:
        if tag == "ss_neg":
            _ = SeedSequence(-1)
        elif tag == "ss_pool3":
            _ = SeedSequence(42, pool_size=3)
        elif tag == "ss_spawn_neg":
            _ = SeedSequence(42).spawn(-1)
        elif tag == "ss_dtype":
            _ = SeedSequence(42).generate_state(4, DTypeDesc(DTypeCode.INT32))
        elif tag == "ss_neg_n":
            _ = SeedSequence(42).generate_state(-1)
        elif tag == "ph_seed_key":
            var k: List[UInt64] = [UInt64(1), UInt64(2)]
            _ = Philox(42, key=k^)
        elif tag == "ph_key_len":
            var k: List[UInt64] = [UInt64(1)]
            _ = Philox(key=k^)
        elif tag == "ph_ctr_len":
            var c: List[UInt64] = [UInt64(1), UInt64(2)]
            _ = Philox(42, counter=c^)
        elif tag == "rand_f16":
            _ = r.random(4, dtype=DTypeDesc(DTypeCode.FLOAT16))
        elif tag == "norm_i64":
            _ = r.standard_normal(4, dtype=i64)
        elif tag == "int_f64":
            _ = r.integers(0, 10, 4, dtype=f64)
        elif tag == "out_dtype":
            _ = r.random(out=empty(sh22, f32))
        elif tag == "out_size":
            _ = r.random(size=sh23.copy(), out=empty(sh22, f64))
        elif tag == "out_strided":
            var a = empty(sh44, f64)
            var sp = List[IndexSpec]()
            sp.append(IndexSpec(SliceSpec(None, None, 2)))
            sp.append(IndexSpec(SliceSpec(None, None, 2)))
            _ = r.random(out=a.get_view(sp))
        elif tag == "sg_out_f":
            _ = r.standard_gamma(1.0, out=empty(sh22, f64, ORDER_F))
        elif tag == "pm_out_sh":
            _ = r.permuted(empty(sh22, f64), out=empty(sh23, f64))
        elif tag == "pm_out_cast":
            _ = r.permuted(empty(sh22, f64), out=empty(sh22, f32))
        elif tag == "unif_neg":
            _ = r.uniform(5.0, 2.0)
        elif tag == "unif_ovf":
            _ = r.uniform(-1e308, 1e308)
        elif tag == "norm_sc":
            _ = r.normal(0.0, -1.0)
        elif tag == "exp_sc":
            _ = r.exponential(-1.0)
        elif tag == "sg_neg":
            _ = r.standard_gamma(-1.0)
        elif tag == "gam_sh":
            _ = r.gamma(-1.0, -2.0)
        elif tag == "gam_sc":
            _ = r.gamma(1.0, -2.0)
        elif tag == "beta_a":
            _ = r.beta(0.0, 1.0)
        elif tag == "beta_b":
            _ = r.beta(1.0, 0.0)
        elif tag == "chi_0":
            _ = r.chisquare(0.0)
        elif tag == "bin_n":
            _ = r.binomial(-1, 0.5)
        elif tag == "bin_p":
            _ = r.binomial(10, 1.5)
        elif tag == "bin_cast":
            var v: List[Float64] = [1.0, 2.0]
            _ = r.binomial(_arr_f64(v), 0.5)
        elif tag == "pois_neg":
            _ = r.poisson(-1.0)
        elif tag == "pois_nan":
            _ = r.poisson(nan_v)
        elif tag == "pois_big":
            _ = r.poisson(inf_v)
        elif tag == "int_hi0":
            _ = r.integers(0)
        elif tag == "int_hiep":
            _ = r.integers(-1, endpoint=True)
        elif tag == "int_lo_ge":
            _ = r.integers(5, 5)
        elif tag == "int_lo_gt":
            _ = r.integers(6, 5, endpoint=True)
        elif tag == "int_lo_oob":
            _ = r.integers(-129, 0, dtype=DTypeDesc(DTypeCode.INT8))
        elif tag == "int_hi_oob":
            _ = r.integers(0, 129, dtype=DTypeDesc(DTypeCode.INT8))
        elif tag == "ch_a0":
            _ = r.choice(0, size=1)
        elif tag == "ch_emp":
            var sh0: List[Int] = [0]
            _ = r.choice(empty(sh0, i64), size=1)
        elif tag == "ch_p2d":
            _ = r.choice(4, p=empty(sh22, f64))
        elif tag == "ch_psz":
            var p3: List[Float64] = [0.2, 0.3, 0.5]
            _ = r.choice(4, p=_arr_f64(p3))
        elif tag == "ch_pnan":
            var pn: List[Float64] = [nan_v, -1.0]
            _ = r.choice(2, p=_arr_f64(pn))
        elif tag == "ch_pneg":
            var pn: List[Float64] = [-0.5, 1.5]
            _ = r.choice(2, p=_arr_f64(pn))
        elif tag == "ch_psum":
            var ps: List[Float64] = [0.2, 0.3]
            _ = r.choice(2, p=_arr_f64(ps))
        elif tag == "ch_norep":
            _ = r.choice(3, size=4, replace=False)
        elif tag == "ch_nnz":
            var pz: List[Float64] = [0.0, 0.0, 1.0]
            _ = r.choice(3, size=2, replace=False, p=_arr_f64(pz))
        elif tag == "ch_ax":
            _ = r.choice(arange(0, 4, 1, i64), axis=2)
        elif tag == "shuf_0d":
            r.shuffle(NDArray(5))
        elif tag == "shuf_ax":
            r.shuffle(arange(0, 4, 1, i64), axis=2)
        elif tag == "pm_0d":
            _ = r.permuted(NDArray(5))
        else:
            raise Error(String("unknown err tag: ", tag))
    except e:
        return String(e)
    return String("<NO ERROR>")


def test_step18_golden_fixtures() raises:
    """Execute every single NumPy 2.5.5 golden case in tests/fixtures/step18.txt.
    """
    var ff = load_fixtures("tests/fixtures/step18.txt")
    var total = len(ff.cases)
    assert_true(total >= 2500)

    for idx in range(total):
        ref fc = ff.cases[idx]
        var op = fc.name
        var label = String("case#", idx, " ", op)

        if op == "seed_seq":
            var ss = _mk_ss(fc.arg(0), fc.arg(1), Int(fc.arg(2)))
            var dt = _dt(fc.arg(4))
            var res = ss.generate_state(Int(fc.arg(3)), dt)
            _assert_arr_case(fc, res, label)

        elif op == "seed_seq_spawn":
            var ss = _mk_ss(fc.arg(0), "none", 4)
            var kids = ss.spawn(Int(fc.arg(1)))
            var res = kids[Int(fc.arg(2))].generate_state(
                4, DTypeDesc(DTypeCode.UINT32)
            )
            _assert_arr_case(fc, res, label)

        elif op == "bg_raw":
            var bg_name = fc.arg(0)
            var sd = _parse_u64(fc.arg(1))
            var n = Int(fc.arg(2))
            var res: NDArray
            if bg_name == "pcg64":
                res = PCG64(sd).random_raw(n).value()
            else:
                res = Philox(sd).random_raw(n).value()
            _assert_arr_case(fc, res, label)

        elif op == "bg_adv":
            var bg_name = fc.arg(0)
            var sd = _parse_u64(fc.arg(1))
            var d_tok = fc.arg(2)
            var res: NDArray
            if bg_name == "pcg64":
                var bg = PCG64(sd)
                if d_tok.startswith("-"):
                    _ = bg.advance(Int(d_tok))
                else:
                    _ = bg.advance(_parse_u128(d_tok))
                res = bg.random_raw(16).value()
            else:
                var bg = Philox(sd)
                if d_tok.startswith("-"):
                    _ = bg.advance(Int(d_tok))
                else:
                    var u128 = _parse_u128(d_tok)
                    var d4: List[UInt64] = [
                        UInt64(u128),
                        UInt64(u128 >> 64),
                        UInt64(0),
                        UInt64(0),
                    ]
                    _ = bg.advance(d4)
                res = bg.random_raw(16).value()
            _assert_arr_case(fc, res, label)

        elif op == "bg_jump":
            var bg_name = fc.arg(0)
            var sd = _parse_u64(fc.arg(1))
            var j = Int(fc.arg(2))
            var res: NDArray
            if bg_name == "pcg64":
                res = PCG64(sd).jumped(j).random_raw(16).value()
            else:
                res = Philox(sd).jumped(j).random_raw(16).value()
            _assert_arr_case(fc, res, label)

        elif op == "bg_spawn":
            var bg_name = fc.arg(0)
            var sd = _parse_u64(fc.arg(1))
            var n_k = Int(fc.arg(2))
            var k_i = Int(fc.arg(3))
            var res: NDArray
            if bg_name == "pcg64":
                var kids = PCG64(sd).spawn(n_k)
                res = kids[k_i].random_raw(16).value()
            else:
                var kids = Philox(sd).spawn(n_k)
                res = kids[k_i].random_raw(16).value()
            _assert_arr_case(fc, res, label)

        elif op == "philox_ck":
            var ctr: List[UInt64] = [
                _parse_u64(fc.arg(0)),
                _parse_u64(fc.arg(1)),
                UInt64(0),
                UInt64(0),
            ]
            var key: List[UInt64] = [
                _parse_u64(fc.arg(2)),
                _parse_u64(fc.arg(3)),
            ]
            var ph = Philox(counter=ctr^, key=key^)
            _assert_arr_case(fc, ph.random_raw(32).value(), label)

        elif op == "random":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var dt = _dt(fc.arg(2))
            var sh = _parse_shape_opt(fc.arg(3))
            _assert_arr_case(fc, rng.random(sh, dt), label)

        elif op == "random_out":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var dt = _dt(fc.arg(2))
            var order = ORDER_C if fc.arg(3) == "C" else ORDER_F
            var sh45: List[Int] = [4, 5]
            var buf = empty(sh45, dt, order)
            _ = rng.random(dtype=dt, out=buf)
            _assert_arr_case(fc, buf, label)

        elif op == "std_normal_out":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var dt = _dt(fc.arg(2))
            var order = ORDER_C if fc.arg(3) == "C" else ORDER_F
            var sh45: List[Int] = [4, 5]
            var buf = empty(sh45, dt, order)
            _ = rng.standard_normal(dtype=dt, out=buf)
            _assert_arr_case(fc, buf, label)

        elif op == "std_exp_out":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var dt = _dt(fc.arg(2))
            var order = ORDER_C if fc.arg(3) == "C" else ORDER_F
            var sh45: List[Int] = [4, 5]
            var buf = empty(sh45, dt, order)
            _ = rng.standard_exponential(dtype=dt, out=buf)
            _assert_arr_case(fc, buf, label)

        elif op == "std_gamma_out":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var dt = _dt(fc.arg(2))
            var sh_p = parse_decimal(fc.arg(3))
            var sh45: List[Int] = [4, 5]
            var buf = empty(sh45, dt, ORDER_C)
            _ = rng.standard_gamma(sh_p, dtype=dt, out=buf)
            _assert_arr_case(fc, buf, label)

        elif op == "uniform":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var lo = parse_decimal(fc.arg(2))
            var hi = parse_decimal(fc.arg(3))
            var sh = _parse_shape_opt(fc.arg(4))
            _assert_arr_case(fc, rng.uniform(lo, hi, sh), label)

        elif op == "uniform_bcast":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var lo_v: List[Float64] = [-2.0, 1.0]
            var lo_sh: List[Int] = [2, 1]
            var hi_v: List[Float64] = [2.0, 5.0, 10.0]
            _assert_arr_case(
                fc,
                rng.uniform(_arr_f64(lo_v).reshape(lo_sh), _arr_f64(hi_v)),
                label,
            )

        elif op == "std_normal":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var dt = _dt(fc.arg(2))
            var sh = _parse_shape_opt(fc.arg(3))
            _assert_arr_case(fc, rng.standard_normal(sh, dt), label)

        elif op == "std_exp":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var dt = _dt(fc.arg(2))
            var meth = fc.arg(3)
            var sh = _parse_shape_opt(fc.arg(4))
            _assert_arr_case(fc, rng.standard_exponential(sh, dt, meth), label)

        elif op == "normal":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var lc = parse_decimal(fc.arg(2))
            var sc = parse_decimal(fc.arg(3))
            var sh = _parse_shape_opt(fc.arg(4))
            _assert_arr_case(fc, rng.normal(lc, sc, sh), label)

        elif op == "exp":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var sc = parse_decimal(fc.arg(2))
            var sh = _parse_shape_opt(fc.arg(3))
            _assert_arr_case(fc, rng.exponential(sc, sh), label)

        elif op == "normal_bcast":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var lc_v: List[Float64] = [0.0, 5.0]
            var lc_sh: List[Int] = [2, 1]
            var sc_v: List[Float64] = [1.0, 2.0, 0.5]
            _assert_arr_case(
                fc,
                rng.normal(_arr_f64(lc_v).reshape(lc_sh), _arr_f64(sc_v)),
                label,
            )

        elif op == "exp_bcast":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var sc_v: List[Float64] = [0.0, 1.0, 2.5, 10.0]
            _assert_arr_case(fc, rng.exponential(_arr_f64(sc_v)), label)

        elif op == "integers":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var dt = _dt(fc.arg(2))
            var ep = fc.arg(5) == "1"
            var sh = _parse_shape_opt(fc.arg(6))
            var res: NDArray
            if dt.code == DTypeCode.UINT64:
                res = rng.integers(
                    _parse_u64(fc.arg(3)), _parse_u64(fc.arg(4)), sh, dt, ep
                )
            else:
                res = rng.integers(
                    _parse_i64(fc.arg(3)), _parse_i64(fc.arg(4)), sh, dt, ep
                )
            _assert_arr_case(fc, res, label)

        elif op == "integers_1arg":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var dt = _dt(fc.arg(2))
            var hi_v = Int(fc.arg(3))
            var sz = Int(fc.arg(4))
            _assert_arr_case(fc, rng.integers(hi_v, size=sz, dtype=dt), label)

        elif op == "integers_bcast":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var lo_v: List[Int] = [0, 10]
            var lo_sh: List[Int] = [2, 1]
            var hi_v: List[Int] = [15, 20, 30]
            _assert_arr_case(
                fc,
                rng.integers(
                    _arr_i64(lo_v).reshape(lo_sh),
                    _arr_i64(hi_v),
                    dtype=DTypeDesc(DTypeCode.INT32),
                ),
                label,
            )

        elif op == "bytes":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var raw = rng.bytes(Int(fc.arg(2)))
            var want_h = _parse_hex_u64(fc.expect_value("expect_hash"))
            assert_equal(_fnv1a_list(raw), want_h, String(label, " hash"))
            if fc.expect_count("expect_hex") > 0:
                assert_equal(
                    _list_to_hex(raw),
                    fc.expect_value("expect_hex"),
                    String(label, " hex"),
                )

        elif op == "shuffle_1d":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var dt = _dt(fc.arg(2))
            var n = Int(fc.arg(3))
            var a = arange(0, n, 1, DTypeDesc(DTypeCode.INT64)).astype(dt)
            rng.shuffle(a)
            _assert_arr_case(fc, a, label)

        elif op == "shuffle_2d":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var ax = Int(fc.arg(2))
            var order = ORDER_C if fc.arg(3) == "C" else ORDER_F
            var sh46: List[Int] = [4, 6]
            var a = (
                arange(0, 24, 1, DTypeDesc(DTypeCode.INT64))
                .reshape(sh46)
                .deep_copy(order)
            )
            rng.shuffle(a, axis=ax)
            _assert_arr_case(fc, a, label)

        elif op == "shuffle_3d":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var ax = Int(fc.arg(2))
            var sh234: List[Int] = [2, 3, 4]
            var a = arange(0, 24, 1, DTypeDesc(DTypeCode.INT32)).reshape(sh234)
            rng.shuffle(a, axis=ax)
            _assert_arr_case(fc, a, label)

        elif op == "perm_int":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            _assert_arr_case(fc, rng.permutation(Int(fc.arg(2))), label)

        elif op == "perm_2d":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var ax = Int(fc.arg(2))
            var sh46: List[Int] = [4, 6]
            var a = arange(0, 24, 1, DTypeDesc(DTypeCode.INT64)).reshape(sh46)
            _assert_arr_case(fc, rng.permutation(a, axis=ax), label)

        elif op == "permuted_2d":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var ax_tok = fc.arg(2)
            var order = ORDER_C if fc.arg(3) == "C" else ORDER_F
            var sh46: List[Int] = [4, 6]
            var a = (
                arange(0, 24, 1, DTypeDesc(DTypeCode.INT64))
                .reshape(sh46)
                .deep_copy(order)
            )
            var ax: Optional[Int] = None if ax_tok == "none" else Optional[Int](
                Int(ax_tok)
            )
            _assert_arr_case(fc, rng.permuted(a, axis=ax), label)

        elif op == "permuted_ip":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var ax_tok = fc.arg(2)
            var sh46: List[Int] = [4, 6]
            var a = arange(0, 24, 1, DTypeDesc(DTypeCode.INT64)).reshape(sh46)
            var ax: Optional[Int] = None if ax_tok == "none" else Optional[Int](
                Int(ax_tok)
            )
            _ = rng.permuted(a, axis=ax, out=a)
            _assert_arr_case(fc, a, label)

        elif op == "choice_int_u":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var pop = Int(fc.arg(2))
            var sh = _parse_shape_opt(fc.arg(3))
            _assert_arr_case(fc, rng.choice(pop, sh, True), label)

        elif op == "choice_int_p":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var p_tok = fc.arg(2)
            var sh = _parse_shape_opt(fc.arg(3))
            var p_list: List[Float64]
            if p_tok == "unif4":
                p_list = [0.25, 0.25, 0.25, 0.25]
            elif p_tok == "skew4":
                p_list = [0.1, 0.2, 0.3, 0.4]
            elif p_tok == "degen3":
                p_list = [0.0, 1.0, 0.0]
            else:
                p_list = [0.0, 0.25, 0.75, 0.0]
            _assert_arr_case(
                fc, rng.choice(len(p_list), sh, True, _arr_f64(p_list)), label
            )

        elif op == "choice_arr_u":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var dt = _dt(fc.arg(2))
            var ax = Int(fc.arg(3))
            var sh = _parse_shape_opt(fc.arg(4))
            var sh243: List[Int] = [2, 4, 3]
            var a = (
                arange(0, 24, 1, DTypeDesc(DTypeCode.INT64))
                .astype(dt)
                .reshape(sh243)
            )
            _assert_arr_case(fc, rng.choice(a, sh, True, None, ax), label)

        elif op == "std_gamma":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var dt = _dt(fc.arg(2))
            var sp = parse_decimal(fc.arg(3))
            var sh = _parse_shape_opt(fc.arg(4))
            _assert_arr_case(fc, rng.standard_gamma(sp, sh, dt), label)

        elif op == "gamma":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var sp = parse_decimal(fc.arg(2))
            var sc = parse_decimal(fc.arg(3))
            var sh = _parse_shape_opt(fc.arg(4))
            _assert_arr_case(fc, rng.gamma(sp, sc, sh), label)

        elif op == "beta":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var a_p = parse_decimal(fc.arg(2))
            var b_p = parse_decimal(fc.arg(3))
            var sh = _parse_shape_opt(fc.arg(4))
            _assert_arr_case(fc, rng.beta(a_p, b_p, sh), label)

        elif op == "chisquare":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var df = parse_decimal(fc.arg(2))
            var sh = _parse_shape_opt(fc.arg(3))
            _assert_arr_case(fc, rng.chisquare(df, sh), label)

        elif op == "binomial":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var n_b = Int(fc.arg(2))
            var p_b = parse_decimal(fc.arg(3))
            var sh = _parse_shape_opt(fc.arg(4))
            _assert_arr_case(fc, rng.binomial(n_b, p_b, sh), label)

        elif op == "poisson":
            var rng = _mk_rng(fc.arg(0), fc.arg(1))
            var lam = parse_decimal(fc.arg(2))
            var sh = _parse_shape_opt(fc.arg(3))
            _assert_arr_case(fc, rng.poisson(lam, sh), label)

        elif op == "rand_err":
            var got = _run_rand_err(fc.arg(0))
            assert_equal(got, fc.expect_value("expect_error"), label)

        else:
            raise Error(String("unknown step18 fixture op: ", op))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
