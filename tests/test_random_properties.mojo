"""RND-3 statistical, invariant, and scalar-vs-SIMD equivalence property suite."""

from std.collections import List
from std.ffi import external_call
from std.math import abs, exp, sqrt
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from mojito import arange
from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.random import Generator, PCG64, Philox, default_rng


def _libm_erf(x: Float64) -> Float64:
    return external_call["erf", Float64](x)


def _arr_f64(imm vals: List[Float64]) raises -> NDArray:
    var sh = List[Int](length=1, fill=len(vals))
    var a = empty(sh, DTypeDesc(DTypeCode.FLOAT64))
    var p = a.data_ptr().unsafe_bitcast[Float64]()
    for i in range(len(vals)):
        p.unsafe_store(i, vals[i])
    _ = a.size()
    return a^


def _fnv1a(imm arr: NDArray) -> UInt64:
    var h = UInt64(0xCBF29CE484222325)
    var ptr = arr.data_ptr()
    var n = arr.nbytes()
    for i in range(n):
        h ^= UInt64(ptr.unsafe_load(i))
        h *= UInt64(0x100000001B3)
    _ = arr.size()
    return h


def _sort_f64(mut vals: List[Float64]):
    """Iterative quicksort for KS tests."""
    var n = len(vals)
    if n <= 1:
        return
    var slo = List[Int]()
    var shi = List[Int]()
    slo.append(0)
    shi.append(n - 1)
    while len(slo) > 0:
        var lo = slo.pop()
        var hi = shi.pop()
        while lo < hi:
            if hi - lo <= 16:
                for i in range(lo + 1, hi + 1):
                    var key = vals[i]
                    var j = i - 1
                    while j >= lo and vals[j] > key:
                        vals[j + 1] = vals[j]
                        j -= 1
                    vals[j + 1] = key
                break
            var mid = lo + ((hi - lo) >> 1)
            if vals[mid] < vals[lo]:
                var t = vals[lo]
                vals[lo] = vals[mid]
                vals[mid] = t
            if vals[hi] < vals[lo]:
                var t = vals[lo]
                vals[lo] = vals[hi]
                vals[hi] = t
            if vals[hi] < vals[mid]:
                var t = vals[mid]
                vals[mid] = vals[hi]
                vals[hi] = t
            var pivot = vals[mid]
            var i = lo
            var j = hi
            while i <= j:
                while vals[i] < pivot:
                    i += 1
                while vals[j] > pivot:
                    j -= 1
                if i <= j:
                    var t = vals[i]
                    vals[i] = vals[j]
                    vals[j] = t
                    i += 1
                    j -= 1
            if j - lo > hi - i:
                if lo < j:
                    slo.append(lo)
                    shi.append(j)
                lo = i
            else:
                if i < hi:
                    slo.append(i)
                    shi.append(hi)
                hi = j


def _check_scalar_eq_simd_for_bg(use_philox: Bool) raises:
    var sizes: List[Int] = [
        0,
        1,
        2,
        3,
        4,
        5,
        7,
        8,
        9,
        15,
        16,
        17,
        31,
        32,
        33,
        63,
        64,
        65,
        255,
        256,
        511,
        512,
        513,
        1024,
        4097,
    ]
    var f64 = DTypeDesc(DTypeCode.FLOAT64)
    var f32 = DTypeDesc(DTypeCode.FLOAT32)
    var i64 = DTypeDesc(DTypeCode.INT64)
    var i32 = DTypeDesc(DTypeCode.INT32)

    for s_idx in range(len(sizes)):
        var n = sizes[s_idx]

        # 1. random(f64)
        var g_bulk = Generator(Philox(101)) if use_philox else Generator(
            PCG64(101)
        )
        var g_scal = Generator(Philox(101)) if use_philox else Generator(
            PCG64(101)
        )
        var b_arr = g_bulk.random(n, f64)
        for i in range(n):
            var sv = g_scal.random(None, f64).item_as[DType.float64](0)
            assert_equal(b_arr.item_as[DType.float64](i), sv)
        assert_equal(_fnv1a(g_bulk.random(8)), _fnv1a(g_scal.random(8)))

        # 2. random(f32)
        g_bulk = Generator(Philox(102)) if use_philox else Generator(PCG64(102))
        g_scal = Generator(Philox(102)) if use_philox else Generator(PCG64(102))
        var bf32 = g_bulk.random(n, f32)
        for i in range(n):
            var sv = g_scal.random(None, f32).item_as[DType.float32](0)
            assert_equal(bf32.item_as[DType.float32](i), sv)
        assert_equal(
            _fnv1a(g_bulk.random(8, f32)), _fnv1a(g_scal.random(8, f32))
        )

        # 3. standard_normal(f64)
        g_bulk = Generator(Philox(103)) if use_philox else Generator(PCG64(103))
        g_scal = Generator(Philox(103)) if use_philox else Generator(PCG64(103))
        var bn64 = g_bulk.standard_normal(n, f64)
        for i in range(n):
            var sv = g_scal.standard_normal(None, f64).item_as[DType.float64](0)
            assert_equal(bn64.item_as[DType.float64](i), sv)
        assert_equal(
            _fnv1a(g_bulk.standard_normal(8)),
            _fnv1a(g_scal.standard_normal(8)),
        )

        # 4. standard_normal(f32)
        g_bulk = Generator(Philox(104)) if use_philox else Generator(PCG64(104))
        g_scal = Generator(Philox(104)) if use_philox else Generator(PCG64(104))
        var bn32 = g_bulk.standard_normal(n, f32)
        for i in range(n):
            var sv = g_scal.standard_normal(None, f32).item_as[DType.float32](0)
            assert_equal(bn32.item_as[DType.float32](i), sv)
        assert_equal(
            _fnv1a(g_bulk.standard_normal(8, f32)),
            _fnv1a(g_scal.standard_normal(8, f32)),
        )

        # 5. standard_exponential(f64 & f32)
        g_bulk = Generator(Philox(105)) if use_philox else Generator(PCG64(105))
        g_scal = Generator(Philox(105)) if use_philox else Generator(PCG64(105))
        var be64 = g_bulk.standard_exponential(n, f64)
        for i in range(n):
            var sv = g_scal.standard_exponential(None, f64).item_as[
                DType.float64
            ](0)
            assert_equal(be64.item_as[DType.float64](i), sv)
        assert_equal(
            _fnv1a(g_bulk.standard_exponential(8)),
            _fnv1a(g_scal.standard_exponential(8)),
        )

        # 6. integers(i64 & i32)
        g_bulk = Generator(Philox(106)) if use_philox else Generator(PCG64(106))
        g_scal = Generator(Philox(106)) if use_philox else Generator(PCG64(106))
        var bi64 = g_bulk.integers(0, 100, n, i64)
        for i in range(n):
            var sv = g_scal.integers(0, 100, None, i64).item_as[DType.int64](0)
            assert_equal(bi64.item_as[DType.int64](i), sv)
        assert_equal(
            _fnv1a(g_bulk.integers(0, 100, 8, i64)),
            _fnv1a(g_scal.integers(0, 100, 8, i64)),
        )

        g_bulk = Generator(Philox(107)) if use_philox else Generator(PCG64(107))
        g_scal = Generator(Philox(107)) if use_philox else Generator(PCG64(107))
        var bi32 = g_bulk.integers(-500, 500, n, i32)
        for i in range(n):
            var sv = g_scal.integers(-500, 500, None, i32).item_as[DType.int32](
                0
            )
            assert_equal(bi32.item_as[DType.int32](i), sv)
        assert_equal(
            _fnv1a(g_bulk.integers(-500, 500, 8, i32)),
            _fnv1a(g_scal.integers(-500, 500, 8, i32)),
        )


def test_scalar_eq_simd_bit_exact() raises:
    """Prove bulk AVX2 kernels match sequential scalar draws across all boundaries.
    """
    _check_scalar_eq_simd_for_bg(False)
    _check_scalar_eq_simd_for_bg(True)


def _check_moments(
    imm arr: NDArray,
    exp_mean: Float64,
    exp_var: Float64,
    check_lo: Bool,
    lo_val: Float64,
    check_hi: Bool,
    hi_val: Float64,
    hi_strict: Bool,
) raises:
    var n = arr.size()
    var sum_v = 0.0
    var is_int = arr.dtype().code == DTypeCode.INT64
    var p_f = arr.data_ptr().unsafe_bitcast[Float64]()
    var p_i = arr.data_ptr().unsafe_bitcast[Int64]()
    for i in range(n):
        var v = Float64(p_i.unsafe_load(i)) if is_int else p_f.unsafe_load(i)
        if check_lo:
            assert_true(v >= lo_val)
        if check_hi:
            if hi_strict:
                assert_true(v < hi_val)
            else:
                assert_true(v <= hi_val)
        sum_v += v
    var mean = sum_v / Float64(n)
    var sum_sq = 0.0
    for i in range(n):
        var v = Float64(p_i.unsafe_load(i)) if is_int else p_f.unsafe_load(i)
        var d = v - mean
        sum_sq += d * d
    _ = arr.size()
    var sample_var = sum_sq / Float64(n - 1)
    var se_mean = sqrt(exp_var / Float64(n))
    assert_true(abs(mean - exp_mean) < 5.0 * se_mean)
    # 5-sigma generous bound on sample variance (covers heavy-tailed gamma/exp kurtosis)
    var var_tol = 0.08 * exp_var + 1e-6
    assert_true(abs(sample_var - exp_var) < var_tol)


def _check_all_moments_for_bg(use_philox: Bool) raises:
    var rng = Generator(Philox(2026)) if use_philox else Generator(PCG64(2026))
    var n = 100000
    _check_moments(rng.random(n), 0.5, 1.0 / 12.0, True, 0.0, True, 1.0, True)
    _check_moments(
        rng.uniform(-3.0, 5.0, n), 1.0, 64.0 / 12.0, True, -3.0, True, 5.0, True
    )
    _check_moments(
        rng.standard_normal(n), 0.0, 1.0, False, 0.0, False, 0.0, False
    )
    _check_moments(
        rng.normal(10.0, 2.5, n), 10.0, 6.25, False, 0.0, False, 0.0, False
    )
    _check_moments(
        rng.standard_exponential(n), 1.0, 1.0, True, 0.0, False, 0.0, False
    )
    _check_moments(
        rng.exponential(3.5, n), 3.5, 12.25, True, 0.0, False, 0.0, False
    )
    _check_moments(
        rng.standard_gamma(2.5, n), 2.5, 2.5, True, 0.0, False, 0.0, False
    )
    _check_moments(
        rng.gamma(2.5, 1.5, n), 3.75, 5.625, True, 0.0, False, 0.0, False
    )
    _check_moments(
        rng.beta(2.0, 5.0, n),
        2.0 / 7.0,
        10.0 / 392.0,
        True,
        0.0,
        True,
        1.0,
        False,
    )
    _check_moments(
        rng.beta(0.5, 0.5, n), 0.5, 0.125, True, 0.0, True, 1.0, False
    )
    _check_moments(
        rng.chisquare(4.0, n), 4.0, 8.0, True, 0.0, False, 0.0, False
    )
    _check_moments(
        rng.binomial(20, 0.3, n), 6.0, 4.2, True, 0.0, True, 20.0, False
    )
    _check_moments(
        rng.binomial(200, 0.65, n), 130.0, 45.5, True, 0.0, True, 200.0, False
    )
    _check_moments(rng.poisson(3.5, n), 3.5, 3.5, True, 0.0, False, 0.0, False)
    _check_moments(
        rng.poisson(40.0, n), 40.0, 40.0, True, 0.0, False, 0.0, False
    )


def test_moments_and_ranges_5sigma() raises:
    """Verify sample mean, variance (5-sigma), and support bounds on N=100,000.
    """
    _check_all_moments_for_bg(False)
    _check_all_moments_for_bg(True)


def _ks_stat(imm arr: NDArray, kind: Int) -> Float64:
    """Compute two-sided KS D_N statistic against exact analytic CDF."""
    var n = arr.size()
    var vals = List[Float64](capacity=n)
    var p = arr.data_ptr().unsafe_bitcast[Float64]()
    for i in range(n):
        vals.append(p.unsafe_load(i))
    _ = arr.size()
    _sort_f64(vals)
    var inv_n = 1.0 / Float64(n)
    var inv_sqrt2 = 0.70710678118654752440
    var max_d = 0.0
    for i in range(n):
        var x = vals[i]
        var cdf: Float64
        if kind == 0:  # Uniform(0, 1)
            cdf = x
        elif kind == 1:  # Standard Normal
            cdf = 0.5 * (1.0 + _libm_erf(x * inv_sqrt2))
        elif kind == 2:  # Standard Exponential
            cdf = 1.0 - exp(-x)
        elif kind == 3:  # Chi-square(df=2) == Exp(scale=2)
            cdf = 1.0 - exp(-0.5 * x)
        else:  # Beta(2, 1): F(x) = x^2
            cdf = x * x
        var d1 = abs(Float64(i) * inv_n - cdf)
        var d2 = abs(Float64(i + 1) * inv_n - cdf)
        if d1 > max_d:
            max_d = d1
        if d2 > max_d:
            max_d = d2
    return max_d


def test_ks_continuous_distributions() raises:
    """Verify two-sided KS statistic D_N < 1.95 / sqrt(N) on N=10,000 samples.
    """
    var n = 10000
    var crit = 1.95 / sqrt(Float64(n))  # 0.0195 (p > 0.001)
    for use_philox in range(2):
        var rng = Generator(Philox(777)) if use_philox == 1 else Generator(
            PCG64(777)
        )
        assert_true(_ks_stat(rng.random(n), 0) < crit)
        assert_true(_ks_stat(rng.standard_normal(n), 1) < crit)
        assert_true(_ks_stat(rng.standard_exponential(n), 2) < crit)
        assert_true(_ks_stat(rng.chisquare(2.0, n), 3) < crit)
        assert_true(_ks_stat(rng.beta(2.0, 1.0, n), 4) < crit)


def test_chi2_discrete_distributions() raises:
    """Verify Pearson chi-square goodness-of-fit on integers, choice, binomial, poisson.
    """
    var n = 100000
    var rng = default_rng(2027)

    # 1. integers(0, 10) -> df=9, crit(1e-4) = 33.72
    var ints = rng.integers(0, 10, n)
    var counts = List[Int](length=10, fill=0)
    var ip = ints.data_ptr().unsafe_bitcast[Int64]()
    for i in range(n):
        counts[Int(ip.unsafe_load(i))] += 1
    _ = ints.size()
    var chi2 = 0.0
    var exp_c = Float64(n) / 10.0
    for k in range(10):
        var d = Float64(counts[k]) - exp_c
        chi2 += (d * d) / exp_c
    assert_true(chi2 < 33.72)

    # 2. choice(5, p=[0.05, 0.15, 0.25, 0.30, 0.25]) -> df=4, crit(1e-4) = 23.51
    var probs: List[Float64] = [0.05, 0.15, 0.25, 0.30, 0.25]
    var ch = rng.choice(5, size=n, replace=True, p=_arr_f64(probs))
    var c5 = List[Int](length=5, fill=0)
    var cp = ch.data_ptr().unsafe_bitcast[Int64]()
    for i in range(n):
        c5[Int(cp.unsafe_load(i))] += 1
    _ = ch.size()
    chi2 = 0.0
    for k in range(5):
        var ec = Float64(n) * probs[k]
        var d = Float64(c5[k]) - ec
        chi2 += (d * d) / ec
    assert_true(chi2 < 23.51)

    # 3. binomial(10, 0.4) -> merge bins 0..8 and >=9 (10 bins, df=9, crit=33.72)
    var bin_s = rng.binomial(10, 0.4, n)
    var cb = List[Int](length=10, fill=0)
    var bp = bin_s.data_ptr().unsafe_bitcast[Int64]()
    for i in range(n):
        var v = Int(bp.unsafe_load(i))
        cb[v if v < 9 else 9] += 1
    _ = bin_s.size()
    var bin_pmf: List[Float64] = [
        0.0060466176,
        0.0403107840,
        0.1209323520,
        0.2149908480,
        0.2508226560,
        0.2006581248,
        0.1114767360,
        0.0424673280,
        0.0106168320,
        0.0016777216,
    ]
    chi2 = 0.0
    for k in range(10):
        var ec = Float64(n) * bin_pmf[k]
        var d = Float64(cb[k]) - ec
        chi2 += (d * d) / ec
    assert_true(chi2 < 33.72)

    # 4. poisson(4.0) -> bins 0..9 and >=10 (11 bins, df=10, crit(1e-4)=35.56)
    var pois_s = rng.poisson(4.0, n)
    var cp11 = List[Int](length=11, fill=0)
    var pp = pois_s.data_ptr().unsafe_bitcast[Int64]()
    for i in range(n):
        var v = Int(pp.unsafe_load(i))
        cp11[v if v < 10 else 10] += 1
    _ = pois_s.size()
    var e_m4 = exp(-4.0)
    var tail_p = 1.0
    var fact = 1.0
    var pow4 = 1.0
    chi2 = 0.0
    for k in range(10):
        if k > 0:
            fact *= Float64(k)
            pow4 *= 4.0
        var pk = e_m4 * pow4 / fact
        tail_p -= pk
        var ec = Float64(n) * pk
        var d = Float64(cp11[k]) - ec
        chi2 += (d * d) / ec
    var ec_tail = Float64(n) * tail_p
    var d_tail = Float64(cp11[10]) - ec_tail
    chi2 += (d_tail * d_tail) / ec_tail
    assert_true(chi2 < 35.56)


def test_permutation_invariants_and_spawn_independence() raises:
    """Verify permutation multiset conservation, marginal uniformity, and spawn independence.
    """
    var rng = default_rng(31415)
    # 500 trials of permutation(20): exact bijection
    for _ in range(500):
        var p = rng.permutation(20)
        var seen = List[Bool](length=20, fill=False)
        for i in range(20):
            var v = Int(p.item_as[DType.int64](i))
            assert_true(v >= 0 and v < 20)
            assert_false(seen[v])
            seen[v] = True

    # Marginal uniformity of permutation(10) over 10,000 trials
    var pos_counts = List[Int](length=100, fill=0)
    for _ in range(10000):
        var p = rng.permutation(10)
        for pos in range(10):
            var val = Int(p.item_as[DType.int64](pos))
            pos_counts[pos * 10 + val] += 1
    for cell in range(100):
        assert_true(pos_counts[cell] > 820 and pos_counts[cell] < 1180)

    # Spawn independence: correlation between child 0 and child 1 near 0
    var kids = rng.spawn(2)
    var x = kids[0].standard_normal(10000)
    var y = kids[1].standard_normal(10000)
    var xp = x.data_ptr().unsafe_bitcast[Float64]()
    var yp = y.data_ptr().unsafe_bitcast[Float64]()
    var dot = 0.0
    for i in range(10000):
        dot += xp.unsafe_load(i) * yp.unsafe_load(i)
    _ = x.size()
    _ = y.size()
    var corr = dot / 10000.0
    assert_true(abs(corr) < 0.05)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
