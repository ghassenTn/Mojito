"""RND-2 tests: exact NumPy 2.5.5 error strings for all mojito.random APIs."""

from std.collections import List
from std.testing import TestSuite, assert_equal, assert_true

from mojito import arange
from mojito.array import NDArray, empty
from mojito.casting import ORDER_F
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.indexing import IndexSpec, SliceSpec
from mojito.random import (
    PCG64,
    PCG64State,
    Philox,
    PhiloxState,
    SeedSequence,
    default_rng,
)


def _arr_f64(imm vals: List[Float64]) raises -> NDArray:
    var sh = List[Int](length=1, fill=len(vals))
    var a = empty(sh, DTypeDesc(DTypeCode.FLOAT64))
    var p = a.data_ptr().unsafe_bitcast[Float64]()
    for i in range(len(vals)):
        p.unsafe_store(i, vals[i])
    _ = a.size()
    return a^


def _assert_err(got: String, expected: String) raises:
    assert_equal(got, expected)


def test_seed_and_bitgen_errors() raises:
    """Verify exact SeedSequence, PCG64, and Philox error messages."""
    var msg = String("")
    try:
        _ = SeedSequence(-1)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: expected non-negative integer")

    msg = ""
    try:
        _ = SeedSequence(42, pool_size=3)
    except e:
        msg = String(e)
    _assert_err(
        msg, "ValueError: The size of the entropy pool should be at least 4"
    )

    msg = ""
    try:
        _ = SeedSequence(42).spawn(-1)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: n_children must be non-negative")

    msg = ""
    try:
        _ = SeedSequence(42).generate_state(4, DTypeDesc(DTypeCode.INT32))
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: only support uint32 or uint64")

    msg = ""
    try:
        _ = SeedSequence(42).generate_state(-1)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: negative dimensions are not allowed")

    msg = ""
    try:
        var k: List[UInt64] = [UInt64(1)]
        _ = Philox(key=k.copy())
    except e:
        msg = String(e)
    _assert_err(
        msg, "ValueError: key must have 2 elements when using array form"
    )

    msg = ""
    try:
        var c: List[UInt64] = [UInt64(1), UInt64(2)]
        _ = Philox(42, counter=c.copy())
    except e:
        msg = String(e)
    _assert_err(
        msg, "ValueError: counter must have 4 elements when using array form"
    )

    msg = ""
    try:
        var k: List[UInt64] = [UInt64(1), UInt64(2)]
        _ = Philox(42, key=k.copy())
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: seed and key cannot be both used")

    msg = ""
    try:
        var ph = Philox(42)
        var bad = ph.state()
        bad.buffer_pos = 5
        ph.set_state(bad)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: buffer_pos must be between 1 and 4")

    msg = ""
    try:
        var pcg = PCG64(42)
        var bad = pcg.state()
        bad.bit_generator = "Philox"
        pcg.set_state(bad)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: state must be for a PCG64 PRNG")


def test_dtype_and_out_errors() raises:
    """Verify unsupported dtype and all 3 out= contract errors."""
    var rng = default_rng(42)
    var msg = String("")

    try:
        _ = rng.random(4, dtype=DTypeDesc(DTypeCode.FLOAT16))
    except e:
        msg = String(e)
    _assert_err(msg, "TypeError: Unsupported dtype dtype('float16') for random")

    msg = ""
    try:
        _ = rng.standard_normal(4, dtype=DTypeDesc(DTypeCode.INT64))
    except e:
        msg = String(e)
    _assert_err(
        msg, "TypeError: Unsupported dtype dtype('int64') for standard_normal"
    )

    msg = ""
    try:
        _ = rng.integers(0, 10, 4, dtype=DTypeDesc(DTypeCode.FLOAT64))
    except e:
        msg = String(e)
    _assert_err(
        msg, "TypeError: Unsupported dtype dtype('float64') for integers"
    )

    # out= wrong dtype
    var sh22: List[Int] = [2, 2]
    var out_f32 = empty(sh22, DTypeDesc(DTypeCode.FLOAT32))
    msg = ""
    try:
        _ = rng.random(out=out_f32)
    except e:
        msg = String(e)
    _assert_err(
        msg,
        (
            "TypeError: Supplied output array has the wrong type. Expected"
            " float64, got float32"
        ),
    )

    # out= size mismatch
    var out_f64 = empty(sh22, DTypeDesc(DTypeCode.FLOAT64))
    var sh23: List[Int] = [2, 3]
    msg = ""
    try:
        _ = rng.random(size=sh23.copy(), out=out_f64)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: size must match out.shape when used together")

    # out= non-contiguous for random
    var sh44: List[Int] = [4, 4]
    var non_contig = arange(0, 16, 1, DTypeDesc(DTypeCode.FLOAT64)).reshape(
        sh44
    )
    var step2_specs = List[IndexSpec]()
    step2_specs.append(IndexSpec(SliceSpec(None, None, 2)))
    step2_specs.append(IndexSpec(SliceSpec(None, None, 2)))
    var strided = non_contig.get_view(step2_specs)
    msg = ""
    try:
        _ = rng.random(out=strided)
    except e:
        msg = String(e)
    _assert_err(
        msg,
        (
            "ValueError: Supplied output array must be contiguous, writable,"
            " aligned, and in machine byte-order."
        ),
    )
    # F-contiguous rejected by standard_gamma (C-only!)
    var out_f_ord = empty(sh22, DTypeDesc(DTypeCode.FLOAT64), ORDER_F)
    msg = ""
    try:
        _ = rng.standard_gamma(1.0, out=out_f_ord)
    except e:
        msg = String(e)
    _assert_err(
        msg,
        (
            "ValueError: Supplied output array must be C-contiguous, writable,"
            " aligned, and in machine byte-order."
        ),
    )

    # permuted out= shape mismatch and unsafe cast
    var x = arange(0, 4, 1, DTypeDesc(DTypeCode.FLOAT64)).reshape(sh22)
    msg = ""
    try:
        _ = rng.permuted(x, out=empty(sh23, DTypeDesc(DTypeCode.FLOAT64)))
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: out must have the same shape as x")

    msg = ""
    try:
        _ = rng.permuted(x, out=out_f32)
    except e:
        msg = String(e)
    _assert_err(
        msg,
        (
            "TypeError: Cannot cast array data from dtype('float64') to"
            " dtype('float32') according to the rule 'safe'"
        ),
    )


def test_distribution_domain_errors() raises:
    """Verify exact domain/bounds error messages for all distributions and integers.
    """
    var rng = default_rng(42)
    var nan_v = Float64(0.0) / Float64(0.0)
    var inf_v = Float64(1.0) / Float64(0.0)
    var msg = String("")

    try:
        _ = rng.uniform(5.0, 2.0)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: high - low < 0")

    msg = ""
    try:
        _ = rng.uniform(-1e308, 1e308)
    except e:
        msg = String(e)
    _assert_err(msg, "OverflowError: high - low range exceeds valid bounds")

    msg = ""
    try:
        _ = rng.normal(0.0, -1.0)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: scale < 0")

    msg = ""
    try:
        _ = rng.exponential(-0.5)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: scale < 0")

    msg = ""
    try:
        _ = rng.standard_gamma(-1.0)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: shape < 0")

    msg = ""
    try:
        _ = rng.gamma(-1.0, -2.0)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: shape < 0")

    msg = ""
    try:
        _ = rng.gamma(1.0, -2.0)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: scale < 0")

    msg = ""
    try:
        _ = rng.beta(0.0, 1.0)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: a <= 0")

    msg = ""
    try:
        _ = rng.beta(1.0, 0.0)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: b <= 0")

    msg = ""
    try:
        _ = rng.chisquare(0.0)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: df <= 0")

    msg = ""
    try:
        _ = rng.binomial(-1, 0.5)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: n < 0")

    msg = ""
    try:
        _ = rng.binomial(10, 1.5)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: p < 0, p > 1 or p is NaN")

    msg = ""
    try:
        var nf: List[Float64] = [1.0, 2.0]
        _ = rng.binomial(_arr_f64(nf), 0.5)
    except e:
        msg = String(e)
    _assert_err(
        msg,
        (
            "TypeError: Cannot cast array data from dtype('float64') to"
            " dtype('int64') according to the rule 'safe'"
        ),
    )

    msg = ""
    try:
        _ = rng.poisson(-1.0)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: lam < 0 or lam is NaN")

    msg = ""
    try:
        _ = rng.poisson(nan_v)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: lam < 0 or lam is NaN")

    msg = ""
    try:
        _ = rng.poisson(inf_v)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: lam value too large")

    # integers bounds errors
    msg = ""
    try:
        _ = rng.integers(0)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: high <= 0")

    msg = ""
    try:
        _ = rng.integers(-1, endpoint=True)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: high < 0")

    msg = ""
    try:
        _ = rng.integers(5, 5)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: low >= high")

    msg = ""
    try:
        _ = rng.integers(6, 5, endpoint=True)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: low > high")

    msg = ""
    try:
        _ = rng.integers(-129, 0, dtype=DTypeDesc(DTypeCode.INT8))
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: low is out of bounds for int8")

    msg = ""
    try:
        _ = rng.integers(0, 129, dtype=DTypeDesc(DTypeCode.INT8))
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: high is out of bounds for int8")

    msg = ""
    try:
        _ = rng.bytes(-1)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: negative dimensions are not allowed")


def test_resampling_and_choice_errors() raises:
    """Verify exact choice, shuffle, permutation, and permuted error strings."""
    var rng = default_rng(42)
    var nan_v = Float64(0.0) / Float64(0.0)
    var msg = String("")

    try:
        _ = rng.choice(0, size=1)
    except e:
        msg = String(e)
    _assert_err(
        msg,
        "ValueError: a must be a positive integer unless no samples are taken",
    )

    msg = ""
    try:
        var sh0: List[Int] = [0]
        _ = rng.choice(empty(sh0, DTypeDesc(DTypeCode.INT64)), size=1)
    except e:
        msg = String(e)
    _assert_err(
        msg, "ValueError: a cannot be empty unless no samples are taken"
    )

    msg = ""
    try:
        var sh22: List[Int] = [2, 2]
        _ = rng.choice(
            4, p=arange(0, 4, 1, DTypeDesc(DTypeCode.FLOAT64)).reshape(sh22)
        )
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: p must be 1-dimensional")

    msg = ""
    try:
        var p3: List[Float64] = [0.2, 0.3, 0.5]
        _ = rng.choice(4, p=_arr_f64(p3))
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: a and p must have same size")

    msg = ""
    try:
        var p_nan: List[Float64] = [nan_v, -1.0]
        _ = rng.choice(2, p=_arr_f64(p_nan))
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: Probabilities contain NaN")

    msg = ""
    try:
        var p_neg: List[Float64] = [-0.5, 1.5]
        _ = rng.choice(2, p=_arr_f64(p_neg))
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: Probabilities are not non-negative")

    msg = ""
    try:
        var p_bad: List[Float64] = [0.2, 0.3]
        _ = rng.choice(2, p=_arr_f64(p_bad))
    except e:
        msg = String(e)
    _assert_err(
        msg,
        (
            "ValueError: Probabilities do not sum to 1. See Notes section of"
            " docstring for more information."
        ),
    )

    msg = ""
    try:
        _ = rng.choice(3, size=4, replace=False)
    except e:
        msg = String(e)
    _assert_err(
        msg,
        (
            "ValueError: Cannot take a larger sample than population when"
            " replace is False"
        ),
    )

    msg = ""
    try:
        var p_z: List[Float64] = [0.0, 0.0, 1.0]
        _ = rng.choice(3, size=2, replace=False, p=_arr_f64(p_z))
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: Fewer non-zero entries in p than size")

    msg = ""
    try:
        _ = rng.choice(arange(0, 4, 1, DTypeDesc(DTypeCode.INT64)), axis=2)
    except e:
        msg = String(e)
    _assert_err(msg, "IndexError: tuple index out of range")

    msg = ""
    try:
        rng.shuffle(NDArray(5))
    except e:
        msg = String(e)
    _assert_err(msg, "TypeError: len() of unsized object")

    msg = ""
    try:
        var ro = arange(0, 4, 1, DTypeDesc(DTypeCode.INT64))
        ro.setflags(writeable=False)
        rng.shuffle(ro)
    except e:
        msg = String(e)
    _assert_err(msg, "ValueError: array is read-only")

    msg = ""
    try:
        rng.shuffle(arange(0, 4, 1, DTypeDesc(DTypeCode.INT64)), axis=2)
    except e:
        msg = String(e)
    _assert_err(
        msg, "AxisError: axis 2 is out of bounds for array of dimension 1"
    )

    msg = ""
    try:
        _ = rng.permuted(NDArray(5))
    except e:
        msg = String(e)
    _assert_err(msg, "TypeError: len() of unsized object")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
