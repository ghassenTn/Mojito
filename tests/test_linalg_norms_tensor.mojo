"""LA-1 / LA-2 norms, tensor helpers, and BLAS-3 boundary unit suite."""

from std.collections import List
from std.math import abs, sqrt
from std.testing import TestSuite, assert_equal, assert_true

import mojito as mj
from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.linalg import (
    cond,
    cross,
    diagonal,
    matmul,
    matrix_norm,
    matrix_transpose,
    norm,
    outer,
    svdvals,
    tensordot,
    trace,
    vector_norm,
)
from mojito.random import default_rng


comptime F64 = DTypeDesc(DTypeCode.FLOAT64)
comptime F32 = DTypeDesc(DTypeCode.FLOAT32)
comptime F16 = DTypeDesc(DTypeCode.FLOAT16)


def _arr_f64(imm vals: List[Float64]) raises -> NDArray:
    var out = empty([len(vals)], F64)
    var p = out.data_ptr().unsafe_offset(out.offset()).unsafe_bitcast[Float64]()
    for i in range(len(vals)):
        p.unsafe_store(i, vals[i])
    _ = out.size()
    return out^


def test_norms_vectors_and_matrices() raises:
    """Verify ``norm``, ``vector_norm``, ``matrix_norm`` across orders, axes, and dtypes.
    """
    var vals: List[Float64] = [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    var v = _arr_f64(vals)
    var m = v.reshape([3, 3])

    assert_true(abs(norm(v).item_as[DType.float64]() - sqrt(60.0)) < 1e-12)
    assert_true(abs(norm(m).item_as[DType.float64]() - sqrt(60.0)) < 1e-12)
    assert_true(
        abs(norm(m, "fro").item_as[DType.float64]() - sqrt(60.0)) < 1e-12
    )
    assert_true(abs(norm(v, 1).item_as[DType.float64]() - 20.0) < 1e-12)
    assert_true(abs(norm(v, 0).item_as[DType.float64]() - 8.0) < 1e-12)
    var inf_v = Float64(1.0) / Float64(0.0)
    assert_true(abs(norm(v, inf_v).item_as[DType.float64]() - 4.0) < 1e-12)
    assert_true(abs(norm(v, -inf_v).item_as[DType.float64]() - 0.0) < 1e-12)
    assert_true(abs(norm(m, 1).item_as[DType.float64]() - 7.0) < 1e-12)
    assert_true(abs(norm(m, -1).item_as[DType.float64]() - 6.0) < 1e-12)
    assert_true(abs(norm(m, inf_v).item_as[DType.float64]() - 9.0) < 1e-12)
    assert_true(abs(norm(m, -inf_v).item_as[DType.float64]() - 2.0) < 1e-12)

    var hvals: List[Float64] = [3e200, 4e200]
    var huge = _arr_f64(hvals)
    assert_true(
        abs(norm(huge).item_as[DType.float64]() - 5e200) / 5e200 < 1e-12
    )
    var tvals: List[Float64] = [3e-200, 4e-200]
    var tiny = _arr_f64(tvals)
    assert_true(
        abs(norm(tiny).item_as[DType.float64]() - 5e-200) / 5e-200 < 1e-12
    )

    var v16_src: List[Float64] = [3.0, 4.0]
    var v16 = _arr_f64(v16_src).astype(F16)
    var n16 = norm(v16)
    assert_equal(n16.dtype().name(), "float16")
    assert_true(abs(Float64(n16.item_as[DType.float16]()) - 5.0) < 1e-2)

    var x0 = _arr_f64([-3.0]).reshape([])
    assert_true(abs(vector_norm(x0).item_as[DType.float64]() - 3.0) < 1e-12)
    var x3 = mj.ones([2, 3, 4])
    var vn = vector_norm(x3, axis=[0, 2])
    assert_equal(vn.ndim(), 1)
    assert_equal(vn.shape(0), 3)
    assert_true(abs(vn.item_as[DType.float64](0) - sqrt(8.0)) < 1e-12)
    var mn = matrix_norm(x3, keepdims=True)
    assert_equal(mn.shape(0), 2)
    assert_equal(mn.shape(1), 1)
    assert_equal(mn.shape(2), 1)
    assert_true(abs(mn.item_as[DType.float64](0, 0, 0) - sqrt(12.0)) < 1e-12)


def test_tensor_helpers_and_trace_split() raises:
    """Verify ``outer``, ``matrix_transpose``, ``diagonal``, ``trace`` split, ``cross``, ``tensordot``.
    """
    var a1_vals: List[Float64] = [1.0, 2.0, 3.0]
    var b1_vals: List[Float64] = [4.0, 5.0]
    var a1 = _arr_f64(a1_vals)
    var b1 = _arr_f64(b1_vals)
    var out_prod = outer(a1, b1)
    assert_equal(out_prod.shape(0), 3)
    assert_equal(out_prod.shape(1), 2)
    assert_true(abs(out_prod.item_as[DType.float64](2, 1) - 15.0) < 1e-15)

    var x3 = mj.arange(24).reshape([2, 3, 4])
    var xt = matrix_transpose(x3)
    assert_equal(xt.shape(0), 2)
    assert_equal(xt.shape(1), 4)
    assert_equal(xt.shape(2), 3)
    assert_true(not xt.flags_owndata())

    var t_core = mj.trace(x3)
    assert_equal(t_core.ndim(), 1)
    assert_equal(t_core.shape(0), 4)
    var t_la = trace(x3)
    assert_equal(t_la.ndim(), 1)
    assert_equal(t_la.shape(0), 2)
    assert_equal(t_la.item_as[DType.int64](0), 0 + 5 + 10)

    var d_la = diagonal(x3)
    assert_equal(d_la.shape(0), 2)
    assert_equal(d_la.shape(1), 3)
    assert_equal(d_la.item_as[DType.int64](0, 2), 10)

    var c1_vals: List[Float64] = [1.0, 2.0, 3.0]
    var c2_vals: List[Float64] = [4.0, 5.0, 6.0]
    var cr = cross(_arr_f64(c1_vals), _arr_f64(c2_vals))
    assert_true(abs(cr.item_as[DType.float64](0) - (-3.0)) < 1e-15)
    assert_true(abs(cr.item_as[DType.float64](1) - 6.0) < 1e-15)
    assert_true(abs(cr.item_as[DType.float64](2) - (-3.0)) < 1e-15)

    var td = tensordot(mj.eye(3), mj.eye(3), axes=2)
    assert_equal(td.ndim(), 0)
    assert_true(abs(td.item_as[DType.float64]() - 3.0) < 1e-15)


def _sh2(a: Int, b: Int) -> List[Int]:
    return [a, b]


def test_blas3_tile_boundaries() raises:
    """Stress-test BLIS AVX2 GEMM across odd tile remainders (16..129)."""
    var rng = default_rng(606)
    var ms: List[Int] = [16, 17, 31, 63, 95, 129]
    var ns: List[Int] = [16, 19, 33, 65, 97, 73]
    var ks: List[Int] = [16, 23, 29, 64, 96, 101]
    for idx in range(len(ms)):
        var m = ms[idx]
        var n = ns[idx]
        var k = ks[idx]
        var a = rng.standard_normal(_sh2(m, k))
        var b = rng.standard_normal(_sh2(k, n))
        var c = matmul(a, b)
        var ap = (
            a.data_ptr().unsafe_offset(a.offset()).unsafe_bitcast[Float64]()
        )
        var bp = (
            b.data_ptr().unsafe_offset(b.offset()).unsafe_bitcast[Float64]()
        )
        var cp = (
            c.data_ptr().unsafe_offset(c.offset()).unsafe_bitcast[Float64]()
        )
        for ri in [0, m - 1]:
            for cj in [0, n - 1]:
                var ref_v: Float64 = 0.0
                for p in range(k):
                    ref_v += ap.unsafe_load(ri * k + p) * bp.unsafe_load(
                        p * n + cj
                    )
                assert_true(
                    abs(cp.unsafe_load(ri * n + cj) - ref_v) < 1e-11,
                    String("GEMM mismatch at ", m, "x", n, "x", k),
                )
        _ = a.size()
        _ = b.size()
        _ = c.size()

        var a32 = a.astype(F32)
        var b32 = b.astype(F32)
        var c32 = matmul(a32, b32)
        assert_equal(c32.dtype().name(), "float32")
        assert_true(
            abs(
                Float64(c32.item_as[DType.float32](m - 1, n - 1))
                - c.item_as[DType.float64](m - 1, n - 1)
            )
            < 1e-3
        )


def test_svd_matrix_norms_and_cond() raises:
    """Verify SVD-backed matrix norms (``ord=2, -2, 'nuc'``) and ``cond``."""
    var m = _arr_f64([3.0, 0.0, 0.0, 4.0, 0.0, 0.0]).reshape([3, 2])
    assert_true(abs(norm(m, 2).item_as[DType.float64]() - 4.0) < 1e-12)
    assert_true(abs(norm(m, -2).item_as[DType.float64]() - 3.0) < 1e-12)
    assert_true(abs(norm(m, "nuc").item_as[DType.float64]() - 7.0) < 1e-12)
    assert_true(
        abs(matrix_norm(m, ord=2).item_as[DType.float64]() - 4.0) < 1e-12
    )
    assert_true(
        abs(matrix_norm(m, ord=-2).item_as[DType.float64]() - 3.0) < 1e-12
    )
    assert_true(
        abs(matrix_norm(m, ord="nuc").item_as[DType.float64]() - 7.0) < 1e-12
    )
    assert_true(abs(cond(m).item_as[DType.float64]() - (4.0 / 3.0)) < 1e-12)
    assert_true(abs(cond(m, -2).item_as[DType.float64]() - 0.75) < 1e-12)

    # Empty SVD matrix norms: ord=2 and ord="nuc" return 0.0
    var e03 = empty([0, 3], F64)
    assert_true(abs(norm(e03, 2).item_as[DType.float64]()) == 0.0)
    assert_true(abs(norm(e03, "nuc").item_as[DType.float64]()) == 0.0)

    # Batched 3D matrix norm with keepdims=True
    var rng = default_rng(707)
    var sh3: List[Int] = [2, 4, 3]
    var b = rng.standard_normal(sh3^)
    var sv = svdvals(b)
    var n2 = matrix_norm(b, ord=2, keepdims=True)
    assert_equal(n2.shape(0), 2)
    assert_equal(n2.shape(1), 1)
    assert_equal(n2.shape(2), 1)
    assert_true(
        abs(
            n2.item_as[DType.float64](0, 0, 0) - sv.item_as[DType.float64](0, 0)
        )
        < 1e-12
    )
    assert_true(
        abs(
            n2.item_as[DType.float64](1, 0, 0) - sv.item_as[DType.float64](1, 0)
        )
        < 1e-12
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
