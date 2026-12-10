"""LA-2 exhaustive verification of verbatim NumPy 2.5.5 error strings (§3.3)."""

from std.collections import List
from std.testing import TestSuite, assert_equal, assert_true

import mojito as mj
from mojito.array import NDArray, empty, zeros
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.linalg import (
    cholesky,
    cond,
    cross,
    det,
    eig,
    eigh,
    eigvals,
    eigvalsh,
    inv,
    lstsq,
    matrix_norm,
    matrix_power,
    matrix_rank,
    matrix_transpose,
    multi_dot,
    norm,
    outer,
    pinv,
    qr,
    qr_r,
    qr_raw,
    slogdet,
    solve,
    svd,
    svdvals,
    tensordot,
    tensorinv,
    tensorsolve,
)


comptime F64 = DTypeDesc(DTypeCode.FLOAT64)
comptime F16 = DTypeDesc(DTypeCode.FLOAT16)
comptime I32 = DTypeDesc(DTypeCode.INT32)


def _arr_f64(imm vals: List[Float64]) raises -> NDArray:
    var out = empty([len(vals)], F64)
    var p = out.data_ptr().unsafe_offset(out.offset()).unsafe_bitcast[Float64]()
    for i in range(len(vals)):
        p.unsafe_store(i, vals[i])
    _ = out.size()
    return out^


def test_float16_unsupported_across_lapack() raises:
    """Verify exact ``TypeError`` across all LAPACK-backed routines on ``float16``.
    """
    var expected = "TypeError: array type float16 is unsupported in linalg"
    var a = mj.eye(2).astype(F16)
    var b = mj.ones([2]).astype(F16)

    var got = String("")
    try:
        _ = solve(a, b)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = inv(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = det(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = slogdet(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = cholesky(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = qr(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = qr_r(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = qr_raw(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = svd(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = svdvals(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = eigh(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = eigvalsh(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = eig(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = eigvals(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = pinv(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = lstsq(a, b)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = cond(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = matrix_rank(a)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = norm(a, 2)
    except e:
        got = String(e)
    assert_equal(got, expected)

    got = ""
    try:
        _ = matrix_power(a, -1)
    except e:
        got = String(e)
    assert_equal(got, expected)


def test_linalg_error_strings() raises:
    """Verify every exact ``LinAlgError:`` string from Blueprint §3.3."""
    var got = String("")

    # < 2-D
    try:
        _ = inv(mj.ones([3]))
    except e:
        got = String(e)
    assert_equal(
        got,
        (
            "LinAlgError: 1-dimensional array given. Array must be at least"
            " two-dimensional"
        ),
    )

    # != 2-D in lstsq
    got = ""
    try:
        _ = lstsq(mj.ones([2, 2, 2]), mj.ones([2, 2]))
    except e:
        got = String(e)
    assert_equal(
        got,
        "LinAlgError: 3-dimensional array given. Array must be two-dimensional",
    )

    # Non-square
    got = ""
    try:
        _ = det(mj.ones([2, 3]))
    except e:
        got = String(e)
    assert_equal(
        got, "LinAlgError: Last 2 dimensions of the array must be square"
    )

    # Singular matrix
    got = ""
    try:
        _ = solve(zeros([2, 2], F64), mj.ones([2]))
    except e:
        got = String(e)
    assert_equal(got, "LinAlgError: Singular matrix")

    got = ""
    try:
        _ = inv(zeros([2, 2], F64))
    except e:
        got = String(e)
    assert_equal(got, "LinAlgError: Singular matrix")

    # Non-positive-definite
    got = ""
    try:
        _ = cholesky(_arr_f64([-1.0, 0.0, 0.0, 1.0]).reshape([2, 2]))
    except e:
        got = String(e)
    assert_equal(got, "LinAlgError: Matrix is not positive definite")

    # Non-finite in eig / svd / lstsq
    var nan_v = Float64(0.0) / Float64(0.0)
    var inf_v = Float64(1.0) / Float64(0.0)
    var m_nan = _arr_f64([1.0, nan_v, 0.0, 1.0]).reshape([2, 2])
    var m_inf = _arr_f64([1.0, inf_v, 0.0, 1.0]).reshape([2, 2])

    got = ""
    try:
        _ = eig(m_nan)
    except e:
        got = String(e)
    assert_equal(got, "LinAlgError: Array must not contain infs or NaNs")

    got = ""
    try:
        _ = eigvals(m_inf)
    except e:
        got = String(e)
    assert_equal(got, "LinAlgError: Array must not contain infs or NaNs")

    got = ""
    try:
        _ = svd(m_nan)
    except e:
        got = String(e)
    assert_equal(got, "LinAlgError: SVD did not converge")

    got = ""
    try:
        _ = svdvals(m_inf)
    except e:
        got = String(e)
    assert_equal(got, "LinAlgError: SVD did not converge")

    got = ""
    try:
        _ = lstsq(m_nan, mj.ones([2]))
    except e:
        got = String(e)
    assert_equal(
        got, "LinAlgError: SVD did not converge in Linear Least Squares"
    )

    # lstsq incompatible dimensions
    got = ""
    try:
        _ = lstsq(mj.ones([3, 2]), mj.ones([2]))
    except e:
        got = String(e)
    assert_equal(got, "LinAlgError: Incompatible dimensions")

    # cond empty
    got = ""
    try:
        _ = cond(empty([0, 3], F64))
    except e:
        got = String(e)
    assert_equal(got, "LinAlgError: cond is not defined on empty arrays")

    # tensorsolve 12-space exact string
    got = ""
    try:
        _ = tensorsolve(mj.ones([2, 3, 2]), mj.ones([2, 2]))
    except e:
        got = String(e)
    assert_equal(
        got,
        (
            "LinAlgError: Input arrays must satisfy the requirement            "
            " prod(a.shape[b.ndim:]) == prod(a.shape[:b.ndim])"
        ),
    )


def test_value_and_axis_error_strings() raises:
    """Verify every exact ``ValueError:`` and ``AxisError:`` string from Blueprint §3.3.
    """
    var got = String("")

    # solve mismatches
    try:
        _ = solve(mj.eye(3), mj.ones([2]))
    except e:
        got = String(e)
    assert_equal(
        got,
        (
            "ValueError: solve1: Input operand 1 has a mismatch in its core"
            " dimension 0, with gufunc signature (m,m),(m)->(m) (size 2 is"
            " different from 3)"
        ),
    )

    got = ""
    try:
        _ = solve(mj.eye(3), mj.ones([2, 4]))
    except e:
        got = String(e)
    assert_equal(
        got,
        (
            "ValueError: solve: Input operand 1 has a mismatch in its core"
            " dimension 0, with gufunc signature (m,m),(m,n)->(m,n) (size 2 is"
            " different from 3)"
        ),
    )

    got = ""
    try:
        _ = solve(mj.eye(2), _arr_f64([1.0]).reshape([]))
    except e:
        got = String(e)
    assert_equal(
        got,
        (
            "ValueError: solve: Input operand 1 does not have enough dimensions"
            " (has 0, gufunc core with signature (m,m),(m,n)->(m,n) requires 2)"
        ),
    )

    # qr mode
    got = ""
    try:
        _ = qr(mj.eye(2), mode="bogus")
    except e:
        got = String(e)
    assert_equal(got, "ValueError: Unrecognized mode 'bogus'")

    # eigh UPLO
    got = ""
    try:
        _ = eigh(mj.eye(2), UPLO="X")
    except e:
        got = String(e)
    assert_equal(got, "ValueError: UPLO argument must be 'L' or 'U'")

    # pinv both rcond & rtol + finfo int32
    got = ""
    try:
        _ = pinv(mj.eye(2), rcond=1e-5, rtol=1e-5)
    except e:
        got = String(e)
    assert_equal(got, "ValueError: `rtol` and `rcond` can't be both set.")

    got = ""
    try:
        _ = pinv(mj.eye(2).astype(I32), rtol_auto=True)
    except e:
        got = String(e)
    assert_equal(
        got, "ValueError: data type dtype('int32') not compatible with finfo"
    )

    # matrix_rank both tol & rtol
    got = ""
    try:
        _ = matrix_rank(mj.eye(2), tol=1e-5, rtol=1e-5)
    except e:
        got = String(e)
    assert_equal(got, "ValueError: `tol` and `rtol` can't be both set.")

    # norm errors
    got = ""
    try:
        _ = norm(mj.ones([3]), "fro")
    except e:
        got = String(e)
    assert_equal(got, "ValueError: Invalid norm order 'fro' for vectors")

    got = ""
    try:
        _ = norm(mj.eye(2), 3)
    except e:
        got = String(e)
    assert_equal(got, "ValueError: Invalid norm order for matrices.")

    got = ""
    try:
        _ = norm(mj.eye(2), 1, [0, 0])
    except e:
        got = String(e)
    assert_equal(got, "ValueError: Duplicate axes given.")

    got = ""
    try:
        _ = norm(mj.ones([2, 2, 2]), 2)
    except e:
        got = String(e)
    assert_equal(got, "ValueError: Improper number of dimensions to norm.")

    got = ""
    try:
        _ = norm(empty([0, 3], F64), -2)
    except e:
        got = String(e)
    assert_equal(
        got,
        (
            "ValueError: zero-size array to reduction operation minimum which"
            " has no identity"
        ),
    )

    # matrix_norm on 1-D -> AxisError
    got = ""
    try:
        _ = matrix_norm(mj.ones([3]))
    except e:
        got = String(e)
    assert_equal(
        got, "AxisError: axis -2 is out of bounds for array of dimension 1"
    )

    # multi_dot < 2
    got = ""
    try:
        var one = List[NDArray]()
        one.append(mj.eye(2))
        _ = multi_dot(one)
    except e:
        got = String(e)
    assert_equal(got, "ValueError: Expecting at least two arrays.")

    # tensorinv ind <= 0
    got = ""
    try:
        _ = tensorinv(mj.eye(2), ind=0)
    except e:
        got = String(e)
    assert_equal(got, "ValueError: Invalid ind argument.")

    # outer non-1D
    got = ""
    try:
        _ = outer(mj.eye(2), mj.ones([2]))
    except e:
        got = String(e)
    assert_equal(
        got,
        (
            "ValueError: Input arrays must be one-dimensional, but they are"
            " x1.ndim=2 and x2.ndim=1."
        ),
    )

    # matrix_transpose < 2D
    got = ""
    try:
        _ = matrix_transpose(mj.ones([3]))
    except e:
        got = String(e)
    assert_equal(
        got,
        "ValueError: Input array must be at least 2-dimensional, but it is 1",
    )

    # cross non-3D
    got = ""
    try:
        _ = cross(mj.ones([2]), mj.ones([3]))
    except e:
        got = String(e)
    assert_equal(
        got,
        (
            "ValueError: Both input arrays must be (arrays of) 3-dimensional"
            " vectors, but they are 2 and 3 dimensional instead."
        ),
    )

    # tensordot mismatch
    got = ""
    try:
        _ = tensordot(mj.ones([2, 3]), mj.ones([4, 2]), axes=1)
    except e:
        got = String(e)
    assert_equal(got, "ValueError: shape-mismatch for sum")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
