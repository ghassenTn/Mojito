"""Matrix powers, optimal matrix-chain products, and tensor operations for ``mojito.linalg``.

Implements ``matrix_power``, ``multi_dot`` (Cormen DP + 3-matrix fast path),
``tensorsolve``, ``tensorinv``, ``outer`` (Array-API 1-D), ``matrix_transpose``,
``diagonal`` (Array-API), ``cross`` (Array-API 3-D), and ``tensordot``.
"""

from std.collections import List
from std.complex import ComplexSIMD
from std.memory import Pointer
from std.sys import size_of

from mojito.array import NDArray, zeros
from mojito.dtype import DTypeCode, DTypeDesc, N_DTYPES, STORAGE, result_type
from mojito.indexing import IndexSpec, SliceSpec, normalize_axis
from mojito.iteration import shape_size, try_broadcast_shapes
from mojito.linalg._blas_level3 import dot, matmul
from mojito.linalg._common import (
    INF_F64,
    ScratchBuf,
    advance_odometer,
    assert_2d,
    assert_stacked_square,
    batch_strides,
    cast_work,
    empty_result,
    linalg_error,
    offset_at,
    shape_of,
    value_error,
)
from mojito.linalg._lu import inv, solve
from mojito.scalar import (
    load_complex_scalar,
    load_scalar,
    store_complex_scalar,
    store_scalar,
)
from mojito.shape import (
    atleast_2d,
    diagonal as _shape_diagonal,
    moveaxis,
    ravel,
    reshape,
)
from mojito.ufunc.binary import AddOp, MultiplyOp, SubtractOp, multiply


# ---------------------------------------------------------------------------
# matrix_power
# ---------------------------------------------------------------------------


def _identity_stack(imm shape: List[Int], dtype: DTypeDesc) raises -> NDArray:
    """Create a ``(..., M, M)`` identity stack preserving any of the 14 dtypes.
    """
    var out = zeros(shape, dtype)
    var nd = len(shape)
    var m = shape[nd - 1]
    if out.size() == 0 or m == 0:
        return out^
    var batch_count = out.size() // (m * m)
    var code = dtype.code
    var ptr = out.buffer_ptr()
    var off = out.offset()
    var itemsize = out.itemsize()
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                var one = ComplexSIMD[dt, 1](Scalar[dt](1), Scalar[dt](0))
                for b in range(batch_count):
                    var base = off + b * m * m * itemsize
                    for d in range(m):
                        store_complex_scalar[dt](
                            ptr, base + (d * m + d) * itemsize, one
                        )
            else:
                var one = Scalar[dt](1)
                for b in range(batch_count):
                    var base = off + b * m * m * itemsize
                    for d in range(m):
                        store_scalar[dt](
                            ptr, base + (d * m + d) * itemsize, one
                        )
    _ = out.size()
    return out^


def matrix_power(a: NDArray, n: Int) raises -> NDArray:
    """Raise a square matrix (or stack of square matrices) to integer power ``n``.
    """
    assert_stacked_square(a)
    if n == 0:
        return _identity_stack(shape_of(a), a.dtype())
    var base = a.copy()
    var exp_val = n
    if exp_val < 0:
        base = inv(a)
        exp_val = -exp_val
    if exp_val == 1:
        return base^
    if exp_val == 2:
        return matmul(base, base)
    if exp_val == 3:
        return matmul(matmul(base, base), base)

    var has_z = False
    var has_res = False
    var z = base
    var result = base
    var rem = exp_val
    while rem > 0:
        if not has_z:
            z = base
            has_z = True
        else:
            z = matmul(z, z)
        var bit = rem & 1
        rem >>= 1
        if bit != 0:
            if not has_res:
                result = z
                has_res = True
            else:
                result = matmul(result, z)
    return result^


# ---------------------------------------------------------------------------
# multi_dot (3-matrix fast path + Cormen O(k^3) DP matrix chain order)
# ---------------------------------------------------------------------------


def _multi_dot_three(
    a: NDArray,
    b: NDArray,
    c: NDArray,
    imm out: Optional[NDArray] = None,
) raises -> NDArray:
    """Optimal multiplication order for three 2-D matrices."""
    var a0 = a.shape(0)
    var a1b0 = a.shape(1)
    var b1c0 = c.shape(0)
    var c1 = c.shape(1)
    var cost1 = Float64(a0) * Float64(b1c0) * Float64(a1b0 + c1)
    var cost2 = Float64(a1b0) * Float64(c1) * Float64(a0 + b1c0)
    if cost1 < cost2:
        return dot(dot(a, b), c, out)
    return dot(a, dot(b, c), out)


def _multi_dot_chain_order(imm arrays: List[NDArray]) -> List[Int]:
    """Cormen Chapter 15.2 matrix-chain optimal split table (flat ``n x n``)."""
    var n = len(arrays)
    var p = List[Int](capacity=n + 1)
    for i in range(n):
        p.append(arrays[i].shape(0))
    p.append(arrays[n - 1].shape(1))
    var m = List[Float64](length=n * n, fill=0.0)
    var s = List[Int](length=n * n, fill=0)
    for length in range(1, n):
        for i in range(n - length):
            var j = i + length
            m[i * n + j] = INF_F64
            for k in range(i, j):
                var q = (
                    m[i * n + k]
                    + m[(k + 1) * n + j]
                    + Float64(p[i]) * Float64(p[k + 1]) * Float64(p[j + 1])
                )
                if q < m[i * n + j]:
                    m[i * n + j] = q
                    s[i * n + j] = k
    return s^


def _multi_dot_eval(
    imm arrays: List[NDArray],
    imm order: List[Int],
    n: Int,
    i: Int,
    j: Int,
    imm out: Optional[NDArray] = None,
) raises -> NDArray:
    """Recursively evaluate parenthesized chain product ``A[i..j]``."""
    if i == j:
        return arrays[i]
    var split = order[i * n + j]
    var left = _multi_dot_eval(arrays, order, n, i, split, None)
    var right = _multi_dot_eval(arrays, order, n, split + 1, j, None)
    return dot(left, right, out)


def multi_dot(
    imm arrays: List[NDArray], *, imm out: Optional[NDArray] = None
) raises -> NDArray:
    """Compute the dot product of two or more arrays using optimal parenthesization.
    """
    var n = len(arrays)
    if n < 2:
        raise value_error("Expecting at least two arrays.")
    if n == 2:
        return dot(arrays[0], arrays[1], out)

    var work = List[NDArray](capacity=n)
    for i in range(n):
        work.append(arrays[i])
    var ndim_first = work[0].ndim()
    var ndim_last = work[n - 1].ndim()
    if ndim_first == 1:
        work[0] = atleast_2d(work[0])
    if ndim_last == 1:
        work[n - 1] = atleast_2d(work[n - 1]).transpose()
    for i in range(n):
        assert_2d(work[i])

    var result: NDArray
    if n == 3:
        result = _multi_dot_three(work[0], work[1], work[2], out)
    else:
        var order = _multi_dot_chain_order(work)
        result = _multi_dot_eval(work, order, n, 0, n - 1, out)

    if ndim_first == 1 and ndim_last == 1:
        var specs = List[IndexSpec]()
        specs.append(IndexSpec(0))
        specs.append(IndexSpec(0))
        return result.get_view(specs)
    if ndim_first == 1 or ndim_last == 1:
        return ravel(result)
    return result^


# ---------------------------------------------------------------------------
# tensorsolve & tensorinv
# ---------------------------------------------------------------------------


def tensorsolve(
    a: NDArray, b: NDArray, axes: Optional[List[Int]] = None
) raises -> NDArray:
    """Solve the tensor equation ``a x = b`` for ``x`` (NumPy 2.5.5 semantics).
    """
    var a_work = a
    var an = a_work.ndim()
    if axes:
        var ax_list = axes.value().copy()
        var allaxes = List[Int](capacity=an)
        for i in range(an):
            allaxes.append(i)
        for idx in range(len(ax_list)):
            var k = ax_list[idx]
            if k < 0:
                k += an
            var pos = -1
            for j in range(len(allaxes)):
                if allaxes[j] == k:
                    pos = j
                    break
            if pos < 0:
                raise value_error("list.remove(x): x not in list")
            var next_axes = List[Int](capacity=an)
            for j in range(len(allaxes)):
                if j != pos:
                    next_axes.append(allaxes[j])
            next_axes.append(k)
            allaxes = next_axes^
        a_work = a_work.transpose(allaxes)

    var bn = b.ndim()
    var oldshape = List[Int]()
    var prod_val = 1
    if an >= bn:
        for i in range(bn, an):
            var d = a_work.shape(i)
            oldshape.append(d)
            prod_val *= d
    else:
        for i in range(an):
            var d = a_work.shape(i)
            oldshape.append(d)
            prod_val *= d

    if a_work.size() != prod_val * prod_val:
        raise linalg_error(
            "Input arrays must satisfy the requirement             "
            "prod(a.shape[b.ndim:]) == prod(a.shape[:b.ndim])"
        )

    var a_mat_shape = List[Int]()
    a_mat_shape.append(prod_val)
    a_mat_shape.append(prod_val)
    var a_mat = reshape(a_work.copy(), a_mat_shape)
    var b_vec = ravel(b)
    var res = solve(a_mat, b_vec)
    return reshape(res, oldshape)


def tensorinv(a: NDArray, ind: Int = 2) raises -> NDArray:
    """Compute the inverse of an N-dimensional array relative to ``tensordot``.
    """
    if ind <= 0:
        raise value_error("Invalid ind argument.")
    var oldshape = shape_of(a)
    var nd = len(oldshape)
    var invshape = List[Int](capacity=nd)
    var prod_val = 1
    var split = ind if ind < nd else nd
    for i in range(split, nd):
        invshape.append(oldshape[i])
        prod_val *= oldshape[i]
    for i in range(split):
        invshape.append(oldshape[i])
    var mat_shape = List[Int]()
    mat_shape.append(prod_val)
    mat_shape.append(-1)
    var a_mat = reshape(a.copy(), mat_shape)
    var ia = inv(a_mat)
    return reshape(ia, invshape)


# ---------------------------------------------------------------------------
# Array-API helpers: outer, matrix_transpose, diagonal, cross, tensordot
# ---------------------------------------------------------------------------


def outer(x1: NDArray, x2: NDArray) raises -> NDArray:
    """Compute the outer product of two 1-D vectors (Array-API ``numpy.linalg.outer``).
    """
    if x1.ndim() != 1 or x2.ndim() != 1:
        raise value_error(
            String(
                "Input arrays must be one-dimensional, but they are x1.ndim=",
                x1.ndim(),
                " and x2.ndim=",
                x2.ndim(),
                ".",
            )
        )
    var s1 = List[Int]()
    s1.append(x1.shape(0))
    s1.append(1)
    var s2 = List[Int]()
    s2.append(1)
    s2.append(x2.shape(0))
    return multiply(reshape(x1, s1), reshape(x2, s2))


def matrix_transpose(x: NDArray) raises -> NDArray:
    """Transpose a matrix or stack of matrices (swaps last two axes; zero-copy view).
    """
    if x.ndim() < 2:
        raise value_error(
            String(
                "Input array must be at least 2-dimensional, but it is ",
                x.ndim(),
            )
        )
    return x.swapaxes(-1, -2)


def diagonal(x: NDArray, *, offset: Int = 0) raises -> NDArray:
    """Return diagonals along the last two axes (Array-API ``numpy.linalg.diagonal``).
    """
    return _shape_diagonal(x, offset, -2, -1)


def _cross_real[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_bstrides: List[Int],
    imm b_bstrides: List[Int],
    a_s: Int,
    b_s: Int,
):
    """Batched real 3-vector cross product."""
    comptime itemsize = Int(size_of[dt]())
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var ap = a.buffer_ptr()
    var bp = b.buffer_ptr()
    var op = out.buffer_ptr()
    for cell in range(batch_count):
        var aoff = a.offset() + offset_at(index, a_bstrides, batch_ndim)
        var boff = b.offset() + offset_at(index, b_bstrides, batch_ndim)
        var ooff = out.offset() + cell * 3 * itemsize
        var a0 = load_scalar[dt](ap, aoff)
        var a1 = load_scalar[dt](ap, aoff + a_s)
        var a2 = load_scalar[dt](ap, aoff + 2 * a_s)
        var b0 = load_scalar[dt](bp, boff)
        var b1 = load_scalar[dt](bp, boff + b_s)
        var b2 = load_scalar[dt](bp, boff + 2 * b_s)
        var c0 = SubtractOp.apply[dt](
            MultiplyOp.apply[dt](a1, b2), MultiplyOp.apply[dt](a2, b1)
        )
        var c1 = SubtractOp.apply[dt](
            MultiplyOp.apply[dt](a2, b0), MultiplyOp.apply[dt](a0, b2)
        )
        var c2 = SubtractOp.apply[dt](
            MultiplyOp.apply[dt](a0, b1), MultiplyOp.apply[dt](a1, b0)
        )
        store_scalar[dt](op, ooff, c0)
        store_scalar[dt](op, ooff + itemsize, c1)
        store_scalar[dt](op, ooff + 2 * itemsize, c2)
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = a.size()
    _ = b.size()
    _ = out.size()


def _cross_complex[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_bstrides: List[Int],
    imm b_bstrides: List[Int],
    a_s: Int,
    b_s: Int,
):
    """Batched complex 3-vector cross product."""
    var itemsize = a.itemsize()
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var ap = a.buffer_ptr()
    var bp = b.buffer_ptr()
    var op = out.buffer_ptr()
    for cell in range(batch_count):
        var aoff = a.offset() + offset_at(index, a_bstrides, batch_ndim)
        var boff = b.offset() + offset_at(index, b_bstrides, batch_ndim)
        var ooff = out.offset() + cell * 3 * itemsize
        var a0 = load_complex_scalar[dt](ap, aoff)
        var a1 = load_complex_scalar[dt](ap, aoff + a_s)
        var a2 = load_complex_scalar[dt](ap, aoff + 2 * a_s)
        var b0 = load_complex_scalar[dt](bp, boff)
        var b1 = load_complex_scalar[dt](bp, boff + b_s)
        var b2 = load_complex_scalar[dt](bp, boff + 2 * b_s)
        var c0 = SubtractOp.apply_complex[dt](
            MultiplyOp.apply_complex[dt](a1, b2),
            MultiplyOp.apply_complex[dt](a2, b1),
        )
        var c1 = SubtractOp.apply_complex[dt](
            MultiplyOp.apply_complex[dt](a2, b0),
            MultiplyOp.apply_complex[dt](a0, b2),
        )
        var c2 = SubtractOp.apply_complex[dt](
            MultiplyOp.apply_complex[dt](a0, b1),
            MultiplyOp.apply_complex[dt](a1, b0),
        )
        store_complex_scalar[dt](op, ooff, c0)
        store_complex_scalar[dt](op, ooff + itemsize, c1)
        store_complex_scalar[dt](op, ooff + 2 * itemsize, c2)
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = a.size()
    _ = b.size()
    _ = out.size()


def cross(x1: NDArray, x2: NDArray, *, axis: Int = -1) raises -> NDArray:
    """Compute the cross product of 3-element vectors (Array-API ``numpy.linalg.cross``).
    """
    var ax1 = normalize_axis(axis, x1.ndim())
    var ax2 = normalize_axis(axis, x2.ndim())
    var d1 = x1.shape(ax1)
    var d2 = x2.shape(ax2)
    if d1 != 3 or d2 != 3:
        raise value_error(
            String(
                (
                    "Both input arrays must be (arrays of) 3-dimensional"
                    " vectors, but they are "
                ),
                d1,
                " and ",
                d2,
                " dimensional instead.",
            )
        )
    var a_m = moveaxis(x1, ax1, -1)
    var b_m = moveaxis(x2, ax2, -1)
    var a_outer = List[Int]()
    var b_outer = List[Int]()
    for i in range(a_m.ndim() - 1):
        a_outer.append(a_m.shape(i))
    for i in range(b_m.ndim() - 1):
        b_outer.append(b_m.shape(i))
    var bcast = try_broadcast_shapes(a_outer, b_outer)
    if not bcast:
        raise value_error("operands could not be broadcast together")
    var batch = bcast.value().copy()
    var code = result_type(x1.dtype().code, x2.dtype().code)
    var a_work = cast_work(a_m, code)
    var b_work = cast_work(b_m, code)
    var out_shape = batch.copy()
    out_shape.append(3)
    var out = empty_result(out_shape, code)
    var a_ostrides = List[Int]()
    var b_ostrides = List[Int]()
    for i in range(a_work.ndim() - 1):
        a_ostrides.append(a_work.stride(i))
    for i in range(b_work.ndim() - 1):
        b_ostrides.append(b_work.stride(i))
    var a_bs = batch_strides(a_outer, a_ostrides, batch)
    var b_bs = batch_strides(b_outer, b_ostrides, batch)
    var a_s = a_work.stride(a_work.ndim() - 1)
    var b_s = b_work.stride(b_work.ndim() - 1)
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _cross_complex[dt](
                    a_work, b_work, out, batch, a_bs, b_bs, a_s, b_s
                )
            else:
                _cross_real[dt](
                    a_work, b_work, out, batch, a_bs, b_bs, a_s, b_s
                )
    var out_axis = normalize_axis(axis, out.ndim())
    if out_axis != out.ndim() - 1:
        return moveaxis(out, -1, out_axis).copy()
    return out^


def tensordot(
    x1: NDArray,
    x2: NDArray,
    *,
    imm axes_a: List[Int],
    imm axes_b: List[Int],
) raises -> NDArray:
    """Compute tensor dot product over explicit axis sequences ``axes_a`` and ``axes_b``.
    """
    var na = len(axes_a)
    var nb = len(axes_b)
    if na != nb:
        raise value_error("shape-mismatch for sum")
    var nda = x1.ndim()
    var ndb = x2.ndim()
    var norm_a = List[Int](capacity=na)
    var norm_b = List[Int](capacity=nb)
    for i in range(na):
        var ax1 = normalize_axis(axes_a[i], nda)
        var ax2 = normalize_axis(axes_b[i], ndb)
        if x1.shape(ax1) != x2.shape(ax2):
            raise value_error("shape-mismatch for sum")
        norm_a.append(ax1)
        norm_b.append(ax2)

    var notin_a = List[Int]()
    var notin_b = List[Int]()
    var n1 = 1
    var n2 = 1
    var k_prod = 1
    var out_shape = List[Int]()
    for i in range(nda):
        var found = False
        for j in range(na):
            if norm_a[j] == i:
                found = True
                break
        if not found:
            notin_a.append(i)
            n1 *= x1.shape(i)
            out_shape.append(x1.shape(i))
    for i in range(ndb):
        var found = False
        for j in range(nb):
            if norm_b[j] == i:
                found = True
                break
        if not found:
            notin_b.append(i)
            n2 *= x2.shape(i)
            out_shape.append(x2.shape(i))
    for i in range(na):
        k_prod *= x1.shape(norm_a[i])

    var perm_a = notin_a.copy()
    for i in range(na):
        perm_a.append(norm_a[i])
    var perm_b = norm_b.copy()
    for i in range(len(notin_b)):
        perm_b.append(notin_b[i])

    var s_a = List[Int]()
    s_a.append(n1)
    s_a.append(k_prod)
    var s_b = List[Int]()
    s_b.append(k_prod)
    s_b.append(n2)

    var a_t = x1.transpose(perm_a) if nda > 0 else x1
    var b_t = x2.transpose(perm_b) if ndb > 0 else x2
    var a2 = reshape(a_t.copy(), s_a)
    var b2 = reshape(b_t.copy(), s_b)
    var res = dot(a2, b2)
    return reshape(res, out_shape)


def tensordot(x1: NDArray, x2: NDArray, *, axes: Int = 2) raises -> NDArray:
    """Compute tensor dot product summing over last ``axes`` of ``x1`` and first ``axes`` of ``x2``.
    """
    var axes_a = List[Int]()
    var axes_b = List[Int]()
    if axes > 0:
        var nda = x1.ndim()
        var ndb = x2.ndim()
        if axes > nda or axes > ndb:
            raise value_error("shape-mismatch for sum")
        for i in range(axes):
            axes_a.append(nda - axes + i)
            axes_b.append(i)
    return tensordot(x1, x2, axes_a=axes_a, axes_b=axes_b)
