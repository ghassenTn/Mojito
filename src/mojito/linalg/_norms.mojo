"""Vector norms, matrix norms, and condition numbers for ``mojito.linalg``.

Implements ``norm``, ``vector_norm``, ``matrix_norm``, and ``cond`` across all
14 dtypes (including ``float16`` for non-SVD orders), with 1-pass AVX2 FMA fast
paths, automatic overflow/underflow max-scaled fallback (Divergence ``LA-D8``),
and SVD-backed matrix norms (``ord=2, -2, 'nuc'``) and condition numbers.
"""

from std.collections import List
from std.math import abs, sqrt
from std.memory import Pointer
from std.sys import size_of

from mojito.array import NDArray
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.indexing import normalize_axis
from mojito.iteration import shape_size
from mojito.linalg._common import (
    INF_F64,
    NAN_F64,
    advance_odometer,
    assert_stacked_2d,
    assert_stacked_square,
    cast_work,
    common_type_1,
    dlapy2,
    empty_result,
    is_complex_code,
    is_inexact_code,
    is_inf_f64,
    is_nan_f64,
    libm_pow,
    linalg_error,
    offset_at,
    prefix_shape,
    prefix_strides,
    real_type_code,
    shape_of,
    value_error,
)
from mojito.linalg._lu import inv_internal
from mojito.linalg._svd import _cond_svdvals, svdvals
from mojito.scalar import load_complex_scalar, load_scalar, store_scalar
from mojito.shape import moveaxis, ravel, reshape


# ---------------------------------------------------------------------------
# Internal norm order encoding
# ---------------------------------------------------------------------------

comptime _ORD_NONE: Int = 0
comptime _ORD_FRO: Int = 1
comptime _ORD_NUC: Int = 2
comptime _ORD_NUM: Int = 3


def _norm_output_code(in_code: DTypeCode) -> DTypeCode:
    """Resolve output dtype for ``norm``/``vector_norm``/``matrix_norm``."""
    if in_code == DTypeCode.FLOAT16:
        return DTypeCode.FLOAT16
    if in_code == DTypeCode.FLOAT32 or in_code == DTypeCode.COMPLEX64:
        return DTypeCode.FLOAT32
    return DTypeCode.FLOAT64


def _norm_work_code(in_code: DTypeCode) -> DTypeCode:
    """Resolve working array dtype (integers/bool promote to ``float64``)."""
    if is_inexact_code(in_code):
        return in_code
    return DTypeCode.FLOAT64


# ---------------------------------------------------------------------------
# Fast contiguous 1-pass AVX2 flat Euclidean/Frobenius norm (LA-D8 safe)
# ---------------------------------------------------------------------------


def _flat_l2_f64(ptr: Pointer[Float64, MutUntrackedOrigin], n: Int) -> Float64:
    """1-pass 4-accumulator AVX2 FMA L2 norm with overflow/underflow fallback.
    """
    if n == 0:
        return 0.0
    var acc0 = SIMD[DType.float64, 4](0.0)
    var acc1 = SIMD[DType.float64, 4](0.0)
    var acc2 = SIMD[DType.float64, 4](0.0)
    var acc3 = SIMD[DType.float64, 4](0.0)
    var i = 0
    while i + 16 <= n:
        var v0 = ptr.unsafe_load[width=4](i)
        var v1 = ptr.unsafe_load[width=4](i + 4)
        var v2 = ptr.unsafe_load[width=4](i + 8)
        var v3 = ptr.unsafe_load[width=4](i + 12)
        acc0 = v0.fma(v0, acc0)
        acc1 = v1.fma(v1, acc1)
        acc2 = v2.fma(v2, acc2)
        acc3 = v3.fma(v3, acc3)
        i += 16
    acc0 = (acc0 + acc1) + (acc2 + acc3)
    while i + 4 <= n:
        var v = ptr.unsafe_load[width=4](i)
        acc0 = v.fma(v, acc0)
        i += 4
    var total = acc0.reduce_add()
    while i < n:
        var v = ptr.unsafe_load(i)
        total += v * v
        i += 1
    if is_nan_f64(total):
        return total
    if total > 1e-200 and total < 1e200:
        return sqrt(total)
    # Overflow/underflow-safe max-scaled pass (LA-D8)
    var mx: Float64 = 0.0
    for j in range(n):
        var ax = abs(ptr.unsafe_load(j))
        if is_nan_f64(ax):
            return NAN_F64
        if ax > mx:
            mx = ax
    if mx == 0.0 or is_inf_f64(mx):
        return mx
    var inv_mx = 1.0 / mx
    var ssq: Float64 = 0.0
    for j in range(n):
        var r = ptr.unsafe_load(j) * inv_mx
        ssq += r * r
    return mx * sqrt(ssq)


def _flat_l2_f32(ptr: Pointer[Float32, MutUntrackedOrigin], n: Int) -> Float32:
    """1-pass 4-accumulator AVX2 FMA float32 L2 norm with overflow fallback."""
    if n == 0:
        return Float32(0.0)
    var acc0 = SIMD[DType.float32, 8](0.0)
    var acc1 = SIMD[DType.float32, 8](0.0)
    var acc2 = SIMD[DType.float32, 8](0.0)
    var acc3 = SIMD[DType.float32, 8](0.0)
    var i = 0
    while i + 32 <= n:
        var v0 = ptr.unsafe_load[width=8](i)
        var v1 = ptr.unsafe_load[width=8](i + 8)
        var v2 = ptr.unsafe_load[width=8](i + 16)
        var v3 = ptr.unsafe_load[width=8](i + 24)
        acc0 = v0.fma(v0, acc0)
        acc1 = v1.fma(v1, acc1)
        acc2 = v2.fma(v2, acc2)
        acc3 = v3.fma(v3, acc3)
        i += 32
    acc0 = (acc0 + acc1) + (acc2 + acc3)
    while i + 8 <= n:
        var v = ptr.unsafe_load[width=8](i)
        acc0 = v.fma(v, acc0)
        i += 8
    var total = Float64(acc0.reduce_add())
    while i < n:
        var v = Float64(ptr.unsafe_load(i))
        total += v * v
        i += 1
    if is_nan_f64(total):
        return Float32(total)
    if total > 1e-30 and total < 1e30:
        return Float32(sqrt(total))
    var mx: Float64 = 0.0
    for j in range(n):
        var ax = abs(Float64(ptr.unsafe_load(j)))
        if is_nan_f64(ax):
            return Float32(NAN_F64)
        if ax > mx:
            mx = ax
    if mx == 0.0 or is_inf_f64(mx):
        return Float32(mx)
    var inv_mx = 1.0 / mx
    var ssq: Float64 = 0.0
    for j in range(n):
        var r = Float64(ptr.unsafe_load(j)) * inv_mx
        ssq += r * r
    return Float32(mx * sqrt(ssq))


def _load_abs_elem(arr: NDArray, byte_off: Int) -> Float64:
    """Load element magnitude ``|x|`` at ``byte_off`` as ``Float64``."""
    var code = arr.dtype().code
    var ptr = arr.data_ptr()
    var res: Float64
    if code == DTypeCode.FLOAT64:
        res = abs(load_scalar[DType.float64](ptr, byte_off))
    elif code == DTypeCode.FLOAT32:
        res = abs(Float64(load_scalar[DType.float32](ptr, byte_off)))
    elif code == DTypeCode.FLOAT16:
        res = abs(Float64(load_scalar[DType.float16](ptr, byte_off)))
    elif code == DTypeCode.COMPLEX128:
        var z = load_complex_scalar[DType.float64](ptr, byte_off)
        res = dlapy2(z.re, z.im)
    else:
        var z = load_complex_scalar[DType.float32](ptr, byte_off)
        res = dlapy2(Float64(z.re), Float64(z.im))
    _ = arr.size()
    return res


def _is_nonzero_elem(arr: NDArray, byte_off: Int) -> Bool:
    """Return whether element at ``byte_off`` is non-zero."""
    var code = arr.dtype().code
    var ptr = arr.data_ptr()
    var res: Bool
    if code == DTypeCode.FLOAT64:
        res = load_scalar[DType.float64](ptr, byte_off) != 0.0
    elif code == DTypeCode.FLOAT32:
        res = load_scalar[DType.float32](ptr, byte_off) != Float32(0.0)
    elif code == DTypeCode.FLOAT16:
        res = load_scalar[DType.float16](ptr, byte_off) != Float16(0.0)
    elif code == DTypeCode.COMPLEX128:
        var z = load_complex_scalar[DType.float64](ptr, byte_off)
        res = z.re != 0.0 or z.im != 0.0
    else:
        var z = load_complex_scalar[DType.float32](ptr, byte_off)
        res = z.re != Float32(0.0) or z.im != Float32(0.0)
    _ = arr.size()
    return res


def _store_real_out(dst: NDArray, cell: Int, val: Float64):
    """Store scalar real norm value into C-contiguous output ``dst``."""
    var code = dst.dtype().code
    var ptr = dst.data_ptr()
    var off = dst.offset() + cell * dst.itemsize()
    if code == DTypeCode.FLOAT64:
        store_scalar[DType.float64](ptr, off, val)
    elif code == DTypeCode.FLOAT32:
        store_scalar[DType.float32](ptr, off, Float32(val))
    else:
        store_scalar[DType.float16](ptr, off, Float16(val))
    _ = dst.size()


def _flat_l2_norm(
    work: NDArray, out_code: DTypeCode, imm out_shape: List[Int]
) raises -> NDArray:
    """Fast flat L2/Frobenius norm over all elements of ``work``."""
    var out = empty_result(out_shape, out_code)
    var n = work.size()
    if n == 0:
        _store_real_out(out, 0, 0.0)
        return out^
    var flat = ravel(work, "K")
    var wcode = flat.dtype().code
    var val: Float64
    if flat.flags_c() or flat.flags_f():
        var ptr = flat.data_ptr().unsafe_offset(flat.offset())
        if wcode == DTypeCode.FLOAT64:
            val = _flat_l2_f64(ptr.unsafe_bitcast[Float64](), n)
        elif wcode == DTypeCode.COMPLEX128:
            val = _flat_l2_f64(ptr.unsafe_bitcast[Float64](), 2 * n)
        elif wcode == DTypeCode.FLOAT32:
            val = Float64(_flat_l2_f32(ptr.unsafe_bitcast[Float32](), n))
        elif wcode == DTypeCode.COMPLEX64:
            val = Float64(_flat_l2_f32(ptr.unsafe_bitcast[Float32](), 2 * n))
        else:
            var ssq: Float64 = 0.0
            var fp = ptr.unsafe_bitcast[Float16]()
            for i in range(n):
                var v = Float64(fp.unsafe_load(i))
                ssq += v * v
            val = sqrt(ssq)
        _ = flat.size()
    else:
        var flat_c = flat.copy()
        var ptr = flat_c.data_ptr().unsafe_offset(flat_c.offset())
        if wcode == DTypeCode.FLOAT64:
            val = _flat_l2_f64(ptr.unsafe_bitcast[Float64](), n)
        elif wcode == DTypeCode.COMPLEX128:
            val = _flat_l2_f64(ptr.unsafe_bitcast[Float64](), 2 * n)
        elif wcode == DTypeCode.FLOAT32:
            val = Float64(_flat_l2_f32(ptr.unsafe_bitcast[Float32](), n))
        elif wcode == DTypeCode.COMPLEX64:
            val = Float64(_flat_l2_f32(ptr.unsafe_bitcast[Float32](), 2 * n))
        else:
            var ssq: Float64 = 0.0
            var fp = ptr.unsafe_bitcast[Float16]()
            for i in range(n):
                var v = Float64(fp.unsafe_load(i))
                ssq += v * v
            val = sqrt(ssq)
        _ = flat_c.size()
    _store_real_out(out, 0, val)
    return out^


# ---------------------------------------------------------------------------
# 1-axis vector norm engine
# ---------------------------------------------------------------------------


def _vector_norm_1d_slice(
    work: NDArray,
    base_off: Int,
    count: Int,
    stride: Int,
    ord_val: Float64,
    ord_is_none: Bool,
) raises -> Float64:
    """Compute vector norm along one 1-D lane of length ``count``."""
    var eff_ord = 2.0 if ord_is_none else ord_val
    if eff_ord == INF_F64:
        var mx: Float64 = 0.0
        for i in range(count):
            var v = _load_abs_elem(work, base_off + i * stride)
            if is_nan_f64(v):
                return NAN_F64
            if v > mx:
                mx = v
        return mx
    if eff_ord == -INF_F64:
        if count == 0:
            raise value_error(
                "zero-size array to reduction operation minimum which has no"
                " identity"
            )
        var mn = _load_abs_elem(work, base_off)
        if is_nan_f64(mn):
            return NAN_F64
        for i in range(1, count):
            var v = _load_abs_elem(work, base_off + i * stride)
            if is_nan_f64(v):
                return NAN_F64
            if v < mn:
                mn = v
        return mn
    if eff_ord == 0.0:
        var cnt: Float64 = 0.0
        for i in range(count):
            if _is_nonzero_elem(work, base_off + i * stride):
                cnt += 1.0
        return cnt
    if eff_ord == 1.0:
        var s: Float64 = 0.0
        for i in range(count):
            s += _load_abs_elem(work, base_off + i * stride)
        return s
    if eff_ord == 2.0:
        if count == 0:
            return 0.0
        var wcode = work.dtype().code
        if (
            stride == work.itemsize()
            and (Int(work.data_ptr()) + base_off) % Int(work.dtype().alignment)
            == 0
        ):
            var ptr = work.data_ptr().unsafe_offset(base_off)
            if wcode == DTypeCode.FLOAT64:
                var r = _flat_l2_f64(ptr.unsafe_bitcast[Float64](), count)
                _ = work.size()
                return r
            if wcode == DTypeCode.COMPLEX128:
                var r = _flat_l2_f64(ptr.unsafe_bitcast[Float64](), 2 * count)
                _ = work.size()
                return r
            if wcode == DTypeCode.FLOAT32:
                var r = Float64(
                    _flat_l2_f32(ptr.unsafe_bitcast[Float32](), count)
                )
                _ = work.size()
                return r
            if wcode == DTypeCode.COMPLEX64:
                var r = Float64(
                    _flat_l2_f32(ptr.unsafe_bitcast[Float32](), 2 * count)
                )
                _ = work.size()
                return r
        var scale: Float64 = 0.0
        var ssq: Float64 = 1.0
        for i in range(count):
            var v = _load_abs_elem(work, base_off + i * stride)
            if is_nan_f64(v):
                return NAN_F64
            if v != 0.0:
                if scale < v:
                    var r = scale / v
                    ssq = 1.0 + ssq * r * r
                    scale = v
                else:
                    var r = v / scale
                    ssq += r * r
        return scale * sqrt(ssq)
    # General p-norm: (sum |x|^p)^(1/p)
    var acc: Float64 = 0.0
    for i in range(count):
        var v = _load_abs_elem(work, base_off + i * stride)
        acc += libm_pow(v, eff_ord)
    return libm_pow(acc, 1.0 / eff_ord)


def _norm_1axis(
    work: NDArray,
    axis_raw: Int,
    ord_kind: Int,
    ord_val: Float64,
    ord_str: String,
    keepdims: Bool,
) raises -> NDArray:
    """Compute vector norm along one normalized axis."""
    if ord_kind == _ORD_FRO or ord_kind == _ORD_NUC:
        raise value_error(
            String("Invalid norm order '", ord_str, "' for vectors")
        )
    var nd = work.ndim()
    var ax = normalize_axis(axis_raw, nd)
    var out_code = _norm_output_code(work.dtype().code)
    var batch = List[Int]()
    var bstrides = List[Int]()
    var out_shape = List[Int]()
    for i in range(nd):
        if i == ax:
            if keepdims:
                out_shape.append(1)
        else:
            batch.append(work.shape(i))
            bstrides.append(work.stride(i))
            out_shape.append(work.shape(i))
    var out = empty_result(out_shape, out_code)
    var count = work.shape(ax)
    var stride = work.stride(ax)
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var is_none = ord_kind == _ORD_NONE
    for cell in range(batch_count):
        var base = work.offset() + offset_at(index, bstrides, batch_ndim)
        var v = _vector_norm_1d_slice(
            work, base, count, stride, ord_val, is_none
        )
        _store_real_out(out, cell, v)
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    return out^


# ---------------------------------------------------------------------------
# 2-axis matrix norm engine (non-SVD paths in LA-1; SVD wired in LA-2)
# ---------------------------------------------------------------------------


def _norm_2axis(
    work: NDArray,
    row_raw: Int,
    col_raw: Int,
    ord_kind: Int,
    ord_val: Float64,
    keepdims: Bool,
) raises -> NDArray:
    """Compute matrix norm along two normalized axes ``(row_axis, col_axis)``.
    """
    var nd = work.ndim()
    var r_ax = normalize_axis(row_raw, nd)
    var c_ax = normalize_axis(col_raw, nd)
    if r_ax == c_ax:
        raise value_error("Duplicate axes given.")

    # Validate ord for matrices
    var is_fro = ord_kind == _ORD_NONE or ord_kind == _ORD_FRO
    var is_nuc = ord_kind == _ORD_NUC
    var is_valid_num = ord_kind == _ORD_NUM and (
        ord_val == 1.0
        or ord_val == -1.0
        or ord_val == 2.0
        or ord_val == -2.0
        or ord_val == INF_F64
        or ord_val == -INF_F64
    )
    if not is_fro and not is_nuc and not is_valid_num:
        raise value_error("Invalid norm order for matrices.")

    if is_nuc or (ord_kind == _ORD_NUM and (ord_val == 2.0 or ord_val == -2.0)):
        # Reorder (r_ax, c_ax) to the trailing two axes (-2, -1) for svdvals
        var perm = List[Int](capacity=nd)
        var out_shape_sv = List[Int]()
        for i in range(nd):
            if i == r_ax or i == c_ax:
                if keepdims:
                    out_shape_sv.append(1)
            else:
                perm.append(i)
                out_shape_sv.append(work.shape(i))
        perm.append(r_ax)
        perm.append(c_ax)
        var x_moved = work.transpose(perm)
        var sv = svdvals(x_moved)
        var out_code_sv = sv.dtype().code
        var sv_f64 = cast_work(sv, DTypeCode.FLOAT64)
        var m_sv = work.shape(r_ax)
        var n_sv = work.shape(c_ax)
        var k_sv = m_sv if m_sv < n_sv else n_sv
        if k_sv == 0 and ord_kind == _ORD_NUM and ord_val == -2.0:
            raise value_error(
                "zero-size array to reduction operation minimum which has no"
                " identity"
            )
        var out_sv = empty_result(out_shape_sv, out_code_sv)
        var bcnt = out_sv.size()
        var sp = (
            sv_f64.data_ptr()
            .unsafe_offset(sv_f64.offset())
            .unsafe_bitcast[Float64]()
        )
        for cell in range(bcnt):
            var v_sv: Float64 = 0.0
            if k_sv > 0:
                var base_sv = cell * k_sv
                if is_nuc:
                    for idx in range(k_sv):
                        v_sv += sp.unsafe_load(base_sv + idx)
                elif ord_val == 2.0:
                    v_sv = sp.unsafe_load(base_sv)
                else:
                    v_sv = sp.unsafe_load(base_sv + k_sv - 1)
            _store_real_out(out_sv, cell, v_sv)
        _ = sv_f64.size()
        return out_sv^

    var out_code = _norm_output_code(work.dtype().code)
    var batch = List[Int]()
    var bstrides = List[Int]()
    var out_shape = List[Int]()
    for i in range(nd):
        if i == r_ax or i == c_ax:
            if keepdims:
                out_shape.append(1)
        else:
            batch.append(work.shape(i))
            bstrides.append(work.stride(i))
            out_shape.append(work.shape(i))
    var out = empty_result(out_shape, out_code)
    var m = work.shape(r_ax)
    var n = work.shape(c_ax)
    var rs = work.stride(r_ax)
    var cs = work.stride(c_ax)
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)

    for cell in range(batch_count):
        var base = work.offset() + offset_at(index, bstrides, batch_ndim)
        var val: Float64 = 0.0
        if is_fro:
            if m > 0 and n > 0:
                var scale: Float64 = 0.0
                var ssq: Float64 = 1.0
                var has_nan = False
                for i in range(m):
                    var roff = base + i * rs
                    for j in range(n):
                        var v = _load_abs_elem(work, roff + j * cs)
                        if is_nan_f64(v):
                            has_nan = True
                            break
                        if v != 0.0:
                            if scale < v:
                                var r = scale / v
                                ssq = 1.0 + ssq * r * r
                                scale = v
                            else:
                                var r = v / scale
                                ssq += r * r
                    if has_nan:
                        break
                val = NAN_F64 if has_nan else (scale * sqrt(ssq))
        elif ord_val == 1.0:
            # max column L1 sum (initial=0)
            var mx: Float64 = 0.0
            for j in range(n):
                var s: Float64 = 0.0
                for i in range(m):
                    s += _load_abs_elem(work, base + i * rs + j * cs)
                if is_nan_f64(s):
                    mx = NAN_F64
                    break
                if s > mx:
                    mx = s
            val = mx
        elif ord_val == -1.0:
            # min column L1 sum (raises if n == 0)
            if n == 0:
                raise value_error(
                    "zero-size array to reduction operation minimum which has"
                    " no identity"
                )
            var mn: Float64 = 0.0
            for j in range(n):
                var s: Float64 = 0.0
                for i in range(m):
                    s += _load_abs_elem(work, base + i * rs + j * cs)
                if is_nan_f64(s):
                    mn = NAN_F64
                    break
                if j == 0 or s < mn:
                    mn = s
            val = mn
        elif ord_val == INF_F64:
            # max row L1 sum (initial=0)
            var mx: Float64 = 0.0
            for i in range(m):
                var s: Float64 = 0.0
                var roff = base + i * rs
                for j in range(n):
                    s += _load_abs_elem(work, roff + j * cs)
                if is_nan_f64(s):
                    mx = NAN_F64
                    break
                if s > mx:
                    mx = s
            val = mx
        else:
            # ord == -inf: min row L1 sum (raises if m == 0)
            if m == 0:
                raise value_error(
                    "zero-size array to reduction operation minimum which has"
                    " no identity"
                )
            var mn: Float64 = 0.0
            for i in range(m):
                var s: Float64 = 0.0
                var roff = base + i * rs
                for j in range(n):
                    s += _load_abs_elem(work, roff + j * cs)
                if is_nan_f64(s):
                    mn = NAN_F64
                    break
                if i == 0 or s < mn:
                    mn = s
            val = mn
        _store_real_out(out, cell, val)
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    return out^


# ---------------------------------------------------------------------------
# Core norm dispatcher & public overloads
# ---------------------------------------------------------------------------


def _norm_impl(
    x: NDArray,
    ord_kind: Int,
    ord_val: Float64,
    ord_str: String,
    has_axis: Bool,
    imm axes: List[Int],
    keepdims: Bool,
) raises -> NDArray:
    """Unified dispatcher for ``norm`` matching NumPy 2.5.5."""
    var work = cast_work(x, _norm_work_code(x.dtype().code))
    var nd = work.ndim()

    if not has_axis:
        if (
            ord_kind == _ORD_NONE
            or (ord_kind == _ORD_FRO and nd == 2)
            or (ord_kind == _ORD_NUM and ord_val == 2.0 and nd == 1)
        ):
            var out_shape = List[Int]()
            if keepdims:
                for _ in range(nd):
                    out_shape.append(1)
            return _flat_l2_norm(
                work, _norm_output_code(work.dtype().code), out_shape
            )
        if nd == 1:
            return _norm_1axis(work, 0, ord_kind, ord_val, ord_str, keepdims)
        if nd == 2:
            return _norm_2axis(work, 0, 1, ord_kind, ord_val, keepdims)
        raise value_error("Improper number of dimensions to norm.")

    if len(axes) == 1:
        return _norm_1axis(work, axes[0], ord_kind, ord_val, ord_str, keepdims)
    if len(axes) == 2:
        return _norm_2axis(work, axes[0], axes[1], ord_kind, ord_val, keepdims)
    raise value_error("Improper number of dimensions to norm.")


def _parse_str_ord(ord_str: String) raises -> Int:
    """Parse string ``ord`` (``'fro'``, ``'f'``, ``'nuc'``)."""
    if ord_str == "fro" or ord_str == "f":
        return _ORD_FRO
    if ord_str == "nuc":
        return _ORD_NUC
    # Return _ORD_FRO? No, distinguish unrecognized string for exact error!
    return -1


def norm(
    x: NDArray,
    axis: Optional[Int] = None,
    keepdims: Bool = False,
) raises -> NDArray:
    """Compute default vector 2-norm or matrix Frobenius norm (``ord=None``)."""
    var axes = List[Int]()
    var has_axis = False
    if axis:
        axes.append(axis.value())
        has_axis = True
    return _norm_impl(x, _ORD_NONE, 0.0, String(), has_axis, axes, keepdims)


def norm(
    x: NDArray,
    *,
    imm axis: List[Int],
    keepdims: Bool = False,
) raises -> NDArray:
    """Compute default norm over explicit ``axis`` list (``ord=None``)."""
    return _norm_impl(x, _ORD_NONE, 0.0, String(), True, axis, keepdims)


def norm(
    x: NDArray,
    ord: Float64,
    axis: Optional[Int] = None,
    keepdims: Bool = False,
) raises -> NDArray:
    """Compute vector or matrix norm with numeric ``Float64`` order ``ord``."""
    var axes = List[Int]()
    var has_axis = False
    if axis:
        axes.append(axis.value())
        has_axis = True
    return _norm_impl(x, _ORD_NUM, ord, String(), has_axis, axes, keepdims)


def norm(
    x: NDArray,
    ord: Float64,
    imm axis: List[Int],
    keepdims: Bool = False,
) raises -> NDArray:
    """Compute matrix/vector norm with ``Float64`` order over ``axis`` list."""
    return _norm_impl(x, _ORD_NUM, ord, String(), True, axis, keepdims)


def norm(
    x: NDArray,
    ord: Int,
    axis: Optional[Int] = None,
    keepdims: Bool = False,
) raises -> NDArray:
    """Compute vector or matrix norm with integer order ``ord``."""
    return norm(x, Float64(ord), axis, keepdims)


def norm(
    x: NDArray,
    ord: Int,
    imm axis: List[Int],
    keepdims: Bool = False,
) raises -> NDArray:
    """Compute matrix/vector norm with integer order over ``axis`` list."""
    return norm(x, Float64(ord), axis, keepdims)


def norm(
    x: NDArray,
    ord: String,
    axis: Optional[Int] = None,
    keepdims: Bool = False,
) raises -> NDArray:
    """Compute matrix norm with string order ``'fro'``, ``'f'``, or ``'nuc'``.
    """
    var axes = List[Int]()
    var has_axis = False
    if axis:
        axes.append(axis.value())
        has_axis = True
    var kind = _parse_str_ord(ord)
    if kind < 0:
        if (has_axis and len(axes) == 1) or (not has_axis and x.ndim() == 1):
            raise value_error(
                String("Invalid norm order '", ord, "' for vectors")
            )
        if (has_axis and len(axes) == 2) or (not has_axis and x.ndim() == 2):
            raise value_error("Invalid norm order for matrices.")
        raise value_error("Improper number of dimensions to norm.")
    return _norm_impl(x, kind, 0.0, ord, has_axis, axes, keepdims)


def norm(
    x: NDArray,
    ord: String,
    imm axis: List[Int],
    keepdims: Bool = False,
) raises -> NDArray:
    """Compute matrix norm with string order over explicit ``axis`` list."""
    var kind = _parse_str_ord(ord)
    if kind < 0:
        if len(axis) == 1:
            raise value_error(
                String("Invalid norm order '", ord, "' for vectors")
            )
        if len(axis) == 2:
            raise value_error("Invalid norm order for matrices.")
        raise value_error("Improper number of dimensions to norm.")
    return _norm_impl(x, kind, 0.0, ord, True, axis, keepdims)


# ---------------------------------------------------------------------------
# Array-API: matrix_norm & vector_norm
# ---------------------------------------------------------------------------


def matrix_norm(
    x: NDArray, *, keepdims: Bool = False, ord: String = "fro"
) raises -> NDArray:
    """Compute matrix norm over the last two axes (default ``ord='fro'``)."""
    var axes = List[Int]()
    axes.append(-2)
    axes.append(-1)
    return norm(x, ord, axes, keepdims)


def matrix_norm(
    x: NDArray, *, keepdims: Bool = False, ord: Float64
) raises -> NDArray:
    """Compute matrix norm over the last two axes with numeric ``ord``."""
    var axes = List[Int]()
    axes.append(-2)
    axes.append(-1)
    return norm(x, ord, axes, keepdims)


def matrix_norm(
    x: NDArray, *, keepdims: Bool = False, ord: Int
) raises -> NDArray:
    """Compute matrix norm over the last two axes with integer ``ord``."""
    var axes = List[Int]()
    axes.append(-2)
    axes.append(-1)
    return norm(x, Float64(ord), axes, keepdims)


def vector_norm(
    x: NDArray,
    *,
    axis: Optional[Int] = None,
    keepdims: Bool = False,
    ord: Float64 = 2.0,
) raises -> NDArray:
    """Compute vector norm along ``axis`` (or over flattened array if ``None``).
    """
    var orig_shape = shape_of(x)
    var res: NDArray
    if not axis:
        var flat = ravel(x)
        res = norm(flat, ord, 0, False)
        if keepdims:
            var kd = List[Int](length=len(orig_shape), fill=1)
            res = reshape(res, kd)
        return res^
    var ax = normalize_axis(axis.value(), x.ndim())
    return norm(x, ord, ax, keepdims)


def vector_norm(
    x: NDArray,
    *,
    axis: Optional[Int] = None,
    keepdims: Bool = False,
    ord: Int,
) raises -> NDArray:
    """Compute vector norm with integer ``ord``."""
    return vector_norm(x, axis=axis, keepdims=keepdims, ord=Float64(ord))


def vector_norm(
    x: NDArray,
    *,
    imm axis: List[Int],
    keepdims: Bool = False,
    ord: Float64 = 2.0,
) raises -> NDArray:
    """Compute vector norm jointly over multiple axes (Array-API semantics)."""
    var nd = x.ndim()
    var orig_shape = shape_of(x)
    var norm_axes = List[Int](capacity=len(axis))
    for i in range(len(axis)):
        var ax = normalize_axis(axis[i], nd)
        for j in range(len(norm_axes)):
            if norm_axes[j] == ax:
                raise value_error("duplicate value in 'axis'")
        norm_axes.append(ax)
    var rest = List[Int]()
    for i in range(nd):
        var found = False
        for j in range(len(norm_axes)):
            if norm_axes[j] == i:
                found = True
                break
        if not found:
            rest.append(i)
    var perm = norm_axes.copy()
    for i in range(len(rest)):
        perm.append(rest[i])
    var flat_len = 1
    for i in range(len(norm_axes)):
        flat_len *= orig_shape[norm_axes[i]]
    var reshaped = List[Int]()
    reshaped.append(flat_len)
    for i in range(len(rest)):
        reshaped.append(orig_shape[rest[i]])
    var xt = x.transpose(perm) if nd > 0 else x
    var x2 = reshape(xt.copy(), reshaped)
    var res = norm(x2, ord, 0, False)
    if keepdims:
        var kd = orig_shape.copy()
        for i in range(len(norm_axes)):
            kd[norm_axes[i]] = 1
        res = reshape(res, kd)
    return res^


def vector_norm(
    x: NDArray,
    *,
    imm axis: List[Int],
    keepdims: Bool = False,
    ord: Int,
) raises -> NDArray:
    """Compute multi-axis vector norm with integer ``ord``."""
    return vector_norm(x, axis=axis, keepdims=keepdims, ord=Float64(ord))


# ---------------------------------------------------------------------------
# Public API: cond (condition number across all 9 NumPy norms)
# ---------------------------------------------------------------------------


def _slice_has_nan(
    work: NDArray, base: Int, m: Int, n: Int, rs: Int, cs: Int
) -> Bool:
    """Return whether a 2-D matrix slice in ``work`` contains any NaN."""
    if not is_inexact_code(work.dtype().code):
        return False
    for i in range(m):
        var roff = base + i * rs
        for j in range(n):
            if is_nan_f64(_load_abs_elem(work, roff + j * cs)):
                return True
    return False


def _cond_impl(x: NDArray, p_kind: Int, p_val: Float64) raises -> NDArray:
    """Unified implementation of ``cond(x, p)`` matching NumPy 2.5.5."""
    assert_stacked_2d(x)
    var is_svd_p = p_kind == _ORD_NONE or (
        p_kind == _ORD_NUM and (p_val == 2.0 or p_val == -2.0)
    )
    var is_inv_p = (
        p_kind == _ORD_FRO
        or p_kind == _ORD_NUC
        or (
            p_kind == _ORD_NUM
            and (
                p_val == 1.0
                or p_val == -1.0
                or p_val == INF_F64
                or p_val == -INF_F64
            )
        )
    )
    if not is_svd_p and not is_inv_p:
        raise value_error("Invalid norm order for matrices.")

    var nd = x.ndim()
    var m = x.shape(nd - 2)
    var n = x.shape(nd - 1)
    if is_inv_p:
        assert_stacked_square(x)
    var res_code = common_type_1(x)
    var real_code = real_type_code(res_code)
    if m == 0 or n == 0:
        raise linalg_error("cond is not defined on empty arrays")

    var batch = prefix_shape(x, nd - 2)
    var batch_count = shape_size(batch)
    var out = empty_result(batch, real_code)
    if batch_count == 0:
        return out^

    var work = cast_work(x, res_code)
    var bstrides = prefix_strides(work, nd - 2)
    var batch_ndim = len(batch)
    var rs = work.stride(nd - 2)
    var cs = work.stride(nd - 1)

    if is_svd_p:
        var sv = _cond_svdvals(work)
        var sv_f64 = cast_work(sv, DTypeCode.FLOAT64)
        var k = m if m < n else n
        var sp = (
            sv_f64.data_ptr()
            .unsafe_offset(sv_f64.offset())
            .unsafe_bitcast[Float64]()
        )
        var index = List[Int](length=batch_ndim, fill=0)
        for cell in range(batch_count):
            var base = work.offset() + offset_at(index, bstrides, batch_ndim)
            var s_max = sp.unsafe_load(cell * k)
            var s_min = sp.unsafe_load(cell * k + k - 1)
            var val: Float64
            if p_kind == _ORD_NUM and p_val == -2.0:
                val = s_min / s_max
            else:
                val = s_max / s_min
            if is_nan_f64(val) and not _slice_has_nan(work, base, m, n, rs, cs):
                val = INF_F64
            _store_real_out(out, cell, val)
            if batch_ndim > 0:
                _ = advance_odometer(index, batch, batch_ndim)
        _ = sv_f64.size()
        return out^

    # Inverse-based norms: 1, -1, inf, -inf, "fro", "nuc"
    var inv_x = inv_internal(work, False)
    var nx_f64: NDArray
    var ninv_f64: NDArray
    if p_kind == _ORD_NUC:
        var sx = cast_work(_cond_svdvals(work), DTypeCode.FLOAT64)
        var si = cast_work(_cond_svdvals(inv_x), DTypeCode.FLOAT64)
        nx_f64 = empty_result(batch, DTypeCode.FLOAT64)
        ninv_f64 = empty_result(batch, DTypeCode.FLOAT64)
        var sxp = (
            sx.data_ptr().unsafe_offset(sx.offset()).unsafe_bitcast[Float64]()
        )
        var sip = (
            si.data_ptr().unsafe_offset(si.offset()).unsafe_bitcast[Float64]()
        )
        var nxp = (
            nx_f64.data_ptr()
            .unsafe_offset(nx_f64.offset())
            .unsafe_bitcast[Float64]()
        )
        var nip = (
            ninv_f64.data_ptr()
            .unsafe_offset(ninv_f64.offset())
            .unsafe_bitcast[Float64]()
        )
        for cell in range(batch_count):
            var s1: Float64 = 0.0
            var s2: Float64 = 0.0
            for j in range(m):
                s1 += sxp.unsafe_load(cell * m + j)
                s2 += sip.unsafe_load(cell * m + j)
            nxp.unsafe_store(cell, s1)
            nip.unsafe_store(cell, s2)
        _ = sx.size()
        _ = si.size()
        _ = nx_f64.size()
        _ = ninv_f64.size()
    else:
        nx_f64 = cast_work(
            _norm_2axis(work, -2, -1, p_kind, p_val, False), DTypeCode.FLOAT64
        )
        ninv_f64 = cast_work(
            _norm_2axis(inv_x, -2, -1, p_kind, p_val, False), DTypeCode.FLOAT64
        )

    var nxp2 = (
        nx_f64.data_ptr()
        .unsafe_offset(nx_f64.offset())
        .unsafe_bitcast[Float64]()
    )
    var nip2 = (
        ninv_f64.data_ptr()
        .unsafe_offset(ninv_f64.offset())
        .unsafe_bitcast[Float64]()
    )
    var index = List[Int](length=batch_ndim, fill=0)
    for cell in range(batch_count):
        var base = work.offset() + offset_at(index, bstrides, batch_ndim)
        var val = nxp2.unsafe_load(cell) * nip2.unsafe_load(cell)
        if is_nan_f64(val) and not _slice_has_nan(work, base, m, n, rs, cs):
            val = INF_F64
        _store_real_out(out, cell, val)
        if batch_ndim > 0:
            _ = advance_odometer(index, batch, batch_ndim)
    _ = nx_f64.size()
    _ = ninv_f64.size()
    return out^


def cond(x: NDArray) raises -> NDArray:
    """Compute the 2-norm condition number of a matrix or stack of matrices."""
    return _cond_impl(x, _ORD_NONE, 0.0)


def cond(x: NDArray, p: Int) raises -> NDArray:
    """Compute the condition number of ``x`` using integer norm order ``p``."""
    return _cond_impl(x, _ORD_NUM, Float64(p))


def cond(x: NDArray, p: Float64) raises -> NDArray:
    """Compute the condition number of ``x`` using floating norm order ``p``."""
    return _cond_impl(x, _ORD_NUM, p)


def cond(x: NDArray, p: String) raises -> NDArray:
    """Compute the condition number of ``x`` using string norm order ``p`` (``'fro'`` or ``'nuc'``).
    """
    var kind = _parse_str_ord(p)
    if kind < 0:
        raise value_error("Invalid norm order for matrices.")
    return _cond_impl(x, kind, 0.0)
