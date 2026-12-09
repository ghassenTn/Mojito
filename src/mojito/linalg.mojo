"""Linear algebra for mojito (Step 14).

The module implements NumPy 2.5.5's ``dot``, ``matmul`` (``@``), ``vecdot``
and ``trace`` on top of ``NDArray``:

* ``dot`` follows NumPy's five shape regimes: 0-D operand multiplication,
  1-D inner product, 2-D matrix product, N-D x 1-D row contractions and
  N-D x M-D tensor contractions over the last axis of the first operand and
  the second-to-last axis of the second;
* ``matmul`` implements the gufunc signature
  ``(n?,k),(k,m?)->(n?,m?)`` including the 1-D promotions and leading batch
  broadcasting, with ``dtype``/``casting``/``out`` handling;
* ``vecdot`` conjugates its first argument for complex inputs and contracts
  an arbitrary ``axis`` after broadcasting the remaining axes;
* ``trace`` composes ``diagonal`` with ``sum``, exactly as NumPy does.

All arithmetic is performed by casting both operands to the resolved result
dtype (``result_type(a, b)``, or the explicit ``dtype=``) and accumulating in
that dtype.  The matrix kernels use cache-friendly i-k-j ordering and SIMD
across the innermost ``j`` run when both the right-hand row and the output row
are contiguous.  BLAS is intentionally not used in v1 (blueprint §18 Step 14).

``out=`` handling follows amendment A1: ``matmul`` always materializes a fresh
temporary result and copies it into ``out``, so an output that aliases either
input can never corrupt a row or column that is still needed.  ``dot`` uses
NumPy's stricter ``out`` contract (exact dtype, C-contiguous, writeable).
"""

from std.collections import List
from std.complex import ComplexSIMD
from std.memory import Pointer
from std.sys import align_of, size_of

from mojito.array import (
    ALIGNED,
    NDArray,
    OWNDATA,
    WRITEABLE,
    copyto,
)
from mojito.dtype import (
    CastingRule,
    DTypeCode,
    DTypeDesc,
    N_DTYPES,
    STORAGE,
    can_cast,
    casting_rule_name,
    result_type,
)
from mojito.indexing import normalize_axis
from mojito.iteration import (
    array_shape,
    array_strides,
    shape_size,
    shape_text,
    try_broadcast_shapes,
)
from mojito.meta import ORDER_C
from mojito.reduce import sum as _reduce_sum
from mojito.scalar import (
    load_complex_scalar,
    load_scalar,
    store_complex_scalar,
    store_scalar,
)
from mojito.shape import diagonal as _shape_diagonal
from mojito.ufunc.binary import (
    AddOp,
    MultiplyOp,
    multiply as _ufunc_multiply,
)


# ---------------------------------------------------------------------------
# Small metadata helpers
# ---------------------------------------------------------------------------


def _shape_of(array: NDArray) -> List[Int]:
    return array_shape(array)


def _strides_of(array: NDArray) -> List[Int]:
    return array_strides(array)


def _prefix_shape(array: NDArray, count: Int) -> List[Int]:
    var result = List[Int]()
    for axis in range(count):
        result.append(array.shape(axis))
    return result^


def _prefix_strides(array: NDArray, count: Int) -> List[Int]:
    var result = List[Int]()
    for axis in range(count):
        result.append(array.stride(axis))
    return result^


def _offset_at(imm index: List[Int], imm strides: List[Int], count: Int) -> Int:
    var offset = 0
    for axis in range(count):
        offset += index[axis] * strides[axis]
    return offset


def _advance(mut index: List[Int], imm shape: List[Int], count: Int) -> Bool:
    if count == 0:
        return False
    var axis = count - 1
    while axis >= 0:
        index[axis] += 1
        if index[axis] < shape[axis]:
            return True
        index[axis] = 0
        axis -= 1
    return False


def _byte_itemsize(array: NDArray) -> Int:
    return array.itemsize()


def _cast_work(imm array: NDArray, code: DTypeCode) raises -> NDArray:
    """Cast ``array`` to ``code`` without copying when it already matches."""
    if array.dtype().code == code:
        return NDArray(copy=array)
    return array.astype(
        DTypeDesc(code), order="K", casting="unsafe", copy=False
    )


def _empty_result(imm shape: List[Int], code: DTypeCode) raises -> NDArray:
    return NDArray(shape, DTypeDesc(code))


# ---------------------------------------------------------------------------
# NumPy error text
# ---------------------------------------------------------------------------


def _dot_shape_error(a: NDArray, b: NDArray, a_dim: Int, b_dim: Int) raises:
    raise Error(
        String(
            "ValueError: shapes ",
            shape_text(_shape_of(a)),
            " and ",
            shape_text(_shape_of(b)),
            " not aligned: ",
            a.shape(a_dim),
            " (dim ",
            a_dim,
            ") != ",
            b.shape(b_dim),
            " (dim ",
            b_dim,
            ")",
        )
    )


comptime _MATMUL_SIGNATURE = "(n?,k),(k,m?)->(n?,m?)"


def _matmul_dim_error(
    operand: Int, size: Int, expected: Int, core_dim: Int
) raises:
    raise Error(
        String(
            "ValueError: matmul: Input operand ",
            operand,
            " has a mismatch in its core dimension ",
            core_dim,
            ", with gufunc signature ",
            _MATMUL_SIGNATURE,
            " (size ",
            size,
            " is different from ",
            expected,
            ")",
        )
    )


def _matmul_zero_dim_error(operand: Int) raises:
    raise Error(
        String(
            "ValueError: matmul: Input operand ",
            operand,
            (
                " does not have enough dimensions (has 0, gufunc core with "
                "signature "
            ),
            _MATMUL_SIGNATURE,
            " requires 1)",
        )
    )


def _matmul_out_core_error(core_dim: Int, size: Int, expected: Int) raises:
    raise Error(
        String(
            (
                "ValueError: matmul: Output operand 0 has a mismatch in its"
                " core dimension "
            ),
            core_dim,
            ", with gufunc signature ",
            _MATMUL_SIGNATURE,
            " (size ",
            size,
            " is different from ",
            expected,
            ")",
        )
    )


def _matmul_broadcast_error(a: NDArray, b: NDArray) raises:
    # NumPy's gufunc diagnostic replaces the core axes with ``newaxis``.
    var a_ndim = a.ndim()
    var b_ndim = b.ndim()
    var a_text = shape_text(_shape_of(a))
    var b_text = shape_text(_shape_of(b))
    var text = String(
        "ValueError: operands could not be broadcast together with remapped "
        "shapes [original->remapped]: "
    )
    text += a_text
    text += String("->(")
    for axis in range(a_ndim - 2):
        if axis > 0:
            text += String(",")
        text += String(a.shape(axis))
    if a_ndim > 2:
        text += String(",")
    text += String("newaxis,newaxis)")
    text += String(" ")
    text += b_text
    text += String("->(")
    for axis in range(b_ndim - 2):
        if axis > 0:
            text += String(",")
        text += String(b.shape(axis))
    if b_ndim > 2:
        text += String(",")
    text += String("newaxis,newaxis)")
    # NumPy's diagnostic prints the output core shape ``(n?,m?)`` as the
    # "requested shape" (the loop/batch dims are already shown remapped).
    var requested = List[Int]()
    if a_ndim >= 2:
        requested.append(a.shape(a_ndim - 2))
    else:
        requested.append(1)
    if b_ndim >= 2:
        requested.append(b.shape(b_ndim - 1))
    else:
        requested.append(1)
    text += String("  and requested shape ")
    text += shape_text(requested)
    raise Error(text)


def _cast_ufunc_error(
    operand: String,
    src: DTypeDesc,
    dst: DTypeDesc,
    rule: CastingRule,
) raises:
    raise Error(
        String(
            "UFuncTypeError: Cannot cast ufunc 'matmul' ",
            operand,
            " from dtype('",
            src.name(),
            "') to dtype('",
            dst.name(),
            "') with casting rule '",
            casting_rule_name(rule),
            "'",
        )
    )


# ---------------------------------------------------------------------------
# Typed row kernels
#
# A row kernel accumulates ``a[0, k] * b[k, j]`` into an output row of ``n``
# columns that has already been zeroed.  Real dtypes vectorize the innermost
# ``j`` run when both ``b`` and the output are contiguous; the scalar tail (and
# complex inputs) use the same NumPy-compatible AddOp/MultiplyOp semantics as
# the Step 07 ufunc kernels.
# ---------------------------------------------------------------------------


@always_inline
def _row_accum_real[
    dt: DType
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    a_kstride: Int,
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_off: Int,
    b_kstride: Int,
    b_jstride: Int,
    k_count: Int,
    n_count: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
    out_jstride: Int,
):
    comptime itemsize = Int(size_of[dt]())
    comptime width = 32 // itemsize
    comptime vector_ok = dt != DType.bool
    # Keep four (float64) or two (float32) output vectors in registers across
    # the whole k loop instead of reading and writing the output row on every
    # k step.  The per-element add sequence (0 + a0*b0 + a1*b1 + ...) is
    # unchanged, so results stay bit-identical.
    comptime JB = 4 if itemsize == 8 else 2
    var ao = a_off
    var bo = b_off
    var j_start = 0
    comptime if vector_ok:
        if (
            n_count >= width * JB
            and b_jstride == itemsize
            and out_jstride == itemsize
            and b_kstride % itemsize == 0
            and b_off % itemsize == 0
            and out_off % itemsize == 0
            and (Int(b_ptr) + b_off) % align_of[dt]() == 0
            and (Int(out_ptr) + out_off) % align_of[dt]() == 0
        ):
            var bp = b_ptr.unsafe_bitcast[Scalar[dt]]()
            var op = out_ptr.unsafe_bitcast[Scalar[dt]]()
            var block = width * JB
            var block_end = n_count - (n_count % block)
            var jb = 0
            while jb < block_end:
                var acc0 = SIMD[dt, width](Scalar[dt](0))
                var acc1 = acc0
                var acc2 = acc0
                var acc3 = acc0
                var kao = a_off
                var kbo = b_off + jb * b_jstride
                for _ in range(k_count):
                    var av = load_scalar[dt](a_ptr, kao)
                    var avv = SIMD[dt, width](av)
                    var idx = kbo // itemsize
                    acc0 = AddOp.apply_vec[dt, width](
                        acc0,
                        MultiplyOp.apply_vec[dt, width](
                            avv, bp.unsafe_load[width=width](idx)
                        ),
                    )
                    acc1 = AddOp.apply_vec[dt, width](
                        acc1,
                        MultiplyOp.apply_vec[dt, width](
                            avv, bp.unsafe_load[width=width](idx + width)
                        ),
                    )
                    comptime if JB == 4:
                        acc2 = AddOp.apply_vec[dt, width](
                            acc2,
                            MultiplyOp.apply_vec[dt, width](
                                avv,
                                bp.unsafe_load[width=width](idx + 2 * width),
                            ),
                        )
                        acc3 = AddOp.apply_vec[dt, width](
                            acc3,
                            MultiplyOp.apply_vec[dt, width](
                                avv,
                                bp.unsafe_load[width=width](idx + 3 * width),
                            ),
                        )
                    kao += a_kstride
                    kbo += b_kstride
                var oi = (out_off + jb * out_jstride) // itemsize
                op.unsafe_store[width=width](oi, acc0)
                op.unsafe_store[width=width](oi + width, acc1)
                comptime if JB == 4:
                    op.unsafe_store[width=width](oi + 2 * width, acc2)
                    op.unsafe_store[width=width](oi + 3 * width, acc3)
                jb += block
            j_start = block_end
    for _ in range(k_count):
        var av = load_scalar[dt](a_ptr, ao)
        var j = j_start
        comptime if vector_ok:
            if (
                j_start == 0
                and n_count >= width
                and b_jstride == itemsize
                and out_jstride == itemsize
                and b_off % itemsize == 0
                and out_off % itemsize == 0
                and (Int(b_ptr) + b_off) % align_of[dt]() == 0
                and (Int(out_ptr) + out_off) % align_of[dt]() == 0
            ):
                var bp = b_ptr.unsafe_bitcast[Scalar[dt]]()
                var op = out_ptr.unsafe_bitcast[Scalar[dt]]()
                var vector_end = n_count - (n_count % width)
                var av_vec = SIMD[dt, width](av)
                while j < vector_end:
                    var bv = bp.unsafe_load[width=width](
                        (bo + j * b_jstride) // itemsize
                    )
                    var ov = op.unsafe_load[width=width](
                        (out_off + j * out_jstride) // itemsize
                    )
                    ov = AddOp.apply_vec[dt, width](
                        ov, MultiplyOp.apply_vec[dt, width](av_vec, bv)
                    )
                    op.unsafe_store[width=width](
                        (out_off + j * out_jstride) // itemsize, ov
                    )
                    j += width
        while j < n_count:
            var boff = bo + j * b_jstride
            var ooff = out_off + j * out_jstride
            store_scalar[dt](
                out_ptr,
                ooff,
                AddOp.apply[dt](
                    load_scalar[dt](out_ptr, ooff),
                    MultiplyOp.apply[dt](av, load_scalar[dt](b_ptr, boff)),
                ),
            )
            j += 1
        ao += a_kstride
        bo += b_kstride


@always_inline
def _row_accum_complex[
    dt: DType
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    a_kstride: Int,
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_off: Int,
    b_kstride: Int,
    b_jstride: Int,
    k_count: Int,
    n_count: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
    out_jstride: Int,
):
    var ao = a_off
    var bo = b_off
    for _ in range(k_count):
        var av = load_complex_scalar[dt](a_ptr, ao)
        for j in range(n_count):
            var boff = bo + j * b_jstride
            var ooff = out_off + j * out_jstride
            store_complex_scalar[dt](
                out_ptr,
                ooff,
                AddOp.apply_complex[dt](
                    load_complex_scalar[dt](out_ptr, ooff),
                    MultiplyOp.apply_complex[dt](
                        av, load_complex_scalar[dt](b_ptr, boff)
                    ),
                ),
            )
        ao += a_kstride
        bo += b_kstride


@always_inline
def _zero_row_real[
    dt: DType
](
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
    count: Int,
    stride: Int,
):
    for j in range(count):
        store_scalar[dt](out_ptr, out_off + j * stride, Scalar[dt](0))


@always_inline
def _zero_row_complex[
    dt: DType
](
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
    count: Int,
    stride: Int,
):
    var zero = ComplexSIMD[dt, 1](Scalar[dt](0), Scalar[dt](0))
    for j in range(count):
        store_complex_scalar[dt](out_ptr, out_off + j * stride, zero)


# ---------------------------------------------------------------------------
# dot kernels
# ---------------------------------------------------------------------------


def _dot_real[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    a_outer: Int,
    b_outer: Int,
    n_count: Int,
    k_count: Int,
):
    var a_ndim = a.ndim()
    var b_ndim = b.ndim()
    var a_outer_shape = _prefix_shape(a, a_ndim - 1)
    var a_outer_strides = _prefix_strides(a, a_ndim - 1)
    var b_outer_count = b_ndim - 2 if b_ndim >= 2 else 0
    var b_outer_shape = _prefix_shape(b, b_outer_count)
    var b_outer_strides = _prefix_strides(b, b_outer_count)
    var a_kstride = a.stride(a_ndim - 1)
    var b_kstride = b.stride(b_ndim - 2) if b_ndim >= 2 else b.stride(0)
    var b_jstride = b.stride(b_ndim - 1) if b_ndim >= 2 else 0
    comptime itemsize = Int(size_of[dt]())

    var a_index = List[Int](length=len(a_outer_shape), fill=0)
    var b_index = List[Int](length=b_outer_count, fill=0)
    var a_ptr = a.data_ptr()
    var b_ptr = b.data_ptr()
    var out_ptr = out.data_ptr()
    var cell = 0
    for _ in range(a_outer):
        for _ in range(b_outer):
            var abase = a.offset() + _offset_at(
                a_index, a_outer_strides, len(a_outer_shape)
            )
            var bbase = b.offset() + _offset_at(
                b_index, b_outer_strides, b_outer_count
            )
            var ooff = out.offset() + cell * itemsize
            _zero_row_real[dt](out_ptr, ooff, n_count, itemsize)
            _row_accum_real[dt](
                a_ptr,
                abase,
                a_kstride,
                b_ptr,
                bbase,
                b_kstride,
                b_jstride,
                k_count,
                n_count,
                out_ptr,
                ooff,
                itemsize,
            )
            cell += n_count
            if b_outer > 0:
                _ = _advance(b_index, b_outer_shape, b_outer_count)
        _ = _advance(a_index, a_outer_shape, len(a_outer_shape))
    _ = a.size()
    _ = b.size()
    _ = out.size()


def _dot_complex[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    a_outer: Int,
    b_outer: Int,
    n_count: Int,
    k_count: Int,
):
    var a_ndim = a.ndim()
    var b_ndim = b.ndim()
    var a_outer_shape = _prefix_shape(a, a_ndim - 1)
    var a_outer_strides = _prefix_strides(a, a_ndim - 1)
    var b_outer_count = b_ndim - 2 if b_ndim >= 2 else 0
    var b_outer_shape = _prefix_shape(b, b_outer_count)
    var b_outer_strides = _prefix_strides(b, b_outer_count)
    var a_kstride = a.stride(a_ndim - 1)
    var b_kstride = b.stride(b_ndim - 2) if b_ndim >= 2 else b.stride(0)
    var b_jstride = b.stride(b_ndim - 1) if b_ndim >= 2 else 0
    var itemsize = a.itemsize()

    var a_index = List[Int](length=len(a_outer_shape), fill=0)
    var b_index = List[Int](length=b_outer_count, fill=0)
    var a_ptr = a.data_ptr()
    var b_ptr = b.data_ptr()
    var out_ptr = out.data_ptr()
    var cell = 0
    for _ in range(a_outer):
        for _ in range(b_outer):
            var abase = a.offset() + _offset_at(
                a_index, a_outer_strides, len(a_outer_shape)
            )
            var bbase = b.offset() + _offset_at(
                b_index, b_outer_strides, b_outer_count
            )
            var ooff = out.offset() + cell * itemsize
            _zero_row_complex[dt](out_ptr, ooff, n_count, itemsize)
            _row_accum_complex[dt](
                a_ptr,
                abase,
                a_kstride,
                b_ptr,
                bbase,
                b_kstride,
                b_jstride,
                k_count,
                n_count,
                out_ptr,
                ooff,
                itemsize,
            )
            cell += n_count
            if b_outer > 0:
                _ = _advance(b_index, b_outer_shape, b_outer_count)
        _ = _advance(a_index, a_outer_shape, len(a_outer_shape))
    _ = a.size()
    _ = b.size()
    _ = out.size()


def _dot_dispatch(
    code: DTypeCode,
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    a_outer: Int,
    b_outer: Int,
    n_count: Int,
    k_count: Int,
) raises:
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _dot_complex[dt](a, b, out, a_outer, b_outer, n_count, k_count)
            else:
                _dot_real[dt](a, b, out, a_outer, b_outer, n_count, k_count)
            return
    raise Error("TypeError: unsupported dtype for dot")


def dot(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
) raises -> NDArray:
    """NumPy ``dot(a, b, out=None)``.

    The result dtype is ``result_type(a, b)``.  Complex inputs are *not*
    conjugated, matching ``np.dot`` (unlike ``vecdot``/``vdot``).
    """
    # NumPy's 0-D path is the elementwise multiply ufunc (and inherits its
    # out/where broadcasting rules).
    if a.ndim() == 0 or b.ndim() == 0:
        return _ufunc_multiply(a, b, out)

    var a_ndim = a.ndim()
    var b_ndim = b.ndim()
    var out_shape = List[Int]()

    if a_ndim == 1 and b_ndim == 1:
        if a.shape(0) != b.shape(0):
            _dot_shape_error(a, b, 0, 0)
    elif b_ndim == 1:
        if a.shape(a_ndim - 1) != b.shape(0):
            _dot_shape_error(a, b, a_ndim - 1, 0)
        out_shape = _prefix_shape(a, a_ndim - 1)
    elif a_ndim == 1:
        if a.shape(0) != b.shape(b_ndim - 2):
            _dot_shape_error(a, b, 0, b_ndim - 2)
        for axis in range(b_ndim - 2):
            out_shape.append(b.shape(axis))
        out_shape.append(b.shape(b_ndim - 1))
    else:
        if a.shape(a_ndim - 1) != b.shape(b_ndim - 2):
            _dot_shape_error(a, b, a_ndim - 1, b_ndim - 2)
        for axis in range(a_ndim - 1):
            out_shape.append(a.shape(axis))
        for axis in range(b_ndim - 2):
            out_shape.append(b.shape(axis))
        out_shape.append(b.shape(b_ndim - 1))

    var code = result_type(a.dtype().code, b.dtype().code)
    if out:
        var target = out.value()
        if target.ndim() == len(out_shape) and _shape_of(target) != out_shape:
            raise Error("ValueError: output array has wrong dimensions")
        if (
            target.ndim() != len(out_shape)
            or target.dtype().code != code
            or not target.flags_c()
            or not target.flags_writeable()
        ):
            raise Error(
                "ValueError: output array is not acceptable (must have the "
                "right datatype, number of dimensions, and be a C-Array)"
            )

    var a_work = _cast_work(a, code)
    var b_work = _cast_work(b, code)
    var temp = _empty_result(out_shape, code)

    var a_outer = shape_size(_prefix_shape(a_work, a_ndim - 1))
    var b_outer = shape_size(_prefix_shape(b_work, b_ndim - 2))
    if b_ndim < 2:
        b_outer = 1
    var n_count = b_work.shape(b_ndim - 1) if b_ndim >= 2 else 1
    var k_count = a_work.shape(a_ndim - 1)

    _dot_dispatch(
        code, a_work, b_work, temp, a_outer, b_outer, n_count, k_count
    )
    var result = temp^
    if out:
        copyto(out.value(), result, casting="unsafe")
        return out.value()
    return result^


# ---------------------------------------------------------------------------
# matmul kernels
# ---------------------------------------------------------------------------


def _batch_strides(
    imm shape: List[Int], imm strides: List[Int], imm batch: List[Int]
) -> List[Int]:
    """Broadcast batch strides: missing/size-1 axes get stride 0."""
    var ndim = len(batch)
    var result = List[Int](length=ndim, fill=0)
    var start = ndim - len(shape)
    for axis in range(ndim):
        var src = axis - start
        if src < 0:
            result[axis] = 0
        elif shape[src] == 1:
            result[axis] = 0
        else:
            result[axis] = strides[src]
    return result^


def _matmul_real[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_batch_strides: List[Int],
    imm b_batch_strides: List[Int],
    m_count: Int,
    n_count: Int,
    k_count: Int,
    a_i: Int,
    a_k: Int,
    b_k: Int,
    b_j: Int,
):
    comptime itemsize = Int(size_of[dt]())
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var a_ptr = a.data_ptr()
    var b_ptr = b.data_ptr()
    var out_ptr = out.data_ptr()
    var batch_cell = 0
    for _ in range(batch_count):
        var abase = a.offset() + _offset_at(index, a_batch_strides, batch_ndim)
        var bbase = b.offset() + _offset_at(index, b_batch_strides, batch_ndim)
        for i in range(m_count):
            var ooff = out.offset() + (batch_cell + i * n_count) * itemsize
            _zero_row_real[dt](out_ptr, ooff, n_count, itemsize)
            _row_accum_real[dt](
                a_ptr,
                abase + i * a_i,
                a_k,
                b_ptr,
                bbase,
                b_k,
                b_j,
                k_count,
                n_count,
                out_ptr,
                ooff,
                itemsize,
            )
        batch_cell += m_count * n_count
        if batch_ndim > 0:
            _ = _advance(index, batch, batch_ndim)
    _ = a.size()
    _ = b.size()
    _ = out.size()


def _matmul_complex[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_batch_strides: List[Int],
    imm b_batch_strides: List[Int],
    m_count: Int,
    n_count: Int,
    k_count: Int,
    a_i: Int,
    a_k: Int,
    b_k: Int,
    b_j: Int,
):
    var itemsize = a.itemsize()
    var batch_count = shape_size(batch)
    var batch_ndim = len(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var a_ptr = a.data_ptr()
    var b_ptr = b.data_ptr()
    var out_ptr = out.data_ptr()
    var batch_cell = 0
    for _ in range(batch_count):
        var abase = a.offset() + _offset_at(index, a_batch_strides, batch_ndim)
        var bbase = b.offset() + _offset_at(index, b_batch_strides, batch_ndim)
        for i in range(m_count):
            var ooff = out.offset() + (batch_cell + i * n_count) * itemsize
            _zero_row_complex[dt](out_ptr, ooff, n_count, itemsize)
            _row_accum_complex[dt](
                a_ptr,
                abase + i * a_i,
                a_k,
                b_ptr,
                bbase,
                b_k,
                b_j,
                k_count,
                n_count,
                out_ptr,
                ooff,
                itemsize,
            )
        batch_cell += m_count * n_count
        if batch_ndim > 0:
            _ = _advance(index, batch, batch_ndim)
    _ = a.size()
    _ = b.size()
    _ = out.size()


def _matmul_dispatch(
    code: DTypeCode,
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_batch_strides: List[Int],
    imm b_batch_strides: List[Int],
    m_count: Int,
    n_count: Int,
    k_count: Int,
    a_i: Int,
    a_k: Int,
    b_k: Int,
    b_j: Int,
) raises:
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _matmul_complex[dt](
                    a,
                    b,
                    out,
                    batch,
                    a_batch_strides,
                    b_batch_strides,
                    m_count,
                    n_count,
                    k_count,
                    a_i,
                    a_k,
                    b_k,
                    b_j,
                )
            else:
                _matmul_real[dt](
                    a,
                    b,
                    out,
                    batch,
                    a_batch_strides,
                    b_batch_strides,
                    m_count,
                    n_count,
                    k_count,
                    a_i,
                    a_k,
                    b_k,
                    b_j,
                )
            return
    raise Error("TypeError: unsupported dtype for matmul")


def _matmul_result_shape(
    imm batch: List[Int], m_count: Int, n_count: Int, drop_m: Bool, drop_n: Bool
) -> List[Int]:
    var shape = batch.copy()
    if not drop_m:
        shape.append(m_count)
    if not drop_n:
        shape.append(n_count)
    return shape^


def _check_matmul_out(
    imm target: NDArray,
    imm expected_core: List[Int],
    imm batch: List[Int],
    casting: CastingRule,
    compute_code: DTypeCode,
) raises:
    if not target.flags_writeable():
        raise Error("ValueError: output array is read-only")
    if not can_cast(compute_code, target.dtype().code, casting):
        _cast_ufunc_error(
            "output", DTypeDesc(compute_code), target.dtype(), casting
        )

    var core_rank = len(expected_core)
    if target.ndim() < core_rank:
        # NumPy aligns the available trailing axes against the core dims and
        # reports the first mismatch.
        var available = target.ndim()
        var expected_index = core_rank - available
        var out_dim = 1
        if available > 0:
            out_dim = target.shape(available - 1)
        var expected = expected_core[core_rank - 1]
        if expected_index >= 0 and available > 0:
            _matmul_out_core_error(0, out_dim, expected_core[0])
        _matmul_out_core_error(core_rank - 1, out_dim, expected)
    var offset = target.ndim() - core_rank
    for axis in range(core_rank):
        var actual = target.shape(offset + axis)
        var expected = expected_core[axis]
        if actual != expected:
            _matmul_out_core_error(axis, actual, expected)


def matmul(
    x1: NDArray,
    x2: NDArray,
    imm out: Optional[NDArray] = None,
    casting: String = "same_kind",
    dtype: Optional[DTypeDesc] = None,
) raises -> NDArray:
    """NumPy ``matmul(x1, x2, out=None, casting='same_kind', dtype=None)``."""
    if x1.ndim() == 0:
        _matmul_zero_dim_error(0)
    if x2.ndim() == 0:
        _matmul_zero_dim_error(1)

    var rule = CastingRule(0)
    comptime for i in range(5):
        comptime names = ("no", "equiv", "safe", "same_kind", "unsafe")
        if casting == names[i]:
            rule = CastingRule(UInt8(i))
    var matched = False
    comptime for i in range(5):
        comptime names = ("no", "equiv", "safe", "same_kind", "unsafe")
        if casting == names[i]:
            matched = True
    if not matched:
        raise Error(
            String(
                (
                    "ValueError: casting must be one of 'no', 'equiv', 'safe', "
                    "'same_kind', 'unsafe' (got '"
                ),
                casting,
                "')",
            )
        )

    var a_ndim = x1.ndim()
    var b_ndim = x2.ndim()
    var drop_m = a_ndim == 1
    var drop_n = b_ndim == 1

    var m_count = 1 if drop_m else x1.shape(a_ndim - 2)
    var k_a = x1.shape(a_ndim - 1)
    var n_count = 1 if drop_n else x2.shape(b_ndim - 1)
    var k_b = x2.shape(b_ndim - 2) if b_ndim >= 2 else x2.shape(0)
    if k_a != k_b:
        _matmul_dim_error(1, k_b, k_a, 0)

    var a_batch = _prefix_shape(x1, a_ndim - 2 if a_ndim >= 2 else 0)
    var b_batch = _prefix_shape(x2, b_ndim - 2 if b_ndim >= 2 else 0)
    var batch = try_broadcast_shapes(a_batch, b_batch)
    if not batch:
        _matmul_broadcast_error(x1, x2)
    var batch_shape = batch.value().copy()

    var compute_code = result_type(x1.dtype().code, x2.dtype().code)
    if dtype:
        compute_code = dtype.value().code

    # The casting rule governs the implicit input casts to the loop dtype even
    # when ``dtype`` is not given (NumPy's gufunc loop resolution).
    var compute_desc = DTypeDesc(compute_code)
    if not can_cast(x1.dtype().code, compute_code, rule):
        _cast_ufunc_error("input 0", x1.dtype(), compute_desc, rule)
    if not can_cast(x2.dtype().code, compute_code, rule):
        _cast_ufunc_error("input 1", x2.dtype(), compute_desc, rule)

    var expected_core = List[Int]()
    if not drop_m:
        expected_core.append(m_count)
    if not drop_n:
        expected_core.append(n_count)
    var result_shape = _matmul_result_shape(
        batch_shape, m_count, n_count, drop_m, drop_n
    )

    if out:
        _check_matmul_out(
            out.value(), expected_core, batch_shape, rule, compute_code
        )

    var a_work = _cast_work(x1, compute_code)
    var b_work = _cast_work(x2, compute_code)
    var temp = _empty_result(result_shape, compute_code)

    var a_batch_strides = _batch_strides(
        _prefix_shape(a_work, a_ndim - 2 if a_ndim >= 2 else 0),
        _prefix_strides(a_work, a_ndim - 2 if a_ndim >= 2 else 0),
        batch_shape,
    )
    var b_batch_strides = _batch_strides(
        _prefix_shape(b_work, b_ndim - 2 if b_ndim >= 2 else 0),
        _prefix_strides(b_work, b_ndim - 2 if b_ndim >= 2 else 0),
        batch_shape,
    )

    var a_i = 0 if drop_m else a_work.stride(a_ndim - 2)
    var a_k = a_work.stride(a_ndim - 1)
    var b_k = b_work.stride(b_ndim - 2) if b_ndim >= 2 else b_work.stride(0)
    var b_j = 0 if drop_n else b_work.stride(b_ndim - 1)

    _matmul_dispatch(
        compute_code,
        a_work,
        b_work,
        temp,
        batch_shape,
        a_batch_strides,
        b_batch_strides,
        m_count,
        n_count,
        k_a,
        a_i,
        a_k,
        b_k,
        b_j,
    )
    var result = temp^
    if out:
        copyto(out.value(), result, casting="unsafe")
        return out.value()
    return result^


# ---------------------------------------------------------------------------
# vecdot
# ---------------------------------------------------------------------------


def _remapped_arrow(imm shape: List[Int], axis: Int) -> String:
    var text = shape_text(shape)
    text += String("->(")
    var first = True
    for i in range(len(shape)):
        if i == axis:
            continue
        if not first:
            text += String(",")
        text += String(shape[i])
        first = False
    if len(shape) - 1 == 1:
        text += String(",")
    text += String(")")
    return text^


def _vecdot_broadcast_error(
    x1: NDArray, x2: NDArray, axis1: Int, axis2: Int
) raises:
    raise Error(
        String(
            (
                "ValueError: operands could not be broadcast together with "
                "remapped shapes [original->remapped]: "
            ),
            _remapped_arrow(_shape_of(x1), axis1),
            " ",
            _remapped_arrow(_shape_of(x2), axis2),
            "  and requested shape ()",
        )
    )


@always_inline
def _conj_complex[dt: DType](value: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    return ComplexSIMD[dt, 1](value.re, -value.im)


def _vecdot_real[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_batch_strides: List[Int],
    imm b_batch_strides: List[Int],
    axis_a: Int,
    axis_b: Int,
    k_count: Int,
):
    comptime itemsize = Int(size_of[dt]())
    var batch_ndim = len(batch)
    var batch_count = shape_size(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var a_ptr = a.data_ptr()
    var b_ptr = b.data_ptr()
    var out_ptr = out.data_ptr()
    var a_k = a.stride(axis_a)
    var b_k = b.stride(axis_b)
    for cell in range(batch_count):
        var abase = a.offset() + _offset_at(index, a_batch_strides, batch_ndim)
        var bbase = b.offset() + _offset_at(index, b_batch_strides, batch_ndim)
        var acc = Scalar[dt](0)
        for t in range(k_count):
            acc = AddOp.apply[dt](
                acc,
                MultiplyOp.apply[dt](
                    load_scalar[dt](a_ptr, abase + t * a_k),
                    load_scalar[dt](b_ptr, bbase + t * b_k),
                ),
            )
        store_scalar[dt](out_ptr, out.offset() + cell * itemsize, acc)
        if batch_ndim > 0:
            _ = _advance(index, batch, batch_ndim)
    _ = a.size()
    _ = b.size()
    _ = out.size()


def _vecdot_complex[
    dt: DType
](
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_batch_strides: List[Int],
    imm b_batch_strides: List[Int],
    axis_a: Int,
    axis_b: Int,
    k_count: Int,
):
    var itemsize = a.itemsize()
    var batch_ndim = len(batch)
    var batch_count = shape_size(batch)
    var index = List[Int](length=batch_ndim, fill=0)
    var a_ptr = a.data_ptr()
    var b_ptr = b.data_ptr()
    var out_ptr = out.data_ptr()
    var a_k = a.stride(axis_a)
    var b_k = b.stride(axis_b)
    var identity = ComplexSIMD[dt, 1](Scalar[dt](0), Scalar[dt](0))
    for cell in range(batch_count):
        var abase = a.offset() + _offset_at(index, a_batch_strides, batch_ndim)
        var bbase = b.offset() + _offset_at(index, b_batch_strides, batch_ndim)
        var acc = identity
        for t in range(k_count):
            acc = AddOp.apply_complex[dt](
                acc,
                MultiplyOp.apply_complex[dt](
                    _conj_complex(
                        load_complex_scalar[dt](a_ptr, abase + t * a_k)
                    ),
                    load_complex_scalar[dt](b_ptr, bbase + t * b_k),
                ),
            )
        store_complex_scalar[dt](out_ptr, out.offset() + cell * itemsize, acc)
        if batch_ndim > 0:
            _ = _advance(index, batch, batch_ndim)
    _ = a.size()
    _ = b.size()
    _ = out.size()


def _vecdot_dispatch(
    code: DTypeCode,
    a: NDArray,
    b: NDArray,
    mut out: NDArray,
    imm batch: List[Int],
    imm a_batch_strides: List[Int],
    imm b_batch_strides: List[Int],
    axis_a: Int,
    axis_b: Int,
    k_count: Int,
) raises:
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _vecdot_complex[dt](
                    a,
                    b,
                    out,
                    batch,
                    a_batch_strides,
                    b_batch_strides,
                    axis_a,
                    axis_b,
                    k_count,
                )
            else:
                _vecdot_real[dt](
                    a,
                    b,
                    out,
                    batch,
                    a_batch_strides,
                    b_batch_strides,
                    axis_a,
                    axis_b,
                    k_count,
                )
            return
    raise Error("TypeError: unsupported dtype for vecdot")


def vecdot(x1: NDArray, x2: NDArray, axis: Int = -1) raises -> NDArray:
    """NumPy ``vecdot(x1, x2, axis=-1)`` (conjugates ``x1`` for complex)."""
    if x1.ndim() == 0:
        raise Error(
            "ValueError: vecdot: Input operand 0 does not have enough "
            "dimensions (has 0, gufunc core with signature (n),(n)->() "
            "requires 1)"
        )
    if x2.ndim() == 0:
        raise Error(
            "ValueError: vecdot: Input operand 1 does not have enough "
            "dimensions (has 0, gufunc core with signature (n),(n)->() "
            "requires 1)"
        )
    var ax1 = normalize_axis(axis, x1.ndim())
    var ax2 = normalize_axis(axis, x2.ndim())
    if x1.shape(ax1) != x2.shape(ax2):
        raise Error(
            String(
                (
                    "ValueError: vecdot: Input operand 1 has a mismatch in its "
                    "core dimension 0, with gufunc signature (n),(n)->() (size "
                ),
                x2.shape(ax2),
                " is different from ",
                x1.shape(ax1),
                ")",
            )
        )

    var a_outer_shape = List[Int]()
    var a_outer_strides = List[Int]()
    var b_outer_shape = List[Int]()
    var b_outer_strides = List[Int]()
    for i in range(x1.ndim()):
        if i != ax1:
            a_outer_shape.append(x1.shape(i))
            a_outer_strides.append(x1.stride(i))
    for i in range(x2.ndim()):
        if i != ax2:
            b_outer_shape.append(x2.shape(i))
            b_outer_strides.append(x2.stride(i))

    var batch = try_broadcast_shapes(a_outer_shape, b_outer_shape)
    if not batch:
        _vecdot_broadcast_error(x1, x2, ax1, ax2)
    var batch_shape = batch.value().copy()

    var code = result_type(x1.dtype().code, x2.dtype().code)
    var a_work = _cast_work(x1, code)
    var b_work = _cast_work(x2, code)
    var out = _empty_result(batch_shape, code)
    var a_batch_strides = _batch_strides(
        a_outer_shape, a_outer_strides, batch_shape
    )
    var b_batch_strides = _batch_strides(
        b_outer_shape, b_outer_strides, batch_shape
    )
    _vecdot_dispatch(
        code,
        a_work,
        b_work,
        out,
        batch_shape,
        a_batch_strides,
        b_batch_strides,
        ax1,
        ax2,
        x1.shape(ax1),
    )
    return out^


# ---------------------------------------------------------------------------
# trace
# ---------------------------------------------------------------------------


def trace(
    a: NDArray,
    offset: Int = 0,
    axis1: Int = 0,
    axis2: Int = 1,
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
) raises -> NDArray:
    """NumPy ``trace(a, offset=0, axis1=0, axis2=1, dtype=None, out=None)``."""
    var diag = _shape_diagonal(a, offset, axis1, axis2)
    return _reduce_sum(diag, -1, dtype, out, False, None, None)
