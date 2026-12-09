"""Broadcasting and elementwise iteration primitives (Step 07).

This module owns the mechanics that every ufunc shares:

* :func:`broadcast_shapes` / :func:`try_broadcast_shapes` implement NumPy's
  right-aligned shape broadcast rule (including empty shapes and 0-D
  operands) and the exact ``ValueError`` text,
* :class:`BroadcastPlan` stores the broadcast/loop shape plus *effective byte
  strides* for both inputs and the output; prepended axes and stretched
  length-1 axes get stride 0,
* :func:`run_real`, :func:`run_bool`, :func:`run_complex`,
  :func:`run_bool_complex`, :func:`run_mixed_bool` execute a monomorphized
  elementwise kernel over that plan.

The runners have no per-element dtype dispatch: the caller selects the kernel
instantiation once from the resolved dtype.  Three execution shapes are used:

* an innermost contiguous run handles the common C-contiguous case with a
  power-of-two SIMD body and a scalar tail,
* scalar (0-D / stride-0) operands are splatted inside that SIMD body,
* all other layouts walk a mixed-radix odometer over the outer axes; the
  innermost axis still runs as a tight loop (stride-aware).

A ``where`` mask switches the runner to a masked odometer: only elements whose
mask byte is non-zero are stored, so untouched ``out`` elements keep their
previous value.
"""

from std.collections import List
from std.complex import ComplexSIMD
from std.memory import Pointer
from std.sys import align_of

from mojito.array import NDArray
from mojito.dtype import ITEMSIZE, STORAGE, N_DTYPES, DTypeCode
from mojito.scalar import (
    load_complex_scalar,
    load_scalar,
    store_complex_scalar,
    store_scalar,
)

# ---------------------------------------------------------------------------
# Shape helpers
# ---------------------------------------------------------------------------


def shape_text(imm shape: List[Int]) -> String:
    """Format a shape exactly like NumPy's broadcast errors (``(2,3)``)."""
    var text = String("(")
    for axis in range(len(shape)):
        if axis > 0:
            text += String(",")
        text += String(shape[axis])
    if len(shape) == 1:
        text += String(",")
    text += String(")")
    return text^


def shapes_text(imm shapes: List[List[Int]]) -> String:
    """Space-joined operand shapes (NumPy adds a trailing space itself)."""
    var text = String()
    for i in range(len(shapes)):
        if i > 0:
            text += String(" ")
        text += shape_text(shapes[i])
    return text^


def try_broadcast_shapes(
    imm a: List[Int], imm b: List[Int]
) -> Optional[List[Int]]:
    """NumPy broadcast of two shapes; ``None`` when incompatible."""
    var ndim = max(len(a), len(b))
    var result = List[Int](length=ndim, fill=1)
    var a_start = ndim - len(a)
    var b_start = ndim - len(b)
    for axis in range(ndim):
        var a_axis = axis - a_start
        var b_axis = axis - b_start
        var a_dim = 1
        var b_dim = 1
        if a_axis >= 0:
            a_dim = a[a_axis]
        if b_axis >= 0:
            b_dim = b[b_axis]
        if a_dim == b_dim:
            result[axis] = a_dim
        elif a_dim == 1:
            result[axis] = b_dim
        elif b_dim == 1:
            result[axis] = a_dim
        else:
            return None
    return result^


def broadcast_shapes(imm a: List[Int], imm b: List[Int]) raises -> List[Int]:
    """Broadcast two shapes, raising NumPy's exact two-operand message."""
    var result = try_broadcast_shapes(a, b)
    if not result:
        raise Error(
            String(
                (
                    "ValueError: operands could not be broadcast together with "
                    "shapes "
                ),
                shape_text(a),
                " ",
                shape_text(b),
                " ",
            )
        )
    return result.value().copy()


def array_shape(array: NDArray) -> List[Int]:
    """Copy an array's shape into a ``List[Int]``."""
    var shape = List[Int](length=array.ndim(), fill=0)
    for axis in range(array.ndim()):
        shape[axis] = array.shape(axis)
    return shape^


def array_strides(array: NDArray) -> List[Int]:
    """Copy an array's byte strides into a ``List[Int]``."""
    var strides = List[Int](length=array.ndim(), fill=0)
    for axis in range(array.ndim()):
        strides[axis] = array.stride(axis)
    return strides^


def effective_strides(
    imm shape: List[Int], imm strides: List[Int], imm loop_shape: List[Int]
) -> List[Int]:
    """Broadcast byte strides aligned to ``loop_shape``.

    Prepended axes and length-1 stretched axes get stride 0, matching NumPy's
    ``PyArray_MultiplyList``/``broadcast_strides`` behavior.
    """
    var ndim = len(loop_shape)
    var result = List[Int](length=ndim, fill=0)
    var start = ndim - len(shape)
    for axis in range(ndim):
        var src_axis = axis - start
        if src_axis < 0:
            result[axis] = 0
        elif shape[src_axis] == 1:
            result[axis] = 0
        else:
            result[axis] = strides[src_axis]
    return result^


def shape_size(imm shape: List[Int]) -> Int:
    var size = 1
    for axis in range(len(shape)):
        size *= shape[axis]
    return size


# ---------------------------------------------------------------------------
# Broadcast plan
# ---------------------------------------------------------------------------


struct BroadcastPlan(Movable):
    """Loop shape plus effective byte strides for all operands."""

    var shape: List[Int]
    var strides_a: List[Int]
    var strides_b: List[Int]
    var strides_out: List[Int]
    var strides_mask: List[Int]
    var ndim: Int
    var size: Int

    def __init__(
        out self,
        imm shape: List[Int],
        imm strides_a: List[Int],
        imm strides_b: List[Int],
        imm strides_out: List[Int],
        imm strides_mask: List[Int],
    ):
        self.shape = shape.copy()
        self.strides_a = strides_a.copy()
        self.strides_b = strides_b.copy()
        self.strides_out = strides_out.copy()
        self.strides_mask = strides_mask.copy()
        self.ndim = len(shape)
        self.size = shape_size(shape)


# ---------------------------------------------------------------------------
# Kernel traits
# ---------------------------------------------------------------------------


trait SameOp:
    """Elementwise kernel producing the same dtype as the inputs."""

    comptime VECTORIZABLE: Bool

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) raises -> Scalar[dt]:
        ...

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) raises -> SIMD[dt, width]:
        ...

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) raises -> ComplexSIMD[
        dt, 1
    ]:
        ...


trait PredicateOp:
    """Elementwise predicate producing a bool for each element."""

    comptime VECTORIZABLE: Bool

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) raises -> Bool:
        ...

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) raises -> SIMD[DType.bool, width]:
        ...

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) raises -> Bool:
        ...


trait MixedPredicateOp:
    """Predicate taking two different real input dtypes (int64/uint64)."""

    @staticmethod
    def apply_mixed[
        dt0: DType, dt1: DType
    ](a: Scalar[dt0], b: Scalar[dt1]) raises -> Bool:
        ...


trait UnaryOp:
    """One-operand kernel producing the same dtype as its input."""

    comptime VECTORIZABLE: Bool

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) raises -> Scalar[dt]:
        ...

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) raises -> SIMD[dt, width]:
        ...

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1]) raises -> ComplexSIMD[dt, 1]:
        ...


trait UnaryPredicateOp:
    """One-operand predicate producing one bool per element."""

    comptime VECTORIZABLE: Bool

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) raises -> Bool:
        ...

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) raises -> SIMD[DType.bool, width]:
        ...

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) raises -> Bool:
        ...


trait ComplexToRealOp:
    """One-operand complex kernel producing a real scalar."""

    @staticmethod
    def apply[dt: DType](a: ComplexSIMD[dt, 1]) raises -> Scalar[dt]:
        ...


# ---------------------------------------------------------------------------
# Small offset / odometer helpers
# ---------------------------------------------------------------------------


@always_inline
def _offset_at(
    base: Int, imm index: List[Int], imm strides: List[Int], ndim: Int
) -> Int:
    var offset = base
    for axis in range(ndim):
        var coordinate = index[axis]
        if coordinate != 0:
            offset += coordinate * strides[axis]
    return offset


@always_inline
def _advance(mut index: List[Int], imm shape: List[Int], ndim: Int) -> Bool:
    """Increment the odometer; return False when it wrapped (loop done)."""
    var axis = ndim - 1
    while axis >= 0:
        index[axis] += 1
        if index[axis] < shape[axis]:
            return True
        index[axis] = 0
        axis -= 1
    return False


# ---------------------------------------------------------------------------
# Real kernel runner
# ---------------------------------------------------------------------------


@always_inline
def _run_real_scalar[
    code: Int, Op: SameOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_off: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
) raises:
    comptime dt = STORAGE[code]
    var a = load_scalar[dt](a_ptr, a_off)
    var b = load_scalar[dt](b_ptr, b_off)
    store_scalar[dt](out_ptr, out_off, Op.apply[dt](a, b))


@always_inline
def _run_real_2d_tiled[
    code: Int, Op: SameOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    n0: Int,
    n1: Int,
    as0: Int,
    as1: Int,
    bs0: Int,
    bs1: Int,
    os0: Int,
    os1: Int,
) raises:
    """Cache-blocked 2-D kernel for ``contiguous + transposed`` operands.

    When one input is row-contiguous and the other is its transpose
    (``a + a.T``), the generic runner walks the transposed operand with an
    8 KiB element stride, touching a fresh cache line and page per element.
    Processing 32x32 tiles keeps the 32 active lines of the transposed
    operand in L1 across the whole tile, so every line is consumed fully.
    """
    comptime dt = STORAGE[code]
    comptime TILE = 64
    var i0 = 0
    while i0 < n0:
        var i1 = min(i0 + TILE, n0)
        var j0 = 0
        while j0 < n1:
            var j1 = min(j0 + TILE, n1)
            var i = i0
            while i < i1:
                var a_off = i * as0 + j0 * as1
                var b_off = i * bs0 + j0 * bs1
                var o_off = i * os0 + j0 * os1
                var j = j0
                while j < j1:
                    var av = load_scalar[dt](a_ptr, a_off)
                    var bv = load_scalar[dt](b_ptr, b_off)
                    store_scalar[dt](out_ptr, o_off, Op.apply[dt](av, bv))
                    a_off += as1
                    b_off += bs1
                    o_off += os1
                    j += 1
                i += 1
            j0 += TILE
        i0 += TILE


@always_inline
def _run_real_inner[
    code: Int, Op: SameOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    a_stride: Int,
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_off: Int,
    b_stride: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
    out_stride: Int,
    count: Int,
) raises:
    """Tight innermost loop; SIMD when the strides are contiguous/splat."""
    comptime dt = STORAGE[code]
    comptime itemsize = Int(ITEMSIZE[code])
    # NumPy's AVX2 loops process 32 bytes per iteration (4 doubles, 8
    # floats, ...).  Matching that split matters for operations whose result
    # depends on which operand wins a tie (maximum/fmax and signed zeros).
    comptime width = 32 // itemsize
    if count <= 0:
        return

    comptime if Op.VECTORIZABLE:
        if (
            out_stride == itemsize
            and (a_stride == itemsize or a_stride == 0)
            and (b_stride == itemsize or b_stride == 0)
            and (a_stride == 0 or (Int(a_ptr) + a_off) % align_of[dt]() == 0)
            and (b_stride == 0 or (Int(b_ptr) + b_off) % align_of[dt]() == 0)
            and (Int(out_ptr) + out_off) % align_of[dt]() == 0
        ):
            var ap = a_ptr.unsafe_bitcast[Scalar[dt]]()
            var bp = b_ptr.unsafe_bitcast[Scalar[dt]]()
            var op = out_ptr.unsafe_bitcast[Scalar[dt]]()
            var i = 0
            var vector_end = count - (count % width)
            while i < vector_end:
                var av: SIMD[dt, width]
                if a_stride == 0:
                    av = SIMD[dt, width](load_scalar[dt](a_ptr, a_off))
                else:
                    av = ap.unsafe_load[width=width](a_off // itemsize + i)
                var bv: SIMD[dt, width]
                if b_stride == 0:
                    bv = SIMD[dt, width](load_scalar[dt](b_ptr, b_off))
                else:
                    bv = bp.unsafe_load[width=width](b_off // itemsize + i)
                var result = Op.apply_vec[dt, width](av, bv)
                op.unsafe_store[width=width](out_off // itemsize + i, result)
                i += width
            while i < count:
                var ao = a_off + i * a_stride
                var bo = b_off + i * b_stride
                var oo = out_off + i * out_stride
                var av = load_scalar[dt](a_ptr, ao)
                var bv = load_scalar[dt](b_ptr, bo)
                store_scalar[dt](out_ptr, oo, Op.apply[dt](av, bv))
                i += 1
            return

    var i = 0
    while i < count:
        var ao = a_off + i * a_stride
        var bo = b_off + i * b_stride
        var oo = out_off + i * out_stride
        var av = load_scalar[dt](a_ptr, ao)
        var bv = load_scalar[dt](b_ptr, bo)
        store_scalar[dt](out_ptr, oo, Op.apply[dt](av, bv))
        i += 1


def run_real[
    code: Int, Op: SameOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Run a real same-dtype kernel over ``plan``."""
    var ndim = plan.ndim
    var size = plan.size
    if size == 0:
        return
    if ndim == 0:
        _run_real_scalar[code, Op](a_ptr, 0, b_ptr, 0, out_ptr, 0)
        return

    if has_mask:
        var index = List[Int](length=ndim, fill=0)
        for _ in range(size):
            var a_off = _offset_at(0, index, plan.strides_a, ndim)
            var b_off = _offset_at(0, index, plan.strides_b, ndim)
            var out_off = _offset_at(0, index, plan.strides_out, ndim)
            var mask_off = _offset_at(0, index, plan.strides_mask, ndim)
            if mask_ptr.unsafe_load(mask_off) != UInt8(0):
                _run_real_scalar[code, Op](
                    a_ptr, a_off, b_ptr, b_off, out_ptr, out_off
                )
            _ = _advance(index, plan.shape, ndim)
        return

    var inner = plan.shape[ndim - 1]
    var a_inner = plan.strides_a[ndim - 1]
    var b_inner = plan.strides_b[ndim - 1]
    var out_inner = plan.strides_out[ndim - 1]
    comptime itemsize = Int(ITEMSIZE[code])
    if (
        ndim == 2
        and plan.shape[0] >= 32
        and plan.shape[1] >= 32
        and plan.strides_a[1] == itemsize
        and plan.strides_b[0] == itemsize
        and plan.strides_b[1] != itemsize
        and plan.strides_out[1] == itemsize
        and plan.strides_a[0] > 0
        and plan.strides_b[0] > 0
        and plan.strides_b[1] > 0
        and plan.strides_out[0] > 0
        and Int(a_ptr) != Int(out_ptr)
        and Int(b_ptr) != Int(out_ptr)
    ):
        _run_real_2d_tiled[code, Op](
            a_ptr,
            b_ptr,
            out_ptr,
            plan.shape[0],
            plan.shape[1],
            plan.strides_a[0],
            plan.strides_a[1],
            plan.strides_b[0],
            plan.strides_b[1],
            plan.strides_out[0],
            plan.strides_out[1],
        )
        return

    if ndim == 1:
        _run_real_inner[code, Op](
            a_ptr,
            0,
            a_inner,
            b_ptr,
            0,
            b_inner,
            out_ptr,
            0,
            out_inner,
            inner,
        )
        return

    var outer_ndim = ndim - 1
    var index = List[Int](length=outer_ndim, fill=0)
    var outer_count = size // max(inner, 1)
    for _ in range(outer_count):
        var a_off = _offset_at(0, index, plan.strides_a, outer_ndim)
        var b_off = _offset_at(0, index, plan.strides_b, outer_ndim)
        var out_off = _offset_at(0, index, plan.strides_out, outer_ndim)
        _run_real_inner[code, Op](
            a_ptr,
            a_off,
            a_inner,
            b_ptr,
            b_off,
            b_inner,
            out_ptr,
            out_off,
            out_inner,
            inner,
        )
        _ = _advance(index, plan.shape, outer_ndim)


# ---------------------------------------------------------------------------
# Real -> bool kernel runner
# ---------------------------------------------------------------------------


@always_inline
def _run_bool_scalar[
    code: Int, Op: PredicateOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_off: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
) raises:
    comptime dt = STORAGE[code]
    var a = load_scalar[dt](a_ptr, a_off)
    var b = load_scalar[dt](b_ptr, b_off)
    var value = Op.apply[dt](a, b)
    out_ptr.unsafe_store(out_off, UInt8(1) if value else UInt8(0))


@always_inline
def _run_bool_inner[
    code: Int, Op: PredicateOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    a_stride: Int,
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_off: Int,
    b_stride: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
    count: Int,
) raises:
    comptime dt = STORAGE[code]
    comptime itemsize = Int(ITEMSIZE[code])
    comptime width = 16
    if count <= 0:
        return

    comptime if Op.VECTORIZABLE:
        if (
            (a_stride == itemsize or a_stride == 0)
            and (b_stride == itemsize or b_stride == 0)
            and (a_stride == 0 or (Int(a_ptr) + a_off) % align_of[dt]() == 0)
            and (b_stride == 0 or (Int(b_ptr) + b_off) % align_of[dt]() == 0)
        ):
            var ap = a_ptr.unsafe_bitcast[Scalar[dt]]()
            var bp = b_ptr.unsafe_bitcast[Scalar[dt]]()
            var i = 0
            var vector_end = count - (count % width)
            while i < vector_end:
                var av: SIMD[dt, width]
                if a_stride == 0:
                    av = SIMD[dt, width](load_scalar[dt](a_ptr, a_off))
                else:
                    av = ap.unsafe_load[width=width](a_off // itemsize + i)
                var bv: SIMD[dt, width]
                if b_stride == 0:
                    bv = SIMD[dt, width](load_scalar[dt](b_ptr, b_off))
                else:
                    bv = bp.unsafe_load[width=width](b_off // itemsize + i)
                var result = Op.apply_vec[dt, width](av, bv)
                out_ptr.unsafe_store[width=width](
                    out_off + i, result.cast[DType.uint8]()
                )
                i += width
            while i < count:
                var av = load_scalar[dt](a_ptr, a_off + i * a_stride)
                var bv = load_scalar[dt](b_ptr, b_off + i * b_stride)
                var flag = Op.apply[dt](av, bv)
                out_ptr.unsafe_store(
                    out_off + i, UInt8(1) if flag else UInt8(0)
                )
                i += 1
            return

    var i = 0
    while i < count:
        var av = load_scalar[dt](a_ptr, a_off + i * a_stride)
        var bv = load_scalar[dt](b_ptr, b_off + i * b_stride)
        var flag = Op.apply[dt](av, bv)
        out_ptr.unsafe_store(out_off + i, UInt8(1) if flag else UInt8(0))
        i += 1


def run_bool[
    code: Int, Op: PredicateOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Run a real -> bool kernel over ``plan``; output is 1 byte/element."""
    var ndim = plan.ndim
    var size = plan.size
    if size == 0:
        return
    if ndim == 0:
        _run_bool_scalar[code, Op](a_ptr, 0, b_ptr, 0, out_ptr, 0)
        return

    if has_mask:
        var index = List[Int](length=ndim, fill=0)
        for _ in range(size):
            var a_off = _offset_at(0, index, plan.strides_a, ndim)
            var b_off = _offset_at(0, index, plan.strides_b, ndim)
            var out_off = _offset_at(0, index, plan.strides_out, ndim)
            var mask_off = _offset_at(0, index, plan.strides_mask, ndim)
            if mask_ptr.unsafe_load(mask_off) != UInt8(0):
                _run_bool_scalar[code, Op](
                    a_ptr, a_off, b_ptr, b_off, out_ptr, out_off
                )
            _ = _advance(index, plan.shape, ndim)
        return

    var inner = plan.shape[ndim - 1]
    var a_inner = plan.strides_a[ndim - 1]
    var b_inner = plan.strides_b[ndim - 1]
    if ndim == 1:
        _run_bool_inner[code, Op](
            a_ptr, 0, a_inner, b_ptr, 0, b_inner, out_ptr, 0, inner
        )
        return

    var outer_ndim = ndim - 1
    var index = List[Int](length=outer_ndim, fill=0)
    var outer_count = size // max(inner, 1)
    for _ in range(outer_count):
        var a_off = _offset_at(0, index, plan.strides_a, outer_ndim)
        var b_off = _offset_at(0, index, plan.strides_b, outer_ndim)
        var out_off = _offset_at(0, index, plan.strides_out, outer_ndim)
        _run_bool_inner[code, Op](
            a_ptr,
            a_off,
            a_inner,
            b_ptr,
            b_off,
            b_inner,
            out_ptr,
            out_off,
            inner,
        )
        _ = _advance(index, plan.shape, outer_ndim)


# ---------------------------------------------------------------------------
# Complex runners (component dtype float32 / float64)
# ---------------------------------------------------------------------------


@always_inline
def _run_complex_scalar[
    dt: DType, Op: SameOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_off: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
) raises:
    var a = load_complex_scalar[dt](a_ptr, a_off)
    var b = load_complex_scalar[dt](b_ptr, b_off)
    store_complex_scalar[dt](out_ptr, out_off, Op.apply_complex[dt](a, b))


@always_inline
def _run_bool_complex_scalar[
    dt: DType, Op: PredicateOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_off: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
) raises:
    var a = load_complex_scalar[dt](a_ptr, a_off)
    var b = load_complex_scalar[dt](b_ptr, b_off)
    var value = Op.apply_complex[dt](a, b)
    out_ptr.unsafe_store(out_off, UInt8(1) if value else UInt8(0))


def run_complex[
    dt: DType, Op: SameOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Scalar complex kernel over ``plan`` (complex SIMD is not required)."""
    var ndim = plan.ndim
    var size = plan.size
    if size == 0:
        return
    if ndim == 0:
        _run_complex_scalar[dt, Op](a_ptr, 0, b_ptr, 0, out_ptr, 0)
        return

    if has_mask:
        var index = List[Int](length=ndim, fill=0)
        for _ in range(size):
            var a_off = _offset_at(0, index, plan.strides_a, ndim)
            var b_off = _offset_at(0, index, plan.strides_b, ndim)
            var out_off = _offset_at(0, index, plan.strides_out, ndim)
            var mask_off = _offset_at(0, index, plan.strides_mask, ndim)
            if mask_ptr.unsafe_load(mask_off) != UInt8(0):
                _run_complex_scalar[dt, Op](
                    a_ptr, a_off, b_ptr, b_off, out_ptr, out_off
                )
            _ = _advance(index, plan.shape, ndim)
        return

    if ndim == 1:
        var a_inner = plan.strides_a[0]
        var b_inner = plan.strides_b[0]
        var out_inner = plan.strides_out[0]
        var i = 0
        var count = plan.shape[0]
        while i < count:
            _run_complex_scalar[dt, Op](
                a_ptr,
                i * a_inner,
                b_ptr,
                i * b_inner,
                out_ptr,
                i * out_inner,
            )
            i += 1
        return

    var index = List[Int](length=ndim, fill=0)
    for _ in range(size):
        var a_off = _offset_at(0, index, plan.strides_a, ndim)
        var b_off = _offset_at(0, index, plan.strides_b, ndim)
        var out_off = _offset_at(0, index, plan.strides_out, ndim)
        _run_complex_scalar[dt, Op](
            a_ptr, a_off, b_ptr, b_off, out_ptr, out_off
        )
        _ = _advance(index, plan.shape, ndim)


def run_bool_complex[
    dt: DType, Op: PredicateOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Scalar complex -> bool kernel over ``plan``."""
    var ndim = plan.ndim
    var size = plan.size
    if size == 0:
        return
    if ndim == 0:
        _run_bool_complex_scalar[dt, Op](a_ptr, 0, b_ptr, 0, out_ptr, 0)
        return

    if has_mask:
        var index = List[Int](length=ndim, fill=0)
        for _ in range(size):
            var a_off = _offset_at(0, index, plan.strides_a, ndim)
            var b_off = _offset_at(0, index, plan.strides_b, ndim)
            var out_off = _offset_at(0, index, plan.strides_out, ndim)
            var mask_off = _offset_at(0, index, plan.strides_mask, ndim)
            if mask_ptr.unsafe_load(mask_off) != UInt8(0):
                _run_bool_complex_scalar[dt, Op](
                    a_ptr, a_off, b_ptr, b_off, out_ptr, out_off
                )
            _ = _advance(index, plan.shape, ndim)
        return

    var index = List[Int](length=ndim, fill=0)
    for _ in range(size):
        var a_off = _offset_at(0, index, plan.strides_a, ndim)
        var b_off = _offset_at(0, index, plan.strides_b, ndim)
        var out_off = _offset_at(0, index, plan.strides_out, ndim)
        _run_bool_complex_scalar[dt, Op](
            a_ptr, a_off, b_ptr, b_off, out_ptr, out_off
        )
        _ = _advance(index, plan.shape, ndim)


# ---------------------------------------------------------------------------
# Mixed real -> bool runner (int64 <-> uint64 comparison domains)
# ---------------------------------------------------------------------------


def run_mixed_bool[
    code0: Int, code1: Int, Op: MixedPredicateOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    comptime dt0 = STORAGE[code0]
    comptime dt1 = STORAGE[code1]
    var ndim = plan.ndim
    var size = plan.size
    if size == 0:
        return

    var index = List[Int](length=max(ndim, 1), fill=0)
    for _ in range(size):
        var a_off = _offset_at(0, index, plan.strides_a, ndim)
        var b_off = _offset_at(0, index, plan.strides_b, ndim)
        var out_off = _offset_at(0, index, plan.strides_out, ndim)
        var write = True
        if has_mask:
            var mask_off = _offset_at(0, index, plan.strides_mask, ndim)
            write = mask_ptr.unsafe_load(mask_off) != UInt8(0)
        if write:
            var a = load_scalar[dt0](a_ptr, a_off)
            var b = load_scalar[dt1](b_ptr, b_off)
            var flag = Op.apply_mixed[dt0, dt1](a, b)
            out_ptr.unsafe_store(out_off, UInt8(1) if flag else UInt8(0))
        if ndim > 0:
            _ = _advance(index, plan.shape, ndim)


# ---------------------------------------------------------------------------
# Resolved-dtype dispatch (one branch, then a monomorphized kernel)
# ---------------------------------------------------------------------------


def dispatch_same[
    Op: SameOp
](
    code: Int,
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Dispatch once from the resolved dtype code to a monomorphized kernel."""
    comptime for i in range(N_DTYPES):
        if code == i:
            comptime if i < 12:
                run_real[i, Op](a_ptr, b_ptr, out_ptr, mask_ptr, has_mask, plan)
            elif i == 12:
                run_complex[DType.float32, Op](
                    a_ptr, b_ptr, out_ptr, mask_ptr, has_mask, plan
                )
            else:
                run_complex[DType.float64, Op](
                    a_ptr, b_ptr, out_ptr, mask_ptr, has_mask, plan
                )
            return
    raise Error("TypeError: invalid ufunc dtype code")


def dispatch_bool[
    Op: PredicateOp
](
    code: Int,
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    b_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Dispatch a real/complex predicate kernel on the resolved input dtype."""
    comptime for i in range(N_DTYPES):
        if code == i:
            comptime if i < 12:
                run_bool[i, Op](a_ptr, b_ptr, out_ptr, mask_ptr, has_mask, plan)
            elif i == 12:
                run_bool_complex[DType.float32, Op](
                    a_ptr, b_ptr, out_ptr, mask_ptr, has_mask, plan
                )
            else:
                run_bool_complex[DType.float64, Op](
                    a_ptr, b_ptr, out_ptr, mask_ptr, has_mask, plan
                )
            return
    raise Error("TypeError: invalid ufunc dtype code")


# ---------------------------------------------------------------------------
# Unary real kernel runner
# ---------------------------------------------------------------------------


@always_inline
def _run_unary_real_scalar[
    code: Int, Op: UnaryOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
) raises:
    comptime dt = STORAGE[code]
    var a = load_scalar[dt](a_ptr, a_off)
    store_scalar[dt](out_ptr, out_off, Op.apply[dt](a))


@always_inline
def _run_unary_real_inner[
    code: Int, Op: UnaryOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    a_stride: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
    out_stride: Int,
    count: Int,
) raises:
    """Tight innermost unary loop; SIMD when input/output are contiguous."""
    comptime dt = STORAGE[code]
    comptime itemsize = Int(ITEMSIZE[code])
    comptime width = 32 // itemsize
    if count <= 0:
        return

    comptime if Op.VECTORIZABLE:
        if (
            out_stride == itemsize
            and (a_stride == itemsize or a_stride == 0)
            and (a_stride == 0 or (Int(a_ptr) + a_off) % align_of[dt]() == 0)
            and (Int(out_ptr) + out_off) % align_of[dt]() == 0
        ):
            var ap = a_ptr.unsafe_bitcast[Scalar[dt]]()
            var op = out_ptr.unsafe_bitcast[Scalar[dt]]()
            var i = 0
            var vector_end = count - (count % width)
            while i < vector_end:
                var av: SIMD[dt, width]
                if a_stride == 0:
                    av = SIMD[dt, width](load_scalar[dt](a_ptr, a_off))
                else:
                    av = ap.unsafe_load[width=width](a_off // itemsize + i)
                var result = Op.apply_vec[dt, width](av)
                op.unsafe_store[width=width](out_off // itemsize + i, result)
                i += width
            while i < count:
                var ao = a_off + i * a_stride
                var oo = out_off + i * out_stride
                store_scalar[dt](
                    out_ptr, oo, Op.apply[dt](load_scalar[dt](a_ptr, ao))
                )
                i += 1
            return

    var i = 0
    while i < count:
        var ao = a_off + i * a_stride
        var oo = out_off + i * out_stride
        store_scalar[dt](out_ptr, oo, Op.apply[dt](load_scalar[dt](a_ptr, ao)))
        i += 1


def run_unary_real[
    code: Int, Op: UnaryOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Run a unary real kernel over ``plan``."""
    var ndim = plan.ndim
    var size = plan.size
    if size == 0:
        return
    if ndim == 0:
        _run_unary_real_scalar[code, Op](a_ptr, 0, out_ptr, 0)
        return

    if has_mask:
        var index = List[Int](length=ndim, fill=0)
        for _ in range(size):
            var a_off = _offset_at(0, index, plan.strides_a, ndim)
            var out_off = _offset_at(0, index, plan.strides_out, ndim)
            var mask_off = _offset_at(0, index, plan.strides_mask, ndim)
            if mask_ptr.unsafe_load(mask_off) != UInt8(0):
                _run_unary_real_scalar[code, Op](a_ptr, a_off, out_ptr, out_off)
            _ = _advance(index, plan.shape, ndim)
        return

    var inner = plan.shape[ndim - 1]
    var a_inner = plan.strides_a[ndim - 1]
    var out_inner = plan.strides_out[ndim - 1]
    if ndim == 1:
        _run_unary_real_inner[code, Op](
            a_ptr, 0, a_inner, out_ptr, 0, out_inner, inner
        )
        return

    var outer_ndim = ndim - 1
    var index = List[Int](length=outer_ndim, fill=0)
    var outer_count = size // max(inner, 1)
    for _ in range(outer_count):
        var a_off = _offset_at(0, index, plan.strides_a, outer_ndim)
        var out_off = _offset_at(0, index, plan.strides_out, outer_ndim)
        _run_unary_real_inner[code, Op](
            a_ptr, a_off, a_inner, out_ptr, out_off, out_inner, inner
        )
        _ = _advance(index, plan.shape, outer_ndim)


# ---------------------------------------------------------------------------
# Unary real -> bool kernel runner
# ---------------------------------------------------------------------------


@always_inline
def _run_unary_bool_scalar[
    code: Int, Op: UnaryPredicateOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
) raises:
    comptime dt = STORAGE[code]
    var a = load_scalar[dt](a_ptr, a_off)
    var value = Op.apply[dt](a)
    out_ptr.unsafe_store(out_off, UInt8(1) if value else UInt8(0))


@always_inline
def _run_unary_bool_inner[
    code: Int, Op: UnaryPredicateOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    a_stride: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
    out_stride: Int,
    count: Int,
) raises:
    comptime dt = STORAGE[code]
    comptime itemsize = Int(ITEMSIZE[code])
    comptime width = 16
    if count <= 0:
        return

    comptime if Op.VECTORIZABLE:
        if (
            out_stride == 1
            and (a_stride == itemsize or a_stride == 0)
            and (a_stride == 0 or (Int(a_ptr) + a_off) % align_of[dt]() == 0)
        ):
            var ap = a_ptr.unsafe_bitcast[Scalar[dt]]()
            var i = 0
            var vector_end = count - (count % width)
            while i < vector_end:
                var av: SIMD[dt, width]
                if a_stride == 0:
                    av = SIMD[dt, width](load_scalar[dt](a_ptr, a_off))
                else:
                    av = ap.unsafe_load[width=width](a_off // itemsize + i)
                var result = Op.apply_vec[dt, width](av)
                out_ptr.unsafe_store[width=width](
                    out_off + i, result.cast[DType.uint8]()
                )
                i += width
            while i < count:
                var av = load_scalar[dt](a_ptr, a_off + i * a_stride)
                out_ptr.unsafe_store(
                    out_off + i * out_stride,
                    UInt8(1) if Op.apply[dt](av) else UInt8(0),
                )
                i += 1
            return

    var i = 0
    while i < count:
        var av = load_scalar[dt](a_ptr, a_off + i * a_stride)
        out_ptr.unsafe_store(
            out_off + i * out_stride, UInt8(1) if Op.apply[dt](av) else UInt8(0)
        )
        i += 1


def run_unary_bool[
    code: Int, Op: UnaryPredicateOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Run a unary real -> bool kernel over ``plan``."""
    var ndim = plan.ndim
    var size = plan.size
    if size == 0:
        return
    if ndim == 0:
        _run_unary_bool_scalar[code, Op](a_ptr, 0, out_ptr, 0)
        return

    if has_mask:
        var index = List[Int](length=ndim, fill=0)
        for _ in range(size):
            var a_off = _offset_at(0, index, plan.strides_a, ndim)
            var out_off = _offset_at(0, index, plan.strides_out, ndim)
            var mask_off = _offset_at(0, index, plan.strides_mask, ndim)
            if mask_ptr.unsafe_load(mask_off) != UInt8(0):
                _run_unary_bool_scalar[code, Op](a_ptr, a_off, out_ptr, out_off)
            _ = _advance(index, plan.shape, ndim)
        return

    var inner = plan.shape[ndim - 1]
    var a_inner = plan.strides_a[ndim - 1]
    var out_inner = plan.strides_out[ndim - 1]
    if ndim == 1:
        _run_unary_bool_inner[code, Op](
            a_ptr, 0, a_inner, out_ptr, 0, out_inner, inner
        )
        return

    var outer_ndim = ndim - 1
    var index = List[Int](length=outer_ndim, fill=0)
    var outer_count = size // max(inner, 1)
    for _ in range(outer_count):
        var a_off = _offset_at(0, index, plan.strides_a, outer_ndim)
        var out_off = _offset_at(0, index, plan.strides_out, outer_ndim)
        _run_unary_bool_inner[code, Op](
            a_ptr, a_off, a_inner, out_ptr, out_off, out_inner, inner
        )
        _ = _advance(index, plan.shape, outer_ndim)


# ---------------------------------------------------------------------------
# Unary complex kernel runner
# ---------------------------------------------------------------------------


@always_inline
def _run_unary_complex_scalar[
    dt: DType, Op: UnaryOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
) raises:
    var a = load_complex_scalar[dt](a_ptr, a_off)
    store_complex_scalar[dt](out_ptr, out_off, Op.apply_complex[dt](a))


def run_unary_complex[
    dt: DType, Op: UnaryOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Scalar complex kernel over ``plan``."""
    var ndim = plan.ndim
    var size = plan.size
    if size == 0:
        return
    if ndim == 0:
        _run_unary_complex_scalar[dt, Op](a_ptr, 0, out_ptr, 0)
        return

    if has_mask:
        var index = List[Int](length=ndim, fill=0)
        for _ in range(size):
            var a_off = _offset_at(0, index, plan.strides_a, ndim)
            var out_off = _offset_at(0, index, plan.strides_out, ndim)
            var mask_off = _offset_at(0, index, plan.strides_mask, ndim)
            if mask_ptr.unsafe_load(mask_off) != UInt8(0):
                _run_unary_complex_scalar[dt, Op](
                    a_ptr, a_off, out_ptr, out_off
                )
            _ = _advance(index, plan.shape, ndim)
        return

    var index = List[Int](length=ndim, fill=0)
    for _ in range(size):
        var a_off = _offset_at(0, index, plan.strides_a, ndim)
        var out_off = _offset_at(0, index, plan.strides_out, ndim)
        _run_unary_complex_scalar[dt, Op](a_ptr, a_off, out_ptr, out_off)
        _ = _advance(index, plan.shape, ndim)


# ---------------------------------------------------------------------------
# Unary complex -> bool kernel runner
# ---------------------------------------------------------------------------


@always_inline
def _run_unary_bool_complex_scalar[
    dt: DType, Op: UnaryPredicateOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
) raises:
    var a = load_complex_scalar[dt](a_ptr, a_off)
    var value = Op.apply_complex[dt](a)
    out_ptr.unsafe_store(out_off, UInt8(1) if value else UInt8(0))


def run_unary_bool_complex[
    dt: DType, Op: UnaryPredicateOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Scalar complex -> bool kernel over ``plan``."""
    var ndim = plan.ndim
    var size = plan.size
    if size == 0:
        return
    if ndim == 0:
        _run_unary_bool_complex_scalar[dt, Op](a_ptr, 0, out_ptr, 0)
        return

    if has_mask:
        var index = List[Int](length=ndim, fill=0)
        for _ in range(size):
            var a_off = _offset_at(0, index, plan.strides_a, ndim)
            var out_off = _offset_at(0, index, plan.strides_out, ndim)
            var mask_off = _offset_at(0, index, plan.strides_mask, ndim)
            if mask_ptr.unsafe_load(mask_off) != UInt8(0):
                _run_unary_bool_complex_scalar[dt, Op](
                    a_ptr, a_off, out_ptr, out_off
                )
            _ = _advance(index, plan.shape, ndim)
        return

    var index = List[Int](length=ndim, fill=0)
    for _ in range(size):
        var a_off = _offset_at(0, index, plan.strides_a, ndim)
        var out_off = _offset_at(0, index, plan.strides_out, ndim)
        _run_unary_bool_complex_scalar[dt, Op](a_ptr, a_off, out_ptr, out_off)
        _ = _advance(index, plan.shape, ndim)


# ---------------------------------------------------------------------------
# Unary complex -> real kernel runner
# ---------------------------------------------------------------------------


@always_inline
def _run_unary_complex_to_real_scalar[
    cdt: DType, rdt: DType, Op: ComplexToRealOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    a_off: Int,
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_off: Int,
) raises:
    var a = load_complex_scalar[cdt](a_ptr, a_off)
    store_scalar[rdt](out_ptr, out_off, Scalar[rdt](Op.apply[cdt](a)))


def run_unary_complex_to_real[
    cdt: DType, rdt: DType, Op: ComplexToRealOp
](
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Scalar complex -> real kernel over ``plan``."""
    var ndim = plan.ndim
    var size = plan.size
    if size == 0:
        return
    if ndim == 0:
        _run_unary_complex_to_real_scalar[cdt, rdt, Op](a_ptr, 0, out_ptr, 0)
        return

    if has_mask:
        var index = List[Int](length=ndim, fill=0)
        for _ in range(size):
            var a_off = _offset_at(0, index, plan.strides_a, ndim)
            var out_off = _offset_at(0, index, plan.strides_out, ndim)
            var mask_off = _offset_at(0, index, plan.strides_mask, ndim)
            if mask_ptr.unsafe_load(mask_off) != UInt8(0):
                _run_unary_complex_to_real_scalar[cdt, rdt, Op](
                    a_ptr, a_off, out_ptr, out_off
                )
            _ = _advance(index, plan.shape, ndim)
        return

    var index = List[Int](length=ndim, fill=0)
    for _ in range(size):
        var a_off = _offset_at(0, index, plan.strides_a, ndim)
        var out_off = _offset_at(0, index, plan.strides_out, ndim)
        _run_unary_complex_to_real_scalar[cdt, rdt, Op](
            a_ptr, a_off, out_ptr, out_off
        )
        _ = _advance(index, plan.shape, ndim)


# ---------------------------------------------------------------------------
# Unary resolved-dtype dispatch
# ---------------------------------------------------------------------------


def dispatch_unary_real[
    Op: UnaryOp
](
    code: Int,
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Dispatch a real unary kernel from the resolved dtype code."""
    comptime for i in range(12):
        if code == i:
            run_unary_real[i, Op](a_ptr, out_ptr, mask_ptr, has_mask, plan)
            return
    raise Error("TypeError: invalid unary real dtype code")


def dispatch_unary_complex[
    Op: UnaryOp
](
    code: Int,
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Dispatch a complex unary kernel from the resolved dtype code."""
    if code == 12:
        run_unary_complex[DType.float32, Op](
            a_ptr, out_ptr, mask_ptr, has_mask, plan
        )
        return
    if code == 13:
        run_unary_complex[DType.float64, Op](
            a_ptr, out_ptr, mask_ptr, has_mask, plan
        )
        return
    raise Error("TypeError: invalid unary complex dtype code")


def dispatch_unary_bool[
    Op: UnaryPredicateOp
](
    code: Int,
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Dispatch a real unary predicate from the resolved input dtype."""
    comptime for i in range(12):
        if code == i:
            run_unary_bool[i, Op](a_ptr, out_ptr, mask_ptr, has_mask, plan)
            return
    raise Error("TypeError: invalid unary predicate dtype code")


def dispatch_unary_bool_complex[
    Op: UnaryPredicateOp
](
    code: Int,
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Dispatch a complex unary predicate from the resolved input dtype."""
    if code == 12:
        run_unary_bool_complex[DType.float32, Op](
            a_ptr, out_ptr, mask_ptr, has_mask, plan
        )
        return
    if code == 13:
        run_unary_bool_complex[DType.float64, Op](
            a_ptr, out_ptr, mask_ptr, has_mask, plan
        )
        return
    raise Error("TypeError: invalid unary predicate dtype code")


def dispatch_unary_complex_to_real[
    Op: ComplexToRealOp
](
    in_code: Int,
    out_code: Int,
    a_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    has_mask: Bool,
    ref plan: BroadcastPlan,
) raises:
    """Dispatch ``complex64/128 -> float32/64`` from resolved codes."""
    if in_code == 12 and out_code == 10:
        run_unary_complex_to_real[DType.float32, DType.float32, Op](
            a_ptr, out_ptr, mask_ptr, has_mask, plan
        )
        return
    if in_code == 13 and out_code == 11:
        run_unary_complex_to_real[DType.float64, DType.float64, Op](
            a_ptr, out_ptr, mask_ptr, has_mask, plan
        )
        return
    raise Error("TypeError: invalid unary complex-to-real dtype codes")
