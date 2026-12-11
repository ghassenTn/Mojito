"""Reductions for mojito (Step 09).

Implements ``sum``, ``prod``, ``min``, ``max``, ``mean``, ``var``, ``std``,
``any``, ``all``, ``argmin`` and ``argmax`` with NumPy 2.5 semantics:

* ``axis`` may be ``None`` (all axes), a single ``Int`` (negative allowed) or a
  list/tuple of axes (negative allowed, duplicates rejected with NumPy's exact
  ``ValueError``); ``axis=()`` is a no-op reduction that still applies dtype
  promotion, ``initial`` and ``where``;
* ``keepdims``, ``out=`` (with NumPy's shape/writeability checks and unsafe
  output casts), ``where=`` and ``initial=`` for the operations that accept it;
* NumPy's exact reduction dtype rules (bool/int <= 32-bit widen to int64,
  unsigned to uint64, float16 float reductions accumulate in float32 but keep
  float16 results for mean, real float results for complex var/std, ...);
* pairwise summation for floating-point ``sum``/``mean`` matching NumPy's
  blocksize-128 algorithm, including the complex component interleaving;
* first-NaN-wins / lexicographic complex ``min``/``max``/``argmin``/``argmax``.

The generic strided odometer is used for arbitrary views.  Contiguous
last-axis integer reductions additionally take a SIMD fast path.
"""

from std.collections import List
from std.complex import ComplexSIMD
from std.math import sqrt as math_sqrt
from std.memory import Pointer, bitcast
from std.sys import align_of, simd_width_of, size_of

from mojito.array import NDArray, copyto
from mojito.dtype import (
    CastingRule,
    DTypeCode,
    DTypeDesc,
    N_DTYPES,
    STORAGE,
    can_cast,
    is_boolean,
    is_complex,
    is_float,
    is_integer,
    is_signed,
    is_unsigned,
)
from mojito.iteration import (
    array_shape,
    array_strides,
    effective_strides,
    shape_size,
)
from mojito.memory import keep_alive
from mojito.ufunc.unary import _libm_csqrt
from mojito.scalar import (
    ScalarValue,
    cast_raw,
    convert_fill,
    load_scalar,
    load_complex_scalar,
    load_scalar_value,
    store_scalar,
    store_scalar_value,
    store_complex_scalar,
)


# ---------------------------------------------------------------------------
# Small typed helpers
# ---------------------------------------------------------------------------


@always_inline
def _is_nan[dt: DType](value: Scalar[dt]) -> Bool:
    comptime if dt == DType.float16:
        var bits = bitcast[DType.uint16](value)
        return (bits & UInt16(0x7C00)) == UInt16(0x7C00) and (
            bits & UInt16(0x03FF)
        ) != UInt16(0)
    elif dt == DType.float32:
        var bits = bitcast[DType.uint32](value)
        return (bits & UInt32(0x7F800000)) == UInt32(0x7F800000) and (
            bits & UInt32(0x007FFFFF)
        ) != UInt32(0)
    elif dt == DType.float64:
        var bits = bitcast[DType.uint64](value)
        return (bits & UInt64(0x7FF0000000000000)) == UInt64(
            0x7FF0000000000000
        ) and (bits & UInt64(0x000FFFFFFFFFFFFF)) != UInt64(0)
    else:
        return False


@always_inline
def _complex_is_nan[dt: DType](value: ComplexSIMD[dt, 1]) -> Bool:
    return _is_nan[dt](value.re) or _is_nan[dt](value.im)


@always_inline
def _truthy[dt: DType](value: Scalar[dt]) -> Bool:
    comptime if dt == DType.bool:
        return value.cast[DType.uint8]() != 0
    else:
        return value != Scalar[dt](0)


@always_inline
def _truthy_complex[dt: DType](value: ComplexSIMD[dt, 1]) -> Bool:
    return value.re != Scalar[dt](0) or value.im != Scalar[dt](0)


@always_inline
def _min_pair[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
    """NumPy ``minimum`` combine: NaN propagates, second operand wins ties."""
    comptime if dt == DType.bool:
        return Scalar[dt](
            UInt8(1) if (
                a.cast[DType.uint8]() != 0 and b.cast[DType.uint8]() != 0
            ) else UInt8(0)
        )
    elif dt == DType.float16 or dt == DType.float32 or dt == DType.float64:
        if _is_nan[dt](a):
            return a
        if _is_nan[dt](b):
            return b
        return a if a < b else b
    else:
        return a if a < b else b


@always_inline
def _max_pair[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.bool:
        return Scalar[dt](
            UInt8(1) if (
                a.cast[DType.uint8]() != 0 or b.cast[DType.uint8]() != 0
            ) else UInt8(0)
        )
    elif dt == DType.float16 or dt == DType.float32 or dt == DType.float64:
        if _is_nan[dt](a):
            return a
        if _is_nan[dt](b):
            return b
        return a if a > b else b
    else:
        return a if a > b else b


@always_inline
def _complex_lt[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
    if a.re < b.re:
        return True
    if a.re > b.re:
        return False
    return a.im < b.im


@always_inline
def _complex_gt[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
    if a.re > b.re:
        return True
    if a.re < b.re:
        return False
    return a.im > b.im


@always_inline
def _min_complex[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    if _complex_is_nan[dt](a):
        return a
    if _complex_is_nan[dt](b):
        return b
    return a if _complex_lt[dt](a, b) else b


@always_inline
def _max_complex[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    if _complex_is_nan[dt](a):
        return a
    if _complex_is_nan[dt](b):
        return b
    return a if _complex_gt[dt](a, b) else b


# ---------------------------------------------------------------------------
# Pairwise summation (NumPy blocksize 128)
# ---------------------------------------------------------------------------


def _pairwise_float[
    dt: DType
](imm values: List[Scalar[dt]], start: Int, n: Int) -> Scalar[dt]:
    if n < 8:
        var res = Scalar[dt](-0.0)
        for i in range(n):
            res += values[start + i]
        return res
    elif n <= 128:
        var r = List[Scalar[dt]](length=8, fill=Scalar[dt](0.0))
        for k in range(8):
            r[k] = values[start + k]
        var i = 8
        while i < n - (n % 8):
            for k in range(8):
                r[k] += values[start + i + k]
            i += 8
        var res = ((r[0] + r[1]) + (r[2] + r[3])) + (
            (r[4] + r[5]) + (r[6] + r[7])
        )
        while i < n:
            res += values[start + i]
            i += 1
        return res
    else:
        var n2 = n // 2
        n2 -= n2 % 8
        return _pairwise_float[dt](values, start, n2) + _pairwise_float[dt](
            values, start + n2, n - n2
        )


def _pairwise_complex_impl[
    dt: DType
](
    imm rr: List[Scalar[dt]],
    imm ri: List[Scalar[dt]],
    start: Int,
    n: Int,
) -> Tuple[Scalar[dt], Scalar[dt]]:
    # ``n`` counts float components (2 per complex value).
    if n < 8:
        var sr = Scalar[dt](-0.0)
        var si = Scalar[dt](-0.0)
        var i = 0
        while i < n:
            sr += rr[start + i // 2]
            si += ri[start + i // 2]
            i += 2
        return (sr, si)
    elif n <= 128:
        var r = List[Scalar[dt]](length=8, fill=Scalar[dt](0.0))
        r[0] = rr[start]
        r[1] = ri[start]
        r[2] = rr[start + 1]
        r[3] = ri[start + 1]
        r[4] = rr[start + 2]
        r[5] = ri[start + 2]
        r[6] = rr[start + 3]
        r[7] = ri[start + 3]
        var i = 8
        while i < n - (n % 8):
            r[0] += rr[start + i // 2]
            r[1] += ri[start + i // 2]
            r[2] += rr[start + i // 2 + 1]
            r[3] += ri[start + i // 2 + 1]
            r[4] += rr[start + i // 2 + 2]
            r[5] += ri[start + i // 2 + 2]
            r[6] += rr[start + i // 2 + 3]
            r[7] += ri[start + i // 2 + 3]
            i += 8
        var sr = (r[0] + r[2]) + (r[4] + r[6])
        var si = (r[1] + r[3]) + (r[5] + r[7])
        while i < n:
            sr += rr[start + i // 2]
            si += ri[start + i // 2]
            i += 2
        return (sr, si)
    else:
        var n2 = n // 2
        n2 -= n2 % 8
        var a = _pairwise_complex_impl[dt](rr, ri, start, n2)
        var b = _pairwise_complex_impl[dt](rr, ri, start + n2 // 2, n - n2)
        return (a[0] + b[0], a[1] + b[1])


def _pairwise_real[
    dt: DType
](imm values: List[Scalar[dt]], start: Int, n: Int) -> Scalar[dt]:
    return _pairwise_float[dt](values, start, n)


@always_inline
def _pairwise_component_load[
    dt: DType, aligned: Bool
](ptr: Pointer[UInt8, MutUntrackedOrigin], base: Int, index: Int) -> Scalar[dt]:
    """Load one component of a contiguous pairwise run.

    ``base`` is a byte offset; ``index`` counts elements/components from it.
    The aligned specialization uses one typed load, the unaligned one the
    byte-safe :func:`load_scalar` fallback.
    """
    comptime size = Int(size_of[dt]())
    comptime if aligned:
        return ptr.unsafe_bitcast[Scalar[dt]]().unsafe_load(
            base // size + index
        )
    else:
        return load_scalar[dt](ptr, base + index * size)


def _pairwise_float_ptr_impl[
    dt: DType, aligned: Bool
](ptr: Pointer[UInt8, MutUntrackedOrigin], base: Int, n: Int) -> Scalar[dt]:
    """NumPy's ``pairwise_sum_@TYPE@`` directly over buffer memory.

    Byte-for-byte identical to :func:`_pairwise_float`, but reads elements in
    place instead of materializing a ``List`` first.  The 128-element
    blocksize, eight-accumulator tree and split rule are unchanged so Step 09
    float accumulation parity is preserved.
    """
    comptime size = Int(size_of[dt]())
    if n < 8:
        var res = Scalar[dt](-0.0)
        for i in range(n):
            res += _pairwise_component_load[dt, aligned](ptr, base, i)
        return res
    elif n <= 128:
        # NumPy's eight accumulators r0..r7 map directly onto SIMD lanes:
        # lane k accumulates elements k, k+8, k+16, ... in the same order as
        # the scalar reference.  Adding whole vectors therefore preserves the
        # exact per-lane addition sequence (and hence every result bit) while
        # turning eight scalar adds per step into one vector add.
        comptime width = simd_width_of[dt]()
        comptime if aligned and (width == 8 or width == 4):
            var p = ptr.unsafe_bitcast[Scalar[dt]]()
            var index = base // size
            var acc0 = p.unsafe_load[width=width](index)
            var acc1 = acc0
            var i = width
            comptime if width == 4:
                acc1 = p.unsafe_load[width=width](index + width)
                i = 8
            var limit = n - (n % 8)
            if width == 8:
                while i < limit:
                    acc0 += p.unsafe_load[width=width](index + i)
                    i += 8
                var res = ((acc0[0] + acc0[1]) + (acc0[2] + acc0[3])) + (
                    (acc0[4] + acc0[5]) + (acc0[6] + acc0[7])
                )
                while i < n:
                    res += p.unsafe_load(index + i)
                    i += 1
                return res
            else:
                while i < limit:
                    acc0 += p.unsafe_load[width=width](index + i)
                    acc1 += p.unsafe_load[width=width](index + i + 4)
                    i += 8
                var res = ((acc0[0] + acc0[1]) + (acc0[2] + acc0[3])) + (
                    (acc1[0] + acc1[1]) + (acc1[2] + acc1[3])
                )
                while i < n:
                    res += p.unsafe_load(index + i)
                    i += 1
                return res
        else:
            var r0 = _pairwise_component_load[dt, aligned](ptr, base, 0)
            var r1 = _pairwise_component_load[dt, aligned](ptr, base, 1)
            var r2 = _pairwise_component_load[dt, aligned](ptr, base, 2)
            var r3 = _pairwise_component_load[dt, aligned](ptr, base, 3)
            var r4 = _pairwise_component_load[dt, aligned](ptr, base, 4)
            var r5 = _pairwise_component_load[dt, aligned](ptr, base, 5)
            var r6 = _pairwise_component_load[dt, aligned](ptr, base, 6)
            var r7 = _pairwise_component_load[dt, aligned](ptr, base, 7)
            var i = 8
            var limit = n - (n % 8)
            while i < limit:
                r0 += _pairwise_component_load[dt, aligned](ptr, base, i)
                r1 += _pairwise_component_load[dt, aligned](ptr, base, i + 1)
                r2 += _pairwise_component_load[dt, aligned](ptr, base, i + 2)
                r3 += _pairwise_component_load[dt, aligned](ptr, base, i + 3)
                r4 += _pairwise_component_load[dt, aligned](ptr, base, i + 4)
                r5 += _pairwise_component_load[dt, aligned](ptr, base, i + 5)
                r6 += _pairwise_component_load[dt, aligned](ptr, base, i + 6)
                r7 += _pairwise_component_load[dt, aligned](ptr, base, i + 7)
                i += 8
            var res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
            while i < n:
                res += _pairwise_component_load[dt, aligned](ptr, base, i)
                i += 1
            return res
    else:
        var n2 = n // 2
        n2 -= n2 % 8
        return _pairwise_float_ptr_impl[dt, aligned](
            ptr, base, n2
        ) + _pairwise_float_ptr_impl[dt, aligned](ptr, base + n2 * size, n - n2)


def _pairwise_float_ptr[
    dt: DType
](ptr: Pointer[UInt8, MutUntrackedOrigin], base: Int, n: Int) -> Scalar[dt]:
    """Aligned-specialized wrapper around :func:`_pairwise_float_ptr_impl`."""
    comptime alignment = Int(align_of[dt]())
    if (Int(ptr) + base) % alignment == 0:
        return _pairwise_float_ptr_impl[dt, True](ptr, base, n)
    return _pairwise_float_ptr_impl[dt, False](ptr, base, n)


@always_inline
def _pairwise_f16_load[
    aligned: Bool
](ptr: Pointer[UInt8, MutUntrackedOrigin], base: Int, index: Int) -> Scalar[
    DType.float32
]:
    comptime if aligned:
        return Scalar[DType.float32](
            ptr.unsafe_bitcast[Scalar[DType.float16]]().unsafe_load(
                base // 2 + index
            )
        )
    else:
        return Scalar[DType.float32](
            load_scalar[DType.float16](ptr, base + index * 2)
        )


def _pairwise_f16_ptr_impl[
    aligned: Bool
](ptr: Pointer[UInt8, MutUntrackedOrigin], base: Int, n: Int) -> Scalar[
    DType.float32
]:
    """Pairwise sum of float16 data accumulated in float32 (NumPy semantics)."""
    if n < 8:
        var res = Scalar[DType.float32](-0.0)
        for i in range(n):
            res += _pairwise_f16_load[aligned](ptr, base, i)
        return res
    elif n <= 128:
        var r0 = _pairwise_f16_load[aligned](ptr, base, 0)
        var r1 = _pairwise_f16_load[aligned](ptr, base, 1)
        var r2 = _pairwise_f16_load[aligned](ptr, base, 2)
        var r3 = _pairwise_f16_load[aligned](ptr, base, 3)
        var r4 = _pairwise_f16_load[aligned](ptr, base, 4)
        var r5 = _pairwise_f16_load[aligned](ptr, base, 5)
        var r6 = _pairwise_f16_load[aligned](ptr, base, 6)
        var r7 = _pairwise_f16_load[aligned](ptr, base, 7)
        var i = 8
        var limit = n - (n % 8)
        while i < limit:
            r0 += _pairwise_f16_load[aligned](ptr, base, i)
            r1 += _pairwise_f16_load[aligned](ptr, base, i + 1)
            r2 += _pairwise_f16_load[aligned](ptr, base, i + 2)
            r3 += _pairwise_f16_load[aligned](ptr, base, i + 3)
            r4 += _pairwise_f16_load[aligned](ptr, base, i + 4)
            r5 += _pairwise_f16_load[aligned](ptr, base, i + 5)
            r6 += _pairwise_f16_load[aligned](ptr, base, i + 6)
            r7 += _pairwise_f16_load[aligned](ptr, base, i + 7)
            i += 8
        var res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        while i < n:
            res += _pairwise_f16_load[aligned](ptr, base, i)
            i += 1
        return res
    else:
        var n2 = n // 2
        n2 -= n2 % 8
        return _pairwise_f16_ptr_impl[aligned](
            ptr, base, n2
        ) + _pairwise_f16_ptr_impl[aligned](ptr, base + n2 * 2, n - n2)


def _pairwise_f16_ptr(
    ptr: Pointer[UInt8, MutUntrackedOrigin], base: Int, n: Int
) -> Scalar[DType.float32]:
    if (Int(ptr) + base) % 2 == 0:
        return _pairwise_f16_ptr_impl[True](ptr, base, n)
    return _pairwise_f16_ptr_impl[False](ptr, base, n)


@always_inline
def _pairwise_complex_load[
    dt: DType, aligned: Bool
](ptr: Pointer[UInt8, MutUntrackedOrigin], base: Int, index: Int) -> Scalar[dt]:
    """Load one float component of a complex run (component ``index``)."""
    comptime size = Int(size_of[dt]())
    comptime if aligned:
        return ptr.unsafe_bitcast[Scalar[dt]]().unsafe_load(
            base // size + index
        )
    else:
        return load_scalar[dt](ptr, base + index * size)


def _pairwise_complex_ptr_impl[
    dt: DType, aligned: Bool
](ptr: Pointer[UInt8, MutUntrackedOrigin], base: Int, n: Int) -> Tuple[
    Scalar[dt], Scalar[dt]
]:
    """NumPy complex pairwise summation over interleaved re/im components.

    ``n`` counts float components (2 per complex value); ``base`` is the byte
    offset of the first component.  Matches :func:`_pairwise_complex_impl`
    exactly, including the ``n < 8`` pairwise-component rule.
    """
    comptime size = Int(size_of[dt]())
    if n < 8:
        var sr = Scalar[dt](-0.0)
        var si = Scalar[dt](-0.0)
        var i = 0
        while i < n:
            sr += _pairwise_complex_load[dt, aligned](ptr, base, i)
            si += _pairwise_complex_load[dt, aligned](ptr, base, i + 1)
            i += 2
        return (sr, si)
    elif n <= 128:
        var r0 = _pairwise_complex_load[dt, aligned](ptr, base, 0)
        var r1 = _pairwise_complex_load[dt, aligned](ptr, base, 1)
        var r2 = _pairwise_complex_load[dt, aligned](ptr, base, 2)
        var r3 = _pairwise_complex_load[dt, aligned](ptr, base, 3)
        var r4 = _pairwise_complex_load[dt, aligned](ptr, base, 4)
        var r5 = _pairwise_complex_load[dt, aligned](ptr, base, 5)
        var r6 = _pairwise_complex_load[dt, aligned](ptr, base, 6)
        var r7 = _pairwise_complex_load[dt, aligned](ptr, base, 7)
        var i = 8
        var limit = n - (n % 8)
        while i < limit:
            r0 += _pairwise_complex_load[dt, aligned](ptr, base, i)
            r1 += _pairwise_complex_load[dt, aligned](ptr, base, i + 1)
            r2 += _pairwise_complex_load[dt, aligned](ptr, base, i + 2)
            r3 += _pairwise_complex_load[dt, aligned](ptr, base, i + 3)
            r4 += _pairwise_complex_load[dt, aligned](ptr, base, i + 4)
            r5 += _pairwise_complex_load[dt, aligned](ptr, base, i + 5)
            r6 += _pairwise_complex_load[dt, aligned](ptr, base, i + 6)
            r7 += _pairwise_complex_load[dt, aligned](ptr, base, i + 7)
            i += 8
        var sr = (r0 + r2) + (r4 + r6)
        var si = (r1 + r3) + (r5 + r7)
        while i < n:
            sr += _pairwise_complex_load[dt, aligned](ptr, base, i)
            si += _pairwise_complex_load[dt, aligned](ptr, base, i + 1)
            i += 2
        return (sr, si)
    else:
        var n2 = n // 2
        n2 -= n2 % 8
        var a = _pairwise_complex_ptr_impl[dt, aligned](ptr, base, n2)
        var b = _pairwise_complex_ptr_impl[dt, aligned](
            ptr, base + n2 * size, n - n2
        )
        return (a[0] + b[0], a[1] + b[1])


def _pairwise_complex_ptr[
    dt: DType
](
    ptr: Pointer[UInt8, MutUntrackedOrigin], base: Int, n_components: Int
) -> Tuple[Scalar[dt], Scalar[dt]]:
    comptime alignment = Int(align_of[dt]())
    if (Int(ptr) + base) % alignment == 0:
        return _pairwise_complex_ptr_impl[dt, True](ptr, base, n_components)
    return _pairwise_complex_ptr_impl[dt, False](ptr, base, n_components)


def _pairwise_complex[
    dt: DType
](
    imm rr: List[Scalar[dt]], imm ri: List[Scalar[dt]], start: Int, n: Int
) -> Tuple[Scalar[dt], Scalar[dt]]:
    return _pairwise_complex_impl[dt](rr, ri, start, n)


# ---------------------------------------------------------------------------
# Axis normalization and the reduction plan
# ---------------------------------------------------------------------------


def _axis_error(axis: Int, ndim: Int) raises:
    raise Error(
        String(
            "AxisError: axis ",
            axis,
            " is out of bounds for array of dimension ",
            ndim,
        )
    )


def _duplicate_axis_error() raises:
    raise Error("ValueError: duplicate value in 'axis'")


def _at_least_one(value: Int) -> Int:
    return value if value > 0 else 1


@always_inline
def _nan64() -> Float64:
    return bitcast[DType.float64](UInt64(0x7FF8000000000000))


@always_inline
def _neg_nan64() -> Float64:
    """x86's default quiet NaN (``0/0``), which has the sign bit set."""
    return bitcast[DType.float64](UInt64(0xFFF8000000000000))


def _normalize_axis_list(imm axes: List[Int], ndim: Int) raises -> List[Int]:
    var seen = List[Bool](length=ndim, fill=False)
    var result = List[Int]()
    for raw in axes:
        if raw < -ndim or raw >= ndim:
            _axis_error(raw, ndim)
        var axis = raw + ndim if raw < 0 else raw
        if seen[axis]:
            _duplicate_axis_error()
        seen[axis] = True
        result.append(axis)
    # Insertion sort (NumPy iterates reduced axes in ascending order).
    for i in range(1, len(result)):
        var value = result[i]
        var j = i - 1
        while j >= 0 and result[j] > value:
            result[j + 1] = result[j]
            j -= 1
        result[j + 1] = value
    return result^


def _normalize_axis_int(
    axis: Int, ndim: Int, allow_0d_noop: Bool
) raises -> List[Int]:
    var result = List[Int]()
    if ndim == 0:
        if allow_0d_noop and (axis == 0 or axis == -1):
            return result^
        _axis_error(axis, ndim)
    if axis < -ndim or axis >= ndim:
        _axis_error(axis, ndim)
    result.append(axis + ndim if axis < 0 else axis)
    return result^


def _normalize_arg_axis(axis: Int, ndim: Int) raises -> List[Int]:
    var result = List[Int]()
    var reported_ndim = ndim if ndim > 0 else 1
    if ndim == 0:
        if axis == 0 or axis == -1:
            return result^
        _axis_error(axis, reported_ndim)
    if axis < -ndim or axis >= ndim:
        _axis_error(axis, reported_ndim)
    result.append(axis + ndim if axis < 0 else axis)
    return result^


def _all_axes(ndim: Int) -> List[Int]:
    var result = List[Int]()
    for axis in range(ndim):
        result.append(axis)
    return result^


struct ReducePlan(Movable):
    """Resolved axis partition plus strides for one reduction."""

    var shape: List[Int]
    var strides: List[Int]
    var out_shape: List[Int]
    var kept_shape: List[Int]
    var kept_axes: List[Int]
    var red_axes: List[Int]
    var red_shape: List[Int]
    var kept_strides: List[Int]
    var red_strides: List[Int]
    var mask_kept_strides: List[Int]
    var mask_red_strides: List[Int]
    var out_size: Int
    var red_count: Int
    var ndim: Int
    var c_contig: Bool
    var f_contig: Bool
    var suffix: Bool
    var prefix: Bool
    var last_reduced: Bool
    var first_reduced: Bool
    var has_mask: Bool
    var pairwise_whole: Bool
    var run_mode: Bool
    var f_order: Bool

    def __init__(
        out self,
        array: NDArray,
        imm red_axes: List[Int],
        keepdims: Bool,
        mask: Optional[NDArray],
        axis_none: Bool,
    ):
        self.shape = array_shape(array)
        self.strides = array_strides(array)
        self.ndim = len(self.shape)
        self.red_axes = red_axes.copy()
        self.kept_axes = List[Int]()
        for axis in range(self.ndim):
            if not _contains(red_axes, axis):
                self.kept_axes.append(axis)

        self.out_shape = List[Int]()
        if keepdims:
            for axis in range(self.ndim):
                if _contains(red_axes, axis):
                    self.out_shape.append(1)
                else:
                    self.out_shape.append(self.shape[axis])
        else:
            for axis in self.kept_axes:
                self.out_shape.append(self.shape[axis])

        self.red_shape = List[Int]()
        self.red_strides = List[Int]()
        self.kept_strides = List[Int]()
        self.kept_shape = List[Int]()
        for axis in self.kept_axes:
            self.kept_strides.append(self.strides[axis])
            self.kept_shape.append(self.shape[axis])
        for axis in self.red_axes:
            self.red_shape.append(self.shape[axis])
            self.red_strides.append(self.strides[axis])

        self.mask_kept_strides = List[Int](length=len(self.kept_axes), fill=0)
        self.mask_red_strides = List[Int](length=len(self.red_axes), fill=0)
        self.has_mask = True if mask else False
        if mask:
            var mshape = array_shape(mask.value())
            var mstrides = array_strides(mask.value())
            var aligned = effective_strides(mshape, mstrides, self.shape)
            for k in range(len(self.kept_axes)):
                self.mask_kept_strides[k] = aligned[self.kept_axes[k]]
            for r in range(len(self.red_axes)):
                self.mask_red_strides[r] = aligned[self.red_axes[r]]

        self.out_size = shape_size(self.out_shape)
        self.red_count = shape_size(self.red_shape)
        if len(self.red_axes) == 0:
            self.red_count = 1
        self.c_contig = array.flags_c()
        self.f_contig = array.flags_f() and not self.c_contig

        self.suffix = len(self.red_axes) > 0
        var start = self.ndim - len(self.red_axes)
        for r in range(len(self.red_axes)):
            if self.red_axes[r] != start + r:
                self.suffix = False
        self.prefix = len(self.red_axes) > 0
        for r in range(len(self.red_axes)):
            if self.red_axes[r] != r:
                self.prefix = False
        self.last_reduced = (
            len(self.red_axes) > 0
            and self.red_axes[len(self.red_axes) - 1] == self.ndim - 1
        )
        self.first_reduced = len(self.red_axes) > 0 and self.red_axes[0] == 0

        self.pairwise_whole = False
        self.run_mode = False
        self.f_order = False
        var nred = len(self.red_axes)
        if nred > 0 and self.c_contig and self.suffix:
            self.pairwise_whole = True
        if nred > 0 and self.f_contig and self.prefix:
            self.pairwise_whole = True
            self.f_order = True
        if self.c_contig and self.last_reduced and not self.suffix and nred > 0:
            self.run_mode = True
            self.pairwise_whole = False
        if self.f_contig and self.prefix and nred > 0:
            self.f_order = True


def _contains(imm values: List[Int], needle: Int) -> Bool:
    for value in values:
        if value == needle:
            return True
    return False


@always_inline
def _offset_at(imm index: List[Int], imm strides: List[Int], count: Int) -> Int:
    var offset = 0
    for axis in range(count):
        if index[axis] != 0:
            offset += index[axis] * strides[axis]
    return offset


@always_inline
def _advance(mut index: List[Int], imm shape: List[Int], count: Int) -> Bool:
    var axis = count - 1
    while axis >= 0:
        index[axis] += 1
        if index[axis] < shape[axis]:
            return True
        index[axis] = 0
        axis -= 1
    return False


@always_inline
def _advance_f(mut index: List[Int], imm shape: List[Int], count: Int) -> Bool:
    var axis = 0
    while axis < count:
        index[axis] += 1
        if index[axis] < shape[axis]:
            return True
        index[axis] = 0
        axis += 1
    return False


@always_inline
def _advance_red(plan: ReducePlan, mut index: List[Int], count: Int) -> Bool:
    if plan.f_order:
        return _advance_f(index, plan.red_shape, count)
    return _advance(index, plan.red_shape, count)


# ---------------------------------------------------------------------------
# Dtype resolution
# ---------------------------------------------------------------------------


def _sum_code(code: DTypeCode) -> DTypeCode:
    if is_boolean(code):
        return DTypeCode.INT64
    if (
        code == DTypeCode.INT8
        or code == DTypeCode.INT16
        or code == DTypeCode.INT32
    ):
        return DTypeCode.INT64
    if (
        code == DTypeCode.UINT8
        or code == DTypeCode.UINT16
        or code == DTypeCode.UINT32
    ):
        return DTypeCode.UINT64
    return code


def _mean_code(code: DTypeCode) -> DTypeCode:
    if is_boolean(code) or is_integer(code):
        return DTypeCode.FLOAT64
    if code == DTypeCode.FLOAT16:
        return DTypeCode.FLOAT32
    return code


def _var_code(code: DTypeCode) -> DTypeCode:
    if is_boolean(code) or is_integer(code):
        return DTypeCode.FLOAT64
    if code == DTypeCode.COMPLEX64:
        return DTypeCode.FLOAT32
    if code == DTypeCode.COMPLEX128:
        return DTypeCode.FLOAT64
    return code


def _real_component_code(code: DTypeCode) -> DTypeCode:
    if code == DTypeCode.COMPLEX64:
        return DTypeCode.FLOAT32
    if code == DTypeCode.COMPLEX128:
        return DTypeCode.FLOAT64
    return code


def _promote_code(a: DTypeCode, b: DTypeCode) -> DTypeCode:
    if a == b:
        return a
    var a_c = is_complex(a)
    var b_c = is_complex(b)
    if a_c or b_c:
        if a == DTypeCode.COMPLEX128 or b == DTypeCode.COMPLEX128:
            return DTypeCode.COMPLEX128
        if a_c and b_c:
            return DTypeCode.COMPLEX64
        # complex + real
        if a == DTypeCode.FLOAT64 or b == DTypeCode.FLOAT64:
            return DTypeCode.COMPLEX128
        return DTypeCode.COMPLEX64
    if a == DTypeCode.FLOAT64 or b == DTypeCode.FLOAT64:
        return DTypeCode.FLOAT64
    if a == DTypeCode.FLOAT32 or b == DTypeCode.FLOAT32:
        return DTypeCode.FLOAT32
    if a == DTypeCode.FLOAT16 or b == DTypeCode.FLOAT16:
        return DTypeCode.FLOAT16
    # integer / bool
    if is_boolean(a):
        return b
    if is_boolean(b):
        return a
    if is_unsigned(a) and is_unsigned(b):
        return a if a.value > b.value else b
    if is_signed(a) and is_signed(b):
        return a if a.value > b.value else b
    # mixed signed/unsigned: widen to int64/uint64
    var a_size = _int_size(a)
    var b_size = _int_size(b)
    if a_size < 8 or b_size < 8:
        return DTypeCode.INT64
    return DTypeCode.INT64 if is_signed(a) else DTypeCode.UINT64


def _int_size(code: DTypeCode) -> Int:
    if code == DTypeCode.INT8 or code == DTypeCode.UINT8:
        return 1
    if code == DTypeCode.INT16 or code == DTypeCode.UINT16:
        return 2
    if code == DTypeCode.INT32 or code == DTypeCode.UINT32:
        return 4
    return 8


def _sqrt_result_code(code: DTypeCode) -> DTypeCode:
    if (
        code == DTypeCode.BOOL
        or code == DTypeCode.INT8
        or code == DTypeCode.UINT8
    ):
        return DTypeCode.FLOAT16
    if code == DTypeCode.INT16 or code == DTypeCode.UINT16:
        return DTypeCode.FLOAT16
    if code == DTypeCode.INT32 or code == DTypeCode.UINT32:
        return DTypeCode.FLOAT32
    if code == DTypeCode.INT64 or code == DTypeCode.UINT64:
        return DTypeCode.FLOAT64
    return code


def _code_of_int(value: Int) -> DTypeCode:
    return DTypeCode(UInt8(value))


# ---------------------------------------------------------------------------
# Output validation
# ---------------------------------------------------------------------------


def _shape_matches(array: NDArray, imm shape: List[Int]) -> Bool:
    if array.ndim() != len(shape):
        return False
    for axis in range(len(shape)):
        if array.shape(axis) != shape[axis]:
            return False
    return True


comptime _RA_BASE: Int = 1073741824
"""``NPY_ITER_REDUCTION_AXIS(0)`` from NumPy's private iterator header."""


def _npy_shape_text(imm vals: List[Int], ending: String) -> String:
    """Format a shape like NumPy's ``convert_shape_to_string``.

    Negative entries denote ``newaxis`` and leading ones are dropped.
    """
    var n = len(vals)
    var start = 0
    while start < n and vals[start] < 0:
        start += 1
    if start == n:
        return String("()", ending)
    var text = String(vals[start])
    var i = start + 1
    while i < n:
        if vals[i] < 0:
            text += String(",newaxis")
        else:
            text += String(",", vals[i])
        i += 1
    if n == 1 and start == 0:
        return String("(", text, ",)", ending)
    return String("(", text, ")", ending)


@always_inline
def _result_axis_index(encoded: Int) -> Int:
    if encoded >= _RA_BASE - 1:
        return encoded - _RA_BASE
    return encoded


@always_inline
def _merge_broadcast(mut bshape: List[Int], axis: Int, value: Int) -> Bool:
    if bshape[axis] == 1:
        bshape[axis] = value
        return True
    if value == 1 or value == bshape[axis]:
        return True
    return False


def _check_out(
    imm out: Optional[NDArray],
    plan: ReducePlan,
    op_name: String,
    keepdims: Bool,
    imm where: Optional[NDArray],
) raises:
    """Reproduce NumPy's NpyIter validation of ``out`` and ``where``.

    The C iterator first rejects a wrong output rank, then checks that the
    output is writeable, then resolves the ``where`` mask dtype, and only
    afterwards broadcasts the shapes together.  The diagnostics below mirror
    ``nditer_constr.c`` exactly, including the ``[original->remapped]`` form.
    """
    var ndim = plan.ndim
    var expected = plan.out_shape.copy()
    if out:
        if out.value().ndim() != len(expected):
            var suffix = (
                " (must match the operand's when keepdims=True)" if keepdims else ""
            )
            raise Error(
                String(
                    "ValueError: output parameter for reduction operation ",
                    op_name,
                    " has the wrong number of dimensions: Found ",
                    out.value().ndim(),
                    " but expected ",
                    len(expected),
                    suffix,
                )
            )
        if not out.value().flags_writeable():
            raise Error("ValueError: output array is read-only")
    if where:
        if not can_cast(
            where.value().dtype().code, DTypeCode.BOOL, CastingRule.SAFE
        ):
            raise Error(
                String(
                    "TypeError: Cannot cast array data from dtype('",
                    where.value().dtype().name(),
                    "') to dtype('bool') according to the rule 'safe'",
                )
            )

    # Result-axis mapping, encoded like ``NPY_ITER_REDUCTION_AXIS``.
    var result_axes = List[Int](length=ndim, fill=-1)
    var curr_axis = 0
    for axis in range(ndim):
        if _contains(plan.red_axes, axis):
            if keepdims:
                result_axes[axis] = _RA_BASE + curr_axis
                curr_axis += 1
            else:
                result_axes[axis] = _RA_BASE - 1
        else:
            result_axes[axis] = curr_axis
            curr_axis += 1

    # First broadcast all operand shapes together.
    var bshape = List[Int](length=ndim, fill=1)
    var oshape = List[Int]()
    var mismatch = False
    if out:
        oshape = array_shape(out.value())
        for axis in range(ndim):
            if mismatch:
                break
            var i = _result_axis_index(result_axes[axis])
            if i >= 0 and i < len(oshape):
                if not _merge_broadcast(bshape, axis, oshape[i]):
                    mismatch = True
    var ashape = plan.shape.copy()
    if not mismatch:
        for axis in range(ndim):
            if not _merge_broadcast(bshape, axis, ashape[axis]):
                mismatch = True
                break
    var mshape = List[Int]()
    if where and not mismatch:
        mshape = array_shape(where.value())
        if len(mshape) > ndim:
            raise Error(
                "ValueError: input operand has more dimensions than allowed "
                "by the axis remapping"
            )
        var start = ndim - len(mshape)
        for axis in range(len(mshape)):
            if not _merge_broadcast(bshape, start + axis, mshape[axis]):
                mismatch = True
                break
    if mismatch:
        var text = String(
            "ValueError: operands could not be broadcast together with "
            "remapped shapes [original->remapped]: "
        )
        if out:
            text += _npy_shape_text(oshape, "->")
            var remdims = List[Int](length=ndim, fill=-1)
            for axis in range(ndim):
                var i = _result_axis_index(result_axes[axis])
                if i >= 0 and i < len(oshape):
                    remdims[axis] = oshape[i]
            text += _npy_shape_text(remdims, " ")
        text += _npy_shape_text(ashape, " ")
        if where:
            text += _npy_shape_text(mshape, " ")
        raise Error(text^)

    # With the shapes resolved, the per-axis setup can still reject a size-1
    # output axis that would require an enabled reduction, or a non-broadcast
    # input axis.
    var axis = ndim - 1
    while axis >= 0:
        if out:
            var encoded = result_axes[axis]
            var i = _result_axis_index(encoded)
            if encoded >= _RA_BASE - 1:
                if i >= 0 and oshape[i] != 1:
                    raise Error(
                        String(
                            (
                                "ValueError: operand was set up as a reduction "
                                "along axis "
                            ),
                            i,
                            ", but the length of the axis is ",
                            oshape[i],
                            " (it has to be 1)",
                        )
                    )
            elif bshape[axis] != 1 and i >= 0:
                if oshape[i] == 1:
                    raise Error(
                        String(
                            (
                                "ValueError: output operand requires a"
                                " reduction along dimension "
                            ),
                            i,
                            (
                                ", but the reduction is not enabled. The"
                                " dimension size of 1 does not match the"
                                " expected output shape."
                            ),
                        )
                    )
        if bshape[axis] != 1 and ashape[axis] == 1:
            raise Error(
                String(
                    "ValueError: non-broadcastable operand with shape ",
                    _npy_shape_text(ashape, ""),
                    " doesn't match the broadcast shape ",
                    _npy_shape_text(bshape, ""),
                )
            )
        axis -= 1


# ---------------------------------------------------------------------------
# Raw <-> typed scalar helpers for ``initial``
# ---------------------------------------------------------------------------


@always_inline
def _scalar_from_raw[dt: DType](value: ScalarValue) -> Scalar[dt]:
    comptime if dt == DType.bool:
        return Scalar[dt](UInt8(1) if value.raw_lo() != 0 else UInt8(0))
    elif dt == DType.int8:
        return bitcast[dt](UInt8(value.raw_lo()))
    elif dt == DType.uint8:
        return bitcast[dt](UInt8(value.raw_lo()))
    elif dt == DType.int16:
        return bitcast[dt](UInt16(value.raw_lo()))
    elif dt == DType.uint16:
        return bitcast[dt](UInt16(value.raw_lo()))
    elif dt == DType.int32:
        return bitcast[dt](UInt32(value.raw_lo()))
    elif dt == DType.uint32:
        return bitcast[dt](UInt32(value.raw_lo()))
    elif dt == DType.int64:
        return bitcast[dt](value.raw_lo())
    elif dt == DType.uint64:
        return bitcast[dt](value.raw_lo())
    elif dt == DType.float16:
        return bitcast[dt](UInt16(value.raw_lo()))
    elif dt == DType.float32:
        return bitcast[dt](UInt32(value.raw_lo()))
    else:
        return bitcast[dt](value.raw_lo())


@always_inline
def _complex_from_raw[dt: DType](value: ScalarValue) -> ComplexSIMD[dt, 1]:
    comptime if dt == DType.float32:
        var lo = UInt32(value.raw_lo())
        var hi = UInt32(value.raw_lo() >> 32)
        return ComplexSIMD[dt, 1](
            Scalar[dt](bitcast[DType.float32](lo)),
            Scalar[dt](bitcast[DType.float32](hi)),
        )
    else:
        return ComplexSIMD[dt, 1](
            Scalar[dt](bitcast[DType.float64](value.raw_lo())),
            Scalar[dt](bitcast[DType.float64](value.raw_hi())),
        )


# ---------------------------------------------------------------------------
# Typed kernels: sum / prod
# ---------------------------------------------------------------------------


@always_inline
def _storage_itemsize[dt: DType]() -> Int:
    comptime if dt == DType.bool or dt == DType.int8 or dt == DType.uint8:
        return 1
    elif (dt == DType.int16 or dt == DType.uint16 or dt == DType.float16):
        return 2
    elif dt == DType.int32 or dt == DType.uint32 or dt == DType.float32:
        return 4
    else:
        return 8


@always_inline
def _simd_identity_sum[dt: DType]() -> Scalar[dt]:
    return Scalar[dt](0)


def _sum_prefix_c_contig[
    dt: DType
](
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    initial_value: Scalar[dt],
):
    """Vectorize ``sum`` over leading axes of a C-contiguous array.

    The kept axes are a contiguous suffix, so every reduced cell is a
    contiguous block of ``out_size`` elements.  Iterating reduced coordinates
    in C order and adding whole output-width SIMD vectors keeps each output
    cell's addition sequence identical to the scalar loop, while streaming the
    input row by row (``axis=0`` on a 2-D array is the motivating case).
    """
    comptime size = Int(size_of[dt]())
    comptime alignment = Int(align_of[dt]())
    comptime width = 32 // size
    var nred = len(plan.red_axes)
    var out_count = plan.out_size
    var red_index = List[Int](length=_at_least_one(nred), fill=0)
    var vector_ok = (
        (Int(in_ptr) % alignment == 0)
        and (Int(out_ptr) % alignment == 0)
        and (out_count >= width)
    )

    # Initialize the contiguous output with the identity / initial value.
    if vector_ok:
        var op = out_ptr.unsafe_bitcast[Scalar[dt]]()
        var seed = SIMD[dt, width](initial_value)
        var j = 0
        var vector_end = out_count - (out_count % width)
        while j < vector_end:
            op.unsafe_store[width=width](j, seed)
            j += width
        while j < out_count:
            op.unsafe_store(j, initial_value)
            j += 1
    else:
        for j in range(out_count):
            store_scalar[dt](out_ptr, j * size, initial_value)

    for _ in range(plan.red_count):
        var base = _offset_at(red_index, plan.red_strides, nred)
        if vector_ok:
            var ip = in_ptr.unsafe_bitcast[Scalar[dt]]()
            var op = out_ptr.unsafe_bitcast[Scalar[dt]]()
            var j = 0
            var vector_end = out_count - (out_count % width)
            while j < vector_end:
                var ov = op.unsafe_load[width=width](j)
                var iv = ip.unsafe_load[width=width](base // size + j)
                op.unsafe_store[width=width](j, ov + iv)
                j += width
            while j < out_count:
                store_scalar[dt](
                    out_ptr,
                    j * size,
                    load_scalar[dt](out_ptr, j * size)
                    + load_scalar[dt](in_ptr, base + j * size),
                )
                j += 1
        else:
            for j in range(out_count):
                store_scalar[dt](
                    out_ptr,
                    j * size,
                    load_scalar[dt](out_ptr, j * size)
                    + load_scalar[dt](in_ptr, base + j * size),
                )
        if nred > 0:
            _ = _advance(red_index, plan.red_shape, nred)


def _sum_real[
    dt: DType
](
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    initial: Optional[ScalarValue],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
) raises:
    comptime is_f16 = dt == DType.float16
    comptime is_float_dt = (
        dt == DType.float16 or dt == DType.float32 or dt == DType.float64
    )
    var has_mask = plan.has_mask
    var nred = len(plan.red_axes)
    var initial_value = Scalar[dt](0)
    var has_initial = True if initial else False
    if initial:
        initial_value = _scalar_from_raw[dt](initial.value())
    var identity = Scalar[dt](0)

    # Axis=0-style reductions over a C-contiguous prefix: vectorize across the
    # contiguous kept suffix.  Excluded when every axis is reduced (that case
    # must keep the exact 128-element pairwise structure) and with masks.
    if plan.c_contig and plan.prefix and not plan.suffix and not has_mask:
        comptime if dt == DType.float32 or dt == DType.float64:
            _sum_prefix_c_contig[dt](
                plan,
                in_ptr,
                out_ptr,
                initial_value if has_initial else identity,
            )
            return

    var kept_index = List[Int](
        length=_at_least_one(len(plan.kept_axes)), fill=0
    )
    var red_index = List[Int](length=_at_least_one(nred), fill=0)
    var cell = 0
    while cell < plan.out_size:
        var base = _offset_at(
            kept_index, plan.kept_strides, len(plan.kept_axes)
        )
        var mask_base = _offset_at(
            kept_index, plan.mask_kept_strides, len(plan.kept_axes)
        )
        var acc = initial_value if has_initial else identity

        comptime if is_float_dt:
            if plan.pairwise_whole:
                if has_mask:
                    if is_f16:
                        var values = List[Scalar[DType.float32]]()
                        for _ in range(plan.red_count):
                            var off = base + _offset_at(
                                red_index, plan.red_strides, nred
                            )
                            if (
                                mask_ptr.unsafe_load(
                                    mask_base
                                    + _offset_at(
                                        red_index,
                                        plan.mask_red_strides,
                                        nred,
                                    )
                                )
                                != 0
                            ):
                                values.append(
                                    Scalar[DType.float32](
                                        load_scalar[dt](in_ptr, off)
                                    )
                                )
                            if nred > 0:
                                _ = _advance_red(plan, red_index, nred)
                        if len(values) > 0:
                            var part = Scalar[dt](
                                _pairwise_float[DType.float32](
                                    values, 0, len(values)
                                )
                            )
                            acc = Scalar[dt](
                                Scalar[DType.float32](acc)
                                + Scalar[DType.float32](part)
                            )
                    else:
                        var values = List[Scalar[dt]]()
                        for _ in range(plan.red_count):
                            var off = base + _offset_at(
                                red_index, plan.red_strides, nred
                            )
                            if (
                                mask_ptr.unsafe_load(
                                    mask_base
                                    + _offset_at(
                                        red_index,
                                        plan.mask_red_strides,
                                        nred,
                                    )
                                )
                                != 0
                            ):
                                values.append(load_scalar[dt](in_ptr, off))
                            if nred > 0:
                                _ = _advance_red(plan, red_index, nred)
                        if len(values) > 0:
                            acc = acc + _pairwise_real[dt](
                                values, 0, len(values)
                            )
                elif is_f16:
                    if plan.red_count > 0:
                        var part32 = _pairwise_f16_ptr(
                            in_ptr, base, plan.red_count
                        )
                        acc = Scalar[dt](Scalar[DType.float32](acc) + part32)
                else:
                    if plan.red_count > 0:
                        acc = acc + _pairwise_float_ptr[dt](
                            in_ptr, base, plan.red_count
                        )
            elif plan.run_mode:
                var outer_count = 1
                for r in range(nred - 1):
                    outer_count *= plan.red_shape[r]
                var outer_index = List[Int](
                    length=_at_least_one(nred - 1), fill=0
                )
                var run_length = plan.red_shape[nred - 1]
                var run_stride = plan.red_strides[nred - 1]
                var contiguous_run = run_stride == Int(size_of[dt]())
                for _ in range(outer_count):
                    var run_base = base + _offset_at(
                        outer_index, plan.red_strides, nred - 1
                    )
                    var run_mask_base = mask_base + _offset_at(
                        outer_index, plan.mask_red_strides, nred - 1
                    )
                    if run_length > 0:
                        if not has_mask and contiguous_run:
                            if is_f16:
                                var part32 = _pairwise_f16_ptr(
                                    in_ptr, run_base, run_length
                                )
                                acc = Scalar[dt](
                                    Scalar[DType.float32](acc) + part32
                                )
                            else:
                                acc = acc + _pairwise_float_ptr[dt](
                                    in_ptr, run_base, run_length
                                )
                        elif is_f16:
                            var values = List[Scalar[DType.float32]]()
                            for k in range(run_length):
                                if (
                                    not has_mask
                                    or mask_ptr.unsafe_load(
                                        run_mask_base
                                        + k * plan.mask_red_strides[nred - 1]
                                    )
                                    != 0
                                ):
                                    values.append(
                                        Scalar[DType.float32](
                                            load_scalar[dt](
                                                in_ptr,
                                                run_base + k * run_stride,
                                            )
                                        )
                                    )
                            if len(values) > 0:
                                var part = Scalar[dt](
                                    _pairwise_float[DType.float32](
                                        values, 0, len(values)
                                    )
                                )
                                acc = Scalar[dt](
                                    Scalar[DType.float32](acc)
                                    + Scalar[DType.float32](part)
                                )
                        else:
                            var values = List[Scalar[dt]]()
                            for k in range(run_length):
                                if (
                                    not has_mask
                                    or mask_ptr.unsafe_load(
                                        run_mask_base
                                        + k * plan.mask_red_strides[nred - 1]
                                    )
                                    != 0
                                ):
                                    values.append(
                                        load_scalar[dt](
                                            in_ptr, run_base + k * run_stride
                                        )
                                    )
                            if len(values) > 0:
                                acc = acc + _pairwise_real[dt](
                                    values, 0, len(values)
                                )
                    if nred > 1:
                        _ = _advance(outer_index, plan.red_shape, nred - 1)
            else:
                for _ in range(plan.red_count):
                    var off = base + _offset_at(
                        red_index, plan.red_strides, nred
                    )
                    if (
                        not has_mask
                        or mask_ptr.unsafe_load(
                            mask_base
                            + _offset_at(red_index, plan.mask_red_strides, nred)
                        )
                        != 0
                    ):
                        var value = load_scalar[dt](in_ptr, off)
                        if is_f16:
                            acc = Scalar[dt](
                                Scalar[DType.float32](acc)
                                + Scalar[DType.float32](value)
                            )
                        else:
                            acc = acc + value
                    if nred > 0:
                        _ = _advance_red(plan, red_index, nred)
        else:
            # Integer fast path: SIMD when the whole reduced run is contiguous.
            comptime if dt == DType.bool:
                for _ in range(plan.red_count):
                    var off = base + _offset_at(
                        red_index, plan.red_strides, nred
                    )
                    if (
                        not has_mask
                        or mask_ptr.unsafe_load(
                            mask_base
                            + _offset_at(red_index, plan.mask_red_strides, nred)
                        )
                        != 0
                    ):
                        var value = load_scalar[dt](in_ptr, off)
                        acc = Scalar[dt](
                            UInt8(1) if (
                                acc.cast[DType.uint8]() != 0
                                or value.cast[DType.uint8]() != 0
                            ) else UInt8(0)
                        )
                    if nred > 0:
                        _ = _advance_red(plan, red_index, nred)
            else:
                if plan.pairwise_whole and not has_mask and nred > 0:
                    comptime itemsize = Int(_storage_itemsize[dt]())
                    comptime width = 32 // itemsize
                    var use_simd = plan.red_count >= width
                    if use_simd:
                        var ip = in_ptr.unsafe_bitcast[Scalar[dt]]()
                        var i = 0
                        var vector_end = plan.red_count - (
                            plan.red_count % width
                        )
                        var simd_acc = SIMD[dt, width](_simd_identity_sum[dt]())
                        while i < vector_end:
                            simd_acc += ip.unsafe_load[width=width](
                                (base + i * itemsize) // itemsize
                            )
                            i += width
                        acc = acc + simd_acc.reduce_add()
                        while i < plan.red_count:
                            acc += load_scalar[dt](in_ptr, base + i * itemsize)
                            i += 1
                    else:
                        for _ in range(plan.red_count):
                            acc += load_scalar[dt](in_ptr, base)
                            base += itemsize
                else:
                    for _ in range(plan.red_count):
                        var off = base + _offset_at(
                            red_index, plan.red_strides, nred
                        )
                        if (
                            not has_mask
                            or mask_ptr.unsafe_load(
                                mask_base
                                + _offset_at(
                                    red_index, plan.mask_red_strides, nred
                                )
                            )
                            != 0
                        ):
                            acc += load_scalar[dt](in_ptr, off)
                        if nred > 0:
                            _ = _advance_red(plan, red_index, nred)

        store_scalar[dt](out_ptr, cell * Int(_storage_itemsize[dt]()), acc)
        cell += 1
        if len(plan.kept_axes) > 0:
            _ = _advance(kept_index, plan.kept_shape, len(plan.kept_axes))


def _sum_complex[
    dt: DType
](
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    initial: Optional[ScalarValue],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
) raises:
    var has_mask = plan.has_mask
    var nred = len(plan.red_axes)
    var itemsize = Int(_storage_itemsize[dt]()) * 2
    var acc = ComplexSIMD[dt, 1](Scalar[dt](0), Scalar[dt](0))
    if initial:
        acc = _complex_from_raw[dt](initial.value())
    var kept_index = List[Int](
        length=_at_least_one(len(plan.kept_axes)), fill=0
    )
    var red_index = List[Int](length=_at_least_one(nred), fill=0)
    var cell = 0
    while cell < plan.out_size:
        var base = _offset_at(
            kept_index, plan.kept_strides, len(plan.kept_axes)
        )
        var mask_base = _offset_at(
            kept_index, plan.mask_kept_strides, len(plan.kept_axes)
        )
        var cell_acc = acc
        if plan.pairwise_whole:
            if has_mask:
                var rr = List[Scalar[dt]]()
                var ri = List[Scalar[dt]]()
                for _ in range(plan.red_count):
                    var off = base + _offset_at(
                        red_index, plan.red_strides, nred
                    )
                    if (
                        mask_ptr.unsafe_load(
                            mask_base
                            + _offset_at(red_index, plan.mask_red_strides, nred)
                        )
                        != 0
                    ):
                        var value = load_complex_scalar[dt](in_ptr, off)
                        rr.append(value.re)
                        ri.append(value.im)
                    if nred > 0:
                        _ = _advance_red(plan, red_index, nred)
                if len(rr) > 0:
                    var part = _pairwise_complex[dt](rr, ri, 0, 2 * len(rr))
                    cell_acc = ComplexSIMD[dt, 1](
                        cell_acc.re + part[0], cell_acc.im + part[1]
                    )
            elif plan.red_count > 0:
                var part = _pairwise_complex_ptr[dt](
                    in_ptr, base, 2 * plan.red_count
                )
                cell_acc = ComplexSIMD[dt, 1](
                    cell_acc.re + part[0], cell_acc.im + part[1]
                )
        elif plan.run_mode:
            var outer_count = 1
            for r in range(nred - 1):
                outer_count *= plan.red_shape[r]
            var outer_index = List[Int](length=_at_least_one(nred - 1), fill=0)
            var run_length = plan.red_shape[nred - 1]
            var run_stride = plan.red_strides[nred - 1]
            var contiguous_run = run_stride == itemsize
            for _ in range(outer_count):
                var run_base = base + _offset_at(
                    outer_index, plan.red_strides, nred - 1
                )
                var run_mask_base = mask_base + _offset_at(
                    outer_index, plan.mask_red_strides, nred - 1
                )
                if run_length > 0 and not has_mask and contiguous_run:
                    var part = _pairwise_complex_ptr[dt](
                        in_ptr, run_base, 2 * run_length
                    )
                    cell_acc = ComplexSIMD[dt, 1](
                        cell_acc.re + part[0], cell_acc.im + part[1]
                    )
                elif run_length > 0:
                    var rr = List[Scalar[dt]]()
                    var ri = List[Scalar[dt]]()
                    for k in range(run_length):
                        if (
                            not has_mask
                            or mask_ptr.unsafe_load(
                                run_mask_base
                                + k * plan.mask_red_strides[nred - 1]
                            )
                            != 0
                        ):
                            var value = load_complex_scalar[dt](
                                in_ptr, run_base + k * run_stride
                            )
                            rr.append(value.re)
                            ri.append(value.im)
                    if len(rr) > 0:
                        var part = _pairwise_complex[dt](rr, ri, 0, 2 * len(rr))
                        cell_acc = ComplexSIMD[dt, 1](
                            cell_acc.re + part[0], cell_acc.im + part[1]
                        )
                if nred > 1:
                    _ = _advance(outer_index, plan.red_shape, nred - 1)
        else:
            for _ in range(plan.red_count):
                var off = base + _offset_at(red_index, plan.red_strides, nred)
                if (
                    not has_mask
                    or mask_ptr.unsafe_load(
                        mask_base
                        + _offset_at(red_index, plan.mask_red_strides, nred)
                    )
                    != 0
                ):
                    var value = load_complex_scalar[dt](in_ptr, off)
                    cell_acc = ComplexSIMD[dt, 1](
                        cell_acc.re + value.re, cell_acc.im + value.im
                    )
                if nred > 0:
                    _ = _advance_red(plan, red_index, nred)
        store_complex_scalar[dt](out_ptr, cell * itemsize, cell_acc)
        cell += 1
        if len(plan.kept_axes) > 0:
            _ = _advance(kept_index, plan.kept_shape, len(plan.kept_axes))


def _prod_real[
    dt: DType
](
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    initial: Optional[ScalarValue],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
) raises:
    comptime is_f16 = dt == DType.float16
    var has_mask = plan.has_mask
    var nred = len(plan.red_axes)
    var acc0 = Scalar[dt](1)
    if initial:
        acc0 = _scalar_from_raw[dt](initial.value())
    var kept_index = List[Int](
        length=_at_least_one(len(plan.kept_axes)), fill=0
    )
    var red_index = List[Int](length=_at_least_one(nred), fill=0)
    var cell = 0
    while cell < plan.out_size:
        var base = _offset_at(
            kept_index, plan.kept_strides, len(plan.kept_axes)
        )
        var mask_base = _offset_at(
            kept_index, plan.mask_kept_strides, len(plan.kept_axes)
        )
        var acc = acc0
        for _ in range(plan.red_count):
            var off = base + _offset_at(red_index, plan.red_strides, nred)
            if (
                not has_mask
                or mask_ptr.unsafe_load(
                    mask_base
                    + _offset_at(red_index, plan.mask_red_strides, nred)
                )
                != 0
            ):
                var value = load_scalar[dt](in_ptr, off)
                comptime if dt == DType.bool:
                    acc = Scalar[dt](
                        UInt8(1) if (
                            acc.cast[DType.uint8]() != 0
                            and value.cast[DType.uint8]() != 0
                        ) else UInt8(0)
                    )
                elif is_f16:
                    acc = Scalar[dt](
                        Scalar[DType.float32](acc)
                        * Scalar[DType.float32](value)
                    )
                else:
                    acc *= value
            if nred > 0:
                _ = _advance_red(plan, red_index, nred)
        store_scalar[dt](out_ptr, cell * Int(_storage_itemsize[dt]()), acc)
        cell += 1
        if len(plan.kept_axes) > 0:
            _ = _advance(kept_index, plan.kept_shape, len(plan.kept_axes))


def _prod_complex[
    dt: DType
](
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    initial: Optional[ScalarValue],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
) raises:
    var has_mask = plan.has_mask
    var nred = len(plan.red_axes)
    var itemsize = Int(_storage_itemsize[dt]()) * 2
    var acc0 = ComplexSIMD[dt, 1](Scalar[dt](1), Scalar[dt](0))
    if initial:
        acc0 = _complex_from_raw[dt](initial.value())
    var kept_index = List[Int](
        length=_at_least_one(len(plan.kept_axes)), fill=0
    )
    var red_index = List[Int](length=_at_least_one(nred), fill=0)
    var cell = 0
    while cell < plan.out_size:
        var base = _offset_at(
            kept_index, plan.kept_strides, len(plan.kept_axes)
        )
        var mask_base = _offset_at(
            kept_index, plan.mask_kept_strides, len(plan.kept_axes)
        )
        var acc = acc0
        for _ in range(plan.red_count):
            var off = base + _offset_at(red_index, plan.red_strides, nred)
            if (
                not has_mask
                or mask_ptr.unsafe_load(
                    mask_base
                    + _offset_at(red_index, plan.mask_red_strides, nred)
                )
                != 0
            ):
                var value = load_complex_scalar[dt](in_ptr, off)
                var re = acc.re * value.re - acc.im * value.im
                var im = acc.re * value.im + acc.im * value.re
                acc = ComplexSIMD[dt, 1](re, im)
            if nred > 0:
                _ = _advance_red(plan, red_index, nred)
        store_complex_scalar[dt](out_ptr, cell * itemsize, acc)
        cell += 1
        if len(plan.kept_axes) > 0:
            _ = _advance(kept_index, plan.kept_shape, len(plan.kept_axes))


# ---------------------------------------------------------------------------
# Typed kernels: min / max
# ---------------------------------------------------------------------------


def _minmax_contig[
    dt: DType, is_max: Bool
](
    ptr: Pointer[UInt8, MutUntrackedOrigin],
    base: Int,
    n: Int,
    initial_value: Scalar[dt],
    has_initial: Bool,
) -> Scalar[dt]:
    """Reduce a contiguous run for ``min``/``max`` (float32/float64).

    SIMD lanes keep the same "second operand wins ties" rule as
    :func:`_max_pair`/:func:`_min_pair`, so signed-zero bit patterns match
    the scalar reference.  A NaN anywhere in the run falls back to the exact
    scalar sequence, which also preserves the first NaN's payload.
    """
    comptime width = simd_width_of[dt]()
    comptime size = Int(size_of[dt]())
    comptime alignment = Int(align_of[dt]())

    var have = has_initial
    var result = initial_value
    if n <= 0:
        return result

    if n >= width and (Int(ptr) + base) % alignment == 0:
        var p = ptr.unsafe_bitcast[Scalar[dt]]()
        var index = base // size
        var i = 0
        var acc: SIMD[dt, width]
        if has_initial:
            acc = SIMD[dt, width](initial_value)
        else:
            acc = p.unsafe_load[width=width](index)
            i = width
        var nan_seen = not acc.eq(acc).reduce_and()
        var limit = n - (n % width)
        while i < limit:
            var v = p.unsafe_load[width=width](index + i)
            nan_seen = nan_seen or not v.eq(v).reduce_and()
            comptime if is_max:
                acc = acc.gt(v).select(acc, v)
            else:
                acc = acc.lt(v).select(acc, v)
            i += width
        if not nan_seen:
            if not has_initial:
                result = acc[0]
                have = True
                var lane = 1
                while lane < width:
                    comptime if is_max:
                        result = _max_pair[dt](result, acc[lane])
                    else:
                        result = _min_pair[dt](result, acc[lane])
                    lane += 1
            else:
                var lane = 0
                while lane < width:
                    comptime if is_max:
                        result = _max_pair[dt](result, acc[lane])
                    else:
                        result = _min_pair[dt](result, acc[lane])
                    lane += 1
            while i < n:
                var v = p.unsafe_load(index + i)
                if not have:
                    result = v
                    have = True
                elif is_max:
                    result = _max_pair[dt](result, v)
                else:
                    result = _min_pair[dt](result, v)
                i += 1
            return result

    # Scalar reference: unaligned base or a NaN in the run.
    var i = 0
    while i < n:
        var v = load_scalar[dt](ptr, base + i * size)
        if not have:
            result = v
            have = True
        elif is_max:
            result = _max_pair[dt](result, v)
        else:
            result = _min_pair[dt](result, v)
        i += 1
    return result


def _minmax_real[
    dt: DType, is_max: Bool
](
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    initial: Optional[ScalarValue],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    op_label: String,
) raises:
    var has_mask = plan.has_mask
    var nred = len(plan.red_axes)
    var has_initial = True if initial else False
    var initial_value = Scalar[dt](0)
    if initial:
        initial_value = _scalar_from_raw[dt](initial.value())
    var kept_index = List[Int](
        length=_at_least_one(len(plan.kept_axes)), fill=0
    )
    var red_index = List[Int](length=_at_least_one(nred), fill=0)
    var cell = 0
    while cell < plan.out_size:
        var base = _offset_at(
            kept_index, plan.kept_strides, len(plan.kept_axes)
        )
        var mask_base = _offset_at(
            kept_index, plan.mask_kept_strides, len(plan.kept_axes)
        )
        var acc = initial_value
        var have = has_initial
        if (
            plan.pairwise_whole
            and not has_mask
            and plan.red_count > 0
            and (not plan.f_order or nred == 1)
        ):
            comptime if dt == DType.float32 or dt == DType.float64:
                acc = _minmax_contig[dt, is_max](
                    in_ptr,
                    base,
                    plan.red_count,
                    initial_value,
                    has_initial,
                )
                store_scalar[dt](
                    out_ptr, cell * Int(_storage_itemsize[dt]()), acc
                )
                cell += 1
                if len(plan.kept_axes) > 0:
                    _ = _advance(
                        kept_index, plan.kept_shape, len(plan.kept_axes)
                    )
                continue
        for _ in range(plan.red_count):
            var off = base + _offset_at(red_index, plan.red_strides, nred)
            if (
                not has_mask
                or mask_ptr.unsafe_load(
                    mask_base
                    + _offset_at(red_index, plan.mask_red_strides, nred)
                )
                != 0
            ):
                var value = load_scalar[dt](in_ptr, off)
                if not have:
                    acc = value
                    have = True
                elif is_max:
                    acc = _max_pair[dt](acc, value)
                else:
                    acc = _min_pair[dt](acc, value)
            if nred > 0:
                _ = _advance(red_index, plan.red_shape, nred)
        if not have:
            raise Error(
                String(
                    "ValueError: zero-size array to reduction operation ",
                    op_label,
                    " which has no identity",
                )
            )
        store_scalar[dt](out_ptr, cell * Int(_storage_itemsize[dt]()), acc)
        cell += 1
        if len(plan.kept_axes) > 0:
            _ = _advance(kept_index, plan.kept_shape, len(plan.kept_axes))


def _minmax_complex[
    dt: DType, is_max: Bool
](
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    initial: Optional[ScalarValue],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    op_label: String,
) raises:
    var has_mask = plan.has_mask
    var nred = len(plan.red_axes)
    var itemsize = Int(_storage_itemsize[dt]()) * 2
    var has_initial = True if initial else False
    var initial_value = ComplexSIMD[dt, 1](Scalar[dt](0), Scalar[dt](0))
    if initial:
        initial_value = _complex_from_raw[dt](initial.value())
    var kept_index = List[Int](
        length=_at_least_one(len(plan.kept_axes)), fill=0
    )
    var red_index = List[Int](length=_at_least_one(nred), fill=0)
    var cell = 0
    while cell < plan.out_size:
        var base = _offset_at(
            kept_index, plan.kept_strides, len(plan.kept_axes)
        )
        var mask_base = _offset_at(
            kept_index, plan.mask_kept_strides, len(plan.kept_axes)
        )
        var acc = initial_value
        var have = has_initial
        for _ in range(plan.red_count):
            var off = base + _offset_at(red_index, plan.red_strides, nred)
            if (
                not has_mask
                or mask_ptr.unsafe_load(
                    mask_base
                    + _offset_at(red_index, plan.mask_red_strides, nred)
                )
                != 0
            ):
                var value = load_complex_scalar[dt](in_ptr, off)
                if not have:
                    acc = value
                    have = True
                elif is_max:
                    acc = _max_complex[dt](acc, value)
                else:
                    acc = _min_complex[dt](acc, value)
            if nred > 0:
                _ = _advance(red_index, plan.red_shape, nred)
        if not have:
            raise Error(
                String(
                    "ValueError: zero-size array to reduction operation ",
                    op_label,
                    " which has no identity",
                )
            )
        store_complex_scalar[dt](out_ptr, cell * itemsize, acc)
        cell += 1
        if len(plan.kept_axes) > 0:
            _ = _advance(kept_index, plan.kept_shape, len(plan.kept_axes))


# ---------------------------------------------------------------------------
# Typed kernels: any / all
# ---------------------------------------------------------------------------


def _anyall_real[
    dt: DType, is_all: Bool
](
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
) raises:
    var has_mask = plan.has_mask
    var nred = len(plan.red_axes)
    var kept_index = List[Int](
        length=_at_least_one(len(plan.kept_axes)), fill=0
    )
    var red_index = List[Int](length=_at_least_one(nred), fill=0)
    var cell = 0
    while cell < plan.out_size:
        var base = _offset_at(
            kept_index, plan.kept_strides, len(plan.kept_axes)
        )
        var mask_base = _offset_at(
            kept_index, plan.mask_kept_strides, len(plan.kept_axes)
        )
        var result = True if is_all else False
        for _ in range(plan.red_count):
            var off = base + _offset_at(red_index, plan.red_strides, nred)
            if (
                not has_mask
                or mask_ptr.unsafe_load(
                    mask_base
                    + _offset_at(red_index, plan.mask_red_strides, nred)
                )
                != 0
            ):
                var value = _truthy[dt](load_scalar[dt](in_ptr, off))
                if is_all:
                    if not value:
                        result = False
                else:
                    if value:
                        result = True
            if nred > 0:
                _ = _advance(red_index, plan.red_shape, nred)
        out_ptr.unsafe_store(cell, UInt8(1) if result else UInt8(0))
        cell += 1
        if len(plan.kept_axes) > 0:
            _ = _advance(kept_index, plan.kept_shape, len(plan.kept_axes))


def _anyall_complex[
    dt: DType, is_all: Bool
](
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
) raises:
    var has_mask = plan.has_mask
    var nred = len(plan.red_axes)
    var kept_index = List[Int](
        length=_at_least_one(len(plan.kept_axes)), fill=0
    )
    var red_index = List[Int](length=_at_least_one(nred), fill=0)
    var cell = 0
    while cell < plan.out_size:
        var base = _offset_at(
            kept_index, plan.kept_strides, len(plan.kept_axes)
        )
        var mask_base = _offset_at(
            kept_index, plan.mask_kept_strides, len(plan.kept_axes)
        )
        var result = True if is_all else False
        for _ in range(plan.red_count):
            var off = base + _offset_at(red_index, plan.red_strides, nred)
            if (
                not has_mask
                or mask_ptr.unsafe_load(
                    mask_base
                    + _offset_at(red_index, plan.mask_red_strides, nred)
                )
                != 0
            ):
                var value = _truthy_complex[dt](
                    load_complex_scalar[dt](in_ptr, off)
                )
                if is_all:
                    if not value:
                        result = False
                else:
                    if value:
                        result = True
            if nred > 0:
                _ = _advance(red_index, plan.red_shape, nred)
        out_ptr.unsafe_store(cell, UInt8(1) if result else UInt8(0))
        cell += 1
        if len(plan.kept_axes) > 0:
            _ = _advance(kept_index, plan.kept_shape, len(plan.kept_axes))


# ---------------------------------------------------------------------------
# Dispatch helpers
# ---------------------------------------------------------------------------


def _dispatch_sum(
    code: DTypeCode,
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    initial: Optional[ScalarValue],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
) raises:
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _sum_complex[dt](plan, in_ptr, out_ptr, initial, mask_ptr)
            else:
                _sum_real[dt](plan, in_ptr, out_ptr, initial, mask_ptr)
            return
    raise Error("TypeError: unsupported dtype for sum")


def _dispatch_prod(
    code: DTypeCode,
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    initial: Optional[ScalarValue],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
) raises:
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                _prod_complex[dt](plan, in_ptr, out_ptr, initial, mask_ptr)
            else:
                _prod_real[dt](plan, in_ptr, out_ptr, initial, mask_ptr)
            return
    raise Error("TypeError: unsupported dtype for prod")


def _dispatch_minmax(
    code: DTypeCode,
    is_max: Bool,
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    initial: Optional[ScalarValue],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
) raises:
    var label = "maximum" if is_max else "minimum"
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                if is_max:
                    _minmax_complex[dt, True](
                        plan, in_ptr, out_ptr, initial, mask_ptr, label
                    )
                else:
                    _minmax_complex[dt, False](
                        plan, in_ptr, out_ptr, initial, mask_ptr, label
                    )
            else:
                if is_max:
                    _minmax_real[dt, True](
                        plan, in_ptr, out_ptr, initial, mask_ptr, label
                    )
                else:
                    _minmax_real[dt, False](
                        plan, in_ptr, out_ptr, initial, mask_ptr, label
                    )
            return
    raise Error("TypeError: unsupported dtype for min/max")


def _dispatch_anyall(
    code: DTypeCode,
    is_all: Bool,
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
) raises:
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                if is_all:
                    _anyall_complex[dt, True](plan, in_ptr, out_ptr, mask_ptr)
                else:
                    _anyall_complex[dt, False](plan, in_ptr, out_ptr, mask_ptr)
            else:
                if is_all:
                    _anyall_real[dt, True](plan, in_ptr, out_ptr, mask_ptr)
                else:
                    _anyall_real[dt, False](plan, in_ptr, out_ptr, mask_ptr)
            return
    raise Error("TypeError: unsupported dtype for any/all")


# ---------------------------------------------------------------------------
# Typed kernels: argmin / argmax
# ---------------------------------------------------------------------------


def _arg_real[
    dt: DType, is_max: Bool
](
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    op_label: String,
) raises:
    var nred = len(plan.red_axes)
    var kept_index = List[Int](
        length=_at_least_one(len(plan.kept_axes)), fill=0
    )
    var red_index = List[Int](length=_at_least_one(nred), fill=0)
    var cell = 0
    while cell < plan.out_size:
        if plan.red_count == 0:
            raise Error(
                String(
                    "ValueError: attempt to get ",
                    op_label,
                    " of an empty sequence",
                )
            )
        var base = _offset_at(
            kept_index, plan.kept_strides, len(plan.kept_axes)
        )
        var best = Scalar[dt](0)
        var best_index = 0
        var have = False
        var stopped = False
        var red_flat = 0
        while red_flat < plan.red_count and not stopped:
            var off = base + _offset_at(red_index, plan.red_strides, nred)
            var value = load_scalar[dt](in_ptr, off)
            comptime if (
                dt == DType.float16
                or dt == DType.float32
                or dt == DType.float64
            ):
                if _is_nan[dt](value):
                    best = value
                    best_index = red_flat
                    have = True
                    stopped = True
            if not stopped:
                if not have:
                    best = value
                    best_index = red_flat
                    have = True
                else:
                    comptime if dt == DType.bool:
                        var a = best.cast[DType.uint8]()
                        var b = value.cast[DType.uint8]()
                        if is_max:
                            if b > a:
                                best = value
                                best_index = red_flat
                        else:
                            if b < a:
                                best = value
                                best_index = red_flat
                    else:
                        if is_max:
                            if value > best:
                                best = value
                                best_index = red_flat
                        else:
                            if value < best:
                                best = value
                                best_index = red_flat
            if nred > 0:
                _ = _advance(red_index, plan.red_shape, nred)
            red_flat += 1
        store_scalar[DType.int64](
            out_ptr, cell * 8, Scalar[DType.int64](best_index)
        )
        cell += 1
        if len(plan.kept_axes) > 0:
            _ = _advance(kept_index, plan.kept_shape, len(plan.kept_axes))


def _arg_complex[
    dt: DType, is_max: Bool
](
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    op_label: String,
) raises:
    var nred = len(plan.red_axes)
    var kept_index = List[Int](
        length=_at_least_one(len(plan.kept_axes)), fill=0
    )
    var red_index = List[Int](length=_at_least_one(nred), fill=0)
    var cell = 0
    while cell < plan.out_size:
        if plan.red_count == 0:
            raise Error(
                String(
                    "ValueError: attempt to get ",
                    op_label,
                    " of an empty sequence",
                )
            )
        var base = _offset_at(
            kept_index, plan.kept_strides, len(plan.kept_axes)
        )
        var best = ComplexSIMD[dt, 1](Scalar[dt](0), Scalar[dt](0))
        var best_index = 0
        var have = False
        var stopped = False
        var red_flat = 0
        while red_flat < plan.red_count and not stopped:
            var off = base + _offset_at(red_index, plan.red_strides, nred)
            var value = load_complex_scalar[dt](in_ptr, off)
            if _complex_is_nan[dt](value):
                best = value
                best_index = red_flat
                have = True
                stopped = True
            if not stopped:
                if not have:
                    best = value
                    best_index = red_flat
                    have = True
                elif is_max:
                    if _complex_gt[dt](value, best):
                        best = value
                        best_index = red_flat
                else:
                    if _complex_lt[dt](value, best):
                        best = value
                        best_index = red_flat
            if nred > 0:
                _ = _advance(red_index, plan.red_shape, nred)
            red_flat += 1
        store_scalar[DType.int64](
            out_ptr, cell * 8, Scalar[DType.int64](best_index)
        )
        cell += 1
        if len(plan.kept_axes) > 0:
            _ = _advance(kept_index, plan.kept_shape, len(plan.kept_axes))


def _dispatch_arg(
    code: DTypeCode,
    is_max: Bool,
    plan: ReducePlan,
    in_ptr: Pointer[UInt8, MutUntrackedOrigin],
    out_ptr: Pointer[UInt8, MutUntrackedOrigin],
    op_label: String,
) raises:
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime dt = STORAGE[i]
            comptime if i == 12 or i == 13:
                if is_max:
                    _arg_complex[dt, True](plan, in_ptr, out_ptr, op_label)
                else:
                    _arg_complex[dt, False](plan, in_ptr, out_ptr, op_label)
            else:
                if is_max:
                    _arg_real[dt, True](plan, in_ptr, out_ptr, op_label)
                else:
                    _arg_real[dt, False](plan, in_ptr, out_ptr, op_label)
            return
    raise Error("TypeError: unsupported dtype for argmin/argmax")


# ---------------------------------------------------------------------------
# Finish helpers
# ---------------------------------------------------------------------------


def _finish(var temp: NDArray, imm out: Optional[NDArray]) raises -> NDArray:
    if out:
        copyto(out.value(), temp, casting="unsafe")
        return out.value()
    return temp^


def _check_arg_out(
    imm out: Optional[NDArray], imm expected: List[Int], op_label: String
) raises:
    if not out:
        return
    if not out.value().flags_writeable():
        raise Error("ValueError: output array is read-only")
    if not _shape_matches(out.value(), expected):
        raise Error(
            String(
                "ValueError: output array does not match result of np.",
                op_label,
                ".",
            )
        )
    if not can_cast(
        out.value().dtype().code, DTypeCode.INT64, CastingRule.SAFE
    ):
        var kind = "scalar" if out.value().ndim() == 0 else "array data"
        raise Error(
            String(
                "TypeError: Cannot cast ",
                kind,
                " from dtype('",
                out.value().dtype().name(),
                "') to dtype('int64') according to the rule 'safe'",
            )
        )


# ---------------------------------------------------------------------------
# sum
# ---------------------------------------------------------------------------


def _sum_impl(
    a: NDArray,
    imm red_axes: List[Int],
    axis_none: Bool,
    dtype: Optional[DTypeDesc],
    imm out: Optional[NDArray],
    keepdims: Bool,
    initial: Optional[ScalarValue],
    where: Optional[NDArray],
) raises -> NDArray:
    var code = _sum_code(a.dtype().code)
    if dtype:
        code = dtype.value().code
    var plan0 = ReducePlan(a, red_axes, keepdims, where, axis_none)
    _check_out(out, plan0, "add", keepdims, where)

    var work = a
    if a.dtype().code != code:
        work = a.astype(DTypeDesc(code), order="K", casting="unsafe")
    var plan = ReducePlan(work, red_axes, keepdims, where, axis_none)
    var temp = NDArray(plan.out_shape, DTypeDesc(code))
    var init_conv: Optional[ScalarValue] = None
    if initial:
        init_conv = convert_fill(initial.value(), DTypeDesc(code))
    var mask_ptr = temp.data_ptr()
    if where:
        mask_ptr = where.value().data_ptr()
    _dispatch_sum(
        code, plan, work.data_ptr(), temp.data_ptr(), init_conv, mask_ptr
    )
    _ = work.size()
    return _finish(temp^, out)


def sum(
    a: NDArray,
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm initial: Optional[ScalarValue] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _sum_impl(
        a, _all_axes(a.ndim()), True, dtype, out, keepdims, initial, where
    )


def sum(
    a: NDArray,
    axis: Int,
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm initial: Optional[ScalarValue] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_int(axis, a.ndim(), True)
    return _sum_impl(a, axes, False, dtype, out, keepdims, initial, where)


def sum(
    a: NDArray,
    axis: List[Int],
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm initial: Optional[ScalarValue] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_list(axis, a.ndim())
    return _sum_impl(a, axes, False, dtype, out, keepdims, initial, where)


# ---------------------------------------------------------------------------
# prod
# ---------------------------------------------------------------------------


def _prod_impl(
    a: NDArray,
    imm red_axes: List[Int],
    axis_none: Bool,
    dtype: Optional[DTypeDesc],
    imm out: Optional[NDArray],
    keepdims: Bool,
    initial: Optional[ScalarValue],
    where: Optional[NDArray],
) raises -> NDArray:
    var code = _sum_code(a.dtype().code)
    if dtype:
        code = dtype.value().code
    var plan0 = ReducePlan(a, red_axes, keepdims, where, axis_none)
    _check_out(out, plan0, "multiply", keepdims, where)

    var work = a
    if a.dtype().code != code:
        work = a.astype(DTypeDesc(code), order="K", casting="unsafe")
    var plan = ReducePlan(work, red_axes, keepdims, where, axis_none)
    var temp = NDArray(plan.out_shape, DTypeDesc(code))
    var init_conv: Optional[ScalarValue] = None
    if initial:
        init_conv = convert_fill(initial.value(), DTypeDesc(code))
    var mask_ptr = temp.data_ptr()
    if where:
        mask_ptr = where.value().data_ptr()
    _dispatch_prod(
        code, plan, work.data_ptr(), temp.data_ptr(), init_conv, mask_ptr
    )
    _ = work.size()
    return _finish(temp^, out)


def prod(
    a: NDArray,
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm initial: Optional[ScalarValue] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _prod_impl(
        a, _all_axes(a.ndim()), True, dtype, out, keepdims, initial, where
    )


def prod(
    a: NDArray,
    axis: Int,
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm initial: Optional[ScalarValue] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_int(axis, a.ndim(), True)
    return _prod_impl(a, axes, False, dtype, out, keepdims, initial, where)


def prod(
    a: NDArray,
    axis: List[Int],
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm initial: Optional[ScalarValue] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_list(axis, a.ndim())
    return _prod_impl(a, axes, False, dtype, out, keepdims, initial, where)


# ---------------------------------------------------------------------------
# min / max
# ---------------------------------------------------------------------------


def _minmax_impl(
    a: NDArray,
    imm red_axes: List[Int],
    axis_none: Bool,
    is_max: Bool,
    imm out: Optional[NDArray],
    keepdims: Bool,
    initial: Optional[ScalarValue],
    where: Optional[NDArray],
) raises -> NDArray:
    var label = "maximum" if is_max else "minimum"
    if where and not initial:
        raise Error(
            String(
                "ValueError: reduction operation '",
                label,
                (
                    "' does not have an identity, so to use a where mask"
                    " one has to specify 'initial'"
                ),
            )
        )
    var code = a.dtype().code
    var plan = ReducePlan(a, red_axes, keepdims, where, axis_none)
    _check_out(out, plan, label, keepdims, where)
    var temp = NDArray(plan.out_shape, a.dtype())
    var init_conv: Optional[ScalarValue] = None
    if initial:
        init_conv = convert_fill(initial.value(), a.dtype())
    var mask_ptr = temp.data_ptr()
    if where:
        mask_ptr = where.value().data_ptr()
    _dispatch_minmax(
        code,
        is_max,
        plan,
        a.data_ptr(),
        temp.data_ptr(),
        init_conv,
        mask_ptr,
    )
    _ = a.size()
    return _finish(temp^, out)


def min(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm initial: Optional[ScalarValue] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _minmax_impl(
        a, _all_axes(a.ndim()), True, False, out, keepdims, initial, where
    )


def min(
    a: NDArray,
    axis: Int,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm initial: Optional[ScalarValue] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_int(axis, a.ndim(), True)
    return _minmax_impl(
        a, axes, False, False, out, keepdims, initial, where
    )


def min(
    a: NDArray,
    axis: List[Int],
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm initial: Optional[ScalarValue] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_list(axis, a.ndim())
    return _minmax_impl(
        a, axes, False, False, out, keepdims, initial, where
    )


def max(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm initial: Optional[ScalarValue] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _minmax_impl(
        a, _all_axes(a.ndim()), True, True, out, keepdims, initial, where
    )


def max(
    a: NDArray,
    axis: Int,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm initial: Optional[ScalarValue] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_int(axis, a.ndim(), True)
    return _minmax_impl(
        a, axes, False, True, out, keepdims, initial, where
    )


def max(
    a: NDArray,
    axis: List[Int],
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm initial: Optional[ScalarValue] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_list(axis, a.ndim())
    return _minmax_impl(
        a, axes, False, True, out, keepdims, initial, where
    )


# ---------------------------------------------------------------------------
# any / all
# ---------------------------------------------------------------------------


def _anyall_impl(
    a: NDArray,
    imm red_axes: List[Int],
    axis_none: Bool,
    is_all: Bool,
    imm out: Optional[NDArray],
    keepdims: Bool,
    where: Optional[NDArray],
) raises -> NDArray:
    var label = "logical_and" if is_all else "logical_or"
    var plan = ReducePlan(a, red_axes, keepdims, where, axis_none)
    _check_out(out, plan, label, keepdims, where)
    var temp = NDArray(plan.out_shape, DTypeDesc(DTypeCode.BOOL))
    var mask_ptr = temp.data_ptr()
    if where:
        mask_ptr = where.value().data_ptr()
    _dispatch_anyall(
        a.dtype().code,
        is_all,
        plan,
        a.data_ptr(),
        temp.data_ptr(),
        mask_ptr,
    )
    _ = a.size()
    return _finish(temp^, out)


def any(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _anyall_impl(
        a, _all_axes(a.ndim()), True, False, out, keepdims, where
    )


def any(
    a: NDArray,
    axis: Int,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_int(axis, a.ndim(), True)
    return _anyall_impl(a, axes, False, False, out, keepdims, where)


def any(
    a: NDArray,
    axis: List[Int],
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_list(axis, a.ndim())
    return _anyall_impl(a, axes, False, False, out, keepdims, where)


def all(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _anyall_impl(
        a, _all_axes(a.ndim()), True, True, out, keepdims, where
    )


def all(
    a: NDArray,
    axis: Int,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_int(axis, a.ndim(), True)
    return _anyall_impl(a, axes, False, True, out, keepdims, where)


def all(
    a: NDArray,
    axis: List[Int],
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_list(axis, a.ndim())
    return _anyall_impl(a, axes, False, True, out, keepdims, where)


# ---------------------------------------------------------------------------
# argmin / argmax
# ---------------------------------------------------------------------------


def _arg_impl(
    a: NDArray,
    imm red_axes: List[Int],
    axis_none: Bool,
    is_max: Bool,
    imm out: Optional[NDArray],
    keepdims: Bool,
) raises -> NDArray:
    var label = "argmax" if is_max else "argmin"
    var plan = ReducePlan(a, red_axes, keepdims, None, axis_none)
    _check_arg_out(out, plan.out_shape, label)
    var temp = NDArray(plan.out_shape, DTypeDesc(DTypeCode.INT64))
    _dispatch_arg(
        a.dtype().code,
        is_max,
        plan,
        a.data_ptr(),
        temp.data_ptr(),
        label,
    )
    _ = a.size()
    return _finish(temp^, out)


def argmin(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
) raises -> NDArray:
    return _arg_impl(a, _all_axes(a.ndim()), True, False, out, keepdims)


def argmin(
    a: NDArray,
    axis: Int,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
) raises -> NDArray:
    var axes = _normalize_arg_axis(axis, a.ndim())
    return _arg_impl(a, axes, False, False, out, keepdims)


def argmax(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
) raises -> NDArray:
    return _arg_impl(a, _all_axes(a.ndim()), True, True, out, keepdims)


def argmax(
    a: NDArray,
    axis: Int,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
) raises -> NDArray:
    var axes = _normalize_arg_axis(axis, a.ndim())
    return _arg_impl(a, axes, False, True, out, keepdims)


def argmin(
    a: NDArray,
    axis: List[Int],
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
) raises -> NDArray:
    _ = a
    _ = out
    _ = keepdims
    raise Error("TypeError: 'tuple' object cannot be interpreted as an integer")


def argmax(
    a: NDArray,
    axis: List[Int],
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
) raises -> NDArray:
    _ = a
    _ = out
    _ = keepdims
    raise Error("TypeError: 'tuple' object cannot be interpreted as an integer")


# ---------------------------------------------------------------------------
# mean
# ---------------------------------------------------------------------------


def _counts_array(
    plan: ReducePlan, mask_ptr: Pointer[UInt8, MutUntrackedOrigin]
) raises -> NDArray:
    var temp = NDArray(plan.out_shape, DTypeDesc(DTypeCode.INT64))
    if not plan.has_mask:
        for cell in range(plan.out_size):
            store_scalar[DType.int64](
                temp.data_ptr(), cell * 8, Scalar[DType.int64](plan.red_count)
            )
        return temp^

    var nred = len(plan.red_axes)
    var kept_index = List[Int](
        length=_at_least_one(len(plan.kept_axes)), fill=0
    )
    var red_index = List[Int](length=_at_least_one(nred), fill=0)
    var cell = 0
    while cell < plan.out_size:
        var mask_base = _offset_at(
            kept_index, plan.mask_kept_strides, len(plan.kept_axes)
        )
        var count = 0
        for _ in range(plan.red_count):
            var off = mask_base + _offset_at(
                red_index, plan.mask_red_strides, nred
            )
            if mask_ptr.unsafe_load(off) != 0:
                count += 1
            if nred > 0:
                _ = _advance(red_index, plan.red_shape, nred)
        store_scalar[DType.int64](
            temp.data_ptr(), cell * 8, Scalar[DType.int64](count)
        )
        cell += 1
        if len(plan.kept_axes) > 0:
            _ = _advance(kept_index, plan.kept_shape, len(plan.kept_axes))
    return temp^


def _round_real(value: Float64, code: DTypeCode) -> Float64:
    if code == DTypeCode.FLOAT16:
        return Float64(Scalar[DType.float16](value))
    if code == DTypeCode.FLOAT32:
        return Float64(Scalar[DType.float32](value))
    if code == DTypeCode.FLOAT64:
        return value
    if is_integer(code) or is_boolean(code):
        return Float64(Int64(value))
    return value


def _round_component(value: Float64, code: DTypeCode) -> Float64:
    if code == DTypeCode.FLOAT32:
        return Float64(Scalar[DType.float32](value))
    return value


def _cast_sum_to_code(value: Float64, code: DTypeCode) -> Float64:
    """Round a real/imag component like a store into ``code``.

    Float-to-bool casts are nonzero tests, unlike the integer truncation used
    for the other integral dtypes.
    """
    if is_complex(code):
        return _round_component(value, _real_component_code(code))
    if is_boolean(code):
        return 1.0 if value != 0.0 else 0.0
    return _round_real(value, code)


def _raw_float(value: ScalarValue) -> Float64:
    var code = value.dtype.code
    if is_boolean(code):
        return Float64(value.raw_lo() & UInt64(1))
    if is_signed(code):
        var bits = value.raw_lo()
        if code == DTypeCode.INT8:
            return Float64(bitcast[DType.int8](UInt8(bits)))
        if code == DTypeCode.INT16:
            return Float64(bitcast[DType.int16](UInt16(bits)))
        if code == DTypeCode.INT32:
            return Float64(bitcast[DType.int32](UInt32(bits)))
        return Float64(bitcast[DType.int64](bits))
    if is_unsigned(code):
        return Float64(value.raw_lo())
    if code == DTypeCode.FLOAT16:
        return Float64(bitcast[DType.float16](UInt16(value.raw_lo())))
    if code == DTypeCode.FLOAT32:
        return Float64(bitcast[DType.float32](UInt32(value.raw_lo())))
    if code == DTypeCode.FLOAT64:
        return Float64(bitcast[DType.float64](value.raw_lo()))
    return 0.0


def _raw_real_part(value: ScalarValue) -> Float64:
    var code = value.dtype.code
    if code == DTypeCode.COMPLEX64:
        return Float64(bitcast[DType.float32](UInt32(value.raw_lo())))
    if code == DTypeCode.COMPLEX128:
        return Float64(bitcast[DType.float64](value.raw_lo()))
    return _raw_float(value)


def _raw_imag_part(value: ScalarValue) -> Float64:
    var code = value.dtype.code
    if code == DTypeCode.COMPLEX64:
        return Float64(bitcast[DType.float32](UInt32(value.raw_lo() >> 32)))
    if code == DTypeCode.COMPLEX128:
        return Float64(bitcast[DType.float64](value.raw_hi()))
    return 0.0


def _store_f64(array: NDArray, cell: Int, value: Float64, code: DTypeCode):
    var raw = cast_raw(ScalarValue.from_float(value), DTypeDesc(code))
    store_scalar_value(
        array.data_ptr(), cell * Int(_code_itemsize(code)), DTypeDesc(code), raw
    )


def _store_complex(
    array: NDArray,
    cell: Int,
    re: Float64,
    im: Float64,
    code: DTypeCode,
):
    var value = ScalarValue.from_complex(ComplexSIMD[DType.float64, 1](re, im))
    var raw = cast_raw(value, DTypeDesc(code))
    store_scalar_value(
        array.data_ptr(), cell * Int(_code_itemsize(code)), DTypeDesc(code), raw
    )


def _code_itemsize(code: DTypeCode) -> UInt8:
    comptime for i in range(N_DTYPES):
        if Int(code.value) == i:
            comptime if i == 0 or i == 1 or i == 2:
                return 1
            elif i == 3 or i == 4 or i == 9:
                return 2
            elif i == 5 or i == 6 or i == 10:
                return 4
            elif i == 7 or i == 8 or i == 11 or i == 12:
                return 8
            else:
                return 16
    return 0


@always_inline
def _complex_divide(
    ar: Float64, ai: Float64, br: Float64, bi: Float64, code: DTypeCode
) -> Tuple[Float64, Float64]:
    """NumPy's complex ``divide`` loop (``loops.c.src``).

    The real/imaginary components are combined with ``rat``/``scl`` and a
    reciprocal multiply rather than two direct divisions; the last bit of the
    result depends on that exact operation order.
    """
    if _real_component_code(code) == DTypeCode.FLOAT32:
        var ar32 = Scalar[DType.float32](ar)
        var ai32 = Scalar[DType.float32](ai)
        var br32 = Scalar[DType.float32](br)
        var bi32 = Scalar[DType.float32](bi)
        var br_abs = abs(br32)
        var bi_abs = abs(bi32)
        if br_abs >= bi_abs:
            if br_abs == Scalar[DType.float32](0.0) and bi_abs == Scalar[
                DType.float32
            ](0.0):
                var re = ar32 / br_abs
                var im = ai32 / bi_abs
                if ar32 == Scalar[DType.float32](0.0):
                    re = Scalar[DType.float32](_neg_nan64())
                if ai32 == Scalar[DType.float32](0.0):
                    im = Scalar[DType.float32](_neg_nan64())
                return (Float64(re), Float64(im))
            var rat = bi32 / br32
            var scl = Scalar[DType.float32](1.0) / (br32 + bi32 * rat)
            return (
                Float64((ar32 + ai32 * rat) * scl),
                Float64((ai32 - ar32 * rat) * scl),
            )
        var rat = br32 / bi32
        var scl = Scalar[DType.float32](1.0) / (bi32 + br32 * rat)
        return (
            Float64((ar32 * rat + ai32) * scl),
            Float64((ai32 * rat - ar32) * scl),
        )
    var br_abs = abs(br)
    var bi_abs = abs(bi)
    if br_abs >= bi_abs:
        if br_abs == 0.0 and bi_abs == 0.0:
            var re = ar / br_abs
            var im = ai / bi_abs
            if ar == 0.0:
                re = _neg_nan64()
            if ai == 0.0:
                im = _neg_nan64()
            return (re, im)
        var rat = bi / br
        var scl = 1.0 / (br + bi * rat)
        return ((ar + ai * rat) * scl, (ai - ar * rat) * scl)
    var rat = br / bi
    var scl = 1.0 / (bi + br * rat)
    return ((ar * rat + ai) * scl, (ai * rat - ar) * scl)


def _divide_sum(
    sum_value: ScalarValue,
    count: Int,
    sum_code: DTypeCode,
    result_code: DTypeCode,
    scalar_output: Bool,
) -> Tuple[Float64, Float64]:
    """Divide a sum exactly the way ``numpy.mean`` does.

    With an array result NumPy's ``true_divide(..., out=ret)`` keeps the
    division in the sum/output dtype; its scalar fallback divides two NumPy
    scalars, which promotes float16/float32/complex64 to float64/complex128
    before casting back.  The float16 loop is ``HALF_divide``: a float32
    division rounded back to float16, not a float16-precision division.
    """
    var sr = _raw_real_part(sum_value)
    var si = _raw_imag_part(sum_value)
    var divisor = Float64(count)
    if is_complex(sum_code) or is_complex(result_code):
        var div_code = result_code
        if scalar_output and result_code == DTypeCode.COMPLEX64:
            div_code = DTypeCode.COMPLEX128
        return _complex_divide(sr, si, divisor, 0.0, div_code)
    if result_code == DTypeCode.FLOAT16:
        if count == 0:
            return (_neg_nan64(), 0.0)
        if scalar_output:
            return (Float64(Scalar[DType.float16](sr / divisor)), 0.0)
        return (
            Float64(
                Scalar[DType.float16](
                    Scalar[DType.float32](sr) / Scalar[DType.float32](divisor)
                )
            ),
            0.0,
        )
    if result_code == DTypeCode.FLOAT32:
        if count == 0:
            return (_neg_nan64(), 0.0)
        if scalar_output:
            return (Float64(Scalar[DType.float32](sr / divisor)), 0.0)
        return (
            Float64(Scalar[DType.float32](sr) / Scalar[DType.float32](divisor)),
            0.0,
        )
    if result_code == DTypeCode.FLOAT64:
        if count == 0:
            return (_neg_nan64(), 0.0)
        return (sr / divisor, 0.0)
    if is_boolean(result_code):
        if count == 0:
            return (1.0, 0.0)
        var q = sr / divisor
        return (1.0 if q != 0.0 else 0.0, 0.0)
    if is_integer(result_code):
        if count == 0:
            return (0.0, 0.0)
        return (Float64(Int64(sr / divisor)), 0.0)
    return (sr, si)


def _mean_impl(
    a: NDArray,
    imm red_axes: List[Int],
    axis_none: Bool,
    dtype: Optional[DTypeDesc],
    imm out: Optional[NDArray],
    keepdims: Bool,
    where: Optional[NDArray],
) raises -> NDArray:
    var code = _mean_code(a.dtype().code)
    var result_code = code
    if dtype:
        code = dtype.value().code
        result_code = code
    elif a.dtype().code == DTypeCode.FLOAT16:
        result_code = DTypeCode.FLOAT16

    var plan0 = ReducePlan(a, red_axes, keepdims, where, axis_none)
    _check_out(out, plan0, "add", keepdims, where)

    if out:
        # NumPy passes ``out`` straight to ``umr_sum`` and then divides in
        # place: the accumulation is rounded to the out dtype *before* the
        # division.  This is observable for e.g. float16 input with a float64
        # out or with an integer out.  When ``_mean`` leaves ``dtype`` as None
        # the reduce loop uses ``result_type(input, out)``; int/bool and
        # float16 inputs always get an explicit dtype (float64/float32).
        var out_code = out.value().dtype().code
        var sum_code = code
        if not dtype:
            if (
                a.dtype().code != DTypeCode.FLOAT16
                and not is_integer(a.dtype().code)
                and not is_boolean(a.dtype().code)
            ):
                sum_code = _promote_code(code, out_code)
        _ = _sum_impl(
            a,
            red_axes,
            axis_none,
            DTypeDesc(sum_code),
            out,
            keepdims,
            None,
            where,
        )
        var plan = ReducePlan(a, red_axes, keepdims, where, axis_none)
        var counts: NDArray
        if where:
            counts = _counts_array(plan, where.value().data_ptr())
        else:
            counts = _counts_array(plan, out.value().data_ptr())
        var out_itemsize = Int(_code_itemsize(out_code))
        for cell in range(plan.out_size):
            var sum_value = load_scalar_value(
                out.value().data_ptr(),
                cell * out_itemsize,
                DTypeDesc(out_code),
            )
            var count = Int(
                load_scalar[DType.int64](counts.data_ptr(), cell * 8)
            )
            var quotient = _divide_sum(
                sum_value, count, out_code, out_code, False
            )
            if is_complex(out_code):
                _store_complex(
                    out.value(), cell, quotient[0], quotient[1], out_code
                )
            else:
                _store_f64(out.value(), cell, quotient[0], out_code)
        return out.value()

    var sum_arr = _sum_impl(
        a,
        red_axes,
        axis_none,
        DTypeDesc(code),
        None,
        True,
        None,
        where,
    )
    var plan = ReducePlan(a, red_axes, keepdims, where, axis_none)
    var scalar_output = len(plan.out_shape) == 0
    var counts: NDArray
    if where:
        counts = _counts_array(plan, where.value().data_ptr())
    else:
        counts = _counts_array(plan, sum_arr.data_ptr())

    var temp = NDArray(plan.out_shape, DTypeDesc(result_code))
    var sum_itemsize = Int(_code_itemsize(code))
    for cell in range(plan.out_size):
        var sum_value = load_scalar_value(
            sum_arr.data_ptr(), cell * sum_itemsize, DTypeDesc(code)
        )
        var count = Int(load_scalar[DType.int64](counts.data_ptr(), cell * 8))
        var quotient = _divide_sum(
            sum_value, count, code, result_code, scalar_output
        )
        if is_complex(result_code):
            _store_complex(temp, cell, quotient[0], quotient[1], result_code)
        else:
            _store_f64(temp, cell, quotient[0], result_code)
    keep_alive(sum_arr)
    keep_alive(counts)
    return _finish(temp^, out)


def mean(
    a: NDArray,
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _mean_impl(
        a, _all_axes(a.ndim()), True, dtype, out, keepdims, where
    )


def mean(
    a: NDArray,
    axis: Int,
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_int(axis, a.ndim(), False)
    return _mean_impl(a, axes, False, dtype, out, keepdims, where)


def mean(
    a: NDArray,
    axis: List[Int],
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_list(axis, a.ndim())
    return _mean_impl(a, axes, False, dtype, out, keepdims, where)


# ---------------------------------------------------------------------------
# var / std
# ---------------------------------------------------------------------------


def _sum_f64_values(
    imm values: List[Float64], code: DTypeCode
) -> Tuple[Float64, Float64]:
    if code == DTypeCode.FLOAT16:
        var f32 = List[Scalar[DType.float32]]()
        for value in values:
            f32.append(Scalar[DType.float32](Scalar[DType.float16](value)))
        var result = _pairwise_float[DType.float32](f32, 0, len(f32))
        return (Float64(Scalar[DType.float16](result)), 0.0)
    if code == DTypeCode.FLOAT32:
        var f32 = List[Scalar[DType.float32]]()
        for value in values:
            f32.append(Scalar[DType.float32](value))
        return (Float64(_pairwise_float[DType.float32](f32, 0, len(f32))), 0.0)
    if code == DTypeCode.FLOAT64:
        var f64 = List[Scalar[DType.float64]]()
        for value in values:
            f64.append(Scalar[DType.float64](value))
        return (Float64(_pairwise_float[DType.float64](f64, 0, len(f64))), 0.0)
    if code == DTypeCode.COMPLEX64:
        var rr = List[Scalar[DType.float32]]()
        var ri = List[Scalar[DType.float32]]()
        for value in values:
            rr.append(Scalar[DType.float32](value))
            ri.append(Scalar[DType.float32](0.0))
        var part = _pairwise_complex_impl[DType.float32](rr, ri, 0, 2 * len(rr))
        return (Float64(part[0]), Float64(part[1]))
    if code == DTypeCode.COMPLEX128:
        var rr = List[Scalar[DType.float64]]()
        var ri = List[Scalar[DType.float64]]()
        for value in values:
            rr.append(Scalar[DType.float64](value))
            ri.append(Scalar[DType.float64](0.0))
        var part = _pairwise_complex_impl[DType.float64](rr, ri, 0, 2 * len(rr))
        return (Float64(part[0]), Float64(part[1]))
    # Integer second sum: values are already truncated; wrap like C.
    var acc = Int64(0)
    for value in values:
        acc += Int64(value)
    return (Float64(acc), 0.0)


def _var_square(
    element: ScalarValue,
    mean_value: ScalarValue,
    input_code: DTypeCode,
    mean_code: DTypeCode,
) -> Float64:
    var x_code = _promote_code(input_code, mean_code)
    if is_complex(x_code):
        var cf = _real_component_code(x_code)
        var er = _raw_real_part(element)
        var ei = _raw_imag_part(element)
        var mr = _raw_real_part(mean_value)
        var mi = _raw_imag_part(mean_value)
        var dr = _round_component(er - mr, cf)
        var di = _round_component(ei - mi, cf)
        var p1 = _round_component(dr * dr, cf)
        var p2 = _round_component(di * di, cf)
        return _round_component(p1 + p2, cf)
    var e = _raw_float(element)
    var m = _raw_float(mean_value)
    var d = _round_real(e - m, x_code)
    return _round_real(d * d, x_code)


def _divide_var(
    sr: Float64,
    si: Float64,
    divisor: Float64,
    code: DTypeCode,
    scalar_output: Bool,
) -> Tuple[Float64, Float64]:
    """Divide a squared-deviation sum like ``numpy.var``.

    The scalar fallback promotes float16/float32 to float64 (and complex64 to
    complex128) before casting back; the array path divides in place.  For
    float16 the in-place loop is ``HALF_divide``: float32 arithmetic rounded
    to float16.
    """
    if is_complex(code):
        var div_code = code
        if scalar_output and code == DTypeCode.COMPLEX64:
            div_code = DTypeCode.COMPLEX128
        return _complex_divide(sr, si, divisor, 0.0, div_code)
    if code == DTypeCode.FLOAT16:
        if divisor == 0.0 and sr == 0.0:
            return (_neg_nan64(), 0.0)
        if scalar_output:
            return (Float64(Scalar[DType.float16](sr / divisor)), 0.0)
        return (
            Float64(
                Scalar[DType.float16](
                    Scalar[DType.float32](sr) / Scalar[DType.float32](divisor)
                )
            ),
            0.0,
        )
    if code == DTypeCode.FLOAT32:
        if divisor == 0.0 and sr == 0.0:
            return (_neg_nan64(), 0.0)
        if scalar_output:
            return (Float64(Scalar[DType.float32](sr / divisor)), 0.0)
        return (
            Float64(Scalar[DType.float32](sr) / Scalar[DType.float32](divisor)),
            0.0,
        )
    if code == DTypeCode.FLOAT64:
        if divisor == 0.0 and sr == 0.0:
            return (_neg_nan64(), 0.0)
        return (sr / divisor, 0.0)
    if is_boolean(code):
        var q = sr / divisor
        return (1.0 if q != 0.0 else 0.0, 0.0)
    if is_integer(code):
        return (Float64(Int64(sr / divisor)), 0.0)
    return (sr, si)


def _sqrt_error(code: DTypeCode, out_code: DTypeCode) raises:
    raise Error(
        String(
            "UFuncTypeError: Cannot cast ufunc 'sqrt' output from dtype('",
            DTypeDesc(code).name(),
            "') to dtype('",
            DTypeDesc(out_code).name(),
            "') with casting rule 'same_kind'",
        )
    )


def _sqrt_in_place(array: NDArray, code: DTypeCode) raises:
    if code == DTypeCode.FLOAT16:
        for cell in range(array.size()):
            var value = load_scalar[DType.float16](array.data_ptr(), cell * 2)
            store_scalar[DType.float16](
                array.data_ptr(),
                cell * 2,
                Scalar[DType.float16](math_sqrt(Float32(value))),
            )
        return
    if code == DTypeCode.FLOAT32:
        for cell in range(array.size()):
            var value = load_scalar[DType.float32](array.data_ptr(), cell * 4)
            store_scalar[DType.float32](
                array.data_ptr(), cell * 4, math_sqrt(value)
            )
        return
    if code == DTypeCode.FLOAT64:
        for cell in range(array.size()):
            var value = load_scalar[DType.float64](array.data_ptr(), cell * 8)
            store_scalar[DType.float64](
                array.data_ptr(), cell * 8, math_sqrt(value)
            )
        return
    if code == DTypeCode.COMPLEX64:
        for cell in range(array.size()):
            var value = load_complex_scalar[DType.float32](
                array.data_ptr(), cell * 8
            )
            var result = _libm_csqrt[DType.float32](value)
            store_complex_scalar[DType.float32](
                array.data_ptr(), cell * 8, result
            )
        return
    if code == DTypeCode.COMPLEX128:
        for cell in range(array.size()):
            var value = load_complex_scalar[DType.float64](
                array.data_ptr(), cell * 16
            )
            var result = _libm_csqrt[DType.float64](value)
            store_complex_scalar[DType.float64](
                array.data_ptr(), cell * 16, result
            )
        return
    # Integer sqrt goes through float64 and is cast back (scalar path only).
    for cell in range(array.size()):
        var value = load_scalar_value(
            array.data_ptr(), cell * Int(_code_itemsize(code)), DTypeDesc(code)
        )
        var q = math_sqrt(_raw_float(value))
        _store_f64(array, cell, Float64(Int64(q)), code)


def _var_impl(
    a: NDArray,
    imm red_axes: List[Int],
    axis_none: Bool,
    dtype: Optional[DTypeDesc],
    imm out: Optional[NDArray],
    keepdims: Bool,
    ddof: Int,
    where: Optional[NDArray],
    is_std: Bool,
) raises -> NDArray:
    # NumPy's _var sums in ``dtype`` when given, else in the natural sum dtype
    # (complex input keeps a complex mean; bool/int promote to float64).
    var mean_code = a.dtype().code
    if is_boolean(mean_code) or is_integer(mean_code):
        mean_code = DTypeCode.FLOAT64
    if dtype:
        mean_code = dtype.value().code
    var second_code = _var_code(mean_code)
    if dtype:
        second_code = dtype.value().code
    # With dtype=None NumPy's second ``umr_sum`` selects the loop from
    # ``result_type(x, out)``; an explicit dtype overrides that promotion.
    var sum_code = second_code
    if out:
        if not dtype:
            sum_code = _promote_code(second_code, out.value().dtype().code)

    var plan0 = ReducePlan(a, red_axes, keepdims, where, axis_none)
    _check_out(out, plan0, "add", keepdims, where)

    var mean_arr = _mean_impl(
        a,
        red_axes,
        axis_none,
        DTypeDesc(mean_code),
        None,
        True,
        where,
    )
    var plan = ReducePlan(a, red_axes, keepdims, where, axis_none)
    var scalar_output = False
    if not out:
        scalar_output = len(plan.out_shape) == 0
    var temp_code = second_code
    if out:
        # NumPy's second ``umr_sum`` writes through ``out`` (casting the sum
        # first) and only then divides in place.
        temp_code = out.value().dtype().code
    var counts: NDArray
    if where:
        counts = _counts_array(plan, where.value().data_ptr())
    else:
        counts = _counts_array(plan, mean_arr.data_ptr())

    var temp = NDArray(plan.out_shape, DTypeDesc(temp_code))
    var nred = len(plan.red_axes)
    var mean_itemsize = Int(_code_itemsize(mean_code))
    var kept_index = List[Int](
        length=_at_least_one(len(plan.kept_axes)), fill=0
    )
    var red_index = List[Int](length=_at_least_one(nred), fill=0)

    var pairwise_whole = plan.pairwise_whole
    var run_mode = plan.run_mode

    var cell = 0
    while cell < plan.out_size:
        var base = _offset_at(
            kept_index, plan.kept_strides, len(plan.kept_axes)
        )
        var mask_base = _offset_at(
            kept_index, plan.mask_kept_strides, len(plan.kept_axes)
        )
        var mean_value = load_scalar_value(
            mean_arr.data_ptr(), cell * mean_itemsize, DTypeDesc(mean_code)
        )
        var count = Int(load_scalar[DType.int64](counts.data_ptr(), cell * 8))
        var divisor = Float64(count - ddof)
        if count - ddof <= 0:
            divisor = 0.0

        var sr = Float64(0.0)
        var si = Float64(0.0)
        if pairwise_whole:
            var values = List[Float64]()
            for _ in range(plan.red_count):
                var off = base + _offset_at(red_index, plan.red_strides, nred)
                if (
                    not plan.has_mask
                    or where.value()
                    .data_ptr()
                    .unsafe_load(
                        mask_base
                        + _offset_at(red_index, plan.mask_red_strides, nred)
                    )
                    != 0
                ):
                    var element = load_scalar_value(
                        a.data_ptr(), off, a.dtype()
                    )
                    var sq = _var_square(
                        element, mean_value, a.dtype().code, mean_code
                    )
                    values.append(
                        _round_real(sq, _real_component_code(second_code))
                    )
                if nred > 0:
                    _ = _advance_red(plan, red_index, nred)
            var part = _sum_f64_values(values, sum_code)
            sr = part[0]
            si = part[1]
        elif run_mode:
            var outer_count = 1
            for r in range(nred - 1):
                outer_count *= plan.red_shape[r]
            var outer_index = List[Int](length=_at_least_one(nred - 1), fill=0)
            var run_length = plan.red_shape[nred - 1]
            for _ in range(outer_count):
                var run_base = base + _offset_at(
                    outer_index, plan.red_strides, nred - 1
                )
                var run_mask_base = mask_base + _offset_at(
                    outer_index, plan.mask_red_strides, nred - 1
                )
                var values = List[Float64]()
                for k in range(run_length):
                    if (
                        not plan.has_mask
                        or where.value()
                        .data_ptr()
                        .unsafe_load(
                            run_mask_base + k * plan.mask_red_strides[nred - 1]
                        )
                        != 0
                    ):
                        var element = load_scalar_value(
                            a.data_ptr(),
                            run_base + k * plan.red_strides[nred - 1],
                            a.dtype(),
                        )
                        var sq = _var_square(
                            element, mean_value, a.dtype().code, mean_code
                        )
                        values.append(
                            _round_real(sq, _real_component_code(second_code))
                        )
                if len(values) > 0:
                    var part = _sum_f64_values(values, sum_code)
                    var add_re = part[0]
                    var add_im = part[1]
                    if is_complex(sum_code):
                        var cf = _real_component_code(sum_code)
                        sr = _round_component(sr + add_re, cf)
                        si = _round_component(si + add_im, cf)
                    elif sum_code == DTypeCode.FLOAT16:
                        sr = Float64(
                            Scalar[DType.float16](sr)
                            + Scalar[DType.float16](add_re)
                        )
                    elif sum_code == DTypeCode.FLOAT32:
                        sr = Float64(
                            Scalar[DType.float32](sr)
                            + Scalar[DType.float32](add_re)
                        )
                    else:
                        sr = _round_real(sr + add_re, sum_code)
                if nred > 1:
                    _ = _advance(outer_index, plan.red_shape, nred - 1)
        else:
            for _ in range(plan.red_count):
                var off = base + _offset_at(red_index, plan.red_strides, nred)
                if (
                    not plan.has_mask
                    or where.value()
                    .data_ptr()
                    .unsafe_load(
                        mask_base
                        + _offset_at(red_index, plan.mask_red_strides, nred)
                    )
                    != 0
                ):
                    var element = load_scalar_value(
                        a.data_ptr(), off, a.dtype()
                    )
                    var sq = _var_square(
                        element, mean_value, a.dtype().code, mean_code
                    )
                    var add_re = _round_real(
                        sq, _real_component_code(second_code)
                    )
                    if is_complex(sum_code):
                        var cf = _real_component_code(sum_code)
                        sr = _round_component(sr + add_re, cf)
                    elif sum_code == DTypeCode.FLOAT16:
                        sr = Float64(
                            Scalar[DType.float16](sr)
                            + Scalar[DType.float16](add_re)
                        )
                    elif sum_code == DTypeCode.FLOAT32:
                        sr = Float64(
                            Scalar[DType.float32](sr)
                            + Scalar[DType.float32](add_re)
                        )
                    else:
                        sr = _round_real(sr + add_re, sum_code)
                if nred > 0:
                    _ = _advance_red(plan, red_index, nred)

        var quotient: Tuple[Float64, Float64]
        if out:
            var sum_re = _cast_sum_to_code(sr, temp_code)
            var sum_im = _cast_sum_to_code(si, temp_code)
            quotient = _divide_var(sum_re, sum_im, divisor, temp_code, False)
        else:
            quotient = _divide_var(sr, si, divisor, second_code, scalar_output)
        if is_complex(temp_code):
            _store_complex(temp, cell, quotient[0], quotient[1], temp_code)
        else:
            _store_f64(temp, cell, quotient[0], temp_code)
        cell += 1
        if len(plan.kept_axes) > 0:
            _ = _advance(kept_index, plan.kept_shape, len(plan.kept_axes))

    keep_alive(mean_arr)
    keep_alive(counts)
    keep_alive(a)
    if not is_std:
        return _finish(temp^, out)

    if out:
        copyto(out.value(), temp, casting="unsafe")
        var out_code = out.value().dtype().code
        var sqrt_code = _sqrt_result_code(out_code)
        if not can_cast(sqrt_code, out_code, CastingRule.SAME_KIND):
            _sqrt_error(sqrt_code, out_code)
        _sqrt_in_place(out.value(), sqrt_code)
        return out.value()

    if is_integer(second_code) or is_boolean(second_code):
        if axis_none and not keepdims:
            _sqrt_in_place(temp, second_code)
            return temp^
        var sqrt_code = _sqrt_result_code(second_code)
        _sqrt_error(sqrt_code, second_code)
    _sqrt_in_place(temp, second_code)
    return temp^


def variance(
    a: NDArray,
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    ddof: Int = 0,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _var_impl(
        a,
        _all_axes(a.ndim()),
        True,
        dtype,
        out,
        keepdims,
        ddof,
        where,
        False,
    )


def variance(
    a: NDArray,
    axis: Int,
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    ddof: Int = 0,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_int(axis, a.ndim(), False)
    return _var_impl(
        a, axes, False, dtype, out, keepdims, ddof, where, False
    )


def variance(
    a: NDArray,
    axis: List[Int],
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    ddof: Int = 0,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_list(axis, a.ndim())
    return _var_impl(
        a, axes, False, dtype, out, keepdims, ddof, where, False
    )


def stddev(
    a: NDArray,
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    ddof: Int = 0,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _var_impl(
        a,
        _all_axes(a.ndim()),
        True,
        dtype,
        out,
        keepdims,
        ddof,
        where,
        True,
    )


def stddev(
    a: NDArray,
    axis: Int,
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    ddof: Int = 0,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_int(axis, a.ndim(), False)
    return _var_impl(
        a, axes, False, dtype, out, keepdims, ddof, where, True
    )


def stddev(
    a: NDArray,
    axis: List[Int],
    dtype: Optional[DTypeDesc] = None,
    imm out: Optional[NDArray] = None,
    ddof: Int = 0,
    keepdims: Bool = False,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var axes = _normalize_axis_list(axis, a.ndim())
    return _var_impl(
        a, axes, False, dtype, out, keepdims, ddof, where, True
    )
