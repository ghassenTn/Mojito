"""Binary arithmetic ufuncs (Step 07).

NumPy loop resolution (measured from NumPy 2.5.5):

* ``add``/``subtract``/``multiply``/``maximum``/``minimum``/``fmax``/``fmin``
  use ``promote(in0, in1)``;
* ``true_divide`` maps integer/bool inputs to float64 (otherwise the promoted
  dtype is the compute/output dtype);
* ``floor_divide``/``remainder``/``power`` have no bool loop: bool bool
  resolves to int8.  Complex floor_divide/remainder do not exist;
* subtract has no bool loop at all and raises NumPy's dedicated message.

Integer ``//``/``%`` follow Python's floor semantics (Mojo's operators already
do), ``INT_MIN // -1`` wraps to ``INT_MIN``, and ``b == 0`` is controlled by
:comptime:`core.STRICT_INT_DIV_ZERO`.  Float floor_divide/remainder replicate
NumPy's ``npy_divmod`` (``b == 0`` -> ``a/b``/``NaN``), using libm ``fmod``
through ``external_call``.  Integer negative powers raise the exact
``ValueError``.  maximum/minimum propagate NaN and return the second operand on
ties (``maximum(-0.0, 0.0) == +0.0``); fmax/fmin ignore a single NaN and
return the first operand on ties.
"""

from std.complex import ComplexSIMD
from std.ffi import external_call
from std.memory import bitcast
from std.math import atan2, copysign, cos, exp, floor, log, pow, sin, sqrt

from mojito.array import NDArray
from mojito.dtype import (
    DTypeCode,
    DTypeDesc,
    promote,
)
from mojito.iteration import SameOp
from mojito.ufunc.core import (
    STRICT_INT_DIV_ZERO,
    effective_operands_narrow,
    execute_same,
    finish,
    prepare,
    resolve_bool_to_int8,
    resolve_promote,
    resolve_true_divide,
    unsupported_binary_error,
)


# ---------------------------------------------------------------------------
# Compile-time dtype helpers
# ---------------------------------------------------------------------------


@always_inline
def _is_float_dt[dt: DType]() -> Bool:
    return dt == DType.float16 or dt == DType.float32 or dt == DType.float64


@always_inline
def _as_f64[dt: DType](value: Scalar[dt]) -> Float64:
    return Float64(value)


@always_inline
def _from_f64[dt: DType](value: Float64) -> Scalar[dt]:
    return Scalar[dt](value)


@always_inline
def _fmod64(a: Float64, b: Float64) -> Float64:
    return external_call["fmod", Float64, Float64, Float64](a, b)


@always_inline
def _nan64() -> Float64:
    return Float64(0.0) / Float64(0.0)


@always_inline
def _nan_scalar[dt: DType]() -> Scalar[dt]:
    """NumPy's negative quiet NaN with the target dtype's exact bits.

    ``npy_divmod`` returns the platform ``0.0/0.0`` NaN, which is negative on
    x86.  Narrowing a Float64 NaN through Mojo canonicalizes the sign bit, so
    the float16/float32 cases need their payload written directly.
    """
    comptime if dt == DType.float16:
        return Scalar[dt](bitcast[DType.float16](UInt16(0xFE00)))
    elif dt == DType.float32:
        return Scalar[dt](bitcast[DType.float32](UInt32(0xFFC00000)))
    else:
        return Scalar[dt](bitcast[DType.float64](UInt64(0xFFF8000000000000)))


@always_inline
def _divmod64(a: Float64, b: Float64) -> Tuple[Float64, Float64]:
    """NumPy's ``npy_divmod`` for doubles: (floor quotient, remainder)."""
    if b == 0.0:
        return (a / b, _nan64())
    var mod = _fmod64(a, b)
    var div = (a - mod) / b
    if mod != 0.0:
        if (b < 0.0) != (mod < 0.0):
            mod += b
            div -= 1.0
    else:
        mod = copysign(0.0, b)
    var floordiv: Float64
    if div != 0.0:
        floordiv = floor(div)
        if div - floordiv > 0.5:
            floordiv += 1.0
    else:
        floordiv = copysign(0.0, a / b)
    return (floordiv, mod)


@always_inline
def _raise_zero_division() raises:
    comptime if STRICT_INT_DIV_ZERO:
        raise Error("ZeroDivisionError: divide by zero")


@always_inline
def _int_floor_divide[
    dt: DType
](a: Scalar[dt], b: Scalar[dt]) raises -> Scalar[dt]:
    comptime if dt == DType.bool:
        return a
    else:
        if b == Scalar[dt](0):
            _raise_zero_division()
            return Scalar[dt](0)
        return a // b


@always_inline
def _int_remainder[
    dt: DType
](a: Scalar[dt], b: Scalar[dt]) raises -> Scalar[dt]:
    comptime if dt == DType.bool:
        return a
    else:
        if b == Scalar[dt](0):
            _raise_zero_division()
            return Scalar[dt](0)
        return a % b


@always_inline
def _int_power[
    dt: DType
](base: Scalar[dt], exponent: Scalar[dt]) raises -> Scalar[dt]:
    comptime if dt == DType.bool:
        return base
    else:
        if exponent < Scalar[dt](0):
            raise Error(
                "ValueError: Integers to negative integer powers are not "
                "allowed."
            )
        var e = UInt64(exponent)
        var result = Scalar[dt](1)
        var factor = base
        while e > 0:
            if (e & UInt64(1)) != 0:
                result = result * factor
            e >>= 1
            if e > 0:
                factor = factor * factor
        return result


@always_inline
def _float_floor_divide[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
    var result = _divmod64(_as_f64(a), _as_f64(b))
    return _from_f64[dt](result[0])


@always_inline
def _float_remainder[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
    if b == Scalar[dt](0):
        return _nan_scalar[dt]()
    var result = _divmod64(_as_f64(a), _as_f64(b))
    return _from_f64[dt](result[1])


@always_inline
def _pow_float[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
    return _from_f64[dt](pow(_as_f64(a), _as_f64(b)))


@always_inline
def _is_nan_complex[dt: DType](value: ComplexSIMD[dt, 1]) -> Bool:
    return value.re != value.re or value.im != value.im


@always_inline
def _complex_gt[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
    """NumPy's complex lexicographic ordering."""
    if a.re != b.re:
        return a.re > b.re
    return a.im > b.im


@always_inline
def _complex_mul[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    return ComplexSIMD[dt, 1](
        a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re
    )


@always_inline
def _complex_pow_general32(
    a: ComplexSIMD[DType.float32, 1], b: ComplexSIMD[DType.float32, 1]
) -> ComplexSIMD[DType.float32, 1]:
    # glibc's cpowf evaluates clogf/cexpf at float precision.  Mojo's float32
    # transcendental intrinsics can differ by 1 ulp from libm, while computing
    # in double and rounding once matches the oracle for the fixture corpus.
    var are = Float64(a.re)
    var aim = Float64(a.im)
    var radius = Scalar[DType.float32](sqrt(are * are + aim * aim))
    var log_radius = Scalar[DType.float32](log(Float64(radius)))
    var theta = Scalar[DType.float32](atan2(aim, are))
    var exponent = b.re * log_radius - b.im * theta
    var angle = b.im * log_radius + b.re * theta
    var magnitude = Scalar[DType.float32](exp(Float64(exponent)))
    var cosine = Scalar[DType.float32](cos(Float64(angle)))
    var sine = Scalar[DType.float32](sin(Float64(angle)))
    return ComplexSIMD[DType.float32, 1](magnitude * cosine, magnitude * sine)


@always_inline
def _complex_pow_general64(
    a: ComplexSIMD[DType.float64, 1], b: ComplexSIMD[DType.float64, 1]
) -> ComplexSIMD[DType.float64, 1]:
    var radius = sqrt(a.re * a.re + a.im * a.im)
    var theta = atan2(a.im, a.re)
    var log_radius = log(radius)
    var magnitude = exp(b.re * log_radius - b.im * theta)
    var angle = b.im * log_radius + b.re * theta
    return ComplexSIMD[DType.float64, 1](
        magnitude * cos(angle), magnitude * sin(angle)
    )


@always_inline
def _complex_pow[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    """NumPy's ``npy_cpow`` semantics at the target precision.

    Mirroring the C helper matters for bit-exact results: small integral
    exponents are evaluated with repeated complex multiplication (so
    ``(1+2j)**2`` is exactly ``-3+4j``), and negative integral exponents use
    the Smith division helper.  Everything else goes through the polar form.
    """
    var are = a.re
    var aim = a.im
    var bre = b.re
    var bim = b.im
    if bre == Scalar[dt](0) and bim == Scalar[dt](0):
        return ComplexSIMD[dt, 1](Scalar[dt](1), Scalar[dt](0))
    if are == Scalar[dt](0) and aim == Scalar[dt](0):
        if bre > Scalar[dt](0):
            return ComplexSIMD[dt, 1](Scalar[dt](0), Scalar[dt](0))
        var nan_value = _nan_scalar[dt]()
        return ComplexSIMD[dt, 1](nan_value, nan_value)
    if bim == Scalar[dt](0):
        var exponent_f = Float64(bre)
        if exponent_f > -100.0 and exponent_f < 100.0:
            var n = Int64(exponent_f)
            if Float64(n) == exponent_f:
                if n == 1:
                    return a
                if n == 2:
                    return _complex_mul[dt](a, a)
                if n == 3:
                    return _complex_mul[dt](a, _complex_mul[dt](a, a))
                var power = n
                if power < 0:
                    power = -power
                var aa = ComplexSIMD[dt, 1](Scalar[dt](1), Scalar[dt](0))
                var p = a
                var mask = Int64(1)
                while True:
                    if (power & mask) != 0:
                        aa = _complex_mul[dt](aa, p)
                    mask <<= 1
                    if power < mask or mask <= 0:
                        break
                    p = _complex_mul[dt](p, p)
                if n < 0:
                    return _complex_div[dt](
                        ComplexSIMD[dt, 1](Scalar[dt](1), Scalar[dt](0)), aa
                    )
                return aa
    comptime if dt == DType.float32:
        var a32 = ComplexSIMD[DType.float32, 1](
            Scalar[DType.float32](Float64(a.re)),
            Scalar[DType.float32](Float64(a.im)),
        )
        var b32 = ComplexSIMD[DType.float32, 1](
            Scalar[DType.float32](Float64(b.re)),
            Scalar[DType.float32](Float64(b.im)),
        )
        var r32 = _complex_pow_general32(a32, b32)
        return ComplexSIMD[dt, 1](
            Scalar[dt](Float64(r32.re)), Scalar[dt](Float64(r32.im))
        )
    else:
        var a64 = ComplexSIMD[DType.float64, 1](
            Scalar[DType.float64](Float64(a.re)),
            Scalar[DType.float64](Float64(a.im)),
        )
        var b64 = ComplexSIMD[DType.float64, 1](
            Scalar[DType.float64](Float64(b.re)),
            Scalar[DType.float64](Float64(b.im)),
        )
        var r64 = _complex_pow_general64(a64, b64)
        return ComplexSIMD[dt, 1](
            Scalar[dt](Float64(r64.re)), Scalar[dt](Float64(r64.im))
        )


# ---------------------------------------------------------------------------
# add
# ---------------------------------------------------------------------------


struct AddOp(SameOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        comptime if dt == DType.bool:
            return a | b
        else:
            return a + b

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if dt == DType.bool:
            return a | b
        else:
            return a + b

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a + b


def add(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var dtypes = effective_operands_narrow(a, b)
    var code = resolve_promote(dtypes[0].code, dtypes[1].code)
    var result = DTypeDesc(code)
    var prepared = prepare("add", a, b, result, result, result, out, where)
    execute_same[AddOp](prepared, where)
    return finish(prepared, out, where)


# ---------------------------------------------------------------------------
# subtract
# ---------------------------------------------------------------------------


struct SubtractOp(SameOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        comptime if dt == DType.bool:
            return a
        else:
            return a - b

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if dt == DType.bool:
            return a
        else:
            return a - b

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a - b


def subtract(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var dtypes = effective_operands_narrow(a, b)
    var code = resolve_promote(dtypes[0].code, dtypes[1].code)
    if code == DTypeCode.BOOL:
        raise Error(
            "TypeError: numpy boolean subtract, the `-` operator, is not "
            "supported, use the bitwise_xor, the `^` operator, or the "
            "logical_xor function instead."
        )
    var result = DTypeDesc(code)
    var prepared = prepare(
        "subtract", a, b, result, result, result, out, where
    )
    execute_same[SubtractOp](prepared, where)
    return finish(prepared, out, where)


# ---------------------------------------------------------------------------
# multiply
# ---------------------------------------------------------------------------


struct MultiplyOp(SameOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        comptime if dt == DType.bool:
            return a & b
        else:
            return a * b

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if dt == DType.bool:
            return a & b
        else:
            return a * b

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a * b


def multiply(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var dtypes = effective_operands_narrow(a, b)
    var code = resolve_promote(dtypes[0].code, dtypes[1].code)
    var result = DTypeDesc(code)
    var prepared = prepare(
        "multiply", a, b, result, result, result, out, where
    )
    execute_same[MultiplyOp](prepared, where)
    return finish(prepared, out, where)


# ---------------------------------------------------------------------------
# true_divide / divide
# ---------------------------------------------------------------------------


@always_inline
def _complex_div[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    """NumPy/C99 Smith division, including the divide-by-zero branch.

    NumPy's complex true_divide returns ``ar/0`` and ``ai/0`` separately when
    the denominator is exactly zero, which yields +/-inf components for
    nonzero numerators and NaN for zero/NaN components (rather than the
    all-NaN result of the naive formula).
    """
    var ar = a.re
    var ai = a.im
    var br = b.re
    var bi = b.im
    var abs_br = br if br >= Scalar[dt](0) else -br
    var abs_bi = bi if bi >= Scalar[dt](0) else -bi
    if abs_br >= abs_bi:
        if abs_br == Scalar[dt](0) and abs_bi == Scalar[dt](0):
            return ComplexSIMD[dt, 1](ar / abs_br, ai / abs_bi)
        var rat = bi / br
        var scl = Scalar[dt](1) / (br + bi * rat)
        return ComplexSIMD[dt, 1]((ar + ai * rat) * scl, (ai - ar * rat) * scl)
    var rat = br / bi
    var scl = Scalar[dt](1) / (bi + br * rat)
    return ComplexSIMD[dt, 1]((ar * rat + ai) * scl, (ai * rat - ar) * scl)


struct TrueDivideOp(SameOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        comptime if (
            dt == DType.bool
            or dt == DType.int8
            or dt == DType.uint8
            or dt == DType.int16
            or dt == DType.uint16
            or dt == DType.int32
            or dt == DType.uint32
            or dt == DType.int64
            or dt == DType.uint64
        ):
            # true_divide always resolves integer operands to float64; this
            # branch only exists so the monomorphized dispatcher compiles.
            return a
        else:
            return a / b

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if (
            dt == DType.bool
            or dt == DType.int8
            or dt == DType.uint8
            or dt == DType.int16
            or dt == DType.uint16
            or dt == DType.int32
            or dt == DType.uint32
            or dt == DType.int64
            or dt == DType.uint64
        ):
            return a
        else:
            return a / b

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _complex_div[dt](a, b)


def true_divide(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var dtypes = effective_operands_narrow(a, b)
    var code = resolve_true_divide(dtypes[0].code, dtypes[1].code)
    var result = DTypeDesc(code)
    # NumPy's public ufunc is ``divide``; ``true_divide`` is only an alias,
    # so error messages must name ``divide``.
    var prepared = prepare(
        "divide", a, b, result, result, result, out, where
    )
    execute_same[TrueDivideOp](prepared, where)
    return finish(prepared, out, where)


def divide(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return true_divide(a, b, out, where)


# ---------------------------------------------------------------------------
# floor_divide
# ---------------------------------------------------------------------------


struct FloorDivideOp(SameOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) raises -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _float_floor_divide[dt](a, b)
        else:
            return _int_floor_divide[dt](a, b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) raises -> ComplexSIMD[
        dt, 1
    ]:
        raise Error(unsupported_binary_error("floor_divide"))


def floor_divide(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var dtypes = effective_operands_narrow(a, b)
    var code = resolve_bool_to_int8(dtypes[0].code, dtypes[1].code)
    if code == DTypeCode.COMPLEX64 or code == DTypeCode.COMPLEX128:
        raise Error(unsupported_binary_error("floor_divide"))
    var result = DTypeDesc(code)
    var prepared = prepare(
        "floor_divide", a, b, result, result, result, out, where
    )
    execute_same[FloorDivideOp](prepared, where)
    return finish(prepared, out, where)


# ---------------------------------------------------------------------------
# remainder / mod
# ---------------------------------------------------------------------------


struct RemainderOp(SameOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) raises -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _float_remainder[dt](a, b)
        else:
            return _int_remainder[dt](a, b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) raises -> ComplexSIMD[
        dt, 1
    ]:
        raise Error(unsupported_binary_error("remainder"))


def remainder(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var dtypes = effective_operands_narrow(a, b)
    var code = resolve_bool_to_int8(dtypes[0].code, dtypes[1].code)
    if code == DTypeCode.COMPLEX64 or code == DTypeCode.COMPLEX128:
        raise Error(unsupported_binary_error("remainder"))
    var result = DTypeDesc(code)
    var prepared = prepare(
        "remainder", a, b, result, result, result, out, where
    )
    execute_same[RemainderOp](prepared, where)
    return finish(prepared, out, where)


def mod(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return remainder(a, b, out, where)


# ---------------------------------------------------------------------------
# power
# ---------------------------------------------------------------------------


struct PowerOp(SameOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) raises -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _pow_float[dt](a, b)
        else:
            return _int_power[dt](a, b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _complex_pow[dt](a, b)


def power(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var dtypes = effective_operands_narrow(a, b)
    var code = resolve_bool_to_int8(dtypes[0].code, dtypes[1].code)
    var result = DTypeDesc(code)
    var prepared = prepare(
        "power", a, b, result, result, result, out, where
    )
    execute_same[PowerOp](prepared, where)
    return finish(prepared, out, where)


# ---------------------------------------------------------------------------
# maximum / minimum / fmax / fmin
# ---------------------------------------------------------------------------


@always_inline
def _max_scalar[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.bool:
        return a | b
    elif dt == DType.float16:
        # NumPy's HALF_maximum is scalar-only and keeps the first operand on
        # ties (npy_half_ge(in1, in2) || isnan(in1) ? in1 : in2).
        if b != b:
            return b
        if a != a:
            return a
        if a >= b:
            return a
        return b
    elif _is_float_dt[dt]():
        if b != b:
            return b
        if a != a:
            return a
        if a > b:
            return a
        return b
    else:
        if a > b:
            return a
        return b


@always_inline
def _min_scalar[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.bool:
        return a & b
    elif dt == DType.float16:
        # See _max_scalar: NumPy's HALF_minimum is scalar-only and keeps the
        # first operand on ties.
        if b != b:
            return b
        if a != a:
            return a
        if a <= b:
            return a
        return b
    elif _is_float_dt[dt]():
        if b != b:
            return b
        if a != a:
            return a
        if a < b:
            return a
        return b
    else:
        if a < b:
            return a
        return b


@always_inline
def _fmax_scalar[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.bool:
        return a | b
    elif _is_float_dt[dt]():
        if a != a:
            return b
        if b != b:
            return a
        if a >= b:
            return a
        return b
    else:
        if a >= b:
            return a
        return b


@always_inline
def _fmin_scalar[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.bool:
        return a & b
    elif _is_float_dt[dt]():
        if a != a:
            return b
        if b != b:
            return a
        if a <= b:
            return a
        return b
    else:
        if a <= b:
            return a
        return b


@always_inline
def _simd_is_nan[
    dt: DType, width: SIMDLength
](value: SIMD[dt, width]) -> SIMD[DType.bool, width]:
    """NaN mask for a float SIMD value.

    Mojo's SIMD ``ne`` is an ordered comparison, so ``v.ne(v)`` is False for
    NaN lanes (unlike scalar ``!=``).  Inspect the bit pattern instead.
    """
    comptime if dt == DType.float16:
        var bits = bitcast[DType.uint16](value)
        return (bits & UInt16(0x7FFF)).gt(UInt16(0x7C00))
    elif dt == DType.float32:
        var bits = bitcast[DType.uint32](value)
        return (bits & UInt32(0x7FFFFFFF)).gt(UInt32(0x7F800000))
    else:
        var bits = bitcast[DType.uint64](value)
        return (bits & UInt64(0x7FFFFFFFFFFFFFFF)).gt(
            UInt64(0x7FF0000000000000)
        )


@always_inline
def _max_vec[
    dt: DType, width: SIMDLength
](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
    comptime if dt == DType.bool:
        return a | b
    elif dt == DType.float16:
        # NumPy's float16 loops are scalar; reproduce the HALF_maximum
        # per-lane rule, including first-operand ties.
        var result = a.ge(b).select(a, b)
        result = _simd_is_nan[dt, width](b).select(b, result)
        result = _simd_is_nan[dt, width](a).select(a, result)
        return result
    elif _is_float_dt[dt]():
        var nan_a = _simd_is_nan[dt, width](a)
        var nan_b = _simd_is_nan[dt, width](b)
        var result = a.gt(b).select(a, b)
        result = nan_a.select(a, result)
        result = nan_b.select(b, result)
        return result
    else:
        return a.gt(b).select(a, b)


@always_inline
def _min_vec[
    dt: DType, width: SIMDLength
](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
    comptime if dt == DType.bool:
        return a & b
    elif dt == DType.float16:
        var result = a.le(b).select(a, b)
        result = _simd_is_nan[dt, width](b).select(b, result)
        result = _simd_is_nan[dt, width](a).select(a, result)
        return result
    elif _is_float_dt[dt]():
        var nan_a = _simd_is_nan[dt, width](a)
        var nan_b = _simd_is_nan[dt, width](b)
        var result = a.lt(b).select(a, b)
        result = nan_a.select(a, result)
        result = nan_b.select(b, result)
        return result
    else:
        return a.lt(b).select(a, b)


@always_inline
def _fmax_vec[
    dt: DType, width: SIMDLength
](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
    comptime if dt == DType.bool:
        return a | b
    elif dt == DType.float16:
        # Scalar-only in NumPy: first operand on ties.
        var result = a.ge(b).select(a, b)
        result = _simd_is_nan[dt, width](a).select(b, result)
        result = _simd_is_nan[dt, width](b).select(a, result)
        return result
    elif _is_float_dt[dt]():
        # Match NumPy's SIMD npyv_maxp: a hardware max (which returns the
        # second operand on ties and when either side is NaN) followed by a
        # blend that keeps `a` when `b` is NaN.  NumPy's scalar loop returns
        # the first operand on +/-0 ties, so the vector body intentionally
        # differs from _fmax_scalar for bit-exact parity.
        var result = a.gt(b).select(a, b)
        result = _simd_is_nan[dt, width](b).select(a, result)
        return result
    else:
        return a.ge(b).select(a, b)


@always_inline
def _fmin_vec[
    dt: DType, width: SIMDLength
](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
    comptime if dt == DType.bool:
        return a & b
    elif dt == DType.float16:
        var result = a.le(b).select(a, b)
        result = _simd_is_nan[dt, width](a).select(b, result)
        result = _simd_is_nan[dt, width](b).select(a, result)
        return result
    elif _is_float_dt[dt]():
        # See _fmax_vec: NumPy's SIMD npyv_minp has second-operand tie
        # behavior while its scalar loop has first-operand tie behavior.
        var result = a.lt(b).select(a, b)
        result = _simd_is_nan[dt, width](b).select(a, result)
        return result
    else:
        return a.le(b).select(a, b)


@always_inline
def _max_complex[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    if _is_nan_complex[dt](b):
        return b
    if _is_nan_complex[dt](a):
        return a
    if _complex_gt[dt](a, b):
        return a
    return b


@always_inline
def _min_complex[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    if _is_nan_complex[dt](b):
        return b
    if _is_nan_complex[dt](a):
        return a
    if _complex_gt[dt](b, a):
        return a
    return b


@always_inline
def _fmax_complex[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    if _is_nan_complex[dt](a):
        return b
    if _is_nan_complex[dt](b):
        return a
    if _complex_gt[dt](b, a):
        return b
    return a


@always_inline
def _fmin_complex[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    if _is_nan_complex[dt](a):
        return b
    if _is_nan_complex[dt](b):
        return a
    if _complex_gt[dt](a, b):
        return b
    return a


struct MaximumOp(SameOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        return _max_scalar[dt](a, b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        return _max_vec[dt, width](a, b)

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _max_complex[dt](a, b)


struct MinimumOp(SameOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        return _min_scalar[dt](a, b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        return _min_vec[dt, width](a, b)

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _min_complex[dt](a, b)


struct FMaxOp(SameOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        return _fmax_scalar[dt](a, b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        return _fmax_vec[dt, width](a, b)

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _fmax_complex[dt](a, b)


struct FMinOp(SameOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        return _fmin_scalar[dt](a, b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        return _fmin_vec[dt, width](a, b)

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _fmin_complex[dt](a, b)


def maximum(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var dtypes = effective_operands_narrow(a, b)
    var code = resolve_promote(dtypes[0].code, dtypes[1].code)
    var result = DTypeDesc(code)
    var prepared = prepare(
        "maximum", a, b, result, result, result, out, where
    )
    execute_same[MaximumOp](prepared, where)
    return finish(prepared, out, where)


def minimum(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var dtypes = effective_operands_narrow(a, b)
    var code = resolve_promote(dtypes[0].code, dtypes[1].code)
    var result = DTypeDesc(code)
    var prepared = prepare(
        "minimum", a, b, result, result, result, out, where
    )
    execute_same[MinimumOp](prepared, where)
    return finish(prepared, out, where)


def fmax(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var dtypes = effective_operands_narrow(a, b)
    var code = resolve_promote(dtypes[0].code, dtypes[1].code)
    var result = DTypeDesc(code)
    var prepared = prepare(
        "fmax", a, b, result, result, result, out, where
    )
    execute_same[FMaxOp](prepared, where)
    return finish(prepared, out, where)


def fmin(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var dtypes = effective_operands_narrow(a, b)
    var code = resolve_promote(dtypes[0].code, dtypes[1].code)
    var result = DTypeDesc(code)
    var prepared = prepare(
        "fmin", a, b, result, result, result, out, where
    )
    execute_same[FMinOp](prepared, where)
    return finish(prepared, out, where)
