"""Unary arithmetic, math, rounding and predicate ufuncs (Step 08).

NumPy loop resolution (measured from NumPy 2.5.5):

* ``negative``/``positive``/``sign`` preserve the input dtype but have no bool
  loop (dedicated error messages),
* ``absolute`` preserves real dtypes, maps complex64/128 to float32/64 and
  keeps bool,
* ``fabs`` and the real-valued transcendental/rounding family promote
  bool/int8/uint8 to float16, int16/uint16 to float32 and wider integers to
  float64,
* ``square``/``reciprocal``/``conjugate`` preserve every numeric dtype and map
  bool to int8,
* ``floor``/``ceil``/``trunc`` preserve integer and float dtypes and reject
  complex input,
* ``isnan``/``isinf``/``isfinite``/``signbit``/``logical_not`` always produce
  bool, and ``invert`` is bool/integer only.

Transcendental real kernels delegate to libm at the dtype precision (float16
through float32), matching NumPy's scalar loops.  Complex ``exp``, ``log``,
``sqrt``, ``sin``, ``cos`` and ``tanh`` use the corresponding libm complex
functions; other complex transcendentals raise NumPy's generic unsupported
loop error (documented in ``00_MASTER_STATUS.md``).  ``rint`` is implemented
with Mojo's round-half-to-even primitive.
"""

from std.complex import ComplexSIMD
from std.ffi import external_call
from std.memory import bitcast
from std.math import abs as math_abs
from std.math import ceil as math_ceil
from std.math import floor as math_floor
from std.math import round as math_round
from std.math import sqrt as math_sqrt
from std.math import trunc as math_trunc

from mojito.array import (
    ALIGNED,
    OWNDATA,
    WRITEABLE,
    NDArray,
    copyto,
    zeros,
)
from mojito.dtype import STORAGE, DTypeCode, DTypeDesc
from mojito.iteration import ComplexToRealOp, UnaryOp, UnaryPredicateOp
from mojito.meta import ArrayMeta
from mojito.scalar import (
    load_complex_scalar,
    load_scalar,
    store_complex_scalar,
    store_scalar,
)
from mojito.ufunc.binary import (
    _complex_div,
    _complex_mul,
    maximum,
    minimum,
    multiply,
    true_divide,
)
from mojito.ufunc.core import (
    _is_integer_code as _core_is_integer_code,
    _is_signed_code,
    _is_unsigned_code,
    _narrow_weak,
    _signed_bounds,
    _unsigned_bound,
    _weak_int_parts,
    _weak_kind,
    effective_operands_narrow,
    execute_unary,
    execute_unary_bool,
    execute_unary_complex_to_real,
    finish_unary,
    prepare_unary,
    resolve_promote,
    unsupported_binary_error,
)
from std.memory import ArcPointer


# ---------------------------------------------------------------------------
# Compile-time dtype helpers
# ---------------------------------------------------------------------------

comptime PI32 = Float32(3.14159265358979323846)
comptime DEG2RAD32 = PI32 / Float32(180.0)
comptime RAD2DEG32 = Float32(180.0) / PI32
comptime DEG2RAD64 = 3.14159265358979323846 / 180.0
comptime RAD2DEG64 = 180.0 / 3.14159265358979323846


@always_inline
def _is_float_dt[dt: DType]() -> Bool:
    return dt == DType.float16 or dt == DType.float32 or dt == DType.float64


@always_inline
def _is_complex_code(code: DTypeCode) -> Bool:
    return code == DTypeCode.COMPLEX64 or code == DTypeCode.COMPLEX128


@always_inline
def _is_integer_code(code: DTypeCode) -> Bool:
    return (
        code == DTypeCode.BOOL
        or code == DTypeCode.INT8
        or code == DTypeCode.UINT8
        or code == DTypeCode.INT16
        or code == DTypeCode.UINT16
        or code == DTypeCode.INT32
        or code == DTypeCode.UINT32
        or code == DTypeCode.INT64
        or code == DTypeCode.UINT64
    )


def _float_result(code: DTypeCode) -> DTypeCode:
    """NumPy's integer -> float loop promotion for real unary math."""
    if (
        code == DTypeCode.BOOL
        or code == DTypeCode.INT8
        or code == DTypeCode.UINT8
    ):
        return DTypeCode.FLOAT16
    if code == DTypeCode.INT16 or code == DTypeCode.UINT16:
        return DTypeCode.FLOAT32
    if (
        code == DTypeCode.INT32
        or code == DTypeCode.UINT32
        or code == DTypeCode.INT64
        or code == DTypeCode.UINT64
    ):
        return DTypeCode.FLOAT64
    return code


def _negative_bool_error() -> String:
    return String(
        "TypeError: The numpy boolean negative, the `-` operator, is not "
        "supported, use the `~` operator or the logical_not function instead."
    )


def _no_bool_loop_error(name: String) -> String:
    return String(
        "UFuncTypeError: ufunc '",
        name,
        (
            "' did not contain a loop with signature matching types <class "
            "'numpy.dtypes.BoolDType'> -> None"
        ),
    )


@always_inline
def _pos_nan[dt: DType]() -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](bitcast[DType.float16](UInt16(0x7E00)))
    elif dt == DType.float32:
        return Scalar[dt](bitcast[DType.float32](UInt32(0x7FC00000)))
    else:
        return Scalar[dt](bitcast[DType.float64](UInt64(0x7FF8000000000000)))


@always_inline
def _inf_scalar[dt: DType]() -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](bitcast[DType.float16](UInt16(0x7C00)))
    elif dt == DType.float32:
        return Scalar[dt](bitcast[DType.float32](UInt32(0x7F800000)))
    else:
        return Scalar[dt](bitcast[DType.float64](UInt64(0x7FF0000000000000)))


@always_inline
def _is_inf_scalar[dt: DType](a: Scalar[dt]) -> Bool:
    comptime if _is_float_dt[dt]():
        return a == _inf_scalar[dt]() or a == -_inf_scalar[dt]()
    else:
        return False


@always_inline
def _is_nan_scalar[dt: DType](a: Scalar[dt]) -> Bool:
    comptime if dt == DType.float16:
        var bits = bitcast[DType.uint16](a)
        return (bits & UInt16(0x7C00)) == UInt16(0x7C00) and (
            bits & UInt16(0x03FF)
        ) != UInt16(0)
    elif dt == DType.float32:
        var bits = bitcast[DType.uint32](a)
        return (bits & UInt32(0x7F800000)) == UInt32(0x7F800000) and (
            bits & UInt32(0x007FFFFF)
        ) != UInt32(0)
    elif dt == DType.float64:
        var bits = bitcast[DType.uint64](a)
        return (bits & UInt64(0x7FF0000000000000)) == UInt64(
            0x7FF0000000000000
        ) and (bits & UInt64(0x000FFFFFFFFFFFFF)) != UInt64(0)
    else:
        return False


@always_inline
def _is_finite_scalar[dt: DType](a: Scalar[dt]) -> Bool:
    comptime if dt == DType.float16:
        return (bitcast[DType.uint16](a) & UInt16(0x7C00)) != UInt16(0x7C00)
    elif dt == DType.float32:
        return (bitcast[DType.uint32](a) & UInt32(0x7F800000)) != UInt32(
            0x7F800000
        )
    elif dt == DType.float64:
        return (
            bitcast[DType.uint64](a) & UInt64(0x7FF0000000000000)
        ) != UInt64(0x7FF0000000000000)
    else:
        return True


@always_inline
def _sign_bit_scalar[dt: DType](a: Scalar[dt]) -> Bool:
    comptime if dt == DType.float16:
        return (bitcast[DType.uint16](a) & UInt16(0x8000)) != UInt16(0)
    elif dt == DType.float32:
        return (bitcast[DType.uint32](a) & UInt32(0x80000000)) != UInt32(0)
    elif dt == DType.float64:
        return (
            bitcast[DType.uint64](a) & UInt64(0x8000000000000000)
        ) != UInt64(0)
    elif (
        dt == DType.int8
        or dt == DType.int16
        or dt == DType.int32
        or dt == DType.int64
    ):
        return a < Scalar[dt](0)
    else:
        return False


# ---------------------------------------------------------------------------
# Libm scalar helpers (float16 goes through float32, like NumPy's loops)
# ---------------------------------------------------------------------------


@always_inline
def _libm_cbrt[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["cbrtf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["cbrtf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["cbrt", Float64, Float64](Float64(x)))


@always_inline
def _libm_exp[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["expf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["expf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["exp", Float64, Float64](Float64(x)))


@always_inline
def _libm_exp2[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["exp2f", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["exp2f", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["exp2", Float64, Float64](Float64(x)))


@always_inline
def _libm_expm1[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["expm1f", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["expm1f", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["expm1", Float64, Float64](Float64(x)))


@always_inline
def _libm_log[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["logf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["logf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["log", Float64, Float64](Float64(x)))


@always_inline
def _libm_log2[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["log2f", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["log2f", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["log2", Float64, Float64](Float64(x)))


@always_inline
def _libm_log10[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["log10f", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["log10f", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["log10", Float64, Float64](Float64(x)))


@always_inline
def _libm_log1p[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["log1pf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["log1pf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["log1p", Float64, Float64](Float64(x)))


@always_inline
def _libm_sin[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["sinf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["sinf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["sin", Float64, Float64](Float64(x)))


@always_inline
def _libm_cos[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["cosf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["cosf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["cos", Float64, Float64](Float64(x)))


@always_inline
def _libm_tan[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["tanf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["tanf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["tan", Float64, Float64](Float64(x)))


@always_inline
def _libm_asin[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["asinf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["asinf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["asin", Float64, Float64](Float64(x)))


@always_inline
def _libm_acos[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["acosf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["acosf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["acos", Float64, Float64](Float64(x)))


@always_inline
def _libm_atan[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["atanf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["atanf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["atan", Float64, Float64](Float64(x)))


@always_inline
def _libm_sinh[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["sinhf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["sinhf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["sinh", Float64, Float64](Float64(x)))


@always_inline
def _libm_cosh[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["coshf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["coshf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["cosh", Float64, Float64](Float64(x)))


@always_inline
def _libm_tanh[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["tanhf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["tanhf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["tanh", Float64, Float64](Float64(x)))


@always_inline
def _libm_asinh[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["asinhf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["asinhf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["asinh", Float64, Float64](Float64(x)))


@always_inline
def _libm_acosh[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["acoshf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["acoshf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["acosh", Float64, Float64](Float64(x)))


@always_inline
def _libm_atanh[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](external_call["atanhf", Float32, Float32](Float32(x)))
    elif dt == DType.float32:
        return Scalar[dt](external_call["atanhf", Float32, Float32](Float32(x)))
    else:
        return Scalar[dt](external_call["atanh", Float64, Float64](Float64(x)))


# ---------------------------------------------------------------------------
# Libm complex helpers
# ---------------------------------------------------------------------------


@always_inline
def _c32(z: ComplexSIMD[DType.float32, 1]) -> ComplexSIMD[DType.float32, 1]:
    return z


@always_inline
def _cexp32(z: ComplexSIMD[DType.float32, 1]) -> ComplexSIMD[DType.float32, 1]:
    return external_call[
        "cexpf",
        ComplexSIMD[DType.float32, 1],
        ComplexSIMD[DType.float32, 1],
    ](z)


@always_inline
def _cexp64(z: ComplexSIMD[DType.float64, 1]) -> ComplexSIMD[DType.float64, 1]:
    return external_call[
        "cexp",
        ComplexSIMD[DType.float64, 1],
        ComplexSIMD[DType.float64, 1],
    ](z)


@always_inline
def _clog32(z: ComplexSIMD[DType.float32, 1]) -> ComplexSIMD[DType.float32, 1]:
    return external_call[
        "clogf",
        ComplexSIMD[DType.float32, 1],
        ComplexSIMD[DType.float32, 1],
    ](z)


@always_inline
def _clog64(z: ComplexSIMD[DType.float64, 1]) -> ComplexSIMD[DType.float64, 1]:
    return external_call[
        "clog",
        ComplexSIMD[DType.float64, 1],
        ComplexSIMD[DType.float64, 1],
    ](z)


@always_inline
def _csqrt32(z: ComplexSIMD[DType.float32, 1]) -> ComplexSIMD[DType.float32, 1]:
    return external_call[
        "csqrtf",
        ComplexSIMD[DType.float32, 1],
        ComplexSIMD[DType.float32, 1],
    ](z)


@always_inline
def _csqrt64(z: ComplexSIMD[DType.float64, 1]) -> ComplexSIMD[DType.float64, 1]:
    return external_call[
        "csqrt",
        ComplexSIMD[DType.float64, 1],
        ComplexSIMD[DType.float64, 1],
    ](z)


@always_inline
def _csin32(z: ComplexSIMD[DType.float32, 1]) -> ComplexSIMD[DType.float32, 1]:
    return external_call[
        "csinf",
        ComplexSIMD[DType.float32, 1],
        ComplexSIMD[DType.float32, 1],
    ](z)


@always_inline
def _csin64(z: ComplexSIMD[DType.float64, 1]) -> ComplexSIMD[DType.float64, 1]:
    return external_call[
        "csin",
        ComplexSIMD[DType.float64, 1],
        ComplexSIMD[DType.float64, 1],
    ](z)


@always_inline
def _ccos32(z: ComplexSIMD[DType.float32, 1]) -> ComplexSIMD[DType.float32, 1]:
    return external_call[
        "ccosf",
        ComplexSIMD[DType.float32, 1],
        ComplexSIMD[DType.float32, 1],
    ](z)


@always_inline
def _ccos64(z: ComplexSIMD[DType.float64, 1]) -> ComplexSIMD[DType.float64, 1]:
    return external_call[
        "ccos",
        ComplexSIMD[DType.float64, 1],
        ComplexSIMD[DType.float64, 1],
    ](z)


@always_inline
def _ctanh32(z: ComplexSIMD[DType.float32, 1]) -> ComplexSIMD[DType.float32, 1]:
    return external_call[
        "ctanhf",
        ComplexSIMD[DType.float32, 1],
        ComplexSIMD[DType.float32, 1],
    ](z)


@always_inline
def _ctanh64(z: ComplexSIMD[DType.float64, 1]) -> ComplexSIMD[DType.float64, 1]:
    return external_call[
        "ctanh",
        ComplexSIMD[DType.float64, 1],
        ComplexSIMD[DType.float64, 1],
    ](z)


@always_inline
def _to_c32(z: ComplexSIMD[DType.float64, 1]) -> ComplexSIMD[DType.float32, 1]:
    return ComplexSIMD[DType.float32, 1](Float32(z.re), Float32(z.im))


@always_inline
def _to_c64(z: ComplexSIMD[DType.float32, 1]) -> ComplexSIMD[DType.float64, 1]:
    return ComplexSIMD[DType.float64, 1](Float64(z.re), Float64(z.im))


@always_inline
def _libm_cexp[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    comptime if dt == DType.float32:
        var z32 = ComplexSIMD[DType.float32, 1](Float32(z.re), Float32(z.im))
        var r = _cexp32(z32)
        return ComplexSIMD[dt, 1](Scalar[dt](r.re), Scalar[dt](r.im))
    else:
        var z64 = ComplexSIMD[DType.float64, 1](Float64(z.re), Float64(z.im))
        var r = _cexp64(z64)
        return ComplexSIMD[dt, 1](Scalar[dt](r.re), Scalar[dt](r.im))


@always_inline
def _libm_clog[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    comptime if dt == DType.float32:
        var z32 = ComplexSIMD[DType.float32, 1](Float32(z.re), Float32(z.im))
        var r = _clog32(z32)
        return ComplexSIMD[dt, 1](Scalar[dt](r.re), Scalar[dt](r.im))
    else:
        var z64 = ComplexSIMD[DType.float64, 1](Float64(z.re), Float64(z.im))
        var r = _clog64(z64)
        return ComplexSIMD[dt, 1](Scalar[dt](r.re), Scalar[dt](r.im))


@always_inline
def _libm_csqrt[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    comptime if dt == DType.float32:
        var z32 = ComplexSIMD[DType.float32, 1](Float32(z.re), Float32(z.im))
        var r = _csqrt32(z32)
        return ComplexSIMD[dt, 1](Scalar[dt](r.re), Scalar[dt](r.im))
    else:
        var z64 = ComplexSIMD[DType.float64, 1](Float64(z.re), Float64(z.im))
        var r = _csqrt64(z64)
        return ComplexSIMD[dt, 1](Scalar[dt](r.re), Scalar[dt](r.im))


@always_inline
def _libm_csin[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    comptime if dt == DType.float32:
        var z32 = ComplexSIMD[DType.float32, 1](Float32(z.re), Float32(z.im))
        var r = _csin32(z32)
        return ComplexSIMD[dt, 1](Scalar[dt](r.re), Scalar[dt](r.im))
    else:
        var z64 = ComplexSIMD[DType.float64, 1](Float64(z.re), Float64(z.im))
        var r = _csin64(z64)
        return ComplexSIMD[dt, 1](Scalar[dt](r.re), Scalar[dt](r.im))


@always_inline
def _libm_ccos[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    comptime if dt == DType.float32:
        var z32 = ComplexSIMD[DType.float32, 1](Float32(z.re), Float32(z.im))
        var r = _ccos32(z32)
        return ComplexSIMD[dt, 1](Scalar[dt](r.re), Scalar[dt](r.im))
    else:
        var z64 = ComplexSIMD[DType.float64, 1](Float64(z.re), Float64(z.im))
        var r = _ccos64(z64)
        return ComplexSIMD[dt, 1](Scalar[dt](r.re), Scalar[dt](r.im))


@always_inline
def _libm_ctanh[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    comptime if dt == DType.float32:
        var z32 = ComplexSIMD[DType.float32, 1](Float32(z.re), Float32(z.im))
        var r = _ctanh32(z32)
        return ComplexSIMD[dt, 1](Scalar[dt](r.re), Scalar[dt](r.im))
    else:
        var z64 = ComplexSIMD[DType.float64, 1](Float64(z.re), Float64(z.im))
        var r = _ctanh64(z64)
        return ComplexSIMD[dt, 1](Scalar[dt](r.re), Scalar[dt](r.im))


@always_inline
def _complex_hypot[dt: DType](z: ComplexSIMD[dt, 1]) -> Scalar[dt]:
    comptime if dt == DType.float32:
        return Scalar[dt](
            external_call["hypotf", Float32, Float32, Float32](
                Float32(z.re), Float32(z.im)
            )
        )
    else:
        return Scalar[dt](
            external_call["hypot", Float64, Float64, Float64](
                Float64(z.re), Float64(z.im)
            )
        )


@always_inline
def _libm_hypot[dt: DType](x: Scalar[dt], y: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float32:
        return Scalar[dt](
            external_call["hypotf", Float32, Float32, Float32](
                Float32(x), Float32(y)
            )
        )
    else:
        return Scalar[dt](
            external_call["hypot", Float64, Float64, Float64](
                Float64(x), Float64(y)
            )
        )


@always_inline
def _libm_atan2[dt: DType](y: Scalar[dt], x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float32:
        return Scalar[dt](
            external_call["atan2f", Float32, Float32, Float32](
                Float32(y), Float32(x)
            )
        )
    else:
        return Scalar[dt](
            external_call["atan2", Float64, Float64, Float64](
                Float64(y), Float64(x)
            )
        )


@always_inline
def _loge2[dt: DType]() -> Scalar[dt]:
    return Scalar[dt](0.693147180559945309417232121458176568)


@always_inline
def _log2e[dt: DType]() -> Scalar[dt]:
    return Scalar[dt](1.442695040888963407359924681001892137)


@always_inline
def _log10e[dt: DType]() -> Scalar[dt]:
    return Scalar[dt](0.434294481903251827651128918916605082)


@always_inline
def _libm_cunary[
    dt: DType, name32: String, name64: String
](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    """Call a libm complex unary function at the component precision."""
    comptime if dt == DType.float32:
        var z32 = ComplexSIMD[DType.float32, 1](Float32(z.re), Float32(z.im))
        var r = external_call[
            name32,
            ComplexSIMD[DType.float32, 1],
            ComplexSIMD[DType.float32, 1],
        ](z32)
        return ComplexSIMD[dt, 1](Scalar[dt](r.re), Scalar[dt](r.im))
    else:
        var z64 = ComplexSIMD[DType.float64, 1](Float64(z.re), Float64(z.im))
        var r = external_call[
            name64,
            ComplexSIMD[DType.float64, 1],
            ComplexSIMD[DType.float64, 1],
        ](z64)
        return ComplexSIMD[dt, 1](Scalar[dt](r.re), Scalar[dt](r.im))


@always_inline
def _libm_ctan[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    return _libm_cunary[dt, "ctanf", "ctan"](z)


@always_inline
def _libm_casin[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    return _libm_cunary[dt, "casinf", "casin"](z)


@always_inline
def _libm_cacos[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    return _libm_cunary[dt, "cacosf", "cacos"](z)


@always_inline
def _libm_catan[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    return _libm_cunary[dt, "catanf", "catan"](z)


@always_inline
def _libm_csinh[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    return _libm_cunary[dt, "csinhf", "csinh"](z)


@always_inline
def _libm_ccosh[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    return _libm_cunary[dt, "ccoshf", "ccosh"](z)


@always_inline
def _libm_casinh[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    return _libm_cunary[dt, "casinhf", "casinh"](z)


@always_inline
def _libm_cacosh[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    return _libm_cunary[dt, "cacoshf", "cacosh"](z)


@always_inline
def _libm_catanh[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
    return _libm_cunary[dt, "catanhf", "catanh"](z)


# ---------------------------------------------------------------------------
# Arithmetic kernels
# ---------------------------------------------------------------------------


@always_inline
def _abs_real[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
    comptime if _is_float_dt[dt]():
        return math_abs(a)
    elif dt == DType.bool:
        return a
    else:
        if a < Scalar[dt](0):
            return -a
        return a


@always_inline
def _int_reciprocal[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
    """NumPy's autovec loop: ``(T)(1.0 / in)``.

    The float conversion explains the zero cases: ``1.0/0`` is +inf, which
    converts to INT32_MIN/INT64_MIN for 32/64-bit signed types and to 0 after
    truncation for the narrower or unsigned types.  Non-zero inputs always
    yield a quotient in ``[-1, 1]``, where truncation matches integer division.
    """
    comptime if (
        dt == DType.uint8
        or dt == DType.uint16
        or dt == DType.uint32
        or dt == DType.uint64
        or dt == DType.bool
    ):
        if a == Scalar[dt](0):
            return Scalar[dt](0)
        return Scalar[dt](UInt64(1.0 / Float64(a)))
    else:
        if a == Scalar[dt](0):
            comptime if dt == DType.int32:
                return Scalar[dt](bitcast[DType.int32](UInt32(0x80000000)))
            elif dt == DType.int64:
                return Scalar[dt](
                    bitcast[DType.int64](UInt64(0x8000000000000000))
                )
            else:
                return Scalar[dt](0)
        return Scalar[dt](Int64(1.0 / Float64(a)))


struct NegativeOp(UnaryOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if dt == DType.bool:
            return a
        else:
            return -a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if dt == DType.bool:
            return a
        else:
            return -a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return ComplexSIMD[dt, 1](-a.re, -a.im)


struct PositiveOp(UnaryOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


struct SquareOp(UnaryOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if dt == DType.bool:
            return a
        else:
            return a * a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if dt == DType.bool:
            return a
        else:
            return a * a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return ComplexSIMD[dt, 1](
            a.re * a.re - a.im * a.im, Scalar[dt](2) * a.re * a.im
        )


struct ReciprocalOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) raises -> Scalar[dt]:
        comptime if dt == DType.float16:
            return Scalar[dt](Float32(1.0) / Float32(a))
        elif dt == DType.float32 or dt == DType.float64:
            return Scalar[dt](1.0) / a
        else:
            return _int_reciprocal[dt](a)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) raises -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        # Exact port of NumPy's ``@TYPE@_reciprocal`` complex loop: the
        # branch on |im| <= |re| avoids avoidable overflow and fixes the
        # signed zeros/NaN payloads of the generic division.
        var re = a.re
        var im = a.im
        if math_abs(im) <= math_abs(re):
            var r = im / re
            var d = re + im * r
            return ComplexSIMD[dt, 1](Scalar[dt](1) / d, -r / d)
        else:
            var r = re / im
            var d = re * r + im
            return ComplexSIMD[dt, 1](r / d, Scalar[dt](-1) / d)


struct ConjugateOp(UnaryOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return ComplexSIMD[dt, 1](a.re, -a.im)


struct SignOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if dt == DType.bool:
            return a
        elif _is_float_dt[dt]():
            if a > Scalar[dt](0):
                return Scalar[dt](1)
            if a < Scalar[dt](0):
                return Scalar[dt](-1)
            if a == Scalar[dt](0):
                return Scalar[dt](0)
            return a
        else:
            if a > Scalar[dt](0):
                return Scalar[dt](1)
            if a < Scalar[dt](0):
                return Scalar[dt](-1)
            return Scalar[dt](0)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        var radius = _complex_hypot[dt](a)
        if _is_nan_scalar[dt](radius):
            var nan_value = _pos_nan[dt]()
            return ComplexSIMD[dt, 1](nan_value, nan_value)
        if _is_inf_scalar[dt](radius):
            if _is_inf_scalar[dt](a.re):
                if _is_inf_scalar[dt](a.im):
                    var nan_value = _pos_nan[dt]()
                    return ComplexSIMD[dt, 1](nan_value, nan_value)
                var real_sign: Scalar[dt]
                if a.re > Scalar[dt](0):
                    real_sign = Scalar[dt](1)
                else:
                    real_sign = Scalar[dt](-1)
                return ComplexSIMD[dt, 1](real_sign, Scalar[dt](0))
            var imag_sign: Scalar[dt]
            if a.im > Scalar[dt](0):
                imag_sign = Scalar[dt](1)
            else:
                imag_sign = Scalar[dt](-1)
            return ComplexSIMD[dt, 1](Scalar[dt](0), imag_sign)
        if radius == Scalar[dt](0):
            return ComplexSIMD[dt, 1](Scalar[dt](0), Scalar[dt](0))
        return ComplexSIMD[dt, 1](a.re / radius, a.im / radius)


struct AbsoluteOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        return _abs_real[dt](a)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if _is_float_dt[dt]():
            return math_abs(a)
        else:
            return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


struct AbsoluteComplexOp(ComplexToRealOp):
    @staticmethod
    def apply[dt: DType](a: ComplexSIMD[dt, 1]) -> Scalar[dt]:
        return _complex_hypot[dt](a)


struct FabsOp(UnaryOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        return math_abs(a)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return math_abs(a)

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


# ---------------------------------------------------------------------------
# Rounding kernels
# ---------------------------------------------------------------------------


struct FloorOp(UnaryOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return math_floor(a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if _is_float_dt[dt]():
            return math_floor(a)
        else:
            return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


struct CeilOp(UnaryOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return math_ceil(a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if _is_float_dt[dt]():
            return math_ceil(a)
        else:
            return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


struct TruncOp(UnaryOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return math_trunc(a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if _is_float_dt[dt]():
            return math_trunc(a)
        else:
            return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


struct RintOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return math_round(a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return ComplexSIMD[dt, 1](math_round(a.re), math_round(a.im))


# ---------------------------------------------------------------------------
# Transcendental kernels
# ---------------------------------------------------------------------------


@always_inline
def _libm_sqrt[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float16:
        return Scalar[dt](math_sqrt(Float32(x)))
    else:
        return math_sqrt(x)


struct SqrtOp(UnaryOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_sqrt[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        # IEEE-754 square root is correctly rounded, so hardware ``sqrt`` and
        # libm agree bit-for-bit.  float16 matches NumPy's promote-to-float32
        # loop.
        comptime if dt == DType.float16:
            return math_sqrt(a.cast[DType.float32]()).cast[dt]()
        elif dt == DType.float32 or dt == DType.float64:
            return math_sqrt(a)
        else:
            return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_csqrt[dt](a)


struct CbrtOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_cbrt[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


struct ExpOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_exp[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_cexp[dt](a)


struct Exp2Op(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_exp2[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        var scaled = ComplexSIMD[dt, 1](
            a.re * _loge2[dt](), a.im * _loge2[dt]()
        )
        return _libm_cexp[dt](scaled)


struct Expm1Op(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_expm1[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        var half_sine = _libm_sin[dt](a.im / Scalar[dt](2))
        var real = (
            _libm_expm1[dt](a.re) * _libm_cos[dt](a.im)
            - (Scalar[dt](2) * half_sine) * half_sine
        )
        var imag = _libm_exp[dt](a.re) * _libm_sin[dt](a.im)
        return ComplexSIMD[dt, 1](real, imag)


struct LogOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_log[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_clog[dt](a)


struct Log2Op(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_log2[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        var logged = _libm_clog[dt](a)
        return ComplexSIMD[dt, 1](
            logged.re * _log2e[dt](), logged.im * _log2e[dt]()
        )


struct Log10Op(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_log10[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        var logged = _libm_clog[dt](a)
        return ComplexSIMD[dt, 1](
            logged.re * _log10e[dt](), logged.im * _log10e[dt]()
        )


struct Log1pOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_log1p[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        var shifted = a.re + Scalar[dt](1)
        var real = _libm_log[dt](_libm_hypot[dt](shifted, a.im))
        var imag = _libm_atan2[dt](a.im, shifted)
        return ComplexSIMD[dt, 1](real, imag)


struct SinOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_sin[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_csin[dt](a)


struct CosOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_cos[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_ccos[dt](a)


struct TanOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_tan[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_ctan[dt](a)


struct ArcsinOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_asin[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_casin[dt](a)


struct ArccosOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_acos[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_cacos[dt](a)


struct ArctanOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_atan[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_catan[dt](a)


struct SinhOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_sinh[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_csinh[dt](a)


struct CoshOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_cosh[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_ccosh[dt](a)


struct TanhOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_tanh[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_ctanh[dt](a)


struct ArcsinhOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_asinh[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_casinh[dt](a)


struct ArccoshOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_acosh[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_cacosh[dt](a)


struct ArctanhOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_float_dt[dt]():
            return _libm_atanh[dt](a)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return _libm_catanh[dt](a)


struct Deg2RadOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if dt == DType.float16:
            return Scalar[dt](Float32(a) * DEG2RAD32)
        elif dt == DType.float32:
            return a * Scalar[dt](DEG2RAD32)
        elif dt == DType.float64:
            return a * Scalar[dt](DEG2RAD64)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


struct Rad2DegOp(UnaryOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if dt == DType.float16:
            return Scalar[dt](Float32(a) * RAD2DEG32)
        elif dt == DType.float32:
            return a * Scalar[dt](RAD2DEG32)
        elif dt == DType.float64:
            return a * Scalar[dt](RAD2DEG64)
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


# ---------------------------------------------------------------------------
# Predicate kernels
# ---------------------------------------------------------------------------


struct IsNanOp(UnaryPredicateOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Bool:
        comptime if _is_float_dt[dt]():
            return _is_nan_scalar[dt](a)
        else:
            return False

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[DType.bool, width]:
        return SIMD[DType.bool, width](False)

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> Bool:
        return _is_nan_scalar[dt](a.re) or _is_nan_scalar[dt](a.im)


struct IsInfOp(UnaryPredicateOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Bool:
        comptime if _is_float_dt[dt]():
            return _is_inf_scalar[dt](a)
        else:
            return False

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[DType.bool, width]:
        return SIMD[DType.bool, width](False)

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> Bool:
        return _is_inf_scalar[dt](a.re) or _is_inf_scalar[dt](a.im)


struct IsFiniteOp(UnaryPredicateOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Bool:
        comptime if _is_float_dt[dt]():
            return _is_finite_scalar[dt](a)
        else:
            return True

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[DType.bool, width]:
        return SIMD[DType.bool, width](True)

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> Bool:
        return _is_finite_scalar[dt](a.re) and _is_finite_scalar[dt](a.im)


struct SignbitOp(UnaryPredicateOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Bool:
        return _sign_bit_scalar[dt](a)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[DType.bool, width]:
        return SIMD[DType.bool, width](False)

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> Bool:
        return _sign_bit_scalar[dt](a.re)


struct LogicalNotOp(UnaryPredicateOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Bool:
        return a == Scalar[dt](0)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[DType.bool, width]:
        return a == SIMD[dt, width](0)

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> Bool:
        return a.re == Scalar[dt](0) and a.im == Scalar[dt](0)


@always_inline
def _is_integral_dt[dt: DType]() -> Bool:
    return (
        dt == DType.bool
        or dt == DType.int8
        or dt == DType.uint8
        or dt == DType.int16
        or dt == DType.uint16
        or dt == DType.int32
        or dt == DType.uint32
        or dt == DType.int64
        or dt == DType.uint64
    )


struct InvertOp(UnaryOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_integral_dt[dt]():
            return ~a
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if _is_integral_dt[dt]():
            return ~a
        else:
            return a

    @staticmethod
    def apply_complex[dt: DType](a: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


# ---------------------------------------------------------------------------
# Dtype resolution helpers
# ---------------------------------------------------------------------------


def _preserve_code(name: String, code: DTypeCode) raises -> DTypeCode:
    """Same-dtype loops reject bool with NumPy's UFuncTypeError text."""
    if code == DTypeCode.BOOL:
        raise Error(_no_bool_loop_error(name))
    return code


def _bool_to_int8(code: DTypeCode) -> DTypeCode:
    if code == DTypeCode.BOOL:
        return DTypeCode.INT8
    return code


def _absolute_code(code: DTypeCode) -> DTypeCode:
    if code == DTypeCode.COMPLEX64:
        return DTypeCode.FLOAT32
    if code == DTypeCode.COMPLEX128:
        return DTypeCode.FLOAT64
    return code


def _require_real(name: String, code: DTypeCode) raises:
    if _is_complex_code(code):
        raise Error(unsupported_binary_error(name))


def _require_integer(name: String, code: DTypeCode) raises:
    if not _is_integer_code(code):
        raise Error(unsupported_binary_error(name))


def _run_same[
    Op: UnaryOp
](
    name: String,
    a: NDArray,
    result_code: DTypeCode,
    imm out: Optional[NDArray],
    where: Optional[NDArray],
) raises -> NDArray:
    # NumPy resolves a single ``T -> T`` loop, so the input is cast to the
    # loop (result) dtype before the kernel runs: ``sqrt(int8)`` computes in
    # float16, ``square(bool)`` in int8, and so on.
    var result = DTypeDesc(result_code)
    var prepared = prepare_unary(name, a, result, result, out, where)
    execute_unary[Op](prepared, where)
    return finish_unary(prepared, out, where)


def _run_bool[
    Op: UnaryPredicateOp
](
    name: String,
    a: NDArray,
    imm out: Optional[NDArray],
    where: Optional[NDArray],
) raises -> NDArray:
    var result = DTypeDesc(DTypeCode.BOOL)
    var prepared = prepare_unary(name, a, a.dtype(), result, out, where)
    execute_unary_bool[Op](prepared, where)
    return finish_unary(prepared, out, where)


def _run_complex_to_real[
    Op: ComplexToRealOp
](
    name: String,
    a: NDArray,
    result_code: DTypeCode,
    imm out: Optional[NDArray],
    where: Optional[NDArray],
) raises -> NDArray:
    var result = DTypeDesc(result_code)
    var prepared = prepare_unary(name, a, a.dtype(), result, out, where)
    execute_unary_complex_to_real[Op](prepared, where)
    return finish_unary(prepared, out, where)


# ---------------------------------------------------------------------------
# Arithmetic ufuncs
# ---------------------------------------------------------------------------


def negative(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = a.dtype().code
    if code == DTypeCode.BOOL:
        raise Error(_negative_bool_error())
    return _run_same[NegativeOp]("negative", a, code, out, where)


def positive(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = _preserve_code("positive", a.dtype().code)
    return _run_same[PositiveOp]("positive", a, code, out, where)


def sign(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = _preserve_code("sign", a.dtype().code)
    return _run_same[SignOp]("sign", a, code, out, where)


def square(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = _bool_to_int8(a.dtype().code)
    return _run_same[SquareOp]("square", a, code, out, where)


def reciprocal(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = _bool_to_int8(a.dtype().code)
    return _run_same[ReciprocalOp]("reciprocal", a, code, out, where)


def conjugate(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = _bool_to_int8(a.dtype().code)
    return _run_same[ConjugateOp]("conjugate", a, code, out, where)


def conj(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return conjugate(a, out, where)


def absolute(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = a.dtype().code
    if code == DTypeCode.COMPLEX64 or code == DTypeCode.COMPLEX128:
        return _run_complex_to_real[AbsoluteComplexOp](
            "absolute", a, _absolute_code(code), out, where
        )
    return _run_same[AbsoluteOp]("absolute", a, code, out, where)


def abs(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return absolute(a, out, where)


def fabs(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = a.dtype().code
    _require_real("fabs", code)
    return _run_same[FabsOp]("fabs", a, _float_result(code), out, where)


# ---------------------------------------------------------------------------
# Transcendental ufuncs
# ---------------------------------------------------------------------------


def sqrt(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[SqrtOp](
        "sqrt", a, _float_result(a.dtype().code), out, where
    )


def cbrt(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = a.dtype().code
    _require_real("cbrt", code)
    return _run_same[CbrtOp]("cbrt", a, _float_result(code), out, where)


def exp(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[ExpOp](
        "exp", a, _float_result(a.dtype().code), out, where
    )


def exp2(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[Exp2Op](
        "exp2", a, _float_result(a.dtype().code), out, where
    )


def expm1(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[Expm1Op](
        "expm1", a, _float_result(a.dtype().code), out, where
    )


def log(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[LogOp](
        "log", a, _float_result(a.dtype().code), out, where
    )


def log2(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[Log2Op](
        "log2", a, _float_result(a.dtype().code), out, where
    )


def log10(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[Log10Op](
        "log10", a, _float_result(a.dtype().code), out, where
    )


def log1p(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[Log1pOp](
        "log1p", a, _float_result(a.dtype().code), out, where
    )


def sin(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[SinOp](
        "sin", a, _float_result(a.dtype().code), out, where
    )


def cos(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[CosOp](
        "cos", a, _float_result(a.dtype().code), out, where
    )


def tan(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[TanOp](
        "tan", a, _float_result(a.dtype().code), out, where
    )


def arcsin(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[ArcsinOp](
        "arcsin", a, _float_result(a.dtype().code), out, where
    )


def arccos(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[ArccosOp](
        "arccos", a, _float_result(a.dtype().code), out, where
    )


def arctan(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[ArctanOp](
        "arctan", a, _float_result(a.dtype().code), out, where
    )


def sinh(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[SinhOp](
        "sinh", a, _float_result(a.dtype().code), out, where
    )


def cosh(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[CoshOp](
        "cosh", a, _float_result(a.dtype().code), out, where
    )


def tanh(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[TanhOp](
        "tanh", a, _float_result(a.dtype().code), out, where
    )


def arcsinh(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[ArcsinhOp](
        "arcsinh", a, _float_result(a.dtype().code), out, where
    )


def arccosh(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[ArccoshOp](
        "arccosh", a, _float_result(a.dtype().code), out, where
    )


def arctanh(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[ArctanhOp](
        "arctanh", a, _float_result(a.dtype().code), out, where
    )


def deg2rad(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = a.dtype().code
    _require_real("deg2rad", code)
    return _run_same[Deg2RadOp](
        "deg2rad", a, _float_result(code), out, where
    )


def radians(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    # ``radians`` is a distinct ufunc object in NumPy (unlike ``abs``/``conj``),
    # so errors must name it, not ``deg2rad``.
    var code = a.dtype().code
    _require_real("radians", code)
    return _run_same[Deg2RadOp](
        "radians", a, _float_result(code), out, where
    )


def rad2deg(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = a.dtype().code
    _require_real("rad2deg", code)
    return _run_same[Rad2DegOp](
        "rad2deg", a, _float_result(code), out, where
    )


def degrees(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = a.dtype().code
    _require_real("degrees", code)
    return _run_same[Rad2DegOp](
        "degrees", a, _float_result(code), out, where
    )


# ---------------------------------------------------------------------------
# Rounding ufuncs
# ---------------------------------------------------------------------------


def floor(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = a.dtype().code
    _require_real("floor", code)
    return _run_same[FloorOp]("floor", a, code, out, where)


def ceil(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = a.dtype().code
    _require_real("ceil", code)
    return _run_same[CeilOp]("ceil", a, code, out, where)


def trunc(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = a.dtype().code
    _require_real("trunc", code)
    return _run_same[TruncOp]("trunc", a, code, out, where)


def rint(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_same[RintOp](
        "rint", a, _float_result(a.dtype().code), out, where
    )


# ---------------------------------------------------------------------------
# Predicate ufuncs
# ---------------------------------------------------------------------------


def isnan(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_bool[IsNanOp]("isnan", a, out, where)


def isinf(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_bool[IsInfOp]("isinf", a, out, where)


def isfinite(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_bool[IsFiniteOp]("isfinite", a, out, where)


def signbit(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    _require_real("signbit", a.dtype().code)
    return _run_bool[SignbitOp]("signbit", a, out, where)


def logical_not(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return _run_bool[LogicalNotOp]("logical_not", a, out, where)


def invert(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    var code = a.dtype().code
    _require_integer("invert", code)
    return _run_same[InvertOp]("invert", a, code, out, where)


def bitwise_not(
    a: NDArray,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    return invert(a, out, where)


# ---------------------------------------------------------------------------
# around / round
# ---------------------------------------------------------------------------


@always_inline
def _negative_magnitude(decimals: Int) -> UInt64:
    """``abs(decimals)`` as UInt64, safe for Int.MIN."""
    return UInt64(-(decimals + 1)) + UInt64(1)


@always_inline
def _power_of_ten(magnitude: UInt64) -> Float64:
    """NumPy ``power_of_ten``: repeated multiplication (saturates to inf)."""
    var value = Float64(1.0)
    var remaining = magnitude
    while remaining > 0:
        value *= 10.0
        if value > 1.0e308:
            return value
        remaining -= 1
    return value


@always_inline
def _float_to_int32_cvt(value: Float64) -> Int32:
    """x86 C cast ``(int32_t)double``: NaN/out-of-range map to INT32_MIN."""
    if value != value or value >= 2147483648.0 or value < -2147483648.0:
        return bitcast[DType.int32](UInt32(0x80000000))
    return Int32(value)


@always_inline
def _float_to_int64_cvt(value: Float64) -> Int64:
    """x86 C cast ``(int64_t)double``: NaN/out-of-range map to INT64_MIN."""
    if (
        value != value
        or value >= 9223372036854775808.0
        or value < -9223372036854775808.0
    ):
        return bitcast[DType.int64](UInt64(0x8000000000000000))
    return Int64(value)


def _float_to_int_scalar[dt: DType](value: Float64) -> Scalar[dt]:
    comptime if dt == DType.uint8 or dt == DType.uint16:
        return Scalar[dt](UInt64(value))
    elif dt == DType.bool:
        if value != 0.0:
            return Scalar[dt](1)
        return Scalar[dt](0)
    elif dt == DType.int32:
        return Scalar[dt](_float_to_int32_cvt(value))
    elif dt == DType.int64:
        return Scalar[dt](_float_to_int64_cvt(value))
    elif dt == DType.uint64:
        # Same two-branch algorithm as uint32, at 64-bit width.
        if value != value or value < 9223372036854775808.0:
            return Scalar[dt](bitcast[DType.uint64](_float_to_int64_cvt(value)))
        var shifted = value - 9223372036854775808.0
        var bits = bitcast[DType.uint64](_float_to_int64_cvt(shifted))
        return Scalar[dt](bits ^ UInt64(0x8000000000000000))
    elif dt == DType.uint32:
        # NumPy's vectorized cast subtracts 2**31 and flips the sign bit for
        # values >= 2**31, so >= 2**32 becomes 0 while NaN takes the first
        # branch (matching the C compiler's branch on unordered compares).
        if value != value or value < 2147483648.0:
            return Scalar[dt](bitcast[DType.uint32](_float_to_int32_cvt(value)))
        var shifted = value - 2147483648.0
        var bits = bitcast[DType.uint32](_float_to_int32_cvt(shifted))
        return Scalar[dt](bits ^ UInt32(0x80000000))
    else:
        return Scalar[dt](Int64(value))


def _shape_list(a: NDArray) -> List[Int]:
    var shape = List[Int]()
    for axis in range(a.ndim()):
        shape.append(a.shape(axis))
    return shape^


def _is_integer_no_bool_code(code: DTypeCode) -> Bool:
    return (
        code == DTypeCode.INT8
        or code == DTypeCode.UINT8
        or code == DTypeCode.INT16
        or code == DTypeCode.UINT16
        or code == DTypeCode.INT32
        or code == DTypeCode.UINT32
        or code == DTypeCode.INT64
        or code == DTypeCode.UINT64
    )


def _cast_float64_loop[dt: DType](source: NDArray, result: NDArray) raises:
    var s_ptr = source.data_ptr()
    var r_ptr = result.data_ptr()
    var s_iter = source.flat_iter()
    var r_iter = result.flat_iter()
    while True:
        try:
            var s_off = s_iter.__next__()
            var r_off = r_iter.__next__()
            var x = load_scalar[DType.float64](s_ptr, s_off)
            store_scalar[dt](r_ptr, r_off, _float_to_int_scalar[dt](Float64(x)))
        except StopIteration:
            break


def _cast_float64_to(code: DTypeCode, source: NDArray, result: NDArray) raises:
    comptime for i in range(9):
        if Int(code.value) == i:
            _cast_float64_loop[STORAGE[i]](source, result)
            return
    raise Error("TypeError: invalid around dtype code")


def _around_rounding(
    a: NDArray, decimals: Int, imm out: Optional[NDArray]
) raises -> NDArray:
    """Port of ``PyArray_Round`` for real inputs (complex handled above)."""
    var code = a.dtype().code
    var is_integer = _is_integer_no_bool_code(code)

    if decimals >= 0:
        if is_integer:
            # NumPy copies (or assigns into ``out``) without touching values.
            if out:
                copyto(out.value(), a, casting="same_kind")
                return out.value()
            return a.copy()
        if decimals == 0:
            return rint(a, out)

        # multiply -> rint -> divide, all in ``out``/a fresh work buffer.
        var work: NDArray
        if out:
            work = out.value()
        else:
            work = NDArray(_shape_list(a), a.dtype())
        var factor = NDArray(Float64(_power_of_ten(UInt64(decimals))))
        var ret = multiply(a, factor, work)
        var rounded = rint(ret, out=ret)
        return true_divide(rounded, factor, rounded)

    var factor = NDArray(Float64(_power_of_ten(_negative_magnitude(decimals))))
    if out:
        # divide -> rint -> multiply, storing into the caller's output.
        var ret = true_divide(a, factor, out.value())
        var rounded = rint(ret, out=ret)
        return multiply(rounded, factor, rounded)

    if is_integer:
        # Compute in float64, then NumPy's unsafe cast back to the input dtype.
        var work = NDArray(_shape_list(a), DTypeDesc(DTypeCode.FLOAT64))
        var ret = true_divide(a, factor, work)
        var rounded = rint(ret, out=ret)
        var scaled = multiply(rounded, factor, rounded)
        var result = NDArray(_shape_list(a), a.dtype())
        _cast_float64_to(code, scaled, result)
        return result^

    var work = NDArray(_shape_list(a), a.dtype())
    var ret = true_divide(a, factor, work)
    var rounded = rint(ret, out=ret)
    return multiply(rounded, factor, rounded)


def around(
    a: NDArray, decimals: Int = 0, imm out: Optional[NDArray] = None
) raises -> NDArray:
    """NumPy ``around``/``round`` (banker's rounding, ``PyArray_Round``)."""
    if out:
        if out.value().size() != a.size():
            raise Error("ValueError: invalid output shape")

    if _is_complex_code(a.dtype().code):
        var arr: NDArray
        if out:
            arr = out.value()
        else:
            arr = a.copy()
        if out:
            if not _is_complex_code(out.value().dtype().code):
                raise Error(
                    "TypeError: Cannot set imaginary part of non-complex array."
                )
        var real_part = around(real(a), decimals)
        copyto(real(arr), real_part)
        var imag_part = around(imag(a), decimals)
        copyto(imag(arr), imag_part)
        return arr^

    return _around_rounding(a, decimals, out)


def round(
    a: NDArray, decimals: Int = 0, imm out: Optional[NDArray] = None
) raises -> NDArray:
    return around(a, decimals, out)


# ---------------------------------------------------------------------------
# clip
# ---------------------------------------------------------------------------


def _clip_bound_dropped(
    a_code: DTypeCode, imm bound: Optional[NDArray], is_minimum: Bool
) raises -> Bool:
    """NumPy ``_methods._clip`` pre-drop for out-of-range Python ints.

    Returns whether the bound must be treated as ``None``.  A bool return (not
    ``Optional[NDArray]``) is deliberate: Mojo deep-copies an ``NDArray``
    returned inside an ``Optional``, which would drop the ``SCALAR_TEMP`` weak
    flag and change NEP 50 promotion.
    """
    if not bound:
        return True
    if not _is_signed_code(a_code) and not _is_unsigned_code(a_code):
        return False
    if not bound.value().is_weak_scalar():
        return False
    if bound.value().dtype().code != DTypeCode.INT64:
        return False

    var parts = _weak_int_parts(bound.value())
    var negative = parts[0]
    var magnitude = parts[1]
    if is_minimum:
        if _is_signed_code(a_code):
            return negative and magnitude >= _signed_bounds(a_code)[0]
        return negative or magnitude == UInt64(0)
    if _is_signed_code(a_code):
        return not negative and magnitude >= _signed_bounds(a_code)[1]
    return not negative and magnitude >= _unsigned_bound(a_code)


def clip(
    a: NDArray,
    min_bound: Optional[NDArray] = None,
    max_bound: Optional[NDArray] = None,
    imm out: Optional[NDArray] = None,
    where: Optional[NDArray] = None,
) raises -> NDArray:
    """NumPy ``clip``: ``minimum(maximum(a, min), max)`` with weak bounds."""
    var code = a.dtype().code
    var drop_lower = _clip_bound_dropped(code, min_bound, True)
    var drop_upper = _clip_bound_dropped(code, max_bound, False)
    if drop_lower and drop_upper:
        return positive(a, out, where)
    if drop_lower:
        return minimum(a, max_bound.value(), out, where)
    if drop_upper:
        return maximum(a, min_bound.value(), out, where)
    var inner = maximum(a, min_bound.value())
    return minimum(inner, max_bound.value(), out, where)


# ---------------------------------------------------------------------------
# real / imag views
# ---------------------------------------------------------------------------


def _component_view(a: NDArray, dtype: DTypeDesc, delta: Int) raises -> NDArray:
    var shape = _shape_list(a)
    var strides = List[Int]()
    # Byte strides are unchanged: halving the itemsize doubles the stride in
    # *elements*, but ``stride`` is already measured in bytes.
    for axis in range(a.ndim()):
        strides.append(a.stride(axis))
    var meta = ArrayMeta.from_shape_strides(shape, strides, dtype)
    return NDArray(
        buffer=a._buffer.copy(),
        meta=ArcPointer(meta^),
        offset=a._offset + delta,
        flags=a._flags & ~OWNDATA,
    )


def real(a: NDArray) raises -> NDArray:
    """NumPy ``np.real``: the array itself, or a float view of a complex one."""
    var code = a.dtype().code
    if code == DTypeCode.COMPLEX64:
        return _component_view(a, DTypeDesc(DTypeCode.FLOAT32), 0)
    if code == DTypeCode.COMPLEX128:
        return _component_view(a, DTypeDesc(DTypeCode.FLOAT64), 0)
    return a


def imag(a: NDArray) raises -> NDArray:
    """NumPy ``np.imag``: a read-only zero array or the imaginary view."""
    var code = a.dtype().code
    if code == DTypeCode.COMPLEX64:
        return _component_view(
            a, DTypeDesc(DTypeCode.FLOAT32), Int(a.itemsize()) // 2
        )
    if code == DTypeCode.COMPLEX128:
        return _component_view(
            a, DTypeDesc(DTypeCode.FLOAT64), Int(a.itemsize()) // 2
        )
    var result = zeros(_shape_list(a), a.dtype())
    result.setflags(writeable=False)
    return result^
