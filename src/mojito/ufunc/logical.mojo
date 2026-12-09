"""Logical, bitwise and shift ufuncs (Step 07).

* ``logical_and``/``logical_or``/``logical_xor`` accept every numeric dtype,
  cast both operands to bool with NumPy truthiness (nonzero real, nonzero real
  or imaginary for complex) and produce a bool array,
* ``bitwise_and``/``bitwise_or``/``bitwise_xor`` use the standard promotion
  rule and reject float/complex inputs with NumPy's exact ufunc ``TypeError``,
* ``left_shift``/``right_shift`` promote to an integer compute dtype
  (bool+bool resolves to int8) and implement NumPy's count semantics:
  a negative count or a count >= the bit width shifts out to zero on the left,
  and saturates to a full sign fill (``-1`` for negative values) on the right.
"""

from std.complex import ComplexSIMD

from mojito.array import NDArray
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.iteration import SameOp
from mojito.ufunc.core import (
    effective_operands_narrow,
    execute_same,
    finish,
    prepare,
    require_integer_operands,
    resolve_bool_to_int8,
    resolve_promote,
)


@always_inline
def _is_integer_dt[dt: DType]() -> Bool:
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


# ---------------------------------------------------------------------------
# Logical ops (compute dtype is always bool)
# ---------------------------------------------------------------------------


struct LogicalAndOp(SameOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        comptime if dt == DType.bool:
            return a & b
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if dt == DType.bool:
            return a & b
        else:
            return a

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


struct LogicalOrOp(SameOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        comptime if dt == DType.bool:
            return a | b
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if dt == DType.bool:
            return a | b
        else:
            return a

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


struct LogicalXorOp(SameOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        comptime if dt == DType.bool:
            return a ^ b
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if dt == DType.bool:
            return a ^ b
        else:
            return a

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


# ---------------------------------------------------------------------------
# Bitwise ops (integer/bool only)
# ---------------------------------------------------------------------------


struct BitwiseAndOp(SameOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_integer_dt[dt]():
            return a & b
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if _is_integer_dt[dt]():
            return a & b
        else:
            return a

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


struct BitwiseOrOp(SameOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_integer_dt[dt]():
            return a | b
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if _is_integer_dt[dt]():
            return a | b
        else:
            return a

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


struct BitwiseXorOp(SameOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        comptime if _is_integer_dt[dt]():
            return a ^ b
        else:
            return a

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        comptime if _is_integer_dt[dt]():
            return a ^ b
        else:
            return a

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


# ---------------------------------------------------------------------------
# Shift ops
# ---------------------------------------------------------------------------


@always_inline
def _bit_width[dt: DType]() -> Int:
    comptime if dt == DType.int8 or dt == DType.uint8:
        return 8
    elif dt == DType.int16 or dt == DType.uint16:
        return 16
    elif dt == DType.int32 or dt == DType.uint32:
        return 32
    else:
        return 64


@always_inline
def _shift_left[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
    comptime if _is_integer_dt[dt]() and dt != DType.bool:
        var bits = _bit_width[dt]()
        if b < Scalar[dt](0):
            return Scalar[dt](0)
        if UInt64(b) >= UInt64(bits):
            return Scalar[dt](0)
        return a << b
    else:
        return a


@always_inline
def _shift_right[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
    comptime if _is_integer_dt[dt]() and dt != DType.bool:
        var bits = _bit_width[dt]()
        var maximal = Scalar[dt](bits - 1)
        if b < Scalar[dt](0):
            return a >> maximal
        if UInt64(b) >= UInt64(bits):
            return a >> maximal
        return a >> b
    else:
        return a


struct LeftShiftOp(SameOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        return _shift_left[dt](a, b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


struct RightShiftOp(SameOp):
    comptime VECTORIZABLE = False

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        return _shift_right[dt](a, b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[dt, width]:
        return a

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1]:
        return a


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def _logical[
    Op: SameOp
](
    name: String,
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var boolean = DTypeDesc(DTypeCode.BOOL)
    var prepared = prepare(
        name, a, b, boolean, boolean, boolean, out, where
    )
    execute_same[Op](prepared, where)
    return finish(prepared, out, where)


def logical_and(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _logical[LogicalAndOp]("logical_and", a, b, out, where)


def logical_or(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _logical[LogicalOrOp]("logical_or", a, b, out, where)


def logical_xor(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _logical[LogicalXorOp]("logical_xor", a, b, out, where)


def _bitwise[
    Op: SameOp
](
    name: String,
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var dtypes = effective_operands_narrow(a, b)
    var code = resolve_promote(dtypes[0].code, dtypes[1].code)
    require_integer_operands(name, code)
    var result = DTypeDesc(code)
    var prepared = prepare(name, a, b, result, result, result, out, where)
    execute_same[Op](prepared, where)
    return finish(prepared, out, where)


def bitwise_and(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _bitwise[BitwiseAndOp]("bitwise_and", a, b, out, where)


def bitwise_or(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _bitwise[BitwiseOrOp]("bitwise_or", a, b, out, where)


def bitwise_xor(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _bitwise[BitwiseXorOp]("bitwise_xor", a, b, out, where)


def _shift[
    Op: SameOp
](
    name: String,
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var dtypes = effective_operands_narrow(a, b)
    var code = resolve_bool_to_int8(dtypes[0].code, dtypes[1].code)
    require_integer_operands(name, code)
    var result = DTypeDesc(code)
    var prepared = prepare(name, a, b, result, result, result, out, where)
    execute_same[Op](prepared, where)
    return finish(prepared, out, where)


def left_shift(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _shift[LeftShiftOp]("left_shift", a, b, out, where)


def right_shift(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _shift[RightShiftOp]("right_shift", a, b, out, where)
