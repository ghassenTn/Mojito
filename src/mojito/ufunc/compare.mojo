"""Comparison ufuncs (Step 07).

All six predicates share NumPy's comparison loop list: one homogeneous loop
per dtype plus the two exact mixed signed/unsigned loops ``qQ->?``/``Qq->?``.
Resolution is handled by :func:`core.comparison_operands`, which also folds
Python weak scalars into an exact compute pair so ``uint8_array < -1`` and
``int64_array < 2**63`` compare mathematically (no wraparound, no float
round-trip).

Floating-point NaN comparisons follow NumPy: ``==`` is False, ``!=`` is True,
and ordering predicates are False.  Complex values use NumPy's lexicographic
order (real part first, then imaginary part).  Output dtype is always bool.
"""

from std.complex import ComplexSIMD

from mojito.array import NDArray
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.iteration import MixedPredicateOp, PredicateOp
from mojito.ufunc.core import (
    comparison_operands,
    execute_bool,
    execute_mixed_bool,
    finish,
    prepare,
)


trait CompareOp(MixedPredicateOp, PredicateOp):
    pass


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


@always_inline
def _vec_lt[
    dt: DType, width: SIMDLength
](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[DType.bool, width]:
    comptime if dt == DType.bool:
        return a.cast[DType.uint8]().lt(b.cast[DType.uint8]())
    else:
        return a.lt(b)


@always_inline
def _vec_le[
    dt: DType, width: SIMDLength
](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[DType.bool, width]:
    comptime if dt == DType.bool:
        return a.cast[DType.uint8]().le(b.cast[DType.uint8]())
    else:
        return a.le(b)


@always_inline
def _vec_gt[
    dt: DType, width: SIMDLength
](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[DType.bool, width]:
    comptime if dt == DType.bool:
        return a.cast[DType.uint8]().gt(b.cast[DType.uint8]())
    else:
        return a.gt(b)


@always_inline
def _vec_ge[
    dt: DType, width: SIMDLength
](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[DType.bool, width]:
    comptime if dt == DType.bool:
        return a.cast[DType.uint8]().ge(b.cast[DType.uint8]())
    else:
        return a.ge(b)


@always_inline
def _complex_equal[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
    return a.re == b.re and a.im == b.im


@always_inline
def _complex_lt[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
    if a.re != b.re:
        return a.re < b.re
    return a.im < b.im


@always_inline
def _complex_le[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
    if a.re != b.re:
        return a.re < b.re
    return a.im <= b.im


@always_inline
def _complex_gt[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
    if a.re != b.re:
        return a.re > b.re
    return a.im > b.im


@always_inline
def _complex_ge[
    dt: DType
](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
    if a.re != b.re:
        return a.re > b.re
    return a.im >= b.im


# -- mixed int64/uint64 predicates ------------------------------------------


@always_inline
def _mixed_equal[
    dt0: DType, dt1: DType
](a: Scalar[dt0], b: Scalar[dt1]) -> Bool:
    comptime if dt0 == DType.int64:
        if a < Scalar[dt0](0):
            return False
        return UInt64(a) == UInt64(b)
    else:
        if b < Scalar[dt1](0):
            return False
        return UInt64(a) == UInt64(b)


@always_inline
def _mixed_less[dt0: DType, dt1: DType](a: Scalar[dt0], b: Scalar[dt1]) -> Bool:
    comptime if dt0 == DType.int64:
        if a < Scalar[dt0](0):
            return True
        return UInt64(a) < UInt64(b)
    else:
        if b < Scalar[dt1](0):
            return False
        return UInt64(a) < UInt64(b)


@always_inline
def _mixed_greater[
    dt0: DType, dt1: DType
](a: Scalar[dt0], b: Scalar[dt1]) -> Bool:
    comptime if dt0 == DType.int64:
        if a < Scalar[dt0](0):
            return False
        return UInt64(a) > UInt64(b)
    else:
        if b < Scalar[dt1](0):
            return True
        return UInt64(a) > UInt64(b)


# ---------------------------------------------------------------------------
# Operation structs
# ---------------------------------------------------------------------------


struct EqualOp(CompareOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Bool:
        return a.eq(b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[DType.bool, width]:
        return a.eq(b)

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
        return _complex_equal[dt](a, b)

    @staticmethod
    def apply_mixed[
        dt0: DType, dt1: DType
    ](a: Scalar[dt0], b: Scalar[dt1]) -> Bool:
        return _mixed_equal[dt0, dt1](a, b)


struct NotEqualOp(CompareOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Bool:
        return a.ne(b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[DType.bool, width]:
        # Mojo's SIMD ne is ordered (NaN vs NaN yields False), while
        # NumPy's not_equal is unordered like scalar !=.
        return ~a.eq(b)

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
        return not _complex_equal[dt](a, b)

    @staticmethod
    def apply_mixed[
        dt0: DType, dt1: DType
    ](a: Scalar[dt0], b: Scalar[dt1]) -> Bool:
        return not _mixed_equal[dt0, dt1](a, b)


struct LessOp(CompareOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Bool:
        comptime if dt == DType.bool:
            return (not a) and b
        else:
            return a.lt(b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[DType.bool, width]:
        return _vec_lt[dt, width](a, b)

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
        return _complex_lt[dt](a, b)

    @staticmethod
    def apply_mixed[
        dt0: DType, dt1: DType
    ](a: Scalar[dt0], b: Scalar[dt1]) -> Bool:
        return _mixed_less[dt0, dt1](a, b)


struct LessEqualOp(CompareOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Bool:
        comptime if dt == DType.bool:
            return (not a) or b
        else:
            return a.le(b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[DType.bool, width]:
        return _vec_le[dt, width](a, b)

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
        return _complex_le[dt](a, b)

    @staticmethod
    def apply_mixed[
        dt0: DType, dt1: DType
    ](a: Scalar[dt0], b: Scalar[dt1]) -> Bool:
        return not _mixed_greater[dt0, dt1](a, b)


struct GreaterOp(CompareOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Bool:
        comptime if dt == DType.bool:
            return a and (not b)
        else:
            return a.gt(b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[DType.bool, width]:
        return _vec_gt[dt, width](a, b)

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
        return _complex_gt[dt](a, b)

    @staticmethod
    def apply_mixed[
        dt0: DType, dt1: DType
    ](a: Scalar[dt0], b: Scalar[dt1]) -> Bool:
        return _mixed_greater[dt0, dt1](a, b)


struct GreaterEqualOp(CompareOp):
    comptime VECTORIZABLE = True

    @staticmethod
    def apply[dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Bool:
        comptime if dt == DType.bool:
            return a or (not b)
        else:
            return a.ge(b)

    @staticmethod
    def apply_vec[
        dt: DType, width: SIMDLength
    ](a: SIMD[dt, width], b: SIMD[dt, width]) -> SIMD[DType.bool, width]:
        return _vec_ge[dt, width](a, b)

    @staticmethod
    def apply_complex[
        dt: DType
    ](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> Bool:
        return _complex_ge[dt](a, b)

    @staticmethod
    def apply_mixed[
        dt0: DType, dt1: DType
    ](a: Scalar[dt0], b: Scalar[dt1]) -> Bool:
        return not _mixed_less[dt0, dt1](a, b)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def _compare[
    Op: CompareOp
](
    name: String,
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    var resolved = comparison_operands(a, b)
    var prepared = prepare(
        name,
        a,
        b,
        resolved[0],
        resolved[1],
        DTypeDesc(DTypeCode.BOOL),
        out,
        where,
    )
    var domain = resolved[2]
    if domain >= 14:
        execute_mixed_bool[Op](prepared, domain, where)
    else:
        execute_bool[Op](prepared, where)
    return finish(prepared, out, where)


def equal(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _compare[EqualOp]("equal", a, b, out, where)


def not_equal(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _compare[NotEqualOp]("not_equal", a, b, out, where)


def less(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _compare[LessOp]("less", a, b, out, where)


def less_equal(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _compare[LessEqualOp]("less_equal", a, b, out, where)


def greater(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _compare[GreaterOp]("greater", a, b, out, where)


def greater_equal(
    a: NDArray,
    b: NDArray,
    imm out: Optional[NDArray] = None,
    imm where: Optional[NDArray] = None,
) raises -> NDArray:
    return _compare[GreaterEqualOp]("greater_equal", a, b, out, where)
