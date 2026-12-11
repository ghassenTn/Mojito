"""Shared ufunc machinery: resolution, validation, dispatch and output.

Step 07 fixes the operational contract that every ufunc implements:

* the public functions resolve ``(in0, in1, out)`` **once** from a static
  per-ufunc loop table (``dtype.promote`` plus the handful of NumPy loop
  quirks such as ``true_divide`` promoting integers to float64),
* NEP 50 weak Python scalars are folded into the effective operand dtypes
  before resolution; arithmetic/bitwise/shift narrow the scalar to the array
  dtype (raising the exact ``OverflowError`` when it does not fit), while
  comparisons keep the scalar's wider dtype when the value does not fit,
* Amendment A3: kernels are monomorphized only over the 14 resolved dtype
  codes.  Mismatched inputs are converted once with the Step 06 cast helpers
  before the loop; the loop itself has no per-element dtype branch,
* Amendment A1: in-place output is used only when the output operand is
  exactly layout-compatible with every input that shares its buffer.
  Otherwise the result is materialized in a fresh temporary and copied back
  with ``copyto`` (or a masked per-element copy for ``where=``),
* ``out=`` validation follows NumPy's order: read-only, ``where`` dtype,
  output cast, broadcast shapes (``a, b, out, where``), then the
  non-broadcastable-output check.  ``where=`` participates in the loop shape
  and leaves false elements untouched.

The dtype-selecting code is deliberately tiny: each ufunc supplies an
``Op`` struct implementing :class:`iteration.SameOp` or
:class:`iteration.PredicateOp`, and :class:`Prepared` carries the broadcast
plan and pre-cast operands into the monomorphized runner.
"""

from std.collections import List
from std.memory import Pointer, bitcast

from mojito.array import NDArray, buffers_overlap, copyto
from mojito.casting import _cast_one
from mojito.memory import keep_alive
from mojito.dtype import (
    CODE_ORDER,
    DTypeCode,
    DTypeDesc,
    ITEMSIZE,
    N_DTYPES,
    CastingRule,
    ScalarKind,
    can_cast,
    check_weak_int_fits,
    name_of,
    promote,
    weak_scalar_result_type,
)
from mojito.iteration import (
    BroadcastPlan,
    ComplexToRealOp,
    MixedPredicateOp,
    PredicateOp,
    SameOp,
    UnaryOp,
    UnaryPredicateOp,
    array_shape,
    array_strides,
    dispatch_bool,
    dispatch_same,
    dispatch_unary_bool,
    dispatch_unary_bool_complex,
    dispatch_unary_complex,
    dispatch_unary_complex_to_real,
    dispatch_unary_real,
    effective_strides,
    run_mixed_bool,
    shape_text,
    shape_size,
    shapes_text,
    try_broadcast_shapes,
)
from mojito.scalar import (
    SCALAR_BOOL,
    SCALAR_INT,
    SCALAR_UINT,
    load_scalar_value,
    python_from_raw,
)

# ---------------------------------------------------------------------------
# Feature switches and weak-scalar kinds
# ---------------------------------------------------------------------------

comptime STRICT_INT_DIV_ZERO = True
"""Integer ``//``/``%`` by zero raises ``ZeroDivisionError`` when True.

NumPy emits a RuntimeWarning and stores 0.  The project switch selects the
strict port behavior; set it to False for NumPy's warning-and-zero result.
"""

comptime WEAK_KIND_BOOL = UInt8(0)
comptime WEAK_KIND_INT = UInt8(1)
comptime WEAK_KIND_FLOAT = UInt8(2)
comptime WEAK_KIND_COMPLEX = UInt8(3)

comptime INT64_MAX_MAGNITUDE = UInt64(9223372036854775807)
comptime INT64_MIN_MAGNITUDE = UInt64(9223372036854775808)
comptime UINT64_MAX_MAGNITUDE = UInt64(18446744073709551615)

comptime CASTING_SAME_KIND = CastingRule(3)
comptime CASTING_SAFE = CastingRule(2)


# ---------------------------------------------------------------------------
# Small dtype helpers
# ---------------------------------------------------------------------------


def _is_signed_code(code: DTypeCode) -> Bool:
    return (
        code == DTypeCode.INT8
        or code == DTypeCode.INT16
        or code == DTypeCode.INT32
        or code == DTypeCode.INT64
    )


def _is_unsigned_code(code: DTypeCode) -> Bool:
    return (
        code == DTypeCode.UINT8
        or code == DTypeCode.UINT16
        or code == DTypeCode.UINT32
        or code == DTypeCode.UINT64
    )


def _is_integer_code(code: DTypeCode) -> Bool:
    return (
        code == DTypeCode.BOOL
        or _is_signed_code(code)
        or _is_unsigned_code(code)
    )


def _is_complex_code(code: DTypeCode) -> Bool:
    return code == DTypeCode.COMPLEX64 or code == DTypeCode.COMPLEX128


def _signed_bounds(code: DTypeCode) -> Tuple[UInt64, UInt64]:
    if code == DTypeCode.INT8:
        return (UInt64(128), UInt64(127))
    if code == DTypeCode.INT16:
        return (UInt64(32768), UInt64(32767))
    if code == DTypeCode.INT32:
        return (UInt64(2147483648), UInt64(2147483647))
    return (INT64_MIN_MAGNITUDE, INT64_MAX_MAGNITUDE)


def _unsigned_bound(code: DTypeCode) -> UInt64:
    if code == DTypeCode.UINT8:
        return UInt64(255)
    if code == DTypeCode.UINT16:
        return UInt64(65535)
    if code == DTypeCode.UINT32:
        return UInt64(4294967295)
    return UINT64_MAX_MAGNITUDE


def _int_representable(
    code: DTypeCode, negative: Bool, magnitude: UInt64
) -> Bool:
    """True when the Python int fits ``code``'s value range.

    Bool is deliberately reported as non-representable: NEP 50 always lifts a
    Python int combined with a bool array to the platform integer dtype.
    """
    if code == DTypeCode.BOOL:
        return False
    if _is_signed_code(code):
        var bounds = _signed_bounds(code)
        if negative:
            return magnitude <= bounds[0]
        return magnitude <= bounds[1]
    if _is_unsigned_code(code):
        if negative:
            return False
        return magnitude <= _unsigned_bound(code)
    return False


def _weak_kind(array: NDArray) -> UInt8:
    var code = array.dtype().code
    if code == DTypeCode.BOOL:
        return WEAK_KIND_BOOL
    if code == DTypeCode.FLOAT64:
        return WEAK_KIND_FLOAT
    if code == DTypeCode.COMPLEX128:
        return WEAK_KIND_COMPLEX
    return WEAK_KIND_INT


def _weak_int_parts(array: NDArray) raises -> Tuple[Bool, UInt64]:
    """Extract sign + magnitude from the 0-D weak-int temporary."""
    var value = python_from_raw(
        load_scalar_value(array.data_ptr(), 0, array.dtype())
    )
    if value.tag == SCALAR_INT:
        var signed = value._int
        if signed < 0:
            var bits = UInt64(bitcast[DType.uint64](signed))
            return (True, (~bits) + UInt64(1))
        return (False, UInt64(signed))
    if value.tag == SCALAR_UINT:
        return (False, value._uint)
    raise Error("TypeError: weak scalar is not a Python int")


def _weak_code_for(kind: UInt8, other: DTypeCode) -> DTypeCode:
    """Effective dtype for a weak scalar combined with a strong operand."""
    if kind == WEAK_KIND_BOOL:
        return other
    if kind == WEAK_KIND_FLOAT:
        return weak_scalar_result_type(other, ScalarKind.FLOAT)
    if kind == WEAK_KIND_COMPLEX:
        if other == DTypeCode.FLOAT16 or other == DTypeCode.FLOAT32:
            return DTypeCode.COMPLEX64
        if other == DTypeCode.COMPLEX64:
            return DTypeCode.COMPLEX64
        return DTypeCode.COMPLEX128
    return other


def _both_weak_code(a: NDArray, b: NDArray) raises -> DTypeCode:
    """Common dtype for two Python scalars (``np.add(1, 2.5)``)."""
    var ka = _weak_kind(a)
    var kb = _weak_kind(b)
    var kinds = List[UInt8]()
    kinds.append(ka)
    kinds.append(kb)
    for i in range(2):
        if kinds[i] == WEAK_KIND_COMPLEX:
            return DTypeCode.COMPLEX128
    for i in range(2):
        if kinds[i] == WEAK_KIND_FLOAT:
            return DTypeCode.FLOAT64
    for i in range(2):
        if kinds[i] == WEAK_KIND_INT:
            var negative_a = False
            var negative_b = False
            var magnitude_a = UInt64(0)
            var magnitude_b = UInt64(0)
            if _weak_kind(a) == WEAK_KIND_INT:
                var parts = _weak_int_parts(a)
                negative_a = parts[0]
                magnitude_a = parts[1]
            if _weak_kind(b) == WEAK_KIND_INT:
                var parts = _weak_int_parts(b)
                negative_b = parts[0]
                magnitude_b = parts[1]
            var any_negative = negative_a or negative_b
            var max_magnitude = max(magnitude_a, magnitude_b)
            if any_negative:
                if max_magnitude <= INT64_MIN_MAGNITUDE:
                    return DTypeCode.INT64
                return DTypeCode.FLOAT64
            if max_magnitude <= INT64_MAX_MAGNITUDE:
                return DTypeCode.INT64
            return DTypeCode.UINT64
    return DTypeCode.BOOL


def _narrow_weak(
    kind: UInt8, other: DTypeDesc, weak: NDArray
) raises -> Tuple[DTypeDesc, DTypeDesc]:
    """Effective pair for one weak Python scalar and one strong operand."""
    if kind == WEAK_KIND_BOOL:
        return (other, other)
    if kind == WEAK_KIND_INT:
        var parts = _weak_int_parts(weak)
        var code = other.code
        if code == DTypeCode.BOOL:
            # bool + Python int lifts to the platform integer.
            check_weak_int_fits(code, parts[0], parts[1])
            return (DTypeDesc(DTypeCode.INT64), DTypeDesc(DTypeCode.INT64))
        if _is_integer_code(code):
            if _int_representable(code, parts[0], parts[1]):
                return (other, other)
            check_weak_int_fits(code, parts[0], parts[1])
            return (other, other)
        # float/complex: any representable Python int converts on cast.
        check_weak_int_fits(code, parts[0], parts[1])
        return (other, other)
    var code = _weak_code_for(kind, other.code)
    return (DTypeDesc(code), DTypeDesc(code))


def effective_operands_narrow(
    a: NDArray, b: NDArray
) raises -> Tuple[DTypeDesc, DTypeDesc]:
    """Effective dtypes for arithmetic/bitwise/shift/maximum.

    Weak Python ints are narrowed to the other operand's dtype when the value
    fits (NumPy's NEP 50 arithmetic rule); otherwise NumPy's exact
    ``OverflowError`` is raised.  Weak floats narrow to float16/float32 and
    lift integers to float64.  bool + Python int lifts to int64.
    """
    var a_weak = a.is_weak_scalar()
    var b_weak = b.is_weak_scalar()
    if a_weak and b_weak:
        var code = _both_weak_code(a, b)
        return (DTypeDesc(code), DTypeDesc(code))
    if a_weak:
        return _narrow_weak(_weak_kind(a), b.dtype(), a)
    if b_weak:
        return _narrow_weak(_weak_kind(b), a.dtype(), b)
    return (a.dtype(), b.dtype())


def _homogeneous_compare(
    code: DTypeCode,
) -> Tuple[DTypeDesc, DTypeDesc, Int]:
    return (DTypeDesc(code), DTypeDesc(code), Int(code.value))


# ---------------------------------------------------------------------------
# Resolution tables
# ---------------------------------------------------------------------------

# All six comparison ufuncs share NumPy's loop list: 14 homogeneous loops plus
# qQ->? and Qq->?.  This table maps the resolved input dtype pair to a
# comparison domain (0..13 homogeneous, 14 = int64/uint64, 15 = uint64/int64).
comptime COMPARE_DOMAIN = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,  # bool
    1,
    1,
    3,
    3,
    5,
    5,
    7,
    7,
    14,
    9,
    10,
    11,
    12,
    13,  # int8
    2,
    3,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,  # uint8
    3,
    3,
    3,
    3,
    5,
    5,
    7,
    7,
    14,
    10,
    10,
    11,
    12,
    13,  # int16
    4,
    5,
    4,
    5,
    4,
    5,
    6,
    7,
    8,
    10,
    10,
    11,
    12,
    13,  # uint16
    5,
    5,
    5,
    5,
    5,
    5,
    7,
    7,
    14,
    11,
    11,
    11,
    13,
    13,  # int32
    6,
    7,
    6,
    7,
    6,
    7,
    6,
    7,
    8,
    11,
    11,
    11,
    13,
    13,  # uint32
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    14,
    11,
    11,
    11,
    13,
    13,  # int64
    8,
    15,
    8,
    15,
    8,
    15,
    8,
    15,
    8,
    11,
    11,
    11,
    13,
    13,  # uint64
    9,
    9,
    9,
    10,
    10,
    11,
    11,
    11,
    11,
    9,
    10,
    11,
    12,
    13,  # float16
    10,
    10,
    10,
    10,
    10,
    11,
    11,
    11,
    11,
    10,
    10,
    11,
    12,
    13,  # float32
    11,
    11,
    11,
    11,
    11,
    11,
    11,
    11,
    11,
    11,
    11,
    11,
    13,
    13,  # float64
    12,
    12,
    12,
    12,
    12,
    13,
    13,
    13,
    13,
    12,
    12,
    13,
    12,
    13,  # complex64
    13,
    13,
    13,
    13,
    13,
    13,
    13,
    13,
    13,
    13,
    13,
    13,
    13,
    13,  # complex128
)


def _code_index(code: DTypeCode) -> Int:
    return Int(code.value)


def compare_domain(a: DTypeCode, b: DTypeCode) -> Int:
    """Resolved comparison domain for an input dtype pair."""
    comptime for i in range(N_DTYPES):
        if a.value == UInt8(i):
            comptime for j in range(N_DTYPES):
                if b.value == UInt8(j):
                    return Int(COMPARE_DOMAIN[i * N_DTYPES + j])
    return 0


def compare_domain_codes(domain: Int) -> Tuple[DTypeCode, DTypeCode]:
    """Input dtypes used to run one comparison domain."""
    if domain == 14:
        return (DTypeCode.INT64, DTypeCode.UINT64)
    if domain == 15:
        return (DTypeCode.UINT64, DTypeCode.INT64)
    return (DTypeCode(UInt8(domain)), DTypeCode(UInt8(domain)))


def comparison_operands(
    a: NDArray, b: NDArray
) raises -> Tuple[DTypeDesc, DTypeDesc, Int]:
    """Resolve a comparison to a compute dtype pair plus domain.

    Strong/strong pairs use NumPy's loop table (including the two mixed
    int64/uint64 loops).  Weak Python scalars narrow to the strong operand
    when the value fits, and otherwise use the smallest exact compute pair
    (int64, uint64, or one of the mixed signed/unsigned domains) so values
    outside the array dtype still compare mathematically, exactly like NumPy.
    """
    var a_weak = a.is_weak_scalar()
    var b_weak = b.is_weak_scalar()
    if not a_weak and not b_weak:
        var domain = compare_domain(a.dtype().code, b.dtype().code)
        var codes = compare_domain_codes(domain)
        return (DTypeDesc(codes[0]), DTypeDesc(codes[1]), domain)
    if a_weak and b_weak:
        var code = _both_weak_code(a, b)
        return _homogeneous_compare(code)

    var weak_first = a_weak
    var weak = a if a_weak else b
    var strong = b if a_weak else a
    var code = strong.dtype().code
    var kind = _weak_kind(weak)

    if kind == WEAK_KIND_BOOL:
        return _homogeneous_compare(code)
    if kind == WEAK_KIND_FLOAT or kind == WEAK_KIND_COMPLEX:
        var compute = _weak_code_for(kind, code)
        return _homogeneous_compare(compute)

    var parts = _weak_int_parts(weak)
    var negative = parts[0]
    var magnitude = parts[1]

    if code == DTypeCode.BOOL:
        var compute = DTypeCode.INT64 if (
            negative or magnitude <= INT64_MAX_MAGNITUDE
        ) else DTypeCode.UINT64
        return _homogeneous_compare(compute)

    if _is_integer_code(code):
        if negative:
            if _is_signed_code(code):
                if _int_representable(code, True, magnitude):
                    return _homogeneous_compare(code)
                return _homogeneous_compare(DTypeCode.INT64)
            # Unsigned array vs a negative scalar: exact mixed compare.
            if weak_first:
                return (
                    DTypeDesc(DTypeCode.INT64),
                    DTypeDesc(DTypeCode.UINT64),
                    14,
                )
            return (
                DTypeDesc(DTypeCode.UINT64),
                DTypeDesc(DTypeCode.INT64),
                15,
            )
        if _int_representable(code, False, magnitude):
            return _homogeneous_compare(code)
        if _is_signed_code(code):
            if magnitude <= INT64_MAX_MAGNITUDE:
                return _homogeneous_compare(DTypeCode.INT64)
            if weak_first:
                return (
                    DTypeDesc(DTypeCode.UINT64),
                    DTypeDesc(DTypeCode.INT64),
                    15,
                )
            return (
                DTypeDesc(DTypeCode.INT64),
                DTypeDesc(DTypeCode.UINT64),
                14,
            )
        # Unsigned array, scalar above its range but below 2**64.
        return _homogeneous_compare(DTypeCode.UINT64)

    var compute = _weak_code_for(WEAK_KIND_INT, code)
    return _homogeneous_compare(compute)


# ---------------------------------------------------------------------------
# Resolution helpers used by the ufunc modules
# ---------------------------------------------------------------------------


def resolve_promote(a: DTypeCode, b: DTypeCode) -> DTypeCode:
    """Standard arithmetic/maximum loop result (``uint64+int64`` -> f64)."""
    return promote(a, b)


def resolve_true_divide(a: DTypeCode, b: DTypeCode) -> DTypeCode:
    """``true_divide`` loop result: integer/bool inputs become float64."""
    var code = promote(a, b)
    if _is_integer_code(code):
        return DTypeCode.FLOAT64
    return code


def resolve_bool_to_int8(a: DTypeCode, b: DTypeCode) -> DTypeCode:
    """Loop result for ``floor_divide``/``remainder``/``power``/shift.

    NumPy has no bool bool loop for these ufuncs; bool+bool resolves to int8.
    """
    var code = promote(a, b)
    if code == DTypeCode.BOOL:
        return DTypeCode.INT8
    return code


def unsupported_binary_error(name: String) -> String:
    """NumPy's generic unsupported-input-type message for binary ufuncs."""
    return String(
        "TypeError: ufunc '",
        name,
        (
            "' not supported for the input types, and the inputs could not be "
            "safely coerced to any supported types according to the casting "
            "rule ''safe''"
        ),
    )


def require_integer_operands(name: String, code: DTypeCode) raises:
    """Bitwise/shift loops exist only for integer (and bool) dtypes."""
    if not _is_integer_code(code):
        raise Error(unsupported_binary_error(name))


# ---------------------------------------------------------------------------
# Operand preparation
# ---------------------------------------------------------------------------


struct Prepared(Movable):
    """Everything the monomorphized kernel needs, resolved exactly once."""

    var a: NDArray
    var b: NDArray
    var temp: NDArray
    var plan: BroadcastPlan
    var a_code: Int
    var b_code: Int
    var result_code: Int
    var direct: Bool

    def __init__(
        out self,
        var a: NDArray,
        var b: NDArray,
        var temp: NDArray,
        var plan: BroadcastPlan,
        a_code: Int,
        b_code: Int,
        result_code: Int,
        direct: Bool,
    ):
        self.a = a^
        self.b = b^
        self.temp = temp^
        self.plan = plan^
        self.a_code = a_code
        self.b_code = b_code
        self.result_code = result_code
        self.direct = direct


def _dtype_desc(index: Int) -> DTypeDesc:
    return DTypeDesc(DTypeCode(UInt8(index)))


def _same_buffer(x: NDArray, y: NDArray) -> Bool:
    return buffers_overlap(x, y)


def _alias_layout_ok(
    input: NDArray, imm out: NDArray, imm loop_shape: List[Int]
) -> Bool:
    """Exact-buffer alias is safe only for the identical effective layout."""
    if not _same_buffer(input, out):
        return True
    if Int(input.data_ptr()) != Int(out.data_ptr()):
        return False
    if input.dtype() != out.dtype():
        return False
    var input_strides = effective_strides(
        array_shape(input), array_strides(input), loop_shape
    )
    var out_strides = effective_strides(
        array_shape(out), array_strides(out), loop_shape
    )
    for axis in range(len(loop_shape)):
        if input_strides[axis] != out_strides[axis]:
            return False
    return True


def _broadcast_error(shapes: List[List[Int]]) raises:
    raise Error(
        String(
            "ValueError: operands could not be broadcast together with shapes ",
            shapes_text(shapes),
            " ",
        )
    )


def _accumulate_shape(
    mut loop_shape: List[Int],
    imm next_shape: List[Int],
    shapes: List[List[Int]],
) raises:
    var merged = try_broadcast_shapes(loop_shape, next_shape)
    if not merged:
        _broadcast_error(shapes)
    loop_shape = merged.value().copy()


def prepare(
    name: String,
    a: NDArray,
    b: NDArray,
    a_dtype: DTypeDesc,
    b_dtype: DTypeDesc,
    result_dtype: DTypeDesc,
    imm out: Optional[NDArray],
    where: Optional[NDArray],
) raises -> Prepared:
    """Validate operands, cast once, choose direct/temporary output, plan."""
    # 1. NumPy checks the output's WRITEABLE flag before anything else.
    if out:
        if not out.value().flags_writeable():
            raise Error("ValueError: output array is read-only")

    # 2. A mask must be safely castable to bool (only bool qualifies).
    if where:
        if not can_cast(
            where.value().dtype().code, DTypeCode.BOOL, CASTING_SAFE
        ):
            raise Error(
                String(
                    "TypeError: Cannot cast array data from dtype('",
                    where.value().dtype().name(),
                    "') to dtype('bool') according to the rule 'safe'",
                )
            )

    # 3. The resolved output must be castable to out with same_kind.
    if out:
        if not can_cast(
            result_dtype.code, out.value().dtype().code, CASTING_SAME_KIND
        ):
            raise Error(
                String(
                    "UFuncTypeError: Cannot cast ufunc '",
                    name,
                    "' output from dtype('",
                    result_dtype.name(),
                    "') to dtype('",
                    out.value().dtype().name(),
                    "') with casting rule 'same_kind'",
                )
            )

    # 4. Broadcast in NumPy's operand order: a, b, out, where.
    var shapes = List[List[Int]]()
    var a_shape = array_shape(a)
    var b_shape = array_shape(b)
    shapes.append(a_shape.copy())
    shapes.append(b_shape.copy())
    var loop_shape = try_broadcast_shapes(a_shape, b_shape)
    if not loop_shape:
        if out:
            shapes.append(array_shape(out.value()))
        if where:
            shapes.append(array_shape(where.value()))
        _broadcast_error(shapes)
    var loop = loop_shape.value().copy()

    if out:
        var out_shape = array_shape(out.value())
        shapes.append(out_shape.copy())
        _accumulate_shape(loop, out_shape, shapes)
    if where:
        var where_shape = array_shape(where.value())
        shapes.append(where_shape.copy())
        _accumulate_shape(loop, where_shape, shapes)

    # 5. The output may not expand the result shape.
    if out:
        var out_shape = array_shape(out.value())
        if len(out_shape) != len(loop):
            raise Error(
                String(
                    "ValueError: non-broadcastable output operand with shape ",
                    shape_text(out_shape),
                    " doesn't match the broadcast shape ",
                    shape_text(loop),
                )
            )
        for axis in range(len(loop)):
            if out_shape[axis] != loop[axis]:
                raise Error(
                    String(
                        (
                            "ValueError: non-broadcastable output operand "
                            "with shape "
                        ),
                        shape_text(out_shape),
                        " doesn't match the broadcast shape ",
                        shape_text(loop),
                    )
                )

    # 6. Cast mismatched inputs once (Amendment A3).
    var a_cast = a
    if a.dtype().code != a_dtype.code:
        a_cast = a.astype(a_dtype, order="C", casting="unsafe")
    var b_cast = b
    if b.dtype().code != b_dtype.code:
        b_cast = b.astype(b_dtype, order="C", casting="unsafe")

    # 7. Choose direct in-place output only when every buffer-sharing input
    #    (including ``where``) has the exact same effective layout (Amendment A1).
    var direct = False
    if out:
        if out.value().dtype().code == result_dtype.code:
            direct = True
            if not _alias_layout_ok(a, out.value(), loop):
                direct = False
            if not _alias_layout_ok(b, out.value(), loop):
                direct = False
            if where:
                if not _alias_layout_ok(where.value(), out.value(), loop):
                    direct = False

    var temp: NDArray
    if direct:
        temp = NDArray(copy=out.value())
    else:
        temp = NDArray(loop, result_dtype)

    var a_strides = effective_strides(
        array_shape(a_cast), array_strides(a_cast), loop
    )
    var b_strides = effective_strides(
        array_shape(b_cast), array_strides(b_cast), loop
    )
    var out_strides: List[Int]
    if direct:
        out_strides = effective_strides(
            array_shape(temp), array_strides(temp), loop
        )
    else:
        out_strides = effective_strides(
            array_shape(temp), array_strides(temp), loop
        )
    var mask_strides = List[Int](length=len(loop), fill=0)
    if where:
        mask_strides = effective_strides(
            array_shape(where.value()),
            array_strides(where.value()),
            loop,
        )

    var plan = BroadcastPlan(
        loop, a_strides, b_strides, out_strides, mask_strides
    )
    return Prepared(
        a=a_cast^,
        b=b_cast^,
        temp=temp^,
        plan=plan^,
        a_code=Int(a_dtype.code.value),
        b_code=Int(b_dtype.code.value),
        result_code=Int(result_dtype.code.value),
        direct=direct,
    )


# ---------------------------------------------------------------------------
# Masked output copy (where= with a dtype-changing out)
# ---------------------------------------------------------------------------


@always_inline
def _offset_at(imm index: List[Int], imm strides: List[Int], ndim: Int) -> Int:
    var offset = 0
    for axis in range(ndim):
        var coordinate = index[axis]
        if coordinate != 0:
            offset += coordinate * strides[axis]
    return offset


@always_inline
def _advance(mut index: List[Int], imm shape: List[Int], ndim: Int) -> Bool:
    var axis = ndim - 1
    while axis >= 0:
        index[axis] += 1
        if index[axis] < shape[axis]:
            return True
        index[axis] = 0
        axis -= 1
    return False


def _masked_copy_pair[
    src: Int, dst: Int
](
    src_ptr: Pointer[UInt8, MutUntrackedOrigin],
    imm src_strides: List[Int],
    dst_ptr: Pointer[UInt8, MutUntrackedOrigin],
    imm dst_strides: List[Int],
    mask_ptr: Pointer[UInt8, MutUntrackedOrigin],
    imm mask_strides: List[Int],
    imm shape: List[Int],
) raises:
    var ndim = len(shape)
    var size = shape_size(shape)
    if size == 0:
        return
    var index = List[Int](length=max(ndim, 1), fill=0)
    for _ in range(size):
        var mask_off = _offset_at(index, mask_strides, ndim)
        if mask_ptr.unsafe_load(mask_off) != UInt8(0):
            var src_off = _offset_at(index, src_strides, ndim)
            var dst_off = _offset_at(index, dst_strides, ndim)
            _cast_one[src, dst](src_ptr, src_off, dst_ptr, dst_off, False)
        if ndim > 0:
            _ = _advance(index, shape, ndim)


def masked_copy(
    dst: NDArray,
    src: NDArray,
    imm dst_strides: List[Int],
    mask: NDArray,
    imm mask_strides: List[Int],
    imm shape: List[Int],
) raises:
    """Copy masked ``src`` elements into ``dst`` with a resolved cast."""
    var src_code = Int(src.dtype().code.value)
    var dst_code = Int(dst.dtype().code.value)
    var src_strides = effective_strides(
        array_shape(src), array_strides(src), shape
    )
    var safe_mask = mask
    var eff_mask_strides = mask_strides.copy()
    if buffers_overlap(dst, mask):
        safe_mask = mask.copy()
        eff_mask_strides = effective_strides(
            array_shape(safe_mask), array_strides(safe_mask), shape
        )
    var src_ptr = src.data_ptr()
    var dst_ptr = dst.data_ptr()
    var mask_ptr = safe_mask.data_ptr()
    comptime for s in range(N_DTYPES):
        if src_code == s:
            comptime for d in range(N_DTYPES):
                if dst_code == d:
                    _masked_copy_pair[s, d](
                        src_ptr,
                        src_strides,
                        dst_ptr,
                        dst_strides,
                        mask_ptr,
                        eff_mask_strides,
                        shape,
                    )
                    keep_alive(dst)
                    keep_alive(src)
                    keep_alive(safe_mask)
                    return
    raise Error("TypeError: unsupported masked copy")


# ---------------------------------------------------------------------------
# Kernel invocation and finish
# ---------------------------------------------------------------------------


def execute_same[
    Op: SameOp
](ref p: Prepared, where: Optional[NDArray],) raises:
    """Run a same-dtype kernel over the prepared plan."""
    var mask_ptr = p.temp.data_ptr()
    if where:
        mask_ptr = where.value().data_ptr()
    dispatch_same[Op](
        p.result_code,
        p.a.data_ptr(),
        p.b.data_ptr(),
        p.temp.data_ptr(),
        mask_ptr,
        True if where else False,
        p.plan,
    )


def execute_bool[
    Op: PredicateOp
](ref p: Prepared, where: Optional[NDArray],) raises:
    """Run a predicate kernel writing bool bytes over the prepared plan."""
    var mask_ptr = p.temp.data_ptr()
    if where:
        mask_ptr = where.value().data_ptr()
    dispatch_bool[Op](
        p.a_code,
        p.a.data_ptr(),
        p.b.data_ptr(),
        p.temp.data_ptr(),
        mask_ptr,
        True if where else False,
        p.plan,
    )


def execute_mixed_bool[
    Op: MixedPredicateOp
](ref p: Prepared, domain: Int, where: Optional[NDArray],) raises:
    """Run a signed/unsigned mixed predicate over the prepared plan."""
    var mask_ptr = p.temp.data_ptr()
    if where:
        mask_ptr = where.value().data_ptr()
    if domain == 14:
        run_mixed_bool[7, 8, Op](
            p.a.data_ptr(),
            p.b.data_ptr(),
            p.temp.data_ptr(),
            mask_ptr,
            True if where else False,
            p.plan,
        )
        return
    run_mixed_bool[8, 7, Op](
        p.a.data_ptr(),
        p.b.data_ptr(),
        p.temp.data_ptr(),
        mask_ptr,
        True if where else False,
        p.plan,
    )


def finish(
    ref p: Prepared,
    imm out: Optional[NDArray],
    where: Optional[NDArray],
) raises -> NDArray:
    """Copy the temporary into ``out`` (or return it) and restore the handle."""
    if not out:
        return p.temp
    if p.direct:
        return out.value()

    if where:
        var dst = out.value()
        var dst_strides = effective_strides(
            array_shape(dst), array_strides(dst), p.plan.shape
        )
        var mask_strides = p.plan.strides_mask.copy()
        masked_copy(
            dst,
            p.temp,
            dst_strides,
            where.value(),
            mask_strides,
            p.plan.shape,
        )
    else:
        copyto(out.value(), p.temp, casting="same_kind")
    return out.value()


# ---------------------------------------------------------------------------
# Unary operand preparation and finish
# ---------------------------------------------------------------------------


struct PreparedUnary(Movable):
    """Resolved unary operands plus broadcast plan and output choice."""

    var a: NDArray
    var temp: NDArray
    var plan: BroadcastPlan
    var a_code: Int
    var result_code: Int
    var direct: Bool

    def __init__(
        out self,
        var a: NDArray,
        var temp: NDArray,
        var plan: BroadcastPlan,
        a_code: Int,
        result_code: Int,
        direct: Bool,
    ):
        self.a = a^
        self.temp = temp^
        self.plan = plan^
        self.a_code = a_code
        self.result_code = result_code
        self.direct = direct


def prepare_unary(
    name: String,
    a: NDArray,
    a_dtype: DTypeDesc,
    result_dtype: DTypeDesc,
    imm out: Optional[NDArray],
    where: Optional[NDArray],
) raises -> PreparedUnary:
    """Validate, cast once, choose direct/temporary output, and plan."""
    # 1. NumPy checks the output's WRITEABLE flag before anything else.
    if out:
        if not out.value().flags_writeable():
            raise Error("ValueError: output array is read-only")

    # 2. A mask must be safely castable to bool (only bool qualifies).
    if where:
        if not can_cast(
            where.value().dtype().code, DTypeCode.BOOL, CASTING_SAFE
        ):
            raise Error(
                String(
                    "TypeError: Cannot cast array data from dtype('",
                    where.value().dtype().name(),
                    "') to dtype('bool') according to the rule 'safe'",
                )
            )

    # 3. The resolved output must be castable to out with same_kind.
    if out:
        if not can_cast(
            result_dtype.code, out.value().dtype().code, CASTING_SAME_KIND
        ):
            raise Error(
                String(
                    "UFuncTypeError: Cannot cast ufunc '",
                    name,
                    "' output from dtype('",
                    result_dtype.name(),
                    "') to dtype('",
                    out.value().dtype().name(),
                    "') with casting rule 'same_kind'",
                )
            )

    # 4. Broadcast in NumPy's operand order: a, out, where.
    var shapes = List[List[Int]]()
    var a_shape = array_shape(a)
    shapes.append(a_shape.copy())
    var loop = a_shape.copy()

    if out:
        var out_shape = array_shape(out.value())
        shapes.append(out_shape.copy())
        _accumulate_shape(loop, out_shape, shapes)
    if where:
        var where_shape = array_shape(where.value())
        shapes.append(where_shape.copy())
        _accumulate_shape(loop, where_shape, shapes)

    # 5. The output may not expand the result shape.
    if out:
        var out_shape = array_shape(out.value())
        if len(out_shape) != len(loop):
            raise Error(
                String(
                    "ValueError: non-broadcastable output operand with shape ",
                    shape_text(out_shape),
                    " doesn't match the broadcast shape ",
                    shape_text(loop),
                )
            )
        for axis in range(len(loop)):
            if out_shape[axis] != loop[axis]:
                raise Error(
                    String(
                        (
                            "ValueError: non-broadcastable output operand "
                            "with shape "
                        ),
                        shape_text(out_shape),
                        " doesn't match the broadcast shape ",
                        shape_text(loop),
                    )
                )

    # 6. Cast the input once (Amendment A3).
    var a_cast = a
    if a.dtype().code != a_dtype.code:
        a_cast = a.astype(a_dtype, order="C", casting="unsafe")

    # 7. Direct in-place output only when the input and ``where`` aliases have
    #    the exact same effective layout (Amendment A1).
    var direct = False
    if out:
        if out.value().dtype().code == result_dtype.code:
            direct = _alias_layout_ok(a, out.value(), loop)
            if where:
                if not _alias_layout_ok(where.value(), out.value(), loop):
                    direct = False

    var temp: NDArray
    if direct:
        temp = NDArray(copy=out.value())
    else:
        temp = NDArray(loop, result_dtype)

    var a_strides = effective_strides(
        array_shape(a_cast), array_strides(a_cast), loop
    )
    var zero_strides = List[Int](length=len(loop), fill=0)
    var out_strides = effective_strides(
        array_shape(temp), array_strides(temp), loop
    )
    var mask_strides = List[Int](length=len(loop), fill=0)
    if where:
        mask_strides = effective_strides(
            array_shape(where.value()),
            array_strides(where.value()),
            loop,
        )

    var plan = BroadcastPlan(
        loop, a_strides, zero_strides, out_strides, mask_strides
    )
    return PreparedUnary(
        a=a_cast^,
        temp=temp^,
        plan=plan^,
        a_code=Int(a_dtype.code.value),
        result_code=Int(result_dtype.code.value),
        direct=direct,
    )


def execute_unary[
    Op: UnaryOp
](ref p: PreparedUnary, where: Optional[NDArray],) raises:
    """Run a same-dtype unary kernel over the prepared plan."""
    var mask_ptr = p.temp.data_ptr()
    if where:
        mask_ptr = where.value().data_ptr()
    if p.result_code < 12:
        dispatch_unary_real[Op](
            p.result_code,
            p.a.data_ptr(),
            p.temp.data_ptr(),
            mask_ptr,
            True if where else False,
            p.plan,
        )
    else:
        dispatch_unary_complex[Op](
            p.result_code,
            p.a.data_ptr(),
            p.temp.data_ptr(),
            mask_ptr,
            True if where else False,
            p.plan,
        )


def execute_unary_bool[
    Op: UnaryPredicateOp
](ref p: PreparedUnary, where: Optional[NDArray],) raises:
    """Run a unary predicate writing bool bytes over the prepared plan."""
    var mask_ptr = p.temp.data_ptr()
    if where:
        mask_ptr = where.value().data_ptr()
    if p.a_code < 12:
        dispatch_unary_bool[Op](
            p.a_code,
            p.a.data_ptr(),
            p.temp.data_ptr(),
            mask_ptr,
            True if where else False,
            p.plan,
        )
    else:
        dispatch_unary_bool_complex[Op](
            p.a_code,
            p.a.data_ptr(),
            p.temp.data_ptr(),
            mask_ptr,
            True if where else False,
            p.plan,
        )


def execute_unary_complex_to_real[
    Op: ComplexToRealOp
](ref p: PreparedUnary, where: Optional[NDArray],) raises:
    """Run a complex -> real unary kernel over the prepared plan."""
    var mask_ptr = p.temp.data_ptr()
    if where:
        mask_ptr = where.value().data_ptr()
    dispatch_unary_complex_to_real[Op](
        p.a_code,
        p.result_code,
        p.a.data_ptr(),
        p.temp.data_ptr(),
        mask_ptr,
        True if where else False,
        p.plan,
    )


def finish_unary(
    ref p: PreparedUnary,
    imm out: Optional[NDArray],
    where: Optional[NDArray],
) raises -> NDArray:
    """Copy the temporary into ``out`` (or return it) and restore the handle."""
    if not out:
        return p.temp
    if p.direct:
        return out.value()

    if where:
        var dst = out.value()
        var dst_strides = effective_strides(
            array_shape(dst), array_strides(dst), p.plan.shape
        )
        var mask_strides = p.plan.strides_mask.copy()
        masked_copy(
            dst,
            p.temp,
            dst_strides,
            where.value(),
            mask_strides,
            p.plan.shape,
        )
    else:
        copyto(out.value(), p.temp, casting="same_kind")
    return out.value()
