"""Runtime dtype system for mojito (Step 01).

NumPy identifies dtypes at runtime, while Mojo type parameters (and therefore
``size_of``) are compile-time only.  This module therefore owns a small,
stable dtype descriptor:

* :class:`DTypeCode` — a 1-byte runtime identity for the 14 numeric dtypes,
* :class:`DTypeDesc` — code + itemsize + alignment,
* compile-time primitive tables (itemsize, alignment, promotion, safe and
  same-kind casting) resolved with unrolled ``comptime for`` loops,
* NEP 50 weak-Python-scalar helpers.

The tables are generated from NumPy 2.5.5 by ``tests/gen_fixtures.py`` and are
verified exhaustively (14x14 promotion, 14x14x5 casting, 14 descriptors,
weak-scalar promotion and coercion) by ``tests/test_dtype.mojo``.

Ordering invariant: every 14-element table and every 14x14 table uses
``CODE_ORDER`` below.  Keep that order stable; fixtures and later kernels rely
on it.
"""

# ---------------------------------------------------------------------------
# DTypeCode
# ---------------------------------------------------------------------------


struct DTypeCode(Copyable, ImplicitlyCopyable):
    """Stable runtime code for one of NumPy 2.5.5's 14 numeric dtypes.

    The numbering is private to mojito (0..13 in ``CODE_ORDER``).  It is
    deliberately *not* NumPy's ``NPY_TYPES`` numbering; ``numpy_type_num``
    exposes that mapping for interop/documentation only.
    """

    var value: UInt8

    comptime BOOL = DTypeCode(0)
    comptime INT8 = DTypeCode(1)
    comptime UINT8 = DTypeCode(2)
    comptime INT16 = DTypeCode(3)
    comptime UINT16 = DTypeCode(4)
    comptime INT32 = DTypeCode(5)
    comptime UINT32 = DTypeCode(6)
    comptime INT64 = DTypeCode(7)
    comptime UINT64 = DTypeCode(8)
    comptime FLOAT16 = DTypeCode(9)
    comptime FLOAT32 = DTypeCode(10)
    comptime FLOAT64 = DTypeCode(11)
    comptime COMPLEX64 = DTypeCode(12)
    comptime COMPLEX128 = DTypeCode(13)

    def __init__(out self, value: UInt8):
        self.value = value

    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    def __ne__(self, other: Self) -> Bool:
        return self.value != other.value


comptime N_DTYPES = 14

comptime CODE_ORDER = (
    DTypeCode.BOOL,
    DTypeCode.INT8,
    DTypeCode.UINT8,
    DTypeCode.INT16,
    DTypeCode.UINT16,
    DTypeCode.INT32,
    DTypeCode.UINT32,
    DTypeCode.INT64,
    DTypeCode.UINT64,
    DTypeCode.FLOAT16,
    DTypeCode.FLOAT32,
    DTypeCode.FLOAT64,
    DTypeCode.COMPLEX64,
    DTypeCode.COMPLEX128,
)

# ---------------------------------------------------------------------------
# Oracle-generated primitive tables (NumPy 2.5.5, x86_64 Linux)
#
# All lookups below use unrolled ``comptime for`` loops over these tuples, so a
# runtime dtype query never allocates.  Do not turn these into List/Array
# values: that would reintroduce heap traffic (and Array[T, N] is not
# ImplicitlyCopyable in Mojo 1.2).
# ---------------------------------------------------------------------------

comptime ITEMSIZE = (
    UInt8(1),  # bool
    UInt8(1),  # int8
    UInt8(1),  # uint8
    UInt8(2),  # int16
    UInt8(2),  # uint16
    UInt8(4),  # int32
    UInt8(4),  # uint32
    UInt8(8),  # int64
    UInt8(8),  # uint64
    UInt8(2),  # float16
    UInt8(4),  # float32
    UInt8(8),  # float64
    UInt8(8),  # complex64
    UInt8(16),  # complex128
)

comptime ALIGNMENT = (
    Int16(1),  # bool
    Int16(1),  # int8
    Int16(1),  # uint8
    Int16(2),  # int16
    Int16(2),  # uint16
    Int16(4),  # int32
    Int16(4),  # uint32
    Int16(8),  # int64
    Int16(8),  # uint64
    Int16(2),  # float16
    Int16(4),  # float32
    Int16(8),  # float64
    Int16(4),  # complex64 (alignment != itemsize)
    Int16(8),  # complex128 (alignment != itemsize)
)

comptime KIND = (
    UInt8(98),  # 'b' bool
    UInt8(105),  # 'i' int8
    UInt8(117),  # 'u' uint8
    UInt8(105),  # 'i' int16
    UInt8(117),  # 'u' uint16
    UInt8(105),  # 'i' int32
    UInt8(117),  # 'u' uint32
    UInt8(105),  # 'i' int64
    UInt8(117),  # 'u' uint64
    UInt8(102),  # 'f' float16
    UInt8(102),  # 'f' float32
    UInt8(102),  # 'f' float64
    UInt8(99),  # 'c' complex64
    UInt8(99),  # 'c' complex128
)

comptime KIND_CHAR = (
    "b",
    "i",
    "u",
    "i",
    "u",
    "i",
    "u",
    "i",
    "u",
    "f",
    "f",
    "f",
    "c",
    "c",
)

comptime NAME = (
    "bool",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float16",
    "float32",
    "float64",
    "complex64",
    "complex128",
)

comptime CHAR = (
    "?",
    "b",
    "B",
    "h",
    "H",
    "i",
    "I",
    "l",
    "L",
    "e",
    "f",
    "d",
    "F",
    "D",
)

comptime NUMPY_TYPE_NUM = (
    UInt8(0),  # NPY_BOOL
    UInt8(1),  # NPY_BYTE
    UInt8(2),  # NPY_UBYTE
    UInt8(3),  # NPY_SHORT
    UInt8(4),  # NPY_USHORT
    UInt8(5),  # NPY_INT
    UInt8(6),  # NPY_UINT
    UInt8(7),  # NPY_LONG (int64 on this platform)
    UInt8(8),  # NPY_ULONG (uint64 on this platform)
    UInt8(23),  # NPY_HALF
    UInt8(11),  # NPY_FLOAT
    UInt8(12),  # NPY_DOUBLE
    UInt8(14),  # NPY_CFLOAT
    UInt8(15),  # NPY_CDOUBLE
)

# Component storage type for each dtype. Complex codes map to their component
# float type; kernels wrap them in ComplexSIMD.
comptime STORAGE = (
    DType.bool,
    DType.int8,
    DType.uint8,
    DType.int16,
    DType.uint16,
    DType.int32,
    DType.uint32,
    DType.int64,
    DType.uint64,
    DType.float16,
    DType.float32,
    DType.float64,
    DType.float32,
    DType.float64,
)

# Row-major 14x14 promotion matrix. Index: a * N_DTYPES + b.
comptime PROMOTE = (
    UInt8(0),
    UInt8(1),
    UInt8(2),
    UInt8(3),
    UInt8(4),
    UInt8(5),
    UInt8(6),
    UInt8(7),
    UInt8(8),
    UInt8(9),
    UInt8(10),
    UInt8(11),
    UInt8(12),
    UInt8(13),  # bool
    UInt8(1),
    UInt8(1),
    UInt8(3),
    UInt8(3),
    UInt8(5),
    UInt8(5),
    UInt8(7),
    UInt8(7),
    UInt8(11),
    UInt8(9),
    UInt8(10),
    UInt8(11),
    UInt8(12),
    UInt8(13),  # int8
    UInt8(2),
    UInt8(3),
    UInt8(2),
    UInt8(3),
    UInt8(4),
    UInt8(5),
    UInt8(6),
    UInt8(7),
    UInt8(8),
    UInt8(9),
    UInt8(10),
    UInt8(11),
    UInt8(12),
    UInt8(13),  # uint8
    UInt8(3),
    UInt8(3),
    UInt8(3),
    UInt8(3),
    UInt8(5),
    UInt8(5),
    UInt8(7),
    UInt8(7),
    UInt8(11),
    UInt8(10),
    UInt8(10),
    UInt8(11),
    UInt8(12),
    UInt8(13),  # int16
    UInt8(4),
    UInt8(5),
    UInt8(4),
    UInt8(5),
    UInt8(4),
    UInt8(5),
    UInt8(6),
    UInt8(7),
    UInt8(8),
    UInt8(10),
    UInt8(10),
    UInt8(11),
    UInt8(12),
    UInt8(13),  # uint16
    UInt8(5),
    UInt8(5),
    UInt8(5),
    UInt8(5),
    UInt8(5),
    UInt8(5),
    UInt8(7),
    UInt8(7),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(13),
    UInt8(13),  # int32
    UInt8(6),
    UInt8(7),
    UInt8(6),
    UInt8(7),
    UInt8(6),
    UInt8(7),
    UInt8(6),
    UInt8(7),
    UInt8(8),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(13),
    UInt8(13),  # uint32
    UInt8(7),
    UInt8(7),
    UInt8(7),
    UInt8(7),
    UInt8(7),
    UInt8(7),
    UInt8(7),
    UInt8(7),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(13),
    UInt8(13),  # int64
    UInt8(8),
    UInt8(11),
    UInt8(8),
    UInt8(11),
    UInt8(8),
    UInt8(11),
    UInt8(8),
    UInt8(11),
    UInt8(8),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(13),
    UInt8(13),  # uint64
    UInt8(9),
    UInt8(9),
    UInt8(9),
    UInt8(10),
    UInt8(10),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(9),
    UInt8(10),
    UInt8(11),
    UInt8(12),
    UInt8(13),  # float16
    UInt8(10),
    UInt8(10),
    UInt8(10),
    UInt8(10),
    UInt8(10),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(10),
    UInt8(10),
    UInt8(11),
    UInt8(12),
    UInt8(13),  # float32
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(11),
    UInt8(13),
    UInt8(13),  # float64
    UInt8(12),
    UInt8(12),
    UInt8(12),
    UInt8(12),
    UInt8(12),
    UInt8(13),
    UInt8(13),
    UInt8(13),
    UInt8(13),
    UInt8(12),
    UInt8(12),
    UInt8(13),
    UInt8(12),
    UInt8(13),  # complex64
    UInt8(13),
    UInt8(13),
    UInt8(13),
    UInt8(13),
    UInt8(13),
    UInt8(13),
    UInt8(13),
    UInt8(13),
    UInt8(13),
    UInt8(13),
    UInt8(13),
    UInt8(13),
    UInt8(13),
    UInt8(13),  # complex128
)

# Row-major 14x14 safe-cast matrix. Index: from * N_DTYPES + to.
comptime CAN_CAST_SAFE = (
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,  # bool
    False,
    True,
    False,
    True,
    False,
    True,
    False,
    True,
    False,
    True,
    True,
    True,
    True,
    True,  # int8
    False,
    False,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,  # uint8
    False,
    False,
    False,
    True,
    False,
    True,
    False,
    True,
    False,
    False,
    True,
    True,
    True,
    True,  # int16
    False,
    False,
    False,
    False,
    True,
    True,
    True,
    True,
    True,
    False,
    True,
    True,
    True,
    True,  # uint16
    False,
    False,
    False,
    False,
    False,
    True,
    False,
    True,
    False,
    False,
    False,
    True,
    False,
    True,  # int32
    False,
    False,
    False,
    False,
    False,
    False,
    True,
    True,
    True,
    False,
    False,
    True,
    False,
    True,  # uint32
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    True,
    False,
    False,
    False,
    True,
    False,
    True,  # int64
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    True,
    False,
    False,
    True,
    False,
    True,  # uint64
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    True,
    True,
    True,
    True,
    True,  # float16
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    True,
    True,
    True,
    True,  # float32
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    True,
    False,
    True,  # float64
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    True,
    True,  # complex64
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    True,  # complex128
)

# Row-major 14x14 same-kind-cast matrix. Index: from * N_DTYPES + to.
comptime CAN_CAST_SAME_KIND = (
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,  # bool
    False,
    True,
    False,
    True,
    False,
    True,
    False,
    True,
    False,
    True,
    True,
    True,
    True,
    True,  # int8
    False,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,  # uint8
    False,
    True,
    False,
    True,
    False,
    True,
    False,
    True,
    False,
    True,
    True,
    True,
    True,
    True,  # int16
    False,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,  # uint16
    False,
    True,
    False,
    True,
    False,
    True,
    False,
    True,
    False,
    True,
    True,
    True,
    True,
    True,  # int32
    False,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,  # uint32
    False,
    True,
    False,
    True,
    False,
    True,
    False,
    True,
    False,
    True,
    True,
    True,
    True,
    True,  # int64
    False,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,  # uint64
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    True,
    True,
    True,
    True,
    True,  # float16
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    True,
    True,
    True,
    True,
    True,  # float32
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    True,
    True,
    True,
    True,
    True,  # float64
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    True,
    True,  # complex64
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    True,
    True,  # complex128
)

# ---------------------------------------------------------------------------
# Allocation-free dtype queries
# ---------------------------------------------------------------------------


def itemsize_of(code: DTypeCode) -> UInt8:
    """Item size in bytes (NumPy ``dtype.itemsize``); 0 for an invalid code."""
    comptime for i in range(N_DTYPES):
        if code.value == UInt8(i):
            return ITEMSIZE[i]
    return 0


def alignment_of(code: DTypeCode) -> Int16:
    """Required alignment in bytes (NumPy ``dtype.alignment``)."""
    comptime for i in range(N_DTYPES):
        if code.value == UInt8(i):
            return ALIGNMENT[i]
    return 0


def kind_of(code: DTypeCode) -> UInt8:
    """ASCII kind character (``b``, ``i``, ``u``, ``f``, ``c``)."""
    comptime for i in range(N_DTYPES):
        if code.value == UInt8(i):
            return KIND[i]
    return UInt8(63)


def kind_char_of(code: DTypeCode) -> String:
    """One-character kind string, for display and diagnostics."""
    comptime for i in range(N_DTYPES):
        if code.value == UInt8(i):
            return String(KIND_CHAR[i])
    return String("?")


def name_of(code: DTypeCode) -> String:
    """Canonical NumPy name (``int32``, ``complex128``, ...)."""
    comptime for i in range(N_DTYPES):
        if code.value == UInt8(i):
            return String(NAME[i])
    return String("?")


def char_of(code: DTypeCode) -> String:
    """Canonical NumPy dtype character (``d``, ``F``, ``?``, ...)."""
    comptime for i in range(N_DTYPES):
        if code.value == UInt8(i):
            return String(CHAR[i])
    return String("?")


def numpy_type_num(code: DTypeCode) -> UInt8:
    """NumPy ``NPY_TYPES`` number for documentation/interop only."""
    comptime for i in range(N_DTYPES):
        if code.value == UInt8(i):
            return NUMPY_TYPE_NUM[i]
    return UInt8(255)


def storage_dtype_of(code: DTypeCode) -> DType:
    """Mojo component storage type used by kernels for this dtype."""
    comptime for i in range(N_DTYPES):
        if code.value == UInt8(i):
            return STORAGE[i]
    return DType.bool


def is_boolean(code: DTypeCode) -> Bool:
    return code == DTypeCode.BOOL


def is_signed(code: DTypeCode) -> Bool:
    return (
        code == DTypeCode.INT8
        or code == DTypeCode.INT16
        or code == DTypeCode.INT32
        or code == DTypeCode.INT64
    )


def is_unsigned(code: DTypeCode) -> Bool:
    return (
        code == DTypeCode.UINT8
        or code == DTypeCode.UINT16
        or code == DTypeCode.UINT32
        or code == DTypeCode.UINT64
    )


def is_integer(code: DTypeCode) -> Bool:
    return is_signed(code) or is_unsigned(code)


def is_float(code: DTypeCode) -> Bool:
    return (
        code == DTypeCode.FLOAT16
        or code == DTypeCode.FLOAT32
        or code == DTypeCode.FLOAT64
    )


def is_complex(code: DTypeCode) -> Bool:
    return code == DTypeCode.COMPLEX64 or code == DTypeCode.COMPLEX128


def dtype_from_index(index: Int) raises -> DTypeCode:
    """Validated constructor used by parsers/tests (0 <= index < 14)."""
    if index < 0 or index >= N_DTYPES:
        raise Error(String("ValueError: dtype index out of range: ", index))
    return DTypeCode(UInt8(index))


def dtype_from_name(name: String) raises -> DTypeCode:
    """Resolve one of the 14 canonical NumPy dtype names."""
    comptime for i in range(N_DTYPES):
        if String(NAME[i]) == name:
            return DTypeCode(UInt8(i))
    raise Error(String("TypeError: data type '", name, "' not understood"))


# ---------------------------------------------------------------------------
# DTypeDesc
# ---------------------------------------------------------------------------


struct DTypeDesc(Copyable, ImplicitlyCopyable):
    """Small runtime dtype descriptor (code + cached layout facts)."""

    var code: DTypeCode
    var itemsize: UInt8
    var alignment: Int16

    def __init__(out self, code: DTypeCode):
        self.code = code
        self.itemsize = itemsize_of(code)
        self.alignment = alignment_of(code)

    def __eq__(self, other: Self) -> Bool:
        return self.code == other.code

    def __ne__(self, other: Self) -> Bool:
        return self.code != other.code

    def name(self) -> String:
        return name_of(self.code)


# ---------------------------------------------------------------------------
# Promotion and casting
# ---------------------------------------------------------------------------


def promote(a: DTypeCode, b: DTypeCode) -> DTypeCode:
    """Exact ``np.result_type(dtype(a), dtype(b))`` for array/array operands."""
    comptime for i in range(N_DTYPES):
        if a.value == UInt8(i):
            comptime for j in range(N_DTYPES):
                if b.value == UInt8(j):
                    return DTypeCode(PROMOTE[i * N_DTYPES + j])
    return DTypeCode.BOOL


def result_type(a: DTypeCode, b: DTypeCode) -> DTypeCode:
    """Array/array dtype result, alias of :func:`promote`."""
    return promote(a, b)


struct CastingRule(Copyable, ImplicitlyCopyable):
    """The five NumPy casting rules."""

    var value: UInt8

    comptime NO = CastingRule(0)
    comptime EQUIV = CastingRule(1)
    comptime SAFE = CastingRule(2)
    comptime SAME_KIND = CastingRule(3)
    comptime UNSAFE = CastingRule(4)

    def __init__(out self, value: UInt8):
        self.value = value

    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    def __ne__(self, other: Self) -> Bool:
        return self.value != other.value


comptime CASTING_RULE_NAMES = ("no", "equiv", "safe", "same_kind", "unsafe")


def casting_rule_from_name(name: String) raises -> CastingRule:
    comptime for i in range(5):
        if String(CASTING_RULE_NAMES[i]) == name:
            return CastingRule(UInt8(i))
    raise Error(
        String(
            (
                "ValueError: casting must be one of 'no', 'equiv', 'safe', "
                "'same_kind', or 'unsafe'; got '"
            ),
            name,
            "'",
        )
    )


def casting_rule_name(rule: CastingRule) -> String:
    comptime for i in range(5):
        if rule.value == UInt8(i):
            return String(CASTING_RULE_NAMES[i])
    return String("?")


def can_cast(
    src: DTypeCode, dst: DTypeCode, rule: CastingRule = CastingRule.SAFE
) -> Bool:
    """Exact ``np.can_cast(src, dst, casting=rule)`` for the 14 dtypes."""
    if rule == CastingRule.NO or rule == CastingRule.EQUIV:
        return src == dst
    if rule == CastingRule.UNSAFE:
        return True
    if rule == CastingRule.SAFE:
        comptime for i in range(N_DTYPES):
            if src.value == UInt8(i):
                comptime for j in range(N_DTYPES):
                    if dst.value == UInt8(j):
                        return CAN_CAST_SAFE[i * N_DTYPES + j]
        return False
    if rule == CastingRule.SAME_KIND:
        comptime for i in range(N_DTYPES):
            if src.value == UInt8(i):
                comptime for j in range(N_DTYPES):
                    if dst.value == UInt8(j):
                        return CAN_CAST_SAME_KIND[i * N_DTYPES + j]
        return False
    return False


# ---------------------------------------------------------------------------
# NEP 50 weak Python scalars
# ---------------------------------------------------------------------------


struct ScalarKind(Copyable, ImplicitlyCopyable):
    """Kind of a weak Python scalar, independent of its value."""

    var value: UInt8

    comptime BOOL = ScalarKind(0)
    comptime INT = ScalarKind(1)
    comptime FLOAT = ScalarKind(2)

    def __init__(out self, value: UInt8):
        self.value = value

    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    def __ne__(self, other: Self) -> Bool:
        return self.value != other.value


def weak_scalar_result_type(code: DTypeCode, kind: ScalarKind) -> DTypeCode:
    """Dtype answer of ``np.result_type(dtype, py_scalar)`` (NEP 50).

    This mirrors ``np.result_type`` exactly: Python ints are magnitude-
    insensitive here (even 2**63 leaves an int8 dtype unchanged).  Actual
    arithmetic additionally applies :func:`check_weak_int_fits`; see the
    238 ``scalar_arith`` fixtures for the coercion/overflow half of NEP 50.
    """
    if kind == ScalarKind.BOOL:
        return code
    if kind == ScalarKind.INT:
        # bool + Python int promotes to the platform int (int64 on x86_64).
        if is_boolean(code):
            return DTypeCode.INT64
        return code
    if kind == ScalarKind.FLOAT:
        # Python float is weak for float/complex arrays, but promotes integer
        # (and bool) arrays to float64.
        if is_boolean(code) or is_integer(code):
            return DTypeCode.FLOAT64
        return code
    return code


comptime INT64_MAX_MAGNITUDE = UInt64(9223372036854775807)
comptime INT64_MIN_MAGNITUDE = UInt64(9223372036854775808)
comptime UINT64_MAX_MAGNITUDE = UInt64(18446744073709551615)


def _raise_int_too_large() raises:
    raise Error("OverflowError: Python int too large to convert to C long")


def _raise_int_out_of_bounds(
    code: DTypeCode, negative: Bool, magnitude: UInt64
) raises:
    if negative:
        raise Error(
            String(
                "OverflowError: Python integer -",
                magnitude,
                " out of bounds for ",
                name_of(code),
            )
        )
    raise Error(
        String(
            "OverflowError: Python integer ",
            magnitude,
            " out of bounds for ",
            name_of(code),
        )
    )


def _signed_max_magnitude(code: DTypeCode) -> UInt64:
    if code == DTypeCode.INT8:
        return UInt64(127)
    if code == DTypeCode.INT16:
        return UInt64(32767)
    if code == DTypeCode.INT32:
        return UInt64(2147483647)
    if code == DTypeCode.INT64:
        return INT64_MAX_MAGNITUDE
    return UInt64(0)


def _signed_min_magnitude(code: DTypeCode) -> UInt64:
    if code == DTypeCode.INT8:
        return UInt64(128)
    if code == DTypeCode.INT16:
        return UInt64(32768)
    if code == DTypeCode.INT32:
        return UInt64(2147483648)
    if code == DTypeCode.INT64:
        return INT64_MIN_MAGNITUDE
    return UInt64(0)


def _unsigned_max_magnitude(code: DTypeCode) -> UInt64:
    if code == DTypeCode.UINT8:
        return UInt64(255)
    if code == DTypeCode.UINT16:
        return UInt64(65535)
    if code == DTypeCode.UINT32:
        return UInt64(4294967295)
    if code == DTypeCode.UINT64:
        return UINT64_MAX_MAGNITUDE
    return UInt64(0)


def check_weak_int_fits(
    code: DTypeCode, negative: Bool, magnitude: UInt64
) raises:
    """Apply NumPy 2.5.5's NEP 50 coercion bounds for a Python int.

    ``negative`` + ``magnitude`` represents any Python integer without relying
    on the host's signed 64-bit range (so 2**63 and 2**64-1 are expressible).

    NumPy first classifies the Python int as int64 when it fits, otherwise as
    uint64 when non-negative and <= 2**64-1; anything larger fails with the
    generic "Python int too large to convert to C long" message.  The weak
    scalar is then range-checked against integer/bool array dtypes.  Float and
    complex arrays accept any representable Python int and convert on cast
    (overflowing to inf exactly like NumPy).
    """
    if negative:
        if magnitude > INT64_MIN_MAGNITUDE:
            _raise_int_too_large()
    else:
        if magnitude > UINT64_MAX_MAGNITUDE:
            _raise_int_too_large()

    var unsigned_scalar = (not negative) and magnitude > INT64_MAX_MAGNITUDE

    if is_boolean(code):
        # bool + Python int promotes to int64; only signed-int64 values exist.
        if unsigned_scalar:
            _raise_int_too_large()
        return

    if is_signed(code):
        # A uint64 weak scalar can never fit a signed dtype (all such values
        # are >= 2**63); NumPy reports the generic C-long conversion error.
        if unsigned_scalar:
            _raise_int_too_large()
        if negative:
            if magnitude > _signed_min_magnitude(code):
                _raise_int_out_of_bounds(code, True, magnitude)
        elif magnitude > _signed_max_magnitude(code):
            _raise_int_out_of_bounds(code, False, magnitude)
        return

    if is_unsigned(code):
        if negative:
            _raise_int_out_of_bounds(code, True, magnitude)
        if unsigned_scalar:
            # NumPy 2.5.5 quirk: a weak uint64 scalar (>= 2**63) reaches only
            # uint32/uint64 targets.  uint32 reports dtype bounds, uint64
            # accepts it, but uint8/uint16 fail in the C-long conversion path.
            if code == DTypeCode.UINT32:
                _raise_int_out_of_bounds(code, False, magnitude)
            if code == DTypeCode.UINT64:
                return
            _raise_int_too_large()
        if magnitude > _unsigned_max_magnitude(code):
            _raise_int_out_of_bounds(code, False, magnitude)
        return

    # float16/32/64 and complex64/128: weak int stays weak; casting decides
    # whether the value becomes finite or inf. No OverflowError at this stage.
