"""NumPy-compatible array printing (Step 12).

This module ports the parts of NumPy 2.5.5's ``_core/arrayprint.py`` that the
numeric subset needs:

* :class:`PrintOptions` plus ``get_printoptions`` / ``set_printoptions`` (the
  option table persists through process environment variables because Mojo
  1.2 has no mutable module-level globals);
* dtype-aware element formatters (bool, signed/unsigned integers, float16,
  float32, float64, complex64 and complex128);
* NumPy's two-pass floating-point ``FloatingFormat`` sizing algorithm on top
  of correctly rounded libc ``strfromd`` output;
* ``array_str`` / ``array_repr`` with summarisation (``...``), line wrapping,
  dtype/shape suffixes and 0-D scalar text.

The implementation follows ``arrayprint.py`` closely so the fixture suite can
compare against NumPy byte for byte.

Thread-safety caveat (v1.x) & v2.0 roadmap
------------------------------------------

Because Mojo 1.2 has no mutable module-level globals, ``set_printoptions`` and
``reset_printoptions`` persist state via POSIX ``setenv`` / ``unsetenv`` on
``MOJITO_PRINT_*`` environment variables, and ``get_printoptions`` reads via
``getenv``.  Under POSIX / glibc, ``setenv`` and ``unsetenv`` are **MT-Unsafe
(``const:env``)**: mutating the process environment concurrently with any
thread reading the environment (``getenv`` / ``array_str`` / libc locale) is a
data race.  In v1.x (single-threaded execution model), call
``set_printoptions`` / ``reset_printoptions`` only during single-threaded setup
or pass an explicit :class:`PrintOptions` instance directly to
``array_str(arr, options)`` / ``array_repr(arr, options)`` (which performs zero
environment reads and is fully thread-safe).  In **v2.0**, process-environment
mutation will be replaced by an explicit thread-safe ``PrintContext`` /
thread-local configuration object.
"""
from std.collections import List
from std.complex import ComplexSIMD
from std.ffi import external_call
from std.memory import Pointer, bitcast
from std.memory.alloc import unsafe_alloc

from mojito.array import NDArray
from mojito.dtype import (
    DTypeCode,
    DTypeDesc,
    is_boolean,
    is_complex,
    is_float,
    is_integer,
    is_signed,
    is_unsigned,
    name_of,
)
from mojito.scalar import ScalarValue, load_scalar_value


# ---------------------------------------------------------------------------
# Small platform helpers
# ---------------------------------------------------------------------------

comptime F64_MAX = 1.7976931348623157e308
comptime ENV_PREFIX = "MOJITO_PRINT_"
comptime ENV_PRECISION = ENV_PREFIX + "PRECISION"
comptime ENV_THRESHOLD = ENV_PREFIX + "THRESHOLD"
comptime ENV_EDGEITEMS = ENV_PREFIX + "EDGEITEMS"
comptime ENV_LINEWIDTH = ENV_PREFIX + "LINEWIDTH"
comptime ENV_SUPPRESS = ENV_PREFIX + "SUPPRESS"
comptime ENV_NANSTR = ENV_PREFIX + "NANSTR"
comptime ENV_INFSTR = ENV_PREFIX + "INFSTR"
comptime ENV_SIGN = ENV_PREFIX + "SIGN"
comptime ENV_FLOATMODE = ENV_PREFIX + "FLOATMODE"


def _c_string(value: String) -> List[UInt8]:
    """NUL-terminated byte copy of ``value`` for libc calls."""
    var buf = List[UInt8](capacity=value.byte_length() + 1)
    for i in range(value.byte_length()):
        buf.append(value.unsafe_ptr().unsafe_load(i))
    buf.append(0)
    return buf^


def _env_get(name: String) -> Optional[String]:
    """Read an environment variable, or return ``None`` when absent."""
    var nb = _c_string(name)
    var p = external_call["getenv", Pointer[UInt8, ImmUntrackedOrigin]](
        nb.unsafe_ptr()
    )
    if Int(p) == 0:
        return None
    var n = 0
    while p.unsafe_load(n) != 0:
        n += 1
    var value = String(
        unsafe_from_utf8=Span[UInt8](
            unsafe_ptr=Pointer[UInt8, MutUntrackedOrigin](
                unsafe_from_address=Int(p)
            ),
            length=n,
        )
    )
    return value^


def _env_set(name: String, value: String):
    var nb = _c_string(name)
    var vb = _c_string(value)
    _ = external_call["setenv", Int32](nb.unsafe_ptr(), vb.unsafe_ptr(), 1)


def _env_unset(name: String):
    var nb = _c_string(name)
    _ = external_call["unsetenv", Int32](nb.unsafe_ptr())


def _env_int(name: String, default: Int) -> Int:
    var raw = _env_get(name)
    if not raw:
        return default
    try:
        return Int(raw.value())
    except:
        return default


def _env_bool(name: String, default: Bool) -> Bool:
    var raw = _env_get(name)
    if not raw:
        return default
    return raw.value() == "1"


def _env_string(name: String, default: String) -> String:
    var raw = _env_get(name)
    if raw:
        return raw.value()
    return default


# ---------------------------------------------------------------------------
# Print options
# ---------------------------------------------------------------------------


struct PrintOptions(Movable):
    """The subset of ``numpy.get_printoptions()`` used by array printing."""

    var precision: Int
    var threshold: Int
    var edgeitems: Int
    var linewidth: Int
    var suppress: Bool
    var nanstr: String
    var infstr: String
    var sign: String
    var floatmode: String

    def __init__(out self):
        self.precision = 8
        self.threshold = 1000
        self.edgeitems = 3
        self.linewidth = 75
        self.suppress = False
        self.nanstr = "nan"
        self.infstr = "inf"
        self.sign = "-"
        self.floatmode = "maxprec"


def get_printoptions() -> PrintOptions:
    """Return the current NumPy-style print options (reads ``MOJITO_PRINT_*``).

    Note: reads via libc ``getenv``; do not run concurrently with
    :func:`set_printoptions` or :func:`reset_printoptions`.  Pass an explicit
    :class:`PrintOptions` to ``array_str`` / ``array_repr`` for thread-safe
    formatting.
    """
    var opts = PrintOptions()
    opts.precision = _env_int(ENV_PRECISION, opts.precision)
    opts.threshold = _env_int(ENV_THRESHOLD, opts.threshold)
    opts.edgeitems = _env_int(ENV_EDGEITEMS, opts.edgeitems)
    opts.linewidth = _env_int(ENV_LINEWIDTH, opts.linewidth)
    opts.suppress = _env_bool(ENV_SUPPRESS, opts.suppress)
    opts.nanstr = _env_string(ENV_NANSTR, opts.nanstr)
    opts.infstr = _env_string(ENV_INFSTR, opts.infstr)
    opts.sign = _env_string(ENV_SIGN, opts.sign)
    opts.floatmode = _env_string(ENV_FLOATMODE, opts.floatmode)
    return opts^


def reset_printoptions():
    """Restore the NumPy 2.5.5 defaults (clears ``MOJITO_PRINT_*``).

    Warning: calls POSIX ``unsetenv`` (**MT-Unsafe ``const:env``**); invoke
    only from single-threaded code (planned v2.0 ``PrintContext`` replacement).
    """
    _env_unset(ENV_PRECISION)
    _env_unset(ENV_THRESHOLD)
    _env_unset(ENV_EDGEITEMS)
    _env_unset(ENV_LINEWIDTH)
    _env_unset(ENV_SUPPRESS)
    _env_unset(ENV_NANSTR)
    _env_unset(ENV_INFSTR)
    _env_unset(ENV_SIGN)
    _env_unset(ENV_FLOATMODE)


def set_printoptions(
    precision: Optional[Int] = None,
    threshold: Optional[Int] = None,
    edgeitems: Optional[Int] = None,
    linewidth: Optional[Int] = None,
    suppress: Optional[Bool] = None,
    nanstr: Optional[String] = None,
    infstr: Optional[String] = None,
    sign: Optional[String] = None,
    floatmode: Optional[String] = None,
) raises:
    """Update print options; mirrors the validation in NumPy 2.5.5.

    Warning: persists options via POSIX ``setenv`` (**MT-Unsafe
    ``const:env``**); call only during single-threaded setup, or pass an
    explicit :class:`PrintOptions` to ``array_str`` / ``array_repr``.
    """
    if precision:
        if precision.value() < 0:
            raise Error("ValueError: precision must be >= 0")
        _env_set(ENV_PRECISION, String(precision.value()))
    if threshold:
        _env_set(ENV_THRESHOLD, String(threshold.value()))
    if edgeitems:
        if edgeitems.value() < 0:
            raise Error("ValueError: edgeitems must be >= 0")
        _env_set(ENV_EDGEITEMS, String(edgeitems.value()))
    if linewidth:
        if linewidth.value() < 0:
            raise Error("ValueError: linewidth must be >= 0")
        _env_set(ENV_LINEWIDTH, String(linewidth.value()))
    if suppress:
        _env_set(ENV_SUPPRESS, "1" if suppress.value() else "0")
    if nanstr:
        _env_set(ENV_NANSTR, nanstr.value())
    if infstr:
        _env_set(ENV_INFSTR, infstr.value())
    if sign:
        var value = sign.value()
        if value != "-" and value != "+" and value != " ":
            raise Error(
                "ValueError: sign option must be one of ' ', '+', or '-'"
            )
        _env_set(ENV_SIGN, value)
    if floatmode:
        var value = floatmode.value()
        if (
            value != "fixed"
            and value != "unique"
            and value != "maxprec"
            and value != "maxprec_equal"
        ):
            raise Error(
                'ValueError: floatmode option must be one of "fixed",'
                ' "unique", "maxprec", "maxprec_equal"'
            )
        _env_set(ENV_FLOATMODE, value)


# ---------------------------------------------------------------------------
# String helpers
# ---------------------------------------------------------------------------


def _spaces(count: Int) -> String:
    var out = String()
    for _ in range(max(0, count)):
        out += " "
    return out^


def _repeat(text: String, count: Int) -> String:
    var out = String()
    for _ in range(max(0, count)):
        out += text
    return out^


def _substr(value: String, start: Int, end: Int) -> String:
    var n = value.byte_length()
    var lo = max(0, min(start, n))
    var hi = max(lo, min(end, n))
    if hi == lo:
        return String()
    var buf = List[UInt8](capacity=hi - lo)
    for i in range(lo, hi):
        buf.append(value.unsafe_ptr().unsafe_load(i))
    return String(
        unsafe_from_utf8=Span[UInt8](
            unsafe_ptr=buf.unsafe_ptr(), length=len(buf)
        )
    )


def _char_at(value: String, index: Int) -> String:
    return _substr(value, index, index + 1)


def _find_char(value: String, target: UInt8, start: Int = 0) -> Int:
    for i in range(start, value.byte_length()):
        if value.unsafe_ptr().unsafe_load(i) == target:
            return i
    return -1


def _rstrip_len(value: String) -> Int:
    var n = value.byte_length()
    while n > 0:
        var ch = value.unsafe_ptr().unsafe_load(n - 1)
        if ch == 32 or ch == 9 or ch == 10 or ch == 13:
            n -= 1
        else:
            break
    return n


def _rstrip(value: String) -> String:
    return _substr(value, 0, _rstrip_len(value))


def _split_lines(value: String) -> List[String]:
    var result = List[String]()
    var start = 0
    for i in range(value.byte_length()):
        if value.unsafe_ptr().unsafe_load(i) == 10:
            result.append(_substr(value, start, i))
            start = i + 1
    result.append(_substr(value, start, value.byte_length()))
    return result^


def _trim_frac(value: String) -> String:
    """NumPy ``trim='.'``: strip fractional zeros, keep the decimal point."""
    var epos = _find_char(value, 101)  # 'e'
    var mant_end = epos if epos >= 0 else value.byte_length()
    var dot = _find_char(value, 46, 0)  # '.'
    if dot < 0 or dot >= mant_end:
        return value
    var keep = mant_end
    while keep > dot + 1:
        if value.unsafe_ptr().unsafe_load(keep - 1) == 48:  # '0'
            keep -= 1
        else:
            break
    var out = _substr(value, 0, keep)
    if epos >= 0:
        out += _substr(value, epos, value.byte_length())
    return out^


def _ensure_dot(value: String) -> String:
    var epos = _find_char(value, 101)
    var mant_end = epos if epos >= 0 else value.byte_length()
    if _find_char(value, 46, 0) >= 0 and _find_char(value, 46, 0) < mant_end:
        return value
    if epos >= 0:
        return (
            _substr(value, 0, epos)
            + "."
            + _substr(value, epos, value.byte_length())
        )
    return value + "."


def _drop_dot_if_empty(value: String) -> String:
    var epos = _find_char(value, 101)
    var mant_end = epos if epos >= 0 else value.byte_length()
    if mant_end >= 1:
        if value.unsafe_ptr().unsafe_load(mant_end - 1) == 46:  # '.'
            var out = _substr(value, 0, mant_end - 1)
            if epos >= 0:
                out += _substr(value, epos, value.byte_length())
            return out^
    return value


def _int_part(value: String) -> String:
    var epos = _find_char(value, 101)
    var mant_end = epos if epos >= 0 else value.byte_length()
    var dot = _find_char(value, 46, 0)
    var end = dot if dot >= 0 and dot < mant_end else mant_end
    return _substr(value, 0, end)


def _frac_part(value: String) -> String:
    var epos = _find_char(value, 101)
    var mant_end = epos if epos >= 0 else value.byte_length()
    var dot = _find_char(value, 46, 0)
    if dot < 0 or dot >= mant_end:
        return String()
    return _substr(value, dot + 1, mant_end)


def _exp_part(value: String) -> String:
    var epos = _find_char(value, 101)
    if epos < 0:
        return String()
    return _substr(value, epos + 1, value.byte_length())


def _pad_left_zeros(value: String, width: Int) -> String:
    if value.byte_length() >= width:
        return value
    return _repeat("0", width - value.byte_length()) + value


# ---------------------------------------------------------------------------
# Correctly rounded libc formatting and shortest round-trip digits
# ---------------------------------------------------------------------------


def _libc_format(value: Float64, fmt: String) -> String:
    """Format one finite double with a non-variadic ``strfromd`` call."""
    var size = 2048
    var buf = unsafe_alloc[UInt8](size, alignment=8)
    for i in range(size):
        buf.unsafe_store(i, 0)
    var fb = _c_string(fmt)
    var n = external_call["strfromd", Int32](
        buf, UInt(size), fb.unsafe_ptr(), value
    )
    var length = Int(n)
    if length < 0:
        length = 0
    if length >= size:
        length = size - 1
    var out = String(
        unsafe_from_utf8=Span[UInt8](unsafe_ptr=buf, length=length)
    )
    buf.unsafe_free()
    return out^


def _format_e(value: Float64, precision: Int) -> String:
    return _libc_format(value, "%." + String(precision) + "e")


def _format_f(value: Float64, precision: Int) -> String:
    return _libc_format(value, "%." + String(precision) + "f")


def _strtod(value: String) -> Float64:
    var buf = _c_string(value)
    # strtod wants a non-null ``char **endptr`` slot; the value is ignored.
    var slot = unsafe_alloc[UInt8](8, alignment=8)
    var result = external_call["strtod", Float64](buf.unsafe_ptr(), slot)
    slot.unsafe_free()
    return result


def _is_nan(value: Float64) -> Bool:
    return value != value


def _is_inf(value: Float64) -> Bool:
    return value > F64_MAX or value < -F64_MAX


def _signbit(value: Float64) -> Bool:
    return (bitcast[DType.uint64](value) >> 63) != 0


def _same_float_bits(a: Float64, b: Float64, code: DTypeCode) -> Bool:
    if code == DTypeCode.FLOAT16:
        var fa = Scalar[DType.float16](a)
        var fb = Scalar[DType.float16](b)
        return bitcast[DType.uint16](fa) == bitcast[DType.uint16](fb)
    if code == DTypeCode.FLOAT32:
        var fa = Scalar[DType.float32](a)
        var fb = Scalar[DType.float32](b)
        return bitcast[DType.uint32](fa) == bitcast[DType.uint32](fb)
    return bitcast[DType.uint64](a) == bitcast[DType.uint64](b)


def _dtype_ratio(
    code: DTypeCode, max_value: Float64, min_value: Float64
) -> Float64:
    """``max_val / min_val`` evaluated in the element dtype.

    NumPy performs this division on typed scalars, so a float16 ratio can
    round to exactly 1000 and keep positional formatting where a float64
    computation would pick scientific notation.
    """
    if code == DTypeCode.FLOAT16:
        var a = Scalar[DType.float16](max_value)
        var b = Scalar[DType.float16](min_value)
        return Float64(a / b)
    if code == DTypeCode.FLOAT32:
        var a = Scalar[DType.float32](max_value)
        var b = Scalar[DType.float32](min_value)
        return Float64(a / b)
    return max_value / min_value


def _dtype_lt(code: DTypeCode, value: Float64, bound: Float64) -> Bool:
    """``value < bound`` with the Python float first rounded to the dtype."""
    if code == DTypeCode.FLOAT16:
        return Float64(Scalar[DType.float16](value)) < Float64(
            Scalar[DType.float16](bound)
        )
    if code == DTypeCode.FLOAT32:
        return Float64(Scalar[DType.float32](value)) < Float64(
            Scalar[DType.float32](bound)
        )
    return value < bound


def _max_significant(code: DTypeCode) -> Int:
    if code == DTypeCode.FLOAT16:
        return 5
    if code == DTypeCode.FLOAT32:
        return 9
    return 17


def _parse_decimal(value: String) -> Tuple[String, Int]:
    """Split ``d.ddde+XX`` into ``(digits, decimal_point)`` like Dragon4."""
    var epos = _find_char(value, 101)
    var mant = _substr(value, 0, epos)
    var digits = String()
    for i in range(mant.byte_length()):
        if mant.unsafe_ptr().unsafe_load(i) != 46:
            digits += _char_at(mant, i)
    var exponent = 0
    var negative = False
    var start = epos + 1
    if start < value.byte_length():
        if value.unsafe_ptr().unsafe_load(start) == 45:
            negative = True
            start += 1
        elif value.unsafe_ptr().unsafe_load(start) == 43:
            start += 1
    for i in range(start, value.byte_length()):
        exponent = exponent * 10 + Int(value.unsafe_ptr().unsafe_load(i) - 48)
    if negative:
        exponent = -exponent
    return (digits, exponent + 1)


def _shortest(value: Float64, code: DTypeCode) -> Tuple[String, Int]:
    """Shortest correctly rounded decimal digits that round-trip."""
    var limit = _max_significant(code)
    for p in range(1, limit + 1):
        var text = _format_e(value, p - 1)
        var parsed = _strtod(text)
        if _same_float_bits(parsed, value, code):
            return _parse_decimal(text)
    return _parse_decimal(_format_e(value, limit - 1))


def _sci_from_digits(digits: String, decimal_point: Int) -> String:
    var exponent = decimal_point - 1
    var sign = "+"
    if exponent < 0:
        sign = "-"
        exponent = -exponent
    var exp_digits = String(exponent)
    while exp_digits.byte_length() < 2:
        exp_digits = "0" + exp_digits
    var frac = _substr(digits, 1, digits.byte_length())
    if frac.byte_length() == 0:
        return _char_at(digits, 0) + ".e" + sign + exp_digits
    return _char_at(digits, 0) + "." + frac + "e" + sign + exp_digits


def _pos_from_digits(digits: String, decimal_point: Int) -> String:
    if decimal_point <= 0:
        return "0." + _repeat("0", -decimal_point) + digits
    if decimal_point >= digits.byte_length():
        return digits + _repeat("0", decimal_point - digits.byte_length()) + "."
    return (
        _substr(digits, 0, decimal_point)
        + "."
        + _substr(digits, decimal_point, digits.byte_length())
    )


# ---------------------------------------------------------------------------
# Floating-point formatter (port of NumPy's FloatingFormat)
# ---------------------------------------------------------------------------


struct FloatFormatter(Movable):
    var code: DTypeCode
    var floatmode: String
    var suppress: Bool
    var sign: String
    var nanstr: String
    var infstr: String
    var exp_format: Bool
    var precision: Int
    var pad_left: Int
    var pad_right: Int
    var exp_size: Int
    var trim_dot: Bool
    var unique: Bool

    def __init__(out self):
        self.code = DTypeCode.FLOAT64
        self.floatmode = "maxprec"
        self.suppress = False
        self.sign = "-"
        self.nanstr = "nan"
        self.infstr = "inf"
        self.exp_format = False
        self.precision = 8
        self.pad_left = 0
        self.pad_right = 0
        self.exp_size = -1
        self.trim_dot = True
        self.unique = True

    def __init__(
        out self,
        values: List[Float64],
        code: DTypeCode,
        precision_in: Int,
        floatmode_in: String,
        suppress_in: Bool,
        sign_in: String,
        nanstr_in: String,
        infstr_in: String,
    ):
        self.code = code
        self.floatmode = floatmode_in
        self.suppress = suppress_in
        self.sign = sign_in
        self.nanstr = nanstr_in
        self.infstr = infstr_in
        self.exp_format = False
        self.precision = -1 if floatmode_in == "unique" else precision_in
        self.pad_left = 0
        self.pad_right = 0
        self.exp_size = -1
        self.trim_dot = True
        self.unique = True

        var have_nonzero = False
        var max_val = 0.0
        var min_val = 0.0
        var any_negative = False
        var any_neginf = False
        var finite_count = 0
        for v in values:
            if _is_nan(v) or _is_inf(v):
                if _is_inf(v) and v < 0.0:
                    any_neginf = True
                continue
            finite_count += 1
            if _signbit(v):
                any_negative = True
            var av = abs(v)
            if av != 0.0:
                if not have_nonzero:
                    max_val = av
                    min_val = av
                    have_nonzero = True
                else:
                    if av > max_val:
                        max_val = av
                    if av < min_val:
                        min_val = av

        if have_nonzero:
            var cutoff = 1e8
            if code == DTypeCode.FLOAT16:
                cutoff = 1e3
            elif code == DTypeCode.FLOAT32:
                cutoff = 1e6
            if max_val >= cutoff:
                self.exp_format = True
            elif not self.suppress:
                if (
                    _dtype_lt(code, min_val, 0.0001)
                    or _dtype_ratio(code, max_val, min_val) > 1000.0
                ):
                    self.exp_format = True

        if finite_count == 0:
            self.pad_left = 0
            self.pad_right = 0
            self.exp_size = -1
            self.trim_dot = True
            self.unique = True
            return

        var strings = List[String]()
        for v in values:
            if _is_nan(v) or _is_inf(v):
                continue
            var av = abs(v)
            var text: String
            if self.exp_format:
                if self.floatmode == "fixed":
                    text = _format_e(av, self.precision)
                elif self.precision < 0:
                    var digits, decimal_point = _shortest(av, code)
                    text = _sci_from_digits(digits, decimal_point)
                else:
                    var digits, decimal_point = _shortest(av, code)
                    if digits.byte_length() - 1 > self.precision:
                        text = _format_e(av, self.precision)
                    else:
                        text = _sci_from_digits(digits, decimal_point)
                    text = _trim_frac(text)
                text = _ensure_dot(text)
            else:
                if self.floatmode == "fixed":
                    text = _ensure_dot(_format_f(av, self.precision))
                elif self.precision < 0:
                    var digits, decimal_point = _shortest(av, code)
                    text = _pos_from_digits(digits, decimal_point)
                else:
                    var digits, decimal_point = _shortest(av, code)
                    if (
                        max(0, digits.byte_length() - decimal_point)
                        > self.precision
                    ):
                        text = _ensure_dot(_format_f(av, self.precision))
                    else:
                        text = _pos_from_digits(digits, decimal_point)
                    text = _trim_frac(text)
            if _signbit(v):
                text = "-" + text
            elif self.sign == "+":
                text = "+" + text
            strings.append(text^)

        var max_int = 0
        var max_frac = 0
        var max_exp = 0
        for text in strings:
            var ip = _int_part(text)
            if ip.byte_length() > max_int:
                max_int = ip.byte_length()
            var fp = _frac_part(text)
            if fp.byte_length() > max_frac:
                max_frac = fp.byte_length()
            if self.exp_format:
                var ep = _exp_part(text)
                if ep.byte_length() > max_exp:
                    max_exp = ep.byte_length()

        if self.exp_format:
            self.exp_size = max(0, max_exp - 1)
            self.precision = max_frac
            self.trim_dot = False
            self.unique = self.floatmode != "fixed"
            self.pad_left = max_int
            self.pad_right = self.exp_size + 2 + self.precision
        else:
            self.exp_size = -1
            self.pad_left = max_int
            self.pad_right = max_frac
            self.unique = self.floatmode != "fixed"
            if self.floatmode == "fixed" or self.floatmode == "maxprec_equal":
                self.precision = self.pad_right
                self.trim_dot = False
            else:
                self.trim_dot = True

        if self.sign == " " and not any_negative:
            self.pad_left += 1

        if finite_count != len(values):
            var neginf = self.sign != "-" or any_neginf
            var offset = self.pad_right + 1
            var nan_needed = self.nanstr.byte_length() - offset
            var inf_needed = (
                self.infstr.byte_length() + (1 if neginf else 0) - offset
            )
            self.pad_left = max(self.pad_left, nan_needed, inf_needed)

    def format(self, value: Float64) -> String:
        if _is_nan(value):
            var ret = self.nanstr
            if self.sign == "+":
                ret = "+" + ret
            return (
                _spaces(self.pad_left + self.pad_right + 1 - ret.byte_length())
                + ret
            )
        if _is_inf(value):
            var ret = self.infstr
            if value < 0.0:
                ret = "-" + ret
            elif self.sign == "+":
                ret = "+" + ret
            return (
                _spaces(self.pad_left + self.pad_right + 1 - ret.byte_length())
                + ret
            )

        var av = abs(value)
        var negative = _signbit(value)
        if self.exp_format:
            var text: String
            if self.floatmode == "fixed":
                text = _format_e(av, self.precision)
            elif self.unique and self.precision < 0:
                var digits, decimal_point = _shortest(av, self.code)
                text = _sci_from_digits(digits, decimal_point)
            elif self.unique and self.trim_dot:
                var digits, decimal_point = _shortest(av, self.code)
                if digits.byte_length() - 1 > self.precision:
                    text = _format_e(av, self.precision)
                else:
                    text = _sci_from_digits(digits, decimal_point)
                text = _trim_frac(text)
                text = _ensure_dot(text)
            else:
                text = _ensure_dot(_format_e(av, self.precision))
            var epos = _find_char(text, 101)
            var mantissa = _substr(text, 0, epos)
            var exponent = _exp_part(text)
            var exp_sign = "+"
            var exp_digits = exponent
            if exponent.byte_length() > 0:
                if exponent.unsafe_ptr().unsafe_load(0) == 45:
                    exp_sign = "-"
                    exp_digits = _substr(exponent, 1, exponent.byte_length())
                elif exponent.unsafe_ptr().unsafe_load(0) == 43:
                    exp_digits = _substr(exponent, 1, exponent.byte_length())
            exp_digits = _pad_left_zeros(exp_digits, max(2, self.exp_size))
            var prefix = "-" if negative else ("+" if self.sign == "+" else "")
            var body = prefix + mantissa
            var int_body = prefix + _int_part(mantissa)
            var pad = self.pad_left - int_body.byte_length()
            return _spaces(pad) + body + "e" + exp_sign + exp_digits

        var text: String
        if self.floatmode == "fixed":
            text = _ensure_dot(_format_f(av, self.precision))
        elif self.unique and self.precision < 0:
            var digits, decimal_point = _shortest(av, self.code)
            text = _pos_from_digits(digits, decimal_point)
        elif self.unique and self.trim_dot:
            var digits, decimal_point = _shortest(av, self.code)
            if max(0, digits.byte_length() - decimal_point) > self.precision:
                text = _ensure_dot(_format_f(av, self.precision))
            else:
                text = _pos_from_digits(digits, decimal_point)
        else:
            text = _ensure_dot(_format_f(av, self.precision))
        if self.trim_dot:
            text = _trim_frac(text)
            text = _ensure_dot(text)
        var prefix = "-" if negative else ("+" if self.sign == "+" else "")
        var body = prefix + text
        var int_body = prefix + _int_part(text)
        var frac_body = _frac_part(text)
        var left = self.pad_left - int_body.byte_length()
        var right = self.pad_right - frac_body.byte_length()
        return _spaces(left) + body + _spaces(right)


# ---------------------------------------------------------------------------
# Scalar text (NumPy scalar ``str`` rules)
# ---------------------------------------------------------------------------


def _scalar_max_positional(code: DTypeCode) -> Float64:
    if code == DTypeCode.FLOAT16:
        return 1e3
    if code == DTypeCode.FLOAT32:
        return 1e6
    return 1e16


def _scalar_complex_component(value: Float64, code: DTypeCode) -> String:
    if _is_nan(value):
        return "nan"
    if _is_inf(value):
        return "-inf" if value < 0.0 else "inf"
    var av = abs(value)
    var maxpos = _scalar_max_positional(code)
    var text: String
    if av == 0.0 or (av >= 0.0001 and av < maxpos):
        var digits, decimal_point = _shortest(av, code)
        text = _drop_dot_if_empty(
            _trim_frac(_pos_from_digits(digits, decimal_point))
        )
    else:
        var digits, decimal_point = _shortest(av, code)
        text = _drop_dot_if_empty(
            _trim_frac(_sci_from_digits(digits, decimal_point))
        )
    return ("-" if _signbit(value) else "") + text


def _scalar_float_str(value: Float64, code: DTypeCode) -> String:
    if _is_nan(value):
        return "nan"
    if _is_inf(value):
        return "-inf" if value < 0.0 else "inf"
    var av = abs(value)
    var maxpos = _scalar_max_positional(code)
    var text: String
    if av == 0.0 or (av >= 0.0001 and av < maxpos):
        var digits, decimal_point = _shortest(av, code)
        text = _trim_frac(_pos_from_digits(digits, decimal_point))
        if text.unsafe_ptr().unsafe_load(text.byte_length() - 1) == 46:
            text += "0"
    else:
        var digits, decimal_point = _shortest(av, code)
        text = _drop_dot_if_empty(
            _trim_frac(_sci_from_digits(digits, decimal_point))
        )
    return ("-" if _signbit(value) else "") + text


def _scalar_complex_str(
    value: ComplexSIMD[DType.float64, 1], code: DTypeCode
) -> String:
    var component = DTypeCode.FLOAT64
    if code == DTypeCode.COMPLEX64:
        component = DTypeCode.FLOAT32
    var re = value.re
    var im = value.im
    if re == 0.0 and not _signbit(re):
        return _scalar_complex_component(im, component) + "j"
    # NaN imaginary parts always print with '+' even when the NaN sign bit is
    # set (matching NumPy's scalar complex formatter).
    var sign = "-" if (_signbit(im) and not _is_nan(im)) else "+"
    return (
        "("
        + _scalar_complex_component(re, component)
        + sign
        + _scalar_complex_component(abs(im), component)
        + "j)"
    )


def _scalar_str(value: ScalarValue, dtype: DTypeDesc) -> String:
    if is_boolean(dtype.code):
        return "True" if value._bool else "False"
    if is_signed(dtype.code):
        return String(value._int)
    if is_unsigned(dtype.code):
        return String(value._uint)
    if is_float(dtype.code):
        return _scalar_float_str(value._float, dtype.code)
    return _scalar_complex_str(value._complex, dtype.code)


# ---------------------------------------------------------------------------
# Element access, formatter dispatch and array layout
# ---------------------------------------------------------------------------


def _element_at(array: NDArray, indices: List[Int]) -> ScalarValue:
    var offset = array._offset
    for axis in range(array.ndim()):
        offset += indices[axis] * array.stride(axis)
    return load_scalar_value(array._buffer[].ptr, offset, array.dtype())


def _collect_visible(
    array: NDArray,
    axis: Int,
    mut indices: List[Int],
    edgeitems: Int,
    summarized: Bool,
    mut out: List[ScalarValue],
):
    if axis == array.ndim():
        out.append(_element_at(array, indices))
        return
    var n = array.shape(axis)
    if summarized and n > 2 * edgeitems:
        for i in range(edgeitems):
            indices.append(i)
            _collect_visible(
                array, axis + 1, indices, edgeitems, summarized, out
            )
            _ = indices.pop()
        for i in range(n - edgeitems, n):
            indices.append(i)
            _collect_visible(
                array, axis + 1, indices, edgeitems, summarized, out
            )
            _ = indices.pop()
    else:
        for i in range(n):
            indices.append(i)
            _collect_visible(
                array, axis + 1, indices, edgeitems, summarized, out
            )
            _ = indices.pop()


struct ValueFormatter(Movable):
    var kind: UInt8  # 0 bool, 1 integer, 2 float, 3 complex
    var dtype: DTypeDesc
    var is_0d: Bool
    var sign: String
    var int_width: Int
    var int_any_negative: Bool
    var int_unsigned: Bool
    var float_format: FloatFormatter
    var complex_real: FloatFormatter
    var complex_imag: FloatFormatter

    def __init__(out self):
        self.kind = 0
        self.dtype = DTypeDesc(DTypeCode.BOOL)
        self.is_0d = False
        self.sign = "-"
        self.int_width = 0
        self.int_any_negative = False
        self.int_unsigned = False
        self.float_format = FloatFormatter()
        self.complex_real = FloatFormatter()
        self.complex_imag = FloatFormatter()

    def __init__(
        out self, array: NDArray, options: PrintOptions, summarized: Bool
    ):
        self.kind = 0
        self.dtype = array.dtype()
        self.is_0d = array.ndim() == 0
        self.sign = options.sign
        self.int_width = 0
        self.int_any_negative = False
        self.int_unsigned = False
        self.float_format = FloatFormatter()
        self.complex_real = FloatFormatter()
        self.complex_imag = FloatFormatter()

        var values = List[ScalarValue]()
        var indices = List[Int]()
        _collect_visible(
            array,
            0,
            indices,
            options.edgeitems,
            summarized,
            values,
        )

        var code = array.dtype().code
        if is_boolean(code):
            self.kind = 0
        elif is_integer(code):
            self.kind = 1
            self.int_unsigned = is_unsigned(code)
            self._init_integers(values)
        elif is_float(code):
            self.kind = 2
            var floats = List[Float64]()
            for value in values:
                floats.append(value._float)
            self.float_format = FloatFormatter(
                floats,
                code,
                options.precision,
                options.floatmode,
                options.suppress,
                options.sign,
                options.nanstr,
                options.infstr,
            )
        else:
            self.kind = 3
            var real = List[Float64]()
            var imag = List[Float64]()
            for value in values:
                real.append(value._complex.re)
                imag.append(value._complex.im)
            var component = DTypeCode.FLOAT64
            if code == DTypeCode.COMPLEX64:
                component = DTypeCode.FLOAT32
            self.complex_real = FloatFormatter(
                real,
                component,
                options.precision,
                options.floatmode,
                options.suppress,
                options.sign,
                options.nanstr,
                options.infstr,
            )
            self.complex_imag = FloatFormatter(
                imag,
                component,
                options.precision,
                options.floatmode,
                options.suppress,
                "+",
                options.nanstr,
                options.infstr,
            )

    def _init_integers(mut self, values: List[ScalarValue]):
        if len(values) == 0:
            self.int_width = 0
            return
        var sgn = self.sign
        var any_negative = False
        var width: Int
        if self.int_unsigned:
            var maxv = values[0]._uint
            var minv = values[0]._uint
            for value in values:
                if value._uint > maxv:
                    maxv = value._uint
                if value._uint < minv:
                    minv = value._uint
            width = String(maxv).byte_length()
            var min_width = String(minv).byte_length()
            if sgn == " " and any_negative:
                sgn = "-"
            if sgn == "+" or sgn == " ":
                width += 1
            if min_width > width:
                width = min_width
        else:
            var maxv = values[0]._int
            var minv = values[0]._int
            for value in values:
                if value._int > maxv:
                    maxv = value._int
                if value._int < minv:
                    minv = value._int
            if minv < 0:
                any_negative = True
            width = String(maxv).byte_length()
            var min_width = String(minv).byte_length()
            if sgn == " " and any_negative:
                sgn = "-"
            if maxv >= 0 and (sgn == "+" or sgn == " "):
                width += 1
            if min_width > width:
                width = min_width
        self.sign = sgn
        self.int_any_negative = any_negative
        self.int_width = width

    def format(self, value: ScalarValue) -> String:
        if self.kind == 0:
            if self.is_0d:
                return "True" if value._bool else "False"
            return " True" if value._bool else "False"
        if self.kind == 1:
            var text: String
            var is_negative = False
            if self.int_unsigned:
                text = String(value._uint)
            else:
                text = String(value._int)
                is_negative = value._int < 0
            if not is_negative:
                if self.sign == "+":
                    text = "+" + text
                elif self.sign == " ":
                    text = " " + text
            return _spaces(self.int_width - text.byte_length()) + text
        if self.kind == 2:
            return self.float_format.format(value._float)
        var real = self.complex_real.format(value._complex.re)
        var imag = self.complex_imag.format(value._complex.im)
        var keep = _rstrip_len(imag)
        return (
            real
            + _substr(imag, 0, keep)
            + "j"
            + _substr(imag, keep, imag.byte_length())
        )


def _extend_line(
    mut s: String,
    mut line: String,
    word: String,
    line_width: Int,
    next_line_prefix: String,
):
    var needs_wrap = line.byte_length() + word.byte_length() > line_width
    if line.byte_length() <= next_line_prefix.byte_length():
        needs_wrap = False
    if needs_wrap:
        s += _rstrip(line) + "\n"
        line = next_line_prefix
    line += word


def _extend_line_pretty(
    mut s: String,
    mut line: String,
    word: String,
    line_width: Int,
    next_line_prefix: String,
):
    var words = _split_lines(word)
    if len(words) == 1:
        _extend_line(s, line, word, line_width, next_line_prefix)
        return
    var max_word_length = 0
    for part in words:
        if part.byte_length() > max_word_length:
            max_word_length = part.byte_length()
    var indent: String
    if (
        line.byte_length() + max_word_length > line_width
        and line.byte_length() > next_line_prefix.byte_length()
    ):
        s += _rstrip(line) + "\n"
        line = next_line_prefix + words[0]
        indent = next_line_prefix
    else:
        indent = _spaces(line.byte_length())
        line += words[0]
    for i in range(1, len(words)):
        s += _rstrip(line) + "\n"
        line = indent + words[i]
    line += _spaces(max_word_length - words[len(words) - 1].byte_length())


def _format_array_rec(
    array: NDArray,
    formatter: ValueFormatter,
    mut indices: List[Int],
    hanging_indent: String,
    curr_width: Int,
    line_width: Int,
    separator: String,
    edge_items: Int,
    summarized: Bool,
) -> String:
    var axis = len(indices)
    var axes_left = array.ndim() - axis
    if axes_left == 0:
        return formatter.format(_element_at(array, indices))
    var next_hanging_indent = hanging_indent + " "
    var next_width = curr_width - 1
    var a_len = array.shape(axis)
    var show_summary = summarized and 2 * edge_items < a_len
    var leading_items = edge_items if show_summary else 0
    var trailing_items = edge_items if show_summary else a_len
    var s = String()
    if axes_left == 1:
        var sep_len = _rstrip(separator).byte_length()
        var elem_width = curr_width - max(sep_len, 1)
        var line = hanging_indent
        for i in range(leading_items):
            indices.append(i)
            var word = _format_array_rec(
                array,
                formatter,
                indices,
                next_hanging_indent,
                next_width,
                line_width,
                separator,
                edge_items,
                summarized,
            )
            _ = indices.pop()
            _extend_line_pretty(s, line, word, elem_width, hanging_indent)
            line += separator
        if show_summary:
            _extend_line(s, line, "...", elem_width, hanging_indent)
            line += separator
        var i = trailing_items
        while i > 1:
            indices.append(a_len - i)
            var word = _format_array_rec(
                array,
                formatter,
                indices,
                next_hanging_indent,
                next_width,
                line_width,
                separator,
                edge_items,
                summarized,
            )
            _ = indices.pop()
            _extend_line_pretty(s, line, word, elem_width, hanging_indent)
            line += separator
            i -= 1
        indices.append(a_len - 1)
        var last_word = _format_array_rec(
            array,
            formatter,
            indices,
            next_hanging_indent,
            next_width,
            line_width,
            separator,
            edge_items,
            summarized,
        )
        _ = indices.pop()
        _extend_line_pretty(s, line, last_word, elem_width, hanging_indent)
        s += line
    else:
        var line_sep = _rstrip(separator) + _repeat("\n", axes_left - 1)
        for i in range(leading_items):
            indices.append(i)
            var nested = _format_array_rec(
                array,
                formatter,
                indices,
                next_hanging_indent,
                next_width,
                line_width,
                separator,
                edge_items,
                summarized,
            )
            _ = indices.pop()
            s += hanging_indent + nested + line_sep
        if show_summary:
            s += hanging_indent + "..." + line_sep
        var i = trailing_items
        while i > 1:
            indices.append(a_len - i)
            var nested = _format_array_rec(
                array,
                formatter,
                indices,
                next_hanging_indent,
                next_width,
                line_width,
                separator,
                edge_items,
                summarized,
            )
            _ = indices.pop()
            s += hanging_indent + nested + line_sep
            i -= 1
        indices.append(a_len - 1)
        var nested = _format_array_rec(
            array,
            formatter,
            indices,
            next_hanging_indent,
            next_width,
            line_width,
            separator,
            edge_items,
            summarized,
        )
        _ = indices.pop()
        s += hanging_indent + nested
    return "[" + _substr(s, hanging_indent.byte_length(), s.byte_length()) + "]"


def _array2string(
    array: NDArray,
    options: PrintOptions,
    separator: String,
    prefix: String,
) -> String:
    if array.size() == 0:
        return "[]"
    var summarized = array.size() > options.threshold
    var formatter = ValueFormatter(array, options, summarized)
    var next_line_prefix = " " + _spaces(prefix.byte_length())
    if array.ndim() == 0:
        var indices = List[Int]()
        return formatter.format(_element_at(array, indices))
    var indices = List[Int]()
    return _format_array_rec(
        array,
        formatter,
        indices,
        next_line_prefix,
        options.linewidth,
        options.linewidth,
        separator,
        options.edgeitems,
        summarized,
    )


def _shape_tuple(array: NDArray) -> String:
    if array.ndim() == 0:
        return "()"
    var out = "("
    for axis in range(array.ndim()):
        if axis > 0:
            out += ", "
        out += String(array.shape(axis))
        if array.ndim() == 1:
            out += ","
    out += ")"
    return out^


def _dtype_is_implied(code: DTypeCode) -> Bool:
    return (
        code == DTypeCode.INT64
        or code == DTypeCode.FLOAT64
        or code == DTypeCode.COMPLEX128
        or code == DTypeCode.BOOL
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def array_str(array: NDArray) -> String:
    """NumPy ``str(ndarray)`` text."""
    return array_str(array, get_printoptions())


def array_str(array: NDArray, options: PrintOptions) -> String:
    """NumPy ``array_str`` with explicit options."""
    if array.ndim() == 0:
        var indices = List[Int]()
        var value = _element_at(array, indices)
        return _scalar_str(value, array.dtype())
    return _array2string(array, options, " ", "")


def array_repr(array: NDArray) -> String:
    """NumPy ``repr(ndarray)`` text."""
    return array_repr(array, get_printoptions())


def array_repr(array: NDArray, options: PrintOptions) -> String:
    """NumPy ``array_repr`` with explicit options."""
    var prefix = "array("
    var body = _array2string(array, options, ", ", prefix)
    var extras = List[String]()
    var empty = array.size() == 0
    var summarized = array.size() > options.threshold
    var empty_non_1d = empty and not (array.ndim() == 1 and array.shape(0) == 0)
    if summarized or empty_non_1d:
        extras.append("shape=" + _shape_tuple(array))
    if not _dtype_is_implied(array.dtype().code) or empty:
        extras.append("dtype=" + name_of(array.dtype().code))
    if len(extras) == 0:
        return prefix + body + ")"
    var arr_str = prefix + body + ","
    var extra_str = String()
    for i in range(len(extras)):
        if i > 0:
            extra_str += ", "
        extra_str += extras[i]
    extra_str += ")"
    var last_newline = -1
    for i in range(arr_str.byte_length()):
        if arr_str.unsafe_ptr().unsafe_load(i) == 10:
            last_newline = i
    var last_line_len = arr_str.byte_length() - (last_newline + 1)
    var spacer = " "
    if last_line_len + extra_str.byte_length() + 1 > options.linewidth:
        spacer = "\n" + _spaces(prefix.byte_length())
    return arr_str + spacer + extra_str
