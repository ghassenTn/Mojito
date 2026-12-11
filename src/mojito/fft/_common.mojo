"""Shared error, dtype, axis, norm and allocation helpers for ``mojito.fft``.

This module is deliberately free of transform kernels so both the 1-D engine
and the N-D driver can depend on it without import cycles.
"""

from std.collections import List
from std.math import sqrt

from mojito.array import NDArray
from mojito.casting import ORDER_K, layout_strides
from mojito.dtype import CastingRule, DTypeCode, DTypeDesc, can_cast
from mojito.shape import _new_owned


comptime PI = 3.14159265358979323846
comptime TWO_PI = 6.28318530717958647692

# norm tokens
comptime NORM_BACKWARD = 0
comptime NORM_ORTHO = 1
comptime NORM_FORWARD = 2


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def value_error(message: String) -> Error:
    """Build a ``ValueError:``-tagged Mojo error."""
    return Error(String("ValueError: ", message))


def index_error(message: String) -> Error:
    """Build an ``IndexError:``-tagged Mojo error."""
    return Error(String("IndexError: ", message))


def type_error(message: String) -> Error:
    """Build a ``TypeError:``-tagged Mojo error."""
    return Error(String("TypeError: ", message))


def zero_division_error() -> Error:
    """Build NumPy's ``ZeroDivisionError`` used by the frequency helpers."""
    return Error("ZeroDivisionError: division by zero")


def bad_n(n: Int) raises:
    """NumPy's ``n`` validation message."""
    raise value_error(
        String("Invalid number of FFT data points (", n, ") specified.")
    )


def bad_norm(norm: String) raises:
    """NumPy's ``norm`` validation message."""
    raise value_error(
        String(
            "Invalid norm value ",
            norm,
            '; should be "backward", "ortho" or "forward".',
        )
    )


def bad_out_shape() raises:
    raise value_error("output array has wrong shape.")


def bad_axes_length() raises:
    raise value_error("Shape and axes have different lengths.")


def axis_tuple_error() raises:
    """The 1-D transform path indexes ``a.shape[axis]`` directly."""
    raise index_error("tuple index out of range")


# ---------------------------------------------------------------------------
# dtype mapping
# ---------------------------------------------------------------------------


def compute_code(code: DTypeCode) -> DTypeCode:
    """Return the float32/float64 code used for all FFT arithmetic.

    NumPy computes ``result_type(a.real.dtype, 1.0)``; every integer/bool/half
    input widens to float64 except float16/float32/complex64, which use float32.
    """
    if code == DTypeCode.FLOAT16:
        return DTypeCode.FLOAT32
    if code == DTypeCode.FLOAT32 or code == DTypeCode.COMPLEX64:
        return DTypeCode.FLOAT32
    return DTypeCode.FLOAT64


def complex_result_code(code: DTypeCode) -> DTypeCode:
    """Output dtype of forward/inverse complex transforms."""
    if compute_code(code) == DTypeCode.FLOAT32:
        return DTypeCode.COMPLEX64
    return DTypeCode.COMPLEX128


def real_result_code(code: DTypeCode) -> DTypeCode:
    """Output dtype of ``irfft``/``hfft``."""
    if code == DTypeCode.FLOAT16:
        return DTypeCode.FLOAT16
    if compute_code(code) == DTypeCode.FLOAT32:
        return DTypeCode.FLOAT32
    return DTypeCode.FLOAT64


def is_complex_code(code: DTypeCode) -> Bool:
    return code == DTypeCode.COMPLEX64 or code == DTypeCode.COMPLEX128


def is_real_input_code(code: DTypeCode) -> Bool:
    return not is_complex_code(code)


# ---------------------------------------------------------------------------
# norm handling
# ---------------------------------------------------------------------------


def parse_norm(norm: Optional[String]) raises -> Int:
    """Validate a NumPy ``norm=`` spelling and return its token."""
    if not norm:
        return NORM_BACKWARD
    var name = String(norm.value())
    if name == "backward":
        return NORM_BACKWARD
    if name == "ortho":
        return NORM_ORTHO
    if name == "forward":
        return NORM_FORWARD
    bad_norm(name)
    return NORM_BACKWARD


def swap_norm_token(token: Int) -> Int:
    """NumPy's ``_swap_direction`` used by ``hfft``/``ihfft``."""
    if token == NORM_BACKWARD:
        return NORM_FORWARD
    if token == NORM_FORWARD:
        return NORM_BACKWARD
    return NORM_ORTHO


def norm_factor(n: Int, token: Int, inverse: Bool) -> Float64:
    """Multiplicative factor applied after the unnormalized kernel."""
    var effective = token
    if inverse:
        # inverse transforms swap forward/backward
        if token == NORM_BACKWARD:
            effective = NORM_FORWARD
        elif token == NORM_FORWARD:
            effective = NORM_BACKWARD
    if effective == NORM_BACKWARD:
        return 1.0
    if effective == NORM_ORTHO:
        return 1.0 / sqrt(Float64(n))
    return 1.0 / Float64(n)


# ---------------------------------------------------------------------------
# axis helpers
# ---------------------------------------------------------------------------


def normalized_axis(axis: Int, ndim: Int) raises -> Int:
    var result = axis + ndim if axis < 0 else axis
    if result < 0 or result >= ndim:
        raise index_error("tuple index out of range")
    return result


def shape_at(array: NDArray, axis: Int) raises -> Int:
    """``array.shape[axis]`` with NumPy's 1-D-functions error text."""
    return array.shape(normalized_axis(axis, array.ndim()))


def nd_axis(axis: Int, ndim: Int) raises -> Int:
    """Normalize an N-D axis, raising NumPy's ``take``-style message."""
    var result = axis + ndim if axis < 0 else axis
    if result < 0 or result >= ndim:
        raise index_error(
            String(
                "index ",
                axis,
                " is out of bounds for axis 0 with size ",
                ndim,
            )
        )
    return result


def nd_transform_axis(axis: Int, ndim: Int) raises -> Int:
    """Normalize an axis reached by the ``_raw_fftnd`` loop.

    ``_cook_nd_args`` has already resolved ``s=None`` axis lookups through
    ``take``; an axis that is still invalid here fails in NumPy's
    ``normalize_axis_index`` with ``AxisError`` (an ``IndexError`` subclass).
    """
    var result = axis + ndim if axis < 0 else axis
    if result < 0 or result >= ndim:
        raise Error(
            String(
                "AxisError: axis ",
                axis,
                " is out of bounds for array of dimension ",
                ndim,
            )
        )
    return result


# ---------------------------------------------------------------------------
# output allocation
# ---------------------------------------------------------------------------


def allocate_like(
    prototype: NDArray, imm shape: List[Int], dtype: DTypeCode
) raises -> NDArray:
    """Allocate an owning array with ``empty_like(order='K')`` geometry."""
    var desc = DTypeDesc(dtype)
    var proto_shape = List[Int]()
    var proto_strides = List[Int]()
    for axis in range(prototype.ndim()):
        proto_shape.append(prototype.shape(axis))
        proto_strides.append(prototype.stride(axis))
    var strides = layout_strides(
        shape,
        Int(desc.itemsize),
        ORDER_K,
        proto_strides,
        prototype.flags_c(),
        prototype.flags_f(),
    )
    return _new_owned(shape, strides, desc)


def product(imm shape: List[Int]) -> Int:
    var total = 1
    for value in shape:
        total *= value
    return total


def shape_text(imm shape: List[Int]) -> String:
    var text = String("(")
    for i in range(len(shape)):
        if i > 0:
            text += String(", ")
        text += String(shape[i])
    text += String(")")
    return text


# ---------------------------------------------------------------------------
# out= validation
# ---------------------------------------------------------------------------


def rfft_kernel_name(n: Int) -> String:
    """NumPy's pocketfft ufunc name for a real forward transform."""
    return "rfft_n_even" if n % 2 == 0 else "rfft_n_odd"


def validate_out(
    candidate: Optional[NDArray],
    imm shape: List[Int],
    natural: DTypeCode,
    kernel: String,
) raises -> Optional[NDArray]:
    """Apply NumPy's shape, writeability and ``same_kind`` checks."""
    if not candidate:
        return None
    var array = candidate.value()
    if array.ndim() != len(shape):
        bad_out_shape()
    for axis in range(len(shape)):
        if array.shape(axis) != shape[axis]:
            bad_out_shape()
    if not array.flags_writeable():
        raise value_error("output array is read-only")
    if not can_cast(natural, array.dtype().code, CastingRule.SAME_KIND):
        raise Error(
            String(
                "UFuncTypeError: Cannot cast ufunc '",
                kernel,
                "' output from dtype('",
                DTypeDesc(natural).name(),
                "') to dtype('",
                array.dtype().name(),
                "') with casting rule 'same_kind'",
            )
        )
    return array


# ---------------------------------------------------------------------------
# power-of-two helpers
# ---------------------------------------------------------------------------


def is_power_of_two(n: Int) -> Bool:
    return n > 0 and (n & (n - 1)) == 0


def next_power_of_two(n: Int) -> Int:
    var result = 1
    while result < n:
        result <<= 1
    return result


def log2_exact(n: Int) -> Int:
    """``log2`` for a positive power of two."""
    var stages = 0
    var value = n
    while value > 1:
        value >>= 1
        stages += 1
    return stages


# ---------------------------------------------------------------------------
# 5-smooth routing helpers
# ---------------------------------------------------------------------------


def is_5_smooth(n: Int) -> Bool:
    """Return whether ``n`` factors into 2s, 3s and 5s only."""
    if n < 1:
        return False
    var value = n
    while value % 2 == 0:
        value //= 2
    while value % 3 == 0:
        value //= 3
    while value % 5 == 0:
        value //= 5
    return value == 1


def factorize_5_smooth(n: Int) -> List[Int]:
    """Factor a 5-smooth ``n`` into ``5...5, 3...3, 2...2`` (largest first)."""
    var factors = List[Int]()
    var value = n
    for prime in [5, 3, 2]:
        while value % prime == 0:
            factors.append(prime)
            value //= prime
    return factors^
