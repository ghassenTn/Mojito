"""Shared error, validation, layout, broadcast, and libm helpers for ``mojito.random``.

This module has no dependency on bit generators or distributions so every
internal module in ``mojito.random`` can import it without cycles.
"""

from std.collections import List
from std.ffi import external_call

from mojito import MAXDIMS
from mojito.array import NDArray
from mojito.casting import ORDER_K, layout_strides
from mojito.dtype import CastingRule, DTypeCode, DTypeDesc, can_cast
from mojito.indexing import normalize_axis
from mojito.iteration import (
    array_shape,
    shape_text,
    try_broadcast_shapes,
)
from mojito.shape import _new_owned


comptime POISSON_LAM_MAX: Float64 = 9223372006484771072.0
"""Upper bound on ``poisson(lam)`` matching NumPy 2.5.5 ``POISSON_LAM_MAX``."""

comptime PROB_SUM_TOL: Float64 = 1.4901161193847656e-8
"""Probability sum tolerance ``sqrt(finfo(float64).eps)`` for ``choice(p=...)``."""


# ---------------------------------------------------------------------------
# Tagged NumPy-compatible error constructors
# ---------------------------------------------------------------------------


def value_error(message: String) -> Error:
    """Build a ``ValueError:``-tagged Mojo error."""
    return Error(String("ValueError: ", message))


def type_error(message: String) -> Error:
    """Build a ``TypeError:``-tagged Mojo error."""
    return Error(String("TypeError: ", message))


def index_error(message: String) -> Error:
    """Build an ``IndexError:``-tagged Mojo error."""
    return Error(String("IndexError: ", message))


def overflow_error(message: String) -> Error:
    """Build an ``OverflowError:``-tagged Mojo error."""
    return Error(String("OverflowError: ", message))


def axis_error(axis: Int, ndim: Int) -> Error:
    """Build an ``AxisError:``-tagged Mojo error."""
    return Error(
        String(
            "AxisError: axis ",
            axis,
            " is out of bounds for array of dimension ",
            ndim,
        )
    )


def unsupported_dtype_error(dtype: DTypeDesc, func_name: String) -> Error:
    """Build NumPy's ``Unsupported dtype dtype('<name>') for <func>`` error."""
    return type_error(
        String("Unsupported dtype dtype('", dtype.name(), "') for ", func_name)
    )


# ---------------------------------------------------------------------------
# Scalar libm bindings (consistent with Step 08 / Step 17 parity contract)
# ---------------------------------------------------------------------------


def libm_log(x: Float64) -> Float64:
    """Call glibc ``log`` (float64) for exact parity with NumPy distributions.
    """
    return external_call["log", Float64](x)


def libm_logf(x: Float32) -> Float32:
    """Call glibc ``logf`` (float32) for exact parity with NumPy distributions.
    """
    return external_call["logf", Float32](x)


def libm_log1p(x: Float64) -> Float64:
    """Call glibc ``log1p`` (float64)."""
    return external_call["log1p", Float64](x)


def libm_exp(x: Float64) -> Float64:
    """Call glibc ``exp`` (float64) for exact parity with NumPy distributions.
    """
    return external_call["exp", Float64](x)


def libm_expf(x: Float32) -> Float32:
    """Call glibc ``expf`` (float32)."""
    return external_call["expf", Float32](x)


def libm_pow(base: Float64, exponent: Float64) -> Float64:
    """Call glibc ``pow`` (float64)."""
    return external_call["pow", Float64](base, exponent)


def libm_powf(base: Float32, exponent: Float32) -> Float32:
    """Call glibc ``powf`` (float32)."""
    return external_call["powf", Float32](base, exponent)


def libm_sqrt(x: Float64) -> Float64:
    """Call glibc ``sqrt`` (float64)."""
    return external_call["sqrt", Float64](x)


def libm_sqrtf(x: Float32) -> Float32:
    """Call glibc ``sqrtf`` (float32)."""
    return external_call["sqrtf", Float32](x)


def libm_lgamma(x: Float64) -> Float64:
    """Call glibc ``lgamma`` (float64)."""
    return external_call["lgamma", Float64](x)


# ---------------------------------------------------------------------------
# Shape, size, and layout helpers
# ---------------------------------------------------------------------------


def validate_shape(imm shape: List[Int]) raises -> Int:
    """Validate non-negative dimensions and rank, returning total element count.
    """
    if len(shape) > MAXDIMS:
        raise value_error(
            String(
                "maximum supported dimension for an ndarray is ",
                MAXDIMS,
                ", found ",
                len(shape),
            )
        )
    var total = 1
    for i in range(len(shape)):
        var d = shape[i]
        if d < 0:
            raise value_error("negative dimensions are not allowed")
        total *= d
    return total


def shapes_equal(imm a: List[Int], imm b: List[Int]) -> Bool:
    """Return True when two shapes have identical rank and extents."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def allocate_k_order(
    prototype: NDArray, imm shape: List[Int], dtype: DTypeDesc
) raises -> NDArray:
    """Allocate an owning array preserving ``prototype``'s K-order stride layout.
    """
    var proto_strides = List[Int]()
    for ax in range(prototype.ndim()):
        proto_strides.append(prototype.stride(ax))
    var strides = layout_strides(
        shape,
        Int(dtype.itemsize),
        ORDER_K,
        proto_strides,
        prototype.flags_c(),
        prototype.flags_f(),
    )
    return _new_owned(shape, strides, dtype)


def buffers_share(a: NDArray, b: NDArray) -> Bool:
    """Return True when ``a`` and ``b`` point into the same underlying ``Buffer``.
    """
    return Int(a._buffer[].ptr) == Int(b._buffer[].ptr)


def same_layout_exact(a: NDArray, b: NDArray) -> Bool:
    """Return True when ``a`` and ``b`` alias the exact same buffer, offset, strides, and dtype.
    """
    if not buffers_share(a, b):
        return False
    if a.offset() != b.offset():
        return False
    if a.dtype().code != b.dtype().code:
        return False
    if a.ndim() != b.ndim():
        return False
    for ax in range(a.ndim()):
        if a.shape(ax) != b.shape(ax) or a.stride(ax) != b.stride(ax):
            return False
    return True


# ---------------------------------------------------------------------------
# out= validation contracts (NumPy 2.5.5)
# ---------------------------------------------------------------------------


def validate_fill_out(
    out_opt: Optional[NDArray],
    size: Optional[List[Int]],
    dtype: DTypeDesc,
    c_only: Bool,
) raises -> Optional[NDArray]:
    """Validate ``out=`` for ``random``, ``standard_normal``, ``standard_exponential``, and ``standard_gamma``.

    Checks exact dtype match, contiguity (C-or-F for ``c_only=False``, C-only
    for ``standard_gamma``), writeability, alignment, and ``size == out.shape``.
    """
    if not out_opt:
        return None
    var target = out_opt.value()
    if target.dtype().code != dtype.code:
        raise type_error(
            String(
                "Supplied output array has the wrong type. Expected ",
                dtype.name(),
                ", got ",
                target.dtype().name(),
            )
        )
    var contig_ok = target.flags_c() if c_only else (
        target.flags_c() or target.flags_f()
    )
    if (
        not contig_ok
        or not target.flags_writeable()
        or not target.flags_aligned()
    ):
        if c_only:
            raise value_error(
                "Supplied output array must be C-contiguous, writable,"
                " aligned, and in machine byte-order."
            )
        raise value_error(
            "Supplied output array must be contiguous, writable, aligned,"
            " and in machine byte-order."
        )
    if size:
        var req = size.value().copy()
        _ = validate_shape(req)
        var out_shape = array_shape(target)
        if not shapes_equal(req, out_shape):
            raise value_error("size must match out.shape when used together")
    return target


def validate_permuted_out(x: NDArray, out_opt: Optional[NDArray]) raises:
    """Validate ``out=`` for ``Generator.permuted``."""
    if not out_opt:
        return
    var target = out_opt.value()
    var x_shape = array_shape(x)
    var o_shape = array_shape(target)
    if not shapes_equal(x_shape, o_shape):
        raise value_error("out must have the same shape as x")
    if not target.flags_writeable():
        raise value_error("out is read-only")
    if not can_cast(x.dtype().code, target.dtype().code, CastingRule.SAFE):
        raise type_error(
            String(
                "Cannot cast array data from dtype('",
                x.dtype().name(),
                "') to dtype('",
                target.dtype().name(),
                "') according to the rule 'safe'",
            )
        )


def broadcast_param_shapes(
    imm shapes: List[List[Int]],
    size: Optional[List[Int]],
) raises -> List[Int]:
    """Broadcast parameter shapes against optional explicit ``size``.

    When ``size`` is provided, every parameter shape must broadcast into
    ``size`` (matching NumPy's ``cont``/``disc`` broadcast rules).
    """
    var bcast = List[Int]()
    for i in range(len(shapes)):
        var res = try_broadcast_shapes(bcast, shapes[i])
        if not res:
            raise value_error(
                String(
                    (
                        "shape mismatch: objects cannot be broadcast to a"
                        " single shape.  Mismatch is between arg 0 with shape "
                    ),
                    shape_text(bcast),
                    " and arg ",
                    i,
                    " with shape ",
                    shape_text(shapes[i]),
                    ".",
                )
            )
        bcast = res.value().copy()
    if size:
        var target = size.value().copy()
        _ = validate_shape(target)
        var res = try_broadcast_shapes(target, bcast)
        if not res or not shapes_equal(res.value(), target):
            raise value_error(
                String(
                    (
                        "shape mismatch: objects cannot be broadcast to a"
                        " single shape.  Mismatch is between arg 0 with shape "
                    ),
                    shape_text(bcast),
                    " and arg ",
                    len(shapes),
                    " with shape ",
                    shape_text(target),
                    ".",
                )
            )
        return target^
    return bcast^


def normalize_axis_checked(axis: Int, ndim: Int) raises -> Int:
    """Normalize ``axis`` using Mojito's ``AxisError`` rule."""
    return normalize_axis(axis, ndim)
