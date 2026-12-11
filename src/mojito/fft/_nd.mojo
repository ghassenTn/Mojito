"""N-dimensional transforms and ``_cook_nd_args`` (FFT-2).

The driver follows NumPy's ``_raw_fftnd`` exactly: cook ``s``/``axes``, then
apply the verified 1-D engine along the requested axes.  Chaining
``execute_axis`` (rather than a bespoke C-order scratch) reproduces NumPy's
per-axis ``empty_like(order='K')`` allocation, dtype promotion and ``out=``
semantics for free:

- ``fftn``/``ifftn`` transform axes in reverse order and pass ``out`` to every
  axis call;
- ``rfftn``/``rfft2`` run the real transform on the last transformed axis
  first, then complex transforms on the remaining axes in reverse order;
- ``irfftn``/``irfft2`` run complex inverse transforms on all but the last axis
  in forward order, then ``irfft`` (with ``out``) on the last axis.

``_cook_nd_args`` mirrors the NumPy 2.5.5 source, including the ``take``-style
``IndexError`` when ``s`` is omitted and the ``AxisError`` text when an
explicit ``s`` reaches an invalid axis during the transform loop.
"""

from std.collections import List

from mojito.array import NDArray

from mojito.fft._common import (
    bad_axes_length,
    bad_n,
    index_error,
    is_complex_code,
    nd_transform_axis,
    parse_norm,
    rfft_kernel_name,
)
from mojito.fft._execute import execute_axis
from mojito.fft._real import _rfft_error, execute_real_axis, irfft


# ---------------------------------------------------------------------------
# _cook_nd_args
# ---------------------------------------------------------------------------


struct CookedNDArgs(Movable):
    """Resolved ``(s, axes)`` pair for one N-D transform call."""

    var s: List[Int]
    var axes: List[Int]

    def __init__(out self, var s: List[Int], var axes: List[Int]):
        self.s = s^
        self.axes = axes^


def _shape_tuple_at(a: NDArray, axis: Int) raises -> Int:
    """``a.shape[axis]`` with Python's tuple-indexing error text."""
    var result = axis + a.ndim() if axis < 0 else axis
    if result < 0 or result >= a.ndim():
        raise index_error("tuple index out of range")
    return a.shape(result)


def _take_shape(a: NDArray, imm axes: List[Int]) raises -> List[Int]:
    """``numpy.take(a.shape, axes)`` for the ``s is None`` path."""
    var ndim = a.ndim()
    if len(axes) > 0 and ndim == 0:
        raise index_error("cannot do a non-empty take from an empty axes.")
    var result = List[Int]()
    for entry in axes:
        var index = entry + ndim if entry < 0 else entry
        if index < 0 or index >= ndim:
            raise index_error(
                String(
                    "index ",
                    entry,
                    " is out of bounds for axis 0 with size ",
                    ndim,
                )
            )
        result.append(a.shape(index))
    return result^


def _cook_nd_args(
    a: NDArray,
    s: Optional[List[Int]],
    axes: Optional[List[Int]],
    invreal: Bool,
) raises -> CookedNDArgs:
    """NumPy 2.5.5 ``_cook_nd_args`` (``None`` entries in ``s`` unsupported)."""
    var shapeless = not s
    var cooked_s = List[Int]()
    if shapeless:
        if not axes:
            for i in range(a.ndim()):
                cooked_s.append(a.shape(i))
        else:
            cooked_s = _take_shape(a, axes.value())
    else:
        cooked_s = s.value().copy()

    var cooked_axes = List[Int]()
    if not axes:
        var count = len(cooked_s)
        for i in range(count):
            cooked_axes.append(i - count)
    else:
        cooked_axes = axes.value().copy()

    if len(cooked_s) != len(cooked_axes):
        bad_axes_length()

    if invreal and shapeless:
        # ``s[-1] = 2 * (a.shape[axes[-1]] - 1)``; the empty case is a plain
        # Python list-index error in NumPy.
        if len(cooked_s) == 0:
            raise index_error("list index out of range")
        var last = _shape_tuple_at(a, cooked_axes[len(cooked_axes) - 1])
        cooked_s[len(cooked_s) - 1] = 2 * (last - 1)

    for i in range(len(cooked_s)):
        if cooked_s[i] == -1:
            cooked_s[i] = _shape_tuple_at(a, cooked_axes[i])

    return CookedNDArgs(cooked_s^, cooked_axes^)


def _cook_forward(
    a: NDArray, s: Optional[List[Int]], axes: Optional[List[Int]]
) raises -> CookedNDArgs:
    return _cook_nd_args(a, s, axes, False)


def _cook_inverse_real(
    a: NDArray, s: Optional[List[Int]], axes: Optional[List[Int]]
) raises -> CookedNDArgs:
    return _cook_nd_args(a, s, axes, True)


# ---------------------------------------------------------------------------
# Common axis loop
# ---------------------------------------------------------------------------


def _empty_axes_is_error(imm cooked: CookedNDArgs) raises:
    """``rfftn``/``irfftn`` index ``s[-1]`` after cooking."""
    if len(cooked.axes) == 0:
        raise index_error("list index out of range")


def _run_forward_axes(
    a: NDArray,
    imm cooked: CookedNDArgs,
    inverse: Bool,
    output_bins: Bool,
    norm: Optional[String],
    out_array: Optional[NDArray],
) raises -> NDArray:
    """Transform cooked axes in reverse order (``_raw_fftnd`` loop)."""
    var ndim = a.ndim()
    var current = a
    var token = -1
    var ii = len(cooked.axes) - 1
    while ii >= 0:
        var n = cooked.s[ii]
        if n < 1:
            bad_n(n)
        if token < 0:
            token = parse_norm(norm)
        var axis = nd_transform_axis(cooked.axes[ii], ndim)
        var kernel = "ifft" if inverse else "fft"
        current = execute_axis(
            current, n, axis, inverse, token, output_bins, out_array, kernel
        )
        ii -= 1
    return current^


# ---------------------------------------------------------------------------
# Complex N-D transforms
# ---------------------------------------------------------------------------


def fftn(
    a: NDArray,
    s: Optional[List[Int]] = None,
    axes: Optional[List[Int]] = None,
    norm: Optional[String] = None,
    out_array: Optional[NDArray] = None,
) raises -> NDArray:
    """Compute the N-dimensional discrete Fourier transform."""
    var cooked = _cook_forward(a, s, axes)
    if len(cooked.axes) == 0:
        return a
    return _run_forward_axes(a, cooked, False, False, norm, out_array)


def ifftn(
    a: NDArray,
    s: Optional[List[Int]] = None,
    axes: Optional[List[Int]] = None,
    norm: Optional[String] = None,
    out_array: Optional[NDArray] = None,
) raises -> NDArray:
    """Compute the N-dimensional inverse discrete Fourier transform."""
    var cooked = _cook_forward(a, s, axes)
    if len(cooked.axes) == 0:
        return a
    return _run_forward_axes(a, cooked, True, False, norm, out_array)


# ---------------------------------------------------------------------------
# Real-input N-D transforms
# ---------------------------------------------------------------------------


def rfftn(
    a: NDArray,
    s: Optional[List[Int]] = None,
    axes: Optional[List[Int]] = None,
    norm: Optional[String] = None,
    out_array: Optional[NDArray] = None,
) raises -> NDArray:
    """Compute the N-dimensional forward transform of real input."""
    var cooked = _cook_forward(a, s, axes)
    _empty_axes_is_error(cooked)
    var ndim = a.ndim()
    var current = a
    var count = len(cooked.axes)
    var last = count - 1
    var n = cooked.s[last]
    if n < 1:
        bad_n(n)
    var token = parse_norm(norm)
    var axis = nd_transform_axis(cooked.axes[last], ndim)
    if is_complex_code(current.dtype().code):
        _rfft_error(n)
    current = execute_real_axis(
        current, n, axis, token, False, out_array, rfft_kernel_name(n)
    )
    var ii = last - 1
    while ii >= 0:
        n = cooked.s[ii]
        if n < 1:
            bad_n(n)
        axis = nd_transform_axis(cooked.axes[ii], ndim)
        # The real-axis result is freshly owned, so every remaining axis can
        # transform in place when the length is unchanged.  The per-line
        # gather/scatter in ``execute_axis`` makes same-buffer output safe.
        var step_out = Optional[NDArray]()
        if ii == 0 and out_array:
            step_out = out_array.value()
        elif n == current.shape(axis):
            step_out = current
        current = execute_axis(
            current, n, axis, False, token, False, step_out, "fft"
        )
        ii -= 1
    return current^


def irfftn(
    a: NDArray,
    s: Optional[List[Int]] = None,
    axes: Optional[List[Int]] = None,
    norm: Optional[String] = None,
    out_array: Optional[NDArray] = None,
) raises -> NDArray:
    """Compute the N-dimensional inverse transform producing real output."""
    var cooked = _cook_inverse_real(a, s, axes)
    _empty_axes_is_error(cooked)
    var ndim = a.ndim()
    var current = a
    var owned = False
    var token = -1
    var last = len(cooked.axes) - 1
    # Process the trailing complex axes first so the most cache-hostile axis
    # runs last, in place, on the array the previous passes produced.
    var ii = last - 1
    while ii >= 0:
        var n = cooked.s[ii]
        if n < 1:
            bad_n(n)
        if token < 0:
            token = parse_norm(norm)
        var axis = nd_transform_axis(cooked.axes[ii], ndim)
        # After the first complex axis the working array is owned, so later
        # axes can transform in place (same-buffer output is line-safe).
        var step_out = Optional[NDArray]()
        if owned and n == current.shape(axis):
            step_out = current
        current = execute_axis(
            current, n, axis, True, token, False, step_out, "ifft"
        )
        owned = True
        ii -= 1
    var n_last = cooked.s[last]
    if n_last < 1:
        bad_n(n_last)
    if token < 0:
        token = parse_norm(norm)
    var axis_last = nd_transform_axis(cooked.axes[last], ndim)
    return irfft(
        current, n=n_last, axis=axis_last, norm=norm, out_array=out_array
    )


# ---------------------------------------------------------------------------


# 2-D wrappers (default axes are NumPy's (-2, -1))
# ---------------------------------------------------------------------------


def _default_axes_2d() -> Optional[List[Int]]:
    """NumPy's ``axes=(-2, -1)`` default.

    ``Some([-2, -1])`` differs from ``None``: an explicit ``axes=None`` still
    means "all axes", exactly as in NumPy.
    """
    var axes: List[Int] = [-2, -1]
    return Optional[List[Int]](axes^)


def fft2(
    a: NDArray,
    s: Optional[List[Int]] = None,
    axes: Optional[List[Int]] = _default_axes_2d(),
    norm: Optional[String] = None,
    out_array: Optional[NDArray] = None,
) raises -> NDArray:
    """Compute a 2-D DFT over the last two axes by default."""
    return fftn(a, s, axes, norm, out_array)


def ifft2(
    a: NDArray,
    s: Optional[List[Int]] = None,
    axes: Optional[List[Int]] = _default_axes_2d(),
    norm: Optional[String] = None,
    out_array: Optional[NDArray] = None,
) raises -> NDArray:
    """Compute a 2-D inverse DFT over the last two axes by default."""
    return ifftn(a, s, axes, norm, out_array)


def rfft2(
    a: NDArray,
    s: Optional[List[Int]] = None,
    axes: Optional[List[Int]] = _default_axes_2d(),
    norm: Optional[String] = None,
    out_array: Optional[NDArray] = None,
) raises -> NDArray:
    """Compute a 2-D real-input transform over the last two axes by default."""
    return rfftn(a, s, axes, norm, out_array)


def irfft2(
    a: NDArray,
    s: Optional[List[Int]] = None,
    axes: Optional[List[Int]] = _default_axes_2d(),
    norm: Optional[String] = None,
    out_array: Optional[NDArray] = None,
) raises -> NDArray:
    """Compute a 2-D inverse real transform over the last two axes by default.
    """
    return irfftn(a, s, axes, norm, out_array)
