"""FFT helper functions: ``fftshift``, ``ifftshift``, ``fftfreq``, ``rfftfreq``.

The shifts mirror ``numpy.roll``: a K-order copy whose element at input index
``i`` lands at ``(i + shift) % dim`` on every selected axis.  Duplicate axes
accumulate their shifts.  Frequencies always return ``float64`` and reproduce
NumPy's ``empty``/``arange`` construction order.
"""

from std.collections import List

from mojito.array import NDArray, zeros
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.fft._common import (
    allocate_like,
    index_error,
    normalized_axis,
    value_error,
    zero_division_error,
)
from mojito.shape import _copy_bytes


def _unwrap_axes_error() raises:
    raise value_error("not enough values to unpack (expected 2, got 0)")


def _axis_shifts_all(x: NDArray, forward: Bool) -> List[Int]:
    var ndim = x.ndim()
    var result = List[Int](length=ndim, fill=0)
    for axis in range(ndim):
        var dim = x.shape(axis)
        result[axis] = (dim // 2) if forward else -(dim // 2)
    return result^


def _axis_shifts_list(
    x: NDArray, imm axes: List[Int], forward: Bool
) raises -> List[Int]:
    var ndim = x.ndim()
    var result = List[Int](length=ndim, fill=0)
    for entry in axes:
        var axis = normalized_axis(entry, ndim)
        var dim = x.shape(axis)
        var shift = (dim // 2) if forward else -(dim // 2)
        result[axis] += shift
    return result^


def _shift_core(x: NDArray, imm shifts: List[Int]) raises -> NDArray:
    var shape = List[Int]()
    for axis in range(x.ndim()):
        shape.append(x.shape(axis))
    var result = allocate_like(x, shape, x.dtype().code)
    var total = x.size()
    if total == 0:
        return result
    var ndim = x.ndim()
    var index = List[Int](length=ndim, fill=0)
    var itemsize = x.itemsize()
    var src_ptr = x.data_ptr()
    var dst_ptr = result.data_ptr()
    for _ in range(total):
        var src_offset = 0
        var dst_offset = 0
        for axis in range(ndim):
            var position = index[axis]
            var dim = shape[axis]
            var target = (position + shifts[axis]) % dim
            if target < 0:
                target += dim
            src_offset += position * x.stride(axis)
            dst_offset += target * result.stride(axis)
        _copy_bytes(src_ptr, src_offset, dst_ptr, dst_offset, itemsize)
        var axis = ndim - 1
        while axis >= 0:
            index[axis] += 1
            if index[axis] < shape[axis]:
                break
            index[axis] = 0
            axis -= 1
    return result


def fftshift(x: NDArray) raises -> NDArray:
    """Shift the zero-frequency component to the center (all axes)."""
    if x.ndim() == 0:
        _unwrap_axes_error()
    return _shift_core(x, _axis_shifts_all(x, True))


def fftshift(x: NDArray, axes: Int) raises -> NDArray:
    """Shift the zero-frequency component along one axis."""
    var entries = List[Int]()
    entries.append(axes)
    return _shift_core(x, _axis_shifts_list(x, entries, True))


def fftshift(x: NDArray, axes: List[Int]) raises -> NDArray:
    """Shift the zero-frequency component along selected axes."""
    return _shift_core(x, _axis_shifts_list(x, axes, True))


def ifftshift(x: NDArray) raises -> NDArray:
    """Undo ``fftshift`` (all axes)."""
    if x.ndim() == 0:
        _unwrap_axes_error()
    return _shift_core(x, _axis_shifts_all(x, False))


def ifftshift(x: NDArray, axes: Int) raises -> NDArray:
    """Undo ``fftshift`` along one axis."""
    var entries = List[Int]()
    entries.append(axes)
    return _shift_core(x, _axis_shifts_list(x, entries, False))


def ifftshift(x: NDArray, axes: List[Int]) raises -> NDArray:
    """Undo ``fftshift`` along selected axes."""
    return _shift_core(x, _axis_shifts_list(x, axes, False))


def fftfreq(n: Int, d: Float64 = 1.0) raises -> NDArray:
    """Return the DFT sample frequencies (``np.fft.fftfreq``)."""
    if n == 0 or d == 0.0:
        raise zero_division_error()
    if n < 0:
        raise value_error("negative dimensions are not allowed")
    var val = 1.0 / (Float64(n) * d)
    var positive = (n + 1) // 2
    var result = zeros(List[Int](length=1, fill=n), DTypeDesc(DTypeCode.FLOAT64))
    for k in range(n):
        var bin = k if k < positive else k - n
        result.set_item_as[DType.float64](Float64(bin) * val, k)
    return result


def rfftfreq(n: Int, d: Float64 = 1.0) raises -> NDArray:
    """Return the DFT sample frequencies for real input (``np.fft.rfftfreq``)."""
    if n == 0 or d == 0.0:
        raise zero_division_error()
    var val = 1.0 / (Float64(n) * d)
    var count = n // 2 + 1
    if count < 0:
        count = 0
    var result = zeros(List[Int](length=1, fill=count), DTypeDesc(DTypeCode.FLOAT64))
    for k in range(count):
        result.set_item_as[DType.float64](Float64(k) * val, k)
    return result
