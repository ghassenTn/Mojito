"""1-D line execution: strided gather, transform, scale, scatter.

Every public transform reduces to independent 1-D lines along one axis.  This
module owns the dtype dispatch for reading arbitrary input dtypes, the
line-odometer for non-axis coordinates, and the K-order output allocation.
The kernel itself is selected here: a radix-2 DIT plan for powers of two and
Bluestein for every other length.
"""

from std.collections import List
from std.math import cos, sin
from std.memory import Pointer

from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.scalar import (
    ComplexSIMD,
    Scalar,
    dtype_code_of_scalar,
    load_complex_scalar,
    load_scalar,
    store_complex_scalar,
    store_scalar,
)

from mojito.fft._bluestein import BluesteinPlan
from mojito.fft._common import (
    allocate_like,
    bad_n,
    complex_result_code,
    compute_code,
    is_power_of_two,
    norm_factor,
    normalized_axis,
    parse_norm,
    validate_out,
)
from mojito.fft._plan import Pow2Plan


# ---------------------------------------------------------------------------
# Line odometer
# ---------------------------------------------------------------------------


struct LineIndex(Movable):
    """Coordinates of every non-axis line, in C order."""

    var ndim: Int
    var axis: Int
    var shape: List[Int]
    var index: List[Int]

    def __init__(out self, array: NDArray, axis: Int):
        self.ndim = array.ndim()
        self.axis = axis
        self.shape = List[Int]()
        self.index = List[Int](length=self.ndim, fill=0)
        for i in range(self.ndim):
            self.shape.append(array.shape(i))

    def base(self, array: NDArray) -> Int:
        var offset = 0
        for i in range(self.ndim):
            if i != self.axis:
                offset += self.index[i] * array.stride(i)
        return offset

    def advance(mut self) -> Bool:
        var i = self.ndim - 1
        while i >= 0:
            if i != self.axis:
                self.index[i] += 1
                if self.index[i] < self.shape[i]:
                    return True
                self.index[i] = 0
            i -= 1
        return False


# ---------------------------------------------------------------------------
# Typed gather
# ---------------------------------------------------------------------------


def _gather_real[
    src: DType, dst: DType
](
    a: NDArray,
    base: Int,
    stride: Int,
    count: Int,
    n: Int,
    wr: Pointer[Scalar[dst], MutUntrackedOrigin],
    wi: Pointer[Scalar[dst], MutUntrackedOrigin],
):
    var ptr = a.data_ptr()
    if count > 0:
        comptime if src == DType.bool:
            for k in range(count):
                var flag = load_scalar[DType.bool](ptr, base + k * stride)
                wr.unsafe_store(k, Scalar[dst](1.0 if flag else 0.0))
        else:
            for k in range(count):
                wr.unsafe_store(
                    k, Scalar[dst](load_scalar[src](ptr, base + k * stride))
                )
    for k in range(count, n):
        wr.unsafe_store(k, Scalar[dst](0.0))
    for k in range(n):
        wi.unsafe_store(k, Scalar[dst](0.0))


def _gather_complex[
    src: DType, dst: DType
](
    a: NDArray,
    base: Int,
    stride: Int,
    count: Int,
    n: Int,
    wr: Pointer[Scalar[dst], MutUntrackedOrigin],
    wi: Pointer[Scalar[dst], MutUntrackedOrigin],
):
    var ptr = a.data_ptr()
    for k in range(count):
        var value = load_complex_scalar[src](ptr, base + k * stride)
        wr.unsafe_store(k, Scalar[dst](value.re))
        wi.unsafe_store(k, Scalar[dst](value.im))
    for k in range(count, n):
        wr.unsafe_store(k, Scalar[dst](0.0))
        wi.unsafe_store(k, Scalar[dst](0.0))


def gather_line[
    dt: DType
](
    a: NDArray,
    base: Int,
    stride: Int,
    count: Int,
    n: Int,
    wr: Pointer[Scalar[dt], MutUntrackedOrigin],
    wi: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Gather ``count`` samples along one axis and zero-pad to ``n``."""
    var code = a.dtype().code
    if code == DTypeCode.FLOAT64:
        _gather_real[DType.float64, dt](a, base, stride, count, n, wr, wi)
    elif code == DTypeCode.FLOAT32:
        _gather_real[DType.float32, dt](a, base, stride, count, n, wr, wi)
    elif code == DTypeCode.FLOAT16:
        _gather_real[DType.float16, dt](a, base, stride, count, n, wr, wi)
    elif code == DTypeCode.BOOL:
        _gather_real[DType.bool, dt](a, base, stride, count, n, wr, wi)
    elif code == DTypeCode.INT8:
        _gather_real[DType.int8, dt](a, base, stride, count, n, wr, wi)
    elif code == DTypeCode.UINT8:
        _gather_real[DType.uint8, dt](a, base, stride, count, n, wr, wi)
    elif code == DTypeCode.INT16:
        _gather_real[DType.int16, dt](a, base, stride, count, n, wr, wi)
    elif code == DTypeCode.UINT16:
        _gather_real[DType.uint16, dt](a, base, stride, count, n, wr, wi)
    elif code == DTypeCode.INT32:
        _gather_real[DType.int32, dt](a, base, stride, count, n, wr, wi)
    elif code == DTypeCode.UINT32:
        _gather_real[DType.uint32, dt](a, base, stride, count, n, wr, wi)
    elif code == DTypeCode.INT64:
        _gather_real[DType.int64, dt](a, base, stride, count, n, wr, wi)
    elif code == DTypeCode.UINT64:
        _gather_real[DType.uint64, dt](a, base, stride, count, n, wr, wi)
    elif code == DTypeCode.COMPLEX64:
        _gather_complex[DType.float32, dt](a, base, stride, count, n, wr, wi)
    else:
        _gather_complex[DType.float64, dt](a, base, stride, count, n, wr, wi)


# ---------------------------------------------------------------------------
# Typed scatter (complex output)
# ---------------------------------------------------------------------------


def _scatter_complex[
    dt: DType, out_dt: DType
](
    target: NDArray,
    base: Int,
    stride: Int,
    count: Int,
    wr: Pointer[Scalar[dt], MutUntrackedOrigin],
    wi: Pointer[Scalar[dt], MutUntrackedOrigin],
    scale: Float64,
):
    var ptr = target.data_ptr()
    for k in range(count):
        var value = ComplexSIMD[out_dt, 1](
            Scalar[out_dt](wr.unsafe_load(k) * Scalar[dt](scale)),
            Scalar[out_dt](wi.unsafe_load(k) * Scalar[dt](scale)),
        )
        store_complex_scalar[out_dt](ptr, base + k * stride, value)


def scatter_complex_line[
    dt: DType
](
    target: NDArray,
    base: Int,
    stride: Int,
    count: Int,
    wr: Pointer[Scalar[dt], MutUntrackedOrigin],
    wi: Pointer[Scalar[dt], MutUntrackedOrigin],
    scale: Float64,
):
    if target.dtype().code == DTypeCode.COMPLEX64:
        _scatter_complex[dt, DType.float32](
            target, base, stride, count, wr, wi, scale
        )
    else:
        _scatter_complex[dt, DType.float64](
            target, base, stride, count, wr, wi, scale
        )


# ---------------------------------------------------------------------------
# Axis driver
# ---------------------------------------------------------------------------


def _axis_loop_pow2[
    dt: DType
](
    a: NDArray,
    target: NDArray,
    axis: Int,
    n: Int,
    out_count: Int,
    inverse: Bool,
    scale: Float64,
    mut re: NDArray,
    mut im: NDArray,
) raises:
    var wr = re.data_ptr().unsafe_bitcast[Scalar[dt]]()
    var wi = im.data_ptr().unsafe_bitcast[Scalar[dt]]()
    var plan = Pow2Plan(n, dtype_code_of_scalar[dt](), inverse)
    var m = a.shape(axis)
    var count = m if m < n else n
    var in_stride = a.stride(axis)
    var out_stride = target.stride(axis)
    var cursor = LineIndex(a, axis)
    while True:
        var base_in = cursor.base(a)
        var base_out = cursor.base(target)
        gather_line[dt](a, base_in, in_stride, count, n, wr, wi)
        plan.run[dt](re, im)
        scatter_complex_line[dt](
            target, base_out, out_stride, out_count, wr, wi, scale
        )
        if not cursor.advance():
            break


def _axis_loop_blue[
    dt: DType
](
    a: NDArray,
    target: NDArray,
    axis: Int,
    n: Int,
    out_count: Int,
    inverse: Bool,
    scale: Float64,
    mut re: NDArray,
    mut im: NDArray,
) raises:
    var wr = re.data_ptr().unsafe_bitcast[Scalar[dt]]()
    var wi = im.data_ptr().unsafe_bitcast[Scalar[dt]]()
    var plan = BluesteinPlan(n, dtype_code_of_scalar[dt]())
    var m = a.shape(axis)
    var count = m if m < n else n
    var in_stride = a.stride(axis)
    var out_stride = target.stride(axis)
    var cursor = LineIndex(a, axis)
    while True:
        var base_in = cursor.base(a)
        var base_out = cursor.base(target)
        gather_line[dt](a, base_in, in_stride, count, n, wr, wi)
        plan.run[dt](re, im, inverse)
        scatter_complex_line[dt](
            target, base_out, out_stride, out_count, wr, wi, scale
        )
        if not cursor.advance():
            break


def _axis_impl[
    dt: DType
](
    a: NDArray,
    target: NDArray,
    axis: Int,
    n: Int,
    inverse: Bool,
    token: Int,
    output_bins: Bool,
) raises:
    var desc = DTypeDesc(dtype_code_of_scalar[dt]())
    var re = empty(List[Int](length=1, fill=n), desc)
    var im = empty(List[Int](length=1, fill=n), desc)
    var out_count = (n // 2 + 1) if output_bins else n
    var scale = norm_factor(n, token, inverse)
    if a.size() == 0:
        return
    if is_power_of_two(n):
        _axis_loop_pow2[dt](
            a, target, axis, n, out_count, inverse, scale, re, im
        )
    else:
        _axis_loop_blue[dt](
            a, target, axis, n, out_count, inverse, scale, re, im
        )


def execute_axis(
    a: NDArray,
    n: Int,
    axis: Int,
    inverse: Bool,
    token: Int,
    output_bins: Bool,
    out_arg: Optional[NDArray] = None,
    kernel: String = "fft",
) raises -> NDArray:
    """Transform every line of ``a`` along ``axis``.

    ``axis`` must already be normalized.  ``output_bins`` truncates the output
    axis to ``n//2 + 1`` (``rfft``); otherwise the axis length is ``n``.
    """
    if n < 1:
        bad_n(n)
    var natural = complex_result_code(a.dtype().code)
    var out_shape = List[Int]()
    for i in range(a.ndim()):
        if i == axis:
            out_shape.append((n // 2 + 1) if output_bins else n)
        else:
            out_shape.append(a.shape(i))
    var out_opt = validate_out(out_arg, out_shape, natural, kernel)
    var target: NDArray
    if out_opt:
        target = out_opt.value()
    else:
        target = allocate_like(a, out_shape, natural)
    if compute_code(a.dtype().code) == DTypeCode.FLOAT32:
        _axis_impl[DType.float32](
            a, target, axis, n, inverse, token, output_bins
        )
    else:
        _axis_impl[DType.float64](
            a, target, axis, n, inverse, token, output_bins
        )
    return target


# ---------------------------------------------------------------------------
# Public complex transforms
# ---------------------------------------------------------------------------


def fft(
    a: NDArray,
    n: Optional[Int] = None,
    axis: Int = -1,
    norm: Optional[String] = None,
    out_array: Optional[NDArray] = None,
) raises -> NDArray:
    """Compute the one-dimensional discrete Fourier transform."""
    var ax = normalized_axis(axis, a.ndim())
    var length = a.shape(ax)
    var n_eff = n.value() if n else length
    if n_eff < 1:
        bad_n(n_eff)
    var token = parse_norm(norm)
    return execute_axis(a, n_eff, ax, False, token, False, out_array, "fft")


def ifft(
    a: NDArray,
    n: Optional[Int] = None,
    axis: Int = -1,
    norm: Optional[String] = None,
    out_array: Optional[NDArray] = None,
) raises -> NDArray:
    """Compute the one-dimensional inverse discrete Fourier transform."""
    var ax = normalized_axis(axis, a.ndim())
    var length = a.shape(ax)
    var n_eff = n.value() if n else length
    if n_eff < 1:
        bad_n(n_eff)
    var token = parse_norm(norm)
    return execute_axis(a, n_eff, ax, True, token, False, out_array, "ifft")
