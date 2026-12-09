"""Real-input and Hermitian transforms: ``rfft``, ``irfft``, ``hfft``, ``ihfft``.

The real transforms reuse the complex engine's line gather and kernels:

- ``rfft`` is a forward complex transform of the real input, truncated to the
  ``n//2 + 1`` non-negative frequency bins;
- ``irfft``/``hfft`` rebuild the full Hermitian spectrum in scratch (zeroing the
  imaginary parts of DC and Nyquist, mirroring the positive bins), run the
  inverse kernel and emit the real part;
- ``ihfft`` is the conjugate of a truncated forward ``rfft``.

Normalization matches NumPy's direction swap for the Hermitian pair.
"""

from std.collections import List
from std.memory import Pointer

from mojito.array import NDArray, copyto, empty, zeros
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.scalar import Scalar, dtype_code_of_scalar

from mojito.fft._bluestein import BluesteinPlan
from mojito.fft._common import (
    allocate_like,
    bad_n,
    complex_result_code,
    compute_code,
    is_complex_code,
    is_power_of_two,
    norm_factor,
    normalized_axis,
    parse_norm,
    real_result_code,
    rfft_kernel_name,
    swap_norm_token,
    type_error,
    validate_out,
)
from mojito.fft._execute import LineIndex, execute_axis, gather_line
from mojito.fft._plan import Pow2Plan


# ---------------------------------------------------------------------------
# Hermitian reconstruction in scratch
# ---------------------------------------------------------------------------


def _line_spectrum[
    dt: DType
](
    a: NDArray,
    base: Int,
    in_stride: Int,
    count: Int,
    n: Int,
    bins: Int,
    half: Int,
    conj_input: Bool,
    wr: Pointer[Scalar[dt], MutUntrackedOrigin],
    wi: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Gather one line of bins and expand it to the full length ``n``."""
    gather_line[dt](a, base, in_stride, count, n, wr, wi)
    if conj_input:
        for k in range(bins):
            wi.unsafe_store(k, -wi.unsafe_load(k))
    wi.unsafe_store(0, Scalar[dt](0.0))
    if n % 2 == 0:
        wi.unsafe_store(n // 2, Scalar[dt](0.0))
    for k in range(1, half + 1):
        var re_value = wr.unsafe_load(k)
        var im_value = wi.unsafe_load(k)
        wr.unsafe_store(n - k, re_value)
        wi.unsafe_store(n - k, -im_value)


def _emit_real[
    dt: DType
](
    mut flat: NDArray,
    wr: Pointer[Scalar[dt], MutUntrackedOrigin],
    base: Int,
    step: Int,
    n: Int,
    scale: Float64,
) raises:
    """Write the scaled real part of one scratch line into ``flat``.

    ``base`` is the element index of the line start and ``step`` the element
    stride along the transformed axis, so non-last axes land correctly.
    """
    var code = flat.dtype().code
    if code == dtype_code_of_scalar[dt]():
        var ptr = flat.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var factor = Scalar[dt](scale)
        for k in range(n):
            ptr.unsafe_store(base + k * step, wr.unsafe_load(k) * factor)
    else:
        for k in range(n):
            flat.set_item(
                Float64(wr.unsafe_load(k)[0]) * scale, base + k * step
            )


# ---------------------------------------------------------------------------
# Axis drivers
# ---------------------------------------------------------------------------


def _inverse_line_loop[
    dt: DType
](
    a: NDArray,
    mut flat: NDArray,
    axis: Int,
    n: Int,
    token: Int,
    conj_input: Bool,
    mut re: NDArray,
    mut im: NDArray,
) raises:
    """Hermitian rebuild + inverse kernel for every line along ``axis``."""
    var wr = re.data_ptr().unsafe_bitcast[Scalar[dt]]()
    var wi = im.data_ptr().unsafe_bitcast[Scalar[dt]]()
    var scale = norm_factor(n, token, True)
    var bins = n // 2 + 1
    var m = a.shape(axis)
    var count = m if m < bins else bins
    var in_stride = a.stride(axis)
    var cursor = LineIndex(a, axis)
    var out_cursor = LineIndex(flat, axis)
    var out_step = flat.stride(axis) // flat.itemsize()
    var half = (n - 1) // 2
    if is_power_of_two(n):
        var plan = Pow2Plan(n, dtype_code_of_scalar[dt](), True)
        while True:
            _line_spectrum[dt](
                a,
                cursor.base(a),
                in_stride,
                count,
                n,
                bins,
                half,
                conj_input,
                wr,
                wi,
            )
            plan.run[dt](re, im)
            _emit_real[dt](
                flat,
                wr,
                out_cursor.base(flat) // flat.itemsize(),
                out_step,
                n,
                scale,
            )
            var has_more = cursor.advance()
            _ = out_cursor.advance()
            if not has_more:
                break
    else:
        var plan = BluesteinPlan(n, dtype_code_of_scalar[dt]())
        while True:
            _line_spectrum[dt](
                a,
                cursor.base(a),
                in_stride,
                count,
                n,
                bins,
                half,
                conj_input,
                wr,
                wi,
            )
            plan.run[dt](re, im, True)
            _emit_real[dt](
                flat,
                wr,
                out_cursor.base(flat) // flat.itemsize(),
                out_step,
                n,
                scale,
            )
            var has_more = cursor.advance()
            _ = out_cursor.advance()
            if not has_more:
                break


def _inverse_real_axis(
    a: NDArray,
    n: Int,
    axis: Int,
    token: Int,
    conj_input: Bool,
    out_array: Optional[NDArray],
) raises -> NDArray:
    """Shared ``irfft``/``hfft`` driver."""
    if n < 1:
        bad_n(n)
    var out_shape = List[Int]()
    for i in range(a.ndim()):
        out_shape.append(n if i == axis else a.shape(i))
    var natural = real_result_code(a.dtype().code)
    var out_opt = validate_out(out_array, out_shape, natural, "irfft")
    var flat = empty(out_shape, DTypeDesc(natural))
    var code = compute_code(a.dtype().code)
    if flat.size() > 0:
        var desc = DTypeDesc(code)
        var re = zeros(List[Int](length=1, fill=n), desc)
        var im = zeros(List[Int](length=1, fill=n), desc)
        if code == DTypeCode.FLOAT32:
            _inverse_line_loop[DType.float32](
                a, flat, axis, n, token, conj_input, re, im
            )
        else:
            _inverse_line_loop[DType.float64](
                a, flat, axis, n, token, conj_input, re, im
            )
    var result = allocate_like(a, out_shape, natural)
    copyto(result, flat)
    if out_opt:
        copyto(out_opt.value(), result)
        return out_opt.value()
    return result


# ---------------------------------------------------------------------------
# Public real transforms
# ---------------------------------------------------------------------------


def _rfft_error(n: Int) raises:
    var name = rfft_kernel_name(n)
    raise type_error(
        String(
            "ufunc '",
            name,
            (
                "' not supported for the input types, and the inputs could not"
                " be safely coerced to any supported types according to the"
                " casting rule ''safe''"
            ),
        )
    )


def rfft(
    a: NDArray,
    n: Optional[Int] = None,
    axis: Int = -1,
    norm: Optional[String] = None,
    out_array: Optional[NDArray] = None,
) raises -> NDArray:
    """Compute the DFT of a real-valued array (positive frequencies only)."""
    var ax = normalized_axis(axis, a.ndim())
    var length = a.shape(ax)
    var n_eff = n.value() if n else length
    if n_eff < 1:
        bad_n(n_eff)
    if is_complex_code(a.dtype().code):
        _rfft_error(n_eff)
    var token = parse_norm(norm)
    return execute_axis(
        a, n_eff, ax, False, token, True, out_array, rfft_kernel_name(n_eff)
    )


def irfft(
    a: NDArray,
    n: Optional[Int] = None,
    axis: Int = -1,
    norm: Optional[String] = None,
    out_array: Optional[NDArray] = None,
) raises -> NDArray:
    """Compute the inverse DFT of a Hermitian spectrum (real output)."""
    var ax = normalized_axis(axis, a.ndim())
    var length = a.shape(ax)
    var n_eff = n.value() if n else 2 * (length - 1)
    if n_eff < 1:
        bad_n(n_eff)
    var token = parse_norm(norm)
    return _inverse_real_axis(a, n_eff, ax, token, False, out_array)


def hfft(
    a: NDArray,
    n: Optional[Int] = None,
    axis: Int = -1,
    norm: Optional[String] = None,
    out_array: Optional[NDArray] = None,
) raises -> NDArray:
    """Compute the FFT of a signal with Hermitian symmetry (real output)."""
    var ax = normalized_axis(axis, a.ndim())
    var length = a.shape(ax)
    var n_eff = n.value() if n else 2 * (length - 1)
    if n_eff < 1:
        bad_n(n_eff)
    var token = swap_norm_token(parse_norm(norm))
    return _inverse_real_axis(a, n_eff, ax, token, True, out_array)


def ihfft(
    a: NDArray,
    n: Optional[Int] = None,
    axis: Int = -1,
    norm: Optional[String] = None,
    out_array: Optional[NDArray] = None,
) raises -> NDArray:
    """Compute the inverse FFT of a real signal (Hermitian output)."""
    var ax = normalized_axis(axis, a.ndim())
    var length = a.shape(ax)
    var n_eff = n.value() if n else length
    if n_eff < 1:
        bad_n(n_eff)
    if is_complex_code(a.dtype().code):
        _rfft_error(n_eff)
    var token = swap_norm_token(parse_norm(norm))
    var out_shape = List[Int]()
    for i in range(a.ndim()):
        out_shape.append((n_eff // 2 + 1) if i == ax else a.shape(i))
    var natural = complex_result_code(a.dtype().code)
    var out_opt = validate_out(
        out_array, out_shape, natural, rfft_kernel_name(n_eff)
    )
    var spectrum = execute_axis(
        a, n_eff, ax, False, token, True, None, rfft_kernel_name(n_eff)
    )
    var code = compute_code(a.dtype().code)
    if code == DTypeCode.FLOAT32:
        _conjugate_in_place[DType.float32](spectrum)
    else:
        _conjugate_in_place[DType.float64](spectrum)
    if out_opt:
        copyto(out_opt.value(), spectrum)
        return out_opt.value()
    return spectrum


def _conjugate_in_place[dt: DType](array: NDArray):
    """Negate the imaginary component of a freshly allocated complex array."""
    var count = array.size()
    if count == 0:
        return
    var ptr = array.data_ptr().unsafe_bitcast[Scalar[dt]]()
    # Fresh K-order buffers are dense; every complex element starts at an even
    # scalar index and stores its imaginary part at the next index.
    for k in range(count):
        var index = 2 * k
        ptr.unsafe_store(index + 1, -ptr.unsafe_load(index + 1))
