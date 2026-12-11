"""Real-input and Hermitian transforms: ``rfft``, ``irfft``, ``hfft``, ``ihfft``.

Even lengths use the packed half-length complex kernel: the real line is
deinterleaved into ``z[j] = x[2j] + i*x[2j+1]``, transformed at length ``n/2``,
and unpacked into the ``n/2 + 1`` non-negative bins with one twiddle per bin.
The inverse rebuilds the same half-length sequence from the Hermitian bins and
interleaves the scaled result.  Odd lengths keep the verified full-complex
fallback (``FFT-D13``), as do ``hfft``/``ihfft`` through their conjugation
identities.

Normalization matches NumPy's direction swap for the Hermitian pair.
"""

from std.collections import List
from std.math import cos, sin
from std.memory import Pointer

from mojito.array import NDArray, copyto, empty, zeros
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.memory import keep_alive
from mojito.scalar import Scalar, dtype_code_of_scalar

from mojito.fft._bluestein import BluesteinPlan
from mojito.fft._common import (
    TWO_PI,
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
from mojito.fft._execute import (
    ComplexKernel,
    LineIndex,
    execute_axis,
    gather_line,
    scatter_complex_line,
)
from mojito.fft._plan import Pow2Plan


# ---------------------------------------------------------------------------
# Hermitian reconstruction in scratch (odd ``n`` fallback)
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
    """Write the scaled real part of one scratch line into ``flat``."""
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


# ---------------------------------------------------------------------------
# Packed even-length drivers
# ---------------------------------------------------------------------------


def _fill_packed_twiddles(
    n: Int, count: Int, mut tw_r: NDArray, mut tw_i: NDArray
):
    """Fill ``W_n^k`` for ``k < count`` with four interleaved recurrences."""
    var tr = tw_r.data_ptr().unsafe_bitcast[Float64]()
    var ti = tw_i.data_ptr().unsafe_bitcast[Float64]()
    var step = -TWO_PI / Float64(n)
    var step4 = 4.0 * step
    var r4 = cos(step4)
    var i4 = sin(step4)
    for lane in range(4):
        var wtr = cos(step * Float64(lane))
        var wti = sin(step * Float64(lane))
        var k = lane
        while k < count:
            tr.unsafe_store(k, wtr)
            ti.unsafe_store(k, wti)
            var next_r = wtr * r4 - wti * i4
            wti = wtr * i4 + wti * r4
            wtr = next_r
            k += 4
    keep_alive(tw_r)
    keep_alive(tw_i)


def _packed_forward_loop[
    dt: DType
](
    a: NDArray,
    target: NDArray,
    axis: Int,
    n: Int,
    token: Int,
    mut re: NDArray,
    mut im: NDArray,
    mut tw_r: NDArray,
    mut tw_i: NDArray,
    mut kernel: ComplexKernel,
) raises:
    """Deinterleave, transform at ``n/2``, and unpack every line."""
    var wr = re.data_ptr().unsafe_bitcast[Scalar[dt]]()
    var wi = im.data_ptr().unsafe_bitcast[Scalar[dt]]()
    var tr = tw_r.data_ptr().unsafe_bitcast[Float64]()
    var ti = tw_i.data_ptr().unsafe_bitcast[Float64]()
    var half = n // 2
    var m = a.shape(axis)
    var count = m if m < n else n
    var in_stride = a.stride(axis)
    var out_stride = target.stride(axis)
    var scale = norm_factor(n, token, False)
    var half_s = Scalar[dt](0.5)
    var zero = Scalar[dt](0.0)
    var pair_limit = (half - 1) // 2
    var cursor = LineIndex(a, axis)
    var out_cursor = LineIndex(target, axis)
    while True:
        var base_in = cursor.base(a)
        var base_out = out_cursor.base(target)
        gather_line[dt](a, base_in, in_stride, count, n, wr, wi)
        # Deinterleave in place: every write index is behind every remaining
        # read index, so the ascending pass never clobbers an unread sample.
        for j in range(half):
            var even = wr.unsafe_load(2 * j)
            var odd = wr.unsafe_load(2 * j + 1)
            wr.unsafe_store(j, even)
            wi.unsafe_store(j, odd)
        kernel.run[dt](re, im)
        var z0r = wr.unsafe_load(0)
        var z0i = wi.unsafe_load(0)
        var k = 1
        while k <= pair_limit:
            var wtr = tr.unsafe_load(k)
            var wti = ti.unsafe_load(k)
            var ar = wr.unsafe_load(k)
            var ai = wi.unsafe_load(k)
            var mk = half - k
            var br = wr.unsafe_load(mk)
            var bi = wi.unsafe_load(mk)
            var er = half_s * (ar + br)
            var ei = half_s * (ai - bi)
            var dr = ar - br
            var di = ai + bi
            var orr = half_s * di
            var oii = -half_s * dr
            var wrs = Scalar[dt](wtr)
            var wis = Scalar[dt](wti)
            wr.unsafe_store(k, er + wrs * orr - wis * oii)
            wi.unsafe_store(k, ei + wrs * oii + wis * orr)
            var er2 = half_s * (br + ar)
            var ei2 = half_s * (bi - ai)
            var dr2 = br - ar
            var di2 = bi + ai
            var or2 = half_s * di2
            var oi2 = -half_s * dr2
            wr.unsafe_store(mk, er2 - wrs * or2 - wis * oi2)
            wi.unsafe_store(mk, ei2 - wrs * oi2 + wis * or2)
            k += 1
        if half % 2 == 0:
            var kc = half // 2
            var angle = -TWO_PI * Float64(kc) / Float64(n)
            var wrc = Scalar[dt](cos(angle))
            var wic = Scalar[dt](sin(angle))
            var ar = wr.unsafe_load(kc)
            var ai = wi.unsafe_load(kc)
            wr.unsafe_store(kc, ar + wrc * ai)
            wi.unsafe_store(kc, wic * ai)
        wr.unsafe_store(0, z0r + z0i)
        wi.unsafe_store(0, zero)
        wr.unsafe_store(half, z0r - z0i)
        wi.unsafe_store(half, zero)
        scatter_complex_line[dt](
            target, base_out, out_stride, half + 1, wr, wi, scale
        )
        if not cursor.advance():
            _ = out_cursor.advance()
            break
        _ = out_cursor.advance()
    keep_alive(a)
    keep_alive(target)
    keep_alive(re)
    keep_alive(im)


def _emit_interleaved[
    dt: DType
](
    mut target: NDArray,
    base_elem: Int,
    step: Int,
    zr: Pointer[Scalar[dt], MutUntrackedOrigin],
    zi: Pointer[Scalar[dt], MutUntrackedOrigin],
    half: Int,
    scale: Float64,
) raises:
    """Write ``2*half`` interleaved real samples with one scale factor."""
    if target.dtype().code == dtype_code_of_scalar[dt]():
        var ptr = target.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var factor = Scalar[dt](scale)
        for j in range(half):
            ptr.unsafe_store(
                base_elem + (2 * j) * step, zr.unsafe_load(j) * factor
            )
            ptr.unsafe_store(
                base_elem + (2 * j + 1) * step, zi.unsafe_load(j) * factor
            )
    else:
        for j in range(half):
            target.set_item(
                Float64(zr.unsafe_load(j)) * scale,
                base_elem + (2 * j) * step,
            )
            target.set_item(
                Float64(zi.unsafe_load(j)) * scale,
                base_elem + (2 * j + 1) * step,
            )


def _packed_inverse_loop[
    dt: DType
](
    a: NDArray,
    mut target: NDArray,
    axis: Int,
    n: Int,
    token: Int,
    conj_input: Bool,
    mut bins_re: NDArray,
    mut bins_im: NDArray,
    mut zr_a: NDArray,
    mut zi_a: NDArray,
    mut tw_r: NDArray,
    mut tw_i: NDArray,
    mut kernel: ComplexKernel,
) raises:
    """Rebuild the half-length sequence, invert at ``n/2``, interleave."""
    var xr = bins_re.data_ptr().unsafe_bitcast[Scalar[dt]]()
    var xi = bins_im.data_ptr().unsafe_bitcast[Scalar[dt]]()
    var zr = zr_a.data_ptr().unsafe_bitcast[Scalar[dt]]()
    var zi = zi_a.data_ptr().unsafe_bitcast[Scalar[dt]]()
    var tr = tw_r.data_ptr().unsafe_bitcast[Float64]()
    var ti = tw_i.data_ptr().unsafe_bitcast[Float64]()
    var half = n // 2
    var bins = half + 1
    var m = a.shape(axis)
    var count = m if m < bins else bins
    var in_stride = a.stride(axis)
    var out_step = target.stride(axis) // target.itemsize()
    var scale = 2.0 * norm_factor(n, token, True)
    var half_s = Scalar[dt](0.5)
    var cursor = LineIndex(a, axis)
    var out_cursor = LineIndex(target, axis)
    while True:
        var base_in = cursor.base(a)
        gather_line[dt](a, base_in, in_stride, count, bins, xr, xi)
        if conj_input:
            for k in range(count):
                xi.unsafe_store(k, -xi.unsafe_load(k))
        xi.unsafe_store(0, Scalar[dt](0.0))
        xi.unsafe_store(half, Scalar[dt](0.0))
        for k in range(half):
            var wtr = tr.unsafe_load(k)
            var wti = ti.unsafe_load(k)
            var xk_r = xr.unsafe_load(k)
            var xk_i = xi.unsafe_load(k)
            var mk = half - k
            var xm_r = xr.unsafe_load(mk)
            var xm_i = -xi.unsafe_load(mk)
            var er = half_s * (xk_r + xm_r)
            var ei = half_s * (xk_i + xm_i)
            var dr = xk_r - xm_r
            var di = xk_i - xm_i
            var wrs = Scalar[dt](wtr)
            var wis = Scalar[dt](wti)
            var orr = half_s * (dr * wrs + di * wis)
            var oii = half_s * (di * wrs - dr * wis)
            zr.unsafe_store(k, er - oii)
            zi.unsafe_store(k, ei + orr)
        kernel.run[dt](zr_a, zi_a)
        _emit_interleaved[dt](
            target,
            out_cursor.base(target) // target.itemsize(),
            out_step,
            zr,
            zi,
            half,
            scale,
        )
        if not cursor.advance():
            _ = out_cursor.advance()
            break
        _ = out_cursor.advance()
    keep_alive(a)
    keep_alive(target)
    keep_alive(bins_re)
    keep_alive(bins_im)
    keep_alive(zr_a)
    keep_alive(zi_a)


# ---------------------------------------------------------------------------
# Axis entry points
# ---------------------------------------------------------------------------


def _real_axis_shape(a: NDArray, axis: Int, n: Int, bins: Bool) -> List[Int]:
    var shape = List[Int]()
    for i in range(a.ndim()):
        if i == axis:
            shape.append(n // 2 + 1 if bins else n)
        else:
            shape.append(a.shape(i))
    return shape^


def _packed_forward_axis(
    a: NDArray,
    n: Int,
    axis: Int,
    token: Int,
    out_arg: Optional[NDArray],
    kernel_name: String,
) raises -> NDArray:
    """Packed even-length ``rfft`` axis driver."""
    var out_shape = _real_axis_shape(a, axis, n, True)
    var natural = complex_result_code(a.dtype().code)
    var out_opt = validate_out(out_arg, out_shape, natural, kernel_name)
    var target = out_opt.value() if out_opt else allocate_like(
        a, out_shape, natural
    )
    if a.size() > 0:
        var code = compute_code(a.dtype().code)
        var desc = DTypeDesc(code)
        var re = empty(List[Int](length=1, fill=n), desc)
        var im = empty(List[Int](length=1, fill=n), desc)
        var half = n // 2
        var tw_len = (half - 1) // 2 + 1
        var f64 = DTypeDesc(DTypeCode.FLOAT64)
        var tw_r = empty(List[Int](length=1, fill=tw_len), f64)
        var tw_i = empty(List[Int](length=1, fill=tw_len), f64)
        _fill_packed_twiddles(n, tw_len, tw_r, tw_i)
        if code == DTypeCode.FLOAT32:
            var kernel = ComplexKernel(half, DTypeCode.FLOAT32, False)
            _packed_forward_loop[DType.float32](
                a, target, axis, n, token, re, im, tw_r, tw_i, kernel
            )
        else:
            var kernel = ComplexKernel(half, DTypeCode.FLOAT64, False)
            _packed_forward_loop[DType.float64](
                a, target, axis, n, token, re, im, tw_r, tw_i, kernel
            )
    return target


def _packed_inverse_axis(
    a: NDArray,
    n: Int,
    axis: Int,
    token: Int,
    conj_input: Bool,
    out_arg: Optional[NDArray],
    kernel_name: String,
) raises -> NDArray:
    """Packed even-length ``irfft``/``hfft`` axis driver."""
    var out_shape = _real_axis_shape(a, axis, n, False)
    var natural = real_result_code(a.dtype().code)
    var out_opt = validate_out(out_arg, out_shape, natural, kernel_name)
    var target = out_opt.value() if out_opt else allocate_like(
        a, out_shape, natural
    )
    if a.size() > 0:
        var code = compute_code(a.dtype().code)
        var desc = DTypeDesc(code)
        var half = n // 2
        var bins_re = zeros(List[Int](length=1, fill=half + 1), desc)
        var bins_im = zeros(List[Int](length=1, fill=half + 1), desc)
        var zr = empty(List[Int](length=1, fill=half), desc)
        var zi = empty(List[Int](length=1, fill=half), desc)
        var f64 = DTypeDesc(DTypeCode.FLOAT64)
        var tw_r = empty(List[Int](length=1, fill=half), f64)
        var tw_i = empty(List[Int](length=1, fill=half), f64)
        _fill_packed_twiddles(n, half, tw_r, tw_i)
        if code == DTypeCode.FLOAT32:
            var kernel = ComplexKernel(half, DTypeCode.FLOAT32, True)
            _packed_inverse_loop[DType.float32](
                a,
                target,
                axis,
                n,
                token,
                conj_input,
                bins_re,
                bins_im,
                zr,
                zi,
                tw_r,
                tw_i,
                kernel,
            )
        else:
            var kernel = ComplexKernel(half, DTypeCode.FLOAT64, True)
            _packed_inverse_loop[DType.float64](
                a,
                target,
                axis,
                n,
                token,
                conj_input,
                bins_re,
                bins_im,
                zr,
                zi,
                tw_r,
                tw_i,
                kernel,
            )
    return target


def execute_real_axis(
    a: NDArray,
    n: Int,
    axis: Int,
    token: Int,
    inverse: Bool,
    out_arg: Optional[NDArray] = None,
    kernel_name: String = "rfft_n_even",
    conj_input: Bool = False,
) raises -> NDArray:
    """Transform all lines of ``a`` along ``axis`` with the real engine.

    Even ``n`` uses the packed half-length kernel; odd ``n`` keeps the
    full-complex fallback.  ``axis`` must already be normalized.
    """
    if n < 1:
        bad_n(n)
    if inverse:
        if n % 2 != 0:
            return _inverse_real_axis(
                a, n, axis, token, conj_input, out_arg, kernel_name
            )
        return _packed_inverse_axis(
            a, n, axis, token, conj_input, out_arg, kernel_name
        )
    if n % 2 != 0:
        return execute_axis(
            a, n, axis, False, token, True, out_arg, kernel_name
        )
    return _packed_forward_axis(a, n, axis, token, out_arg, kernel_name)


def _inverse_real_axis(
    a: NDArray,
    n: Int,
    axis: Int,
    token: Int,
    conj_input: Bool,
    out_array: Optional[NDArray],
    kernel_name: String = "irfft",
) raises -> NDArray:
    """Odd-length full-spectrum ``irfft``/``hfft`` driver."""
    if n < 1:
        bad_n(n)
    var out_shape = _real_axis_shape(a, axis, n, False)
    var natural = real_result_code(a.dtype().code)
    var out_opt = validate_out(out_array, out_shape, natural, kernel_name)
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
    return execute_real_axis(
        a, n_eff, ax, token, False, out_array, rfft_kernel_name(n_eff)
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
    return execute_real_axis(a, n_eff, ax, token, True, out_array, "irfft")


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
    return execute_real_axis(
        a, n_eff, ax, token, True, out_array, "irfft", True
    )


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
    var out_shape = _real_axis_shape(a, ax, n_eff, True)
    var natural = complex_result_code(a.dtype().code)
    var out_opt = validate_out(
        out_array, out_shape, natural, rfft_kernel_name(n_eff)
    )
    var spectrum = execute_real_axis(
        a, n_eff, ax, token, False, None, rfft_kernel_name(n_eff)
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
