"""Step 17 (FFT-1) gate: algebraic properties, dtypes, layouts and windows."""

from std.collections import List
from std.math import cos, sin, sqrt
from std.testing import assert_equal, assert_true, TestSuite

from mojito.array import NDArray, empty
from mojito.casting import ORDER_F
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.scalar import ComplexSIMD
import mojito
from mojito import fft


# ---------------------------------------------------------------------------
# Construction and comparison helpers
# ---------------------------------------------------------------------------


def _real(n: Int, phase: Float64 = 0.0) raises -> NDArray:
    var a = empty(List[Int](length=1, fill=n), DTypeDesc(DTypeCode.FLOAT64))
    for i in range(n):
        a.set_item(sin(Float64(i) * 0.41 + phase), i)
    return a


def _complex(n: Int, phase: Float64 = 0.0) raises -> NDArray:
    var a = empty(List[Int](length=1, fill=n), DTypeDesc(DTypeCode.COMPLEX128))
    for i in range(n):
        a.set_item(
            ComplexSIMD[DType.float64, 1](
                cos(Float64(i) * 0.23 + phase),
                sin(Float64(i) * 0.67 + phase),
            ),
            i,
        )
    return a


def _cabs(value: ComplexSIMD[DType.float64, 1]) -> Float64:
    return sqrt(value.re * value.re + value.im * value.im)


def _assert_close_complex(
    imm actual: NDArray, imm expected: NDArray, tol: Float64, label: String
) raises:
    assert_equal(actual.size(), expected.size(), label)
    for i in range(expected.size()):
        var got = actual.item(i).as_complex128()
        var want = expected.item(i).as_complex128()
        var error = _cabs(
            ComplexSIMD[DType.float64, 1](got.re - want.re, got.im - want.im)
        )
        assert_true(error <= tol + tol * _cabs(want), label)


def _assert_close_real(
    imm actual: NDArray, imm expected: NDArray, tol: Float64, label: String
) raises:
    assert_equal(actual.size(), expected.size(), label)
    for i in range(expected.size()):
        var got = actual.item(i).as_float64()
        var want = expected.item(i).as_float64()
        assert_true(abs(got - want) <= tol + tol * abs(want), label)


# ---------------------------------------------------------------------------
# Algebra
# ---------------------------------------------------------------------------


def test_linearity() raises:
    for n in [7, 16, 31]:
        var a = _real(n, 0.1)
        var b = _real(n, 1.3)
        var summed = empty(
            List[Int](length=1, fill=n), DTypeDesc(DTypeCode.FLOAT64)
        )
        for i in range(n):
            summed.set_item(
                a.item(i).as_float64() + b.item(i).as_float64(), i
            )
        var fa = fft.fft(a)
        var fb = fft.fft(b)
        var fs = fft.fft(summed)
        for k in range(n):
            var got = fs.item(k).as_complex128()
            var want_a = fa.item(k).as_complex128()
            var want_b = fb.item(k).as_complex128()
            var error = _cabs(
                ComplexSIMD[DType.float64, 1](
                    got.re - (want_a.re + want_b.re),
                    got.im - (want_a.im + want_b.im),
                )
            )
            assert_true(error < 1e-13, String("fft linearity n=", n))
        var ia = fft.ifft(a)
        var ib = fft.ifft(b)
        var isum = fft.ifft(summed)
        for k in range(n):
            var got = isum.item(k).as_complex128()
            var want_a = ia.item(k).as_complex128()
            var want_b = ib.item(k).as_complex128()
            var error = _cabs(
                ComplexSIMD[DType.float64, 1](
                    got.re - (want_a.re + want_b.re),
                    got.im - (want_a.im + want_b.im),
                )
            )
            assert_true(error < 1e-13, String("ifft linearity n=", n))


def test_parseval() raises:
    for n in [5, 8, 17, 256, 1000, 1024]:
        var x = _real(n, 0.4)
        var spectrum = fft.fft(x)
        var time_energy = 0.0
        var freq_energy = 0.0
        for i in range(n):
            var value = x.item(i).as_float64()
            time_energy += value * value
        for k in range(n):
            var value = spectrum.item(k).as_complex128()
            freq_energy += value.re * value.re + value.im * value.im
        assert_true(
            abs(freq_energy / Float64(n) - time_energy)
            <= 1e-12 + 1e-12 * time_energy,
            String("Parseval backward n=", n),
        )
        var ortho = fft.fft(x, norm="ortho")
        freq_energy = 0.0
        for k in range(n):
            var value = ortho.item(k).as_complex128()
            freq_energy += value.re * value.re + value.im * value.im
        assert_true(
            abs(freq_energy - time_energy) <= 1e-12 + 1e-12 * time_energy,
            String("Parseval ortho n=", n),
        )


def test_shift_theorem() raises:
    """A circular time shift multiplies bin ``k`` by ``exp(-2*pi*i*k*s/n)``."""
    for n in [16, 231, 1000, 1024]:
        for shift in [1, n // 3]:
            var x = _real(n, 0.2)
            var shifted = empty(
                List[Int](length=1, fill=n), DTypeDesc(DTypeCode.FLOAT64)
            )
            for i in range(n):
                var source = (i - shift) % n
                if source < 0:
                    source += n
                shifted.set_item(x.item(source).as_float64(), i)
            var base = fft.fft(x)
            var moved = fft.fft(shifted)
            for k in range(n):
                var angle = -2.0 * 3.14159265358979323846 * Float64(k) * (
                    Float64(shift) / Float64(n)
                )
                var re = cos(angle)
                var im = sin(angle)
                var want = base.item(k).as_complex128()
                var expected = ComplexSIMD[DType.float64, 1](
                    want.re * re - want.im * im, want.re * im + want.im * re
                )
                var got = moved.item(k).as_complex128()
                var error = _cabs(
                    ComplexSIMD[DType.float64, 1](
                        got.re - expected.re, got.im - expected.im
                    )
                )
                var scale = _cabs(expected)
                assert_true(
                    error <= 1e-11 + 1e-11 * scale,
                    String("shift theorem n=", n, " s=", shift, " k=", k),
                )


def test_convolution_theorem() raises:
    for n in [6, 7, 12]:
        var x = _real(n, 0.2)
        var y = _real(n, 1.1)
        var fx = fft.fft(x)
        var fy = fft.fft(y)
        var product = empty(
            List[Int](length=1, fill=n), DTypeDesc(DTypeCode.COMPLEX128)
        )
        for k in range(n):
            var a = fx.item(k).as_complex128()
            var b = fy.item(k).as_complex128()
            product.set_item(
                ComplexSIMD[DType.float64, 1](
                    a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re
                ),
                k,
            )
        var conv = fft.ifft(product)
        for k in range(n):
            var expected = 0.0
            for j in range(n):
                var index = (k - j) % n
                if index < 0:
                    index += n
                expected += (
                    x.item(j).as_float64() * y.item(index).as_float64()
                )
            var value = conv.item(k).as_complex128()
            assert_true(
                abs(value.re - expected) <= 1e-12 + 1e-12 * abs(expected),
                String("circular convolution n=", n),
            )
            assert_true(abs(value.im) < 1e-12, "convolution imag")


def test_norm_roundtrips() raises:
    var x = _complex(9, 0.3)
    var plain = fft.ifft(fft.fft(x))
    _assert_close_complex(plain, x, 1e-13, "ifft(fft(x))")
    var ortho = fft.ifft(fft.fft(x, norm="ortho"), norm="ortho")
    _assert_close_complex(ortho, x, 1e-13, "ortho roundtrip")
    var forward = fft.ifft(fft.fft(x, norm="forward"), norm="forward")
    _assert_close_complex(forward, x, 1e-13, "forward roundtrip")
    var scaled = fft.fft(x, norm="forward")
    var reference = fft.fft(x)
    for k in range(x.size()):
        var got = scaled.item(k).as_complex128()
        var want = reference.item(k).as_complex128()
        assert_true(
            _cabs(
                ComplexSIMD[DType.float64, 1](
                    got.re - want.re / 9.0, got.im - want.im / 9.0
                )
            )
            < 1e-14,
            "fft forward scale",
        )


# ---------------------------------------------------------------------------
# Dtypes and memory layout
# ---------------------------------------------------------------------------


def _empty_of(code: DTypeCode, n: Int) raises -> NDArray:
    return empty(List[Int](length=1, fill=n), DTypeDesc(code))


def test_dtype_table() raises:
    var f32 = _empty_of(DTypeCode.FLOAT32, 8)
    var f16 = _empty_of(DTypeCode.FLOAT16, 8)
    var i64 = _empty_of(DTypeCode.INT64, 8)
    var ui8 = _empty_of(DTypeCode.UINT8, 8)
    var c64 = _empty_of(DTypeCode.COMPLEX64, 8)
    var c128 = _empty_of(DTypeCode.COMPLEX128, 8)
    for i in range(8):
        f32.set_item(Float64(i) * 0.5, i)
        f16.set_item(Float64(i) * 0.5, i)
        i64.set_item(i - 3, i)
        ui8.set_item(i + 1, i)
        c64.set_item(ComplexSIMD[DType.float64, 1](Float64(i), Float64(-i)), i)
        c128.set_item(ComplexSIMD[DType.float64, 1](Float64(i), Float64(-i)), i)

    assert_true(fft.fft(f32).dtype().code == DTypeCode.COMPLEX64, "dtype code")
    assert_true(fft.fft(f16).dtype().code == DTypeCode.COMPLEX64, "dtype code")
    assert_true(fft.fft(i64).dtype().code == DTypeCode.COMPLEX128, "dtype code")
    assert_true(fft.fft(ui8).dtype().code == DTypeCode.COMPLEX128, "dtype code")
    assert_true(fft.fft(c64).dtype().code == DTypeCode.COMPLEX64, "dtype code")
    assert_true(fft.fft(c128).dtype().code == DTypeCode.COMPLEX128, "dtype code")
    assert_true(fft.ifft(i64).dtype().code == DTypeCode.COMPLEX128, "dtype code")
    assert_true(fft.rfft(f32).dtype().code == DTypeCode.COMPLEX64, "dtype code")
    assert_true(fft.rfft(f16).dtype().code == DTypeCode.COMPLEX64, "dtype code")
    assert_true(fft.rfft(ui8).dtype().code == DTypeCode.COMPLEX128, "dtype code")
    assert_true(fft.irfft(fft.rfft(f32), n=8).dtype().code == DTypeCode.FLOAT32, "dtype code")
    assert_true(fft.irfft(f16).dtype().code == DTypeCode.FLOAT16, "dtype code")
    assert_true(fft.hfft(f16).dtype().code == DTypeCode.FLOAT16, "dtype code")
    assert_true(fft.ihfft(f16).dtype().code == DTypeCode.COMPLEX64, "dtype code")
    assert_true(fft.hfft(fft.rfft(f32), n=8).dtype().code == DTypeCode.FLOAT32, "dtype code")

    # A float16 round trip stays in the half-precision family.
    var half_back = fft.irfft(fft.rfft(f16), n=8)
    for i in range(8):
        assert_true(
            abs(
                half_back.item(i).as_float64()
                - Float64(i) * 0.5
            )
            <= 1e-2,
            "float16 round trip",
        )


def _shape_3x4() -> List[Int]:
    var shape: List[Int] = [3, 4]
    return shape^


def test_f_order_layout() raises:
    var c_grid = empty(_shape_3x4(), DTypeDesc(DTypeCode.FLOAT64))
    var f_transposed = empty(
        _shape_3x4(), DTypeDesc(DTypeCode.FLOAT64), ORDER_F
    )
    for i in range(3):
        for j in range(4):
            var value = sin(Float64(i) * 0.5 + Float64(j) * 0.9)
            c_grid.set_item(value, i, j)
            f_transposed.set_item(value, i, j)
    assert_true(f_transposed.flags_f(), "prototype is F-order")
    var c_spectrum = fft.fft(c_grid)
    var f_spectrum = fft.fft(f_transposed)
    _assert_close_complex(f_spectrum, c_spectrum, 1e-14, "F-order fft")
    assert_true(f_spectrum.flags_f(), "fft output keeps F-order")
    assert_equal(f_spectrum.stride(0), 2 * f_transposed.stride(0))
    assert_equal(f_spectrum.stride(1), 2 * f_transposed.stride(1))

    var r_bins = fft.rfft(f_transposed)
    assert_equal(r_bins.shape(0), 3)
    assert_equal(r_bins.shape(1), 3)
    assert_true(r_bins.flags_f(), "rfft output keeps F-order")
    var c_bins = fft.rfft(c_grid)
    _assert_close_complex(r_bins, c_bins, 1e-14, "F-order rfft")

    var c_out = fft.fft(c_grid)
    assert_true(c_out.flags_c(), "C input yields C output")


# ---------------------------------------------------------------------------
# Windows and i0
# ---------------------------------------------------------------------------


def _assert_values(
    imm a: NDArray, imm expected: List[Float64], tol: Float64, label: String
) raises:
    assert_equal(a.size(), len(expected), label)
    assert_true(a.dtype().code == DTypeCode.FLOAT64, label)
    for i in range(len(expected)):
        var got = a.item(i).as_float64()
        assert_true(
            abs(got - expected[i]) <= tol + tol * abs(expected[i]),
            String(label, " at ", i),
        )


def test_window_values() raises:
    _assert_values(
        mojito.hanning(5), [0.0, 0.5, 1.0, 0.5, 0.0], 1e-15, "hanning(5)"
    )
    _assert_values(
        mojito.hamming(5),
        [0.08, 0.54, 1.0, 0.54, 0.08],
        1e-15,
        "hamming(5)",
    )
    _assert_values(
        mojito.blackman(5),
        [0.0, 0.34, 1.0, 0.34, 0.0],
        2e-16,
        "blackman(5)",
    )
    _assert_values(
        mojito.bartlett(5), [0.0, 0.5, 1.0, 0.5, 0.0], 1e-15, "bartlett(5)"
    )
    _assert_values(
        mojito.hanning(1), [1.0], 0.0, "hanning(1)"
    )
    var no_values: List[Float64] = []
    _assert_values(mojito.hanning(0), no_values, 0.0, "hanning(0)")
    _assert_values(mojito.kaiser(0, 5), no_values, 0.0, "kaiser(0)")
    _assert_values(
        mojito.kaiser(1, 14), [1.0], 0.0, "kaiser(1)"
    )
    _assert_values(
        mojito.kaiser(0.5, 5), [0.036710892271286676], 1e-14, "kaiser(0.5)"
    )
    # Symmetry for every window.
    for n in [4, 5, 9, 16]:
        for window in [
            mojito.hanning(n),
            mojito.hamming(n),
            mojito.blackman(n),
            mojito.bartlett(n),
            mojito.kaiser(n, 6.0),
        ]:
            for i in range(n):
                assert_true(
                    abs(
                        window.item(i).as_float64()
                        - window.item(n - 1 - i).as_float64()
                    )
                    <= 1e-15,
                    "window symmetry",
                )


def test_window_float_lengths_and_errors() raises:
    # Float lengths follow ``arange(1-M, M, 2)`` exactly.
    _assert_values(
        mojito.hanning(2.5), [0.0, 0.75], 1e-15, "hanning(2.5)"
    )
    _assert_values(mojito.hanning(1.5), [0.0], 1e-15, "hanning(1.5)")
    _assert_values(mojito.hamming(2.5), [0.08, 0.77], 1e-15, "hamming(2.5)")
    _assert_values(
        mojito.bartlett(2.5), [0.0, 2.0 / 3.0], 1e-15, "bartlett(2.5)"
    )
    var no_values: List[Float64] = []
    _assert_values(mojito.kaiser(-3.0, 5.0), no_values, 0.0, "kaiser(-3.0)")

    var zero = 0.0
    var infinite = 1.0 / zero
    var not_a_number = infinite - infinite

    var caught = False
    try:
        var _ = mojito.hanning(infinite)
        assert_true(False, "unreachable")
    except e:
        caught = True
        assert_equal(
            String(e), "ValueError: Maximum allowed size exceeded", "hanning inf"
        )
    assert_true(caught, "hanning(inf) must raise")
    caught = False
    try:
        var _ = mojito.kaiser(infinite, 5.0)
        assert_true(False, "unreachable")
    except e:
        caught = True
        assert_equal(
            String(e), "ValueError: Maximum allowed size exceeded", "kaiser inf"
        )
    assert_true(caught, "kaiser(inf) must raise")
    caught = False
    try:
        var _ = mojito.hanning(not_a_number)
        assert_true(False, "unreachable")
    except e:
        caught = True
        assert_equal(
            String(e),
            "ValueError: arange: cannot compute length",
            "hanning nan",
        )
    assert_true(caught, "hanning(nan) must raise")
    caught = False
    try:
        var _ = mojito.kaiser(not_a_number, 5.0)
        assert_true(False, "unreachable")
    except e:
        caught = True
        assert_equal(
            String(e),
            "ValueError: arange: cannot compute length",
            "kaiser nan",
        )
    assert_true(caught, "kaiser(nan) must raise")
    # ``-inf`` is below 1, so it returns an empty window.
    var minus_infinite = -infinite
    assert_equal(mojito.hanning(minus_infinite).size(), 0)
    # Nonsense args keep NaN propagation from ``sqrt``.
    var kaiser55 = mojito.kaiser(5.5, 5)
    assert_equal(kaiser55.size(), 6)
    var last = kaiser55.item(5).as_float64()
    assert_true(last != last, "kaiser(5.5) tail is NaN")


def test_i0_values_and_dtypes() raises:
    var values = empty(List[Int](length=1, fill=6), DTypeDesc(DTypeCode.FLOAT64))
    var inputs: List[Float64] = [0.0, 1.0, 2.0, 8.0, 9.0, -3.0]
    for i in range(6):
        values.set_item(inputs[i], i)
    var result = mojito.i0(values)
    var expected: List[Float64] = [
        1.0,
        1.2660658777520082,
        2.279585302336067,
        427.56411572180474,
        1093.5883545113745,
        4.880792585865024,
    ]
    assert_true(result.dtype().code == DTypeCode.FLOAT64, "dtype code")
    for i in range(6):
        var got = result.item(i).as_float64()
        assert_true(
            abs(got - expected[i]) <= 1e-13 + 1e-13 * abs(expected[i]),
            String("i0(", inputs[i], ")"),
        )
    # Even symmetry and special values.
    var neg = empty(List[Int](length=1, fill=1), DTypeDesc(DTypeCode.FLOAT64))
    neg.set_item(-9.0, 0)
    var pos = empty(List[Int](length=1, fill=1), DTypeDesc(DTypeCode.FLOAT64))
    pos.set_item(9.0, 0)
    assert_true(
        abs(
            mojito.i0(neg).item(0).as_float64()
            - mojito.i0(pos).item(0).as_float64()
        )
        < 1e-9,
        "i0 even symmetry",
    )
    var inf_arr = empty(List[Int](length=1, fill=2), DTypeDesc(DTypeCode.FLOAT64))
    var zero = 0.0
    var infinite = 1.0 / zero
    inf_arr.set_item(infinite, 0)
    inf_arr.set_item(infinite - infinite, 1)
    var inf_result = mojito.i0(inf_arr)
    var inf_value = inf_result.item(0).as_float64()
    var nan_value = inf_result.item(1).as_float64()
    # NumPy's Cephes path also returns NaN for ``i0(inf)``.
    assert_true(inf_value != inf_value, "i0(inf) is NaN")
    assert_true(nan_value != nan_value, "i0(nan) is NaN")

    # Dtype preservation table.
    var f16 = empty(List[Int](length=1, fill=2), DTypeDesc(DTypeCode.FLOAT16))
    var f32 = empty(List[Int](length=1, fill=2), DTypeDesc(DTypeCode.FLOAT32))
    var i64 = empty(List[Int](length=1, fill=2), DTypeDesc(DTypeCode.INT64))
    var booleans = empty(List[Int](length=1, fill=2), DTypeDesc(DTypeCode.BOOL))
    for i in range(2):
        f16.set_item(Float64(i + 1), i)
        f32.set_item(Float64(i + 1), i)
        i64.set_item(i + 1, i)
        booleans.set_item(i == 0, i)
    assert_true(mojito.i0(f16).dtype().code == DTypeCode.FLOAT16, "dtype code")
    assert_true(mojito.i0(f32).dtype().code == DTypeCode.FLOAT32, "dtype code")
    assert_true(mojito.i0(i64).dtype().code == DTypeCode.FLOAT64, "dtype code")
    assert_true(mojito.i0(booleans).dtype().code == DTypeCode.FLOAT64, "dtype code")
    assert_true(
        abs(mojito.i0(f32).item(1).as_float64() - 2.279585302336067)
        < 1e-5,
        "i0 float32 value",
    )

    # Complex input is rejected with NumPy's exact text.
    var complex_input = _complex(2)
    var caught = False
    try:
        var _ = mojito.i0(complex_input)
        assert_true(False, "unreachable")
    except e:
        caught = True
        assert_equal(
            String(e),
            "TypeError: i0 not supported for complex values",
            "i0 complex",
        )
    assert_true(caught, "i0 complex input must raise")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
