"""Step 17 (FFT-1) gate: one-dimensional complex and real transforms.

Every check compares the engine against an in-test ``O(n^2)`` direct DFT, so
these tests never depend on the fixture pipeline.
"""

from std.collections import List
from std.math import cos, pi, sin, sqrt
from std.testing import assert_equal, assert_true, TestSuite

from mojito.array import NDArray, empty, zeros
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.scalar import ComplexSIMD
from mojito import fft


# ---------------------------------------------------------------------------
# Deterministic inputs and comparison helpers
# ---------------------------------------------------------------------------


def _real_array(n: Int) raises -> NDArray:
    var a = empty(List[Int](length=1, fill=n), DTypeDesc(DTypeCode.FLOAT64))
    for i in range(n):
        a.set_item(sin(Float64(i) * 0.37 + 0.11), i)
    return a


def _complex_array(n: Int) raises -> NDArray:
    var a = empty(List[Int](length=1, fill=n), DTypeDesc(DTypeCode.COMPLEX128))
    for i in range(n):
        a.set_item(
            ComplexSIMD[DType.float64, 1](
                cos(Float64(i) * 0.3 + 0.2), sin(Float64(i) * 0.9 + 0.4)
            ),
            i,
        )
    return a


def _cabs(value: ComplexSIMD[DType.float64, 1]) -> Float64:
    return sqrt(value.re * value.re + value.im * value.im)


def _assert_close_complex(
    actual: NDArray,
    expected: NDArray,
    rtol: Float64,
    atol: Float64,
    label: String,
) raises:
    assert_equal(actual.size(), expected.size(), label)
    for i in range(expected.size()):
        var got = actual.item(i).as_complex128()
        var want = expected.item(i).as_complex128()
        var error = _cabs(
            ComplexSIMD[DType.float64, 1](got.re - want.re, got.im - want.im)
        )
        assert_true(error <= atol + rtol * _cabs(want), label)
        _ = i


def _assert_close_real(
    actual: NDArray,
    expected: NDArray,
    rtol: Float64,
    atol: Float64,
    label: String,
) raises:
    assert_equal(actual.size(), expected.size(), label)
    for i in range(expected.size()):
        var got = actual.item(i).as_float64()
        var want = expected.item(i).as_float64()
        assert_true(abs(got - want) <= atol + rtol * abs(want), label)


def _direct_dft(a: NDArray, inverse: Bool, norm: Int) raises -> NDArray:
    """``O(n^2)`` complex DFT of a 1-D array with NumPy normalization."""
    var n = a.shape(0)
    var out = empty(
        List[Int](length=1, fill=n), DTypeDesc(DTypeCode.COMPLEX128)
    )
    var sign = 1.0 if inverse else -1.0
    var factor = 1.0
    if norm == 1:
        factor = 1.0 / sqrt(Float64(n))
    elif (norm == 0 and inverse) or (norm == 2 and not inverse):
        factor = 1.0 / Float64(n)
    for k in range(n):
        var sum_re = 0.0
        var sum_im = 0.0
        for j in range(n):
            var value = a.item(j).as_complex128()
            var angle = sign * 2.0 * pi * Float64(j) * Float64(k) / Float64(n)
            var c = cos(angle)
            var s = sin(angle)
            sum_re += value.re * c - value.im * s
            sum_im += value.re * s + value.im * c
        out.set_item(
            ComplexSIMD[DType.float64, 1](sum_re * factor, sum_im * factor), k
        )
    return out


def _direct_dft_real(a: NDArray, inverse: Bool, norm: Int) raises -> NDArray:
    var n = a.shape(0)
    var work = empty(
        List[Int](length=1, fill=n), DTypeDesc(DTypeCode.COMPLEX128)
    )
    for i in range(n):
        work.set_item(
            ComplexSIMD[DType.float64, 1](a.item(i).as_float64(), 0.0), i
        )
    return _direct_dft(work, inverse, norm)


# ---------------------------------------------------------------------------
# NumPy ``norm=`` tokens used by the direct reference
# ---------------------------------------------------------------------------

comptime BACKWARD = 0
comptime ORTHO = 1
comptime FORWARD = 2


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_impulse_and_constant() raises:
    # The impulse must be a true delta: ``empty`` leaves the other taps
    # uninitialized (visible under ASan's poison fill), so use ``zeros``.
    var impulse = zeros(
        List[Int](length=1, fill=4), DTypeDesc(DTypeCode.FLOAT64)
    )
    impulse.set_item(1.0, 0)
    var spectrum = fft.fft(impulse)
    for i in range(4):
        var value = spectrum.item(i).as_complex128()
        assert_true(abs(value.re - 1.0) < 1e-15)
        assert_true(abs(value.im) < 1e-15)

    var ones = empty(List[Int](length=1, fill=5), DTypeDesc(DTypeCode.FLOAT64))
    for i in range(5):
        ones.set_item(1.0, i)
    var dc = fft.fft(ones)
    var first = dc.item(0).as_complex128()
    assert_true(abs(first.re - 5.0) < 1e-14)
    for i in range(1, 5):
        var value = dc.item(i).as_complex128()
        assert_true(_cabs(value) < 1e-14)


def test_direct_dft_small_lengths() raises:
    for n in range(1, 13):
        var real_input = _real_array(n)
        var complex_input = _complex_array(n)
        _assert_close_complex(
            fft.fft(real_input),
            _direct_dft_real(real_input, False, BACKWARD),
            1e-11,
            1e-12,
            String("fft real n=", n),
        )
        _assert_close_complex(
            fft.fft(complex_input),
            _direct_dft(complex_input, False, BACKWARD),
            1e-11,
            1e-12,
            String("fft complex n=", n),
        )
        _assert_close_complex(
            fft.ifft(complex_input),
            _direct_dft(complex_input, True, BACKWARD),
            1e-11,
            1e-12,
            String("ifft n=", n),
        )
        _assert_close_complex(
            fft.fft(complex_input, norm="ortho"),
            _direct_dft(complex_input, False, ORTHO),
            1e-11,
            1e-12,
            String("fft ortho n=", n),
        )
        _assert_close_complex(
            fft.fft(complex_input, norm="forward"),
            _direct_dft(complex_input, False, FORWARD),
            1e-11,
            1e-12,
            String("fft forward n=", n),
        )
        _assert_close_complex(
            fft.ifft(complex_input, norm="forward"),
            _direct_dft(complex_input, True, FORWARD),
            1e-11,
            1e-12,
            String("ifft forward n=", n),
        )


def test_bluestein_prime_lengths() raises:
    var sizes: List[Int] = [13, 17, 19, 23, 29, 31, 37, 41, 64, 97, 100]
    for n in sizes:
        var input = _complex_array(n)
        _assert_close_complex(
            fft.fft(input),
            _direct_dft(input, False, BACKWARD),
            1e-10,
            1e-11,
            String("prime fft n=", n),
        )
        _assert_close_complex(
            fft.ifft(input),
            _direct_dft(input, True, BACKWARD),
            1e-10,
            1e-11,
            String("prime ifft n=", n),
        )


def test_crop_and_pad() raises:
    var input = _real_array(8)
    var cropped = empty(
        List[Int](length=1, fill=5), DTypeDesc(DTypeCode.FLOAT64)
    )
    for i in range(5):
        cropped.set_item(input.item(i).as_float64(), i)
    _assert_close_complex(
        fft.fft(input, n=5),
        _direct_dft_real(cropped, False, BACKWARD),
        1e-12,
        1e-12,
        "crop n=5",
    )
    var padded = empty(
        List[Int](length=1, fill=9), DTypeDesc(DTypeCode.FLOAT64)
    )
    for i in range(8):
        padded.set_item(input.item(i).as_float64(), i)
    padded.set_item(0.0, 8)
    _assert_close_complex(
        fft.fft(input, n=9),
        _direct_dft_real(padded, False, BACKWARD),
        1e-12,
        1e-12,
        "pad n=9",
    )


def test_rfft_matches_complex_bins() raises:
    for n in range(1, 18):
        var input = _real_array(n)
        var full = fft.fft(input)
        var bins = fft.rfft(input)
        assert_equal(bins.shape(0), n // 2 + 1, String("rfft bins n=", n))
        for k in range(bins.shape(0)):
            var got = bins.item(k).as_complex128()
            var want = full.item(k).as_complex128()
            assert_true(
                _cabs(
                    ComplexSIMD[DType.float64, 1](
                        got.re - want.re, got.im - want.im
                    )
                )
                < 1e-12
            )


def test_rfft_irfft_roundtrip() raises:
    for n in range(1, 25):
        var input = _real_array(n)
        var rebuilt = fft.irfft(fft.rfft(input), n=n)
        _assert_close_real(
            rebuilt, input, 1e-11, 1e-12, String("irfft roundtrip n=", n)
        )


def test_hfft_ihfft_identities() raises:
    for n in range(2, 20):
        var input = _real_array(n)
        var spectrum = fft.rfft(input)
        # ``ihfft`` is the conjugate of a truncated forward ``rfft``, scaled.
        var inverse_bins = fft.ihfft(input)
        assert_equal(inverse_bins.shape(0), spectrum.shape(0))
        for k in range(inverse_bins.shape(0)):
            var got = inverse_bins.item(k).as_complex128()
            var want = spectrum.item(k).as_complex128()
            var expected_re = want.re / Float64(n)
            var expected_im = -want.im / Float64(n)
            assert_true(
                abs(got.re - expected_re) + abs(got.im - expected_im) < 1e-11,
                String("ihfft vs conj(rfft)/n n=", n),
            )
        # ``hfft`` is the inverse of ``ihfft`` (and vice versa).
        var rebuilt = fft.hfft(inverse_bins, n=n)
        for i in range(n):
            var got = rebuilt.item(i).as_float64()
            var want = input.item(i).as_float64()
            assert_true(
                abs(got - want) <= 1e-11 + 1e-11 * abs(want),
                String("hfft(ihfft(x)) n=", n),
            )
        var roundtrip = fft.ihfft(fft.hfft(spectrum, n=n), n=n)
        assert_equal(roundtrip.shape(0), spectrum.shape(0))
        for k in range(roundtrip.shape(0)):
            var got = roundtrip.item(k).as_complex128()
            var want = spectrum.item(k).as_complex128()
            assert_true(
                abs(got.re - want.re) + abs(got.im - want.im) < 1e-11,
                String("ihfft(hfft(a)) n=", n),
            )
        # ``hfft(rfft(x))`` is the time-reversed signal scaled by ``n``.
        var reversed_signal = fft.hfft(spectrum, n=n)
        for i in range(n):
            var got = reversed_signal.item(i).as_float64()
            var want = input.item((n - i) % n).as_float64() * Float64(n)
            assert_true(
                abs(got - want) <= 1e-10 + 1e-10 * abs(want),
                String("hfft(rfft(x)) reversal n=", n),
            )


def test_axis_2d() raises:
    var shape = List[Int]()
    shape.append(3)
    shape.append(4)
    var a = empty(shape, DTypeDesc(DTypeCode.FLOAT64))
    for i in range(3):
        for j in range(4):
            a.set_item(sin(Float64(i) * 0.4 + Float64(j) * 0.9 + 0.3), i, j)

    var along0 = fft.fft(a, axis=0)
    for column in range(4):
        var line = empty(
            List[Int](length=1, fill=3), DTypeDesc(DTypeCode.FLOAT64)
        )
        for row in range(3):
            line.set_item(a.item(row, column).as_float64(), row)
        var expected = _direct_dft_real(line, False, BACKWARD)
        for row in range(3):
            var got = along0.item(row, column).as_complex128()
            var want = expected.item(row).as_complex128()
            assert_true(
                _cabs(
                    ComplexSIMD[DType.float64, 1](
                        got.re - want.re, got.im - want.im
                    )
                )
                < 1e-11
            )

    var along1 = fft.fft(a, axis=1)
    for row in range(3):
        var line = empty(
            List[Int](length=1, fill=4), DTypeDesc(DTypeCode.FLOAT64)
        )
        for column in range(4):
            line.set_item(a.item(row, column).as_float64(), column)
        var expected = _direct_dft_real(line, False, BACKWARD)
        for column in range(4):
            var got = along1.item(row, column).as_complex128()
            var want = expected.item(column).as_complex128()
            assert_true(
                _cabs(
                    ComplexSIMD[DType.float64, 1](
                        got.re - want.re, got.im - want.im
                    )
                )
                < 1e-11
            )


def test_out_aliasing() raises:
    var a = _real_array(6)
    var z = fft.fft(a)
    var reference = fft.fft(z.copy())
    var returned = fft.fft(z, out_array=z)
    for i in range(z.size()):
        var got = z.item(i).as_complex128()
        var want = reference.item(i).as_complex128()
        assert_true(
            _cabs(
                ComplexSIMD[DType.float64, 1](
                    got.re - want.re, got.im - want.im
                )
            )
            < 1e-12
        )
        var alias = returned.item(i).as_complex128()
        assert_true(abs(alias.re - want.re) + abs(alias.im - want.im) < 1e-12)


def test_transposed_input() raises:
    var a = _real_array(6).reshape(_shape_2x3())
    var transposed = a.transpose()
    var contiguous = transposed.copy()
    var got = fft.fft(transposed, axis=0)
    var want = fft.fft(contiguous, axis=0)
    _assert_close_complex(got, want, 0.0, 0.0, "transposed axis 0")
    var got1 = fft.fft(transposed, axis=1)
    var want1 = fft.fft(contiguous, axis=1)
    _assert_close_complex(got1, want1, 0.0, 0.0, "transposed axis 1")


def _shape_2x3() -> List[Int]:
    var shape = List[Int]()
    shape.append(2)
    shape.append(3)
    return shape^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
