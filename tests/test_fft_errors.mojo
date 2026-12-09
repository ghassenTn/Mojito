"""Step 17 (FFT-1) gate: NumPy-compatible error contracts.

Every message below was captured from NumPy 2.5.5 in the authoritative oracle
venv; Mojito prefixes the Python exception class name (``ValueError: ``,
``IndexError: `` ...), which is the project-wide convention.
"""

from std.collections import List
from std.testing import assert_equal, assert_true, TestSuite

from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.scalar import ComplexSIMD
from mojito import fft


def _real(n: Int) raises -> NDArray:
    var a = empty(List[Int](length=1, fill=n), DTypeDesc(DTypeCode.FLOAT64))
    for i in range(n):
        a.set_item(Float64(i) + 0.25, i)
    return a


def _complex(n: Int) raises -> NDArray:
    var a = empty(List[Int](length=1, fill=n), DTypeDesc(DTypeCode.COMPLEX128))
    for i in range(n):
        a.set_item(ComplexSIMD[DType.float64, 1](Float64(i), 0.5), i)
    return a


def _assert_message(label: String, expected: String, message: String) raises:
    assert_equal(message, expected, label)


def test_bad_norm() raises:
    var expected = (
        'ValueError: Invalid norm value bad; should be "backward", "ortho" or'
        ' "forward".'
    )
    var capital_expected = (
        'ValueError: Invalid norm value Backward; should be "backward",'
        ' "ortho" or "forward".'
    )
    var caught = False
    try:
        var _ = fft.fft(_real(4), norm="bad")
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message("fft bad norm", expected, String(e))
    assert_true(caught, "fft bad norm must raise")
    caught = False
    try:
        var _ = fft.rfft(_real(4), norm="Backward")
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message("rfft bad norm", capital_expected, String(e))
    assert_true(caught, "rfft bad norm must raise")
    caught = False
    try:
        var _ = fft.irfft(_complex(3), norm="")
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message(
            "irfft empty norm",
            (
                'ValueError: Invalid norm value ; should be "backward", "ortho"'
                ' or "forward".'
            ),
            String(e),
        )
    assert_true(caught, "irfft empty norm must raise")


def test_bad_length() raises:
    for n in [0, -1, -7]:
        var expected = String(
            "ValueError: Invalid number of FFT data points (", n, ") specified."
        )
        var caught = False
        try:
            var _ = fft.fft(_real(4), n=n)
            assert_true(False, "unreachable")
        except e:
            caught = True
            _assert_message(String("fft n=", n), expected, String(e))
        assert_true(caught, "fft bad n must raise")
        caught = False
        try:
            var _ = fft.ifft(_complex(4), n=n)
            assert_true(False, "unreachable")
        except e:
            caught = True
            _assert_message(String("ifft n=", n), expected, String(e))
        assert_true(caught, "ifft bad n must raise")
        caught = False
        try:
            var _ = fft.rfft(_real(4), n=n)
            assert_true(False, "unreachable")
        except e:
            caught = True
            _assert_message(String("rfft n=", n), expected, String(e))
        assert_true(caught, "rfft bad n must raise")
        caught = False
        try:
            var _ = fft.irfft(_complex(3), n=n)
            assert_true(False, "unreachable")
        except e:
            caught = True
            _assert_message(String("irfft n=", n), expected, String(e))
        assert_true(caught, "irfft bad n must raise")
        caught = False
        try:
            var _ = fft.hfft(_complex(3), n=n)
            assert_true(False, "unreachable")
        except e:
            caught = True
            _assert_message(String("hfft n=", n), expected, String(e))
        assert_true(caught, "hfft bad n must raise")
        caught = False
        try:
            var _ = fft.ihfft(_real(4), n=n)
            assert_true(False, "unreachable")
        except e:
            caught = True
            _assert_message(String("ihfft n=", n), expected, String(e))
        assert_true(caught, "ihfft bad n must raise")


def test_bad_axis() raises:
    var expected = "IndexError: tuple index out of range"
    for axis in [1, -2, 7]:
        var caught = False
        try:
            var _ = fft.fft(_real(4), axis=axis)
            assert_true(False, "unreachable")
        except e:
            caught = True
            _assert_message(String("fft axis=", axis), expected, String(e))
        assert_true(caught, "fft bad axis must raise")
        caught = False
        try:
            var _ = fft.irfft(_complex(3), axis=axis)
            assert_true(False, "unreachable")
        except e:
            caught = True
            _assert_message(String("irfft axis=", axis), expected, String(e))
        assert_true(caught, "irfft bad axis must raise")


def test_complex_input_real_transforms() raises:
    var even_expected = (
        "TypeError: ufunc 'rfft_n_even' not supported for the input types, and"
        " the inputs could not be safely coerced to any supported types"
        " according to the casting rule ''safe''"
    )
    var odd_expected = (
        "TypeError: ufunc 'rfft_n_odd' not supported for the input types, and"
        " the inputs could not be safely coerced to any supported types"
        " according to the casting rule ''safe''"
    )
    var caught = False
    try:
        var _ = fft.rfft(_complex(4))
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message("rfft complex even", even_expected, String(e))
    assert_true(caught, "rfft complex input must raise")
    caught = False
    try:
        var _ = fft.rfft(_complex(5))
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message("rfft complex odd", odd_expected, String(e))
    assert_true(caught, "rfft complex odd input must raise")
    caught = False
    try:
        var _ = fft.ihfft(_complex(4))
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message("ihfft complex", even_expected, String(e))
    assert_true(caught, "ihfft complex input must raise")
    caught = False
    try:
        var _ = fft.ihfft(_complex(5))
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message("ihfft complex odd", odd_expected, String(e))
    assert_true(caught, "ihfft complex odd input must raise")


def test_out_validation() raises:
    # Wrong shape (both rank and length variants).
    var wrong = empty(
        List[Int](length=1, fill=3), DTypeDesc(DTypeCode.COMPLEX128)
    )
    var caught = False
    try:
        var _ = fft.fft(_real(4), out_array=wrong)
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message(
            "out wrong shape",
            "ValueError: output array has wrong shape.",
            String(e),
        )
    assert_true(caught, "out wrong shape must raise")
    caught = False
    try:
        var _ = fft.fft(_real(4), n=4, out_array=wrong)
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message(
            "out wrong shape n=4",
            "ValueError: output array has wrong shape.",
            String(e),
        )
    assert_true(caught, "out wrong shape must raise")

    # Read-only destinations are rejected before any computation.
    var read_only = fft.fft(_real(4))
    read_only.setflags(writeable=False)
    caught = False
    try:
        var _ = fft.fft(_real(4), out_array=read_only)
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message(
            "out read-only",
            "ValueError: output array is read-only",
            String(e),
        )
    assert_true(caught, "read-only out must raise")

    # Same-kind casting: complex128 -> float64/int64 is rejected, complex64
    # (same-kind downcast) is accepted.
    var float_out = empty(
        List[Int](length=1, fill=4), DTypeDesc(DTypeCode.FLOAT64)
    )
    caught = False
    try:
        var _ = fft.fft(_real(4), out_array=float_out)
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message(
            "out float64 cast",
            (
                "UFuncTypeError: Cannot cast ufunc 'fft' output from "
                "dtype('complex128') to dtype('float64')"
                " with casting rule 'same_kind'"
            ),
            String(e),
        )
    assert_true(caught, "complex128 -> float64 out must raise")
    var int_out = empty(List[Int](length=1, fill=4), DTypeDesc(DTypeCode.INT64))
    caught = False
    try:
        var _ = fft.fft(_real(4), out_array=int_out)
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message(
            "out int64 cast",
            (
                "UFuncTypeError: Cannot cast ufunc 'fft' output from "
                "dtype('complex128') to dtype('int64')"
                " with casting rule 'same_kind'"
            ),
            String(e),
        )
    assert_true(caught, "complex128 -> int64 out must raise")
    var narrow = fft.fft(
        _real(4),
        out_array=empty(
            List[Int](length=1, fill=4), DTypeDesc(DTypeCode.COMPLEX64)
        ),
    )
    assert_true(narrow.dtype().code == DTypeCode.COMPLEX64, "complex64 out")


def test_zero_dimensional_inputs() raises:
    var zero_d = empty(List[Int](), DTypeDesc(DTypeCode.FLOAT64))
    var expected = "IndexError: tuple index out of range"
    var caught = False
    try:
        var _ = fft.fft(zero_d)
        assert_equal(zero_d.ndim(), 0)
    except e:
        caught = True
        _assert_message("fft 0-D", expected, String(e))
    assert_true(caught, "fft 0-D must raise")
    caught = False
    try:
        var _ = fft.rfft(zero_d)
        assert_equal(zero_d.ndim(), 0)
    except e:
        caught = True
        _assert_message("rfft 0-D", expected, String(e))
    assert_true(caught, "rfft 0-D must raise")
    caught = False
    try:
        var _ = fft.irfft(zero_d)
        assert_equal(zero_d.ndim(), 0)
    except e:
        caught = True
        _assert_message("irfft 0-D", expected, String(e))
    assert_true(caught, "irfft 0-D must raise")
    caught = False
    try:
        var _ = fft.hfft(zero_d)
        assert_equal(zero_d.ndim(), 0)
    except e:
        caught = True
        _assert_message("hfft 0-D", expected, String(e))
    assert_true(caught, "hfft 0-D must raise")
    caught = False
    try:
        var _ = fft.ihfft(zero_d)
        assert_equal(zero_d.ndim(), 0)
    except e:
        caught = True
        _assert_message("ihfft 0-D", expected, String(e))
    assert_true(caught, "ihfft 0-D must raise")


def test_helper_errors() raises:
    var expected = "IndexError: tuple index out of range"
    var zero_d = empty(List[Int](), DTypeDesc(DTypeCode.FLOAT64))
    var caught = False
    try:
        var _ = fft.fftshift(zero_d, axes=0)
        assert_equal(zero_d.ndim(), 0)
    except e:
        caught = True
        _assert_message("fftshift 0-D with axis", expected, String(e))
    assert_true(caught, "fftshift 0-D axis must raise")
    caught = False
    try:
        var _ = fft.ifftshift(_real(4), axes=2)
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message("ifftshift bad axis", expected, String(e))
    assert_true(caught, "ifftshift bad axis must raise")
    caught = False
    try:
        var _ = fft.fftfreq(0)
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message(
            "fftfreq(0)",
            "ZeroDivisionError: division by zero",
            String(e),
        )
    assert_true(caught, "fftfreq(0) must raise")
    caught = False
    try:
        var _ = fft.fftfreq(-1)
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_message(
            "fftfreq(-1)",
            "ValueError: negative dimensions are not allowed",
            String(e),
        )
    assert_true(caught, "fftfreq(-1) must raise")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
