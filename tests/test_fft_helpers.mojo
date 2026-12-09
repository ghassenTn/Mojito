"""Step 17 (FFT-1) gate: ``fftshift``/``ifftshift`` and frequency helpers.

All expectations are the NumPy 2.5.5 values probed from the authoritative
oracle venv; the shifts are element permutations and the frequencies follow
NumPy's integer-bin-times-``val`` construction order.
"""

from std.collections import List
from std.testing import assert_equal, assert_true, TestSuite

from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito import fft


# ---------------------------------------------------------------------------
# Construction and comparison helpers
# ---------------------------------------------------------------------------


def _ints(imm values: List[Int]) raises -> NDArray:
    var a = empty(
        List[Int](length=1, fill=len(values)), DTypeDesc(DTypeCode.INT64)
    )
    for i in range(len(values)):
        a.set_item(values[i], i)
    return a


def _grid(rows: Int, cols: Int) raises -> NDArray:
    var shape: List[Int] = [rows, cols]
    var a = empty(shape, DTypeDesc(DTypeCode.INT64))
    for i in range(rows):
        for j in range(cols):
            a.set_item(i * cols + j, i, j)
    return a


def _assert_ints(imm a: NDArray, imm expected: List[Int], label: String) raises:
    assert_equal(a.size(), len(expected), label)
    for i in range(len(expected)):
        assert_equal(a.item(i).as_int64(), Int64(expected[i]), label)


def _assert_closes(
    imm a: NDArray, imm expected: List[Float64], rtol: Float64, label: String
) raises:
    assert_equal(a.size(), len(expected), label)
    for i in range(len(expected)):
        var got = a.item(i).as_float64()
        var want = expected[i]
        var error = abs(got - want)
        assert_true(error <= rtol + rtol * abs(want), label)


def _assert_raises(label: String, expected: String, message: String) raises:
    assert_equal(message, expected, label)


# ---------------------------------------------------------------------------
# Shifts
# ---------------------------------------------------------------------------


def test_shift_1d() raises:
    _assert_ints(
        fft.fftshift(_ints([0, 1, 2, 3, 4])), [3, 4, 0, 1, 2], "fftshift n=5"
    )
    _assert_ints(
        fft.fftshift(_ints([0, 1, 2, 3, 4, 5])),
        [3, 4, 5, 0, 1, 2],
        "fftshift n=6",
    )
    _assert_ints(
        fft.ifftshift(_ints([0, 1, 2, 3, 4])), [2, 3, 4, 0, 1], "ifftshift n=5"
    )
    _assert_ints(
        fft.ifftshift(_ints([0, 1, 2, 3, 4, 5])),
        [3, 4, 5, 0, 1, 2],
        "ifftshift n=6",
    )


def test_shift_roundtrip() raises:
    for n in range(0, 10):
        var base = empty(
            List[Int](length=1, fill=n), DTypeDesc(DTypeCode.INT64)
        )
        for i in range(n):
            base.set_item(i * 3 + 1, i)
        var forward = fft.fftshift(base)
        var back = fft.ifftshift(forward)
        for i in range(n):
            assert_equal(
                back.item(i).as_int64(),
                base.item(i).as_int64(),
                String("ifftshift(fftshift(x)) n=", n),
            )
        var reverse = fft.ifftshift(base)
        var again = fft.fftshift(reverse)
        for i in range(n):
            assert_equal(
                again.item(i).as_int64(),
                base.item(i).as_int64(),
                String("fftshift(ifftshift(x)) n=", n),
            )


def test_shift_2d_and_axes() raises:
    var grid = _grid(3, 4)
    _assert_ints(
        fft.fftshift(grid),
        [10, 11, 8, 9, 2, 3, 0, 1, 6, 7, 4, 5],
        "fftshift 3x4",
    )
    _assert_ints(
        fft.fftshift(grid, axes=0),
        [8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7],
        "fftshift axis 0",
    )
    var one_axis: List[Int] = [1]
    _assert_ints(
        fft.fftshift(grid, axes=one_axis),
        [2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9],
        "fftshift axis [1]",
    )
    var negative_axis: List[Int] = [-1]
    _assert_ints(
        fft.fftshift(grid, axes=negative_axis),
        [2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9],
        "fftshift axis [-1]",
    )
    # Duplicate axes accumulate their shifts, so a full period is a no-op.
    var duplicate: List[Int] = [0, 0]
    _assert_ints(
        fft.fftshift(grid, axes=duplicate),
        [4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3],
        "fftshift duplicate axes",
    )
    var forward = fft.fftshift(grid)
    var back = fft.ifftshift(forward)
    for i in range(3):
        for j in range(4):
            assert_equal(
                back.item(i, j).as_int64(),
                grid.item(i, j).as_int64(),
                String("2-D roundtrip at ", i, ",", j),
            )


def test_shift_layout_and_dtype() raises:
    # A transposed (F-order) input keeps its layout in the shifted result.
    var base = _grid(3, 2)
    var transposed = base.transpose()
    assert_true(transposed.flags_f(), "transposed prototype is F-order")
    var shifted = fft.fftshift(transposed)
    assert_true(shifted.flags_f(), "fftshift keeps F-order")
    var contiguous = transposed.copy()
    var expected = fft.fftshift(contiguous)
    for i in range(2):
        for j in range(3):
            assert_equal(
                shifted.item(i, j).as_int64(),
                expected.item(i, j).as_int64(),
                "F-order shift value",
            )
    for axis in range(2):
        assert_equal(shifted.stride(axis), transposed.stride(axis), "F strides")

    # Dtypes are preserved.
    var floats = empty(
        List[Int](length=1, fill=4), DTypeDesc(DTypeCode.FLOAT32)
    )
    for i in range(4):
        floats.set_item(Float64(i) + 0.5, i)
    var float_shifted = fft.fftshift(floats)
    assert_true(float_shifted.dtype().code == DTypeCode.FLOAT32, "dtype code")
    assert_equal(float_shifted.item(0).as_float64(), 2.5)
    assert_equal(float_shifted.item(2).as_float64(), 0.5)

    # Empty arrays are legal permutations.
    var empty_shape: List[Int] = [0, 3]
    var empties = empty(empty_shape, DTypeDesc(DTypeCode.FLOAT64))
    var empty_shifted = fft.fftshift(empties)
    assert_equal(empty_shifted.size(), 0)
    assert_equal(empty_shifted.ndim(), 2)
    assert_equal(empty_shifted.shape(0), 0)
    assert_equal(empty_shifted.shape(1), 3)


def test_shift_errors() raises:
    var zero_d = empty(List[Int](), DTypeDesc(DTypeCode.FLOAT64))
    var caught = False
    try:
        var _ = fft.fftshift(zero_d)
        assert_equal(zero_d.ndim(), 0)
    except e:
        caught = True
        _assert_raises(
            "fftshift 0-D",
            "ValueError: not enough values to unpack (expected 2, got 0)",
            String(e),
        )
    assert_true(caught, "fftshift 0-D must raise")
    caught = False
    try:
        var _ = fft.ifftshift(zero_d)
        assert_equal(zero_d.ndim(), 0)
    except e:
        caught = True
        _assert_raises(
            "ifftshift 0-D",
            "ValueError: not enough values to unpack (expected 2, got 0)",
            String(e),
        )
    assert_true(caught, "ifftshift 0-D must raise")

    var one_d = _ints([0, 1, 2, 3])
    caught = False
    try:
        var _ = fft.fftshift(one_d, axes=2)
        assert_equal(one_d.size(), 4)
    except e:
        caught = True
        _assert_raises(
            "fftshift bad axis",
            "IndexError: tuple index out of range",
            String(e),
        )
    assert_true(caught, "fftshift out-of-range axis must raise")
    caught = False
    try:
        var _ = fft.fftshift(one_d, axes=-2)
        assert_equal(one_d.size(), 4)
    except e:
        caught = True
        _assert_raises(
            "fftshift bad negative axis",
            "IndexError: tuple index out of range",
            String(e),
        )
    assert_true(caught, "fftshift out-of-range negative axis must raise")


# ---------------------------------------------------------------------------
# Frequencies
# ---------------------------------------------------------------------------


def test_fftfreq_values() raises:
    var eight = fft.fftfreq(8)
    assert_true(eight.dtype().code == DTypeCode.FLOAT64, "dtype code")
    assert_equal(eight.shape(0), 8)
    _assert_closes(
        eight,
        [
            0.0,
            0.125,
            0.25,
            0.375,
            -0.5,
            -0.375,
            -0.25,
            -0.125,
        ],
        0.0,
        "fftfreq(8)",
    )
    var nine = fft.fftfreq(9)
    _assert_closes(
        nine,
        [
            0.0,
            1.0 / 9.0,
            2.0 / 9.0,
            3.0 / 9.0,
            4.0 / 9.0,
            -4.0 / 9.0,
            -3.0 / 9.0,
            -2.0 / 9.0,
            -1.0 / 9.0,
        ],
        1e-15,
        "fftfreq(9)",
    )
    var five = fft.fftfreq(5, d=0.1)
    _assert_closes(five, [0.0, 2.0, 4.0, -4.0, -2.0], 1e-15, "fftfreq(5, 0.1)")


def test_rfftfreq_values() raises:
    var eight = fft.rfftfreq(8)
    assert_true(eight.dtype().code == DTypeCode.FLOAT64, "dtype code")
    assert_equal(eight.shape(0), 5)
    _assert_closes(
        eight, [0.0, 0.125, 0.25, 0.375, 0.5], 0.0, "rfftfreq(8)"
    )
    var nine = fft.rfftfreq(9)
    assert_equal(nine.shape(0), 5)
    _assert_closes(
        nine,
        [0.0, 1.0 / 9.0, 2.0 / 9.0, 3.0 / 9.0, 4.0 / 9.0],
        1e-15,
        "rfftfreq(9)",
    )
    # NumPy returns an empty array for a negative length.
    var negative = fft.rfftfreq(-3)
    assert_equal(negative.shape(0), 0)
    assert_true(negative.dtype().code == DTypeCode.FLOAT64, "dtype code")


def test_frequency_errors() raises:
    var caught = False
    try:
        var _ = fft.fftfreq(0)
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_raises(
            "fftfreq(0)",
            "ZeroDivisionError: division by zero",
            String(e),
        )
    assert_true(caught, "fftfreq(0) must raise")
    caught = False
    try:
        var _ = fft.rfftfreq(0)
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_raises(
            "rfftfreq(0)",
            "ZeroDivisionError: division by zero",
            String(e),
        )
    assert_true(caught, "rfftfreq(0) must raise")
    caught = False
    try:
        var _ = fft.fftfreq(5, d=0.0)
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_raises(
            "fftfreq d=0",
            "ZeroDivisionError: division by zero",
            String(e),
        )
    assert_true(caught, "fftfreq d=0 must raise")
    caught = False
    try:
        var _ = fft.fftfreq(-3)
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_raises(
            "fftfreq(-3)",
            "ValueError: negative dimensions are not allowed",
            String(e),
        )
    assert_true(caught, "fftfreq(-3) must raise")
    caught = False
    try:
        var _ = fft.fftfreq(-3, d=0.0)
        assert_true(False, "unreachable")
    except e:
        caught = True
        _assert_raises(
            "fftfreq(-3, d=0)",
            "ZeroDivisionError: division by zero",
            String(e),
        )
    assert_true(caught, "fftfreq(-3, d=0) must raise")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
