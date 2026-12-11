"""V14 packed real-FFT properties (blueprint §5.3).

These tests cross-check the packed even-``n`` engine against the full complex
transform, verify ``irfft``/``hfft`` round-trips for even and odd lengths, and
exercise the N-D last-axis routing.  Golden NumPy comparisons live in
``step21.txt`` (see ``test_fft_fixtures.mojo``).
"""

from std.collections import List
from std.math import abs
from std.testing import assert_true, TestSuite

from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito import fft


def _real_line(n: Int) raises -> NDArray:
    var shape = List[Int](length=1, fill=n)
    var a = empty(shape, DTypeDesc(DTypeCode.FLOAT64))
    for i in range(n):
        var value = Float64(((i * 37) % 101) - 50) * 0.25
        a.set_item(value, i)
    return a^


def test_rfft_matches_full_fft() raises:
    var lengths = List[Int](length=14, fill=0)
    lengths[0] = 2
    lengths[1] = 3
    lengths[2] = 4
    lengths[3] = 5
    lengths[4] = 6
    lengths[5] = 8
    lengths[6] = 10
    lengths[7] = 12
    lengths[8] = 15
    lengths[9] = 100
    lengths[10] = 120
    lengths[11] = 300
    lengths[12] = 1000
    lengths[13] = 1001
    for index in range(len(lengths)):
        var n = lengths[index]
        var x = _real_line(n)
        var packed = fft.rfft(x)
        var full = fft.fft(x)
        var bins = n // 2 + 1
        assert_true(packed.size() == bins, "rfft bin count")
        for k in range(bins):
            var a = packed.item(k).as_complex128()
            var b = full.item(k).as_complex128()
            var scale = abs(b.re) + abs(b.im) + 1.0
            assert_true(
                abs(a.re - b.re) <= 1e-10 * scale
                and abs(a.im - b.im) <= 1e-10 * scale,
                String("rfft[", k, "] mismatch at n=", n),
            )


def test_irfft_roundtrip() raises:
    var lengths = List[Int](length=8, fill=0)
    lengths[0] = 2
    lengths[1] = 4
    lengths[2] = 6
    lengths[3] = 10
    lengths[4] = 12
    lengths[5] = 1000
    lengths[6] = 1001
    lengths[7] = 1009
    for index in range(len(lengths)):
        var n = lengths[index]
        var x = _real_line(n)
        var roundtrip = fft.irfft(fft.rfft(x), n)
        assert_true(roundtrip.size() == n, "irfft size")
        for i in range(n):
            var got = roundtrip.item(i).as_float64()
            var want = x.item(i).as_float64()
            assert_true(
                abs(got - want) <= 1e-10 * (abs(want) + 1.0),
                String("irfft roundtrip mismatch at n=", n, " i=", i),
            )


def test_hfft_ihfft_roundtrip() raises:
    var hfft_lengths = List[Int]()
    hfft_lengths.append(8)
    hfft_lengths.append(10)
    hfft_lengths.append(12)
    hfft_lengths.append(15)
    hfft_lengths.append(1000)
    for length_index in range(len(hfft_lengths)):
        var n = hfft_lengths[length_index]
        var x = _real_line(n)
        var roundtrip = fft.hfft(fft.ihfft(x), n)
        assert_true(roundtrip.size() == n, "hfft size")
        for i in range(n):
            var got = roundtrip.item(i).as_float64()
            var want = x.item(i).as_float64()
            assert_true(
                abs(got - want) <= 1e-10 * (abs(want) + 1.0),
                String("hfft roundtrip mismatch at n=", n, " i=", i),
            )


def test_rfft2_matches_fft2() raises:
    var rows_list = List[Int](length=4, fill=0)
    rows_list[0] = 3
    rows_list[1] = 4
    rows_list[2] = 5
    rows_list[3] = 64
    var cols_list = List[Int](length=4, fill=0)
    cols_list[0] = 4
    cols_list[1] = 6
    cols_list[2] = 8
    cols_list[3] = 64
    for shape_index in range(4):
        var rows = rows_list[shape_index]
        var cols = cols_list[shape_index]
        var shape = List[Int](length=2, fill=0)
        shape[0] = rows
        shape[1] = cols
        var a = empty(shape, DTypeDesc(DTypeCode.FLOAT64))
        for i in range(rows):
            for j in range(cols):
                a.set_item(Float64(((i * 17 + j * 13) % 71) - 35) * 0.5, i, j)
        var packed = fft.rfft2(a)
        var full = fft.fft2(a)
        var bins = cols // 2 + 1
        for i in range(rows):
            for k in range(bins):
                var got = packed.item(i * bins + k).as_complex128()
                var want = full.item(i * cols + k).as_complex128()
                var scale = abs(want.re) + abs(want.im) + 1.0
                assert_true(
                    abs(got.re - want.re) <= 1e-10 * scale
                    and abs(got.im - want.im) <= 1e-10 * scale,
                    String("rfft2 mismatch at ", rows, "x", cols),
                )
        var roundtrip = fft.irfft2(packed, s=shape.copy())
        assert_true(roundtrip.size() == a.size(), "irfft2 roundtrip size")
        for i in range(rows):
            for j in range(cols):
                var got = roundtrip.item(i * cols + j).as_float64()
                var want = a.item(i * cols + j).as_float64()
                assert_true(
                    abs(got - want) <= 1e-10 * (abs(want) + 1.0),
                    String("irfft2 roundtrip mismatch at ", rows, "x", cols),
                )


def test_axis_and_out() raises:
    var shape = List[Int](length=2, fill=0)
    shape[0] = 4
    shape[1] = 6
    var a = empty(shape, DTypeDesc(DTypeCode.FLOAT64))
    for i in range(4):
        for j in range(6):
            a.set_item(Float64(i * 6 + j), i, j)
    var direct = fft.rfft(a, axis=0)
    var out_shape = List[Int](length=2, fill=0)
    out_shape[0] = direct.shape(0)
    out_shape[1] = direct.shape(1)
    var out = empty(out_shape, DTypeDesc(DTypeCode.COMPLEX128))
    var returned = fft.rfft(a, axis=0, out_array=out)
    assert_true(returned.size() == direct.size(), "out size")
    for i in range(direct.size()):
        var got = out.item(i).as_complex128()
        var want = direct.item(i).as_complex128()
        assert_true(
            abs(got.re - want.re) <= 1e-12 and abs(got.im - want.im) <= 1e-12,
            "out= axis result mismatch",
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
