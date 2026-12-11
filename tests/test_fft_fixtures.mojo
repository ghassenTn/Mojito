"""Step 17 (FFT-3) gate: NumPy 2.5.5 golden FFT and window fixtures.

``tests/gen_fixtures.py::_generate_step17`` emits ``tests/fixtures/step17.txt``
from the authoritative NumPy 2.5.5 / CPython 3.14 venv.  Arrays are encoded as
``dtype:shape:hex[:F]`` in logical C order (the optional ``:F`` flag asks the
runner to reconstruct an F-order input).  Successful calls carry an
``expect_close|dtype|shape|rtol|atol|hex`` line plus C/F flags; failures carry
the exact NumPy ``TypeError: ...`` / ``ValueError: ...`` / ``IndexError: ...``
text.

Argument layouts:

* 1-D transforms: ``op | a | n | axis | norm | out_array | writeable``
* N-D transforms: ``op | a | s | axes | norm | out_array | writeable`` where
  ``axes=d`` means "use the wrapper default" (``(-2, -1)`` for the 2-D forms),
  ``n`` means ``None`` and ``()`` an explicit empty list;
* shifts: ``op | a | axes``;
* frequencies: ``op | n | d`` (``d`` is a raw little-endian float64);
* windows: ``op | n``; Kaiser adds ``beta`` (raw float64); ``i0`` takes an
  array.

Any ``out_array`` token is prefilled with a sentinel; the runner compares the
destination itself as well as the returned handle, so an implementation that
ignores ``out_array`` cannot pass.
"""

from std.collections import List
from std.memory import bitcast
from std.testing import assert_equal, assert_true, TestSuite

from fixture_io import (
    CloseExpectation,
    FixtureCase,
    FixtureFile,
    close_matches,
    load_fixtures,
    parse_int_list,
)
from mojito.array import NDArray, empty
from mojito.casting import ORDER_C, ORDER_F
from mojito.dtype import DTypeCode, DTypeDesc, dtype_from_name
from mojito.scalar import ComplexSIMD
from mojito import (
    bartlett,
    blackman,
    fft,
    hamming,
    hanning,
    i0,
    kaiser,
)


# ---------------------------------------------------------------------------
# Byte and token decoding
# ---------------------------------------------------------------------------


def _nibble(c: Int) raises -> UInt8:
    if c >= 48 and c <= 57:
        return UInt8(c - 48)
    if c >= 97 and c <= 102:
        return UInt8(c - 87)
    if c >= 65 and c <= 70:
        return UInt8(c - 55)
    raise Error(String("fixture: invalid hex digit byte ", c))


def _parse_hex(text: String) raises -> List[UInt8]:
    var result = List[UInt8]()
    var length = text.byte_length()
    if length == 0:
        return result^
    if length % 2 != 0:
        raise Error("fixture: odd-length hex string")
    for i in range(0, length, 2):
        var high = _nibble(ord(text[byte=i]))
        var low = _nibble(ord(text[byte=i + 1]))
        result.append((high << 4) | low)
    return result^


def _u32_at(imm raw: List[UInt8], offset: Int) -> UInt32:
    var bits = UInt32(0)
    for i in range(4):
        bits |= UInt32(raw[offset + i]) << UInt32(8 * i)
    return bits


def _u64_at(imm raw: List[UInt8], offset: Int) -> UInt64:
    var bits = UInt64(0)
    for i in range(8):
        bits |= UInt64(raw[offset + i]) << UInt64(8 * i)
    return bits


def _f32_at(imm raw: List[UInt8], offset: Int) -> Float64:
    return Float64(bitcast[DType.float32](_u32_at(raw, offset)))


def _f64_at(imm raw: List[UInt8], offset: Int) -> Float64:
    return Float64(bitcast[DType.float64](_u64_at(raw, offset)))


def _hex_f64(text: String) raises -> Float64:
    var raw = _parse_hex(String(String(text).strip()))
    if len(raw) != 8:
        raise Error(String("fixture: bad float64 hex '", text, "'"))
    return _f64_at(raw, 0)


def _token_array(text: String) raises -> NDArray:
    """Decode ``dtype:shape:hex[:F]`` into an owning array."""
    var parts = text.split(":")
    if len(parts) < 2:
        raise Error(String("fixture: bad array token '", text, "'"))
    var code = dtype_from_name(String(String(parts[0]).strip()))
    var shape = parse_int_list(String(parts[1]))
    var payload = String()
    if len(parts) >= 3:
        payload = String(parts[2])
    var order = ORDER_C
    if len(parts) >= 4 and String(String(parts[3]).strip()) == "F":
        order = ORDER_F
    var total = 1
    for extent in shape:
        total *= extent
    var raw = _parse_hex(payload)
    var flat_shape: List[Int] = [total]
    var source: NDArray
    if code == DTypeCode.COMPLEX64 or code == DTypeCode.COMPLEX128:
        if code == DTypeCode.COMPLEX128:
            if len(raw) != total * 16:
                raise Error("fixture: complex128 payload length mismatch")
        else:
            if len(raw) != total * 8:
                raise Error("fixture: complex64 payload length mismatch")
        var temp = empty(flat_shape, DTypeDesc(DTypeCode.COMPLEX128))
        for i in range(total):
            var re: Float64
            var im: Float64
            if code == DTypeCode.COMPLEX128:
                re = _f64_at(raw, 16 * i)
                im = _f64_at(raw, 16 * i + 8)
            else:
                re = _f32_at(raw, 8 * i)
                im = _f32_at(raw, 8 * i + 4)
            temp.set_item(ComplexSIMD[DType.float64, 1](re, im), i)
        source = temp.astype(DTypeDesc(code))
    elif code == DTypeCode.FLOAT32 or code == DTypeCode.FLOAT64:
        var width = 8 if code == DTypeCode.FLOAT64 else 4
        if len(raw) != total * width:
            raise Error("fixture: float payload length mismatch")
        var temp = empty(flat_shape, DTypeDesc(DTypeCode.FLOAT64))
        for i in range(total):
            if code == DTypeCode.FLOAT64:
                temp.set_item(_f64_at(raw, 8 * i), i)
            else:
                temp.set_item(_f32_at(raw, 4 * i), i)
        source = temp.astype(DTypeDesc(code))
    else:
        raise Error(
            String("fixture: unsupported FFT input dtype '", parts[0], "'")
        )
    var shaped = source.reshape(shape.copy())
    if order == ORDER_F and len(shape) > 1:
        return shaped.deep_copy(ORDER_F)
    return shaped^


def _opt_int(text: String) raises -> Optional[Int]:
    var token = String(String(text).strip())
    if token == "n":
        return Optional[Int]()
    return Optional[Int](Int(token))


def _opt_ints(text: String) raises -> Optional[List[Int]]:
    var token = String(String(text).strip())
    if token == "n":
        return Optional[List[Int]]()
    return Optional[List[Int]](parse_int_list(token))


def _opt_norm(text: String) -> Optional[String]:
    var token = String(String(text).strip())
    if token == "n":
        return Optional[String]()
    return Optional[String](token)


def _opt_array(text: String) raises -> Optional[NDArray]:
    var token = String(String(text).strip())
    if token == "n":
        return Optional[NDArray]()
    return Optional[NDArray](_token_array(String(token[byte=2:])))


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def _actual_values(imm a: NDArray) raises -> List[Float64]:
    var values = List[Float64]()
    var code = a.dtype().code
    if code == DTypeCode.COMPLEX64 or code == DTypeCode.COMPLEX128:
        for i in range(a.size()):
            var value = a.item(i).as_complex128()
            values.append(value.re)
            values.append(value.im)
    else:
        for i in range(a.size()):
            values.append(a.item(i).as_float64())
    return values^


def _expected_values(imm expected: CloseExpectation) raises -> List[Float64]:
    var code = dtype_from_name(expected.dtype)
    var raw = _parse_hex(expected.payload)
    var values = List[Float64]()
    if code == DTypeCode.FLOAT64:
        for i in range(len(raw) // 8):
            values.append(_f64_at(raw, 8 * i))
    elif code == DTypeCode.FLOAT32:
        for i in range(len(raw) // 4):
            values.append(_f32_at(raw, 4 * i))
    elif code == DTypeCode.COMPLEX128:
        for i in range(len(raw) // 16):
            values.append(_f64_at(raw, 16 * i))
            values.append(_f64_at(raw, 16 * i + 8))
    elif code == DTypeCode.COMPLEX64:
        for i in range(len(raw) // 8):
            values.append(_f32_at(raw, 8 * i))
            values.append(_f32_at(raw, 8 * i + 4))
    else:
        raise Error(
            String("fixture: unsupported expected dtype ", expected.dtype)
        )
    return values^


def _assert_close_case(
    imm result: NDArray, imm expected: CloseExpectation, label: String
) raises:
    assert_true(
        result.dtype().code == dtype_from_name(expected.dtype),
        String(label, " dtype"),
    )
    assert_equal(result.ndim(), len(expected.shape), String(label, " ndim"))
    for i in range(result.ndim()):
        assert_equal(
            result.shape(i), expected.shape[i], String(label, " shape")
        )
    var actual = _actual_values(result)
    var wanted = _expected_values(expected)
    assert_true(
        close_matches(actual, wanted, expected.rtol, expected.atol),
        String(label, " values"),
    )


def _assert_layout(
    imm result: NDArray, ref fixture_case: FixtureCase, label: String
) raises:
    if fixture_case.expect_count("expect_c") > 0:
        assert_equal(
            result.flags_c(),
            fixture_case.expect_bool("expect_c"),
            String(label, " c-contiguous"),
        )
    if fixture_case.expect_count("expect_f") > 0:
        assert_equal(
            result.flags_f(),
            fixture_case.expect_bool("expect_f"),
            String(label, " f-contiguous"),
        )


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def _is_1d(op: String) -> Bool:
    return (
        op == "fft"
        or op == "ifft"
        or op == "rfft"
        or op == "irfft"
        or op == "hfft"
        or op == "ihfft"
    )


def _is_nd(op: String) -> Bool:
    return (
        op == "fft2"
        or op == "ifft2"
        or op == "fftn"
        or op == "ifftn"
        or op == "rfft2"
        or op == "rfftn"
        or op == "irfft2"
        or op == "irfftn"
    )


def _is_shift(op: String) -> Bool:
    return op == "fftshift" or op == "ifftshift"


def _is_frequency(op: String) -> Bool:
    return op == "fftfreq" or op == "rfftfreq"


def _is_window(op: String) -> Bool:
    return (
        op == "hanning"
        or op == "hamming"
        or op == "blackman"
        or op == "bartlett"
        or op == "kaiser"
        or op == "i0"
    )


def _call_1d(
    op: String,
    a: NDArray,
    n: Optional[Int],
    axis: Int,
    norm: Optional[String],
    out_array: Optional[NDArray],
) raises -> NDArray:
    if op == "fft":
        return fft.fft(a, n, axis, norm, out_array)
    if op == "ifft":
        return fft.ifft(a, n, axis, norm, out_array)
    if op == "rfft":
        return fft.rfft(a, n, axis, norm, out_array)
    if op == "irfft":
        return fft.irfft(a, n, axis, norm, out_array)
    if op == "hfft":
        return fft.hfft(a, n, axis, norm, out_array)
    if op == "ihfft":
        return fft.ihfft(a, n, axis, norm, out_array)
    raise Error(String("fixture: unknown 1-D op ", op))


def _call_nd(
    op: String,
    a: NDArray,
    s: Optional[List[Int]],
    axes_token: String,
    axes: Optional[List[Int]],
    norm: Optional[String],
    out_array: Optional[NDArray],
) raises -> NDArray:
    if op == "fftn":
        return fft.fftn(a, s, axes, norm, out_array)
    if op == "ifftn":
        return fft.ifftn(a, s, axes, norm, out_array)
    if op == "rfftn":
        return fft.rfftn(a, s, axes, norm, out_array)
    if op == "irfftn":
        return fft.irfftn(a, s, axes, norm, out_array)
    if op == "fft2":
        if axes_token == "d":
            return fft.fft2(a, s, norm=norm, out_array=out_array)
        return fft.fft2(a, s, axes, norm, out_array)
    if op == "ifft2":
        if axes_token == "d":
            return fft.ifft2(a, s, norm=norm, out_array=out_array)
        return fft.ifft2(a, s, axes, norm, out_array)
    if op == "rfft2":
        if axes_token == "d":
            return fft.rfft2(a, s, norm=norm, out_array=out_array)
        return fft.rfft2(a, s, axes, norm, out_array)
    if op == "irfft2":
        if axes_token == "d":
            return fft.irfft2(a, s, norm=norm, out_array=out_array)
        return fft.irfft2(a, s, axes, norm, out_array)
    raise Error(String("fixture: unknown N-D op ", op))


def _call_shift(
    op: String, a: NDArray, axes: Optional[List[Int]]
) raises -> NDArray:
    if op == "fftshift":
        if not axes:
            return fft.fftshift(a)
        return fft.fftshift(a, axes.value())
    if not axes:
        return fft.ifftshift(a)
    return fft.ifftshift(a, axes.value())


def _call_window(op: String, args: List[String]) raises -> NDArray:
    if op == "hanning":
        return hanning(Int(args[0]))
    if op == "hamming":
        return hamming(Int(args[0]))
    if op == "blackman":
        return blackman(Int(args[0]))
    if op == "bartlett":
        return bartlett(Int(args[0]))
    if op == "kaiser":
        return kaiser(Int(args[0]), _hex_f64(args[1]))
    if op == "i0":
        return i0(_token_array(args[0]))
    raise Error(String("fixture: unknown window op ", op))


# ---------------------------------------------------------------------------
# Case runners
# ---------------------------------------------------------------------------


def _run_1d_case(ref fixture_case: FixtureCase, index: Int) raises:
    var label = String("case ", index, " ", fixture_case.name)
    var a = _token_array(fixture_case.arg(0))
    var n = _opt_int(fixture_case.arg(1))
    var axis = Int(fixture_case.arg(2))
    var norm = _opt_norm(fixture_case.arg(3))
    var out_array = _opt_array(fixture_case.arg(4))
    if out_array and fixture_case.arg(5) == "0":
        out_array.value().setflags(writeable=False)
    if fixture_case.expect_count("expect_error") > 0:
        var expected = fixture_case.expect_value("expect_error")
        var message: String
        var failed = False
        try:
            var result = _call_1d(
                fixture_case.name, a, n, axis, norm, out_array
            )
            _ = result
            message = "no error"
        except e:
            failed = True
            message = String(e)
        assert_true(failed, String(label, ": ", message))
        assert_equal(message, expected, label)
    else:
        var expected = fixture_case.expect_close("expect_close")
        var result = _call_1d(fixture_case.name, a, n, axis, norm, out_array)
        _assert_close_case(result, expected, label)
        if out_array:
            _assert_close_case(
                out_array.value(), expected, String(label, " out_array")
            )
        _assert_layout(result, fixture_case, label)


def _run_nd_case(ref fixture_case: FixtureCase, index: Int) raises:
    var label = String("case ", index, " ", fixture_case.name)
    var a = _token_array(fixture_case.arg(0))
    var s = _opt_ints(fixture_case.arg(1))
    var axes_token = String(String(fixture_case.arg(2)).strip())
    var axes: Optional[List[Int]]
    if axes_token == "d" or axes_token == "n":
        axes = Optional[List[Int]]()
    else:
        axes = Optional[List[Int]](parse_int_list(axes_token))
    var norm = _opt_norm(fixture_case.arg(3))
    var out_array = _opt_array(fixture_case.arg(4))
    if out_array and fixture_case.arg(5) == "0":
        out_array.value().setflags(writeable=False)
    if fixture_case.expect_count("expect_error") > 0:
        var expected = fixture_case.expect_value("expect_error")
        var message: String
        var failed = False
        try:
            var result = _call_nd(
                fixture_case.name, a, s, axes_token, axes, norm, out_array
            )
            _ = result
            message = "no error"
        except e:
            failed = True
            message = String(e)
        assert_true(failed, String(label, ": ", message))
        assert_equal(message, expected, label)
    else:
        var expected = fixture_case.expect_close("expect_close")
        var result = _call_nd(
            fixture_case.name, a, s, axes_token, axes, norm, out_array
        )
        _assert_close_case(result, expected, label)
        if out_array:
            _assert_close_case(
                out_array.value(), expected, String(label, " out_array")
            )
        _assert_layout(result, fixture_case, label)


def _run_shift_case(ref fixture_case: FixtureCase, index: Int) raises:
    var label = String("case ", index, " ", fixture_case.name)
    var a = _token_array(fixture_case.arg(0))
    var axes = _opt_ints(fixture_case.arg(1))
    if fixture_case.expect_count("expect_error") > 0:
        var expected = fixture_case.expect_value("expect_error")
        var message: String
        var failed = False
        try:
            var result = _call_shift(fixture_case.name, a, axes)
            _ = result
            message = "no error"
        except e:
            failed = True
            message = String(e)
        assert_true(failed, String(label, ": ", message))
        assert_equal(message, expected, label)
    else:
        var expected = fixture_case.expect_close("expect_close")
        var result = _call_shift(fixture_case.name, a, axes)
        _assert_close_case(result, expected, label)
        _assert_layout(result, fixture_case, label)


def _run_frequency_case(ref fixture_case: FixtureCase, index: Int) raises:
    var label = String("case ", index, " ", fixture_case.name)
    var n = Int(fixture_case.arg(0))
    var d = _hex_f64(fixture_case.arg(1))
    if fixture_case.expect_count("expect_error") > 0:
        var expected = fixture_case.expect_value("expect_error")
        var message: String
        var failed = False
        try:
            var result: NDArray
            if fixture_case.name == "fftfreq":
                result = fft.fftfreq(n, d)
            else:
                result = fft.rfftfreq(n, d)
            _ = result
            message = "no error"
        except e:
            failed = True
            message = String(e)
        assert_true(failed, String(label, ": ", message))
        assert_equal(message, expected, label)
    else:
        var expected = fixture_case.expect_close("expect_close")
        var result: NDArray
        if fixture_case.name == "fftfreq":
            result = fft.fftfreq(n, d)
        else:
            result = fft.rfftfreq(n, d)
        _assert_close_case(result, expected, label)
        _assert_layout(result, fixture_case, label)


def _run_window_case(ref fixture_case: FixtureCase, index: Int) raises:
    var label = String("case ", index, " ", fixture_case.name)
    if fixture_case.expect_count("expect_error") > 0:
        var expected = fixture_case.expect_value("expect_error")
        var message: String
        var failed = False
        try:
            var result = _call_window(fixture_case.name, fixture_case.args)
            _ = result
            message = "no error"
        except e:
            failed = True
            message = String(e)
        assert_true(failed, String(label, ": ", message))
        assert_equal(message, expected, label)
    else:
        var expected = fixture_case.expect_close("expect_close")
        var result = _call_window(fixture_case.name, fixture_case.args)
        _assert_close_case(result, expected, label)
        _assert_layout(result, fixture_case, label)


# ---------------------------------------------------------------------------
# Registry test
# ---------------------------------------------------------------------------


def _run_fixture_file(path: String, minimum: Int) raises:
    var fixtures = load_fixtures(path)
    assert_true(
        len(fixtures.cases) >= minimum,
        String(path, " fixture case count ", len(fixtures.cases)),
    )
    var counts = List[Int](length=6, fill=0)
    for index in range(len(fixtures.cases)):
        ref fixture_case = fixtures.cases[index]
        var op = fixture_case.name
        if _is_1d(op):
            counts[0] += 1
            _run_1d_case(fixture_case, index)
        elif _is_nd(op):
            counts[1] += 1
            _run_nd_case(fixture_case, index)
        elif _is_shift(op):
            counts[2] += 1
            _run_shift_case(fixture_case, index)
        elif _is_frequency(op):
            counts[3] += 1
            _run_frequency_case(fixture_case, index)
        elif _is_window(op):
            counts[4] += 1
            _run_window_case(fixture_case, index)
        else:
            raise Error(String("fixture: unknown case name '", op, "'"))
        counts[5] += 1
    assert_equal(counts[5], len(fixtures.cases), "all cases dispatched")
    assert_true(counts[0] > 0, "1-D cases missing")
    assert_true(counts[1] > 0, "N-D cases missing")
    assert_true(counts[2] > 0, "shift cases missing")
    assert_true(counts[3] > 0, "frequency cases missing")
    assert_true(counts[4] > 0, "window cases missing")


def test_golden_fixtures() raises:
    _run_fixture_file("tests/fixtures/step17.txt", 2500)


def test_v14_packed_fixtures() raises:
    _run_fixture_file("tests/fixtures/step21.txt", 300)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
