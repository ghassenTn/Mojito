"""Window functions and the modified Bessel function ``i0``.

Formulas and float64 arithmetic follow NumPy 2.5.5 ``numpy.lib`` exactly:
``arange`` lengths use ``ceil((stop - start) / step)`` and samples use
``start + i * step``.  The five windows always return ``float64``; ``i0``
preserves float16/float32/float64 and widens every other dtype to float64.
"""

from std.collections import List
from std.ffi import external_call
from std.math import abs, ceil, cos, isinf, isnan, sqrt

from mojito.array import NDArray, zeros
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.scalar import Scalar, dtype_code_of_scalar

from mojito.fft._common import PI, allocate_like, type_error, value_error


def _exp(x: Float64) -> Float64:
    """glibc ``exp`` (the stdlib one is ~4e-11 off for large arguments)."""
    return external_call["exp", Float64](x)


def _chbevl_a(x: Float64) -> Float64:
    var b0 = Float64(-4.41534164647933937950E-18)
    var b2 = Float64(0.0)
    var b1 = b0
    b0 = x * b1 - b2 + Float64(3.33079451882223809783E-17)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-2.43127984654795469359E-16)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(1.71539128555513303061E-15)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-1.16853328779934516808E-14)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(7.67618549860493561688E-14)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-4.85644678311192946090E-13)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(2.95505266312963983461E-12)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-1.72682629144155570723E-11)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(9.67580903537323691224E-11)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-5.18979560163526290666E-10)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(2.65982372468238665035E-9)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-1.30002500998624804212E-8)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(6.04699502254191894932E-8)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-2.67079385394061173391E-7)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(1.11738753912010371815E-6)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-4.41673835845875056359E-6)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(1.64484480707288970893E-5)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-5.75419501008210370398E-5)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(1.88502885095841655729E-4)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-5.76375574538582365885E-4)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(1.63947561694133579842E-3)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-4.32430999505057594430E-3)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(1.05464603945949983183E-2)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-2.37374148058994688156E-2)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(4.93052842396707084878E-2)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-9.49010970480476444210E-2)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(1.71620901522208775349E-1)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-3.04682672343198398683E-1)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(6.76795274409476084995E-1)
    return 0.5 * (b0 - b2)


def _chbevl_b(x: Float64) -> Float64:
    var b0 = Float64(-7.23318048787475395456E-18)
    var b2 = Float64(0.0)
    var b1 = b0
    b0 = x * b1 - b2 + Float64(-4.83050448594418207126E-18)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(4.46562142029675999901E-17)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(3.46122286769746109310E-17)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-2.82762398051658348494E-16)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-3.42548561967721913462E-16)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(1.77256013305652638360E-15)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(3.81168066935262242075E-15)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-9.55484669882830764870E-15)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-4.15056934728722208663E-14)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(1.54008621752140982691E-14)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(3.85277838274214270114E-13)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(7.18012445138366623367E-13)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-1.79417853150680611778E-12)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-1.32158118404477131188E-11)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(-3.14991652796324136454E-11)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(1.18891471078464383424E-11)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(4.94060238822496958910E-10)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(3.39623202570838634515E-9)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(2.26666899049817806459E-8)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(2.04891858946906374183E-7)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(2.89137052083475648297E-6)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(6.88975834691682398426E-5)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(3.36911647825569408990E-3)
    b2 = b1
    b1 = b0
    b0 = x * b1 - b2 + Float64(8.04490411014108831608E-1)
    return 0.5 * (b0 - b2)


def _i0_scalar(x: Float64) -> Float64:
    """Cephes ``i0``: Clenshaw expansions on ``[0, 8]`` and ``(8, inf)``."""
    var ax = abs(x)
    if ax <= 8.0:
        return _exp(ax) * _chbevl_a(ax / 2.0 - 2.0)
    return _exp(ax) * _chbevl_b(32.0 / ax - 2.0) / sqrt(ax)


def _read_numeric(x: NDArray, index: Int) raises -> Float64:
    var code = x.dtype().code
    var value = x.item(index)
    if code == DTypeCode.BOOL:
        return 1.0 if value.as_bool() else 0.0
    if (
        code == DTypeCode.INT8
        or code == DTypeCode.INT16
        or code == DTypeCode.INT32
        or code == DTypeCode.INT64
    ):
        return Float64(value.as_int64())
    if (
        code == DTypeCode.UINT8
        or code == DTypeCode.UINT16
        or code == DTypeCode.UINT32
        or code == DTypeCode.UINT64
    ):
        return Float64(value.as_uint64())
    return value.as_float64()


def i0(x: NDArray) raises -> NDArray:
    """Modified Bessel function of the first kind, order 0 (``np.i0``)."""
    var code = x.dtype().code
    if code == DTypeCode.COMPLEX64 or code == DTypeCode.COMPLEX128:
        raise type_error("i0 not supported for complex values")
    var out_code = DTypeCode.FLOAT64
    if code == DTypeCode.FLOAT16:
        out_code = DTypeCode.FLOAT16
    elif code == DTypeCode.FLOAT32:
        out_code = DTypeCode.FLOAT32
    var shape = List[Int]()
    for axis in range(x.ndim()):
        shape.append(x.shape(axis))
    var result = allocate_like(x, shape, out_code)
    if out_code == DTypeCode.FLOAT16:
        _i0_fill[DType.float16](x, result)
    elif out_code == DTypeCode.FLOAT32:
        _i0_fill[DType.float32](x, result)
    else:
        _i0_fill[DType.float64](x, result)
    return result


def _i0_fill[dt: DType](x: NDArray, mut result: NDArray) raises:
    for i in range(x.size()):
        result.set_item_as[dt](Scalar[dt](_i0_scalar(_read_numeric(x, i))), i)


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------


def _arange_len(start: Float64, stop: Float64, step: Float64) -> Int:
    var raw = ceil((stop - start) / step)
    if raw <= 0.0:
        return 0
    return Int(raw)


def _ones_one() raises -> NDArray:
    var result = zeros(List[Int](length=1, fill=1), DTypeDesc(DTypeCode.FLOAT64))
    result.set_item_as[DType.float64](1.0, 0)
    return result


def _cos_window(M: Float64, kind: Int) raises -> NDArray:
    if isnan(M):
        raise value_error("arange: cannot compute length")
    if M < 1.0:
        return zeros(List[Int](length=1, fill=0), DTypeDesc(DTypeCode.FLOAT64))
    if M == 1.0:
        return _ones_one()
    if isinf(M):
        raise value_error("Maximum allowed size exceeded")
    var start = 1.0 - M
    var count = _arange_len(start, M, 2.0)
    var m1 = M - 1.0
    var result = zeros(
        List[Int](length=1, fill=count), DTypeDesc(DTypeCode.FLOAT64)
    )
    for i in range(count):
        var n = start + 2.0 * Float64(i)
        var value: Float64
        if kind == 0:
            value = 0.5 + 0.5 * cos(PI * n / m1)
        elif kind == 1:
            value = 0.54 + 0.46 * cos(PI * n / m1)
        elif kind == 2:
            value = 0.42 + 0.5 * cos(PI * n / m1) + 0.08 * cos(
                2.0 * PI * n / m1
            )
        else:
            if n <= 0.0:
                value = 1.0 + n / m1
            else:
                value = 1.0 - n / m1
        result.set_item_as[DType.float64](value, i)
    return result


def hanning(M: Int) raises -> NDArray:
    """Return the Hanning window (``np.hanning``)."""
    return _cos_window(Float64(M), 0)


def hanning(M: Float64) raises -> NDArray:
    """Return the Hanning window for a float length (``np.hanning``)."""
    return _cos_window(M, 0)


def hamming(M: Int) raises -> NDArray:
    """Return the Hamming window (``np.hamming``)."""
    return _cos_window(Float64(M), 1)


def hamming(M: Float64) raises -> NDArray:
    """Return the Hamming window for a float length (``np.hamming``)."""
    return _cos_window(M, 1)


def blackman(M: Int) raises -> NDArray:
    """Return the Blackman window (``np.blackman``)."""
    return _cos_window(Float64(M), 2)


def blackman(M: Float64) raises -> NDArray:
    """Return the Blackman window for a float length (``np.blackman``)."""
    return _cos_window(M, 2)


def bartlett(M: Int) raises -> NDArray:
    """Return the Bartlett window (``np.bartlett``)."""
    return _cos_window(Float64(M), 3)


def bartlett(M: Float64) raises -> NDArray:
    """Return the Bartlett window for a float length (``np.bartlett``)."""
    return _cos_window(M, 3)


def _kaiser_impl(M: Float64, beta: Float64) raises -> NDArray:
    if isnan(M):
        raise value_error("arange: cannot compute length")
    if M == 1.0:
        return _ones_one()
    if isinf(M):
        raise value_error("Maximum allowed size exceeded")
    var count = _arange_len(0.0, M, 1.0)
    var result = zeros(
        List[Int](length=1, fill=count), DTypeDesc(DTypeCode.FLOAT64)
    )
    if count == 0:
        return result
    var alpha = (M - 1.0) / 2.0
    var denom = _i0_scalar(beta)
    for i in range(count):
        var n = Float64(i)
        var t = (n - alpha) / alpha
        var value = _i0_scalar(beta * sqrt(1.0 - t * t)) / denom
        result.set_item_as[DType.float64](value, i)
    return result


def kaiser(M: Int, beta: Float64) raises -> NDArray:
    """Return the Kaiser window (``np.kaiser``)."""
    return _kaiser_impl(Float64(M), beta)


def kaiser(M: Float64, beta: Float64) raises -> NDArray:
    """Return the Kaiser window for a float length (``np.kaiser``)."""
    return _kaiser_impl(M, beta)


def kaiser(M: Int, beta: Int) raises -> NDArray:
    """Return the Kaiser window with an integer ``beta`` (``np.kaiser``)."""
    return _kaiser_impl(Float64(M), Float64(beta))


def kaiser(M: Float64, beta: Int) raises -> NDArray:
    """Return the Kaiser window with float ``M`` and integer ``beta``."""
    return _kaiser_impl(M, Float64(beta))
