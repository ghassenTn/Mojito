"""Shared errors, dtype promotion, validators, result structs, and workspaces for ``mojito.linalg``.

This module sits at the base of the ``mojito.linalg`` dependency DAG and has no
dependency on any other module inside ``mojito.linalg``.
"""

from std.collections import List
from std.complex import ComplexSIMD
from std.ffi import external_call
from std.math import abs, sqrt
from std.memory import Pointer
from std.memory.alloc import unsafe_alloc
from std.sys import size_of

from mojito.array import NDArray
from mojito.dtype import DTypeCode, DTypeDesc, N_DTYPES, STORAGE
from mojito.iteration import (
    array_shape,
    array_strides,
    shape_size,
    shape_text,
)
from mojito.memory import DEFAULT_ALIGNMENT
from mojito.scalar import (
    load_complex_scalar,
    load_scalar,
    store_complex_scalar,
    store_scalar,
)


# ---------------------------------------------------------------------------
# Precision & transpose constants
# ---------------------------------------------------------------------------

comptime OP_N: Int = 0
"""No transpose operation."""

comptime OP_T: Int = 1
"""Transpose operation."""

comptime OP_H: Int = 2
"""Conjugate-transpose (Hermitian) operation."""

comptime EPS_F64: Float64 = 2.220446049250313e-16
"""IEEE-754 float64 machine epsilon."""

comptime EPS_F32: Float64 = 1.1920928955078125e-7
"""IEEE-754 float32 machine epsilon."""

comptime SAFMIN_F64: Float64 = 2.2250738585072014e-308
"""IEEE-754 float64 smallest positive normal number."""

comptime SAFMIN_F32: Float32 = Float32(1.1754943508222875e-38)
"""IEEE-754 float32 smallest positive normal number."""

comptime INF_F64: Float64 = Float64(1.0) / Float64(0.0)
"""Positive float64 infinity."""

comptime NAN_F64: Float64 = Float64(0.0) / Float64(0.0)
"""Quiet float64 NaN."""


# ---------------------------------------------------------------------------
# Tagged NumPy 2.5.5-compatible error constructors
# ---------------------------------------------------------------------------


def linalg_error(message: String) -> Error:
    """Build a ``LinAlgError:``-tagged Mojo error."""
    return Error(String("LinAlgError: ", message))


def value_error(message: String) -> Error:
    """Build a ``ValueError:``-tagged Mojo error."""
    return Error(String("ValueError: ", message))


def type_error(message: String) -> Error:
    """Build a ``TypeError:``-tagged Mojo error."""
    return Error(String("TypeError: ", message))


def axis_error(axis: Int, ndim: Int) -> Error:
    """Build an ``AxisError:``-tagged Mojo error."""
    return Error(
        String(
            "AxisError: axis ",
            axis,
            " is out of bounds for array of dimension ",
            ndim,
        )
    )


def raise_singular() raises:
    """Raise NumPy's exact singular-matrix ``LinAlgError``."""
    raise linalg_error("Singular matrix")


def raise_nonposdef() raises:
    """Raise NumPy's exact non-positive-definite ``LinAlgError``."""
    raise linalg_error("Matrix is not positive definite")


def raise_eig_nonconvergence() raises:
    """Raise NumPy's exact eigenvalue non-convergence ``LinAlgError``."""
    raise linalg_error("Eigenvalues did not converge")


def raise_svd_nonconvergence() raises:
    """Raise NumPy's exact SVD non-convergence ``LinAlgError``."""
    raise linalg_error("SVD did not converge")


def raise_lstsq_nonconvergence() raises:
    """Raise NumPy's exact least-squares non-convergence ``LinAlgError``."""
    raise linalg_error("SVD did not converge in Linear Least Squares")


# ---------------------------------------------------------------------------
# Typed return structs (mirroring NumPy 2.5.5 NamedTuple attributes)
# ---------------------------------------------------------------------------


struct SlogdetResult(Copyable, Movable):
    """Return value of ``slogdet(a)`` with ``sign`` and ``logabsdet`` arrays."""

    var sign: NDArray
    """Sign (real +/-1 or 0) or unit-circle phase (complex or 0)."""

    var logabsdet: NDArray
    """Natural logarithm of the absolute determinant (real)."""

    def __init__(out self, var sign: NDArray, var logabsdet: NDArray):
        """Construct from ``sign`` and ``logabsdet`` arrays."""
        self.sign = sign^
        self.logabsdet = logabsdet^

    def __init__(out self, *, copy: Self):
        """Shallow-copy handles (O(1))."""
        self.sign = copy.sign
        self.logabsdet = copy.logabsdet


struct QRResult(Copyable, Movable):
    """Return value of ``qr(a, mode='reduced' | 'complete')``."""

    var Q: NDArray
    """Orthonormal/unitary matrix factor ``Q``."""

    var R: NDArray
    """Upper-triangular matrix factor ``R``."""

    def __init__(out self, var Q: NDArray, var R: NDArray):
        """Construct from ``Q`` and ``R`` factors."""
        self.Q = Q^
        self.R = R^

    def __init__(out self, *, copy: Self):
        """Shallow-copy handles (O(1))."""
        self.Q = copy.Q
        self.R = copy.R


struct QRRawResult(Copyable, Movable):
    """Return value of ``qr_raw(a)`` (NumPy ``qr(a, mode='raw')``)."""

    var h: NDArray
    """Householder reflector matrix stored transposed as ``(..., N, M)``."""

    var tau: NDArray
    """Householder reflector scaling factors of shape ``(..., min(M, N))``."""

    def __init__(out self, var h: NDArray, var tau: NDArray):
        """Construct from raw reflectors ``h`` and scalars ``tau``."""
        self.h = h^
        self.tau = tau^

    def __init__(out self, *, copy: Self):
        """Shallow-copy handles (O(1))."""
        self.h = copy.h
        self.tau = copy.tau


struct SVDResult(Copyable, Movable):
    """Return value of ``svd(a, full_matrices=..., hermitian=...)``."""

    var U: NDArray
    """Left singular vectors."""

    var S: NDArray
    """Non-negative singular values sorted descending."""

    var Vh: NDArray
    """Conjugate-transposed right singular vectors."""

    def __init__(out self, var U: NDArray, var S: NDArray, var Vh: NDArray):
        """Construct from ``U``, ``S``, and ``Vh``."""
        self.U = U^
        self.S = S^
        self.Vh = Vh^

    def __init__(out self, *, copy: Self):
        """Shallow-copy handles (O(1))."""
        self.U = copy.U
        self.S = copy.S
        self.Vh = copy.Vh


struct EigResult(Copyable, Movable):
    """Return value of ``eig(a)``."""

    var eigenvalues: NDArray
    """Complex eigenvalues of shape ``(..., M)``."""

    var eigenvectors: NDArray
    """Unit-norm right eigenvectors as columns of shape ``(..., M, M)``."""

    def __init__(out self, var eigenvalues: NDArray, var eigenvectors: NDArray):
        """Construct from ``eigenvalues`` and ``eigenvectors``."""
        self.eigenvalues = eigenvalues^
        self.eigenvectors = eigenvectors^

    def __init__(out self, *, copy: Self):
        """Shallow-copy handles (O(1))."""
        self.eigenvalues = copy.eigenvalues
        self.eigenvectors = copy.eigenvectors


struct EighResult(Copyable, Movable):
    """Return value of ``eigh(a, UPLO=...)``."""

    var eigenvalues: NDArray
    """Real eigenvalues sorted ascending of shape ``(..., M)``."""

    var eigenvectors: NDArray
    """Orthonormal/unitary eigenvectors as columns of shape ``(..., M, M)``."""

    def __init__(out self, var eigenvalues: NDArray, var eigenvectors: NDArray):
        """Construct from ``eigenvalues`` and ``eigenvectors``."""
        self.eigenvalues = eigenvalues^
        self.eigenvectors = eigenvectors^

    def __init__(out self, *, copy: Self):
        """Shallow-copy handles (O(1))."""
        self.eigenvalues = copy.eigenvalues
        self.eigenvectors = copy.eigenvectors


struct LstsqResult(Copyable, Movable):
    """Return value of ``lstsq(a, b, rcond=None)``."""

    var x: NDArray
    """Least-squares solution ``x``."""

    var residuals: NDArray
    """Sums of squared residuals (empty when ``rank < N`` or ``M <= N``)."""

    var rank: Int
    """Effective numerical rank of ``a``."""

    var s: NDArray
    """Singular values of ``a`` sorted descending."""

    def __init__(
        out self,
        var x: NDArray,
        var residuals: NDArray,
        rank: Int,
        var s: NDArray,
    ):
        """Construct from ``x``, ``residuals``, ``rank``, and ``s``."""
        self.x = x^
        self.residuals = residuals^
        self.rank = rank
        self.s = s^

    def __init__(out self, *, copy: Self):
        """Shallow-copy handles (O(1))."""
        self.x = copy.x
        self.residuals = copy.residuals
        self.rank = copy.rank
        self.s = copy.s


# ---------------------------------------------------------------------------
# RAII 64-byte-aligned scratch buffers (exception-safe, zero leaks)
# ---------------------------------------------------------------------------


struct ScratchBuf[dt: DType](Deinitable, Movable):
    """Owned 64-byte-aligned scratch buffer freed automatically on scope exit.
    """

    var ptr: Pointer[Scalar[Self.dt], MutUntrackedOrigin]
    """Non-null 64-byte-aligned element pointer."""

    var count: Int
    """Logical element count."""

    def __init__(out self, count: Int, zero: Bool = False):
        """Allocate ``max(count, 1)`` aligned elements, optionally zeroed."""
        var n = count if count > 0 else 1
        self.ptr = unsafe_alloc[Scalar[Self.dt]](n, alignment=DEFAULT_ALIGNMENT)
        self.count = count
        if zero:
            for i in range(count):
                self.ptr.unsafe_store(i, Scalar[Self.dt](0))

    def __init__(out self, *, deinit move: Self):
        """Transfer buffer ownership."""
        self.ptr = move.ptr
        self.count = move.count

    def zero_fill(mut self):
        """Zero all logical elements."""
        for i in range(self.count):
            self.ptr.unsafe_store(i, Scalar[Self.dt](0))

    def __deinit__(deinit self):
        """Release the aligned heap allocation."""
        self.ptr.unsafe_free()


struct IntScratch(Deinitable, Movable):
    """Owned aligned ``Int`` scratch buffer freed automatically on scope exit.
    """

    var ptr: Pointer[Int, MutUntrackedOrigin]
    """Non-null aligned integer pointer."""

    var count: Int
    """Logical integer count."""

    def __init__(out self, count: Int, fill: Int = 0):
        """Allocate ``max(count, 1)`` integers initialized to ``fill``."""
        var n = count if count > 0 else 1
        self.ptr = unsafe_alloc[Int](n, alignment=DEFAULT_ALIGNMENT)
        self.count = count
        for i in range(count):
            self.ptr.unsafe_store(i, fill)

    def __init__(out self, *, deinit move: Self):
        """Transfer ownership."""
        self.ptr = move.ptr
        self.count = move.count

    def __deinit__(deinit self):
        """Release the heap allocation."""
        self.ptr.unsafe_free()


# ---------------------------------------------------------------------------
# Scalar libm wrappers & overflow-safe complex/real helpers
# ---------------------------------------------------------------------------


@always_inline
def libm_sqrt(x: Float64) -> Float64:
    """Call glibc ``sqrt`` (float64)."""
    return external_call["sqrt", Float64](x)


@always_inline
def libm_sqrtf(x: Float32) -> Float32:
    """Call glibc ``sqrtf`` (float32)."""
    return external_call["sqrtf", Float32](x)


@always_inline
def libm_log(x: Float64) -> Float64:
    """Call glibc ``log`` (float64)."""
    return external_call["log", Float64](x)


@always_inline
def libm_exp(x: Float64) -> Float64:
    """Call glibc ``exp`` (float64)."""
    return external_call["exp", Float64](x)


@always_inline
def libm_pow(x: Float64, y: Float64) -> Float64:
    """Call glibc ``pow`` (float64)."""
    return external_call["pow", Float64](x, y)


@always_inline
def libm_powf(x: Float32, y: Float32) -> Float32:
    """Call glibc ``powf`` (float32)."""
    return external_call["powf", Float32](x, y)


@always_inline
def libm_hypot(x: Float64, y: Float64) -> Float64:
    """Call glibc ``hypot`` (float64)."""
    return external_call["hypot", Float64](x, y)


@always_inline
def libm_copysign(x: Float64, y: Float64) -> Float64:
    """Call glibc ``copysign`` (float64)."""
    return external_call["copysign", Float64](x, y)


@always_inline
def is_nan_f64(x: Float64) -> Bool:
    """Return whether ``x`` is NaN."""
    return x != x


@always_inline
def is_inf_f64(x: Float64) -> Bool:
    """Return whether ``x`` is +/-infinity."""
    return abs(x) == INF_F64


@always_inline
def is_finite_f64(x: Float64) -> Bool:
    """Return whether ``x`` is neither NaN nor infinite."""
    return not is_nan_f64(x) and not is_inf_f64(x)


@always_inline
def dlapy2(x: Float64, y: Float64) -> Float64:
    """Overflow/underflow-safe ``sqrt(x^2 + y^2)`` (LAPACK ``DLAPY2``)."""
    var xabs = abs(x)
    var yabs = abs(y)
    if is_nan_f64(xabs) or is_nan_f64(yabs):
        return NAN_F64
    var w = xabs if xabs >= yabs else yabs
    var z = yabs if xabs >= yabs else xabs
    if z == 0.0 or is_inf_f64(w):
        return w
    var r = z / w
    return w * sqrt(1.0 + r * r)


@always_inline
def dlapy3(x: Float64, y: Float64, z: Float64) -> Float64:
    """Overflow/underflow-safe ``sqrt(x^2 + y^2 + z^2)`` (LAPACK ``DLAPY3``)."""
    var xabs = abs(x)
    var yabs = abs(y)
    var zabs = abs(z)
    if is_nan_f64(xabs) or is_nan_f64(yabs) or is_nan_f64(zabs):
        return NAN_F64
    var w = xabs
    if yabs > w:
        w = yabs
    if zabs > w:
        w = zabs
    if w == 0.0 or is_inf_f64(w):
        return w
    var rx = xabs / w
    var ry = yabs / w
    var rz = zabs / w
    return w * sqrt(rx * rx + ry * ry + rz * rz)


@always_inline
def scalar_abs[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    """Return ``|x|`` for floating scalar ``dt``."""
    return abs(x)


@always_inline
def scalar_sqrt[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    """Return ``sqrt(x)`` for floating scalar ``dt``."""
    comptime if dt == DType.float32:
        return Scalar[dt](libm_sqrtf(Float32(x)))
    return Scalar[dt](libm_sqrt(Float64(x)))


@always_inline
def scalar_hypot[dt: DType](x: Scalar[dt], y: Scalar[dt]) -> Scalar[dt]:
    """Overflow-safe ``sqrt(x^2 + y^2)`` in precision ``dt``."""
    return Scalar[dt](dlapy2(Float64(x), Float64(y)))


@always_inline
def scalar_is_nan[dt: DType](x: Scalar[dt]) -> Bool:
    """Return whether scalar ``x`` is NaN."""
    return x != x


@always_inline
def scalar_is_inf[dt: DType](x: Scalar[dt]) -> Bool:
    """Return whether scalar ``x`` is +/-infinity."""
    return is_inf_f64(Float64(x))


@always_inline
def cdiv[
    dt: DType
](
    a_re: Scalar[dt],
    a_im: Scalar[dt],
    b_re: Scalar[dt],
    b_im: Scalar[dt],
) -> Tuple[Scalar[dt], Scalar[dt]]:
    """Overflow-safe complex division ``(a_re + i*a_im) / (b_re + i*b_im)`` (Smith).
    """
    var br = Float64(b_re)
    var bi = Float64(b_im)
    var ar = Float64(a_re)
    var ai = Float64(a_im)
    if abs(br) >= abs(bi):
        if br == 0.0 and bi == 0.0:
            return (Scalar[dt](ar / 0.0), Scalar[dt](ai / 0.0))
        var r = bi / br
        var denom = br + bi * r
        return (
            Scalar[dt]((ar + ai * r) / denom),
            Scalar[dt]((ai - ar * r) / denom),
        )
    var r = br / bi
    var denom = bi + br * r
    return (
        Scalar[dt]((ai + ar * r) / denom),
        Scalar[dt]((ai * r - ar) / denom),
    )


@always_inline
def csqrt_f64(re: Float64, im: Float64) -> Tuple[Float64, Float64]:
    """Principal complex square root ``sqrt(re + i*im)``."""
    if re == 0.0 and im == 0.0:
        return (0.0, 0.0)
    var r = dlapy2(re, im)
    if re >= 0.0:
        var t = sqrt(0.5 * (r + re))
        return (t, 0.5 * im / t)
    var t = sqrt(0.5 * (r - re))
    if im < 0.0:
        return (-0.5 * im / t, -t)
    return (0.5 * im / t, t)


# ---------------------------------------------------------------------------
# NumPy 2.5.5 dtype promotion (`_commonType`) & validators
# ---------------------------------------------------------------------------


def is_complex_code(code: DTypeCode) -> Bool:
    """Return whether ``code`` is ``complex64`` or ``complex128``."""
    return code == DTypeCode.COMPLEX64 or code == DTypeCode.COMPLEX128


def is_inexact_code(code: DTypeCode) -> Bool:
    """Return whether ``code`` is floating-point or complex."""
    return Int(code.value) >= Int(DTypeCode.FLOAT16.value)


def real_type_code(code: DTypeCode) -> DTypeCode:
    """Map complex/real/integer codes to NumPy's ``_realType``."""
    if code == DTypeCode.FLOAT32 or code == DTypeCode.COMPLEX64:
        return DTypeCode.FLOAT32
    return DTypeCode.FLOAT64


def complex_type_code(code: DTypeCode) -> DTypeCode:
    """Map real/complex/integer codes to NumPy's ``_complexType``."""
    if code == DTypeCode.FLOAT32 or code == DTypeCode.COMPLEX64:
        return DTypeCode.COMPLEX64
    return DTypeCode.COMPLEX128


def common_type_1(a: NDArray) raises -> DTypeCode:
    """NumPy 2.5.5 ``_commonType(a)`` returning ``result_t`` (rejects ``float16``).
    """
    var code = a.dtype().code
    if code == DTypeCode.FLOAT16:
        raise type_error("array type float16 is unsupported in linalg")
    if code == DTypeCode.FLOAT32:
        return DTypeCode.FLOAT32
    if code == DTypeCode.COMPLEX64:
        return DTypeCode.COMPLEX64
    if code == DTypeCode.COMPLEX128:
        return DTypeCode.COMPLEX128
    return DTypeCode.FLOAT64


def common_type_2(a: NDArray, b: NDArray) raises -> DTypeCode:
    """NumPy 2.5.5 ``_commonType(a, b)`` returning ``result_t`` (rejects ``float16``).
    """
    var ca = a.dtype().code
    var cb = b.dtype().code
    if ca == DTypeCode.FLOAT16:
        raise type_error("array type float16 is unsupported in linalg")
    if cb == DTypeCode.FLOAT16:
        raise type_error("array type float16 is unsupported in linalg")
    var is_cplx = is_complex_code(ca) or is_complex_code(cb)
    var a_f32 = ca == DTypeCode.FLOAT32 or ca == DTypeCode.COMPLEX64
    var b_f32 = cb == DTypeCode.FLOAT32 or cb == DTypeCode.COMPLEX64
    if a_f32 and b_f32:
        if is_cplx:
            return DTypeCode.COMPLEX64
        return DTypeCode.FLOAT32
    if is_cplx:
        return DTypeCode.COMPLEX128
    return DTypeCode.FLOAT64


def assert_2d(a: NDArray) raises:
    """NumPy ``_assert_2d``: require ``a.ndim == 2``."""
    if a.ndim() != 2:
        raise linalg_error(
            String(
                a.ndim(),
                "-dimensional array given. Array must be two-dimensional",
            )
        )


def assert_stacked_2d(a: NDArray) raises:
    """NumPy ``_assert_stacked_2d``: require ``a.ndim >= 2``."""
    if a.ndim() < 2:
        raise linalg_error(
            String(
                a.ndim(),
                (
                    "-dimensional array given. Array must be at least "
                    "two-dimensional"
                ),
            )
        )


def assert_stacked_square(a: NDArray) raises:
    """NumPy ``_assert_stacked_square``: require ``a.ndim >= 2`` and ``M == N``.
    """
    if a.ndim() < 2:
        raise linalg_error(
            String(
                a.ndim(),
                (
                    "-dimensional array given. Array must be at least "
                    "two-dimensional"
                ),
            )
        )
    var m = a.shape(a.ndim() - 2)
    var n = a.shape(a.ndim() - 1)
    if m != n:
        raise linalg_error("Last 2 dimensions of the array must be square")


def is_empty_2d(a: NDArray) -> Bool:
    """Return whether ``a`` has size 0 and either matrix dim is 0."""
    if a.size() != 0:
        return False
    if a.ndim() < 2:
        return False
    return a.shape(a.ndim() - 2) == 0 or a.shape(a.ndim() - 1) == 0


def array_all_finite(a: NDArray) raises -> Bool:
    """Return whether every element of ``a`` is finite (no NaN or Inf)."""
    var code = a.dtype().code
    if not is_inexact_code(code):
        return True
    var n = a.size()
    if n == 0:
        return True
    var work = a
    if not work.flags_c():
        work = a.copy()
    var ptr = work.data_ptr()
    var off = work.offset()
    if code == DTypeCode.FLOAT64:
        var p = ptr.unsafe_offset(off).unsafe_bitcast[Float64]()
        for i in range(n):
            if not is_finite_f64(p.unsafe_load(i)):
                _ = work.size()
                return False
    elif code == DTypeCode.FLOAT32:
        var p = ptr.unsafe_offset(off).unsafe_bitcast[Float32]()
        for i in range(n):
            if not is_finite_f64(Float64(p.unsafe_load(i))):
                _ = work.size()
                return False
    elif code == DTypeCode.COMPLEX128:
        var p = ptr.unsafe_offset(off).unsafe_bitcast[Float64]()
        for i in range(2 * n):
            if not is_finite_f64(p.unsafe_load(i)):
                _ = work.size()
                return False
    elif code == DTypeCode.COMPLEX64:
        var p = ptr.unsafe_offset(off).unsafe_bitcast[Float32]()
        for i in range(2 * n):
            if not is_finite_f64(Float64(p.unsafe_load(i))):
                _ = work.size()
                return False
    elif code == DTypeCode.FLOAT16:
        var p = ptr.unsafe_offset(off).unsafe_bitcast[Float16]()
        for i in range(n):
            if not is_finite_f64(Float64(p.unsafe_load(i))):
                _ = work.size()
                return False
    _ = work.size()
    return True


def assert_finite(a: NDArray) raises:
    """NumPy ``_assert_finite``: raise ``LinAlgError`` if any NaN or Inf exists.
    """
    if not array_all_finite(a):
        raise linalg_error("Array must not contain infs or NaNs")


def ptr_all_finite[
    dt: DType
](ptr: Pointer[Scalar[dt], MutUntrackedOrigin], count: Int) -> Bool:
    """Return whether all ``count`` scalars at ``ptr`` are finite."""
    for i in range(count):
        if not is_finite_f64(Float64(ptr.unsafe_load(i))):
            return False
    return True


# ---------------------------------------------------------------------------
# Metadata, batching & slice copy helpers
# ---------------------------------------------------------------------------


def shape_of(array: NDArray) -> List[Int]:
    """Return ``array``'s shape as a fresh ``List[Int]``."""
    return array_shape(array)


def strides_of(array: NDArray) -> List[Int]:
    """Return ``array``'s byte strides as a fresh ``List[Int]``."""
    return array_strides(array)


def prefix_shape(array: NDArray, count: Int) -> List[Int]:
    """Return the first ``count`` extents of ``array``."""
    var result = List[Int]()
    for axis in range(count):
        result.append(array.shape(axis))
    return result^


def prefix_strides(array: NDArray, count: Int) -> List[Int]:
    """Return the first ``count`` byte strides of ``array``."""
    var result = List[Int]()
    for axis in range(count):
        result.append(array.stride(axis))
    return result^


def offset_at(imm index: List[Int], imm strides: List[Int], count: Int) -> Int:
    """Compute byte offset for odometer ``index`` with ``strides``."""
    var offset = 0
    for axis in range(count):
        offset += index[axis] * strides[axis]
    return offset


def advance_odometer(
    mut index: List[Int], imm shape: List[Int], count: Int
) -> Bool:
    """Advance a row-major odometer; return ``False`` on wrap-around."""
    if count == 0:
        return False
    var axis = count - 1
    while axis >= 0:
        index[axis] += 1
        if index[axis] < shape[axis]:
            return True
        index[axis] = 0
        axis -= 1
    return False


def batch_strides(
    imm shape: List[Int], imm strides: List[Int], imm batch: List[Int]
) -> List[Int]:
    """Broadcast batch byte strides: missing or size-1 axes get stride 0."""
    var ndim = len(batch)
    var result = List[Int](length=ndim, fill=0)
    var start = ndim - len(shape)
    for axis in range(ndim):
        var src = axis - start
        if src < 0:
            result[axis] = 0
        elif shape[src] == 1:
            result[axis] = 0
        else:
            result[axis] = strides[src]
    return result^


def cast_work(imm array: NDArray, code: DTypeCode) raises -> NDArray:
    """Cast ``array`` to ``code`` without copying when it already matches."""
    if array.dtype().code == code:
        return NDArray(copy=array)
    return array.astype(
        DTypeDesc(code), order="K", casting="unsafe", copy=False
    )


def empty_result(imm shape: List[Int], code: DTypeCode) raises -> NDArray:
    """Allocate a fresh C-contiguous owning ``NDArray``."""
    return NDArray(shape, DTypeDesc(code))


def copy_mat_in_real[
    dt: DType
](
    src: NDArray,
    base_off: Int,
    m: Int,
    n: Int,
    row_stride: Int,
    col_stride: Int,
    dst: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Copy one strided ``m x n`` real slice of ``src`` into contiguous ``dst``.
    """
    comptime itemsize = Int(size_of[dt]())
    var ptr = src.data_ptr()
    if (
        col_stride == itemsize
        and row_stride == n * itemsize
        and (Int(ptr) + base_off) % itemsize == 0
    ):
        var sp = ptr.unsafe_offset(base_off).unsafe_bitcast[Scalar[dt]]()
        var total = m * n
        comptime W = 32 // itemsize
        var i = 0
        while i + W <= total:
            dst.unsafe_store[width=W](i, sp.unsafe_load[width=W](i))
            i += W
        while i < total:
            dst.unsafe_store(i, sp.unsafe_load(i))
            i += 1
    else:
        for i in range(m):
            var roff = base_off + i * row_stride
            var drow = i * n
            for j in range(n):
                dst.unsafe_store(
                    drow + j, load_scalar[dt](ptr, roff + j * col_stride)
                )
    _ = src.size()


def copy_mat_out_real[
    dt: DType
](
    src: Pointer[Scalar[dt], MutUntrackedOrigin],
    m: Int,
    n: Int,
    dst: NDArray,
    base_off: Int,
):
    """Copy a contiguous ``m x n`` real buffer into a C-contiguous ``dst`` slice.
    """
    comptime itemsize = Int(size_of[dt]())
    var ptr = dst.data_ptr()
    var dp = ptr.unsafe_offset(base_off).unsafe_bitcast[Scalar[dt]]()
    var total = m * n
    comptime W = 32 // itemsize
    var i = 0
    while i + W <= total:
        dp.unsafe_store[width=W](i, src.unsafe_load[width=W](i))
        i += W
    while i < total:
        dp.unsafe_store(i, src.unsafe_load(i))
        i += 1
    _ = dst.size()


def copy_mat_in_complex[
    dt: DType
](
    src: NDArray,
    base_off: Int,
    m: Int,
    n: Int,
    row_stride: Int,
    col_stride: Int,
    dst: Pointer[Scalar[dt], MutUntrackedOrigin],
):
    """Copy one strided ``m x n`` complex slice into interleaved ``dst`` (``2*m*n``).
    """
    comptime itemsize = 2 * Int(size_of[dt]())
    var ptr = src.data_ptr()
    if (
        col_stride == itemsize
        and row_stride == n * itemsize
        and (Int(ptr) + base_off) % Int(size_of[dt]()) == 0
    ):
        var sp = ptr.unsafe_offset(base_off).unsafe_bitcast[Scalar[dt]]()
        var total = 2 * m * n
        comptime W = 32 // Int(size_of[dt]())
        var i = 0
        while i + W <= total:
            dst.unsafe_store[width=W](i, sp.unsafe_load[width=W](i))
            i += W
        while i < total:
            dst.unsafe_store(i, sp.unsafe_load(i))
            i += 1
    else:
        for i in range(m):
            var roff = base_off + i * row_stride
            var drow = i * n
            for j in range(n):
                var v = load_complex_scalar[dt](ptr, roff + j * col_stride)
                var idx = 2 * (drow + j)
                dst.unsafe_store(idx, v.re)
                dst.unsafe_store(idx + 1, v.im)
    _ = src.size()


def copy_mat_out_complex[
    dt: DType
](
    src: Pointer[Scalar[dt], MutUntrackedOrigin],
    m: Int,
    n: Int,
    dst: NDArray,
    base_off: Int,
):
    """Copy interleaved complex buffer (``2*m*n``) into C-contiguous ``dst`` slice.
    """
    var ptr = dst.data_ptr()
    var dp = ptr.unsafe_offset(base_off).unsafe_bitcast[Scalar[dt]]()
    var total = 2 * m * n
    comptime W = 32 // Int(size_of[dt]())
    var i = 0
    while i + W <= total:
        dp.unsafe_store[width=W](i, src.unsafe_load[width=W](i))
        i += W
    while i < total:
        dp.unsafe_store(i, src.unsafe_load(i))
        i += 1
    _ = dst.size()


def sort_asc_with_perm(
    vals: Pointer[Float64, MutUntrackedOrigin],
    perm: Pointer[Int, MutUntrackedOrigin],
    n: Int,
):
    """Sort ``vals[0..n)`` ascending (NaNs last) while tracking index permutation.
    """
    for i in range(n):
        perm.unsafe_store(i, i)
    for i in range(1, n):
        var kv = vals.unsafe_load(i)
        var kp = perm.unsafe_load(i)
        var j = i - 1
        while j >= 0:
            var vj = vals.unsafe_load(j)
            var move = False
            if is_nan_f64(vj) and not is_nan_f64(kv):
                move = True
            elif not is_nan_f64(vj) and not is_nan_f64(kv) and vj > kv:
                move = True
            if not move:
                break
            vals.unsafe_store(j + 1, vj)
            perm.unsafe_store(j + 1, perm.unsafe_load(j))
            j -= 1
        vals.unsafe_store(j + 1, kv)
        perm.unsafe_store(j + 1, kp)


def sort_desc_with_perm(
    vals: Pointer[Float64, MutUntrackedOrigin],
    perm: Pointer[Int, MutUntrackedOrigin],
    n: Int,
):
    """Sort ``vals[0..n)`` descending (NaNs last) while tracking index permutation.
    """
    for i in range(n):
        perm.unsafe_store(i, i)
    for i in range(1, n):
        var kv = vals.unsafe_load(i)
        var kp = perm.unsafe_load(i)
        var j = i - 1
        while j >= 0:
            var vj = vals.unsafe_load(j)
            var move = False
            if is_nan_f64(vj) and not is_nan_f64(kv):
                move = True
            elif not is_nan_f64(vj) and not is_nan_f64(kv) and vj < kv:
                move = True
            if not move:
                break
            vals.unsafe_store(j + 1, vj)
            perm.unsafe_store(j + 1, perm.unsafe_load(j))
            j -= 1
        vals.unsafe_store(j + 1, kv)
        perm.unsafe_store(j + 1, kp)
