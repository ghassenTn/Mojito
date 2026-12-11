"""Bluestein chirp-z transform for arbitrary (including prime) lengths.

Bluestein rewrites the DFT as a cyclic convolution of length ``M >= 2n - 1``
(a power of two), which the radix-2 engine handles directly:

    X[k] = w[k] * sum_j (x[j] w[j]) * conj(w[k-j])
    w[k] = exp(-i*pi*k*k/n)

The chirp kernel's spectrum is precomputed once per plan.  Inverse transforms
use the conjugation identity ``ifft(x) = conj(fft(conj(x))) / n``; the caller
applies the public normalization factor.
"""

from std.collections import List
from std.math import cos, sin
from std.memory import Pointer
from std.sys import simd_width_of

from mojito.array import NDArray, empty, zeros
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.memory import keep_alive
from mojito.scalar import Scalar

from mojito.fft._common import PI, next_power_of_two
from mojito.fft._plan import Pow2Plan


struct BluesteinPlan(Movable):
    """Chirp tables plus the embedded power-of-two convolution plan."""

    var n: Int
    var m: Int
    var plan: Pow2Plan
    var chirp_re: NDArray
    var chirp_im: NDArray
    var kernel_re: NDArray
    var kernel_im: NDArray
    var work_re: NDArray
    var work_im: NDArray

    def __init__(out self, n: Int, dt: DTypeCode) raises:
        self.n = n
        self.m = next_power_of_two(2 * n - 1)
        self.plan = Pow2Plan(self.m, dt, False)
        var desc = DTypeDesc(dt)
        self.chirp_re = empty(List[Int](length=1, fill=n), desc)
        self.chirp_im = empty(List[Int](length=1, fill=n), desc)
        self.kernel_re = empty(List[Int](length=1, fill=self.m), desc)
        self.kernel_im = empty(List[Int](length=1, fill=self.m), desc)
        self.work_re = zeros(List[Int](length=1, fill=self.m), desc)
        self.work_im = zeros(List[Int](length=1, fill=self.m), desc)
        if dt == DTypeCode.FLOAT32:
            self._build[DType.float32]()
        else:
            self._build[DType.float64]()

    def _build[dt: DType](mut self) raises:
        var cp_r = self.chirp_re.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var cp_i = self.chirp_im.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var wr = self.work_re.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var wi = self.work_im.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var kr = self.kernel_re.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var ki = self.kernel_im.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var modulus = UInt64(2 * self.n)
        for k in range(self.n):
            var reduced = (UInt64(k) * UInt64(k)) % modulus
            var angle = -PI * Float64(reduced) / Float64(self.n)
            var c = cos(angle)
            var s = sin(angle)
            cp_r.unsafe_store(k, Scalar[dt](c))
            cp_i.unsafe_store(k, Scalar[dt](s))
        # b[0] = 1; b[k] = conj(w[k]); b[M-k] = conj(w[k]).
        wr.unsafe_store(0, Scalar[dt](1.0))
        wi.unsafe_store(0, Scalar[dt](0.0))
        for k in range(1, self.n):
            var c = cp_r.unsafe_load(k)
            var s = -cp_i.unsafe_load(k)
            wr.unsafe_store(k, c)
            wi.unsafe_store(k, s)
            wr.unsafe_store(self.m - k, c)
            wi.unsafe_store(self.m - k, s)
        self.plan.run[dt](self.work_re, self.work_im)
        for i in range(self.m):
            kr.unsafe_store(i, wr.unsafe_load(i))
            ki.unsafe_store(i, wi.unsafe_load(i))
        keep_alive(self.chirp_re)
        keep_alive(self.chirp_im)
        keep_alive(self.work_re)
        keep_alive(self.work_im)
        keep_alive(self.kernel_re)
        keep_alive(self.kernel_im)

    def run[
        dt: DType
    ](mut self, mut re: NDArray, mut im: NDArray, inverse: Bool) raises:
        """Unnormalized transform of ``(re, im)`` of length ``self.n``."""
        var xr = re.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var xi = im.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var wr = self.work_re.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var wi = self.work_im.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var cp_r = self.chirp_re.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var cp_i = self.chirp_im.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var kr = self.kernel_re.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var ki = self.kernel_im.data_ptr().unsafe_bitcast[Scalar[dt]]()

        for k in range(self.n):
            var ar = xr.unsafe_load(k)
            var ai = xi.unsafe_load(k)
            if inverse:
                ai = -ai
            var cr = cp_r.unsafe_load(k)
            var ci = cp_i.unsafe_load(k)
            wr.unsafe_store(k, ar * cr - ai * ci)
            wi.unsafe_store(k, ar * ci + ai * cr)
        for k in range(self.n, self.m):
            wr.unsafe_store(k, Scalar[dt](0.0))
            wi.unsafe_store(k, Scalar[dt](0.0))

        self.plan.run[dt](self.work_re, self.work_im)

        for k in range(self.m):
            var ar = wr.unsafe_load(k)
            var ai = wi.unsafe_load(k)
            var br = kr.unsafe_load(k)
            var bi = ki.unsafe_load(k)
            wr.unsafe_store(k, ar * br - ai * bi)
            wi.unsafe_store(k, ar * bi + ai * br)
            wi.unsafe_store(k, -wi.unsafe_load(k))
        self.plan.run[dt](self.work_re, self.work_im)
        for k in range(self.m):
            wi.unsafe_store(k, -wi.unsafe_load(k))

        var inv_m = 1.0 / Float64(self.m)
        for k in range(self.n):
            var cr = wr.unsafe_load(k) * Scalar[dt](inv_m)
            var ci = wi.unsafe_load(k) * Scalar[dt](inv_m)
            var gr = cr * cp_r.unsafe_load(k) - ci * cp_i.unsafe_load(k)
            var gi = cr * cp_i.unsafe_load(k) + ci * cp_r.unsafe_load(k)
            if inverse:
                gi = -gi
            xr.unsafe_store(k, gr)
            xi.unsafe_store(k, gi)
        keep_alive(re)
        keep_alive(im)
        keep_alive(self.work_re)
        keep_alive(self.work_im)
        keep_alive(self.chirp_re)
        keep_alive(self.chirp_im)
        keep_alive(self.kernel_re)
        keep_alive(self.kernel_im)
