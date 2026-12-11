"""Power-of-two FFT plans: bit reversal, twiddles and radix-2 DIT stages.

The engine uses the classic in-place iterative radix-2 decimation-in-time
transform, with a one-time bit-reversal permutation.  Twiddles are
precomputed per stage in float64 and stored in two contiguous planes; every
stage segment is padded to a SIMD-width boundary so vector loads stay aligned.
Butterflies vectorize across the twiddle index ``k`` whenever the half-span is
at least one native SIMD vector.
"""

from std.collections import List
from std.math import cos, sin
from std.memory import Pointer
from std.sys import simd_width_of

from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.memory import keep_alive
from mojito.scalar import Scalar

from mojito.fft._common import TWO_PI, log2_exact


struct Pow2Plan(Movable):
    """Twiddle state for one power-of-two transform length."""

    var n: Int
    var log_n: Int
    var inverse: Bool
    var stage_half: List[Int]
    var stage_off: List[Int]
    var tw_re: NDArray
    var tw_im: NDArray

    def __init__(out self, n: Int, dt: DTypeCode, inverse: Bool) raises:
        self.n = n
        self.log_n = log2_exact(n)
        self.inverse = inverse
        self.stage_half = List[Int]()
        self.stage_off = List[Int]()

        var desc = DTypeDesc(dt)
        var width = Int(simd_width_of[DType.float32]())
        if dt == DTypeCode.FLOAT64:
            width = Int(simd_width_of[DType.float64]())

        var total = n - 1
        if total < 1:
            total = 1
        total += (self.log_n + 2) * width
        self.tw_re = empty(List[Int](length=1, fill=total), desc)
        self.tw_im = empty(List[Int](length=1, fill=total), desc)

        if dt == DTypeCode.FLOAT32:
            self._fill_twiddles[DType.float32]()
        else:
            self._fill_twiddles[DType.float64]()

    def _fill_twiddles[dt: DType](mut self) raises:
        comptime width = simd_width_of[dt]()
        var tr = self.tw_re.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var ti = self.tw_im.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var off = 0
        var sign = 1.0 if self.inverse else -1.0
        for stage in range(1, self.log_n + 1):
            var half = 1 << (stage - 1)
            var length = half << 1
            self.stage_half.append(half)
            off = ((off + width - 1) // width) * width
            self.stage_off.append(off)
            var scale = sign * TWO_PI / Float64(length)
            for k in range(half):
                var angle = scale * Float64(k)
                tr.unsafe_store(off + k, Scalar[dt](cos(angle)))
                ti.unsafe_store(off + k, Scalar[dt](sin(angle)))
            off += half
        keep_alive(self.tw_re)
        keep_alive(self.tw_im)

    def run[dt: DType](mut self, mut re: NDArray, mut im: NDArray) raises:
        """Transform ``(re, im)`` in place; length must equal ``self.n``."""
        if self.n <= 1:
            return
        var rp = re.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var ip = im.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var trp = self.tw_re.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var tip = self.tw_im.data_ptr().unsafe_bitcast[Scalar[dt]]()
        _bit_reverse[dt](rp, ip, self.n)
        for stage in range(self.log_n):
            _dit_stage[dt](
                rp,
                ip,
                trp,
                tip,
                self.n,
                self.stage_half[stage],
                self.stage_off[stage],
            )
        keep_alive(re)
        keep_alive(im)
        keep_alive(self.tw_re)
        keep_alive(self.tw_im)


@always_inline
def _bit_reverse[
    dt: DType
](
    re: Pointer[Scalar[dt], MutUntrackedOrigin],
    im: Pointer[Scalar[dt], MutUntrackedOrigin],
    n: Int,
):
    """In-place bit-reversal permutation (iterative O(n) variant)."""
    var j = 0
    for i in range(1, n):
        var bit = n >> 1
        while (j & bit) != 0:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            var tr = re.unsafe_load(i)
            re.unsafe_store(i, re.unsafe_load(j))
            re.unsafe_store(j, tr)
            var ti = im.unsafe_load(i)
            im.unsafe_store(i, im.unsafe_load(j))
            im.unsafe_store(j, ti)


@always_inline
def _dit_stage[
    dt: DType
](
    re: Pointer[Scalar[dt], MutUntrackedOrigin],
    im: Pointer[Scalar[dt], MutUntrackedOrigin],
    tw_r: Pointer[Scalar[dt], MutUntrackedOrigin],
    tw_i: Pointer[Scalar[dt], MutUntrackedOrigin],
    n: Int,
    half: Int,
    tw_off: Int,
):
    """One radix-2 DIT stage with ``n / (2*half)`` contiguous groups."""
    var length = half << 1
    comptime width = simd_width_of[dt]()
    var start = 0
    while start < n:
        var k = 0
        if half >= width:
            var vector_end = half - (half % width)
            while k < vector_end:
                var ur = re.unsafe_load[width=width](start + k)
                var ui = im.unsafe_load[width=width](start + k)
                var vr = re.unsafe_load[width=width](start + k + half)
                var vi = im.unsafe_load[width=width](start + k + half)
                var wr = tw_r.unsafe_load[width=width](tw_off + k)
                var wi = tw_i.unsafe_load[width=width](tw_off + k)
                var pr = vr * wr - vi * wi
                var pi = vr * wi + vi * wr
                re.unsafe_store[width=width](start + k, ur + pr)
                im.unsafe_store[width=width](start + k, ui + pi)
                re.unsafe_store[width=width](start + k + half, ur - pr)
                im.unsafe_store[width=width](start + k + half, ui - pi)
                k += width
        while k < half:
            var ur = re.unsafe_load(start + k)
            var ui = im.unsafe_load(start + k)
            var vr = re.unsafe_load(start + k + half)
            var vi = im.unsafe_load(start + k + half)
            var wr = tw_r.unsafe_load(tw_off + k)
            var wi = tw_i.unsafe_load(tw_off + k)
            var pr = vr * wr - vi * wi
            var pi = vr * wi + vi * wr
            re.unsafe_store(start + k, ur + pr)
            im.unsafe_store(start + k, ui + pi)
            re.unsafe_store(start + k + half, ur - pr)
            im.unsafe_store(start + k + half, ui - pi)
            k += 1
        start += length
