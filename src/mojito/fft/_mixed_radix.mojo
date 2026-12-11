"""Mixed-radix ``2/3/5`` Cooley-Tukey engine for 5-smooth lengths.

The engine implements the standard decimation-in-time recursion with a
largest-first factor order (``5...5, 3...3, 2...2``).  Leaves read the live
input line directly; every level combines ``r`` contiguous blocks of length
``m`` into ``r`` output blocks using the per-stage twiddles ``W_{r*m}^{q*k}``
and a small radix-``r`` DFT.  Two scratch planes ping-pong between levels, so
the natural-order result lands in the first buffer with no digit-reversal
permutation and no per-stage copy:

``fft_rec(dst, src, x, n)`` splits ``n = r*m``, recurses into ``r`` children
that write ``src`` blocks (using ``dst`` as scratch), then combines
``src -> dst``.  At the top level the result is therefore already in ``dst``.

Stage butterflies vectorize across the sub-transform index ``k``; the twiddle
table stores the ``r-1`` non-trivial rows of every stage contiguously.  The
total twiddle count is exactly ``n-1`` complex values.
"""

from std.collections import List
from std.math import cos, sin
from std.memory import Pointer
from std.sys import simd_width_of

from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc
from mojito.memory import keep_alive
from mojito.scalar import Scalar

from mojito.fft._common import TWO_PI, factorize_5_smooth


comptime RADIX3_SIN = 0.86602540378443864676
comptime RADIX5_C1 = 0.30901699437494742410
comptime RADIX5_C2 = -0.80901699437494742410
comptime RADIX5_S1 = 0.95105651629515357212
comptime RADIX5_S2 = 0.58778525229247312917


struct MixedRadixPlan(Movable):
    """Twiddle tables and ping-pong scratch for one 5-smooth length."""

    var n: Int
    var inverse: Bool
    var factors: List[Int]
    """Stage radices, largest first (``factors[d]`` is stage ``d``)."""

    var depth_m: List[Int]
    """Sub-transform length ``m`` of every stage."""

    var depth_off: List[Int]
    """Twiddle-table offset of every stage."""

    var src_stride: List[Int]
    """Input stride of every depth (``n / ncur``)."""

    var odo: List[Int]
    """Scratch mixed-radix counter for the fused leaf-stage walk."""

    var work: NDArray
    """One allocation: ``A_re | B_re | A_im | B_im | tw_re | tw_im``."""

    def __init__(out self, n: Int, dt: DTypeCode, inverse: Bool) raises:
        self.n = n
        self.inverse = inverse
        # Pair adjacent radix-2 stages into radix-4 stages: same twiddle
        # count (telescoping sum stays ``n - 1``), half the passes.
        var primes = factorize_5_smooth(n)
        self.factors = List[Int]()
        var i = 0
        while i < len(primes):
            if primes[i] == 2 and i + 1 < len(primes) and primes[i + 1] == 2:
                self.factors.append(4)
                i += 2
            else:
                self.factors.append(primes[i])
                i += 1
        self.depth_m = List[Int]()
        self.depth_off = List[Int]()
        self.src_stride = List[Int]()

        var stages = len(self.factors)
        # depth_m[d] = product of factors after stage d.
        for d in range(stages):
            var m = 1
            for j in range(d + 1, stages):
                m *= self.factors[j]
            self.depth_m.append(m)
        # src_stride[d] = product of the factors before stage d.
        var s = 1
        for d in range(stages):
            self.src_stride.append(s)
            s *= self.factors[d]
        self.odo = List[Int](length=stages, fill=0)

        var desc = DTypeDesc(dt)
        var total = 4 * n + 2 * (n - 1)
        if total < 1:
            total = 1
        self.work = empty(List[Int](length=1, fill=total), desc)

        if dt == DTypeCode.FLOAT32:
            self._fill_twiddles[DType.float32]()
        else:
            self._fill_twiddles[DType.float64]()

    @always_inline
    def _tw_re_offset(self) -> Int:
        return 4 * self.n

    @always_inline
    def _tw_im_offset(self) -> Int:
        return 4 * self.n + (self.n - 1)

    def _fill_twiddles[dt: DType](mut self) raises:
        var base = self.work.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var tr = base.unsafe_offset(self._tw_re_offset())
        var ti = base.unsafe_offset(self._tw_im_offset())
        var sign = 1.0 if self.inverse else -1.0
        var off = 0
        for d in range(len(self.factors)):
            var r = self.factors[d]
            var m = self.depth_m[d]
            var ncur = r * m
            self.depth_off.append(off)
            var scale = sign * TWO_PI / Float64(ncur)
            for q in range(1, r):
                var row = off + (q - 1) * m
                # Geometric row: w_k = exp(sign*2*pi*i*q*k/ncur); one
                # sin/cos for the ratio, then a complex recurrence.
                var step = scale * Float64(q)
                var wsr = cos(step)
                var wsi = sin(step)
                var cr = 1.0
                var ci = 0.0
                for k in range(m):
                    tr.unsafe_store(row + k, Scalar[dt](cr))
                    ti.unsafe_store(row + k, Scalar[dt](ci))
                    var nr = cr * wsr - ci * wsi
                    ci = cr * wsi + ci * wsr
                    cr = nr
            off += (r - 1) * m
        keep_alive(self.work)

    def run[dt: DType](mut self, mut re: NDArray, mut im: NDArray) raises:
        """Unnormalized in-place transform of ``(re, im)`` of length ``n``."""
        if self.n <= 1:
            return
        var xr = re.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var xi = im.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var base = self.work.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var ar = base.unsafe_offset(0)
        var br = base.unsafe_offset(self.n)
        var ai = base.unsafe_offset(2 * self.n)
        var bi = base.unsafe_offset(3 * self.n)
        var stages = len(self.factors)

        # Single stage (n in {2,3,4,5}): stage the line and run the root
        # butterfly.  Every other length fuses the deepest radix into a
        # twiddle-free leaf pass that reads ``x`` strided and writes the
        # first scratch plane contiguously.
        if stages == 1:
            for k in range(self.n):
                ar.unsafe_store(k, xr.unsafe_load(k))
                ai.unsafe_store(k, xi.unsafe_load(k))
            self._combine_stage[dt](
                self.factors[0],
                xr,
                xi,
                ar,
                ai,
                0,
                0,
                self.depth_m[0],
                self.depth_off[0],
            )
            keep_alive(re)
            keep_alive(im)
            keep_alive(self.work)
            return

        var r_leaf = self.factors[stages - 1]
        var leaf_stride = self.src_stride[stages - 1]
        var leaf_odd = (stages - 1) % 2 == 1
        var lr = ar if leaf_odd else br
        var li = ai if leaf_odd else bi
        for i in range(stages - 1):
            self.odo[i] = 0
        var node_base = 0
        var node_in = 0
        var nodes = self.n // r_leaf
        for _ in range(nodes):
            self._leaf_node[dt](
                r_leaf, lr, li, xr, xi, node_base, node_in, leaf_stride
            )
            var i = stages - 2
            while i >= 0:
                node_base += self.depth_m[i]
                node_in += self.src_stride[i]
                self.odo[i] += 1
                if self.odo[i] < self.factors[i]:
                    break
                self.odo[i] = 0
                node_base -= self.depth_m[i] * self.factors[i]
                node_in -= self.src_stride[i] * self.factors[i]
                i -= 1

        # Remaining internal stages, deepest first, all blocks contiguous.
        for d in range(stages - 2, 0, -1):
            var r = self.factors[d]
            var m = self.depth_m[d]
            var ncur = r * m
            var d_odd = d % 2 == 1
            var sr = br if d_odd else ar
            var si = bi if d_odd else ai
            var dr = ar if d_odd else br
            var di = ai if d_odd else bi
            var b = 0
            while b < self.n:
                self._combine_stage[dt](
                    r, dr, di, sr, si, b, b, m, self.depth_off[d]
                )
                b += ncur

        # Root stage writes the caller's line.
        self._combine_stage[dt](
            self.factors[0],
            xr,
            xi,
            ar,
            ai,
            0,
            0,
            self.depth_m[0],
            self.depth_off[0],
        )
        keep_alive(re)
        keep_alive(im)
        keep_alive(self.work)

    def _leaf_node[
        dt: DType
    ](
        self,
        r: Int,
        dst_r: Pointer[Scalar[dt], MutUntrackedOrigin],
        dst_i: Pointer[Scalar[dt], MutUntrackedOrigin],
        xr: Pointer[Scalar[dt], MutUntrackedOrigin],
        xi: Pointer[Scalar[dt], MutUntrackedOrigin],
        base: Int,
        inp: Int,
        stride: Int,
    ):
        """Radix-``r`` DFT of ``r`` strided inputs with unit twiddles."""
        var sgn = 1.0 if self.inverse else -1.0
        var sign = Scalar[dt](sgn)
        var u0r = xr.unsafe_load(inp)
        var u0i = xi.unsafe_load(inp)
        var u1r = xr.unsafe_load(inp + stride)
        var u1i = xi.unsafe_load(inp + stride)
        if r == 2:
            dst_r.unsafe_store(base, u0r + u1r)
            dst_i.unsafe_store(base, u0i + u1i)
            dst_r.unsafe_store(base + 1, u0r - u1r)
            dst_i.unsafe_store(base + 1, u0i - u1i)
            return
        var u2r = xr.unsafe_load(inp + 2 * stride)
        var u2i = xi.unsafe_load(inp + 2 * stride)
        if r == 3:
            var half = Scalar[dt](0.5)
            var sine = Scalar[dt](sgn * RADIX3_SIN)
            var t1r = u1r + u2r
            var t1i = u1i + u2i
            var t2r = u1r - u2r
            var t2i = u1i - u2i
            var ar = u0r - half * t1r
            var ai = u0i - half * t1i
            dst_r.unsafe_store(base, u0r + t1r)
            dst_i.unsafe_store(base, u0i + t1i)
            dst_r.unsafe_store(base + 1, ar - sine * t2i)
            dst_i.unsafe_store(base + 1, ai + sine * t2r)
            dst_r.unsafe_store(base + 2, ar + sine * t2i)
            dst_i.unsafe_store(base + 2, ai - sine * t2r)
            return
        var u3r = xr.unsafe_load(inp + 3 * stride)
        var u3i = xi.unsafe_load(inp + 3 * stride)
        if r == 4:
            var ar0 = u0r + u2r
            var ai0 = u0i + u2i
            var br0 = u0r - u2r
            var bi0 = u0i - u2i
            var cr0 = u1r + u3r
            var ci0 = u1i + u3i
            var dr0 = u1r - u3r
            var di0 = u1i - u3i
            dst_r.unsafe_store(base, ar0 + cr0)
            dst_i.unsafe_store(base, ai0 + ci0)
            dst_r.unsafe_store(base + 1, br0 - sign * di0)
            dst_i.unsafe_store(base + 1, bi0 + sign * dr0)
            dst_r.unsafe_store(base + 2, ar0 - cr0)
            dst_i.unsafe_store(base + 2, ai0 - ci0)
            dst_r.unsafe_store(base + 3, br0 + sign * di0)
            dst_i.unsafe_store(base + 3, bi0 - sign * dr0)
            return
        var u4r = xr.unsafe_load(inp + 4 * stride)
        var u4i = xi.unsafe_load(inp + 4 * stride)
        var c1 = Scalar[dt](RADIX5_C1)
        var c2 = Scalar[dt](RADIX5_C2)
        var s1 = Scalar[dt](sgn * RADIX5_S1)
        var s2 = Scalar[dt](sgn * RADIX5_S2)
        var t1r = u1r + u4r
        var t1i = u1i + u4i
        var t2r = u2r + u3r
        var t2i = u2i + u3i
        var d1r = u1r - u4r
        var d1i = u1i - u4i
        var d2r = u2r - u3r
        var d2i = u2i - u3i
        var ar = u0r + c1 * t1r + c2 * t2r
        var ai = u0i + c1 * t1i + c2 * t2i
        var br0 = u0r + c2 * t1r + c1 * t2r
        var bi0 = u0i + c2 * t1i + c1 * t2i
        var e1r = -s1 * d1i - s2 * d2i
        var e1i = s1 * d1r + s2 * d2r
        var e2r = -s2 * d1i + s1 * d2i
        var e2i = s2 * d1r - s1 * d2r
        dst_r.unsafe_store(base, u0r + t1r + t2r)
        dst_i.unsafe_store(base, u0i + t1i + t2i)
        dst_r.unsafe_store(base + 1, ar + e1r)
        dst_i.unsafe_store(base + 1, ai + e1i)
        dst_r.unsafe_store(base + 2, br0 + e2r)
        dst_i.unsafe_store(base + 2, bi0 + e2i)
        dst_r.unsafe_store(base + 3, br0 - e2r)
        dst_i.unsafe_store(base + 3, bi0 - e2i)
        dst_r.unsafe_store(base + 4, ar - e1r)
        dst_i.unsafe_store(base + 4, ai - e1i)

    def _combine_stage[
        dt: DType
    ](
        self,
        r: Int,
        dst_r: Pointer[Scalar[dt], MutUntrackedOrigin],
        dst_i: Pointer[Scalar[dt], MutUntrackedOrigin],
        src_r: Pointer[Scalar[dt], MutUntrackedOrigin],
        src_i: Pointer[Scalar[dt], MutUntrackedOrigin],
        dst_off: Int,
        src_off: Int,
        m: Int,
        tw_off: Int,
    ):
        var base = self.work.data_ptr().unsafe_bitcast[Scalar[dt]]()
        var tr = base.unsafe_offset(self._tw_re_offset())
        var ti = base.unsafe_offset(self._tw_im_offset())
        var sgn = 1.0 if self.inverse else -1.0
        if r == 2:
            self._combine2[dt](
                dst_r,
                dst_i,
                src_r,
                src_i,
                tr,
                ti,
                dst_off,
                src_off,
                m,
                tw_off,
            )
        elif r == 3:
            self._combine3[dt](
                dst_r,
                dst_i,
                src_r,
                src_i,
                tr,
                ti,
                dst_off,
                src_off,
                m,
                tw_off,
                sgn,
            )
        elif r == 4:
            self._combine4[dt](
                dst_r,
                dst_i,
                src_r,
                src_i,
                tr,
                ti,
                dst_off,
                src_off,
                m,
                tw_off,
                sgn,
            )
        else:
            self._combine5[dt](
                dst_r,
                dst_i,
                src_r,
                src_i,
                tr,
                ti,
                dst_off,
                src_off,
                m,
                tw_off,
                sgn,
            )

    def _combine2[
        dt: DType
    ](
        self,
        dst_r: Pointer[Scalar[dt], MutUntrackedOrigin],
        dst_i: Pointer[Scalar[dt], MutUntrackedOrigin],
        src_r: Pointer[Scalar[dt], MutUntrackedOrigin],
        src_i: Pointer[Scalar[dt], MutUntrackedOrigin],
        tr: Pointer[Scalar[dt], MutUntrackedOrigin],
        ti: Pointer[Scalar[dt], MutUntrackedOrigin],
        dst_off: Int,
        src_off: Int,
        m: Int,
        tw_off: Int,
    ):
        comptime width = simd_width_of[dt]()
        var k = 0
        if m >= width:
            var vend = m - (m % width)
            while k < vend:
                var u0r = src_r.unsafe_load[width=width](src_off + k)
                var u0i = src_i.unsafe_load[width=width](src_off + k)
                var u1r = src_r.unsafe_load[width=width](src_off + m + k)
                var u1i = src_i.unsafe_load[width=width](src_off + m + k)
                var wr = tr.unsafe_load[width=width](tw_off + k)
                var wi = ti.unsafe_load[width=width](tw_off + k)
                var v1r = u1r * wr - u1i * wi
                var v1i = u1r * wi + u1i * wr
                dst_r.unsafe_store[width=width](dst_off + k, u0r + v1r)
                dst_i.unsafe_store[width=width](dst_off + k, u0i + v1i)
                dst_r.unsafe_store[width=width](dst_off + m + k, u0r - v1r)
                dst_i.unsafe_store[width=width](dst_off + m + k, u0i - v1i)
                k += width
        while k < m:
            var u0r = src_r.unsafe_load(src_off + k)
            var u0i = src_i.unsafe_load(src_off + k)
            var u1r = src_r.unsafe_load(src_off + m + k)
            var u1i = src_i.unsafe_load(src_off + m + k)
            var wr = tr.unsafe_load(tw_off + k)
            var wi = ti.unsafe_load(tw_off + k)
            var v1r = u1r * wr - u1i * wi
            var v1i = u1r * wi + u1i * wr
            dst_r.unsafe_store(dst_off + k, u0r + v1r)
            dst_i.unsafe_store(dst_off + k, u0i + v1i)
            dst_r.unsafe_store(dst_off + m + k, u0r - v1r)
            dst_i.unsafe_store(dst_off + m + k, u0i - v1i)
            k += 1

    def _combine3[
        dt: DType
    ](
        self,
        dst_r: Pointer[Scalar[dt], MutUntrackedOrigin],
        dst_i: Pointer[Scalar[dt], MutUntrackedOrigin],
        src_r: Pointer[Scalar[dt], MutUntrackedOrigin],
        src_i: Pointer[Scalar[dt], MutUntrackedOrigin],
        tr: Pointer[Scalar[dt], MutUntrackedOrigin],
        ti: Pointer[Scalar[dt], MutUntrackedOrigin],
        dst_off: Int,
        src_off: Int,
        m: Int,
        tw_off: Int,
        sgn: Float64,
    ):
        comptime width = simd_width_of[dt]()
        var half = Scalar[dt](0.5)
        var sine = Scalar[dt](sgn * RADIX3_SIN)
        var k = 0
        if m >= width:
            var vend = m - (m % width)
            while k < vend:
                var u0r = src_r.unsafe_load[width=width](src_off + k)
                var u0i = src_i.unsafe_load[width=width](src_off + k)
                var u1r = src_r.unsafe_load[width=width](src_off + m + k)
                var u1i = src_i.unsafe_load[width=width](src_off + m + k)
                var u2r = src_r.unsafe_load[width=width](src_off + 2 * m + k)
                var u2i = src_i.unsafe_load[width=width](src_off + 2 * m + k)
                var wr = tr.unsafe_load[width=width](tw_off + k)
                var wi = ti.unsafe_load[width=width](tw_off + k)
                var v1r = u1r * wr - u1i * wi
                var v1i = u1r * wi + u1i * wr
                wr = tr.unsafe_load[width=width](tw_off + m + k)
                wi = ti.unsafe_load[width=width](tw_off + m + k)
                var v2r = u2r * wr - u2i * wi
                var v2i = u2r * wi + u2i * wr
                var t1r = v1r + v2r
                var t1i = v1i + v2i
                var t2r = v1r - v2r
                var t2i = v1i - v2i
                var ar = u0r - half * t1r
                var ai = u0i - half * t1i
                # +i * sine * t2
                var br = -sine * t2i
                var bi = sine * t2r
                dst_r.unsafe_store[width=width](dst_off + k, u0r + t1r)
                dst_i.unsafe_store[width=width](dst_off + k, u0i + t1i)
                dst_r.unsafe_store[width=width](dst_off + m + k, ar + br)
                dst_i.unsafe_store[width=width](dst_off + m + k, ai + bi)
                dst_r.unsafe_store[width=width](dst_off + 2 * m + k, ar - br)
                dst_i.unsafe_store[width=width](dst_off + 2 * m + k, ai - bi)
                k += width
        while k < m:
            var u0r = src_r.unsafe_load(src_off + k)
            var u0i = src_i.unsafe_load(src_off + k)
            var u1r = src_r.unsafe_load(src_off + m + k)
            var u1i = src_i.unsafe_load(src_off + m + k)
            var u2r = src_r.unsafe_load(src_off + 2 * m + k)
            var u2i = src_i.unsafe_load(src_off + 2 * m + k)
            var wr = tr.unsafe_load(tw_off + k)
            var wi = ti.unsafe_load(tw_off + k)
            var v1r = u1r * wr - u1i * wi
            var v1i = u1r * wi + u1i * wr
            wr = tr.unsafe_load(tw_off + m + k)
            wi = ti.unsafe_load(tw_off + m + k)
            var v2r = u2r * wr - u2i * wi
            var v2i = u2r * wi + u2i * wr
            var t1r = v1r + v2r
            var t1i = v1i + v2i
            var t2r = v1r - v2r
            var t2i = v1i - v2i
            var ar = u0r - half * t1r
            var ai = u0i - half * t1i
            var br = -sine * t2i
            var bi = sine * t2r
            dst_r.unsafe_store(dst_off + k, u0r + t1r)
            dst_i.unsafe_store(dst_off + k, u0i + t1i)
            dst_r.unsafe_store(dst_off + m + k, ar + br)
            dst_i.unsafe_store(dst_off + m + k, ai + bi)
            dst_r.unsafe_store(dst_off + 2 * m + k, ar - br)
            dst_i.unsafe_store(dst_off + 2 * m + k, ai - bi)
            k += 1

    def _combine4[
        dt: DType
    ](
        self,
        dst_r: Pointer[Scalar[dt], MutUntrackedOrigin],
        dst_i: Pointer[Scalar[dt], MutUntrackedOrigin],
        src_r: Pointer[Scalar[dt], MutUntrackedOrigin],
        src_i: Pointer[Scalar[dt], MutUntrackedOrigin],
        tr: Pointer[Scalar[dt], MutUntrackedOrigin],
        ti: Pointer[Scalar[dt], MutUntrackedOrigin],
        dst_off: Int,
        src_off: Int,
        m: Int,
        tw_off: Int,
        sgn: Float64,
    ):
        comptime width = simd_width_of[dt]()
        var sign = Scalar[dt](sgn)
        var k = 0
        if m >= width:
            var vend = m - (m % width)
            while k < vend:
                var u0r = src_r.unsafe_load[width=width](src_off + k)
                var u0i = src_i.unsafe_load[width=width](src_off + k)
                var u1r = src_r.unsafe_load[width=width](src_off + m + k)
                var u1i = src_i.unsafe_load[width=width](src_off + m + k)
                var u2r = src_r.unsafe_load[width=width](src_off + 2 * m + k)
                var u2i = src_i.unsafe_load[width=width](src_off + 2 * m + k)
                var u3r = src_r.unsafe_load[width=width](src_off + 3 * m + k)
                var u3i = src_i.unsafe_load[width=width](src_off + 3 * m + k)
                var wr = tr.unsafe_load[width=width](tw_off + k)
                var wi = ti.unsafe_load[width=width](tw_off + k)
                var v1r = u1r * wr - u1i * wi
                var v1i = u1r * wi + u1i * wr
                wr = tr.unsafe_load[width=width](tw_off + m + k)
                wi = ti.unsafe_load[width=width](tw_off + m + k)
                var v2r = u2r * wr - u2i * wi
                var v2i = u2r * wi + u2i * wr
                wr = tr.unsafe_load[width=width](tw_off + 2 * m + k)
                wi = ti.unsafe_load[width=width](tw_off + 2 * m + k)
                var v3r = u3r * wr - u3i * wi
                var v3i = u3r * wi + u3i * wr
                var ar = u0r + v2r
                var ai = u0i + v2i
                var br = u0r - v2r
                var bi = u0i - v2i
                var cr = v1r + v3r
                var ci = v1i + v3i
                var dr = v1r - v3r
                var di = v1i - v3i
                dst_r.unsafe_store[width=width](dst_off + k, ar + cr)
                dst_i.unsafe_store[width=width](dst_off + k, ai + ci)
                dst_r.unsafe_store[width=width](dst_off + m + k, br - sign * di)
                dst_i.unsafe_store[width=width](dst_off + m + k, bi + sign * dr)
                dst_r.unsafe_store[width=width](dst_off + 2 * m + k, ar - cr)
                dst_i.unsafe_store[width=width](dst_off + 2 * m + k, ai - ci)
                dst_r.unsafe_store[width=width](
                    dst_off + 3 * m + k, br + sign * di
                )
                dst_i.unsafe_store[width=width](
                    dst_off + 3 * m + k, bi - sign * dr
                )
                k += width
        while k < m:
            var u0r = src_r.unsafe_load(src_off + k)
            var u0i = src_i.unsafe_load(src_off + k)
            var u1r = src_r.unsafe_load(src_off + m + k)
            var u1i = src_i.unsafe_load(src_off + m + k)
            var u2r = src_r.unsafe_load(src_off + 2 * m + k)
            var u2i = src_i.unsafe_load(src_off + 2 * m + k)
            var u3r = src_r.unsafe_load(src_off + 3 * m + k)
            var u3i = src_i.unsafe_load(src_off + 3 * m + k)
            var wr = tr.unsafe_load(tw_off + k)
            var wi = ti.unsafe_load(tw_off + k)
            var v1r = u1r * wr - u1i * wi
            var v1i = u1r * wi + u1i * wr
            wr = tr.unsafe_load(tw_off + m + k)
            wi = ti.unsafe_load(tw_off + m + k)
            var v2r = u2r * wr - u2i * wi
            var v2i = u2r * wi + u2i * wr
            wr = tr.unsafe_load(tw_off + 2 * m + k)
            wi = ti.unsafe_load(tw_off + 2 * m + k)
            var v3r = u3r * wr - u3i * wi
            var v3i = u3r * wi + u3i * wr
            var ar = u0r + v2r
            var ai = u0i + v2i
            var br = u0r - v2r
            var bi = u0i - v2i
            var cr = v1r + v3r
            var ci = v1i + v3i
            var dr = v1r - v3r
            var di = v1i - v3i
            dst_r.unsafe_store(dst_off + k, ar + cr)
            dst_i.unsafe_store(dst_off + k, ai + ci)
            dst_r.unsafe_store(dst_off + m + k, br - sign * di)
            dst_i.unsafe_store(dst_off + m + k, bi + sign * dr)
            dst_r.unsafe_store(dst_off + 2 * m + k, ar - cr)
            dst_i.unsafe_store(dst_off + 2 * m + k, ai - ci)
            dst_r.unsafe_store(dst_off + 3 * m + k, br + sign * di)
            dst_i.unsafe_store(dst_off + 3 * m + k, bi - sign * dr)
            k += 1

    def _combine5[
        dt: DType
    ](
        self,
        dst_r: Pointer[Scalar[dt], MutUntrackedOrigin],
        dst_i: Pointer[Scalar[dt], MutUntrackedOrigin],
        src_r: Pointer[Scalar[dt], MutUntrackedOrigin],
        src_i: Pointer[Scalar[dt], MutUntrackedOrigin],
        tr: Pointer[Scalar[dt], MutUntrackedOrigin],
        ti: Pointer[Scalar[dt], MutUntrackedOrigin],
        dst_off: Int,
        src_off: Int,
        m: Int,
        tw_off: Int,
        sgn: Float64,
    ):
        comptime width = simd_width_of[dt]()
        var c1 = Scalar[dt](RADIX5_C1)
        var c2 = Scalar[dt](RADIX5_C2)
        var s1 = Scalar[dt](sgn * RADIX5_S1)
        var s2 = Scalar[dt](sgn * RADIX5_S2)
        var k = 0
        if m >= width:
            var vend = m - (m % width)
            while k < vend:
                var u0r = src_r.unsafe_load[width=width](src_off + k)
                var u0i = src_i.unsafe_load[width=width](src_off + k)
                var u1r = src_r.unsafe_load[width=width](src_off + m + k)
                var u1i = src_i.unsafe_load[width=width](src_off + m + k)
                var u2r = src_r.unsafe_load[width=width](src_off + 2 * m + k)
                var u2i = src_i.unsafe_load[width=width](src_off + 2 * m + k)
                var u3r = src_r.unsafe_load[width=width](src_off + 3 * m + k)
                var u3i = src_i.unsafe_load[width=width](src_off + 3 * m + k)
                var u4r = src_r.unsafe_load[width=width](src_off + 4 * m + k)
                var u4i = src_i.unsafe_load[width=width](src_off + 4 * m + k)
                var wr = tr.unsafe_load[width=width](tw_off + k)
                var wi = ti.unsafe_load[width=width](tw_off + k)
                var v1r = u1r * wr - u1i * wi
                var v1i = u1r * wi + u1i * wr
                wr = tr.unsafe_load[width=width](tw_off + m + k)
                wi = ti.unsafe_load[width=width](tw_off + m + k)
                var v2r = u2r * wr - u2i * wi
                var v2i = u2r * wi + u2i * wr
                wr = tr.unsafe_load[width=width](tw_off + 2 * m + k)
                wi = ti.unsafe_load[width=width](tw_off + 2 * m + k)
                var v3r = u3r * wr - u3i * wi
                var v3i = u3r * wi + u3i * wr
                wr = tr.unsafe_load[width=width](tw_off + 3 * m + k)
                wi = ti.unsafe_load[width=width](tw_off + 3 * m + k)
                var v4r = u4r * wr - u4i * wi
                var v4i = u4r * wi + u4i * wr
                var t1r = v1r + v4r
                var t1i = v1i + v4i
                var t2r = v2r + v3r
                var t2i = v2i + v3i
                var d1r = v1r - v4r
                var d1i = v1i - v4i
                var d2r = v2r - v3r
                var d2i = v2i - v3i
                var ar = u0r + c1 * t1r + c2 * t2r
                var ai = u0i + c1 * t1i + c2 * t2i
                var br = u0r + c2 * t1r + c1 * t2r
                var bi = u0i + c2 * t1i + c1 * t2i
                # -i * (...) with sgn folded into s1/s2
                var e1r = -s1 * d1i - s2 * d2i
                var e1i = s1 * d1r + s2 * d2r
                var e2r = -s2 * d1i + s1 * d2i
                var e2i = s2 * d1r - s1 * d2r
                dst_r.unsafe_store[width=width](dst_off + k, u0r + t1r + t2r)
                dst_i.unsafe_store[width=width](dst_off + k, u0i + t1i + t2i)
                dst_r.unsafe_store[width=width](dst_off + m + k, ar + e1r)
                dst_i.unsafe_store[width=width](dst_off + m + k, ai + e1i)
                dst_r.unsafe_store[width=width](dst_off + 2 * m + k, br + e2r)
                dst_i.unsafe_store[width=width](dst_off + 2 * m + k, bi + e2i)
                dst_r.unsafe_store[width=width](dst_off + 3 * m + k, br - e2r)
                dst_i.unsafe_store[width=width](dst_off + 3 * m + k, bi - e2i)
                dst_r.unsafe_store[width=width](dst_off + 4 * m + k, ar - e1r)
                dst_i.unsafe_store[width=width](dst_off + 4 * m + k, ai - e1i)
                k += width
        while k < m:
            var u0r = src_r.unsafe_load(src_off + k)
            var u0i = src_i.unsafe_load(src_off + k)
            var u1r = src_r.unsafe_load(src_off + m + k)
            var u1i = src_i.unsafe_load(src_off + m + k)
            var u2r = src_r.unsafe_load(src_off + 2 * m + k)
            var u2i = src_i.unsafe_load(src_off + 2 * m + k)
            var u3r = src_r.unsafe_load(src_off + 3 * m + k)
            var u3i = src_i.unsafe_load(src_off + 3 * m + k)
            var u4r = src_r.unsafe_load(src_off + 4 * m + k)
            var u4i = src_i.unsafe_load(src_off + 4 * m + k)
            var wr = tr.unsafe_load(tw_off + k)
            var wi = ti.unsafe_load(tw_off + k)
            var v1r = u1r * wr - u1i * wi
            var v1i = u1r * wi + u1i * wr
            wr = tr.unsafe_load(tw_off + m + k)
            wi = ti.unsafe_load(tw_off + m + k)
            var v2r = u2r * wr - u2i * wi
            var v2i = u2r * wi + u2i * wr
            wr = tr.unsafe_load(tw_off + 2 * m + k)
            wi = ti.unsafe_load(tw_off + 2 * m + k)
            var v3r = u3r * wr - u3i * wi
            var v3i = u3r * wi + u3i * wr
            wr = tr.unsafe_load(tw_off + 3 * m + k)
            wi = ti.unsafe_load(tw_off + 3 * m + k)
            var v4r = u4r * wr - u4i * wi
            var v4i = u4r * wi + u4i * wr
            var t1r = v1r + v4r
            var t1i = v1i + v4i
            var t2r = v2r + v3r
            var t2i = v2i + v3i
            var d1r = v1r - v4r
            var d1i = v1i - v4i
            var d2r = v2r - v3r
            var d2i = v2i - v3i
            var ar = u0r + c1 * t1r + c2 * t2r
            var ai = u0i + c1 * t1i + c2 * t2i
            var br = u0r + c2 * t1r + c1 * t2r
            var bi = u0i + c2 * t1i + c1 * t2i
            var e1r = -s1 * d1i - s2 * d2i
            var e1i = s1 * d1r + s2 * d2r
            var e2r = -s2 * d1i + s1 * d2i
            var e2i = s2 * d1r - s1 * d2r
            dst_r.unsafe_store(dst_off + k, u0r + t1r + t2r)
            dst_i.unsafe_store(dst_off + k, u0i + t1i + t2i)
            dst_r.unsafe_store(dst_off + m + k, ar + e1r)
            dst_i.unsafe_store(dst_off + m + k, ai + e1i)
            dst_r.unsafe_store(dst_off + 2 * m + k, br + e2r)
            dst_i.unsafe_store(dst_off + 2 * m + k, bi + e2i)
            dst_r.unsafe_store(dst_off + 3 * m + k, br - e2r)
            dst_i.unsafe_store(dst_off + 3 * m + k, bi - e2i)
            dst_r.unsafe_store(dst_off + 4 * m + k, ar - e1r)
            dst_i.unsafe_store(dst_off + 4 * m + k, ai - e1i)
            k += 1
