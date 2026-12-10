"""AVX2 SIMD-accelerated distribution kernels for ``mojito.random``.

Implements bit-exact NumPy 2.5.5 bulk samplers and scientific distributions:

* ``random`` (``float64`` width 4, ``float32`` width 8)
* ``uniform`` (scalar AVX2 fast path + N-D broadcast path)
* ``standard_normal`` & ``normal`` (speculative rewind-on-miss AVX2 Ziggurat)
* ``standard_exponential`` & ``exponential`` (AVX2 Ziggurat + ``method="inv"``)
* ``standard_gamma``, ``gamma``, ``beta``, ``chisquare``, ``binomial``,
  ``poisson`` (scalar + N-D broadcast paths)
* ``bytes`` (little-endian ``uint32`` extraction)
"""

from std.collections import Array, List
from std.math import abs, floor, isfinite, isnan
from std.memory import Pointer, bitcast

from mojito.array import NDArray, empty
from mojito.dtype import CastingRule, DTypeCode, DTypeDesc, can_cast
from mojito.iteration import array_shape, array_strides, effective_strides
from mojito.random._bitgen import BITGEN_PCG64, BitGenerator
from mojito.random._common import (
    POISSON_LAM_MAX,
    broadcast_param_shapes,
    libm_exp,
    libm_log,
    libm_log1p,
    libm_logf,
    libm_pow,
    libm_powf,
    libm_sqrt,
    libm_sqrtf,
    overflow_error,
    type_error,
    unsupported_dtype_error,
    validate_fill_out,
    validate_shape,
    value_error,
)
from mojito.random._pcg64 import (
    INV_2_24,
    INV_2_53,
    PCG64_ADD4_FACTOR,
    PCG64_MULT,
    PCG64_MULT4,
    _PCG64Core,
    _pcg64_output,
)
from mojito.random._philox import (
    _PhiloxCore,
    _ctr_inc_1,
    _philox4x64_10_4blocks_simd,
    _philox4x64_10_4blocks_unrolled,
    _philox4x64_10_scalar,
)
from mojito.random._ziggurat_tables import (
    FE_DOUBLE,
    FE_FLOAT,
    FI_DOUBLE,
    FI_FLOAT,
    KE_DOUBLE,
    KE_FLOAT,
    KI_DOUBLE,
    KI_FLOAT,
    WE_DOUBLE,
    WE_FLOAT,
    WI_DOUBLE,
    WI_FLOAT,
    ZIG_EXP_R,
    ZIG_EXP_R_F32,
    ZIG_NOR_INV_R,
    ZIG_NOR_INV_R_F32,
    ZIG_NOR_R,
    ZIG_NOR_R_F32,
)
from mojito.scalar import load_scalar_value


comptime _MASK_52: UInt64 = 0x000FFFFFFFFFFFFF
comptime _L1_TILE_F64: Int = 512


@no_inline
def _add_f64_no_fma(a: Float64, b: Float64) -> Float64:
    """Add two ``Float64`` values without allowing LLVM FMA contraction."""
    return a + b


@no_inline
def _add_f32_no_fma(a: Float32, b: Float32) -> Float32:
    """Add two ``Float32`` values without allowing LLVM FMA contraction."""
    return a + b


@no_inline
def _add_offset_f64_no_fma(
    dst: Pointer[Float64, MutUntrackedOrigin], count: Int, offset: Float64
):
    """Add ``offset`` in place using AVX2 without permitting LLVM FMA contraction.
    """
    if offset == 0.0:
        return
    var v_off = SIMD[DType.float64, 4](offset)
    var i = 0
    while i + 4 <= count:
        var v = dst.unsafe_load[width=4](i)
        dst.unsafe_store[width=4](i, v + v_off)
        i += 4
    while i < count:
        dst.unsafe_store(i, dst.unsafe_load(i) + offset)
        i += 1


# ---------------------------------------------------------------------------
# Scalar Ziggurat primitives (100% bit-exact with NumPy 2.5.5 distributions.c)
# ---------------------------------------------------------------------------


@always_inline
def _zig_normal_f64_pcg(
    mut core: _PCG64Core,
    imm ki: Array[UInt64, 256],
    imm wi: Array[Float64, 256],
    imm fi: Array[Float64, 256],
) -> Float64:
    while True:
        var r = core.next_uint64()
        var idx = Int(r & UInt64(0xFF))
        r >>= 8
        var sign = r & UInt64(1)
        var rabs = (r >> 1) & _MASK_52
        var x = Float64(rabs) * wi[idx]
        if sign != 0:
            x = -x
        if rabs < ki[idx]:
            return x
        if idx == 0:
            while True:
                var xx = -ZIG_NOR_INV_R * libm_log1p(-core.next_double())
                var yy = -libm_log1p(-core.next_double())
                if yy + yy > xx * xx:
                    if (rabs & UInt64(0x100)) != 0:
                        return -(ZIG_NOR_R + xx)
                    return ZIG_NOR_R + xx
        else:
            if (fi[idx - 1] - fi[idx]) * core.next_double() + fi[
                idx
            ] < libm_exp(-0.5 * x * x):
                return x


@always_inline
def _zig_normal_f64_philox(
    mut core: _PhiloxCore,
    imm ki: Array[UInt64, 256],
    imm wi: Array[Float64, 256],
    imm fi: Array[Float64, 256],
) -> Float64:
    while True:
        var r = core.next_uint64()
        var idx = Int(r & UInt64(0xFF))
        r >>= 8
        var sign = r & UInt64(1)
        var rabs = (r >> 1) & _MASK_52
        var x = Float64(rabs) * wi[idx]
        if sign != 0:
            x = -x
        if rabs < ki[idx]:
            return x
        if idx == 0:
            while True:
                var xx = -ZIG_NOR_INV_R * libm_log1p(-core.next_double())
                var yy = -libm_log1p(-core.next_double())
                if yy + yy > xx * xx:
                    if (rabs & UInt64(0x100)) != 0:
                        return -(ZIG_NOR_R + xx)
                    return ZIG_NOR_R + xx
        else:
            if (fi[idx - 1] - fi[idx]) * core.next_double() + fi[
                idx
            ] < libm_exp(-0.5 * x * x):
                return x


@always_inline
def _zig_normal_f32_pcg(
    mut core: _PCG64Core,
    imm ki: Array[UInt32, 256],
    imm wi: Array[Float32, 256],
    imm fi: Array[Float32, 256],
) -> Float32:
    while True:
        var r = core.next_uint32()
        var idx = Int(r & UInt32(0xFF))
        r >>= 8
        var sign = r & UInt32(1)
        var rabs = r >> 1
        var x = Float32(rabs) * wi[idx]
        if sign != 0:
            x = -x
        if rabs < ki[idx]:
            return x
        if idx == 0:
            while True:
                var xx = -ZIG_NOR_INV_R_F32 * libm_logf(
                    Float32(1.0) - core.next_float()
                )
                var yy = -libm_logf(Float32(1.0) - core.next_float())
                if yy + yy > xx * xx:
                    if (rabs & UInt32(0x100)) != 0:
                        return -(ZIG_NOR_R_F32 + xx)
                    return ZIG_NOR_R_F32 + xx
        else:
            var lhs = Float64(
                (fi[idx - 1] - fi[idx]) * core.next_float() + fi[idx]
            )
            var xd = Float64(x)
            if lhs < libm_exp(-0.5 * xd * xd):
                return x


@always_inline
def _zig_normal_f32_philox(
    mut core: _PhiloxCore,
    imm ki: Array[UInt32, 256],
    imm wi: Array[Float32, 256],
    imm fi: Array[Float32, 256],
) -> Float32:
    while True:
        var r = core.next_uint32()
        var idx = Int(r & UInt32(0xFF))
        r >>= 8
        var sign = r & UInt32(1)
        var rabs = r >> 1
        var x = Float32(rabs) * wi[idx]
        if sign != 0:
            x = -x
        if rabs < ki[idx]:
            return x
        if idx == 0:
            while True:
                var xx = -ZIG_NOR_INV_R_F32 * libm_logf(
                    Float32(1.0) - core.next_float()
                )
                var yy = -libm_logf(Float32(1.0) - core.next_float())
                if yy + yy > xx * xx:
                    if (rabs & UInt32(0x100)) != 0:
                        return -(ZIG_NOR_R_F32 + xx)
                    return ZIG_NOR_R_F32 + xx
        else:
            var lhs = Float64(
                (fi[idx - 1] - fi[idx]) * core.next_float() + fi[idx]
            )
            var xd = Float64(x)
            if lhs < libm_exp(-0.5 * xd * xd):
                return x


@always_inline
def _zig_exp_f64_pcg(
    mut core: _PCG64Core,
    imm ke: Array[UInt64, 256],
    imm we: Array[Float64, 256],
    imm fe: Array[Float64, 256],
) -> Float64:
    while True:
        var ri = core.next_uint64()
        ri >>= 3
        var idx = Int(ri & UInt64(0xFF))
        ri >>= 8
        var x = Float64(ri) * we[idx]
        if ri < ke[idx]:
            return x
        if idx == 0:
            return ZIG_EXP_R - libm_log1p(-core.next_double())
        if (fe[idx - 1] - fe[idx]) * core.next_double() + fe[idx] < libm_exp(
            -x
        ):
            return x


@always_inline
def _zig_exp_f64_philox(
    mut core: _PhiloxCore,
    imm ke: Array[UInt64, 256],
    imm we: Array[Float64, 256],
    imm fe: Array[Float64, 256],
) -> Float64:
    while True:
        var ri = core.next_uint64()
        ri >>= 3
        var idx = Int(ri & UInt64(0xFF))
        ri >>= 8
        var x = Float64(ri) * we[idx]
        if ri < ke[idx]:
            return x
        if idx == 0:
            return ZIG_EXP_R - libm_log1p(-core.next_double())
        if (fe[idx - 1] - fe[idx]) * core.next_double() + fe[idx] < libm_exp(
            -x
        ):
            return x


@always_inline
def _zig_exp_f32_pcg(
    mut core: _PCG64Core,
    imm ke: Array[UInt32, 256],
    imm we: Array[Float32, 256],
    imm fe: Array[Float32, 256],
) -> Float32:
    while True:
        var ri = core.next_uint32()
        ri >>= 1
        var idx = Int(ri & UInt32(0xFF))
        ri >>= 8
        var x = Float32(ri) * we[idx]
        if ri < ke[idx]:
            return x
        if idx == 0:
            return ZIG_EXP_R_F32 - libm_logf(Float32(1.0) - core.next_float())
        if Float64(
            (fe[idx - 1] - fe[idx]) * core.next_float() + fe[idx]
        ) < libm_exp(-Float64(x)):
            return x


@always_inline
def _zig_exp_f32_philox(
    mut core: _PhiloxCore,
    imm ke: Array[UInt32, 256],
    imm we: Array[Float32, 256],
    imm fe: Array[Float32, 256],
) -> Float32:
    while True:
        var ri = core.next_uint32()
        ri >>= 1
        var idx = Int(ri & UInt32(0xFF))
        ri >>= 8
        var x = Float32(ri) * we[idx]
        if ri < ke[idx]:
            return x
        if idx == 0:
            return ZIG_EXP_R_F32 - libm_logf(Float32(1.0) - core.next_float())
        if Float64(
            (fe[idx - 1] - fe[idx]) * core.next_float() + fe[idx]
        ) < libm_exp(-Float64(x)):
            return x


# ---------------------------------------------------------------------------
# AVX2 bulk fill: random() & uniform() (bit-exact with NumPy 2.5.5)
# ---------------------------------------------------------------------------


def _fill_random_f64_pcg(
    mut core: _PCG64Core,
    dst: Pointer[Float64, MutUntrackedOrigin],
    count: Int,
    scale: Float64 = 1.0,
    scaled: Bool = False,
):
    var i = 0
    if count >= 4:
        var inc = core.inc
        var c4 = inc * PCG64_ADD4_FACTOR
        var s1 = core.state * PCG64_MULT + inc
        var s2 = s1 * PCG64_MULT + inc
        var s3 = s2 * PCG64_MULT + inc
        var s4 = s3 * PCG64_MULT + inc
        var inv = SIMD[DType.float64, 4](INV_2_53)
        var v_scale = SIMD[DType.float64, 4](scale)
        var limit = count - 4
        while i <= limit:
            var raw = SIMD[DType.uint64, 4](
                _pcg64_output(s1),
                _pcg64_output(s2),
                _pcg64_output(s3),
                _pcg64_output(s4),
            )
            var u = (raw >> 11).cast[DType.float64]() * inv
            if scaled:
                dst.unsafe_store[width=4](i, u * v_scale)
            else:
                dst.unsafe_store[width=4](i, u)
            i += 4
            if i <= limit:
                s1 = s1 * PCG64_MULT4 + c4
                s2 = s2 * PCG64_MULT4 + c4
                s3 = s3 * PCG64_MULT4 + c4
                s4 = s4 * PCG64_MULT4 + c4
        core.state = s4
    while i < count:
        var u = core.next_double()
        dst.unsafe_store(i, scale * u if scaled else u)
        i += 1


def _fill_random_f64_philox[
    use_simd_mul: Bool = False
](
    mut core: _PhiloxCore,
    dst: Pointer[Float64, MutUntrackedOrigin],
    count: Int,
    scale: Float64 = 1.0,
    scaled: Bool = False,
):
    var i = 0
    while i < count and core.buffer_pos < 4:
        var u = core.next_double()
        dst.unsafe_store(i, scale * u if scaled else u)
        i += 1

    var inv = SIMD[DType.float64, 4](INV_2_53)
    var v_scale = SIMD[DType.float64, 4](scale)
    var k0 = core.key[0]
    var k1 = core.key[1]
    var max_no_carry = UInt64(0xFFFFFFFFFFFFFFFB)

    while count - i >= 16 and core.ctr[0] <= max_no_carry:
        var base_c0 = core.ctr[0] + 1
        var c1 = core.ctr[1]
        var c2 = core.ctr[2]
        var c3 = core.ctr[3]
        var blocks: Tuple[
            SIMD[DType.uint64, 4],
            SIMD[DType.uint64, 4],
            SIMD[DType.uint64, 4],
            SIMD[DType.uint64, 4],
        ]
        comptime if use_simd_mul:
            blocks = _philox4x64_10_4blocks_simd(base_c0, c1, c2, c3, k0, k1)
        else:
            blocks = _philox4x64_10_4blocks_unrolled(
                base_c0, c1, c2, c3, k0, k1
            )
        var u0 = (blocks[0] >> 11).cast[DType.float64]() * inv
        var u1 = (blocks[1] >> 11).cast[DType.float64]() * inv
        var u2 = (blocks[2] >> 11).cast[DType.float64]() * inv
        var u3 = (blocks[3] >> 11).cast[DType.float64]() * inv
        if scaled:
            dst.unsafe_store[width=4](i, u0 * v_scale)
            dst.unsafe_store[width=4](i + 4, u1 * v_scale)
            dst.unsafe_store[width=4](i + 8, u2 * v_scale)
            dst.unsafe_store[width=4](i + 12, u3 * v_scale)
        else:
            dst.unsafe_store[width=4](i, u0)
            dst.unsafe_store[width=4](i + 4, u1)
            dst.unsafe_store[width=4](i + 8, u2)
            dst.unsafe_store[width=4](i + 12, u3)
        core.ctr[0] += 4
        i += 16

    while count - i >= 4:
        _ctr_inc_1(core.ctr)
        var raw = _philox4x64_10_scalar(
            core.ctr[0], core.ctr[1], core.ctr[2], core.ctr[3], k0, k1
        )
        var u = (raw >> 11).cast[DType.float64]() * inv
        if scaled:
            dst.unsafe_store[width=4](i, u * v_scale)
        else:
            dst.unsafe_store[width=4](i, u)
        i += 4

    while i < count:
        var u = core.next_double()
        dst.unsafe_store(i, scale * u if scaled else u)
        i += 1


def _fill_random_f32_pcg(
    mut core: _PCG64Core,
    dst: Pointer[Float32, MutUntrackedOrigin],
    count: Int,
):
    var i = 0
    if core.has_uint32 and i < count:
        dst.unsafe_store(i, core.next_float())
        i += 1
    if count - i >= 8:
        var inc = core.inc
        var c4 = inc * PCG64_ADD4_FACTOR
        var s1 = core.state * PCG64_MULT + inc
        var s2 = s1 * PCG64_MULT + inc
        var s3 = s2 * PCG64_MULT + inc
        var s4 = s3 * PCG64_MULT + inc
        var inv = SIMD[DType.float32, 8](INV_2_24)
        var limit = count - 8
        while i <= limit:
            var raw = SIMD[DType.uint64, 4](
                _pcg64_output(s1),
                _pcg64_output(s2),
                _pcg64_output(s3),
                _pcg64_output(s4),
            )
            var lo = (raw & UInt64(0xFFFFFFFF)).cast[DType.uint32]()
            var hi = (raw >> 32).cast[DType.uint32]()
            var u32_8 = lo.interleave(hi)
            var f = (u32_8 >> 8).cast[DType.float32]() * inv
            dst.unsafe_store[width=8](i, f)
            i += 8
            if i <= limit:
                s1 = s1 * PCG64_MULT4 + c4
                s2 = s2 * PCG64_MULT4 + c4
                s3 = s3 * PCG64_MULT4 + c4
                s4 = s4 * PCG64_MULT4 + c4
        core.state = s4
    while i < count:
        dst.unsafe_store(i, core.next_float())
        i += 1


def _fill_random_f32_philox[
    use_simd_mul: Bool = False
](
    mut core: _PhiloxCore,
    dst: Pointer[Float32, MutUntrackedOrigin],
    count: Int,
):
    var i = 0
    if core.has_uint32 and i < count:
        dst.unsafe_store(i, core.next_float())
        i += 1
    while i < count and core.buffer_pos < 4:
        dst.unsafe_store(i, core.next_float())
        i += 1
    if core.has_uint32 and i < count:
        dst.unsafe_store(i, core.next_float())
        i += 1
    while i < count and core.buffer_pos < 4:
        dst.unsafe_store(i, core.next_float())
        i += 1

    var inv = SIMD[DType.float32, 8](INV_2_24)
    var k0 = core.key[0]
    var k1 = core.key[1]
    var max_no_carry = UInt64(0xFFFFFFFFFFFFFFFB)

    while count - i >= 32 and core.ctr[0] <= max_no_carry:
        var base_c0 = core.ctr[0] + 1
        var c1 = core.ctr[1]
        var c2 = core.ctr[2]
        var c3 = core.ctr[3]
        var blocks: Tuple[
            SIMD[DType.uint64, 4],
            SIMD[DType.uint64, 4],
            SIMD[DType.uint64, 4],
            SIMD[DType.uint64, 4],
        ]
        comptime if use_simd_mul:
            blocks = _philox4x64_10_4blocks_simd(base_c0, c1, c2, c3, k0, k1)
        else:
            blocks = _philox4x64_10_4blocks_unrolled(
                base_c0, c1, c2, c3, k0, k1
            )
        comptime for b_idx in range(4):
            var raw = blocks[b_idx]
            var lo = (raw & UInt64(0xFFFFFFFF)).cast[DType.uint32]()
            var hi = (raw >> 32).cast[DType.uint32]()
            var f = (lo.interleave(hi) >> 8).cast[DType.float32]() * inv
            dst.unsafe_store[width=8](i + b_idx * 8, f)
        core.ctr[0] += 4
        i += 32

    while count - i >= 8:
        _ctr_inc_1(core.ctr)
        var raw = _philox4x64_10_scalar(
            core.ctr[0], core.ctr[1], core.ctr[2], core.ctr[3], k0, k1
        )
        var lo = (raw & UInt64(0xFFFFFFFF)).cast[DType.uint32]()
        var hi = (raw >> 32).cast[DType.uint32]()
        var f = (lo.interleave(hi) >> 8).cast[DType.float32]() * inv
        dst.unsafe_store[width=8](i, f)
        i += 8

    while i < count:
        dst.unsafe_store(i, core.next_float())
        i += 1


# ---------------------------------------------------------------------------
# AVX2 speculative rewind-on-miss Ziggurat: standard_normal & normal
# ---------------------------------------------------------------------------


def _fill_normal_f64_pcg[
    use_gather: Bool = False
](
    mut core: _PCG64Core,
    dst: Pointer[Float64, MutUntrackedOrigin],
    count: Int,
    scale: Float64 = 1.0,
    scaled: Bool = False,
):
    var ki = materialize[KI_DOUBLE]()
    var wi = materialize[WI_DOUBLE]()
    var fi = materialize[FI_DOUBLE]()
    var ki_ptr = Pointer(to=ki).unsafe_bitcast[UInt64]()
    var wi_ptr = Pointer(to=wi).unsafe_bitcast[Float64]()

    var i = 0
    if count >= 4:
        var inc = core.inc
        var c4 = inc * PCG64_ADD4_FACTOR
        var s_prev = core.state
        var s1 = s_prev * PCG64_MULT + inc
        var s2 = s1 * PCG64_MULT + inc
        var s3 = s2 * PCG64_MULT + inc
        var s4 = s3 * PCG64_MULT + inc
        var v_scale = SIMD[DType.float64, 4](scale)
        var limit = count - 4
        while i <= limit:
            var raw = SIMD[DType.uint64, 4](
                _pcg64_output(s1),
                _pcg64_output(s2),
                _pcg64_output(s3),
                _pcg64_output(s4),
            )
            var idx = raw & UInt64(0xFF)
            var rabs = (raw >> 9) & _MASK_52
            var sign_bits = (raw & UInt64(0x100)) << 55
            var k_vec: SIMD[DType.uint64, 4]
            var w_vec: SIMD[DType.float64, 4]
            comptime if use_gather:
                var idx32 = idx.cast[DType.int32]()
                k_vec = ki_ptr.unsafe_gather(idx32)
                w_vec = wi_ptr.unsafe_gather(idx32)
            else:
                var i0 = Int(idx[0])
                var i1 = Int(idx[1])
                var i2 = Int(idx[2])
                var i3 = Int(idx[3])
                k_vec = SIMD[DType.uint64, 4](ki[i0], ki[i1], ki[i2], ki[i3])
                w_vec = SIMD[DType.float64, 4](wi[i0], wi[i1], wi[i2], wi[i3])
            if rabs.lt(k_vec).reduce_and():
                var mag = rabs.cast[DType.float64]() * w_vec
                var x = bitcast[DType.float64](
                    bitcast[DType.uint64](mag) ^ sign_bits
                )
                if scaled:
                    dst.unsafe_store[width=4](i, x * v_scale)
                else:
                    dst.unsafe_store[width=4](i, x)
                s_prev = s4
                i += 4
                if i <= limit:
                    s1 = s1 * PCG64_MULT4 + c4
                    s2 = s2 * PCG64_MULT4 + c4
                    s3 = s3 * PCG64_MULT4 + c4
                    s4 = s4 * PCG64_MULT4 + c4
            else:
                core.state = s_prev
                for k in range(4):
                    var val = _zig_normal_f64_pcg(core, ki, wi, fi)
                    dst.unsafe_store(i + k, scale * val if scaled else val)
                i += 4
                s_prev = core.state
                if i <= limit:
                    s1 = s_prev * PCG64_MULT + inc
                    s2 = s1 * PCG64_MULT + inc
                    s3 = s2 * PCG64_MULT + inc
                    s4 = s3 * PCG64_MULT + inc
        core.state = s_prev
    while i < count:
        var val = _zig_normal_f64_pcg(core, ki, wi, fi)
        dst.unsafe_store(i, scale * val if scaled else val)
        i += 1


def _fill_normal_f64_philox[
    use_gather: Bool = False
](
    mut core: _PhiloxCore,
    dst: Pointer[Float64, MutUntrackedOrigin],
    count: Int,
    scale: Float64 = 1.0,
    scaled: Bool = False,
):
    var ki = materialize[KI_DOUBLE]()
    var wi = materialize[WI_DOUBLE]()
    var fi = materialize[FI_DOUBLE]()
    var ki_ptr = Pointer(to=ki).unsafe_bitcast[UInt64]()
    var wi_ptr = Pointer(to=wi).unsafe_bitcast[Float64]()

    var i = 0
    while i < count and core.buffer_pos < 4:
        var val = _zig_normal_f64_philox(core, ki, wi, fi)
        dst.unsafe_store(i, scale * val if scaled else val)
        i += 1

    var v_scale = SIMD[DType.float64, 4](scale)
    var k0 = core.key[0]
    var k1 = core.key[1]
    var max_no_carry = UInt64(0xFFFFFFFFFFFFFFFB)

    while count - i >= 16 and core.ctr[0] <= max_no_carry:
        if core.buffer_pos < 4:
            var val = _zig_normal_f64_philox(core, ki, wi, fi)
            dst.unsafe_store(i, scale * val if scaled else val)
            i += 1
            continue
        var old_c0 = core.ctr[0]
        var blocks = _philox4x64_10_4blocks_unrolled(
            old_c0 + 1, core.ctr[1], core.ctr[2], core.ctr[3], k0, k1
        )
        var all_ok = True
        comptime for b_idx in range(4):
            if all_ok:
                var raw = blocks[b_idx]
                var idx = raw & UInt64(0xFF)
                var rabs = (raw >> 9) & _MASK_52
                var sign_bits = (raw & UInt64(0x100)) << 55
                var k_vec: SIMD[DType.uint64, 4]
                var w_vec: SIMD[DType.float64, 4]
                comptime if use_gather:
                    var idx32 = idx.cast[DType.int32]()
                    k_vec = ki_ptr.unsafe_gather(idx32)
                    w_vec = wi_ptr.unsafe_gather(idx32)
                else:
                    var i0 = Int(idx[0])
                    var i1 = Int(idx[1])
                    var i2 = Int(idx[2])
                    var i3 = Int(idx[3])
                    k_vec = SIMD[DType.uint64, 4](
                        ki[i0], ki[i1], ki[i2], ki[i3]
                    )
                    w_vec = SIMD[DType.float64, 4](
                        wi[i0], wi[i1], wi[i2], wi[i3]
                    )
                if rabs.lt(k_vec).reduce_and():
                    var mag = rabs.cast[DType.float64]() * w_vec
                    var x = bitcast[DType.float64](
                        bitcast[DType.uint64](mag) ^ sign_bits
                    )
                    if scaled:
                        dst.unsafe_store[width=4](i, x * v_scale)
                    else:
                        dst.unsafe_store[width=4](i, x)
                    i += 4
                else:
                    core.ctr[0] = old_c0 + UInt64(b_idx)
                    core.buffer_pos = 4
                    for k in range(4):
                        var val = _zig_normal_f64_philox(core, ki, wi, fi)
                        dst.unsafe_store(i + k, scale * val if scaled else val)
                    i += 4
                    all_ok = False
        if all_ok:
            core.ctr[0] = old_c0 + 4

    while count - i >= 4:
        if core.buffer_pos < 4:
            var val = _zig_normal_f64_philox(core, ki, wi, fi)
            dst.unsafe_store(i, scale * val if scaled else val)
            i += 1
            continue
        var saved_ctr = core.ctr.copy()
        _ctr_inc_1(core.ctr)
        var raw = _philox4x64_10_scalar(
            core.ctr[0], core.ctr[1], core.ctr[2], core.ctr[3], k0, k1
        )
        var idx = raw & UInt64(0xFF)
        var rabs = (raw >> 9) & _MASK_52
        var sign_bits = (raw & UInt64(0x100)) << 55
        var k_vec: SIMD[DType.uint64, 4]
        var w_vec: SIMD[DType.float64, 4]
        comptime if use_gather:
            var idx32 = idx.cast[DType.int32]()
            k_vec = ki_ptr.unsafe_gather(idx32)
            w_vec = wi_ptr.unsafe_gather(idx32)
        else:
            var i0 = Int(idx[0])
            var i1 = Int(idx[1])
            var i2 = Int(idx[2])
            var i3 = Int(idx[3])
            k_vec = SIMD[DType.uint64, 4](ki[i0], ki[i1], ki[i2], ki[i3])
            w_vec = SIMD[DType.float64, 4](wi[i0], wi[i1], wi[i2], wi[i3])
        if rabs.lt(k_vec).reduce_and():
            var mag = rabs.cast[DType.float64]() * w_vec
            var x = bitcast[DType.float64](
                bitcast[DType.uint64](mag) ^ sign_bits
            )
            if scaled:
                dst.unsafe_store[width=4](i, x * v_scale)
            else:
                dst.unsafe_store[width=4](i, x)
            i += 4
        else:
            core.ctr = saved_ctr.copy()
            core.buffer_pos = 4
            for k in range(4):
                var val = _zig_normal_f64_philox(core, ki, wi, fi)
                dst.unsafe_store(i + k, scale * val if scaled else val)
            i += 4

    while i < count:
        var val = _zig_normal_f64_philox(core, ki, wi, fi)
        dst.unsafe_store(i, scale * val if scaled else val)
        i += 1


def _fill_normal_f32_pcg[
    use_gather: Bool = False
](mut core: _PCG64Core, dst: Pointer[Float32, MutUntrackedOrigin], count: Int,):
    var ki = materialize[KI_FLOAT]()
    var wi = materialize[WI_FLOAT]()
    var fi = materialize[FI_FLOAT]()
    var ki_ptr = Pointer(to=ki).unsafe_bitcast[UInt32]()
    var wi_ptr = Pointer(to=wi).unsafe_bitcast[Float32]()

    var i = 0
    if core.has_uint32 and i < count:
        dst.unsafe_store(i, _zig_normal_f32_pcg(core, ki, wi, fi))
        i += 1
        while core.has_uint32 and i < count:
            dst.unsafe_store(i, _zig_normal_f32_pcg(core, ki, wi, fi))
            i += 1

    if count - i >= 8:
        var inc = core.inc
        var c4 = inc * PCG64_ADD4_FACTOR
        var s_prev = core.state
        var s1 = s_prev * PCG64_MULT + inc
        var s2 = s1 * PCG64_MULT + inc
        var s3 = s2 * PCG64_MULT + inc
        var s4 = s3 * PCG64_MULT + inc
        var limit = count - 8
        while i <= limit:
            var raw = SIMD[DType.uint64, 4](
                _pcg64_output(s1),
                _pcg64_output(s2),
                _pcg64_output(s3),
                _pcg64_output(s4),
            )
            var lo = (raw & UInt64(0xFFFFFFFF)).cast[DType.uint32]()
            var hi = (raw >> 32).cast[DType.uint32]()
            var u32_8 = lo.interleave(hi)
            var idx = u32_8 & UInt32(0xFF)
            var rabs = u32_8 >> 9
            var sign_bits = (u32_8 & UInt32(0x100)) << 23
            var k_vec: SIMD[DType.uint32, 8]
            var w_vec: SIMD[DType.float32, 8]
            comptime if use_gather:
                var idx32 = idx.cast[DType.int32]()
                k_vec = ki_ptr.unsafe_gather(idx32)
                w_vec = wi_ptr.unsafe_gather(idx32)
            else:
                k_vec = SIMD[DType.uint32, 8](
                    ki[Int(idx[0])],
                    ki[Int(idx[1])],
                    ki[Int(idx[2])],
                    ki[Int(idx[3])],
                    ki[Int(idx[4])],
                    ki[Int(idx[5])],
                    ki[Int(idx[6])],
                    ki[Int(idx[7])],
                )
                w_vec = SIMD[DType.float32, 8](
                    wi[Int(idx[0])],
                    wi[Int(idx[1])],
                    wi[Int(idx[2])],
                    wi[Int(idx[3])],
                    wi[Int(idx[4])],
                    wi[Int(idx[5])],
                    wi[Int(idx[6])],
                    wi[Int(idx[7])],
                )
            if rabs.lt(k_vec).reduce_and():
                var mag = rabs.cast[DType.float32]() * w_vec
                var x = bitcast[DType.float32](
                    bitcast[DType.uint32](mag) ^ sign_bits
                )
                dst.unsafe_store[width=8](i, x)
                s_prev = s4
                i += 8
                if i <= limit:
                    s1 = s1 * PCG64_MULT4 + c4
                    s2 = s2 * PCG64_MULT4 + c4
                    s3 = s3 * PCG64_MULT4 + c4
                    s4 = s4 * PCG64_MULT4 + c4
            else:
                core.state = s_prev
                core.has_uint32 = False
                for k in range(8):
                    dst.unsafe_store(
                        i + k, _zig_normal_f32_pcg(core, ki, wi, fi)
                    )
                i += 8
                while core.has_uint32 and i < count:
                    dst.unsafe_store(i, _zig_normal_f32_pcg(core, ki, wi, fi))
                    i += 1
                s_prev = core.state
                if i <= limit:
                    s1 = s_prev * PCG64_MULT + inc
                    s2 = s1 * PCG64_MULT + inc
                    s3 = s2 * PCG64_MULT + inc
                    s4 = s3 * PCG64_MULT + inc
        core.state = s_prev
    while i < count:
        dst.unsafe_store(i, _zig_normal_f32_pcg(core, ki, wi, fi))
        i += 1


def _fill_normal_f32_philox[
    use_gather: Bool = False
](
    mut core: _PhiloxCore,
    dst: Pointer[Float32, MutUntrackedOrigin],
    count: Int,
):
    var ki = materialize[KI_FLOAT]()
    var wi = materialize[WI_FLOAT]()
    var fi = materialize[FI_FLOAT]()
    var ki_ptr = Pointer(to=ki).unsafe_bitcast[UInt32]()
    var wi_ptr = Pointer(to=wi).unsafe_bitcast[Float32]()
    var k0 = core.key[0]
    var k1 = core.key[1]

    var i = 0
    while count - i >= 8:
        if core.has_uint32 or core.buffer_pos < 4:
            dst.unsafe_store(i, _zig_normal_f32_philox(core, ki, wi, fi))
            i += 1
            continue
        var saved_ctr = core.ctr.copy()
        _ctr_inc_1(core.ctr)
        var raw = _philox4x64_10_scalar(
            core.ctr[0], core.ctr[1], core.ctr[2], core.ctr[3], k0, k1
        )
        var lo = (raw & UInt64(0xFFFFFFFF)).cast[DType.uint32]()
        var hi = (raw >> 32).cast[DType.uint32]()
        var u32_8 = lo.interleave(hi)
        var idx = u32_8 & UInt32(0xFF)
        var rabs = u32_8 >> 9
        var sign_bits = (u32_8 & UInt32(0x100)) << 23
        var k_vec: SIMD[DType.uint32, 8]
        var w_vec: SIMD[DType.float32, 8]
        comptime if use_gather:
            var idx32 = idx.cast[DType.int32]()
            k_vec = ki_ptr.unsafe_gather(idx32)
            w_vec = wi_ptr.unsafe_gather(idx32)
        else:
            k_vec = SIMD[DType.uint32, 8](
                ki[Int(idx[0])],
                ki[Int(idx[1])],
                ki[Int(idx[2])],
                ki[Int(idx[3])],
                ki[Int(idx[4])],
                ki[Int(idx[5])],
                ki[Int(idx[6])],
                ki[Int(idx[7])],
            )
            w_vec = SIMD[DType.float32, 8](
                wi[Int(idx[0])],
                wi[Int(idx[1])],
                wi[Int(idx[2])],
                wi[Int(idx[3])],
                wi[Int(idx[4])],
                wi[Int(idx[5])],
                wi[Int(idx[6])],
                wi[Int(idx[7])],
            )
        if rabs.lt(k_vec).reduce_and():
            var mag = rabs.cast[DType.float32]() * w_vec
            var x = bitcast[DType.float32](
                bitcast[DType.uint32](mag) ^ sign_bits
            )
            dst.unsafe_store[width=8](i, x)
            i += 8
        else:
            core.ctr = saved_ctr.copy()
            core.buffer_pos = 4
            core.has_uint32 = False
            for k in range(8):
                dst.unsafe_store(
                    i + k, _zig_normal_f32_philox(core, ki, wi, fi)
                )
            i += 8

    while i < count:
        dst.unsafe_store(i, _zig_normal_f32_philox(core, ki, wi, fi))
        i += 1


# ---------------------------------------------------------------------------
# AVX2 speculative rewind-on-miss Ziggurat: standard_exponential & exponential
# ---------------------------------------------------------------------------


def _fill_exp_f64_pcg(
    mut core: _PCG64Core,
    dst: Pointer[Float64, MutUntrackedOrigin],
    count: Int,
    scale: Float64 = 1.0,
    scaled: Bool = False,
):
    var ke = materialize[KE_DOUBLE]()
    var we = materialize[WE_DOUBLE]()
    var fe = materialize[FE_DOUBLE]()

    var i = 0
    if count >= 4:
        var inc = core.inc
        var c4 = inc * PCG64_ADD4_FACTOR
        var s_prev = core.state
        var s1 = s_prev * PCG64_MULT + inc
        var s2 = s1 * PCG64_MULT + inc
        var s3 = s2 * PCG64_MULT + inc
        var s4 = s3 * PCG64_MULT + inc
        var v_scale = SIMD[DType.float64, 4](scale)
        var limit = count - 4
        while i <= limit:
            var raw = SIMD[DType.uint64, 4](
                _pcg64_output(s1),
                _pcg64_output(s2),
                _pcg64_output(s3),
                _pcg64_output(s4),
            )
            var idx = (raw >> 3) & UInt64(0xFF)
            var ri = raw >> 11
            var i0 = Int(idx[0])
            var i1 = Int(idx[1])
            var i2 = Int(idx[2])
            var i3 = Int(idx[3])
            var k_vec = SIMD[DType.uint64, 4](ke[i0], ke[i1], ke[i2], ke[i3])
            var w_vec = SIMD[DType.float64, 4](we[i0], we[i1], we[i2], we[i3])
            if ri.lt(k_vec).reduce_and():
                var x = ri.cast[DType.float64]() * w_vec
                if scaled:
                    dst.unsafe_store[width=4](i, x * v_scale)
                else:
                    dst.unsafe_store[width=4](i, x)
                s_prev = s4
                i += 4
                if i <= limit:
                    s1 = s1 * PCG64_MULT4 + c4
                    s2 = s2 * PCG64_MULT4 + c4
                    s3 = s3 * PCG64_MULT4 + c4
                    s4 = s4 * PCG64_MULT4 + c4
            else:
                core.state = s_prev
                for k in range(4):
                    var val = _zig_exp_f64_pcg(core, ke, we, fe)
                    dst.unsafe_store(i + k, scale * val if scaled else val)
                i += 4
                s_prev = core.state
                if i <= limit:
                    s1 = s_prev * PCG64_MULT + inc
                    s2 = s1 * PCG64_MULT + inc
                    s3 = s2 * PCG64_MULT + inc
                    s4 = s3 * PCG64_MULT + inc
        core.state = s_prev
    while i < count:
        var val = _zig_exp_f64_pcg(core, ke, we, fe)
        dst.unsafe_store(i, scale * val if scaled else val)
        i += 1


def _fill_exp_f64_philox(
    mut core: _PhiloxCore,
    dst: Pointer[Float64, MutUntrackedOrigin],
    count: Int,
    scale: Float64 = 1.0,
    scaled: Bool = False,
):
    var ke = materialize[KE_DOUBLE]()
    var we = materialize[WE_DOUBLE]()
    var fe = materialize[FE_DOUBLE]()
    var v_scale = SIMD[DType.float64, 4](scale)
    var k0 = core.key[0]
    var k1 = core.key[1]

    var i = 0
    while count - i >= 4:
        if core.buffer_pos < 4:
            var val = _zig_exp_f64_philox(core, ke, we, fe)
            dst.unsafe_store(i, scale * val if scaled else val)
            i += 1
            continue
        var saved_ctr = core.ctr.copy()
        _ctr_inc_1(core.ctr)
        var raw = _philox4x64_10_scalar(
            core.ctr[0], core.ctr[1], core.ctr[2], core.ctr[3], k0, k1
        )
        var idx = (raw >> 3) & UInt64(0xFF)
        var ri = raw >> 11
        var i0 = Int(idx[0])
        var i1 = Int(idx[1])
        var i2 = Int(idx[2])
        var i3 = Int(idx[3])
        var k_vec = SIMD[DType.uint64, 4](ke[i0], ke[i1], ke[i2], ke[i3])
        var w_vec = SIMD[DType.float64, 4](we[i0], we[i1], we[i2], we[i3])
        if ri.lt(k_vec).reduce_and():
            var x = ri.cast[DType.float64]() * w_vec
            if scaled:
                dst.unsafe_store[width=4](i, x * v_scale)
            else:
                dst.unsafe_store[width=4](i, x)
            i += 4
        else:
            core.ctr = saved_ctr.copy()
            core.buffer_pos = 4
            for k in range(4):
                var val = _zig_exp_f64_philox(core, ke, we, fe)
                dst.unsafe_store(i + k, scale * val if scaled else val)
            i += 4

    while i < count:
        var val = _zig_exp_f64_philox(core, ke, we, fe)
        dst.unsafe_store(i, scale * val if scaled else val)
        i += 1


def _fill_exp_f32_pcg(
    mut core: _PCG64Core,
    dst: Pointer[Float32, MutUntrackedOrigin],
    count: Int,
):
    var ke = materialize[KE_FLOAT]()
    var we = materialize[WE_FLOAT]()
    var fe = materialize[FE_FLOAT]()

    var i = 0
    while core.has_uint32 and i < count:
        dst.unsafe_store(i, _zig_exp_f32_pcg(core, ke, we, fe))
        i += 1

    if count - i >= 8:
        var inc = core.inc
        var c4 = inc * PCG64_ADD4_FACTOR
        var s_prev = core.state
        var s1 = s_prev * PCG64_MULT + inc
        var s2 = s1 * PCG64_MULT + inc
        var s3 = s2 * PCG64_MULT + inc
        var s4 = s3 * PCG64_MULT + inc
        var limit = count - 8
        while i <= limit:
            var raw = SIMD[DType.uint64, 4](
                _pcg64_output(s1),
                _pcg64_output(s2),
                _pcg64_output(s3),
                _pcg64_output(s4),
            )
            var lo = (raw & UInt64(0xFFFFFFFF)).cast[DType.uint32]()
            var hi = (raw >> 32).cast[DType.uint32]()
            var u32_8 = lo.interleave(hi)
            var idx = (u32_8 >> 1) & UInt32(0xFF)
            var ri = u32_8 >> 9
            var k_vec = SIMD[DType.uint32, 8](
                ke[Int(idx[0])],
                ke[Int(idx[1])],
                ke[Int(idx[2])],
                ke[Int(idx[3])],
                ke[Int(idx[4])],
                ke[Int(idx[5])],
                ke[Int(idx[6])],
                ke[Int(idx[7])],
            )
            var w_vec = SIMD[DType.float32, 8](
                we[Int(idx[0])],
                we[Int(idx[1])],
                we[Int(idx[2])],
                we[Int(idx[3])],
                we[Int(idx[4])],
                we[Int(idx[5])],
                we[Int(idx[6])],
                we[Int(idx[7])],
            )
            if ri.lt(k_vec).reduce_and():
                dst.unsafe_store[width=8](i, ri.cast[DType.float32]() * w_vec)
                s_prev = s4
                i += 8
                if i <= limit:
                    s1 = s1 * PCG64_MULT4 + c4
                    s2 = s2 * PCG64_MULT4 + c4
                    s3 = s3 * PCG64_MULT4 + c4
                    s4 = s4 * PCG64_MULT4 + c4
            else:
                core.state = s_prev
                core.has_uint32 = False
                for k in range(8):
                    dst.unsafe_store(i + k, _zig_exp_f32_pcg(core, ke, we, fe))
                i += 8
                while core.has_uint32 and i < count:
                    dst.unsafe_store(i, _zig_exp_f32_pcg(core, ke, we, fe))
                    i += 1
                s_prev = core.state
                if i <= limit:
                    s1 = s_prev * PCG64_MULT + inc
                    s2 = s1 * PCG64_MULT + inc
                    s3 = s2 * PCG64_MULT + inc
                    s4 = s3 * PCG64_MULT + inc
        core.state = s_prev
    while i < count:
        dst.unsafe_store(i, _zig_exp_f32_pcg(core, ke, we, fe))
        i += 1


def _fill_exp_f32_philox(
    mut core: _PhiloxCore,
    dst: Pointer[Float32, MutUntrackedOrigin],
    count: Int,
):
    var ke = materialize[KE_FLOAT]()
    var we = materialize[WE_FLOAT]()
    var fe = materialize[FE_FLOAT]()
    var k0 = core.key[0]
    var k1 = core.key[1]

    var i = 0
    while count - i >= 8:
        if core.has_uint32 or core.buffer_pos < 4:
            dst.unsafe_store(i, _zig_exp_f32_philox(core, ke, we, fe))
            i += 1
            continue
        var saved_ctr = core.ctr.copy()
        _ctr_inc_1(core.ctr)
        var raw = _philox4x64_10_scalar(
            core.ctr[0], core.ctr[1], core.ctr[2], core.ctr[3], k0, k1
        )
        var lo = (raw & UInt64(0xFFFFFFFF)).cast[DType.uint32]()
        var hi = (raw >> 32).cast[DType.uint32]()
        var u32_8 = lo.interleave(hi)
        var idx = (u32_8 >> 1) & UInt32(0xFF)
        var ri = u32_8 >> 9
        var k_vec = SIMD[DType.uint32, 8](
            ke[Int(idx[0])],
            ke[Int(idx[1])],
            ke[Int(idx[2])],
            ke[Int(idx[3])],
            ke[Int(idx[4])],
            ke[Int(idx[5])],
            ke[Int(idx[6])],
            ke[Int(idx[7])],
        )
        var w_vec = SIMD[DType.float32, 8](
            we[Int(idx[0])],
            we[Int(idx[1])],
            we[Int(idx[2])],
            we[Int(idx[3])],
            we[Int(idx[4])],
            we[Int(idx[5])],
            we[Int(idx[6])],
            we[Int(idx[7])],
        )
        if ri.lt(k_vec).reduce_and():
            dst.unsafe_store[width=8](i, ri.cast[DType.float32]() * w_vec)
            i += 8
        else:
            core.ctr = saved_ctr.copy()
            core.buffer_pos = 4
            core.has_uint32 = False
            for k in range(8):
                dst.unsafe_store(i + k, _zig_exp_f32_philox(core, ke, we, fe))
            i += 8

    while i < count:
        dst.unsafe_store(i, _zig_exp_f32_philox(core, ke, we, fe))
        i += 1


# ---------------------------------------------------------------------------
# Public dispatchers for RND-1 distributions & bytes
# ---------------------------------------------------------------------------


def _resolve_fill_dest(
    size: Optional[List[Int]],
    dtype: DTypeDesc,
    out_opt: Optional[NDArray],
    c_only: Bool,
) raises -> NDArray:
    """Resolve and validate the output ``NDArray`` for fill-family methods."""
    var validated = validate_fill_out(out_opt, size, dtype, c_only)
    if validated:
        return validated.value()
    if size:
        var req = size.value().copy()
        _ = validate_shape(req)
        return empty(req, dtype)
    return empty(List[Int](), dtype)


def dist_random(
    bg: BitGenerator,
    size: Optional[List[Int]],
    dtype: DTypeDesc,
    out_opt: Optional[NDArray],
) raises -> NDArray:
    """Implement ``Generator.random(size, dtype, out)``."""
    if dtype.code != DTypeCode.FLOAT64 and dtype.code != DTypeCode.FLOAT32:
        raise unsupported_dtype_error(dtype, "random")
    var dst = _resolve_fill_dest(size, dtype, out_opt, False)
    var total = dst.size()
    if total == 0:
        return dst^
    if dtype.code == DTypeCode.FLOAT64:
        var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
        if bg._kind == BITGEN_PCG64:
            _fill_random_f64_pcg(bg._pcg.value()._impl[], ptr, total)
        else:
            _fill_random_f64_philox(bg._philox.value()._impl[], ptr, total)
    else:
        var ptr = dst.data_ptr().unsafe_bitcast[Float32]()
        if bg._kind == BITGEN_PCG64:
            _fill_random_f32_pcg(bg._pcg.value()._impl[], ptr, total)
        else:
            _fill_random_f32_philox(bg._philox.value()._impl[], ptr, total)
    _ = dst.size()
    return dst^


def dist_uniform_scalar(
    bg: BitGenerator,
    low: Float64,
    high: Float64,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.uniform(low, high, size)`` for scalar bounds."""
    var span = high - low
    if not isfinite(span):
        raise overflow_error("high - low range exceeds valid bounds")
    if span < 0.0:
        raise value_error("high - low < 0")
    var shape = size.value().copy() if size else List[Int]()
    var total = validate_shape(shape)
    var dst = empty(shape, DTypeDesc(DTypeCode.FLOAT64))
    if total == 0:
        return dst^
    var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
    var offset = 0
    while offset < total:
        var chunk = min(_L1_TILE_F64, total - offset)
        var tile_ptr = ptr.unsafe_offset(offset)
        if bg._kind == BITGEN_PCG64:
            _fill_random_f64_pcg(
                bg._pcg.value()._impl[], tile_ptr, chunk, span, True
            )
        else:
            _fill_random_f64_philox(
                bg._philox.value()._impl[], tile_ptr, chunk, span, True
            )
        _add_offset_f64_no_fma(tile_ptr, chunk, low)
        offset += chunk
    _ = dst.size()
    return dst^


def _load_f64_at(imm arr: NDArray, byte_offset: Int) raises -> Float64:
    """Read a single element of ``arr`` at ``byte_offset`` as ``Float64``."""
    return load_scalar_value(
        arr._buffer[].ptr, byte_offset, arr.dtype()
    ).as_float64()


def _advance_odometer(
    mut coords: List[Int], imm shape: List[Int], ndim: Int
) -> Bool:
    """Increment C-order N-D coordinates; return False when exhausted."""
    var ax = ndim - 1
    while ax >= 0:
        coords[ax] += 1
        if coords[ax] < shape[ax]:
            return True
        coords[ax] = 0
        ax -= 1
    return False


def _offset_for(
    imm coords: List[Int], imm strides: List[Int], base_offset: Int
) -> Int:
    var off = base_offset
    for ax in range(len(coords)):
        off += coords[ax] * strides[ax]
    return off


def dist_uniform_array(
    bg: BitGenerator,
    low_arr: NDArray,
    high_arr: NDArray,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.uniform(low, high, size)`` with broadcast array bounds.
    """
    var shapes = List[List[Int]](capacity=2)
    shapes.append(array_shape(low_arr))
    shapes.append(array_shape(high_arr))
    var out_shape = broadcast_param_shapes(shapes, size)
    var total = validate_shape(out_shape)
    var ndim = len(out_shape)
    var low_strides = effective_strides(
        array_shape(low_arr), array_strides(low_arr), out_shape
    )
    var high_strides = effective_strides(
        array_shape(high_arr), array_strides(high_arr), out_shape
    )

    # NumPy validates every broadcast element before drawing any PRNG values.
    if total > 0:
        var coords = List[Int](length=ndim, fill=0)
        for _ in range(total):
            var lo = _load_f64_at(
                low_arr, _offset_for(coords, low_strides, low_arr.offset())
            )
            var hi = _load_f64_at(
                high_arr, _offset_for(coords, high_strides, high_arr.offset())
            )
            var span = hi - lo
            if not isfinite(span):
                raise overflow_error("high - low range exceeds valid bounds")
            if span < 0.0:
                raise value_error("high - low < 0")
            _ = _advance_odometer(coords, out_shape, ndim)

    var dst = empty(out_shape, DTypeDesc(DTypeCode.FLOAT64))
    if total == 0:
        return dst^
    var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
    var coords = List[Int](length=ndim, fill=0)
    for idx in range(total):
        var lo = _load_f64_at(
            low_arr, _offset_for(coords, low_strides, low_arr.offset())
        )
        var hi = _load_f64_at(
            high_arr, _offset_for(coords, high_strides, high_arr.offset())
        )
        var u = bg.next_double()
        ptr.unsafe_store(idx, lo + (hi - lo) * u)
        _ = _advance_odometer(coords, out_shape, ndim)
    _ = low_arr.size()
    _ = high_arr.size()
    _ = dst.size()
    return dst^


def dist_standard_normal(
    bg: BitGenerator,
    size: Optional[List[Int]],
    dtype: DTypeDesc,
    out_opt: Optional[NDArray],
) raises -> NDArray:
    """Implement ``Generator.standard_normal(size, dtype, out)``."""
    if dtype.code != DTypeCode.FLOAT64 and dtype.code != DTypeCode.FLOAT32:
        raise unsupported_dtype_error(dtype, "standard_normal")
    var dst = _resolve_fill_dest(size, dtype, out_opt, False)
    var total = dst.size()
    if total == 0:
        return dst^
    if dtype.code == DTypeCode.FLOAT64:
        var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
        if bg._kind == BITGEN_PCG64:
            _fill_normal_f64_pcg(bg._pcg.value()._impl[], ptr, total)
        else:
            _fill_normal_f64_philox(bg._philox.value()._impl[], ptr, total)
    else:
        var ptr = dst.data_ptr().unsafe_bitcast[Float32]()
        if bg._kind == BITGEN_PCG64:
            _fill_normal_f32_pcg(bg._pcg.value()._impl[], ptr, total)
        else:
            _fill_normal_f32_philox(bg._philox.value()._impl[], ptr, total)
    _ = dst.size()
    return dst^


def dist_normal_scalar(
    bg: BitGenerator,
    loc: Float64,
    scale: Float64,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.normal(loc, scale, size)`` for scalar parameters.
    """
    if scale < 0.0:
        raise value_error("scale < 0")
    var shape = size.value().copy() if size else List[Int]()
    var total = validate_shape(shape)
    var dst = empty(shape, DTypeDesc(DTypeCode.FLOAT64))
    if total == 0:
        return dst^
    var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
    var offset = 0
    while offset < total:
        var chunk = min(_L1_TILE_F64, total - offset)
        var tile_ptr = ptr.unsafe_offset(offset)
        if bg._kind == BITGEN_PCG64:
            _fill_normal_f64_pcg(
                bg._pcg.value()._impl[], tile_ptr, chunk, scale, True
            )
        else:
            _fill_normal_f64_philox(
                bg._philox.value()._impl[], tile_ptr, chunk, scale, True
            )
        _add_offset_f64_no_fma(tile_ptr, chunk, loc)
        offset += chunk
    _ = dst.size()
    return dst^


def dist_normal_array(
    bg: BitGenerator,
    loc_arr: NDArray,
    scale_arr: NDArray,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.normal(loc, scale, size)`` with broadcast array parameters.
    """
    var shapes = List[List[Int]](capacity=2)
    shapes.append(array_shape(loc_arr))
    shapes.append(array_shape(scale_arr))
    var out_shape = broadcast_param_shapes(shapes, size)
    var total = validate_shape(out_shape)
    var ndim = len(out_shape)
    var loc_strides = effective_strides(
        array_shape(loc_arr), array_strides(loc_arr), out_shape
    )
    var scale_strides = effective_strides(
        array_shape(scale_arr), array_strides(scale_arr), out_shape
    )

    if total > 0:
        var coords = List[Int](length=ndim, fill=0)
        for _ in range(total):
            var sc = _load_f64_at(
                scale_arr,
                _offset_for(coords, scale_strides, scale_arr.offset()),
            )
            if sc < 0.0:
                raise value_error("scale < 0")
            _ = _advance_odometer(coords, out_shape, ndim)

    var dst = empty(out_shape, DTypeDesc(DTypeCode.FLOAT64))
    if total == 0:
        return dst^
    var ki = materialize[KI_DOUBLE]()
    var wi = materialize[WI_DOUBLE]()
    var fi = materialize[FI_DOUBLE]()
    var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
    var coords = List[Int](length=ndim, fill=0)
    if bg._kind == BITGEN_PCG64:
        ref core = bg._pcg.value()._impl[]
        for idx in range(total):
            var lc = _load_f64_at(
                loc_arr, _offset_for(coords, loc_strides, loc_arr.offset())
            )
            var sc = _load_f64_at(
                scale_arr,
                _offset_for(coords, scale_strides, scale_arr.offset()),
            )
            ptr.unsafe_store(
                idx, lc + sc * _zig_normal_f64_pcg(core, ki, wi, fi)
            )
            _ = _advance_odometer(coords, out_shape, ndim)
    else:
        ref core = bg._philox.value()._impl[]
        for idx in range(total):
            var lc = _load_f64_at(
                loc_arr, _offset_for(coords, loc_strides, loc_arr.offset())
            )
            var sc = _load_f64_at(
                scale_arr,
                _offset_for(coords, scale_strides, scale_arr.offset()),
            )
            ptr.unsafe_store(
                idx, lc + sc * _zig_normal_f64_philox(core, ki, wi, fi)
            )
            _ = _advance_odometer(coords, out_shape, ndim)
    _ = loc_arr.size()
    _ = scale_arr.size()
    _ = dst.size()
    return dst^


def dist_standard_exponential(
    bg: BitGenerator,
    size: Optional[List[Int]],
    dtype: DTypeDesc,
    method: String,
    out_opt: Optional[NDArray],
) raises -> NDArray:
    """Implement ``Generator.standard_exponential(size, dtype, method, out)``.
    """
    if dtype.code != DTypeCode.FLOAT64 and dtype.code != DTypeCode.FLOAT32:
        raise unsupported_dtype_error(dtype, "standard_exponential")
    var dst = _resolve_fill_dest(size, dtype, out_opt, False)
    var total = dst.size()
    if total == 0:
        return dst^
    var use_zig = method == "zig"
    if dtype.code == DTypeCode.FLOAT64:
        var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
        if use_zig:
            if bg._kind == BITGEN_PCG64:
                _fill_exp_f64_pcg(bg._pcg.value()._impl[], ptr, total)
            else:
                _fill_exp_f64_philox(bg._philox.value()._impl[], ptr, total)
        else:
            for i in range(total):
                ptr.unsafe_store(i, -libm_log1p(-bg.next_double()))
    else:
        var ptr = dst.data_ptr().unsafe_bitcast[Float32]()
        if use_zig:
            if bg._kind == BITGEN_PCG64:
                _fill_exp_f32_pcg(bg._pcg.value()._impl[], ptr, total)
            else:
                _fill_exp_f32_philox(bg._philox.value()._impl[], ptr, total)
        else:
            for i in range(total):
                ptr.unsafe_store(
                    i, -Float32(libm_log1p(-Float64(bg.next_float())))
                )
    _ = dst.size()
    return dst^


def dist_exponential_scalar(
    bg: BitGenerator,
    scale: Float64,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.exponential(scale, size)`` for scalar ``scale``."""
    if scale < 0.0:
        raise value_error("scale < 0")
    var shape = size.value().copy() if size else List[Int]()
    var total = validate_shape(shape)
    var dst = empty(shape, DTypeDesc(DTypeCode.FLOAT64))
    if total == 0:
        return dst^
    var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
    if bg._kind == BITGEN_PCG64:
        _fill_exp_f64_pcg(bg._pcg.value()._impl[], ptr, total, scale, True)
    else:
        _fill_exp_f64_philox(
            bg._philox.value()._impl[], ptr, total, scale, True
        )
    _ = dst.size()
    return dst^


def dist_exponential_array(
    bg: BitGenerator,
    scale_arr: NDArray,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.exponential(scale, size)`` with broadcast array ``scale``.
    """
    var shapes = List[List[Int]](capacity=1)
    shapes.append(array_shape(scale_arr))
    var out_shape = broadcast_param_shapes(shapes, size)
    var total = validate_shape(out_shape)
    var ndim = len(out_shape)
    var scale_strides = effective_strides(
        array_shape(scale_arr), array_strides(scale_arr), out_shape
    )

    if total > 0:
        var coords = List[Int](length=ndim, fill=0)
        for _ in range(total):
            var sc = _load_f64_at(
                scale_arr,
                _offset_for(coords, scale_strides, scale_arr.offset()),
            )
            if sc < 0.0:
                raise value_error("scale < 0")
            _ = _advance_odometer(coords, out_shape, ndim)

    var dst = empty(out_shape, DTypeDesc(DTypeCode.FLOAT64))
    if total == 0:
        return dst^
    var ke = materialize[KE_DOUBLE]()
    var we = materialize[WE_DOUBLE]()
    var fe = materialize[FE_DOUBLE]()
    var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
    var coords = List[Int](length=ndim, fill=0)
    if bg._kind == BITGEN_PCG64:
        ref core = bg._pcg.value()._impl[]
        for idx in range(total):
            var sc = _load_f64_at(
                scale_arr,
                _offset_for(coords, scale_strides, scale_arr.offset()),
            )
            ptr.unsafe_store(idx, sc * _zig_exp_f64_pcg(core, ke, we, fe))
            _ = _advance_odometer(coords, out_shape, ndim)
    else:
        ref core = bg._philox.value()._impl[]
        for idx in range(total):
            var sc = _load_f64_at(
                scale_arr,
                _offset_for(coords, scale_strides, scale_arr.offset()),
            )
            ptr.unsafe_store(idx, sc * _zig_exp_f64_philox(core, ke, we, fe))
            _ = _advance_odometer(coords, out_shape, ndim)
    _ = scale_arr.size()
    _ = dst.size()
    return dst^


def dist_bytes(bg: BitGenerator, length: Int) raises -> List[UInt8]:
    """Implement ``Generator.bytes(length)`` (exact little-endian ``next_uint32`` extraction).
    """
    if length < 0:
        raise value_error("negative dimensions are not allowed")
    var out = List[UInt8](capacity=length)
    var n_full = length // 4
    var rem = length % 4
    for _ in range(n_full):
        var w = bg.next_uint32()
        out.append(UInt8(w & UInt32(0xFF)))
        out.append(UInt8((w >> 8) & UInt32(0xFF)))
        out.append(UInt8((w >> 16) & UInt32(0xFF)))
        out.append(UInt8((w >> 24) & UInt32(0xFF)))
    if rem > 0:
        var w = bg.next_uint32()
        for b in range(rem):
            out.append(UInt8((w >> UInt32(8 * b)) & UInt32(0xFF)))
    return out^


# ---------------------------------------------------------------------------
# Scientific distributions (RND-2): gamma, beta, chisquare, binomial, poisson
# ---------------------------------------------------------------------------


comptime _TWO_PI: Float64 = 6.283185307179586476925286766559


@always_inline
def _zig_normal_f64_bg(
    bg: BitGenerator,
    imm ki: Array[UInt64, 256],
    imm wi: Array[Float64, 256],
    imm fi: Array[Float64, 256],
) -> Float64:
    if bg._kind == BITGEN_PCG64:
        return _zig_normal_f64_pcg(bg._pcg.value()._impl[], ki, wi, fi)
    return _zig_normal_f64_philox(bg._philox.value()._impl[], ki, wi, fi)


@always_inline
def _zig_normal_f32_bg(
    bg: BitGenerator,
    imm ki: Array[UInt32, 256],
    imm wi: Array[Float32, 256],
    imm fi: Array[Float32, 256],
) -> Float32:
    if bg._kind == BITGEN_PCG64:
        return _zig_normal_f32_pcg(bg._pcg.value()._impl[], ki, wi, fi)
    return _zig_normal_f32_philox(bg._philox.value()._impl[], ki, wi, fi)


@always_inline
def _zig_exp_f64_bg(
    bg: BitGenerator,
    imm ke: Array[UInt64, 256],
    imm we: Array[Float64, 256],
    imm fe: Array[Float64, 256],
) -> Float64:
    if bg._kind == BITGEN_PCG64:
        return _zig_exp_f64_pcg(bg._pcg.value()._impl[], ke, we, fe)
    return _zig_exp_f64_philox(bg._philox.value()._impl[], ke, we, fe)


@always_inline
def _zig_exp_f32_bg(
    bg: BitGenerator,
    imm ke: Array[UInt32, 256],
    imm we: Array[Float32, 256],
    imm fe: Array[Float32, 256],
) -> Float32:
    if bg._kind == BITGEN_PCG64:
        return _zig_exp_f32_pcg(bg._pcg.value()._impl[], ke, we, fe)
    return _zig_exp_f32_philox(bg._philox.value()._impl[], ke, we, fe)


def _sample_standard_gamma_f64(
    bg: BitGenerator,
    shape: Float64,
    imm ki: Array[UInt64, 256],
    imm wi: Array[Float64, 256],
    imm fi: Array[Float64, 256],
    imm ke: Array[UInt64, 256],
    imm we: Array[Float64, 256],
    imm fe: Array[Float64, 256],
) -> Float64:
    """Draw one ``Float64`` sample from ``standard_gamma(shape)`` (NumPy 2.5.5).
    """
    if isnan(shape) or not isfinite(shape):
        return shape
    if shape == 1.0:
        return _zig_exp_f64_bg(bg, ke, we, fe)
    if shape == 0.0:
        return 0.0
    if shape < 1.0:
        while True:
            var u = bg.next_double()
            var v = _zig_exp_f64_bg(bg, ke, we, fe)
            if u <= 1.0 - shape:
                var x = libm_pow(u, 1.0 / shape)
                if x <= v:
                    return x
            else:
                var y = -libm_log((1.0 - u) / shape)
                var x = libm_pow(
                    _add_f64_no_fma(1.0 - shape, shape * y), 1.0 / shape
                )
                if x <= v + y:
                    return x
    var b = shape - 1.0 / 3.0
    var c = 1.0 / libm_sqrt(9.0 * b)
    while True:
        var x: Float64
        var v: Float64
        while True:
            x = _zig_normal_f64_bg(bg, ki, wi, fi)
            v = _add_f64_no_fma(1.0, c * x)
            if v > 0.0:
                break
        v = v * v * v
        var u = bg.next_double()
        var x2 = x * x
        if u < _add_f64_no_fma(1.0, -(0.0331 * x2 * x2)):
            return b * v
        if libm_log(u) < _add_f64_no_fma(0.5 * x2, b * (1.0 - v + libm_log(v))):
            return b * v


def _sample_standard_gamma_f32(
    bg: BitGenerator,
    shape: Float32,
    imm ki: Array[UInt32, 256],
    imm wi: Array[Float32, 256],
    imm fi: Array[Float32, 256],
    imm ke: Array[UInt32, 256],
    imm we: Array[Float32, 256],
    imm fe: Array[Float32, 256],
) -> Float32:
    """Draw one ``Float32`` sample from ``standard_gamma(shape)`` (NumPy 2.5.5).
    """
    if isnan(shape) or not isfinite(shape):
        return shape
    if shape == Float32(1.0):
        return _zig_exp_f32_bg(bg, ke, we, fe)
    if shape == Float32(0.0):
        return Float32(0.0)
    if shape < Float32(1.0):
        while True:
            var u = bg.next_float()
            var v = _zig_exp_f32_bg(bg, ke, we, fe)
            if u <= Float32(1.0) - shape:
                var x = libm_powf(u, Float32(1.0) / shape)
                if x <= v:
                    return x
            else:
                var y = -libm_logf((Float32(1.0) - u) / shape)
                var x = libm_powf(
                    _add_f32_no_fma(Float32(1.0) - shape, shape * y),
                    Float32(1.0) / shape,
                )
                if x <= v + y:
                    return x
    var b = shape - Float32(1.0 / 3.0)
    var c = Float32(1.0) / libm_sqrtf(Float32(9.0) * b)
    while True:
        var x: Float32
        var v: Float32
        while True:
            x = _zig_normal_f32_bg(bg, ki, wi, fi)
            v = _add_f32_no_fma(Float32(1.0), c * x)
            if v > Float32(0.0):
                break
        v = v * v * v
        var u = bg.next_float()
        var x2 = x * x
        if u < _add_f32_no_fma(Float32(1.0), -(Float32(0.0331) * x2 * x2)):
            return b * v
        if libm_logf(u) < _add_f32_no_fma(
            Float32(0.5) * x2, b * (Float32(1.0) - v + libm_logf(v))
        ):
            return b * v


def dist_standard_gamma_scalar(
    bg: BitGenerator,
    shape: Float64,
    size: Optional[List[Int]],
    dtype: DTypeDesc,
    out_opt: Optional[NDArray],
) raises -> NDArray:
    """Implement ``Generator.standard_gamma(shape, size, dtype, out)`` for scalar ``shape``.
    """
    if dtype.code != DTypeCode.FLOAT64 and dtype.code != DTypeCode.FLOAT32:
        raise unsupported_dtype_error(dtype, "standard_gamma")
    var dst = _resolve_fill_dest(size, dtype, out_opt, True)
    if shape < 0.0:
        raise value_error("shape < 0")
    var total = dst.size()
    if total == 0:
        return dst^
    if dtype.code == DTypeCode.FLOAT64:
        var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
        if shape == 1.0:
            if bg._kind == BITGEN_PCG64:
                _fill_exp_f64_pcg(bg._pcg.value()._impl[], ptr, total)
            else:
                _fill_exp_f64_philox(bg._philox.value()._impl[], ptr, total)
        elif shape == 0.0 or isnan(shape) or not isfinite(shape):
            for i in range(total):
                ptr.unsafe_store(i, shape)
        else:
            var ki = materialize[KI_DOUBLE]()
            var wi = materialize[WI_DOUBLE]()
            var fi = materialize[FI_DOUBLE]()
            var ke = materialize[KE_DOUBLE]()
            var we = materialize[WE_DOUBLE]()
            var fe = materialize[FE_DOUBLE]()
            for i in range(total):
                ptr.unsafe_store(
                    i,
                    _sample_standard_gamma_f64(
                        bg, shape, ki, wi, fi, ke, we, fe
                    ),
                )
    else:
        var ptr = dst.data_ptr().unsafe_bitcast[Float32]()
        var s32 = Float32(shape)
        if s32 == Float32(1.0):
            if bg._kind == BITGEN_PCG64:
                _fill_exp_f32_pcg(bg._pcg.value()._impl[], ptr, total)
            else:
                _fill_exp_f32_philox(bg._philox.value()._impl[], ptr, total)
        elif s32 == Float32(0.0) or isnan(s32) or not isfinite(s32):
            for i in range(total):
                ptr.unsafe_store(i, s32)
        else:
            var ki = materialize[KI_FLOAT]()
            var wi = materialize[WI_FLOAT]()
            var fi = materialize[FI_FLOAT]()
            var ke = materialize[KE_FLOAT]()
            var we = materialize[WE_FLOAT]()
            var fe = materialize[FE_FLOAT]()
            for i in range(total):
                ptr.unsafe_store(
                    i,
                    _sample_standard_gamma_f32(bg, s32, ki, wi, fi, ke, we, fe),
                )
    _ = dst.size()
    return dst^


def dist_standard_gamma_array(
    bg: BitGenerator,
    shape_arr: NDArray,
    size: Optional[List[Int]],
    dtype: DTypeDesc,
    out_opt: Optional[NDArray],
) raises -> NDArray:
    """Implement ``Generator.standard_gamma(shape, size, dtype, out)`` for array ``shape``.
    """
    if dtype.code != DTypeCode.FLOAT64 and dtype.code != DTypeCode.FLOAT32:
        raise unsupported_dtype_error(dtype, "standard_gamma")
    var validated = validate_fill_out(out_opt, size, dtype, True)
    var target_size: Optional[List[Int]]
    if validated:
        target_size = Optional[List[Int]](array_shape(validated.value()))
    else:
        target_size = Optional[List[Int]](size.value().copy()) if size else None
    var shapes = List[List[Int]](capacity=1)
    shapes.append(array_shape(shape_arr))
    var out_shape = broadcast_param_shapes(shapes, target_size)
    var total = validate_shape(out_shape)
    var ndim = len(out_shape)
    var sh_strides = effective_strides(
        array_shape(shape_arr), array_strides(shape_arr), out_shape
    )

    if total > 0:
        var coords = List[Int](length=ndim, fill=0)
        for _ in range(total):
            var s = _load_f64_at(
                shape_arr, _offset_for(coords, sh_strides, shape_arr.offset())
            )
            if s < 0.0:
                raise value_error("shape < 0")
            _ = _advance_odometer(coords, out_shape, ndim)

    var dst = validated.value() if validated else empty(out_shape, dtype)
    if total == 0:
        return dst^
    var coords = List[Int](length=ndim, fill=0)
    if dtype.code == DTypeCode.FLOAT64:
        var ki = materialize[KI_DOUBLE]()
        var wi = materialize[WI_DOUBLE]()
        var fi = materialize[FI_DOUBLE]()
        var ke = materialize[KE_DOUBLE]()
        var we = materialize[WE_DOUBLE]()
        var fe = materialize[FE_DOUBLE]()
        var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
        for idx in range(total):
            var s = _load_f64_at(
                shape_arr, _offset_for(coords, sh_strides, shape_arr.offset())
            )
            ptr.unsafe_store(
                idx,
                _sample_standard_gamma_f64(bg, s, ki, wi, fi, ke, we, fe),
            )
            _ = _advance_odometer(coords, out_shape, ndim)
    else:
        var ki = materialize[KI_FLOAT]()
        var wi = materialize[WI_FLOAT]()
        var fi = materialize[FI_FLOAT]()
        var ke = materialize[KE_FLOAT]()
        var we = materialize[WE_FLOAT]()
        var fe = materialize[FE_FLOAT]()
        var ptr = dst.data_ptr().unsafe_bitcast[Float32]()
        for idx in range(total):
            var s = Float32(
                _load_f64_at(
                    shape_arr,
                    _offset_for(coords, sh_strides, shape_arr.offset()),
                )
            )
            ptr.unsafe_store(
                idx,
                _sample_standard_gamma_f32(bg, s, ki, wi, fi, ke, we, fe),
            )
            _ = _advance_odometer(coords, out_shape, ndim)
    _ = shape_arr.size()
    _ = dst.size()
    return dst^


def dist_gamma_scalar(
    bg: BitGenerator,
    shape: Float64,
    scale: Float64,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.gamma(shape, scale, size)`` for scalar parameters.
    """
    if shape < 0.0:
        raise value_error("shape < 0")
    if scale < 0.0:
        raise value_error("scale < 0")
    var out_shape = size.value().copy() if size else List[Int]()
    var total = validate_shape(out_shape)
    var dst = empty(out_shape, DTypeDesc(DTypeCode.FLOAT64))
    if total == 0:
        return dst^
    var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
    if shape == 1.0:
        if bg._kind == BITGEN_PCG64:
            _fill_exp_f64_pcg(bg._pcg.value()._impl[], ptr, total, scale, True)
        else:
            _fill_exp_f64_philox(
                bg._philox.value()._impl[], ptr, total, scale, True
            )
    elif shape == 0.0 or isnan(shape) or not isfinite(shape):
        var val = scale * shape
        for i in range(total):
            ptr.unsafe_store(i, val)
    else:
        var ki = materialize[KI_DOUBLE]()
        var wi = materialize[WI_DOUBLE]()
        var fi = materialize[FI_DOUBLE]()
        var ke = materialize[KE_DOUBLE]()
        var we = materialize[WE_DOUBLE]()
        var fe = materialize[FE_DOUBLE]()
        for i in range(total):
            ptr.unsafe_store(
                i,
                scale
                * _sample_standard_gamma_f64(bg, shape, ki, wi, fi, ke, we, fe),
            )
    _ = dst.size()
    return dst^


def dist_gamma_array(
    bg: BitGenerator,
    shape_arr: NDArray,
    scale_arr: NDArray,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.gamma(shape, scale, size)`` with broadcast array parameters.
    """
    var shapes = List[List[Int]](capacity=2)
    shapes.append(array_shape(shape_arr))
    shapes.append(array_shape(scale_arr))
    var out_shape = broadcast_param_shapes(shapes, size)
    var total = validate_shape(out_shape)
    var ndim = len(out_shape)
    var sh_strides = effective_strides(
        array_shape(shape_arr), array_strides(shape_arr), out_shape
    )
    var sc_strides = effective_strides(
        array_shape(scale_arr), array_strides(scale_arr), out_shape
    )

    if total > 0:
        var coords = List[Int](length=ndim, fill=0)
        for _ in range(total):
            var s = _load_f64_at(
                shape_arr, _offset_for(coords, sh_strides, shape_arr.offset())
            )
            if s < 0.0:
                raise value_error("shape < 0")
            var sc = _load_f64_at(
                scale_arr, _offset_for(coords, sc_strides, scale_arr.offset())
            )
            if sc < 0.0:
                raise value_error("scale < 0")
            _ = _advance_odometer(coords, out_shape, ndim)

    var dst = empty(out_shape, DTypeDesc(DTypeCode.FLOAT64))
    if total == 0:
        return dst^
    var ki = materialize[KI_DOUBLE]()
    var wi = materialize[WI_DOUBLE]()
    var fi = materialize[FI_DOUBLE]()
    var ke = materialize[KE_DOUBLE]()
    var we = materialize[WE_DOUBLE]()
    var fe = materialize[FE_DOUBLE]()
    var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
    var coords = List[Int](length=ndim, fill=0)
    for idx in range(total):
        var s = _load_f64_at(
            shape_arr, _offset_for(coords, sh_strides, shape_arr.offset())
        )
        var sc = _load_f64_at(
            scale_arr, _offset_for(coords, sc_strides, scale_arr.offset())
        )
        ptr.unsafe_store(
            idx, sc * _sample_standard_gamma_f64(bg, s, ki, wi, fi, ke, we, fe)
        )
        _ = _advance_odometer(coords, out_shape, ndim)
    _ = shape_arr.size()
    _ = scale_arr.size()
    _ = dst.size()
    return dst^


def dist_chisquare_scalar(
    bg: BitGenerator,
    df: Float64,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.chisquare(df, size)`` for scalar ``df``."""
    if df <= 0.0:
        raise value_error("df <= 0")
    return dist_gamma_scalar(bg, 0.5 * df, 2.0, size)


def dist_chisquare_array(
    bg: BitGenerator,
    df_arr: NDArray,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.chisquare(df, size)`` with broadcast array ``df``.
    """
    var shapes = List[List[Int]](capacity=1)
    shapes.append(array_shape(df_arr))
    var out_shape = broadcast_param_shapes(shapes, size)
    var total = validate_shape(out_shape)
    var ndim = len(out_shape)
    var df_strides = effective_strides(
        array_shape(df_arr), array_strides(df_arr), out_shape
    )

    if total > 0:
        var coords = List[Int](length=ndim, fill=0)
        for _ in range(total):
            var d = _load_f64_at(
                df_arr, _offset_for(coords, df_strides, df_arr.offset())
            )
            if d <= 0.0:
                raise value_error("df <= 0")
            _ = _advance_odometer(coords, out_shape, ndim)

    var dst = empty(out_shape, DTypeDesc(DTypeCode.FLOAT64))
    if total == 0:
        return dst^
    var ki = materialize[KI_DOUBLE]()
    var wi = materialize[WI_DOUBLE]()
    var fi = materialize[FI_DOUBLE]()
    var ke = materialize[KE_DOUBLE]()
    var we = materialize[WE_DOUBLE]()
    var fe = materialize[FE_DOUBLE]()
    var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
    var coords = List[Int](length=ndim, fill=0)
    for idx in range(total):
        var d = _load_f64_at(
            df_arr, _offset_for(coords, df_strides, df_arr.offset())
        )
        ptr.unsafe_store(
            idx,
            2.0
            * _sample_standard_gamma_f64(bg, 0.5 * d, ki, wi, fi, ke, we, fe),
        )
        _ = _advance_odometer(coords, out_shape, ndim)
    _ = df_arr.size()
    _ = dst.size()
    return dst^


def _sample_beta_one(
    bg: BitGenerator,
    a: Float64,
    b: Float64,
    imm ki: Array[UInt64, 256],
    imm wi: Array[Float64, 256],
    imm fi: Array[Float64, 256],
    imm ke: Array[UInt64, 256],
    imm we: Array[Float64, 256],
    imm fe: Array[Float64, 256],
) -> Float64:
    """Draw one ``Float64`` sample from ``beta(a, b)`` (NumPy 2.5.5)."""
    if isnan(a) or isnan(b):
        return Float64(0.0) / Float64(0.0)
    if a <= 1.0 and b <= 1.0:
        while True:
            var u = bg.next_double()
            var v = bg.next_double()
            var x = libm_pow(u, 1.0 / a)
            var y = libm_pow(v, 1.0 / b)
            if x + y <= 1.0:
                if x + y > 0.0:
                    return x / (x + y)
                var log_x = libm_log(u) / a
                var log_y = libm_log(v) / b
                var log_m = log_x if log_x > log_y else log_y
                log_x -= log_m
                log_y -= log_m
                return libm_exp(
                    log_x - libm_log(libm_exp(log_x) + libm_exp(log_y))
                )
    var ga = _sample_standard_gamma_f64(bg, a, ki, wi, fi, ke, we, fe)
    var gb = _sample_standard_gamma_f64(bg, b, ki, wi, fi, ke, we, fe)
    return ga / (ga + gb)


def dist_beta_scalar(
    bg: BitGenerator,
    a: Float64,
    b: Float64,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.beta(a, b, size)`` for scalar parameters."""
    if a <= 0.0:
        raise value_error("a <= 0")
    if b <= 0.0:
        raise value_error("b <= 0")
    var out_shape = size.value().copy() if size else List[Int]()
    var total = validate_shape(out_shape)
    var dst = empty(out_shape, DTypeDesc(DTypeCode.FLOAT64))
    if total == 0:
        return dst^
    var ki = materialize[KI_DOUBLE]()
    var wi = materialize[WI_DOUBLE]()
    var fi = materialize[FI_DOUBLE]()
    var ke = materialize[KE_DOUBLE]()
    var we = materialize[WE_DOUBLE]()
    var fe = materialize[FE_DOUBLE]()
    var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
    for i in range(total):
        ptr.unsafe_store(i, _sample_beta_one(bg, a, b, ki, wi, fi, ke, we, fe))
    _ = dst.size()
    return dst^


def dist_beta_array(
    bg: BitGenerator,
    a_arr: NDArray,
    b_arr: NDArray,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.beta(a, b, size)`` with broadcast array parameters.
    """
    var shapes = List[List[Int]](capacity=2)
    shapes.append(array_shape(a_arr))
    shapes.append(array_shape(b_arr))
    var out_shape = broadcast_param_shapes(shapes, size)
    var total = validate_shape(out_shape)
    var ndim = len(out_shape)
    var a_strides = effective_strides(
        array_shape(a_arr), array_strides(a_arr), out_shape
    )
    var b_strides = effective_strides(
        array_shape(b_arr), array_strides(b_arr), out_shape
    )

    if total > 0:
        var coords = List[Int](length=ndim, fill=0)
        for _ in range(total):
            var av = _load_f64_at(
                a_arr, _offset_for(coords, a_strides, a_arr.offset())
            )
            if av <= 0.0:
                raise value_error("a <= 0")
            var bv = _load_f64_at(
                b_arr, _offset_for(coords, b_strides, b_arr.offset())
            )
            if bv <= 0.0:
                raise value_error("b <= 0")
            _ = _advance_odometer(coords, out_shape, ndim)

    var dst = empty(out_shape, DTypeDesc(DTypeCode.FLOAT64))
    if total == 0:
        return dst^
    var ki = materialize[KI_DOUBLE]()
    var wi = materialize[WI_DOUBLE]()
    var fi = materialize[FI_DOUBLE]()
    var ke = materialize[KE_DOUBLE]()
    var we = materialize[WE_DOUBLE]()
    var fe = materialize[FE_DOUBLE]()
    var ptr = dst.data_ptr().unsafe_bitcast[Float64]()
    var coords = List[Int](length=ndim, fill=0)
    for idx in range(total):
        var av = _load_f64_at(
            a_arr, _offset_for(coords, a_strides, a_arr.offset())
        )
        var bv = _load_f64_at(
            b_arr, _offset_for(coords, b_strides, b_arr.offset())
        )
        ptr.unsafe_store(
            idx, _sample_beta_one(bg, av, bv, ki, wi, fi, ke, we, fe)
        )
        _ = _advance_odometer(coords, out_shape, ndim)
    _ = a_arr.size()
    _ = b_arr.size()
    _ = dst.size()
    return dst^


# ---------------------------------------------------------------------------
# Binomial (Inversion + Kachitvichyanukul-Schmeiser BTPE with BinomialState)
# ---------------------------------------------------------------------------


struct _BinomialCache(Copyable, Movable):
    """Per-call BTPE / inversion cache matching NumPy ``binomial_t``."""

    var has_binomial: Bool
    var psave: Float64
    var nsave: Int64
    var r: Float64
    var q: Float64
    var fm: Float64
    var m: Int64
    var p1: Float64
    var xm: Float64
    var xl: Float64
    var xr: Float64
    var c: Float64
    var laml: Float64
    var lamr: Float64
    var p2: Float64
    var p3: Float64
    var p4: Float64

    def __init__(out self):
        self.has_binomial = False
        self.psave = -1.0
        self.nsave = Int64(-1)
        self.r = 0.0
        self.q = 0.0
        self.fm = 0.0
        self.m = Int64(0)
        self.p1 = 0.0
        self.xm = 0.0
        self.xl = 0.0
        self.xr = 0.0
        self.c = 0.0
        self.laml = 0.0
        self.lamr = 0.0
        self.p2 = 0.0
        self.p3 = 0.0
        self.p4 = 0.0


@always_inline
def _stirling_btpe(v: Float64) -> Float64:
    var v2 = v * v
    return (
        (13680.0 - (462.0 - (132.0 - (99.0 - 140.0 / v2) / v2) / v2) / v2)
        / v
        / 166320.0
    )


def _binomial_inversion(
    bg: BitGenerator, n: Int64, p: Float64, mut st: _BinomialCache
) -> Int64:
    var q: Float64
    var qn: Float64
    var np_val: Float64
    var bound: Int64
    if (not st.has_binomial) or st.nsave != n or st.psave != p:
        st.nsave = n
        st.psave = p
        st.has_binomial = True
        q = 1.0 - p
        st.q = q
        qn = libm_exp(Float64(n) * libm_log(q))
        st.r = qn
        np_val = Float64(n) * p
        var b_f = np_val + 10.0 * libm_sqrt(np_val * q + 1.0)
        bound = n if Float64(n) < b_f else Int64(b_f)
        st.m = bound
    else:
        q = st.q
        qn = st.r
        bound = st.m

    var x = Int64(0)
    var px = qn
    var u = bg.next_double()
    while u > px:
        x += 1
        if x > bound:
            x = Int64(0)
            px = qn
            u = bg.next_double()
        else:
            u -= px
            px = (Float64(n - x + 1) * p * px) / (Float64(x) * q)
    return x


def _binomial_btpe(
    bg: BitGenerator, n: Int64, p: Float64, mut st: _BinomialCache
) -> Int64:
    var r0: Float64
    var q: Float64
    var m: Int64
    var p1: Float64
    var xm: Float64
    var xl: Float64
    var xr: Float64
    var c: Float64
    var laml: Float64
    var lamr: Float64
    var p2: Float64
    var p3: Float64
    var p4: Float64

    if (not st.has_binomial) or st.nsave != n or st.psave != p:
        st.nsave = n
        st.psave = p
        st.has_binomial = True
        r0 = p if p < 0.5 else (1.0 - p)
        q = 1.0 - r0
        var fm = Float64(n) * r0 + r0
        m = Int64(floor(fm))
        p1 = floor(2.195 * libm_sqrt(Float64(n) * r0 * q) - 4.6 * q) + 0.5
        xm = Float64(m) + 0.5
        xl = xm - p1
        xr = xm + p1
        c = 0.134 + 20.5 / (15.3 + Float64(m))
        var a_l = (fm - xl) / (fm - xl * r0)
        laml = a_l * (1.0 + a_l / 2.0)
        var a_r = (xr - fm) / (xr * q)
        lamr = a_r * (1.0 + a_r / 2.0)
        p2 = p1 * (1.0 + 2.0 * c)
        p3 = p2 + c / laml
        p4 = p3 + c / lamr
        st.r = r0
        st.q = q
        st.fm = fm
        st.m = m
        st.p1 = p1
        st.xm = xm
        st.xl = xl
        st.xr = xr
        st.c = c
        st.laml = laml
        st.lamr = lamr
        st.p2 = p2
        st.p3 = p3
        st.p4 = p4
    else:
        r0 = st.r
        q = st.q
        m = st.m
        p1 = st.p1
        xm = st.xm
        xl = st.xl
        xr = st.xr
        c = st.c
        laml = st.laml
        lamr = st.lamr
        p2 = st.p2
        p3 = st.p3
        p4 = st.p4

    var nrq = Float64(n) * r0 * q
    var y: Int64
    while True:
        var u = bg.next_double() * p4
        var v = bg.next_double()
        if u <= p1:
            y = Int64(floor(xm - p1 * v + u))
            break
        elif u <= p2:
            var x = xl + (u - p1) / c
            v = v * c + 1.0 - abs(Float64(m) - x + 0.5) / p1
            if v > 1.0:
                continue
            y = Int64(floor(x))
        elif u <= p3:
            if v == 0.0:
                continue
            y = Int64(floor(xl + libm_log(v) / laml))
            if y < 0:
                continue
            v = v * (u - p2) * laml
        else:
            if v == 0.0:
                continue
            y = Int64(floor(xr - libm_log(v) / lamr))
            if y > n:
                continue
            v = v * (u - p3) * lamr

        var k = y - m if y >= m else m - y
        if k <= 20 or Float64(k) >= (nrq / 2.0 - 1.0):
            var s = r0 / q
            var a_f = s * Float64(n + 1)
            var f_val = 1.0
            if m < y:
                var i = m + 1
                while i <= y:
                    f_val *= a_f / Float64(i) - s
                    i += 1
            elif m > y:
                var i = y + 1
                while i <= m:
                    f_val /= a_f / Float64(i) - s
                    i += 1
            if v <= f_val:
                break
            continue

        var kf = Float64(k)
        var rho = (kf / nrq) * (
            (kf * (kf / 3.0 + 0.625) + 0.16666666666666666) / nrq + 0.5
        )
        var t = -kf * kf / (2.0 * nrq)
        var a_log = libm_log(v)
        if a_log < t - rho:
            break
        if a_log > t + rho:
            continue
        var x1 = Float64(y + 1)
        var f1 = Float64(m + 1)
        var z = Float64(n + 1 - m)
        var w = Float64(n - y + 1)
        var rhs = (
            xm * libm_log(f1 / x1)
            + (Float64(n - m) + 0.5) * libm_log(z / w)
            + Float64(y - m) * libm_log(w * r0 / (x1 * q))
            + _stirling_btpe(f1)
            + _stirling_btpe(z)
            - _stirling_btpe(x1)
            - _stirling_btpe(w)
        )
        if a_log <= rhs:
            break

    if p > 0.5:
        y = n - y
    return y


@always_inline
def _sample_binomial_one(
    bg: BitGenerator, n: Int64, p: Float64, mut st: _BinomialCache
) -> Int64:
    if p == 0.0 or n == 0:
        return Int64(0)
    if p == 1.0:
        return n
    if p <= 0.5:
        if p * Float64(n) <= 30.0:
            return _binomial_inversion(bg, n, p, st)
        return _binomial_btpe(bg, n, p, st)
    var q = 1.0 - p
    if q * Float64(n) <= 30.0:
        return n - _binomial_inversion(bg, n, q, st)
    return _binomial_btpe(bg, n, p, st)


def dist_binomial_scalar(
    bg: BitGenerator,
    n: Int,
    p: Float64,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.binomial(n, p, size)`` for scalar parameters."""
    if p < 0.0 or p > 1.0 or isnan(p):
        raise value_error("p < 0, p > 1 or p is NaN")
    if n < 0:
        raise value_error("n < 0")
    var out_shape = size.value().copy() if size else List[Int]()
    var total = validate_shape(out_shape)
    var dst = empty(out_shape, DTypeDesc(DTypeCode.INT64))
    if total == 0:
        return dst^
    var ptr = dst.data_ptr().unsafe_bitcast[Int64]()
    var n64 = Int64(n)
    if p == 0.0 or n64 == 0:
        for i in range(total):
            ptr.unsafe_store(i, Int64(0))
    elif p == 1.0:
        for i in range(total):
            ptr.unsafe_store(i, n64)
    else:
        var st = _BinomialCache()
        for i in range(total):
            ptr.unsafe_store(i, _sample_binomial_one(bg, n64, p, st))
    _ = dst.size()
    return dst^


def _load_i64_safe(imm arr: NDArray, byte_offset: Int) raises -> Int64:
    var sv = load_scalar_value(arr._buffer[].ptr, byte_offset, arr.dtype())
    var c = arr.dtype().code
    if c == DTypeCode.BOOL:
        return Int64(1) if sv.as_bool() else Int64(0)
    if c == DTypeCode.UINT8 or c == DTypeCode.UINT16 or c == DTypeCode.UINT32:
        return Int64(sv.as_uint64())
    return sv.as_int64()


def dist_binomial_array(
    bg: BitGenerator,
    n_arr: NDArray,
    p_arr: NDArray,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.binomial(n, p, size)`` with broadcast array parameters.
    """
    if not can_cast(n_arr.dtype().code, DTypeCode.INT64, CastingRule.SAFE):
        raise type_error(
            String(
                "Cannot cast array data from dtype('",
                n_arr.dtype().name(),
                "') to dtype('int64') according to the rule 'safe'",
            )
        )
    var shapes = List[List[Int]](capacity=2)
    shapes.append(array_shape(n_arr))
    shapes.append(array_shape(p_arr))
    var out_shape = broadcast_param_shapes(shapes, size)
    var total = validate_shape(out_shape)
    var ndim = len(out_shape)
    var n_strides = effective_strides(
        array_shape(n_arr), array_strides(n_arr), out_shape
    )
    var p_strides = effective_strides(
        array_shape(p_arr), array_strides(p_arr), out_shape
    )

    if total > 0:
        var coords = List[Int](length=ndim, fill=0)
        for _ in range(total):
            var pv = _load_f64_at(
                p_arr, _offset_for(coords, p_strides, p_arr.offset())
            )
            if pv < 0.0 or pv > 1.0 or isnan(pv):
                raise value_error("p < 0, p > 1 or p is NaN")
            var nv = _load_i64_safe(
                n_arr, _offset_for(coords, n_strides, n_arr.offset())
            )
            if nv < 0:
                raise value_error("n < 0")
            _ = _advance_odometer(coords, out_shape, ndim)

    var dst = empty(out_shape, DTypeDesc(DTypeCode.INT64))
    if total == 0:
        return dst^
    var ptr = dst.data_ptr().unsafe_bitcast[Int64]()
    var st = _BinomialCache()
    var coords = List[Int](length=ndim, fill=0)
    for idx in range(total):
        var nv = _load_i64_safe(
            n_arr, _offset_for(coords, n_strides, n_arr.offset())
        )
        var pv = _load_f64_at(
            p_arr, _offset_for(coords, p_strides, p_arr.offset())
        )
        ptr.unsafe_store(idx, _sample_binomial_one(bg, nv, pv, st))
        _ = _advance_odometer(coords, out_shape, ndim)
    _ = n_arr.size()
    _ = p_arr.size()
    _ = dst.size()
    return dst^


# ---------------------------------------------------------------------------
# Poisson (Knuth multiplicative for lam < 10, Hoermann PTRS for lam >= 10)
# ---------------------------------------------------------------------------


def _random_loggam(x: Float64) -> Float64:
    """Exact NumPy 2.5.5 ``random_loggam`` Stirling series."""
    if x == 1.0 or x == 2.0:
        return 0.0
    var x0 = x
    var n = 0
    if x <= 7.0:
        n = Int(7.0 - x)
        x0 = x + Float64(n)
    var x2 = 1.0 / (x0 * x0)
    var gl0 = -1.39243221690590e00
    gl0 = gl0 * x2 + 1.796443723688307e-01
    gl0 = gl0 * x2 + (-2.955065359477124e-02)
    gl0 = gl0 * x2 + 6.410256410256410e-03
    gl0 = gl0 * x2 + (-1.917526917526918e-03)
    gl0 = gl0 * x2 + 8.417508417508418e-04
    gl0 = gl0 * x2 + (-5.952380952380952e-04)
    gl0 = gl0 * x2 + 7.936507936507937e-04
    gl0 = gl0 * x2 + (-2.777777777777778e-03)
    gl0 = gl0 * x2 + 8.333333333333333e-02
    var gl = gl0 / x0 + 0.5 * libm_log(_TWO_PI) + (x0 - 0.5) * libm_log(x0) - x0
    if x <= 7.0:
        for _ in range(n):
            gl -= libm_log(x0 - 1.0)
            x0 -= 1.0
    return gl


@always_inline
def _poisson_mult_one(bg: BitGenerator, enlam: Float64) -> Int64:
    var x = Int64(0)
    var prod = 1.0
    while True:
        var u = bg.next_double()
        prod *= u
        if prod > enlam:
            x += 1
        else:
            return x


@always_inline
def _poisson_ptrs_one(
    bg: BitGenerator,
    lam: Float64,
    loglam: Float64,
    b: Float64,
    a: Float64,
    log_invalpha: Float64,
    vr: Float64,
) -> Int64:
    while True:
        var u = bg.next_double() - 0.5
        var v = bg.next_double()
        var us = 0.5 - abs(u)
        var k = Int64(floor((2.0 * a / us + b) * u + lam + 0.43))
        if us >= 0.07 and v <= vr:
            return k
        if k < 0 or (us < 0.013 and v > us):
            continue
        if libm_log(v) + log_invalpha - libm_log(
            a / (us * us) + b
        ) <= -lam + Float64(k) * loglam - _random_loggam(Float64(k) + 1.0):
            return k


def _sample_poisson_one(bg: BitGenerator, lam: Float64) -> Int64:
    if lam == 0.0:
        return Int64(0)
    if lam < 10.0:
        return _poisson_mult_one(bg, libm_exp(-lam))
    var slam = libm_sqrt(lam)
    var loglam = libm_log(lam)
    var b = 0.931 + 2.53 * slam
    var a = -0.059 + 0.02483 * b
    var invalpha = 1.1239 + 1.1328 / (b - 3.4)
    var vr = 0.9277 - 3.6224 / (b - 2.0)
    return _poisson_ptrs_one(bg, lam, loglam, b, a, libm_log(invalpha), vr)


def dist_poisson_scalar(
    bg: BitGenerator,
    lam: Float64,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.poisson(lam, size)`` for scalar ``lam``."""
    if lam < 0.0 or isnan(lam):
        raise value_error("lam < 0 or lam is NaN")
    if lam > POISSON_LAM_MAX:
        raise value_error("lam value too large")
    var out_shape = size.value().copy() if size else List[Int]()
    var total = validate_shape(out_shape)
    var dst = empty(out_shape, DTypeDesc(DTypeCode.INT64))
    if total == 0:
        return dst^
    var ptr = dst.data_ptr().unsafe_bitcast[Int64]()
    if lam == 0.0:
        for i in range(total):
            ptr.unsafe_store(i, Int64(0))
    elif lam < 10.0:
        var enlam = libm_exp(-lam)
        for i in range(total):
            ptr.unsafe_store(i, _poisson_mult_one(bg, enlam))
    else:
        var slam = libm_sqrt(lam)
        var loglam = libm_log(lam)
        var b = 0.931 + 2.53 * slam
        var a = -0.059 + 0.02483 * b
        var log_invalpha = libm_log(1.1239 + 1.1328 / (b - 3.4))
        var vr = 0.9277 - 3.6224 / (b - 2.0)
        for i in range(total):
            ptr.unsafe_store(
                i,
                _poisson_ptrs_one(bg, lam, loglam, b, a, log_invalpha, vr),
            )
    _ = dst.size()
    return dst^


def dist_poisson_array(
    bg: BitGenerator,
    lam_arr: NDArray,
    size: Optional[List[Int]],
) raises -> NDArray:
    """Implement ``Generator.poisson(lam, size)`` with broadcast array ``lam``.
    """
    var shapes = List[List[Int]](capacity=1)
    shapes.append(array_shape(lam_arr))
    var out_shape = broadcast_param_shapes(shapes, size)
    var total = validate_shape(out_shape)
    var ndim = len(out_shape)
    var lam_strides = effective_strides(
        array_shape(lam_arr), array_strides(lam_arr), out_shape
    )

    if total > 0:
        var coords = List[Int](length=ndim, fill=0)
        for _ in range(total):
            var lv = _load_f64_at(
                lam_arr, _offset_for(coords, lam_strides, lam_arr.offset())
            )
            if lv < 0.0 or isnan(lv):
                raise value_error("lam < 0 or lam is NaN")
            if lv > POISSON_LAM_MAX:
                raise value_error("lam value too large")
            _ = _advance_odometer(coords, out_shape, ndim)

    var dst = empty(out_shape, DTypeDesc(DTypeCode.INT64))
    if total == 0:
        return dst^
    var ptr = dst.data_ptr().unsafe_bitcast[Int64]()
    var coords = List[Int](length=ndim, fill=0)
    for idx in range(total):
        var lv = _load_f64_at(
            lam_arr, _offset_for(coords, lam_strides, lam_arr.offset())
        )
        ptr.unsafe_store(idx, _sample_poisson_one(bg, lv))
        _ = _advance_odometer(coords, out_shape, ndim)
    _ = lam_arr.size()
    _ = dst.size()
    return dst^
