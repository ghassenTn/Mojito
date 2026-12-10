"""Unbiased Lemire bounded integer generation for ``mojito.random``.

Matches NumPy 2.5.5 ``Generator.integers`` bit-for-bit across all 9 boolean
and integer dtypes (``bool``, ``int8``, ``uint8``, ``int16``, ``uint16``,
``int32``, ``uint32``, ``int64``, ``uint64``), including:

* 32-bit Lemire optimization when ``rng <= 0xFFFFFFFF`` on 64-bit dtypes;
* buffered ``uint32`` extraction for 16-bit (2/word), 8-bit (4/word), and
  ``bool`` (32/word);
* speculative rewind-on-reject AVX2 SIMD bulk fills (8 values per 4-way
  ``PCG64`` / 1-block ``Philox`` step) for ``int64``, ``uint64``, ``int32``,
  and ``uint32``;
* exact NumPy 2.5.5 bounds checking and N-D parameter broadcasting.
"""

from std.collections import List
from std.memory import Pointer

from mojito.array import NDArray, empty
from mojito.dtype import DTypeCode, DTypeDesc, is_unsigned
from mojito.iteration import array_shape, array_strides, effective_strides
from mojito.random._bitgen import BITGEN_PCG64, BitGenerator
from mojito.random._common import (
    broadcast_param_shapes,
    unsupported_dtype_error,
    validate_shape,
    value_error,
)
from mojito.random._pcg64 import (
    PCG64_ADD4_FACTOR,
    PCG64_MULT,
    PCG64_MULT4,
    _PCG64Core,
    _pcg64_output,
)
from mojito.random._philox import (
    _PhiloxCore,
    _ctr_inc_1,
    _philox4x64_10_scalar,
)
from mojito.scalar import load_scalar_value


# ---------------------------------------------------------------------------
# Scalar Lemire primitives (100% bit-exact with NumPy 2.5.5)
# ---------------------------------------------------------------------------


@always_inline
def _lemire_u32_bg(bg: BitGenerator, rng: UInt32) -> UInt32:
    """Return a uniform ``UInt32`` in ``[0, rng]`` using Lemire's algorithm."""
    if rng == 0:
        return UInt32(0)
    if rng == UInt32(0xFFFFFFFF):
        return bg.next_uint32()
    var bound = UInt64(rng) + 1
    var m = UInt64(bg.next_uint32()) * bound
    var low = UInt32(m)
    if low < UInt32(bound):
        var t = (UInt32(0) - UInt32(bound)) % UInt32(bound)
        while low < t:
            m = UInt64(bg.next_uint32()) * bound
            low = UInt32(m)
    return UInt32(m >> 32)


@always_inline
def _lemire_u32_pcg(mut core: _PCG64Core, rng: UInt32) -> UInt32:
    if rng == 0:
        return UInt32(0)
    if rng == UInt32(0xFFFFFFFF):
        return core.next_uint32()
    var bound = UInt64(rng) + 1
    var m = UInt64(core.next_uint32()) * bound
    var low = UInt32(m)
    if low < UInt32(bound):
        var t = (UInt32(0) - UInt32(bound)) % UInt32(bound)
        while low < t:
            m = UInt64(core.next_uint32()) * bound
            low = UInt32(m)
    return UInt32(m >> 32)


@always_inline
def _lemire_u32_philox(mut core: _PhiloxCore, rng: UInt32) -> UInt32:
    if rng == 0:
        return UInt32(0)
    if rng == UInt32(0xFFFFFFFF):
        return core.next_uint32()
    var bound = UInt64(rng) + 1
    var m = UInt64(core.next_uint32()) * bound
    var low = UInt32(m)
    if low < UInt32(bound):
        var t = (UInt32(0) - UInt32(bound)) % UInt32(bound)
        while low < t:
            m = UInt64(core.next_uint32()) * bound
            low = UInt32(m)
    return UInt32(m >> 32)


@always_inline
def _lemire_u64_bg(bg: BitGenerator, rng: UInt64) -> UInt64:
    """Return a uniform ``UInt64`` in ``[0, rng]`` matching NumPy 2.5.5."""
    if rng == 0:
        return UInt64(0)
    if rng == UInt64(0xFFFFFFFFFFFFFFFF):
        return bg.next_uint64()
    if rng <= UInt64(0xFFFFFFFF):
        return UInt64(_lemire_u32_bg(bg, UInt32(rng)))
    var bound = UInt128(rng) + UInt128(1)
    var m = UInt128(bg.next_uint64()) * bound
    var low = UInt64(m)
    if low < UInt64(bound):
        var t = (UInt64(0) - UInt64(bound)) % UInt64(bound)
        while low < t:
            m = UInt128(bg.next_uint64()) * bound
            low = UInt64(m)
    return UInt64(m >> 64)


@always_inline
def _buffered_u16(bg: BitGenerator, mut bcnt: Int, mut buf: UInt32) -> UInt16:
    if bcnt == 0:
        buf = bg.next_uint32()
        bcnt = 1
        return UInt16(buf & UInt32(0xFFFF))
    buf >>= 16
    bcnt -= 1
    return UInt16(buf & UInt32(0xFFFF))


@always_inline
def _lemire_u16_buffered(
    bg: BitGenerator, rng: UInt16, mut bcnt: Int, mut buf: UInt32
) -> UInt16:
    if rng == 0:
        return UInt16(0)
    if rng == UInt16(0xFFFF):
        return _buffered_u16(bg, bcnt, buf)
    var bound = UInt32(rng) + 1
    var m = UInt32(_buffered_u16(bg, bcnt, buf)) * bound
    var low = UInt16(m)
    if low < UInt16(bound):
        var t = (UInt16(0) - UInt16(bound)) % UInt16(bound)
        while low < t:
            m = UInt32(_buffered_u16(bg, bcnt, buf)) * bound
            low = UInt16(m)
    return UInt16(m >> 16)


@always_inline
def _buffered_u8(bg: BitGenerator, mut bcnt: Int, mut buf: UInt32) -> UInt8:
    if bcnt == 0:
        buf = bg.next_uint32()
        bcnt = 3
        return UInt8(buf & UInt32(0xFF))
    buf >>= 8
    bcnt -= 1
    return UInt8(buf & UInt32(0xFF))


@always_inline
def _lemire_u8_buffered(
    bg: BitGenerator, rng: UInt8, mut bcnt: Int, mut buf: UInt32
) -> UInt8:
    if rng == 0:
        return UInt8(0)
    if rng == UInt8(0xFF):
        return _buffered_u8(bg, bcnt, buf)
    var bound = UInt16(rng) + 1
    var m = UInt16(_buffered_u8(bg, bcnt, buf)) * bound
    var low = UInt8(m)
    if low < UInt8(bound):
        var t = (UInt8(0) - UInt8(bound)) % UInt8(bound)
        while low < t:
            m = UInt16(_buffered_u8(bg, bcnt, buf)) * bound
            low = UInt8(m)
    return UInt8(m >> 8)


@always_inline
def _buffered_bool(
    bg: BitGenerator, rng: UInt8, mut bcnt: Int, mut buf: UInt32
) -> UInt8:
    if rng == 0:
        return UInt8(0)
    if bcnt == 0:
        buf = bg.next_uint32()
        bcnt = 31
        return UInt8(buf & UInt32(1))
    buf >>= 1
    bcnt -= 1
    return UInt8(buf & UInt32(1))


# ---------------------------------------------------------------------------
# AVX2 SIMD bulk fills for 64-bit (rng <= 2^32-1) and 32-bit integers
# ---------------------------------------------------------------------------


def _fill_u64_lemire32_pcg(
    mut core: _PCG64Core,
    dst: Pointer[UInt64, MutUntrackedOrigin],
    count: Int,
    off: UInt64,
    rng32: UInt32,
):
    """Fill ``count`` 64-bit ints in ``[off, off + rng32]`` (8 per 4-way PCG64 step).
    """
    var i = 0
    while core.has_uint32 and i < count:
        dst.unsafe_store(i, off + UInt64(_lemire_u32_pcg(core, rng32)))
        i += 1
    if count - i >= 8:
        var bound = UInt64(rng32) + 1
        var thresh = UInt64((UInt32(0) - UInt32(bound)) % UInt32(bound))
        var v_bound = SIMD[DType.uint64, 4](bound)
        var v_thresh = SIMD[DType.uint64, 4](thresh)
        var v_off = SIMD[DType.uint64, 4](off)
        var v_mask32 = SIMD[DType.uint64, 4](0xFFFFFFFF)
        var inc = core.inc
        var c4 = inc * PCG64_ADD4_FACTOR
        var s_prev = core.state
        var s1 = s_prev * PCG64_MULT + inc
        var s2 = s1 * PCG64_MULT + inc
        var s3 = s2 * PCG64_MULT + inc
        var s4 = s3 * PCG64_MULT + inc
        var limit = count - 8
        while i <= limit:
            var r0 = _pcg64_output(s1)
            var r1 = _pcg64_output(s2)
            var r2 = _pcg64_output(s3)
            var r3 = _pcg64_output(s4)
            var ua = SIMD[DType.uint64, 4](
                r0 & UInt64(0xFFFFFFFF),
                r0 >> 32,
                r1 & UInt64(0xFFFFFFFF),
                r1 >> 32,
            )
            var ub = SIMD[DType.uint64, 4](
                r2 & UInt64(0xFFFFFFFF),
                r2 >> 32,
                r3 & UInt64(0xFFFFFFFF),
                r3 >> 32,
            )
            var ma = ua * v_bound
            var mb = ub * v_bound
            var ok = (ma & v_mask32).ge(v_thresh).reduce_and() and (
                mb & v_mask32
            ).ge(v_thresh).reduce_and()
            if ok:
                dst.unsafe_store[width=4](i, (ma >> 32) + v_off)
                dst.unsafe_store[width=4](i + 4, (mb >> 32) + v_off)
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
                        i + k, off + UInt64(_lemire_u32_pcg(core, rng32))
                    )
                i += 8
                while core.has_uint32 and i < count:
                    dst.unsafe_store(
                        i, off + UInt64(_lemire_u32_pcg(core, rng32))
                    )
                    i += 1
                s_prev = core.state
                if i <= limit:
                    s1 = s_prev * PCG64_MULT + inc
                    s2 = s1 * PCG64_MULT + inc
                    s3 = s2 * PCG64_MULT + inc
                    s4 = s3 * PCG64_MULT + inc
        core.state = s_prev
    while i < count:
        dst.unsafe_store(i, off + UInt64(_lemire_u32_pcg(core, rng32)))
        i += 1


def _fill_u64_lemire32_philox(
    mut core: _PhiloxCore,
    dst: Pointer[UInt64, MutUntrackedOrigin],
    count: Int,
    off: UInt64,
    rng32: UInt32,
):
    var bound = UInt64(rng32) + 1
    var thresh = UInt64((UInt32(0) - UInt32(bound)) % UInt32(bound))
    var v_bound = SIMD[DType.uint64, 4](bound)
    var v_thresh = SIMD[DType.uint64, 4](thresh)
    var v_off = SIMD[DType.uint64, 4](off)
    var v_mask32 = SIMD[DType.uint64, 4](0xFFFFFFFF)
    var k0 = core.key[0]
    var k1 = core.key[1]

    var i = 0
    while count - i >= 8:
        if core.has_uint32 or core.buffer_pos < 4:
            dst.unsafe_store(i, off + UInt64(_lemire_u32_philox(core, rng32)))
            i += 1
            continue
        var saved_ctr = core.ctr.copy()
        _ctr_inc_1(core.ctr)
        var raw = _philox4x64_10_scalar(
            core.ctr[0], core.ctr[1], core.ctr[2], core.ctr[3], k0, k1
        )
        var ua = SIMD[DType.uint64, 4](
            raw[0] & UInt64(0xFFFFFFFF),
            raw[0] >> 32,
            raw[1] & UInt64(0xFFFFFFFF),
            raw[1] >> 32,
        )
        var ub = SIMD[DType.uint64, 4](
            raw[2] & UInt64(0xFFFFFFFF),
            raw[2] >> 32,
            raw[3] & UInt64(0xFFFFFFFF),
            raw[3] >> 32,
        )
        var ma = ua * v_bound
        var mb = ub * v_bound
        var ok = (ma & v_mask32).ge(v_thresh).reduce_and() and (
            mb & v_mask32
        ).ge(v_thresh).reduce_and()
        if ok:
            dst.unsafe_store[width=4](i, (ma >> 32) + v_off)
            dst.unsafe_store[width=4](i + 4, (mb >> 32) + v_off)
            i += 8
        else:
            core.ctr = saved_ctr.copy()
            core.buffer_pos = 4
            core.has_uint32 = False
            for k in range(8):
                dst.unsafe_store(
                    i + k, off + UInt64(_lemire_u32_philox(core, rng32))
                )
            i += 8
    while i < count:
        dst.unsafe_store(i, off + UInt64(_lemire_u32_philox(core, rng32)))
        i += 1


def _fill_u32_lemire_pcg(
    mut core: _PCG64Core,
    dst: Pointer[UInt32, MutUntrackedOrigin],
    count: Int,
    off32: UInt32,
    rng32: UInt32,
):
    """Fill ``count`` 32-bit ints in ``[off32, off32 + rng32]`` (AVX2 width 8).
    """
    var i = 0
    while core.has_uint32 and i < count:
        dst.unsafe_store(i, off32 + _lemire_u32_pcg(core, rng32))
        i += 1
    if count - i >= 8:
        var bound = UInt64(rng32) + 1
        var thresh = UInt64((UInt32(0) - UInt32(bound)) % UInt32(bound))
        var v_bound = SIMD[DType.uint64, 4](bound)
        var v_thresh = SIMD[DType.uint64, 4](thresh)
        var v_off32 = SIMD[DType.uint32, 4](off32)
        var v_mask32 = SIMD[DType.uint64, 4](0xFFFFFFFF)
        var inc = core.inc
        var c4 = inc * PCG64_ADD4_FACTOR
        var s_prev = core.state
        var s1 = s_prev * PCG64_MULT + inc
        var s2 = s1 * PCG64_MULT + inc
        var s3 = s2 * PCG64_MULT + inc
        var s4 = s3 * PCG64_MULT + inc
        var limit = count - 8
        while i <= limit:
            var r0 = _pcg64_output(s1)
            var r1 = _pcg64_output(s2)
            var r2 = _pcg64_output(s3)
            var r3 = _pcg64_output(s4)
            var ua = SIMD[DType.uint64, 4](
                r0 & UInt64(0xFFFFFFFF),
                r0 >> 32,
                r1 & UInt64(0xFFFFFFFF),
                r1 >> 32,
            )
            var ub = SIMD[DType.uint64, 4](
                r2 & UInt64(0xFFFFFFFF),
                r2 >> 32,
                r3 & UInt64(0xFFFFFFFF),
                r3 >> 32,
            )
            var ma = ua * v_bound
            var mb = ub * v_bound
            var ok = (ma & v_mask32).ge(v_thresh).reduce_and() and (
                mb & v_mask32
            ).ge(v_thresh).reduce_and()
            if ok:
                dst.unsafe_store[width=4](
                    i, (ma >> 32).cast[DType.uint32]() + v_off32
                )
                dst.unsafe_store[width=4](
                    i + 4, (mb >> 32).cast[DType.uint32]() + v_off32
                )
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
                        i + k, off32 + _lemire_u32_pcg(core, rng32)
                    )
                i += 8
                while core.has_uint32 and i < count:
                    dst.unsafe_store(i, off32 + _lemire_u32_pcg(core, rng32))
                    i += 1
                s_prev = core.state
                if i <= limit:
                    s1 = s_prev * PCG64_MULT + inc
                    s2 = s1 * PCG64_MULT + inc
                    s3 = s2 * PCG64_MULT + inc
                    s4 = s3 * PCG64_MULT + inc
        core.state = s_prev
    while i < count:
        dst.unsafe_store(i, off32 + _lemire_u32_pcg(core, rng32))
        i += 1


def _fill_u32_lemire_philox(
    mut core: _PhiloxCore,
    dst: Pointer[UInt32, MutUntrackedOrigin],
    count: Int,
    off32: UInt32,
    rng32: UInt32,
):
    var bound = UInt64(rng32) + 1
    var thresh = UInt64((UInt32(0) - UInt32(bound)) % UInt32(bound))
    var v_bound = SIMD[DType.uint64, 4](bound)
    var v_thresh = SIMD[DType.uint64, 4](thresh)
    var v_off32 = SIMD[DType.uint32, 4](off32)
    var v_mask32 = SIMD[DType.uint64, 4](0xFFFFFFFF)
    var k0 = core.key[0]
    var k1 = core.key[1]

    var i = 0
    while count - i >= 8:
        if core.has_uint32 or core.buffer_pos < 4:
            dst.unsafe_store(i, off32 + _lemire_u32_philox(core, rng32))
            i += 1
            continue
        var saved_ctr = core.ctr.copy()
        _ctr_inc_1(core.ctr)
        var raw = _philox4x64_10_scalar(
            core.ctr[0], core.ctr[1], core.ctr[2], core.ctr[3], k0, k1
        )
        var ua = SIMD[DType.uint64, 4](
            raw[0] & UInt64(0xFFFFFFFF),
            raw[0] >> 32,
            raw[1] & UInt64(0xFFFFFFFF),
            raw[1] >> 32,
        )
        var ub = SIMD[DType.uint64, 4](
            raw[2] & UInt64(0xFFFFFFFF),
            raw[2] >> 32,
            raw[3] & UInt64(0xFFFFFFFF),
            raw[3] >> 32,
        )
        var ma = ua * v_bound
        var mb = ub * v_bound
        var ok = (ma & v_mask32).ge(v_thresh).reduce_and() and (
            mb & v_mask32
        ).ge(v_thresh).reduce_and()
        if ok:
            dst.unsafe_store[width=4](
                i, (ma >> 32).cast[DType.uint32]() + v_off32
            )
            dst.unsafe_store[width=4](
                i + 4, (mb >> 32).cast[DType.uint32]() + v_off32
            )
            i += 8
        else:
            core.ctr = saved_ctr.copy()
            core.buffer_pos = 4
            core.has_uint32 = False
            for k in range(8):
                dst.unsafe_store(i + k, off32 + _lemire_u32_philox(core, rng32))
            i += 8
    while i < count:
        dst.unsafe_store(i, off32 + _lemire_u32_philox(core, rng32))
        i += 1


# ---------------------------------------------------------------------------
# Bounds validation helpers (exact NumPy 2.5.5 error strings)
# ---------------------------------------------------------------------------


def _is_supported_int_dtype(code: DTypeCode) -> Bool:
    return (
        code == DTypeCode.BOOL
        or code == DTypeCode.INT8
        or code == DTypeCode.UINT8
        or code == DTypeCode.INT16
        or code == DTypeCode.UINT16
        or code == DTypeCode.INT32
        or code == DTypeCode.UINT32
        or code == DTypeCode.INT64
        or code == DTypeCode.UINT64
    )


def _dtype_bounds_signed(dtype: DTypeDesc) -> Tuple[Int, Int]:
    """Return ``(min_val, max_val)`` for dtypes whose range fits in signed ``Int``.
    """
    var c = dtype.code
    if c == DTypeCode.BOOL:
        return (0, 1)
    if c == DTypeCode.INT8:
        return (-128, 127)
    if c == DTypeCode.UINT8:
        return (0, 255)
    if c == DTypeCode.INT16:
        return (-32768, 32767)
    if c == DTypeCode.UINT16:
        return (0, 65535)
    if c == DTypeCode.INT32:
        return (-2147483648, 2147483647)
    if c == DTypeCode.UINT32:
        return (0, 4294967295)
    # INT64:
    return (-9223372036854775807 - 1, 9223372036854775807)


def _validate_and_compute_range_signed(
    low: Int,
    high: Optional[Int],
    dtype: DTypeDesc,
    endpoint: Bool,
) raises -> Tuple[UInt64, UInt64]:
    """Validate scalar signed ``(low, high)`` and return ``(off, rng)``."""
    var eff_low: Int
    var eff_high: Int
    var high_was_none = not high
    if high_was_none:
        eff_low = 0
        eff_high = low
        if not endpoint and eff_high <= 0:
            raise value_error("high <= 0")
        if endpoint and eff_high < 0:
            raise value_error("high < 0")
    else:
        eff_low = low
        eff_high = high.value()

    var dname = dtype.name()
    if dtype.code == DTypeCode.UINT64:
        if eff_low < 0:
            raise value_error(String("low is out of bounds for ", dname))
        if eff_high < 0:
            raise value_error(String("high is out of bounds for ", dname))
    elif dtype.code == DTypeCode.INT64:
        pass  # Every Int fits in int64; Int64.MAX+1 handled via endpoint=True
    else:
        var b = _dtype_bounds_signed(dtype)
        var lo_min = b[0]
        var lo_max = b[1]
        var hi_max = lo_max if endpoint else (lo_max + 1)
        if eff_low < lo_min or eff_low > lo_max:
            raise value_error(String("low is out of bounds for ", dname))
        if eff_high < lo_min or eff_high > hi_max:
            raise value_error(String("high is out of bounds for ", dname))

    if not endpoint:
        if eff_low >= eff_high:
            raise value_error("low >= high")
        var off = UInt64(eff_low)
        var rng = UInt64(eff_high) - UInt64(eff_low) - UInt64(1)
        return (off, rng)
    if eff_low > eff_high:
        raise value_error("low > high")
    var off = UInt64(eff_low)
    var rng = UInt64(eff_high) - UInt64(eff_low)
    return (off, rng)


def _validate_and_compute_range_u64(
    low: UInt64,
    high: Optional[UInt64],
    dtype: DTypeDesc,
    endpoint: Bool,
) raises -> Tuple[UInt64, UInt64]:
    """Validate scalar unsigned ``(low, high)`` and return ``(off, rng)``."""
    var eff_low: UInt64
    var eff_high: UInt64
    if not high:
        eff_low = UInt64(0)
        eff_high = low
        if not endpoint and eff_high == 0:
            raise value_error("high <= 0")
    else:
        eff_low = low
        eff_high = high.value()

    var dname = dtype.name()
    if dtype.code != DTypeCode.UINT64:
        var b = _dtype_bounds_signed(dtype)
        var max_u = UInt64(b[1])
        var hi_max_u = max_u if endpoint else (max_u + 1)
        if eff_low > max_u:
            raise value_error(String("low is out of bounds for ", dname))
        if eff_high > hi_max_u:
            raise value_error(String("high is out of bounds for ", dname))

    if not endpoint:
        if eff_low >= eff_high:
            raise value_error("low >= high")
        return (eff_low, eff_high - eff_low - UInt64(1))
    if eff_low > eff_high:
        raise value_error("low > high")
    return (eff_low, eff_high - eff_low)


# ---------------------------------------------------------------------------
# Bulk fill dispatcher across all 9 integer/bool dtypes
# ---------------------------------------------------------------------------


def _fill_integers_scalar(
    bg: BitGenerator,
    dst: NDArray,
    off: UInt64,
    rng: UInt64,
):
    """Fill contiguous owned ``dst`` with uniform integers in ``[off, off + rng]``.
    """
    var count = dst.size()
    if count == 0:
        return
    var c = dst.dtype().code
    if c == DTypeCode.INT64 or c == DTypeCode.UINT64:
        var ptr = dst.data_ptr().unsafe_bitcast[UInt64]()
        if rng == 0:
            var v = SIMD[DType.uint64, 4](off)
            var i = 0
            while i + 4 <= count:
                ptr.unsafe_store[width=4](i, v)
                i += 4
            while i < count:
                ptr.unsafe_store(i, off)
                i += 1
        elif rng == UInt64(0xFFFFFFFFFFFFFFFF):
            if bg._kind == BITGEN_PCG64:
                bg._pcg.value()._impl[].fill_uint64(ptr, count)
            else:
                bg._philox.value()._impl[].fill_uint64(ptr, count)
            if off != 0:
                var v_off = SIMD[DType.uint64, 4](off)
                var i = 0
                while i + 4 <= count:
                    ptr.unsafe_store[width=4](
                        i, ptr.unsafe_load[width=4](i) + v_off
                    )
                    i += 4
                while i < count:
                    ptr.unsafe_store(i, ptr.unsafe_load(i) + off)
                    i += 1
        elif rng < UInt64(0xFFFFFFFF):
            if bg._kind == BITGEN_PCG64:
                _fill_u64_lemire32_pcg(
                    bg._pcg.value()._impl[], ptr, count, off, UInt32(rng)
                )
            else:
                _fill_u64_lemire32_philox(
                    bg._philox.value()._impl[], ptr, count, off, UInt32(rng)
                )
        else:
            for i in range(count):
                ptr.unsafe_store(i, off + _lemire_u64_bg(bg, rng))
    elif c == DTypeCode.INT32 or c == DTypeCode.UINT32:
        var ptr = dst.data_ptr().unsafe_bitcast[UInt32]()
        var off32 = UInt32(off)
        var rng32 = UInt32(rng)
        if rng32 == 0:
            var v = SIMD[DType.uint32, 8](off32)
            var i = 0
            while i + 8 <= count:
                ptr.unsafe_store[width=8](i, v)
                i += 8
            while i < count:
                ptr.unsafe_store(i, off32)
                i += 1
        elif rng32 < UInt32(0xFFFFFFFF):
            if bg._kind == BITGEN_PCG64:
                _fill_u32_lemire_pcg(
                    bg._pcg.value()._impl[], ptr, count, off32, rng32
                )
            else:
                _fill_u32_lemire_philox(
                    bg._philox.value()._impl[], ptr, count, off32, rng32
                )
        else:
            for i in range(count):
                ptr.unsafe_store(i, off32 + bg.next_uint32())
    elif c == DTypeCode.INT16 or c == DTypeCode.UINT16:
        var ptr = dst.data_ptr().unsafe_bitcast[UInt16]()
        var off16 = UInt16(off)
        var rng16 = UInt16(rng)
        var bcnt = 0
        var buf = UInt32(0)
        for i in range(count):
            ptr.unsafe_store(
                i, off16 + _lemire_u16_buffered(bg, rng16, bcnt, buf)
            )
    elif c == DTypeCode.INT8 or c == DTypeCode.UINT8:
        var ptr = dst.data_ptr().unsafe_bitcast[UInt8]()
        var off8 = UInt8(off)
        var rng8 = UInt8(rng)
        var bcnt = 0
        var buf = UInt32(0)
        for i in range(count):
            ptr.unsafe_store(i, off8 + _lemire_u8_buffered(bg, rng8, bcnt, buf))
    else:
        # BOOL
        var ptr = dst.data_ptr()
        var offb = UInt8(off & UInt64(1))
        var rngb = UInt8(rng & UInt64(1))
        var bcnt = 0
        var buf = UInt32(0)
        for i in range(count):
            ptr.unsafe_store(i, offb | _buffered_bool(bg, rngb, bcnt, buf))
    _ = dst.size()


# ---------------------------------------------------------------------------
# Public entry points for Generator.integers
# ---------------------------------------------------------------------------


def dist_integers_scalar(
    bg: BitGenerator,
    low: Int,
    high: Optional[Int],
    size: Optional[List[Int]],
    dtype: DTypeDesc,
    endpoint: Bool,
) raises -> NDArray:
    """Implement ``Generator.integers`` for scalar signed bounds."""
    if not _is_supported_int_dtype(dtype.code):
        raise unsupported_dtype_error(dtype, "integers")
    var pair = _validate_and_compute_range_signed(low, high, dtype, endpoint)
    var shape = size.value().copy() if size else List[Int]()
    _ = validate_shape(shape)
    var dst = empty(shape, dtype)
    _fill_integers_scalar(bg, dst, pair[0], pair[1])
    return dst^


def dist_integers_u64(
    bg: BitGenerator,
    low: UInt64,
    high: Optional[UInt64],
    size: Optional[List[Int]],
    dtype: DTypeDesc,
    endpoint: Bool,
) raises -> NDArray:
    """Implement ``Generator.integers`` for scalar ``UInt64`` bounds."""
    if not _is_supported_int_dtype(dtype.code):
        raise unsupported_dtype_error(dtype, "integers")
    var pair = _validate_and_compute_range_u64(low, high, dtype, endpoint)
    var shape = size.value().copy() if size else List[Int]()
    _ = validate_shape(shape)
    var dst = empty(shape, dtype)
    _fill_integers_scalar(bg, dst, pair[0], pair[1])
    return dst^


def _load_int_bound(
    imm arr: NDArray, byte_offset: Int
) raises -> Tuple[Int, UInt64, Bool]:
    """Read an element of ``arr`` as ``(signed_int, u64_val, is_u64_large)``."""
    var sv = load_scalar_value(arr._buffer[].ptr, byte_offset, arr.dtype())
    var c = arr.dtype().code
    if c == DTypeCode.UINT64:
        var u = sv.as_uint64()
        if u > UInt64(9223372036854775807):
            return (0, u, True)
        return (Int(u), u, False)
    if is_unsigned(c):
        var u = sv.as_uint64()
        return (Int(u), u, False)
    if c == DTypeCode.BOOL:
        var b = 1 if sv.as_bool() else 0
        return (b, UInt64(b), False)
    if (
        c == DTypeCode.FLOAT16
        or c == DTypeCode.FLOAT32
        or c == DTypeCode.FLOAT64
    ):
        var iv = Int(sv.as_float64())
        return (iv, UInt64(iv), False)
    var iv = Int(sv.as_int64())
    return (iv, UInt64(iv), False)


def _advance_coords(
    mut coords: List[Int], imm shape: List[Int], ndim: Int
) -> Bool:
    var ax = ndim - 1
    while ax >= 0:
        coords[ax] += 1
        if coords[ax] < shape[ax]:
            return True
        coords[ax] = 0
        ax -= 1
    return False


def _offset_at(
    imm coords: List[Int], imm strides: List[Int], base_offset: Int
) -> Int:
    var off = base_offset
    for ax in range(len(coords)):
        off += coords[ax] * strides[ax]
    return off


def dist_integers_array(
    bg: BitGenerator,
    low_arr: NDArray,
    high_opt: Optional[NDArray],
    size: Optional[List[Int]],
    dtype: DTypeDesc,
    endpoint: Bool,
) raises -> NDArray:
    """Implement ``Generator.integers`` with broadcast array ``low`` / ``high`` bounds.
    """
    if not _is_supported_int_dtype(dtype.code):
        raise unsupported_dtype_error(dtype, "integers")

    var has_high = Bool(high_opt)
    var shapes = List[List[Int]](capacity=2)
    if has_high:
        shapes.append(array_shape(low_arr))
        shapes.append(array_shape(high_opt.value()))
    else:
        shapes.append(array_shape(low_arr))
    var out_shape = broadcast_param_shapes(shapes, size)
    var total = validate_shape(out_shape)
    var ndim = len(out_shape)

    var low_strides = effective_strides(
        array_shape(low_arr), array_strides(low_arr), out_shape
    )
    var high_arr = high_opt.value() if has_high else low_arr
    var high_strides = effective_strides(
        array_shape(high_arr), array_strides(high_arr), out_shape
    )

    # Pass 1: validate all broadcast bounds before consuming any PRNG state.
    var offs = List[UInt64](capacity=total)
    var rngs = List[UInt64](capacity=total)
    if total > 0:
        var coords = List[Int](length=ndim, fill=0)
        for _ in range(total):
            var pair: Tuple[UInt64, UInt64]
            if not has_high:
                var h_val = _load_int_bound(
                    low_arr, _offset_at(coords, low_strides, low_arr.offset())
                )
                if h_val[2]:
                    pair = _validate_and_compute_range_u64(
                        h_val[1], None, dtype, endpoint
                    )
                else:
                    pair = _validate_and_compute_range_signed(
                        h_val[0], None, dtype, endpoint
                    )
            else:
                var l_val = _load_int_bound(
                    low_arr, _offset_at(coords, low_strides, low_arr.offset())
                )
                var h_val = _load_int_bound(
                    high_arr,
                    _offset_at(coords, high_strides, high_arr.offset()),
                )
                if l_val[2] or h_val[2]:
                    if not l_val[2] and l_val[0] < 0:
                        raise value_error(
                            String("low is out of bounds for ", dtype.name())
                        )
                    pair = _validate_and_compute_range_u64(
                        l_val[1], h_val[1], dtype, endpoint
                    )
                else:
                    pair = _validate_and_compute_range_signed(
                        l_val[0], h_val[0], dtype, endpoint
                    )
            offs.append(pair[0])
            rngs.append(pair[1])
            _ = _advance_coords(coords, out_shape, ndim)

    var dst = empty(out_shape, dtype)
    if total == 0:
        return dst^

    var c = dtype.code
    var bcnt = 0
    var buf = UInt32(0)
    if c == DTypeCode.INT64 or c == DTypeCode.UINT64:
        var ptr = dst.data_ptr().unsafe_bitcast[UInt64]()
        for i in range(total):
            ptr.unsafe_store(i, offs[i] + _lemire_u64_bg(bg, rngs[i]))
    elif c == DTypeCode.INT32 or c == DTypeCode.UINT32:
        var ptr = dst.data_ptr().unsafe_bitcast[UInt32]()
        for i in range(total):
            ptr.unsafe_store(
                i, UInt32(offs[i]) + _lemire_u32_bg(bg, UInt32(rngs[i]))
            )
    elif c == DTypeCode.INT16 or c == DTypeCode.UINT16:
        var ptr = dst.data_ptr().unsafe_bitcast[UInt16]()
        for i in range(total):
            ptr.unsafe_store(
                i,
                UInt16(offs[i])
                + _lemire_u16_buffered(bg, UInt16(rngs[i]), bcnt, buf),
            )
    elif c == DTypeCode.INT8 or c == DTypeCode.UINT8:
        var ptr = dst.data_ptr().unsafe_bitcast[UInt8]()
        for i in range(total):
            ptr.unsafe_store(
                i,
                UInt8(offs[i])
                + _lemire_u8_buffered(bg, UInt8(rngs[i]), bcnt, buf),
            )
    else:
        var ptr = dst.data_ptr()
        for i in range(total):
            ptr.unsafe_store(
                i,
                UInt8(offs[i] & UInt64(1))
                | _buffered_bool(bg, UInt8(rngs[i] & UInt64(1)), bcnt, buf),
            )
    _ = low_arr.size()
    _ = high_arr.size()
    _ = dst.size()
    return dst^
