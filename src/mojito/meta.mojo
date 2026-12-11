"""Array metadata for mojito (Step 03; SBO-hardened in v1.3.1).

An :class:`ArrayMeta` is the per-array descriptor that NumPy keeps in every
``ndarray`` object: dtype, rank, shape, and byte strides.

Small Buffer Optimization (v1.3.1, frozen for ``ABI_VERSION = 1``)
------------------------------------------------------------------

* Ranks ``0 <= ndim <= SBO_NDIM`` (6) store shape and byte strides inline
  inside ``ArrayMeta`` via fixed-size ``Array[Int, 6]`` buffers with **zero
  heap allocations** and a no-op destructor.
* Ranks ``SBO_NDIM < ndim <= MAXDIMS`` (7..64) seamlessly fall back to a single
  combined heap allocation of ``2 * ndim`` words (``shape[0..ndim)`` followed
  by ``strides[0..ndim)``) held in a niche-optimized 8-byte
  ``Optional[Pointer[Int, MutUntrackedOrigin]]``, freed in ``__deinit__``.
* ``NDArray`` embeds ``ArrayMeta`` directly by value (120 B meta / 144 B
  ``NDArray``), guaranteeing structurally that distinct arrays and views
  **never share a mutable** ``ArrayMeta`` while eliminating all metadata heap
  allocations on views and shallow copies for 0-D..6-D arrays.
* Strides are always in **bytes**, matching NumPy's ``ndarray.strides``.

Empty and 0-D arrays
--------------------

NumPy's freshly allocated arrays use all-zero strides when their size is zero
(``np.empty((2, 0, 3)).strides == (0, 0, 0)``) and no strides at all for a 0-D
scalar (``shape == ()``, ``size == 1``).  :func:`ArrayMeta.from_shape`
reproduces that exactly.  Contiguity is still reported as ``True`` for every
zero-size array and for every axis of extent 1, regardless of its stride, which
is NumPy's documented edge-case rule (see ``02_NUMPY_CORE_FINDINGS.md`` §4.2).

All errors are tagged ``ValueError: ...`` strings, following the convention
established by the dtype and memory modules.
"""

from std.collections import Array, List, Optional
from std.memory import Pointer
from std.memory.alloc import unsafe_alloc

from mojito import MAXDIMS
from mojito.dtype import N_DTYPES, DTypeDesc

# ---------------------------------------------------------------------------
# Constants and validation
# ---------------------------------------------------------------------------

comptime SBO_NDIM = 6
"""Inline shape/stride rank capacity inside ``ArrayMeta`` (0-D..6-D: 0 allocs)."""

comptime ORDER_C = UInt8(0)
"""C-order (row-major) layout token; matches NumPy's ``order='C'``."""

comptime ORDER_F = UInt8(1)
"""Fortran-order (column-major) layout token; matches ``order='F'``."""


def is_valid_order(order: UInt8) -> Bool:
    """Return whether ``order`` is :comptime:`ORDER_C` or :comptime:`ORDER_F`.
    """
    return order == ORDER_C or order == ORDER_F


def order_name(order: UInt8) -> String:
    """Human-readable order name (``C``/``F``/``?``)."""
    if order == ORDER_C:
        return String("C")
    if order == ORDER_F:
        return String("F")
    return String("?")


def is_valid_dtype(dtype: DTypeDesc) -> Bool:
    """Return whether ``dtype`` is one of the 14 supported numeric dtypes."""
    return dtype.itemsize > 0 and dtype.code.value < UInt8(N_DTYPES)


def validate_shape(imm shape: List[Int]) raises:
    """Validate rank and dimensions with NumPy 2.5.5's error text.

    Raises:
        Error: Tagged ``ValueError`` for rank > 64 or a negative dimension.
    """
    var ndim = len(shape)
    if ndim > MAXDIMS:
        raise Error(
            String(
                (
                    "ValueError: maximum supported dimension for an ndarray is"
                    " currently "
                ),
                MAXDIMS,
                ", found ",
                ndim,
            )
        )
    for i in range(ndim):
        if shape[i] < 0:
            raise Error("ValueError: negative dimensions are not allowed")


def shape_size(imm shape: List[Int]) -> Int:
    """Product of ``shape`` (1 for a 0-D scalar, 0 for any zero-size shape)."""
    var result = 1
    for i in range(len(shape)):
        result *= shape[i]
    return result


# ---------------------------------------------------------------------------
# ArrayMeta (SBO_NDIM = 6, 120 bytes)
# ---------------------------------------------------------------------------


struct ArrayMeta(Deinitable, Movable):
    """Dtype + shape + byte strides for one array or view (SBO up to 6-D).

    The low-level constructor allocates zeroed metadata storage and performs no
    validation; use :meth:`from_shape` or :meth:`from_shape_strides` for
    checked construction.  ``NDArray`` only builds metas through those checked
    paths, SBO direct view builders, or :meth:`copy`.
    """

    var dtype: DTypeDesc
    """Element dtype descriptor (code + itemsize + alignment)."""

    var ndim: Int
    """Rank in ``[0, 64]``."""

    var _inline_shape: Array[Int, SBO_NDIM]
    """Inline extents for ``ndim <= SBO_NDIM``."""

    var _inline_strides: Array[Int, SBO_NDIM]
    """Inline byte strides for ``ndim <= SBO_NDIM``."""

    var _heap_dims: Optional[Pointer[Int, MutUntrackedOrigin]]
    """Combined ``2 * ndim`` allocation (shape then strides) iff ``ndim > SBO_NDIM``."""

    def __init__(out self, ndim: Int, dtype: DTypeDesc):
        """Initialize metadata storage (unchecked, internal; 0 allocs if ``ndim <= 6``).
        """
        self.dtype = dtype
        self.ndim = ndim
        self._inline_shape = Array[Int, SBO_NDIM](fill=0)
        self._inline_strides = Array[Int, SBO_NDIM](fill=0)
        if ndim > SBO_NDIM:
            var buf = unsafe_alloc[Int](2 * ndim)
            for i in range(2 * ndim):
                buf.unsafe_store(i, 0)
            self._heap_dims = Optional(buf)
        else:
            self._heap_dims = None

    def __init__(out self, *, deinit move: Self):
        """Transfer metadata ownership from ``move``."""
        self.dtype = move.dtype
        self.ndim = move.ndim
        self._inline_shape = move._inline_shape^
        self._inline_strides = move._inline_strides^
        self._heap_dims = move._heap_dims

    def __deinit__(deinit self):
        """Release heap fallback storage if ``ndim > SBO_NDIM`` (no-op for SBO).
        """
        if case .Some(buf) = self._heap_dims:
            buf.unsafe_free()

    # -- element accessors ------------------------------------------------

    @always_inline
    def shape_at(self, axis: Int) -> Int:
        """Extent of ``axis`` (caller must pass a valid axis)."""
        if case .Some(buf) = self._heap_dims:
            return buf.unsafe_load(axis)
        return self._inline_shape[axis]

    @always_inline
    def stride_at(self, axis: Int) -> Int:
        """Byte stride of ``axis`` (caller must pass a valid axis)."""
        if case .Some(buf) = self._heap_dims:
            return buf.unsafe_load(self.ndim + axis)
        return self._inline_strides[axis]

    @always_inline
    def set_shape_at(mut self, axis: Int, value: Int):
        """Set extent of ``axis`` (caller must pass a valid axis)."""
        if case .Some(buf) = self._heap_dims:
            buf.unsafe_store(axis, value)
        else:
            self._inline_shape[axis] = value

    @always_inline
    def set_stride_at(mut self, axis: Int, value: Int):
        """Set byte stride of ``axis`` (caller must pass a valid axis)."""
        if case .Some(buf) = self._heap_dims:
            buf.unsafe_store(self.ndim + axis, value)
        else:
            self._inline_strides[axis] = value

    # -- construction -----------------------------------------------------

    @staticmethod
    def from_shape(
        imm shape: List[Int],
        dtype: DTypeDesc,
        order: UInt8 = ORDER_C,
    ) raises -> Self:
        """Build checked contiguous metadata for ``shape``.

        Raises:
            Error: Tagged ``ValueError`` for invalid rank/shape/order, or
                ``TypeError`` for an unsupported dtype code.
        """
        validate_shape(shape)
        if not is_valid_dtype(dtype):
            raise Error(
                String("TypeError: invalid dtype code ", Int(dtype.code.value))
            )
        if not is_valid_order(order):
            raise Error(
                String(
                    "ValueError: order must be 'C' or 'F', got '",
                    order_name(order),
                    "'",
                )
            )
        return ArrayMeta._from_shape_unchecked(shape, dtype, order)

    @staticmethod
    def from_shape_strides(
        imm shape: List[Int],
        imm strides: List[Int],
        dtype: DTypeDesc,
    ) raises -> Self:
        """Build metadata from explicit byte strides (views, tests, spans).

        Strides may be negative or zero.  The caller (``NDArray``) is
        responsible for checking that the referenced buffer covers the full
        address range; :meth:`ArrayMeta.validate` checks only metadata-local
        invariants.
        """
        validate_shape(shape)
        if len(strides) != len(shape):
            raise Error(
                String(
                    "ValueError: strides rank ",
                    len(strides),
                    " does not match shape rank ",
                    len(shape),
                )
            )
        if not is_valid_dtype(dtype):
            raise Error(
                String("TypeError: invalid dtype code ", Int(dtype.code.value))
            )
        var ndim = len(shape)
        var result = Self(ndim, dtype)
        if case .Some(buf) = result._heap_dims:
            for i in range(ndim):
                buf.unsafe_store(i, shape[i])
                buf.unsafe_store(ndim + i, strides[i])
        else:
            for i in range(ndim):
                result._inline_shape[i] = shape[i]
                result._inline_strides[i] = strides[i]
        return result^

    @staticmethod
    def _from_shape_unchecked(
        imm shape: List[Int],
        dtype: DTypeDesc,
        order: UInt8,
    ) -> Self:
        """Contiguous metadata construction; caller has validated everything."""
        var ndim = len(shape)
        var result = Self(ndim, dtype)
        var size = 1
        for i in range(ndim):
            var extent = shape[i]
            result.set_shape_at(i, extent)
            size *= extent

        if size == 0:
            # NumPy's fresh empty/zeros arrays use all-zero strides (already 0).
            return result^

        var stride = Int(dtype.itemsize)
        if order == ORDER_C:
            for i in range(ndim - 1, -1, -1):
                result.set_stride_at(i, stride)
                stride *= shape[i]
        else:
            for i in range(ndim):
                result.set_stride_at(i, stride)
                stride *= shape[i]
        return result^

    # -- queries ----------------------------------------------------------

    @always_inline
    def size(self) -> Int:
        """Number of elements (1 for 0-D, 0 for any zero-size shape)."""
        var result = 1
        if case .Some(buf) = self._heap_dims:
            for i in range(self.ndim):
                result *= buf.unsafe_load(i)
        else:
            for i in range(self.ndim):
                result *= self._inline_shape[i]
        return result

    @always_inline
    def itemsize(self) -> Int:
        """Element size in bytes."""
        return Int(self.dtype.itemsize)

    @always_inline
    def nbytes(self) -> Int:
        """Logical data size in bytes (``size * itemsize``)."""
        return self.size() * self.itemsize()

    # -- contiguity (exact NumPy 2.5.5 rules) -----------------------------

    def is_c_contiguous(self) -> Bool:
        """Exact ``flags.c_contiguous`` rule, including empty/unit extents.

        Any zero-size array is contiguous.  Extent-1 axes are ignored whatever
        their stride.  Otherwise strides must match C order from the last axis
        inward, with the innermost stride equal to ``itemsize``.
        """
        if self.size() == 0:
            return True
        var expected = self.itemsize()
        for i in range(self.ndim - 1, -1, -1):
            var extent = self.shape_at(i)
            if extent != 1:
                if self.stride_at(i) != expected:
                    return False
                expected *= extent
        return True

    def is_f_contiguous(self) -> Bool:
        """Exact ``flags.f_contiguous`` rule (mirror of the C rule)."""
        if self.size() == 0:
            return True
        var expected = self.itemsize()
        for i in range(self.ndim):
            var extent = self.shape_at(i)
            if extent != 1:
                if self.stride_at(i) != expected:
                    return False
                expected *= extent
        return True

    # -- address range ----------------------------------------------------

    def byte_bounds(self, offset: Int, itemsize: Int) -> Tuple[Int, Int]:
        """Return ``(low, high)`` byte bounds of the strided address range.

        ``low`` is the smallest element start offset and ``high`` is one past
        the largest element's last byte (NumPy's ``byte_bounds`` convention).
        Negative strides are handled by moving ``low`` and positive strides by
        moving ``high``.  A zero-size array has an empty ``(offset, offset)``
        range.  0-D arrays cover exactly ``itemsize`` bytes.
        """
        if self.size() == 0:
            return (offset, offset)

        var low = offset
        var high = offset + itemsize
        for i in range(self.ndim):
            var extent = self.shape_at(i)
            if extent <= 1:
                continue
            var stride = self.stride_at(i)
            var span = (extent - 1) * stride
            if span < 0:
                low += span
            else:
                high += span
        return (low, high)

    # -- validation and copying -------------------------------------------

    def validate(self) raises:
        """Check the metadata-local hard invariants (1-3, 9).

        Raises:
            Error: Tagged ``ValueError`` if rank/shape/dtype are invalid.
        """
        if self.ndim < 0 or self.ndim > MAXDIMS:
            raise Error(
                String("ValueError: ArrayMeta ndim out of range: ", self.ndim)
            )
        if not is_valid_dtype(self.dtype):
            raise Error(
                String(
                    "ValueError: ArrayMeta has an invalid dtype code: ",
                    Int(self.dtype.code.value),
                )
            )
        for i in range(self.ndim):
            if self.shape_at(i) < 0:
                raise Error(
                    String(
                        "ValueError: ArrayMeta negative dimension at axis ",
                        i,
                    )
                )

    def copy(self) -> Self:
        """Deep-copy dtype/shape/strides into fresh storage (0 allocs if ``ndim <= 6``).
        """
        var result = Self(self.ndim, self.dtype)
        if case .Some(dst) = result._heap_dims:
            if case .Some(src) = self._heap_dims:
                for i in range(2 * self.ndim):
                    dst.unsafe_store(i, src.unsafe_load(i))
        else:
            for i in range(self.ndim):
                result._inline_shape[i] = self._inline_shape[i]
                result._inline_strides[i] = self._inline_strides[i]
        return result^

    def copy_with_order(self, order: UInt8) -> Self:
        """Fresh contiguous metadata with the same shape and ``order``.

        ``order`` is assumed validated (``ORDER_C`` or ``ORDER_F``); this is
        the non-raising path used by ``NDArray.copy()``.
        """
        var result = Self(self.ndim, self.dtype)
        for i in range(self.ndim):
            result.set_shape_at(i, self.shape_at(i))

        var size = self.size()
        if size == 0:
            return result^

        var stride = self.itemsize()
        if order == ORDER_C:
            for i in range(self.ndim - 1, -1, -1):
                result.set_stride_at(i, stride)
                stride *= self.shape_at(i)
        else:
            for i in range(self.ndim):
                result.set_stride_at(i, stride)
                stride *= self.shape_at(i)
        return result^
