"""Array metadata for mojito (Step 03).

An :class:`ArrayMeta` is the per-array descriptor that NumPy keeps in every
``ndarray`` object: dtype, rank, shape, and byte strides.  It is heap-sized by
rank (``2 * ndim`` machine words) rather than a fixed 64-rank inline array, so an
``NDArray`` view stays cheap and a rank-0 scalar does not pay for 1 KiB of
metadata.

Ownership rules
---------------

* Shape and stride storage is allocated with ``unsafe_alloc`` and freed in
  ``__deinit__``; the struct is move-only.
* Distinct arrays and views **never share a mutable** ``ArrayMeta``.  Whenever
  ``NDArray`` makes a shallow copy or a view it allocates a fresh meta via
  :meth:`ArrayMeta.copy` and updates only that copy.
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

from std.collections import List
from std.memory import Pointer
from std.memory.alloc import unsafe_alloc

from mojito import MAXDIMS
from mojito.dtype import N_DTYPES, DTypeDesc

# ---------------------------------------------------------------------------
# Constants and validation
# ---------------------------------------------------------------------------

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
# ArrayMeta
# ---------------------------------------------------------------------------


struct ArrayMeta(Deinitable, Movable):
    """Dtype + shape + byte strides for one array or view.

    The low-level constructor allocates zeroed shape/stride arrays and performs
    no validation; use :meth:`from_shape` or :meth:`from_shape_strides` for
    checked construction.  ``NDArray`` only builds metas through those checked
    paths or through :meth:`copy`.
    """

    var dtype: DTypeDesc
    """Element dtype descriptor (code + itemsize + alignment)."""

    var ndim: Int
    """Rank in ``[0, 64]``."""

    var shape: Pointer[Int, MutUntrackedOrigin]
    """Length ``ndim`` (at least one word allocated); element counts."""

    var strides: Pointer[Int, MutUntrackedOrigin]
    """Length ``ndim`` (at least one word allocated); byte strides."""

    def __init__(out self, ndim: Int, dtype: DTypeDesc):
        """Allocate zeroed metadata storage (unchecked, internal)."""
        self.dtype = dtype
        self.ndim = ndim
        self.shape = unsafe_alloc[Int](max(ndim, 1))
        self.strides = unsafe_alloc[Int](max(ndim, 1))
        for i in range(max(ndim, 0)):
            self.shape.unsafe_store(i, 0)
            self.strides.unsafe_store(i, 0)

    def __init__(out self, *, deinit move: Self):
        """Transfer metadata ownership from ``move``."""
        self.dtype = move.dtype
        self.ndim = move.ndim
        self.shape = move.shape
        self.strides = move.strides

    def __deinit__(deinit self):
        """Release shape and stride storage."""
        self.shape.unsafe_free()
        self.strides.unsafe_free()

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
        var result = Self(len(shape), dtype)
        for i in range(len(shape)):
            result.shape.unsafe_store(i, shape[i])
            result.strides.unsafe_store(i, strides[i])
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
        for i in range(ndim):
            result.shape.unsafe_store(i, shape[i])

        var size = 1
        for i in range(ndim):
            size *= shape[i]

        if size == 0:
            # NumPy's fresh empty/zeros arrays use all-zero strides.
            for i in range(ndim):
                result.strides.unsafe_store(i, 0)
            return result^

        var stride = Int(dtype.itemsize)
        if order == ORDER_C:
            for i in range(ndim - 1, -1, -1):
                result.strides.unsafe_store(i, stride)
                stride *= shape[i]
        else:
            for i in range(ndim):
                result.strides.unsafe_store(i, stride)
                stride *= shape[i]
        return result^

    # -- queries ----------------------------------------------------------

    def size(self) -> Int:
        """Number of elements (1 for 0-D, 0 for any zero-size shape)."""
        var result = 1
        for i in range(self.ndim):
            result *= self.shape.unsafe_load(i)
        return result

    def itemsize(self) -> Int:
        """Element size in bytes."""
        return Int(self.dtype.itemsize)

    def nbytes(self) -> Int:
        """Logical data size in bytes (``size * itemsize``)."""
        return self.size() * self.itemsize()

    def shape_at(self, axis: Int) -> Int:
        """Extent of ``axis`` (caller must pass a valid axis)."""
        return self.shape.unsafe_load(axis)

    def stride_at(self, axis: Int) -> Int:
        """Byte stride of ``axis`` (caller must pass a valid axis)."""
        return self.strides.unsafe_load(axis)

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
            var extent = self.shape.unsafe_load(i)
            if extent != 1:
                if self.strides.unsafe_load(i) != expected:
                    return False
                expected *= extent
        return True

    def is_f_contiguous(self) -> Bool:
        """Exact ``flags.f_contiguous`` rule (mirror of the C rule)."""
        if self.size() == 0:
            return True
        var expected = self.itemsize()
        for i in range(self.ndim):
            var extent = self.shape.unsafe_load(i)
            if extent != 1:
                if self.strides.unsafe_load(i) != expected:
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
            var extent = self.shape.unsafe_load(i)
            if extent <= 1:
                continue
            var stride = self.strides.unsafe_load(i)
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
            if self.shape.unsafe_load(i) < 0:
                raise Error(
                    String(
                        "ValueError: ArrayMeta negative dimension at axis ",
                        i,
                    )
                )

    def copy(self) -> Self:
        """Deep-copy dtype/shape/strides into fresh storage (fresh meta)."""
        var result = Self(self.ndim, self.dtype)
        for i in range(self.ndim):
            result.shape.unsafe_store(i, self.shape.unsafe_load(i))
            result.strides.unsafe_store(i, self.strides.unsafe_load(i))
        return result^

    def copy_with_order(self, order: UInt8) -> Self:
        """Fresh contiguous metadata with the same shape and ``order``.

        ``order`` is assumed validated (``ORDER_C`` or ``ORDER_F``); this is
        the non-raising path used by ``NDArray.copy()``.
        """
        var result = Self(self.ndim, self.dtype)
        for i in range(self.ndim):
            result.shape.unsafe_store(i, self.shape.unsafe_load(i))

        var size = self.size()
        if size == 0:
            for i in range(self.ndim):
                result.strides.unsafe_store(i, 0)
            return result^

        var stride = self.itemsize()
        if order == ORDER_C:
            for i in range(self.ndim - 1, -1, -1):
                result.strides.unsafe_store(i, stride)
                stride *= self.shape.unsafe_load(i)
        else:
            for i in range(self.ndim):
                result.strides.unsafe_store(i, stride)
                stride *= self.shape.unsafe_load(i)
        return result^
