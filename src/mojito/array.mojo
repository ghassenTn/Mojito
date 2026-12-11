"""Core ``NDArray`` type for mojito (Step 03).

``NDArray`` is a small, type-erased array object:

* ``_meta``   — an inline ``ArrayMeta`` holding dtype/shape/byte strides (SBO up to 6-D);
* ``_buffer`` — an ``ArcPointer[Buffer]`` shared by every view and shallow copy;
* ``_offset`` — byte offset of element ``[0, 0, ...]`` inside the buffer;
* ``_flags``  — ``WRITEABLE``, ``OWNDATA`` and ``ALIGNED`` bits.

``C_CONTIGUOUS`` and ``F_CONTIGUOUS`` are derived from metadata on demand, so
they can never go stale.  This step implements owned creation, zero-filling,
views, shallow (A2) copies, deep copies, flags, and invariant checking.  Element
load/store, indexing, broadcasting, and ufuncs arrive in later steps.

Copy semantics (Amendment A2, verified by compiler probes)
----------------------------------------------------------

* ``var b = a`` and ``List[NDArray].append(a)`` use
  ``__init__(out self, *, copy: Self)``: **O(1) shallow copy** with a fresh
  ``ArrayMeta``, shared ``Buffer`` (refcount +1), ``OWNDATA = False``, and the
  source array's current ``WRITEABLE`` bit.
* ``a.view()`` has the same O(1) behavior and is the intent-revealing spelling.
* ``a.copy()`` is the **deep data copy**: new aligned buffer, contiguous output
  order (C by default), ``OWNDATA = True``, ``WRITEABLE = True``, offset 0.
  ``a.deep_copy(order)`` is the checked-order spelling.

Mojo 1.2 detail: ``Copyable`` synthesizes a non-raising ``copy(self) -> Self``
that forwards to the copy constructor.  An inherent method with exactly that
signature overrides the synthesized one (and is honoured even through a generic
``T: Copyable`` instantiation), so ``a.copy()`` can be deep while ``var b = a``
stays shallow.  A *raising* ``copy(self)`` would be ambiguous with the generated
one; therefore ``copy()`` is non-raising and ``deep_copy(order)`` is the
validating variant.  This rule is recorded in blueprint §5.5/§19.
"""

from std.builtin.builtin_slice import Slice
from std.collections import List
from std.complex import ComplexSIMD
from std.format import Writable, Writer
from std.math import Absable
from std.memory import ArcPointer, Pointer, bitcast
from std.os import abort

from mojito import MAXDIMS
from mojito.casting import (
    SAME_VALUE,
    astype_casting_from_name,
    astype_order_from_name,
    can_share_astype,
    copy_pair,
    copy_pair_contiguous,
    copyto_casting_from_name,
    layout_strides,
)
from mojito.dtype import (
    CastingRule,
    DTypeCode,
    DTypeDesc,
    N_DTYPES,
    STORAGE,
    ScalarKind,
    can_cast,
    casting_rule_name,
    check_weak_int_fits,
    is_boolean,
    is_float,
    is_integer,
    is_signed,
    result_type,
    weak_scalar_result_type,
)
from mojito.indexing import (
    IndexArrayRef,
    IndexPlan,
    IndexSpec,
    KIND_ARRAY,
    KIND_ELLIPSIS,
    KIND_INDEX,
    KIND_NEWAXIS,
    KIND_SLICE,
    SliceSpec,
    _slice_length,
    index_spec,
    normalize_axis,
    normalize_swap_axis,
    plan_basic_index,
)
from mojito.iteration import (
    effective_strides,
    shape_size,
    shape_text,
    shapes_text,
    try_broadcast_shapes,
)
from mojito.memory import Buffer, DEFAULT_ALIGNMENT, keep_alive
from mojito.printing import array_repr, array_str
from mojito.meta import (
    ArrayMeta,
    ORDER_C,
    ORDER_F,
    SBO_NDIM,
    is_valid_dtype,
    is_valid_order,
    order_name,
)
from mojito.ufunc.binary import (
    add as _ufunc_add,
    floor_divide as _ufunc_floor_divide,
    fmax as _ufunc_fmax,
    fmin as _ufunc_fmin,
    maximum as _ufunc_maximum,
    minimum as _ufunc_minimum,
    multiply as _ufunc_multiply,
    power as _ufunc_power,
    remainder as _ufunc_remainder,
    subtract as _ufunc_subtract,
    true_divide as _ufunc_true_divide,
)
from mojito.ufunc.compare import (
    equal as _ufunc_equal,
    greater as _ufunc_greater,
    greater_equal as _ufunc_greater_equal,
    less as _ufunc_less,
    less_equal as _ufunc_less_equal,
    not_equal as _ufunc_not_equal,
)
from mojito.ufunc.logical import (
    bitwise_and as _ufunc_bitwise_and,
    bitwise_or as _ufunc_bitwise_or,
    bitwise_xor as _ufunc_bitwise_xor,
    left_shift as _ufunc_left_shift,
    logical_and as _ufunc_logical_and,
    logical_or as _ufunc_logical_or,
    logical_xor as _ufunc_logical_xor,
    right_shift as _ufunc_right_shift,
)
from mojito.ufunc.unary import (
    absolute as _ufunc_absolute,
    invert as _ufunc_invert,
    negative as _ufunc_negative,
    positive as _ufunc_positive,
)
from mojito.shape import (
    broadcast_to as _shape_broadcast_to,
    diagonal as _shape_diagonal,
    flatten as _shape_flatten,
    ravel as _shape_ravel,
    repeat as _shape_repeat,
    reshape as _shape_reshape,
)
from mojito.reduce import (
    all as _reduce_all,
    any as _reduce_any,
    argmax as _reduce_argmax,
    argmin as _reduce_argmin,
    max as _reduce_max,
    mean as _reduce_mean,
    min as _reduce_min,
    prod as _reduce_prod,
    stddev as _reduce_stddev,
    sum as _reduce_sum,
    variance as _reduce_variance,
)
from mojito.linalg._blas_level3 import (
    dot as _linalg_dot,
    matmul as _linalg_matmul,
    trace_core as _linalg_trace,
)
from mojito.sorting import (
    argpartition as _sorting_argpartition,
    argsort as _sorting_argsort,
    partition_inplace as _sorting_partition_inplace,
    partition_inplace_list as _sorting_partition_inplace_list,
    searchsorted as _sorting_searchsorted,
    sort_inplace as _sorting_sort_inplace,
)
from mojito.scalar import (
    NestedList,
    SCALAR_INT,
    SCALAR_UINT,
    ScalarValue,
    convert_fill,
    convert_full,
    dtype_code_of_scalar,
    infer_full_dtype,
    load_complex_scalar,
    load_scalar,
    load_scalar_value,
    python_from_raw,
    store_complex_scalar,
    store_scalar,
    store_scalar_value,
)

# ---------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------

comptime WRITEABLE = UInt8(0x01)
"""Writes are permitted through this array object."""

comptime OWNDATA = UInt8(0x02)
"""This object was created by an owning constructor and owns its buffer."""

comptime ALIGNED = UInt8(0x04)
"""Data pointer and strides satisfy the dtype's alignment requirement."""

comptime SCALAR_TEMP = UInt8(0x08)
"""Internal: this 0-D array is an implicit Python-scalar temporary.

This bit is never exposed through the NumPy flag queries.  It tells
``set_view`` to use ``PyArray_Pack`` (``convert_fill``) scalar semantics instead
of the unsafe array-cast path used by real source arrays.
"""


def order_from_name(name: String) raises -> UInt8:
    """Resolve ``"C"``/``"F"`` (or lowercase) to an order token."""
    if name == "C" or name == "c":
        return ORDER_C
    if name == "F" or name == "f":
        return ORDER_F
    raise Error(
        String("ValueError: order must be 'C' or 'F', got '", name, "'")
    )


# ---------------------------------------------------------------------------
# NDArray
# ---------------------------------------------------------------------------


struct NDArray(Absable, Deinitable, ImplicitlyCopyable, Writable):
    """A NumPy-style runtime-typed n-dimensional array (ABI_VERSION = 1).

    Metadata (``ArrayMeta`` with ``SBO_NDIM = 6``) is embedded directly by
    value (144 bytes total), eliminating all heap allocations on views and
    shallow copies for ranks ``0..6`` while sharing data via
    ``ArcPointer[Buffer]``.
    """

    var _meta: ArrayMeta
    var _buffer: ArcPointer[Buffer]
    var _offset: Int
    var _flags: UInt8

    # -- construction -----------------------------------------------------

    def __init__(
        out self,
        imm shape: List[Int],
        dtype: DTypeDesc,
        order: UInt8 = ORDER_C,
    ) raises:
        """Allocate an uninitialized owned array with ``shape`` and ``dtype``.

        Raises:
            Error: Tagged ``ValueError`` for invalid rank/shape/order, or
                ``TypeError`` for an unsupported dtype.
        """
        var meta = ArrayMeta.from_shape(shape, dtype, order)
        var buffer = Buffer(meta.nbytes(), alignment=DEFAULT_ALIGNMENT)
        self._meta = meta^
        self._buffer = ArcPointer(buffer^)
        self._offset = 0
        self._flags = WRITEABLE | OWNDATA | ALIGNED
        self.validate_invariants()

    def __init__(
        out self,
        *,
        var buffer: ArcPointer[Buffer],
        var meta: ArrayMeta,
        offset: Int = 0,
        flags: UInt8 = WRITEABLE | ALIGNED,
    ):
        """Internal assembly from existing handles; callers pass owned handles.

        The constructor does not validate; public construction goes through
        ``empty``/``zeros`` or :meth:`unsafe_from_parts`.
        """
        self._meta = meta^
        self._buffer = buffer^
        self._offset = offset
        self._flags = flags

    def __init__(out self, *, copy: Self):
        """A2 shallow copy: fresh inline meta (0 allocs <= 6-D), shared buffer.
        """
        self._meta = copy._meta.copy()
        self._buffer = copy._buffer.copy()
        self._offset = copy._offset
        self._flags = copy._flags & UInt8(0xFD)  # clear OWNDATA

    # -- implicit Python scalars for ``a[...] = value`` -------------------

    @staticmethod
    def _scalar_temp(dtype: DTypeDesc) -> Self:
        """Build a disposable 0-D owner tagged with :comptime:`SCALAR_TEMP`.

        ``ndarray.__setitem__`` converts the right-hand side to the type
        returned by ``__getitem__`` (``NDArray`` here).  These implicit
        constructors make ``a[i] = 5`` compile; the tag lets the assignment
        path recover Python scalar coercion (``PyArray_Pack``) instead of the
        unsafe array cast used for genuine source arrays.
        """
        var meta = ArrayMeta(0, dtype)
        var buffer = Buffer(unsafe_nbytes=Int(dtype.itemsize))
        return Self(
            buffer=ArcPointer(buffer^),
            meta=meta^,
            offset=0,
            flags=WRITEABLE | OWNDATA | ALIGNED | SCALAR_TEMP,
        )

    @implicit
    def __init__(out self, value: Bool):
        self = Self._scalar_temp(DTypeDesc(DTypeCode.BOOL))
        store_scalar_value(
            self._buffer[].ptr, 0, self.dtype(), ScalarValue.from_bool(value)
        )

    @implicit
    def __init__(out self, value: Int):
        self = Self._scalar_temp(DTypeDesc(DTypeCode.INT64))
        store_scalar_value(
            self._buffer[].ptr, 0, self.dtype(), ScalarValue.from_int(value)
        )

    @implicit
    def __init__(out self, value: UInt64):
        self = Self._scalar_temp(DTypeDesc(DTypeCode.UINT64))
        store_scalar_value(
            self._buffer[].ptr, 0, self.dtype(), ScalarValue.from_uint(value)
        )

    @implicit
    def __init__(out self, value: Float64):
        self = Self._scalar_temp(DTypeDesc(DTypeCode.FLOAT64))
        store_scalar_value(
            self._buffer[].ptr, 0, self.dtype(), ScalarValue.from_float(value)
        )

    @implicit
    def __init__(out self, value: ComplexSIMD[DType.float64, 1]):
        self = Self._scalar_temp(DTypeDesc(DTypeCode.COMPLEX128))
        store_scalar_value(
            self._buffer[].ptr,
            0,
            self.dtype(),
            ScalarValue.from_complex(value),
        )

    @staticmethod
    def unsafe_from_parts(
        var buffer: ArcPointer[Buffer],
        var meta: ArrayMeta,
        offset: Int = 0,
        flags: UInt8 = WRITEABLE | ALIGNED,
    ) raises -> Self:
        """Assemble and validate an array from caller-supplied owned handles.

        This is the escape hatch used by tests and by ``unsafe_from_span``:
        the caller transfers both handles and is responsible for the buffer's
        lifetime.  The metadata is checked against the buffer's byte range.
        """
        var result = Self(
            buffer=buffer^, meta=meta^, offset=offset, flags=flags
        )
        result.validate_invariants()
        return result^

    def _index_ref(self) -> IndexArrayRef:
        """Shallow type-erased handle used by advanced-index descriptors."""
        return IndexArrayRef(
            self._buffer.copy(),
            self._meta.copy(),
            self._offset,
            self._flags,
        )

    def as_index_spec(self) -> IndexSpec:
        """Return this array as an advanced-index :class:`IndexSpec`."""
        return IndexSpec.advanced(self._index_ref())

    # -- basic queries ----------------------------------------------------

    @always_inline
    def dtype(self) -> DTypeDesc:
        """Element dtype descriptor."""
        return self._meta.dtype

    @always_inline
    def ndim(self) -> Int:
        """Rank (0 for a scalar array)."""
        return self._meta.ndim

    @always_inline
    def size(self) -> Int:
        """Number of elements (1 for 0-D, 0 for any zero-size shape)."""
        return self._meta.size()

    @always_inline
    def itemsize(self) -> Int:
        """Element size in bytes."""
        return self._meta.itemsize()

    @always_inline
    def nbytes(self) -> Int:
        """Logical data size in bytes (``size * itemsize``)."""
        return self._meta.nbytes()

    @always_inline
    def offset(self) -> Int:
        """Byte offset of element ``[0, 0, ...]`` inside the buffer."""
        return self._offset

    @always_inline
    def shape(self, axis: Int) -> Int:
        """Extent of ``axis``; the caller must pass a valid axis."""
        return self._meta.shape_at(axis)

    @always_inline
    def stride(self, axis: Int) -> Int:
        """Byte stride of ``axis``; the caller must pass a valid axis."""
        return self._meta.stride_at(axis)

    @always_inline
    def buffer_ptr(self) -> Pointer[UInt8, MutUntrackedOrigin]:
        """Pointer to byte 0 of the backing ``Buffer`` (untracked raw pointer).

        Use ``buffer_ptr()`` when indexing by buffer-relative byte offsets that
        already include ``self.offset()`` (such as ``FlatIterator`` offsets or
        ``self.offset() + offset_at(...)``). Always anchor the owning array
        with ``keep_alive(arr)`` after the last raw-pointer access.
        """
        return self._buffer[].ptr

    @always_inline
    def data_ptr(self) -> Pointer[UInt8, MutUntrackedOrigin]:
        """Pointer to element ``[0, 0, ...]`` (``buffer_ptr() + offset()``).

        Element-relative offsets from ``data_ptr()`` start at ``0`` — **never**
        add ``self.offset()`` again. The returned raw pointer is untracked;
        anchor the owning array with ``keep_alive(arr)`` after raw accesses.
        """
        return self._buffer[].ptr.unsafe_offset(self._offset)

    # -- flags ------------------------------------------------------------

    # -- text formatting --------------------------------------------------

    def __str__(self) -> String:
        """NumPy-style ``str(ndarray)`` (without ``array(...)``)."""
        return array_str(self)

    def __repr__(self) -> String:
        """NumPy-style ``repr(ndarray)`` including dtype/shape suffixes."""
        return array_repr(self)

    def write_to[W: Writer](self, mut writer: W):
        """``Writable`` hook used by ``print`` and ``String(...)``."""
        writer.write_string(array_str(self))

    def write_repr_to[W: Writer](self, mut writer: W):
        """``Writable`` hook used by the ``repr`` builtin."""
        writer.write_string(array_repr(self))

    def flags_c(self) -> Bool:
        """Exact NumPy ``C_CONTIGUOUS`` result."""
        return self._meta.is_c_contiguous()

    def flags_f(self) -> Bool:
        """Exact NumPy ``F_CONTIGUOUS`` result."""
        return self._meta.is_f_contiguous()

    def flags_owndata(self) -> Bool:
        """``OWNDATA`` flag."""
        return (self._flags & OWNDATA) != 0

    def flags_writeable(self) -> Bool:
        """``WRITEABLE`` flag for this array object."""
        return (self._flags & WRITEABLE) != 0

    def flags_aligned(self) -> Bool:
        """``ALIGNED`` flag for this array object."""
        return (self._flags & ALIGNED) != 0

    def is_weak_scalar(self) -> Bool:
        """True for the internal 0-D temporaries built from Python scalars.

        The implicit ``NDArray(Bool/Int/UInt64/Float64/Complex)`` constructors
        set :comptime:`SCALAR_TEMP`; ufunc resolution uses this bit to apply
        NEP 50 weak-scalar promotion instead of treating the operand as a
        genuine 0-D array.
        """
        return (self._flags & SCALAR_TEMP) != 0

    def setflags(mut self, writeable: Bool) raises:
        """Set this array's ``WRITEABLE`` flag.

        NumPy semantics (02 §4.5):

        * clearing ``WRITEABLE`` affects only this array object; existing
          views keep their own snapshot flag;
        * restoring ``WRITEABLE = True`` is allowed for an owning array;
        * for a non-owning view it is allowed only while the shared buffer's
          root writeability is still true, otherwise NumPy raises
          ``ValueError: cannot set WRITEABLE flag to True of this array``.

        Raises:
            Error: Tagged ``ValueError`` in the read-only-root case.
        """
        if writeable:
            if (self._flags & WRITEABLE) == 0:
                if (self._flags & OWNDATA) == 0 and not self._buffer[].writable:
                    raise Error(
                        "ValueError: cannot set WRITEABLE flag to True of"
                        " this array"
                    )
                self._flags = self._flags | WRITEABLE
            if (self._flags & OWNDATA) != 0:
                self._buffer[].writable = True
        else:
            self._flags = self._flags & UInt8(0xFE)  # clear WRITEABLE
            if (self._flags & OWNDATA) != 0:
                self._buffer[].writable = False

    # -- views and copies -------------------------------------------------

    def view(self) -> Self:
        """O(1) full-array view: fresh meta, shared buffer, ``OWNDATA=False``.
        """
        return Self(copy=self)

    def copy(self) -> Self:
        """Deep data copy in C order (NumPy ``a.copy()`` default).

        Overrides ``Copyable``'s synthesized shallow ``copy()``; implicit
        assignment (``var b = a``) still invokes the shallow copy constructor.
        """
        return self._copy_with_order(ORDER_C)

    def deep_copy(self, order: UInt8 = ORDER_C) raises -> Self:
        """Deep data copy with a checked destination order (``C`` or ``F``)."""
        if not is_valid_order(order):
            raise Error(
                String(
                    "ValueError: order must be 'C' or 'F', got '",
                    order_name(order),
                    "'",
                )
            )
        return self._copy_with_order(order)

    def _copy_with_order(self, order: UInt8) -> Self:
        """Non-raising deep copy; ``order`` is assumed already validated."""
        var buffer = Buffer(unsafe_nbytes=self.nbytes())
        var meta = self._meta.copy_with_order(order)
        var result = Self(
            buffer=ArcPointer(buffer^),
            meta=meta^,
            offset=0,
            flags=WRITEABLE | OWNDATA | ALIGNED,
        )
        if self.size() > 0:
            result._copy_data_from(self)
        return result^

    def _copy_data_from(mut self, src: Self):
        """Copy every source element into this contiguous destination array."""
        var ndim = src._meta.ndim
        var itemsize = src.itemsize()
        var dst_ptr = self._buffer[].ptr
        var src_ptr = src._buffer[].ptr

        if ndim == 0:
            for b in range(itemsize):
                dst_ptr.unsafe_store(b, src_ptr.unsafe_load(src._offset + b))
            keep_alive(self)
            keep_alive(src)
            return

        var total = src.size()
        if total == 0:
            return

        if (self.flags_c() and src.flags_c()) or (
            self.flags_f() and src.flags_f()
        ):
            var nbytes = total * itemsize
            var sptr = src_ptr.unsafe_offset(src._offset)
            var i = 0
            while i + 32 <= nbytes:
                dst_ptr.unsafe_store[width=32](i, sptr.unsafe_load[width=32](i))
                i += 32
            while i < nbytes:
                dst_ptr.unsafe_store(i, sptr.unsafe_load(i))
                i += 1
            keep_alive(self)
            keep_alive(src)
            return

        var index = List[Int](length=ndim, fill=0)
        for _ in range(total):
            var src_off = src._offset
            var dst_off = 0
            for axis in range(ndim):
                var i = index[axis]
                src_off += i * src._meta.stride_at(axis)
                dst_off += i * self._meta.stride_at(axis)

            for b in range(itemsize):
                dst_ptr.unsafe_store(
                    dst_off + b, src_ptr.unsafe_load(src_off + b)
                )

            # Advance the mixed-radix index from the last axis.
            var axis = ndim - 1
            while axis >= 0:
                index[axis] += 1
                if index[axis] < src._meta.shape_at(axis):
                    break
                index[axis] = 0
                axis -= 1
        keep_alive(self)
        keep_alive(src)

    def fill_zero(mut self) raises:
        """Write zero bytes to every element, respecting strides.

        Raises:
            Error: Tagged ``ValueError`` if this array is read-only.
        """
        if not self.flags_writeable():
            raise Error("ValueError: assignment destination is read-only")

        var ndim = self._meta.ndim
        var itemsize = self.itemsize()
        var ptr = self._buffer[].ptr

        if ndim == 0:
            for b in range(itemsize):
                ptr.unsafe_store(self._offset + b, UInt8(0))
            keep_alive(self)
            return

        var total = self.size()
        if total == 0:
            return

        var index = List[Int](length=ndim, fill=0)
        for _ in range(total):
            var offset = self._offset
            for axis in range(ndim):
                offset += index[axis] * self._meta.stride_at(axis)
            for b in range(itemsize):
                ptr.unsafe_store(offset + b, UInt8(0))

            var axis = ndim - 1
            while axis >= 0:
                index[axis] += 1
                if index[axis] < self._meta.shape_at(axis):
                    break
                index[axis] = 0
                axis -= 1
        keep_alive(self)

    def set_destructor_probe(
        mut self, counter: Pointer[Int, MutUntrackedOrigin]
    ):
        """Install a Buffer destructor counter (tests/diagnostics only)."""
        self._buffer[].set_destructor_probe(counter)

    # -- invariants -------------------------------------------------------

    def validate_invariants(self) raises:
        """Check the blueprint §5.6 hard invariants for this array.

        Invariants 1-5, 7 and 9 are checked here.  Invariant 8 is guaranteed by
        ``ArcPointer``; invariant 6 is enforced by mutating methods; invariant
        10 (broadcast views) applies only once broadcast views exist.

        Raises:
            Error: Tagged ``ValueError`` if any checked invariant fails.
        """
        ref meta = self._meta
        if meta.ndim < 0 or meta.ndim > MAXDIMS:
            raise Error(
                String(
                    (
                        "ValueError: NDArray invariant violated: ndim out of"
                        " range: "
                    ),
                    meta.ndim,
                )
            )
        if not is_valid_dtype(meta.dtype):
            raise Error(
                "ValueError: NDArray invariant violated: itemsize must be"
                " positive and dtype must be supported"
            )
        for axis in range(meta.ndim):
            if meta.shape_at(axis) < 0:
                raise Error(
                    String(
                        (
                            "ValueError: NDArray invariant violated: negative"
                            " dimension at axis "
                        ),
                        axis,
                    )
                )

        var itemsize = meta.itemsize()
        var total = meta.size()
        if total > 0:
            var bounds = meta.byte_bounds(self._offset, itemsize)
            var low = bounds[0]
            var high = bounds[1]
            if low < 0:
                raise Error(
                    String(
                        (
                            "ValueError: NDArray invariant violated: low byte"
                            " offset is negative: "
                        ),
                        low,
                    )
                )
            if high > self._buffer[].nbytes:
                raise Error(
                    String(
                        (
                            "ValueError: NDArray invariant violated: buffer too"
                            " small (needs "
                        ),
                        high,
                        " bytes, has ",
                        self._buffer[].nbytes,
                        ")",
                    )
                )
        else:
            if self._offset < 0 or self._offset > self._buffer[].nbytes:
                raise Error(
                    String(
                        (
                            "ValueError: NDArray invariant violated:"
                            " empty-array offset out of range: "
                        ),
                        self._offset,
                    )
                )

        if (self._flags & OWNDATA) != 0 and self._offset != 0:
            raise Error(
                "ValueError: NDArray invariant violated: OWNDATA implies"
                " a zero offset"
            )

        if (self._flags & ALIGNED) != 0:
            var alignment = Int(meta.dtype.alignment)
            if alignment > 1:
                if (Int(self._buffer[].ptr) + self._offset) % alignment != 0:
                    raise Error(
                        "ValueError: NDArray invariant violated: ALIGNED"
                        " set but data pointer is misaligned"
                    )
                for axis in range(meta.ndim):
                    if meta.stride_at(axis) % alignment != 0:
                        raise Error(
                            "ValueError: NDArray invariant violated:"
                            " ALIGNED set but a stride is misaligned"
                        )

    # -- Step 04: element access -----------------------------------------

    def _require_writeable(self) raises:
        """NumPy's first assignment check: ``WRITEABLE`` before everything."""
        if not self.flags_writeable():
            raise Error("ValueError: assignment destination is read-only")

    def _normalized_axis_index(self, axis: Int, index: Int) raises -> Int:
        """Normalize a negative coordinate and raise NumPy's exact error."""
        var dim = self.shape(axis)
        var normalized = index + dim if index < 0 else index
        if normalized < 0 or normalized >= dim:
            raise Error(
                String(
                    "IndexError: index ",
                    index,
                    " is out of bounds for axis ",
                    axis,
                    " with size ",
                    dim,
                )
            )
        return normalized

    def _flat_offset(self, flat: Int) -> Int:
        """Byte offset of logical C-order flat index ``flat`` (in range)."""
        var offset = self._offset
        var remaining = flat
        var axis = self.ndim() - 1
        while axis >= 0:
            var dim = self.shape(axis)
            var coordinate = remaining % dim
            remaining = remaining // dim
            offset += coordinate * self.stride(axis)
            axis -= 1
        return offset

    def _resolve_item_offset(self, imm indices: List[Int]) raises -> Int:
        """Resolve ``item``/``set_item`` indices to a byte offset.

        Mirrors NumPy 2.5.5 ``ndarray.item`` calling conventions:

        * no indices requires ``size == 1``;
        * one index on a 0-D array is a flat index into its single element;
        * one index on a 1-D array is an axis-0 index;
        * one index on an N-D array (N > 1) is a flat C-order index;
        * ``ndim`` indices are coordinates with negative normalization;
        * any other count raises ``incorrect number of indices``.
        """
        var count = len(indices)
        var ndim = self.ndim()
        var total = self.size()

        if count == 0:
            if total != 1:
                raise Error(
                    "ValueError: can only convert an array of size 1 to a"
                    " Python scalar"
                )
            return self._offset

        if ndim == 0:
            if count != 1:
                raise Error("ValueError: incorrect number of indices for array")
            var index = indices[0]
            if index < -1 or index > 0:
                raise Error(
                    String(
                        "IndexError: index ",
                        index,
                        " is out of bounds for size 1",
                    )
                )
            return self._offset

        if ndim == 1:
            if count != 1:
                raise Error("ValueError: incorrect number of indices for array")
            return self._offset + (
                self._normalized_axis_index(0, indices[0]) * self.stride(0)
            )

        if count == 1:
            var index = indices[0]
            var normalized = index + total if index < 0 else index
            if normalized < 0 or normalized >= total:
                raise Error(
                    String(
                        "IndexError: index ",
                        index,
                        " is out of bounds for size ",
                        total,
                    )
                )
            return self._flat_offset(normalized)

        if count == ndim:
            var offset = self._offset
            for axis in range(ndim):
                offset += self._normalized_axis_index(
                    axis, indices[axis]
                ) * self.stride(axis)
            return offset

        raise Error("ValueError: incorrect number of indices for array")

    def item(self, *indices: Int) raises -> ScalarValue:
        """Return one element as a Python-style :class:`ScalarValue`.

        Calling conventions and error text match NumPy 2.5.5 ``ndarray.item``
        (see :meth:`_resolve_item_offset`).  Use :meth:`item_as` for a typed
        ``Scalar[dt]`` result.
        """
        var resolved = List[Int]()
        for i in range(len(indices)):
            resolved.append(indices[i])
        var offset = self._resolve_item_offset(resolved)
        return python_from_raw(
            load_scalar_value(self._buffer[].ptr, offset, self.dtype())
        )

    def item_as[dt: DType](self, *indices: Int) raises -> Scalar[dt]:
        """Read one element as ``Scalar[dt]``; the array dtype must match."""
        var resolved = List[Int]()
        for i in range(len(indices)):
            resolved.append(indices[i])
        var offset = self._resolve_item_offset(resolved)
        var expected = dtype_code_of_scalar[dt]()
        if self.dtype().code != expected:
            raise Error(
                String(
                    "TypeError: item_as dtype mismatch: array is ",
                    self.dtype().name(),
                    ", requested scalar dtype code ",
                    Int(expected.value),
                )
            )
        return load_scalar[dt](self._buffer[].ptr, offset)

    def item_as_complex[
        dt: DType
    ](self, *indices: Int) raises -> ComplexSIMD[dt, 1]:
        """Read one complex element as ``ComplexSIMD[dt, 1]``."""
        var resolved = List[Int]()
        for i in range(len(indices)):
            resolved.append(indices[i])
        var offset = self._resolve_item_offset(resolved)
        comptime if dt == DType.float32:
            var expected = DTypeCode.COMPLEX64
            if self.dtype().code != expected:
                raise Error(
                    String(
                        "TypeError: item_as_complex dtype mismatch: array is ",
                        self.dtype().name(),
                        ", requested complex64",
                    )
                )
        else:
            var expected = DTypeCode.COMPLEX128
            if self.dtype().code != expected:
                raise Error(
                    String(
                        "TypeError: item_as_complex dtype mismatch: array is ",
                        self.dtype().name(),
                        ", requested complex128",
                    )
                )
        return load_complex_scalar[dt](self._buffer[].ptr, offset)

    def _store_item_value(
        mut self, value: ScalarValue, imm indices: List[Int]
    ) raises:
        """Shared write path: read-only, then index, then ``PyArray_Pack``."""
        self._require_writeable()
        var offset = self._resolve_item_offset(indices)
        var converted = convert_fill(value, self.dtype())
        store_scalar_value(self._buffer[].ptr, offset, self.dtype(), converted)

    def set_item(mut self, value: Bool, *indices: Int) raises:
        """Assign one element using NumPy ``a[index] = value`` coercion."""
        var resolved = List[Int]()
        for i in range(len(indices)):
            resolved.append(indices[i])
        self._store_item_value(ScalarValue.from_bool(value), resolved)

    def set_item(mut self, value: Int, *indices: Int) raises:
        var resolved = List[Int]()
        for i in range(len(indices)):
            resolved.append(indices[i])
        self._store_item_value(ScalarValue.from_int(value), resolved)

    def set_item(mut self, value: UInt64, *indices: Int) raises:
        var resolved = List[Int]()
        for i in range(len(indices)):
            resolved.append(indices[i])
        self._store_item_value(ScalarValue.from_uint(value), resolved)

    def set_item(mut self, value: Float64, *indices: Int) raises:
        var resolved = List[Int]()
        for i in range(len(indices)):
            resolved.append(indices[i])
        self._store_item_value(ScalarValue.from_float(value), resolved)

    def set_item(
        mut self, value: ComplexSIMD[DType.float64, 1], *indices: Int
    ) raises:
        var resolved = List[Int]()
        for i in range(len(indices)):
            resolved.append(indices[i])
        self._store_item_value(ScalarValue.from_complex(value), resolved)

    def set_item(mut self, value: ScalarValue, *indices: Int) raises:
        var resolved = List[Int]()
        for i in range(len(indices)):
            resolved.append(indices[i])
        self._store_item_value(value, resolved)

    def set_item_as[
        dt: DType
    ](mut self, value: Scalar[dt], *indices: Int) raises:
        """Write ``Scalar[dt]`` directly; the array dtype must match."""
        self._require_writeable()
        var resolved = List[Int]()
        for i in range(len(indices)):
            resolved.append(indices[i])
        var offset = self._resolve_item_offset(resolved)
        var expected = dtype_code_of_scalar[dt]()
        if self.dtype().code != expected:
            raise Error(
                String(
                    "TypeError: set_item_as dtype mismatch: array is ",
                    self.dtype().name(),
                    ", requested scalar dtype code ",
                    Int(expected.value),
                )
            )
        store_scalar[dt](self._buffer[].ptr, offset, value)

    def set_item_as_complex[
        dt: DType
    ](mut self, value: ComplexSIMD[dt, 1], *indices: Int) raises:
        """Write ``ComplexSIMD[dt, 1]`` directly; the dtype must match."""
        self._require_writeable()
        var resolved = List[Int]()
        for i in range(len(indices)):
            resolved.append(indices[i])
        var offset = self._resolve_item_offset(resolved)
        comptime if dt == DType.float32:
            if self.dtype().code != DTypeCode.COMPLEX64:
                raise Error(
                    String(
                        (
                            "TypeError: set_item_as_complex dtype mismatch:"
                            " array is "
                        ),
                        self.dtype().name(),
                        ", requested complex64",
                    )
                )
        else:
            if self.dtype().code != DTypeCode.COMPLEX128:
                raise Error(
                    String(
                        (
                            "TypeError: set_item_as_complex dtype mismatch:"
                            " array is "
                        ),
                        self.dtype().name(),
                        ", requested complex128",
                    )
                )
        store_complex_scalar[dt](self._buffer[].ptr, offset, value)

    # -- Step 05: basic indexing and views -------------------------------

    def _new_view_meta(
        self, var meta: ArrayMeta, offset: Int, writeable: Bool
    ) raises -> Self:
        """Wrap an inline :class:`ArrayMeta` as an O(1) shared-buffer view.

        ``OWNDATA`` is always cleared, ``WRITEABLE`` is the current array's
        snapshot, and ``ALIGNED`` is recomputed from the resulting data pointer
        and byte strides.  Zero heap allocations when ``meta.ndim <= SBO_NDIM``.
        """
        var flags = UInt8(0)
        if writeable:
            flags = flags | WRITEABLE

        var alignment = Int(meta.dtype.alignment)
        var aligned = True
        if alignment > 1:
            if (Int(self._buffer[].ptr) + offset) % alignment != 0:
                aligned = False
            else:
                for axis in range(meta.ndim):
                    if meta.stride_at(axis) % alignment != 0:
                        aligned = False
                        break
        if aligned:
            flags = flags | ALIGNED

        var result = Self(
            buffer=self._buffer.copy(),
            meta=meta^,
            offset=offset,
            flags=flags,
        )
        result.validate_invariants()
        return result^

    def _new_view(self, plan: IndexPlan, writeable: Bool) raises -> Self:
        """Wrap a planned geometry as an O(1) shared-buffer view."""
        var meta = ArrayMeta.from_shape_strides(
            plan.shape, plan.strides, self.dtype()
        )
        return self._new_view_meta(meta^, plan.offset, writeable)

    def get_view(self, specs: List[IndexSpec]) raises -> Self:
        """Return an indexing result for a descriptor list.

        Descriptor lists containing an advanced (array) element return a fresh
        owning result via :meth:`get_item_adv`; basic-only lists return an
        O(1) shared-buffer view with zero heap allocations when the result rank
        fits inline (``<= SBO_NDIM``) and no ellipsis expansion is needed.
        """
        var n_specs = len(specs)
        var has_ellipsis = False
        var consumed = 0
        var index_count = 0
        var newaxis_count = 0
        for i in range(n_specs):
            var kind = specs[i].kind
            if kind == KIND_ARRAY:
                return self.get_item_adv(specs)
            elif kind == KIND_ELLIPSIS:
                has_ellipsis = True
            elif kind == KIND_INDEX:
                consumed += 1
                index_count += 1
            elif kind == KIND_SLICE:
                consumed += 1
            elif kind == KIND_NEWAXIS:
                newaxis_count += 1

        var ndim = self._meta.ndim
        var result_ndim = ndim - index_count + newaxis_count
        if not has_ellipsis and consumed <= ndim and result_ndim <= SBO_NDIM:
            var meta = ArrayMeta(result_ndim, self.dtype())
            var offset = self._offset
            var axis = 0
            var out_axis = 0
            for i in range(n_specs):
                ref spec = specs[i]
                if spec.kind == KIND_INDEX:
                    var dim = self._meta.shape_at(axis)
                    var index = spec.index
                    var normalized = index + dim if index < 0 else index
                    if normalized < 0 or normalized >= dim:
                        raise Error(
                            String(
                                "IndexError: index ",
                                index,
                                " is out of bounds for axis ",
                                axis,
                                " with size ",
                                dim,
                            )
                        )
                    offset += normalized * self._meta.stride_at(axis)
                    axis += 1
                elif spec.kind == KIND_NEWAXIS:
                    meta.set_shape_at(out_axis, 1)
                    meta.set_stride_at(out_axis, 0)
                    out_axis += 1
                else:
                    var dim = self._meta.shape_at(axis)
                    var raw_step = spec.step.value() if spec.step else 1
                    if raw_step == 0:
                        raise Error("ValueError: slice step cannot be zero")
                    var span = Slice(spec.start, spec.stop, spec.step)
                    var normalized = span.indices(dim)
                    var start = normalized[0]
                    var stop = normalized[1]
                    var step = normalized[2]
                    var length = _slice_length(start, stop, step)
                    var src_stride = self._meta.stride_at(axis)
                    if length <= 0:
                        meta.set_shape_at(out_axis, 0)
                        meta.set_stride_at(out_axis, src_stride)
                    else:
                        offset += start * src_stride
                        meta.set_shape_at(out_axis, length)
                        meta.set_stride_at(out_axis, src_stride * step)
                    axis += 1
                    out_axis += 1
            while axis < ndim:
                meta.set_shape_at(out_axis, self._meta.shape_at(axis))
                meta.set_stride_at(out_axis, self._meta.stride_at(axis))
                axis += 1
                out_axis += 1
            return self._new_view_meta(meta^, offset, self.flags_writeable())

        var shape = List[Int]()
        var strides = List[Int]()
        for axis in range(ndim):
            shape.append(self.shape(axis))
            strides.append(self.stride(axis))
        var plan = plan_basic_index(ndim, shape, strides, self._offset, specs)
        return self._new_view(plan, self.flags_writeable())

    def _fill_view_with(self, view: Self, value: ScalarValue) raises:
        """Fill ``view`` with one ``PyArray_Pack``-coerced scalar."""
        var dtype = view.dtype()
        var converted = convert_fill(value, dtype)
        var ptr = view._buffer[].ptr
        var iterator = FlatIterator(view)
        while True:
            try:
                var offset = iterator.__next__()
                store_scalar_value(ptr, offset, dtype, converted)
            except StopIteration:
                break
        keep_alive(view)

    def _assign_array(self, dst: Self, src: Self) raises:
        """Broadcast-assign ``src`` into ``dst`` with unsafe casts.

        NumPy's ``PyArray_CopyInto`` semantics: broadcast the source to the
        destination shape, then cast every element with ``casting='unsafe'``.
        When both arrays share one ``Buffer`` the source is materialized first,
        so overlapping slices behave like NumPy's temporary-buffer path.
        """
        if src.ndim() > dst.ndim():
            raise Error(
                String(
                    "ValueError: could not broadcast input array from shape ",
                    _array_shape_text(src),
                    " into shape ",
                    _array_shape_text(dst),
                )
            )
        var shift = dst.ndim() - src.ndim()
        for axis in range(src.ndim()):
            var src_dim = src.shape(axis)
            var dst_dim = dst.shape(shift + axis)
            if src_dim != 1 and src_dim != dst_dim:
                raise Error(
                    String(
                        (
                            "ValueError: could not broadcast input array from"
                            " shape "
                        ),
                        _array_shape_text(src),
                        " into shape ",
                        _array_shape_text(dst),
                    )
                )

        if buffers_overlap(dst, src):
            var temporary = src.copy()
            self._assign_array(dst, temporary)
            return

        var total = dst.size()
        if total == 0:
            return

        var dst_ptr = dst._buffer[].ptr
        var src_ptr = src._buffer[].ptr
        var dst_dtype = dst.dtype()
        var src_dtype = src.dtype()
        var index = List[Int](length=dst.ndim(), fill=0)

        for _ in range(total):
            var dst_offset = dst.offset()
            var src_offset = src.offset()
            for axis in range(dst.ndim()):
                var coordinate = index[axis]
                dst_offset += coordinate * dst.stride(axis)
                var src_axis = axis - shift
                if src_axis >= 0:
                    if src.shape(src_axis) == 1:
                        coordinate = 0
                    src_offset += coordinate * src.stride(src_axis)

            store_scalar_value(
                dst_ptr,
                dst_offset,
                dst_dtype,
                load_scalar_value(src_ptr, src_offset, src_dtype),
            )

            var axis = dst.ndim() - 1
            while axis >= 0:
                index[axis] += 1
                if index[axis] < dst.shape(axis):
                    break
                index[axis] = 0
                axis -= 1
        keep_alive(dst)
        keep_alive(src)

    def set_view(self, specs: List[IndexSpec], value: ScalarValue) raises:
        """Assign a scalar through an index list (Python scalar rules)."""
        self._require_writeable()
        for i in range(len(specs)):
            if specs[i].kind == KIND_ARRAY:
                self.set_item_adv(specs, value)
                return
        var view = self.get_view(specs)
        self._fill_view_with(view, value)

    def set_view(self, specs: List[IndexSpec], value: Self) raises:
        """Assign an array through a basic-index view (NumPy broadcast rules).
        """
        self._require_writeable()
        for i in range(len(specs)):
            if specs[i].kind == KIND_ARRAY:
                self.set_item_adv(specs, value)
                return
        var view = self.get_view(specs)
        if (value._flags & SCALAR_TEMP) != 0:
            var raw = load_scalar_value(
                value._buffer[].ptr, value._offset, value.dtype()
            )
            self._fill_view_with(view, python_from_raw(raw))
        else:
            self._assign_array(view, value)

    # -- Step 13: advanced indexing (integer arrays and boolean masks) -----

    def get_item_adv(self, specs: List[IndexSpec]) raises -> Self:
        """Evaluate an advanced index list and return a fresh result.

        Integer arrays are broadcast together, boolean masks are expanded to
        per-axis ``nonzero`` coordinates, and mixed basic/advanced placement
        follows NumPy 2.5.5 exactly.  The result always owns a new buffer;
        when NumPy returns a transposed view of its intermediate copy (for
        adjacent advanced indices that are not leading), the returned array is
        a view of that fresh intermediate with ``OWNDATA=False`` and the
        oracle's exact strides.

        A descriptor list without any :comptime:`KIND_ARRAY` element falls
        back to the Step 05 zero-copy basic view path.
        """
        var has_array = False
        for i in range(len(specs)):
            if specs[i].kind == KIND_ARRAY:
                has_array = True
        if not has_array:
            return self.get_view(specs)

        var plan = self._plan_advanced(specs)
        var intermediate = self._allocate_advanced_result(plan)
        self._gather_advanced(plan, intermediate)
        if len(plan.permutation) == 0:
            return intermediate^

        var view_plan = IndexPlan(0)
        view_plan.shape = plan.shape.copy()
        for i in range(len(plan.permutation)):
            view_plan.strides.append(intermediate.stride(plan.permutation[i]))
        return intermediate._new_view(view_plan, True)

    def set_item_adv(self, specs: List[IndexSpec], value: ScalarValue) raises:
        """Scatter one Python-style scalar through an advanced index."""
        self._require_writeable()
        var plan = self._plan_advanced(specs)
        self._scatter_advanced_scalar(plan, value)

    def set_item_adv(self, specs: List[IndexSpec], value: Self) raises:
        """Scatter an array or implicit scalar through an advanced index.

        The right-hand side is broadcast to the indexing result.  Arrays that
        share this array's buffer are materialized first, so
        ``a[idx] = a[view]`` reads every source element before any write.
        Duplicate indices resolve with the last write in the result's C-order
        iteration winning, matching NumPy 2.5.5's unbuffered scatter.
        """
        self._require_writeable()
        var plan = self._plan_advanced(specs)
        if (value._flags & SCALAR_TEMP) != 0:
            var raw = load_scalar_value(
                value._buffer[].ptr, value._offset, value.dtype()
            )
            self._scatter_advanced_scalar(plan, python_from_raw(raw))
        else:
            self._scatter_advanced_array(plan, value)

    def _plan_advanced(self, specs: List[IndexSpec]) raises -> _AdvPlan:
        """Resolve advanced descriptors into a placement/gather plan."""
        # NumPy processes the index tuple left to right: dtype conversion and
        # the single-ellipsis check happen as each element is visited, before
        # the too-many-indices check at the end.
        var consumed = 0
        var has_ellipsis = False
        for i in range(len(specs)):
            var spec = specs[i]
            if spec.kind == KIND_INDEX or spec.kind == KIND_SLICE:
                consumed += 1
            elif spec.kind == KIND_ELLIPSIS:
                if has_ellipsis:
                    raise Error(
                        "IndexError: an index can only have a single ellipsis"
                        " ('...')"
                    )
                has_ellipsis = True
            elif spec.kind == KIND_ARRAY:
                if not spec.array:
                    raise Error("IndexError: invalid advanced index descriptor")
                var array = _array_from_index_ref(spec.array.value())
                var code = array.dtype().code
                if not (is_boolean(code) or is_integer(code)):
                    raise Error(
                        "IndexError: arrays used as indices must be of integer"
                        " (or boolean) type"
                    )
                if is_boolean(code):
                    consumed += array.ndim()
                else:
                    consumed += 1

        if consumed > self.ndim():
            raise Error(
                String(
                    "IndexError: too many indices for array: array is ",
                    self.ndim(),
                    "-dimensional, but ",
                    consumed,
                    " were indexed",
                )
            )

        # Expand the ellipsis (or append one) into full slices.
        var expanded = List[IndexSpec]()
        var missing = self.ndim() - consumed
        for i in range(len(specs)):
            var spec = specs[i]
            if spec.kind == KIND_ELLIPSIS:
                for _ in range(missing):
                    expanded.append(IndexSpec.full_slice())
            else:
                expanded.append(spec)
        if not has_ellipsis:
            for _ in range(missing):
                expanded.append(IndexSpec.full_slice())

        var plan = _AdvPlan()
        plan.fixed_offset = self._offset
        var axis = 0
        var advanced_positions = List[Int]()

        for pos in range(len(expanded)):
            var spec = expanded[pos]
            if spec.kind == KIND_INDEX:
                var dim = self.shape(axis)
                var index = spec.index
                var normalized = index + dim if index < 0 else index
                if normalized < 0 or normalized >= dim:
                    raise Error(
                        String(
                            "IndexError: index ",
                            index,
                            " is out of bounds for axis ",
                            axis,
                            " with size ",
                            dim,
                        )
                    )
                plan.fixed_offset += normalized * self.stride(axis)
                # NumPy treats scalar integers as advanced indices for
                # placement purposes: they do not add a broadcast dimension,
                # but they do anchor/separate advanced blocks.
                advanced_positions.append(pos)
                axis += 1
            elif spec.kind == KIND_SLICE:
                var dim = self.shape(axis)
                var raw_step = spec.step.value() if spec.step else 1
                if raw_step == 0:
                    raise Error("ValueError: slice step cannot be zero")
                var span = Slice(spec.start, spec.stop, spec.step)
                var normalized = span.indices(dim)
                var start = normalized[0]
                var stop = normalized[1]
                var step = normalized[2]
                var length = _slice_length(start, stop, step)
                plan.basic_shape.append(0 if length < 0 else length)
                if length <= 0:
                    plan.basic_src_strides.append(self.stride(axis))
                else:
                    plan.fixed_offset += start * self.stride(axis)
                    plan.basic_src_strides.append(self.stride(axis) * step)
                axis += 1
            elif spec.kind == KIND_NEWAXIS:
                plan.basic_shape.append(1)
                plan.basic_src_strides.append(0)
            elif spec.kind == KIND_ARRAY:
                if not spec.array:
                    raise Error("IndexError: invalid advanced index descriptor")
                var array = _array_from_index_ref(spec.array.value())
                var code = array.dtype().code
                if is_boolean(code):
                    if array.ndim() == 0:
                        var truth = load_scalar[DType.bool](
                            array._buffer[].ptr, array._offset
                        )
                        var extent = 1 if truth.cast[DType.uint8]() != 0 else 0
                        var shape = List[Int]()
                        shape.append(extent)
                        plan.components.append(
                            _AdvComponent(array, shape, -1, 0, 0)
                        )
                        advanced_positions.append(pos)
                    else:
                        for k in range(array.ndim()):
                            var dim = self.shape(axis + k)
                            # NumPy skips the shape check for a zero-length
                            # mask axis (prepare_index only tests value > 0).
                            if array.shape(k) != 0 and dim != array.shape(k):
                                raise Error(
                                    String(
                                        (
                                            "IndexError: boolean index did not"
                                            " match indexed array along axis "
                                        ),
                                        axis + k,
                                        "; size of axis is ",
                                        dim,
                                        (
                                            " but size of corresponding boolean"
                                            " axis is "
                                        ),
                                        array.shape(k),
                                    )
                                )
                        var coords = nonzero(array)
                        for k in range(array.ndim()):
                            var shape = List[Int]()
                            shape.append(coords[k].shape(0))
                            plan.components.append(
                                _AdvComponent(
                                    coords[k],
                                    shape,
                                    axis + k,
                                    self.stride(axis + k),
                                    self.shape(axis + k),
                                )
                            )
                        advanced_positions.append(pos)
                        axis += array.ndim()
                else:
                    var values = _canonical_index_array(array)
                    if array.ndim() == 0:
                        var dim = self.shape(axis)
                        var raw = Int(values.item_as[DType.int64]())
                        var value = raw + dim if raw < 0 else raw
                        if value < 0 or value >= dim:
                            raise Error(
                                String(
                                    "IndexError: index ",
                                    raw,
                                    " is out of bounds for axis ",
                                    axis,
                                    " with size ",
                                    dim,
                                )
                            )
                        plan.fixed_offset += value * self.stride(axis)
                        advanced_positions.append(pos)
                        axis += 1
                    else:
                        _normalize_int64_array(values, axis, self.shape(axis))
                        var shape = List[Int]()
                        for k in range(values.ndim()):
                            shape.append(values.shape(k))
                        plan.components.append(
                            _AdvComponent(
                                values,
                                shape,
                                axis,
                                self.stride(axis),
                                self.shape(axis),
                            )
                        )
                        advanced_positions.append(pos)
                        axis += 1
            # KIND_ELLIPSIS has already been expanded away.

        # Broadcast every advanced component together.
        var shape_list = List[List[Int]]()
        for i in range(len(plan.components)):
            shape_list.append(plan.components[i].shape.copy())
        var bcast = List[Int]()
        for i in range(len(shape_list)):
            var merged = try_broadcast_shapes(bcast, shape_list[i])
            if not merged:
                raise Error(
                    String(
                        (
                            "IndexError: shape mismatch: indexing arrays could"
                            " not be broadcast together with shapes "
                        ),
                        _advanced_shapes_text(shape_list),
                        " ",
                    )
                )
            bcast = merged.value().copy()
        plan.bcast_shape = bcast.copy()

        for i in range(len(plan.components)):
            var element_strides = _element_c_strides(plan.components[i].shape)
            plan.components[i].eff_strides = effective_strides(
                plan.components[i].shape, element_strides, bcast
            ).copy()

        # NumPy places the broadcast block in place only when the advanced
        # indices are adjacent; otherwise the block moves to the front.
        var adjacent = True
        for i in range(1, len(advanced_positions)):
            for pos in range(
                advanced_positions[i - 1] + 1, advanced_positions[i]
            ):
                var kind = expanded[pos].kind
                if kind == KIND_SLICE or kind == KIND_NEWAXIS:
                    adjacent = False

        var nbefore = 0
        if len(advanced_positions) > 0:
            for pos in range(advanced_positions[0]):
                var kind = expanded[pos].kind
                if kind == KIND_SLICE or kind == KIND_NEWAXIS:
                    nbefore += 1

        var nb = len(bcast)
        for i in range(nb):
            plan.intermediate_shape.append(bcast[i])
        for i in range(len(plan.basic_shape)):
            plan.intermediate_shape.append(plan.basic_shape[i])

        # A broadcast block with no dimensions is not a view in NumPy: the
        # intermediate is returned as-is even when basic axes precede the
        # advanced block (e.g. ``a[:, np.array(1)]`` owns its data).
        if adjacent and nbefore > 0 and nb > 0:
            for i in range(nbefore):
                plan.shape.append(plan.basic_shape[i])
            for i in range(nb):
                plan.shape.append(bcast[i])
            for i in range(nbefore, len(plan.basic_shape)):
                plan.shape.append(plan.basic_shape[i])
            for i in range(nb, nb + nbefore):
                plan.permutation.append(i)
            for i in range(nb):
                plan.permutation.append(i)
            for i in range(nb + nbefore, nb + len(plan.basic_shape)):
                plan.permutation.append(i)
        else:
            for i in range(nb):
                plan.shape.append(bcast[i])
            for i in range(len(plan.basic_shape)):
                plan.shape.append(plan.basic_shape[i])

        plan.nbefore = nbefore
        plan.is_adjacent = adjacent

        if len(plan.shape) > MAXDIMS:
            raise Error(
                String(
                    "IndexError: number of dimensions must be within [0, ",
                    MAXDIMS,
                    "], indexing result would have ",
                    len(plan.shape),
                )
            )
        return plan^

    def _allocate_advanced_result(self, ref plan: _AdvPlan) raises -> Self:
        """Allocate the intermediate copy (advanced block first)."""
        var shape = plan.intermediate_shape.copy()
        var strides = _advanced_intermediate_strides(
            plan.bcast_shape,
            plan.basic_shape,
            plan.basic_src_strides,
            self.itemsize(),
        )
        var nbytes = shape_size(shape) * self.itemsize()
        var buffer = Buffer(unsafe_nbytes=nbytes)
        var meta = ArrayMeta.from_shape_strides(shape, strides, self.dtype())
        var flags = WRITEABLE | OWNDATA
        var alignment = Int(self.dtype().alignment)
        var aligned = True
        if alignment > 1:
            for axis in range(len(strides)):
                if strides[axis] % alignment != 0:
                    aligned = False
        if aligned:
            flags = flags | ALIGNED
        var result = Self(
            buffer=ArcPointer(buffer^),
            meta=meta^,
            offset=0,
            flags=flags,
        )
        result.validate_invariants()
        return result^

    def _gather_advanced(self, ref plan: _AdvPlan, mut dst: Self) raises:
        """Gather selected elements into the C-ordered intermediate."""
        var total = dst.size()
        if total == 0:
            return

        # Keep tracked owners alive across the raw-pointer loop.
        var keep_src = self
        var src_ptr = keep_src._buffer[].ptr
        var dst_ptr = dst._buffer[].ptr
        var itemsize = self.itemsize()
        var nb = len(plan.bcast_shape)
        var nbasic = len(plan.basic_shape)
        var bcast_index = List[Int](length=nb, fill=0)
        var basic_index = List[Int](length=nbasic, fill=0)
        var dst_bcast_strides = List[Int](length=nb, fill=0)
        for c in range(nb):
            dst_bcast_strides[c] = dst.stride(c)
        var dst_basic_strides = List[Int](length=nbasic, fill=0)
        for a in range(nbasic):
            dst_basic_strides[a] = dst.stride(nb + a)

        for _ in range(total):
            var src_off = plan.fixed_offset
            var dst_off = 0
            for c in range(nb):
                dst_off += bcast_index[c] * dst_bcast_strides[c]
            for k in range(len(plan.components)):
                ref comp = plan.components[k]
                if comp.source_axis >= 0:
                    var element_index = 0
                    for c in range(nb):
                        element_index += bcast_index[c] * comp.eff_strides[c]
                    var value = Int(
                        load_scalar[DType.int64](
                            comp.values._buffer[].ptr,
                            comp.values._offset + element_index * 8,
                        )
                    )
                    src_off += value * comp.source_stride
            for a in range(nbasic):
                var coord = basic_index[a]
                src_off += coord * plan.basic_src_strides[a]
                dst_off += coord * dst_basic_strides[a]

            for b in range(itemsize):
                dst_ptr.unsafe_store(
                    dst_off + b, src_ptr.unsafe_load(src_off + b)
                )

            var axis = nbasic - 1
            var carry = True
            while axis >= 0:
                basic_index[axis] += 1
                if basic_index[axis] < plan.basic_shape[axis]:
                    carry = False
                    break
                basic_index[axis] = 0
                axis -= 1
            if carry:
                axis = nb - 1
                while axis >= 0:
                    bcast_index[axis] += 1
                    if bcast_index[axis] < plan.bcast_shape[axis]:
                        break
                    bcast_index[axis] = 0
                    axis -= 1

        keep_alive(keep_src)
        keep_alive(dst)

    def _scatter_advanced_scalar(
        self, ref plan: _AdvPlan, value: ScalarValue
    ) raises:
        """Write one converted scalar through the advanced selection."""
        var total = shape_size(plan.shape)
        if total == 0:
            return
        var converted = convert_fill(value, self.dtype())
        var keep_self = self
        var ptr = keep_self._buffer[].ptr
        var dtype = self.dtype()
        var final_index = List[Int](length=len(plan.shape), fill=0)
        var nb = len(plan.bcast_shape)
        var bcast_index = List[Int](length=nb, fill=0)

        for _ in range(total):
            var src_off = plan.fixed_offset
            for i in range(len(plan.shape)):
                var ia = plan.permutation[i] if len(plan.permutation) > 0 else i
                var coord = final_index[i]
                if ia < nb:
                    bcast_index[ia] = coord
                else:
                    src_off += coord * plan.basic_src_strides[ia - nb]
            for k in range(len(plan.components)):
                ref comp = plan.components[k]
                if comp.source_axis >= 0:
                    var element_index = 0
                    for c in range(nb):
                        element_index += bcast_index[c] * comp.eff_strides[c]
                    var value_i = Int(
                        load_scalar[DType.int64](
                            comp.values._buffer[].ptr,
                            comp.values._offset + element_index * 8,
                        )
                    )
                    src_off += value_i * comp.source_stride
            store_scalar_value(ptr, src_off, dtype, converted)

            var axis = len(plan.shape) - 1
            while axis >= 0:
                final_index[axis] += 1
                if final_index[axis] < plan.shape[axis]:
                    break
                final_index[axis] = 0
                axis -= 1

        keep_alive(keep_self)

    def _scatter_advanced_array(self, ref plan: _AdvPlan, value: Self) raises:
        """Broadcast an array right-hand side and scatter it."""
        var rhs = value
        if buffers_overlap(self, rhs):
            rhs = value.copy()

        var shift = len(plan.shape) - rhs.ndim()
        if shift < 0:
            for axis in range(-shift):
                if rhs.shape(axis) != 1:
                    _raise_advanced_assign_shape(rhs, plan.shape)
        for i in range(len(plan.shape)):
            var rhs_axis = i - shift
            if rhs_axis >= 0:
                var dim = rhs.shape(rhs_axis)
                if dim != 1 and dim != plan.shape[i]:
                    _raise_advanced_assign_shape(rhs, plan.shape)

        var total = shape_size(plan.shape)
        if total == 0:
            return

        var keep_self = self
        var dst_ptr = keep_self._buffer[].ptr
        var dst_dtype = self.dtype()
        var rhs_ptr = rhs._buffer[].ptr
        var rhs_dtype = rhs.dtype()
        var final_index = List[Int](length=len(plan.shape), fill=0)
        var nb = len(plan.bcast_shape)
        var bcast_index = List[Int](length=nb, fill=0)

        for _ in range(total):
            var src_off = plan.fixed_offset
            for i in range(len(plan.shape)):
                var ia = plan.permutation[i] if len(plan.permutation) > 0 else i
                var coord = final_index[i]
                if ia < nb:
                    bcast_index[ia] = coord
                else:
                    src_off += coord * plan.basic_src_strides[ia - nb]
            for k in range(len(plan.components)):
                ref comp = plan.components[k]
                if comp.source_axis >= 0:
                    var element_index = 0
                    for c in range(nb):
                        element_index += bcast_index[c] * comp.eff_strides[c]
                    var value_i = Int(
                        load_scalar[DType.int64](
                            comp.values._buffer[].ptr,
                            comp.values._offset + element_index * 8,
                        )
                    )
                    src_off += value_i * comp.source_stride

            var rhs_off = rhs._offset
            for i in range(len(plan.shape)):
                var rhs_axis = i - shift
                if rhs_axis >= 0:
                    var coord = final_index[i]
                    if rhs.shape(rhs_axis) == 1:
                        coord = 0
                    rhs_off += coord * rhs.stride(rhs_axis)

            store_scalar_value(
                dst_ptr,
                src_off,
                dst_dtype,
                load_scalar_value(rhs_ptr, rhs_off, rhs_dtype),
            )

            var axis = len(plan.shape) - 1
            while axis >= 0:
                final_index[axis] += 1
                if final_index[axis] < plan.shape[axis]:
                    break
                final_index[axis] = 0
                axis -= 1

        keep_alive(keep_self)
        keep_alive(rhs)

    # -- native subscripting (variadic parameter packs) -------------------

    def __getitem__[*Ts: Copyable](self, *indices: *Ts) raises -> Self:
        """Native ``a[...]`` indexing.

        Basic descriptors return a zero-copy view; any :class:`NDArray` index
        element routes to :meth:`get_item_adv` and returns an owning result.
        Accepts integers, Python slice literals, ``None``, ``...``, integer
        arrays, boolean masks and the exported :class:`IndexSpec` descriptors.
        """
        var specs = List[IndexSpec]()
        comptime for i in range(indices.__len__()):
            specs.append(_spec_from(indices[i]))
        return self.get_view(specs)

    def __setitem__[*Ts: Copyable](mut self, *indices: *Ts, value: Self) raises:
        """Native ``a[...] = value`` assignment (basic or advanced index)."""
        var specs = List[IndexSpec]()
        comptime for i in range(indices.__len__()):
            specs.append(_spec_from(indices[i]))
        self.set_view(specs, value)

    # -- axis manipulation ------------------------------------------------

    def transpose(self) raises -> Self:
        """Reverse all axes (NumPy ``a.transpose()`` / ``a.T``)."""
        # Reversal needs no axis validation: build the inline SBO ArrayMeta
        # directly (0 heap allocations for ndim <= 6).
        var ndim = self._meta.ndim
        var meta = ArrayMeta(ndim, self.dtype())
        for i in range(ndim):
            var src_axis = ndim - 1 - i
            meta.set_shape_at(i, self._meta.shape_at(src_axis))
            meta.set_stride_at(i, self._meta.stride_at(src_axis))
        return self._new_view_meta(meta^, self._offset, self.flags_writeable())

    def transpose(self, axes: List[Int]) raises -> Self:
        """Permute axes (NumPy ``a.transpose(axes)``)."""
        var ndim = self.ndim()
        if len(axes) != ndim:
            raise Error("ValueError: axes don't match array")

        var normalized = List[Int](length=ndim, fill=0)
        var seen = List[Bool](length=ndim, fill=False)
        for i in range(ndim):
            var axis = normalize_axis(axes[i], ndim)
            if seen[axis]:
                raise Error("ValueError: repeated axis in transpose")
            seen[axis] = True
            normalized[i] = axis

        var meta = ArrayMeta(ndim, self.dtype())
        for i in range(ndim):
            var src_axis = normalized[i]
            meta.set_shape_at(i, self._meta.shape_at(src_axis))
            meta.set_stride_at(i, self._meta.stride_at(src_axis))
        return self._new_view_meta(meta^, self._offset, self.flags_writeable())

    def __getattr__(self, name: String) raises -> Self:
        """Expose ``a.T`` (Mojo 1.2 has no ``@property`` decorator)."""
        if name == "T":
            return self.transpose()
        raise Error(
            String(
                "AttributeError: 'NDArray' object has no attribute '",
                name,
                "'",
            )
        )

    def swapaxes(self, axis1: Int, axis2: Int) raises -> Self:
        """Swap two axes (NumPy ``a.swapaxes(axis1, axis2)``)."""
        var ndim = self.ndim()
        var first = normalize_swap_axis(axis1, ndim, "axis1")
        var second = normalize_swap_axis(axis2, ndim, "axis2")
        var axes = List[Int]()
        for axis in range(ndim):
            axes.append(axis)
        axes[first] = second
        axes[second] = first
        return self.transpose(axes)

    def expand_dims(self, axis: Int) raises -> Self:
        """Insert one extent-1 axis (NumPy ``np.expand_dims``)."""
        var axes = List[Int]()
        axes.append(axis)
        return self._expand_dims(axes)

    def expand_dims(self, axis: List[Int]) raises -> Self:
        """Insert several extent-1 axes (NumPy ``np.expand_dims``)."""
        return self._expand_dims(axis)

    def _expand_dims(self, axes: List[Int]) raises -> Self:
        """Shared ``expand_dims`` implementation (``axes`` may be empty)."""
        var ndim = self.ndim()
        var target_ndim = ndim + len(axes)

        var normalized = List[Int]()
        for i in range(len(axes)):
            var axis = axes[i]
            var value = axis + target_ndim if axis < 0 else axis
            if value < 0 or value >= target_ndim:
                raise Error(
                    String(
                        "AxisError: axis ",
                        axis,
                        " is out of bounds for array of dimension ",
                        target_ndim,
                    )
                )
            normalized.append(value)

        for i in range(len(normalized)):
            for j in range(i):
                if normalized[i] == normalized[j]:
                    raise Error("ValueError: repeated axis")

        # Empty axis list: reshape to the same shape is a plain view.
        if len(axes) == 0:
            var same = IndexPlan(self._offset)
            for axis in range(ndim):
                same.shape.append(self.shape(axis))
                same.strides.append(self.stride(axis))
            return self._new_view(same, self.flags_writeable())

        # Insertion sort (tiny rank; keeps determinism).
        for i in range(1, len(normalized)):
            var value = normalized[i]
            var j = i - 1
            while j >= 0 and normalized[j] > value:
                normalized[j + 1] = normalized[j]
                j -= 1
            normalized[j + 1] = value

        var old_shape = List[Int]()
        var old_strides = List[Int]()
        for axis in range(ndim):
            old_shape.append(self.shape(axis))
            old_strides.append(self.stride(axis))

        var new_shape = List[Int]()
        var insert = 0
        var old_axis = 0
        for position in range(target_ndim):
            if insert < len(normalized) and normalized[insert] == position:
                new_shape.append(1)
                insert += 1
            else:
                new_shape.append(old_shape[old_axis])
                old_axis += 1

        var new_strides: List[Int]
        if self.flags_c():
            new_strides = _contiguous_view_strides(
                new_shape, self.dtype(), ORDER_C
            )
        else:
            var attempt = _attempt_nocopy_reshape(
                old_shape, old_strides, new_shape, self.itemsize()
            )
            if attempt[0]:
                new_strides = attempt[1].copy()
            else:
                # NumPy falls back to a C-order copy; the returned view then
                # shares that fresh buffer (still OWNDATA=False).
                var copied = self.deep_copy(ORDER_C)
                return copied._expand_dims(axes)

        var plan = IndexPlan(self._offset)
        plan.shape = new_shape^
        plan.strides = new_strides^
        return self._new_view(plan, self.flags_writeable())

    def squeeze(self) raises -> Self:
        """Remove every extent-1 axis (NumPy ``a.squeeze()``)."""
        var axes = List[Int]()
        for axis in range(self.ndim()):
            if self.shape(axis) == 1:
                axes.append(axis)
        if len(axes) == 0:
            return _flags_preserving_copy(self)
        return self._squeeze_axes(axes)

    def squeeze(self, axis: Int) raises -> Self:
        """Remove one selected extent-1 axis (NumPy ``a.squeeze(axis)``).

        NumPy's scalar method special-cases 0-D arrays: ``axis=0`` (and its
        negative alias ``-1``) is accepted as a no-op, while the tuple/list
        form ``squeeze(axis=(0,))`` raises ``AxisError``.
        """
        if self.ndim() == 0:
            if axis == 0 or axis == -1:
                return _flags_preserving_copy(self)
            raise Error(
                String(
                    "AxisError: axis ",
                    axis,
                    " is out of bounds for array of dimension 0",
                )
            )
        var normalized = normalize_axis(axis, self.ndim())
        if self.shape(normalized) != 1:
            raise Error(
                "ValueError: cannot select an axis to squeeze out which has"
                " size not equal to one"
            )
        var axes = List[Int]()
        axes.append(normalized)
        return self._squeeze_axes(axes)

    def squeeze(self, axis: List[Int]) raises -> Self:
        """Remove selected extent-1 axes (NumPy ``a.squeeze(axis)``)."""
        var ndim = self.ndim()
        var normalized = List[Int]()
        for i in range(len(axis)):
            var value = normalize_axis(axis[i], ndim)
            for j in range(len(normalized)):
                if normalized[j] == value:
                    raise Error("ValueError: duplicate value in 'axis'")
            normalized.append(value)

        for i in range(len(normalized)):
            if self.shape(normalized[i]) != 1:
                raise Error(
                    "ValueError: cannot select an axis to squeeze out which"
                    " has size not equal to one"
                )

        if len(normalized) == 0:
            return _flags_preserving_copy(self)
        return self._squeeze_axes(normalized)

    # -- Step 10: shape operations ----------------------------------------

    def reshape(self, newshape: List[Int], order: String = "C") raises -> Self:
        """Return this array with a new shape (NumPy ``ndarray.reshape``)."""
        return _shape_reshape(self, newshape, order)

    def ravel(self, order: String = "C") raises -> Self:
        """Return a 1-D view/copy (NumPy ``ndarray.ravel``)."""
        return _shape_ravel(self, order)

    def flatten(self, order: String = "C") raises -> Self:
        """Return a fresh 1-D copy (NumPy ``ndarray.flatten``)."""
        return _shape_flatten(self, order)

    def broadcast_to(self, shape: List[Int]) raises -> Self:
        """Return a read-only broadcast view (NumPy ``broadcast_to``)."""
        return _shape_broadcast_to(self, shape)

    def diagonal(
        self, offset: Int = 0, axis1: Int = 0, axis2: Int = 1
    ) raises -> Self:
        """Return a read-only diagonal view (NumPy ``ndarray.diagonal``)."""
        return _shape_diagonal(self, offset, axis1, axis2)

    def repeat(self, repeats: Int, axis: Optional[Int] = None) raises -> Self:
        """Repeat elements a scalar number of times (``ndarray.repeat``)."""
        return _shape_repeat(self, repeats, axis)

    def repeat(
        self, repeats: List[Int], axis: Optional[Int] = None
    ) raises -> Self:
        """Repeat elements with per-element counts (``ndarray.repeat``)."""
        return _shape_repeat(self, repeats, axis)

    def _squeeze_axes(self, axes: List[Int]) raises -> Self:
        """Build a view that removes the (validated, unit-extent) axes."""
        var ndim = self.ndim()
        var plan = IndexPlan(self._offset)
        for axis in range(ndim):
            var remove = False
            for i in range(len(axes)):
                if axes[i] == axis:
                    remove = True
            if not remove:
                plan.shape.append(self.shape(axis))
                plan.strides.append(self.stride(axis))
        return self._new_view(plan, self.flags_writeable())

    # -- Step 04: fill / iteration / tolist ------------------------------

    def _fill_with(mut self, value: ScalarValue) raises:
        """Shared ``fill`` path: read-only, then one checked conversion."""
        self._require_writeable()
        var dtype = self.dtype()
        var converted = convert_fill(value, dtype)
        var ptr = self._buffer[].ptr
        var iterator = FlatIterator(self)
        while True:
            try:
                var offset = iterator.__next__()
                store_scalar_value(ptr, offset, dtype, converted)
            except StopIteration:
                break
        keep_alive(self)

    def fill(mut self, value: Bool) raises:
        """Fill every element with ``value`` (NumPy ``ndarray.fill``)."""
        self._fill_with(ScalarValue.from_bool(value))

    def fill(mut self, value: Int) raises:
        self._fill_with(ScalarValue.from_int(value))

    def fill(mut self, value: UInt64) raises:
        self._fill_with(ScalarValue.from_uint(value))

    def fill(mut self, value: Float64) raises:
        self._fill_with(ScalarValue.from_float(value))

    def fill(mut self, value: ComplexSIMD[DType.float64, 1]) raises:
        self._fill_with(ScalarValue.from_complex(value))

    def fill(mut self, value: ScalarValue) raises:
        self._fill_with(value)

    def flat_iter(self) -> FlatIterator:
        """Return an O(ndim)-memory C-order iterator over byte offsets."""
        return FlatIterator(self)

    def to_flat_list(self) -> List[ScalarValue]:
        """Python-style values in logical C order (``ravel().tolist()``)."""
        var result = List[ScalarValue]()
        var dtype = self.dtype()
        var ptr = self._buffer[].ptr
        var iterator = FlatIterator(self)
        while True:
            try:
                var offset = iterator.__next__()
                result.append(
                    python_from_raw(load_scalar_value(ptr, offset, dtype))
                )
            except StopIteration:
                break
        keep_alive(self)
        return result^

    def tolist(self) -> NestedList:
        """Nested Python-style list with exact empty/0-D structure."""
        var shape = List[Int]()
        for axis in range(self.ndim()):
            shape.append(self.shape(axis))
        return NestedList(shape, self.to_flat_list())

    # -- Step 06: casting and astype -------------------------------------

    def _same_layout_as(self, other: Self) -> Bool:
        """NumPy's redundant-copy fast-path predicate (data ptr + geometry)."""
        if self.dtype() != other.dtype():
            return False
        if self.ndim() != other.ndim():
            return False
        if Int(self.data_ptr()) != Int(other.data_ptr()):
            return False
        for axis in range(self.ndim()):
            if self.shape(axis) != other.shape(axis):
                return False
            if self.stride(axis) != other.stride(axis):
                return False
        return True

    # -- reductions -------------------------------------------------------

    def sum(
        self,
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm initial: Optional[ScalarValue] = None,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Sum of all elements (NumPy ``ndarray.sum``)."""
        return _reduce_sum(self, dtype, out, keepdims, initial, where)

    def sum(
        self,
        axis: Int,
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm initial: Optional[ScalarValue] = None,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Sum along one axis."""
        return _reduce_sum(
            self, axis, dtype, out, keepdims, initial, where
        )

    def sum(
        self,
        axis: List[Int],
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm initial: Optional[ScalarValue] = None,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Sum along a tuple of axes."""
        return _reduce_sum(
            self, axis, dtype, out, keepdims, initial, where
        )

    def prod(
        self,
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm initial: Optional[ScalarValue] = None,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Product of all elements (NumPy ``ndarray.prod``)."""
        return _reduce_prod(self, dtype, out, keepdims, initial, where)

    def prod(
        self,
        axis: Int,
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm initial: Optional[ScalarValue] = None,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Product along one axis."""
        return _reduce_prod(
            self, axis, dtype, out, keepdims, initial, where
        )

    def prod(
        self,
        axis: List[Int],
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm initial: Optional[ScalarValue] = None,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Product along a tuple of axes."""
        return _reduce_prod(
            self, axis, dtype, out, keepdims, initial, where
        )

    def min(
        self,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm initial: Optional[ScalarValue] = None,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Minimum of all elements (NumPy ``ndarray.min``)."""
        return _reduce_min(self, out, keepdims, initial, where)

    def min(
        self,
        axis: Int,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm initial: Optional[ScalarValue] = None,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Minimum along one axis."""
        return _reduce_min(self, axis, out, keepdims, initial, where)

    def min(
        self,
        axis: List[Int],
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm initial: Optional[ScalarValue] = None,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Minimum along a tuple of axes."""
        return _reduce_min(self, axis, out, keepdims, initial, where)

    def max(
        self,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm initial: Optional[ScalarValue] = None,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Maximum of all elements (NumPy ``ndarray.max``)."""
        return _reduce_max(self, out, keepdims, initial, where)

    def max(
        self,
        axis: Int,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm initial: Optional[ScalarValue] = None,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Maximum along one axis."""
        return _reduce_max(self, axis, out, keepdims, initial, where)

    def max(
        self,
        axis: List[Int],
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm initial: Optional[ScalarValue] = None,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Maximum along a tuple of axes."""
        return _reduce_max(self, axis, out, keepdims, initial, where)

    def mean(
        self,
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Arithmetic mean of all elements (NumPy ``ndarray.mean``)."""
        return _reduce_mean(self, dtype, out, keepdims, where)

    def mean(
        self,
        axis: Int,
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Arithmetic mean along one axis."""
        return _reduce_mean(self, axis, dtype, out, keepdims, where)

    def mean(
        self,
        axis: List[Int],
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Arithmetic mean along a tuple of axes."""
        return _reduce_mean(self, axis, dtype, out, keepdims, where)

    def var(
        self,
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        ddof: Int = 0,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Variance of all elements (NumPy ``ndarray.var``)."""
        return _reduce_variance(self, dtype, out, ddof, keepdims, where)

    def var(
        self,
        axis: Int,
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        ddof: Int = 0,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Variance along one axis."""
        return _reduce_variance(
            self, axis, dtype, out, ddof, keepdims, where
        )

    def var(
        self,
        axis: List[Int],
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        ddof: Int = 0,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Variance along a tuple of axes."""
        return _reduce_variance(
            self, axis, dtype, out, ddof, keepdims, where
        )

    def std(
        self,
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        ddof: Int = 0,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Standard deviation of all elements (NumPy ``ndarray.std``)."""
        return _reduce_stddev(self, dtype, out, ddof, keepdims, where)

    def std(
        self,
        axis: Int,
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        ddof: Int = 0,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Standard deviation along one axis."""
        return _reduce_stddev(
            self, axis, dtype, out, ddof, keepdims, where
        )

    def std(
        self,
        axis: List[Int],
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[NDArray] = None,
        ddof: Int = 0,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Standard deviation along a tuple of axes."""
        return _reduce_stddev(
            self, axis, dtype, out, ddof, keepdims, where
        )

    def any(
        self,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Logical OR over all elements (NumPy ``ndarray.any``)."""
        return _reduce_any(self, out, keepdims, where)

    def any(
        self,
        axis: Int,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Logical OR along one axis."""
        return _reduce_any(self, axis, out, keepdims, where)

    def any(
        self,
        axis: List[Int],
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Logical OR along a tuple of axes."""
        return _reduce_any(self, axis, out, keepdims, where)

    def all(
        self,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Logical AND over all elements (NumPy ``ndarray.all``)."""
        return _reduce_all(self, out, keepdims, where)

    def all(
        self,
        axis: Int,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Logical AND along one axis."""
        return _reduce_all(self, axis, out, keepdims, where)

    def all(
        self,
        axis: List[Int],
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
        imm where: Optional[NDArray] = None,
    ) raises -> Self:
        """Logical AND along a tuple of axes."""
        return _reduce_all(self, axis, out, keepdims, where)

    def argmin(
        self,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
    ) raises -> Self:
        """Index of the minimum (NumPy ``ndarray.argmin``)."""
        return _reduce_argmin(self, out, keepdims)

    def argmin(
        self,
        axis: Int,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
    ) raises -> Self:
        """Index of the minimum along one axis."""
        return _reduce_argmin(self, axis, out, keepdims)

    def argmax(
        self,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
    ) raises -> Self:
        """Index of the maximum (NumPy ``ndarray.argmax``)."""
        return _reduce_argmax(self, out, keepdims)

    def argmax(
        self,
        axis: Int,
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
    ) raises -> Self:
        """Index of the maximum along one axis."""
        return _reduce_argmax(self, axis, out, keepdims)

    def argmin(
        self,
        axis: List[Int],
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
    ) raises -> Self:
        """Tuple axes are rejected exactly like NumPy's argmin."""
        return _reduce_argmin(self, axis, out, keepdims)

    def argmax(
        self,
        axis: List[Int],
        imm out: Optional[NDArray] = None,
        keepdims: Bool = False,
    ) raises -> Self:
        """Tuple axes are rejected exactly like NumPy's argmax."""
        return _reduce_argmax(self, axis, out, keepdims)

    def astype(
        self,
        dtype: DTypeDesc,
        order: String = "K",
        casting: String = "unsafe",
        copy: Bool = True,
    ) raises -> Self:
        """Return a copy of this array cast to ``dtype`` (NumPy ``astype``).

        ``order`` accepts ``C``/``F``/``A``/``K`` (case-insensitive);
        ``casting`` accepts NumPy's six rules, including ``same_value``.
        ``copy=False`` returns an O(1) shallow handle when the dtype is already
        identical and the requested memory order is satisfied.
        """
        var order_token = astype_order_from_name(order)
        var rule = astype_casting_from_name(casting)
        return self._astype_checked(dtype, order_token, rule, copy)

    def _astype_checked(
        self, dtype: DTypeDesc, order: UInt8, rule: CastingRule, copy: Bool
    ) raises -> Self:
        var same_dtype = self.dtype() == dtype
        if (
            not copy
            and same_dtype
            and can_share_astype(order, self.flags_c(), self.flags_f())
        ):
            return _flags_preserving_copy(self)

        var same_value = rule == SAME_VALUE
        if not same_value and not can_cast(self.dtype().code, dtype.code, rule):
            _raise_invalid_cast(self, dtype, rule, self.ndim() == 0)

        var shape = List[Int]()
        var prototype_strides = List[Int]()
        for axis in range(self.ndim()):
            shape.append(self.shape(axis))
            prototype_strides.append(self.stride(axis))

        var dst_itemsize = Int(dtype.itemsize)
        var strides = layout_strides(
            shape,
            dst_itemsize,
            order,
            prototype_strides,
            self.flags_c(),
            self.flags_f(),
        )
        var nbytes = self.size() * dst_itemsize
        var buffer = Buffer(unsafe_nbytes=nbytes)
        var meta = ArrayMeta.from_shape_strides(shape, strides, dtype)
        var result = Self(
            buffer=ArcPointer(buffer^),
            meta=meta^,
            offset=0,
            flags=WRITEABLE | OWNDATA | ALIGNED,
        )
        if result.size() == 0:
            return result^

        var src_strides = List[Int]()
        for axis in range(self.ndim()):
            src_strides.append(self.stride(axis))
        if result.flags_c() and self.flags_c():
            copy_pair_contiguous(
                self.dtype().code,
                dtype.code,
                self._buffer[].ptr,
                self._offset,
                self.itemsize(),
                result._buffer[].ptr,
                0,
                dst_itemsize,
                result.size(),
                same_value,
            )
        else:
            copy_pair(
                self.dtype().code,
                dtype.code,
                self._buffer[].ptr,
                self._offset,
                src_strides,
                result._buffer[].ptr,
                0,
                result._meta,
                same_value,
            )
        keep_alive(self)
        keep_alive(result)
        return result^

    # -- Step 14: linear algebra -----------------------------------------

    def dot(self, other: Self, imm out: Optional[Self] = None) raises -> Self:
        """Dot product (NumPy ``ndarray.dot``)."""
        return _linalg_dot(self, other, out)

    def __matmul__(self, other: Self) raises -> Self:
        """Matrix product operator ``a @ b`` (NumPy ``matmul``)."""
        return _linalg_matmul(self, other)

    def trace(
        self,
        offset: Int = 0,
        axis1: Int = 0,
        axis2: Int = 1,
        dtype: Optional[DTypeDesc] = None,
        imm out: Optional[Self] = None,
    ) raises -> Self:
        """Sum along a diagonal (NumPy ``ndarray.trace``)."""
        return _linalg_trace(self, offset, axis1, axis2, dtype, out)

    # -- Step 14: sorting -------------------------------------------------

    def sort(mut self, axis: Int = -1, kind: Optional[String] = None) raises:
        """Sort in place (NumPy ``ndarray.sort``; ``axis`` is required)."""
        _sorting_sort_inplace(self, axis, kind)

    def argsort(
        self, axis: Int = -1, kind: Optional[String] = None
    ) raises -> Self:
        """Indices that would sort this array (NumPy ``ndarray.argsort``)."""
        return _sorting_argsort(self, axis, kind)

    def partition(mut self, kth: Int, axis: Int = -1) raises:
        """Partially sort in place around ``kth`` (``ndarray.partition``)."""
        _sorting_partition_inplace(self, kth, axis)

    def partition(mut self, kth: List[Int], axis: Int = -1) raises:
        """Partially sort in place around every entry in ``kth``."""
        _sorting_partition_inplace_list(self, kth, axis)

    def argpartition(self, kth: Int, axis: Int = -1) raises -> Self:
        """Indices that partition this array (``ndarray.argpartition``)."""
        return _sorting_argpartition(self, kth, axis)

    def argpartition(self, kth: List[Int], axis: Int = -1) raises -> Self:
        """Indices that partition around every entry in ``kth``."""
        return _sorting_argpartition(self, kth, axis)

    def searchsorted(
        self,
        v: Self,
        side: String = "left",
        sorter: Optional[Self] = None,
    ) raises -> Self:
        """Find insertion points into this sorted 1-D array."""
        return _sorting_searchsorted(self, v, side, sorter)

    # -- Step 07: NumPy-style operators ----------------------------------

    def eq(self, other: Self) raises -> Self:
        return _ufunc_equal(self, other)

    def ne(self, other: Self) raises -> Self:
        return _ufunc_not_equal(self, other)

    def lt(self, other: Self) raises -> Self:
        return _ufunc_less(self, other)

    def le(self, other: Self) raises -> Self:
        return _ufunc_less_equal(self, other)

    def gt(self, other: Self) raises -> Self:
        return _ufunc_greater(self, other)

    def ge(self, other: Self) raises -> Self:
        return _ufunc_greater_equal(self, other)

    def logical_and(self, other: Self) raises -> Self:
        return _ufunc_logical_and(self, other)

    def logical_or(self, other: Self) raises -> Self:
        return _ufunc_logical_or(self, other)

    def logical_xor(self, other: Self) raises -> Self:
        return _ufunc_logical_xor(self, other)

    def __add__(self, other: Self) raises -> Self:
        return _ufunc_add(self, other)

    def __radd__(self, other: Self) raises -> Self:
        return _ufunc_add(other, self)

    def __sub__(self, other: Self) raises -> Self:
        return _ufunc_subtract(self, other)

    def __rsub__(self, other: Self) raises -> Self:
        return _ufunc_subtract(other, self)

    def __mul__(self, other: Self) raises -> Self:
        return _ufunc_multiply(self, other)

    def __rmul__(self, other: Self) raises -> Self:
        return _ufunc_multiply(other, self)

    def __truediv__(self, other: Self) raises -> Self:
        return _ufunc_true_divide(self, other)

    def __rtruediv__(self, other: Self) raises -> Self:
        return _ufunc_true_divide(other, self)

    def __floordiv__(self, other: Self) raises -> Self:
        return _ufunc_floor_divide(self, other)

    def __rfloordiv__(self, other: Self) raises -> Self:
        return _ufunc_floor_divide(other, self)

    def __mod__(self, other: Self) raises -> Self:
        return _ufunc_remainder(self, other)

    def __rmod__(self, other: Self) raises -> Self:
        return _ufunc_remainder(other, self)

    def __pow__(self, other: Self) raises -> Self:
        return _ufunc_power(self, other)

    def __rpow__(self, other: Self) raises -> Self:
        return _ufunc_power(other, self)

    def __and__(self, other: Self) raises -> Self:
        return _ufunc_bitwise_and(self, other)

    def __rand__(self, other: Self) raises -> Self:
        return _ufunc_bitwise_and(other, self)

    def __or__(self, other: Self) raises -> Self:
        return _ufunc_bitwise_or(self, other)

    def __ror__(self, other: Self) raises -> Self:
        return _ufunc_bitwise_or(other, self)

    def __xor__(self, other: Self) raises -> Self:
        return _ufunc_bitwise_xor(self, other)

    def __rxor__(self, other: Self) raises -> Self:
        return _ufunc_bitwise_xor(other, self)

    def __lshift__(self, other: Self) raises -> Self:
        return _ufunc_left_shift(self, other)

    def __rlshift__(self, other: Self) raises -> Self:
        return _ufunc_left_shift(other, self)

    def __rshift__(self, other: Self) raises -> Self:
        return _ufunc_right_shift(self, other)

    def __rrshift__(self, other: Self) raises -> Self:
        return _ufunc_right_shift(other, self)

    def __eq__(self, other: Self) raises -> Self:
        return _ufunc_equal(self, other)

    def __ne__(self, other: Self) raises -> Self:
        return _ufunc_not_equal(self, other)

    def __neg__(self) raises -> Self:
        return _ufunc_negative(self)

    def __pos__(self) raises -> Self:
        return _ufunc_positive(self)

    def __invert__(self) raises -> Self:
        return _ufunc_invert(self)

    def __abs__(self) -> Self:
        # ``Absable`` requires a non-raising signature; allocation failures in
        # ``absolute`` are unrecoverable here, so abort rather than propagate.
        try:
            return _ufunc_absolute(self)
        except:
            abort("mojito: abs(NDArray) failed")


# ---------------------------------------------------------------------------
# Step 05 helpers
# ---------------------------------------------------------------------------


def _array_shape_text(array: NDArray) -> String:
    """Format a shape like NumPy's broadcast error (``(2,3)``)."""
    var text = String("(")
    for axis in range(array.ndim()):
        if axis > 0:
            text += String(",")
        text += String(array.shape(axis))
    if array.ndim() == 1:
        text += String(",")
    text += String(")")
    return text^


def _raise_invalid_cast(
    src: NDArray, dst: DTypeDesc, rule: CastingRule, scalar: Bool
) raises:
    var kind = "scalar" if scalar else "array data"
    raise Error(
        String(
            "TypeError: Cannot cast ",
            kind,
            " from dtype('",
            src.dtype().name(),
            "') to dtype('",
            dst.name(),
            "') according to the rule '",
            casting_rule_name(rule),
            "'",
        )
    )


def _stripped_shape_text(src: NDArray, start: Int) -> String:
    """Format ``src.shape[start:]`` like NumPy's broadcast error."""
    var ndim = src.ndim() - start
    var text = String("(")
    for axis in range(start, src.ndim()):
        if axis > start:
            text += String(",")
        text += String(src.shape(axis))
    if ndim == 1:
        text += String(",")
    text += String(")")
    return text^


def _raise_broadcast_error(src: NDArray, src_start: Int, dst: NDArray) raises:
    raise Error(
        String(
            "ValueError: could not broadcast input array from shape ",
            _stripped_shape_text(src, src_start),
            " into shape ",
            _array_shape_text(dst),
        )
    )


def _broadcast_src_strides(dst: NDArray, src: NDArray) raises -> List[Int]:
    """NumPy's ``broadcast_strides`` for assignment, including left unit axes.
    """
    var result = List[Int](length=dst.ndim(), fill=0)
    var src_start = 0
    var src_ndim = src.ndim()
    if src_ndim > dst.ndim():
        while src_ndim > dst.ndim() and src.shape(src_start) == 1:
            src_start += 1
            src_ndim -= 1
        if src_ndim > dst.ndim():
            _raise_broadcast_error(src, src_start, dst)

    var leading = dst.ndim() - src_ndim
    for axis in range(dst.ndim()):
        if axis < leading:
            result[axis] = 0
            continue
        var src_axis = src_start + axis - leading
        var src_dim = src.shape(src_axis)
        if src_dim == 1:
            result[axis] = 0
        elif src_dim == dst.shape(axis):
            result[axis] = src.stride(src_axis)
        else:
            _raise_broadcast_error(src, src_start, dst)
    return result^


def buffers_overlap(a: NDArray, b: NDArray) -> Bool:
    """Return True iff the active byte intervals of ``a`` and ``b`` intersect.

    Uses an O(1) fast-exit for distinct owned allocations and falls back to
    unsigned half-open byte-interval intersection whenever either array is
    backed by an external / non-owning span (Amendment A1) or shares the same
    base pointer.  Zero-size arrays never overlap anything.
    """
    if a.size() == 0 or b.size() == 0:
        return False

    var base_a = Int(a._buffer[].ptr)
    var base_b = Int(b._buffer[].ptr)
    if base_a != base_b and a._buffer[].owned and b._buffer[].owned:
        return False

    var bounds_a = a._meta.byte_bounds(a._offset, a.itemsize())
    var bounds_b = b._meta.byte_bounds(b._offset, b.itemsize())
    var lo_a = UInt(base_a) + UInt(bounds_a[0])
    var hi_a = UInt(base_a) + UInt(bounds_a[1])
    var lo_b = UInt(base_b) + UInt(bounds_b[0])
    var hi_b = UInt(base_b) + UInt(bounds_b[1])
    return lo_a < hi_b and lo_b < hi_a


def may_share_memory(a: NDArray, b: NDArray) -> Bool:
    """Return whether two arrays might share memory (NumPy ``may_share_memory``).

    Checks exact active byte-interval overlap via :func:`buffers_overlap`,
    covering both shared ``Buffer`` views and external ``unsafe_from_span``
    buffers.
    """
    return buffers_overlap(a, b)


def _assign_broadcast(
    dst: NDArray,
    src: NDArray,
    imm src_strides: List[Int],
    same_value: Bool,
) raises:
    """Run the resolved pair kernel over the broadcast-aligned destination."""
    if dst.size() == 0:
        return
    if dst.flags_c() and src.flags_c() and src.size() == dst.size():
        copy_pair_contiguous(
            src.dtype().code,
            dst.dtype().code,
            src._buffer[].ptr,
            src.offset(),
            src.itemsize(),
            dst._buffer[].ptr,
            dst.offset(),
            dst.itemsize(),
            dst.size(),
            same_value,
        )
        keep_alive(dst)
        keep_alive(src)
        return
    copy_pair(
        src.dtype().code,
        dst.dtype().code,
        src._buffer[].ptr,
        src.offset(),
        src_strides,
        dst._buffer[].ptr,
        dst.offset(),
        dst._meta,
        same_value,
    )
    keep_alive(dst)
    keep_alive(src)


def _copyto_with_rule(
    dst: NDArray, src: NDArray, rule: CastingRule, same_value: Bool = False
) raises:
    """Shared ``copyto`` core with NumPy's exact check ordering."""
    # A 0-D source uses PyArray_AssignRawScalar: writeable, then a scalar cast.
    if src.ndim() == 0:
        dst._require_writeable()
        if not same_value and not can_cast(
            src.dtype().code, dst.dtype().code, rule
        ):
            _raise_invalid_cast(src, dst.dtype(), rule, True)
        var zeros = List[Int](length=dst.ndim(), fill=0)
        _assign_broadcast(dst, src, zeros, same_value)
        return

    # Performance escape: identical data pointer, dtype, shape and strides.
    if dst._same_layout_as(src):
        return

    dst._require_writeable()
    if not same_value and not can_cast(
        src.dtype().code, dst.dtype().code, rule
    ):
        _raise_invalid_cast(src, dst.dtype(), rule, False)

    var src_strides = _broadcast_src_strides(dst, src)

    # Overlapping views or spans: materialize the source first.  This is a
    # safe superset of NumPy's 1-D same-direction memmove fast path; the final
    # bytes are identical.
    if buffers_overlap(dst, src):
        var temporary = src.copy()
        var temporary_strides = _broadcast_src_strides(dst, temporary)
        _assign_broadcast(dst, temporary, temporary_strides, same_value)
        return

    _assign_broadcast(dst, src, src_strides, same_value)


def copyto(dst: NDArray, src: NDArray, casting: String = "same_kind") raises:
    """Copy ``src`` into ``dst`` with NumPy ``np.copyto`` semantics."""
    var rule = copyto_casting_from_name(casting)
    _copyto_with_rule(dst, src, rule)


def astype(
    array: NDArray, dtype: DTypeDesc, copy: Bool = True
) raises -> NDArray:
    """Module-level ``np.astype(array, dtype, copy=...)``.

    NumPy's Array-API helper has no ``order``/``casting`` arguments; it keeps
    the source stride order for contiguous inputs (``order='K'``) and always
    uses unsafe casting unless the dtype is unchanged and ``copy=False``.
    """
    return array.astype(dtype, order="K", casting="unsafe", copy=copy)


def _flags_preserving_copy(imm array: NDArray) raises -> NDArray:
    """Shallow copy that keeps the source's exact flag byte.

    NumPy's ``squeeze`` returns the *same* array object when no axis is
    removed.  The closest value-semantics equivalent is a fresh shallow copy
    with the original flags restored (notably ``OWNDATA`` and ``WRITEABLE``).
    """
    var result = NDArray(copy=array)
    result._flags = array._flags
    result.validate_invariants()
    return result^


def _contiguous_view_strides(
    shape: List[Int], dtype: DTypeDesc, order: UInt8
) -> List[Int]:
    """Replicate ``_array_fill_strides`` for a view with a NULL stride array.

    For zero-size shapes NumPy keeps the current itemsize instead of
    multiplying by zero, so ``(1, 0)`` int32 has strides ``(4, 4)`` rather than
    ``(0, 0)``.  This matters for ``expand_dims``/``reshape`` on empty arrays.
    """
    var result = List[Int](length=len(shape), fill=0)
    var step = Int(dtype.itemsize)
    if order == ORDER_C:
        for axis in range(len(shape) - 1, -1, -1):
            result[axis] = step
            if shape[axis] != 0:
                step *= shape[axis]
    else:
        for axis in range(len(shape)):
            result[axis] = step
            if shape[axis] != 0:
                step *= shape[axis]
    return result^


def _attempt_nocopy_reshape(
    old_shape: List[Int],
    old_strides: List[Int],
    new_shape: List[Int],
    itemsize: Int,
) -> Tuple[Bool, List[Int]]:
    """Port of NumPy 2.5.5 ``_attempt_nocopy_reshape`` (C order).

    Returns ``(True, new_strides)`` when the reshape can be expressed as a view;
    ``(False, [])`` when NumPy would materialize a copy.
    """
    var old_dims = List[Int]()
    var old_stride_list = List[Int]()
    for axis in range(len(old_shape)):
        if old_shape[axis] != 1:
            old_dims.append(old_shape[axis])
            old_stride_list.append(old_strides[axis])

    var new_strides = List[Int](length=len(new_shape), fill=0)
    var oi = 0
    var oj = 1
    var ni = 0
    var nj = 1

    while ni < len(new_shape) and oi < len(old_dims):
        var np = new_shape[ni]
        var op = old_dims[oi]

        while np != op:
            if np < op:
                if nj >= len(new_shape):
                    return (False, List[Int]())
                np *= new_shape[nj]
                nj += 1
            else:
                if oj >= len(old_dims):
                    return (False, List[Int]())
                op *= old_dims[oj]
                oj += 1

        for ok in range(oi, oj - 1):
            if old_stride_list[ok] != (
                old_dims[ok + 1] * old_stride_list[ok + 1]
            ):
                return (False, List[Int]())

        new_strides[nj - 1] = old_stride_list[oj - 1]
        var nk = nj - 1
        while nk > ni:
            new_strides[nk - 1] = new_strides[nk] * new_shape[nk]
            nk -= 1

        ni = nj
        nj += 1
        oi = oj
        oj += 1

    var last_stride = itemsize
    if ni >= 1:
        last_stride = new_strides[ni - 1]
    for nk in range(ni, len(new_shape)):
        new_strides[nk] = last_stride

    return (True, new_strides^)


# ---------------------------------------------------------------------------
# Module-level constructors
# ---------------------------------------------------------------------------


def empty(
    imm shape: List[Int],
    dtype: DTypeDesc,
    order: UInt8 = ORDER_C,
) raises -> NDArray:
    """Return an uninitialized owned array (NumPy ``np.empty``)."""
    return NDArray(shape, dtype, order)


def zeros(
    imm shape: List[Int],
    dtype: DTypeDesc,
    order: UInt8 = ORDER_C,
) raises -> NDArray:
    """Return a zero-filled owned array (NumPy ``np.zeros``)."""
    var result = NDArray(shape, dtype, order)
    result._buffer[].zero_fill()
    return result^


def copy(a: NDArray, order: UInt8 = ORDER_C) raises -> NDArray:
    """Deep copy (module-level spelling of ``a.deep_copy(order)``)."""
    return a.deep_copy(order)


# ---------------------------------------------------------------------------
# Step 04: flat iterator and np.full
# ---------------------------------------------------------------------------


struct FlatIterator(Movable):
    """Logical C-order iterator over element byte offsets.

    State is one ``ndim`` index vector plus a flat counter, so memory is
    O(ndim) and each step is O(1) amortized.  C-contiguous arrays take the
    fast path ``offset = base + flat * itemsize``; strided, transposed and
    negative-stride views advance a mixed-radix odometer instead.

    The iterator holds a shallow ``NDArray`` copy, keeping the buffer alive
    for the duration of the traversal.  ``__next__`` raises ``StopIteration``
    after ``size()`` elements (zero immediately for empty arrays).
    """

    var _array: NDArray
    var _index: List[Int]
    var _flat: Int
    var _total: Int
    var _contiguous: Bool

    def __init__(out self, array: NDArray):
        self._array = array
        self._index = List[Int](length=array.ndim(), fill=0)
        self._flat = 0
        self._total = array.size()
        self._contiguous = array.flags_c()

    def __init__(out self, *, copy: Self):
        self._array = copy._array
        self._index = copy._index.copy()
        self._flat = copy._flat
        self._total = copy._total
        self._contiguous = copy._contiguous

    def __iter__(self) -> Self:
        return Self(copy=self)

    def __next__(mut self) raises -> Int:
        if self._flat >= self._total:
            raise StopIteration()

        var offset: Int
        if self._contiguous:
            offset = self._array.offset() + self._flat * self._array.itemsize()
        else:
            offset = self._array.offset()
            for axis in range(self._array.ndim()):
                offset += self._index[axis] * self._array.stride(axis)

            var axis = self._array.ndim() - 1
            while axis >= 0:
                self._index[axis] += 1
                if self._index[axis] < self._array.shape(axis):
                    break
                self._index[axis] = 0
                axis -= 1

        self._flat += 1
        return offset


def _full_with(
    imm shape: List[Int],
    value: ScalarValue,
    dtype: DTypeDesc,
    order: UInt8,
) raises -> NDArray:
    """``np.full`` core: checked ``convert_full`` once, then broadcast."""
    var result = NDArray(shape, dtype, order)
    var converted = convert_full(value, dtype)
    var ptr = result._buffer[].ptr
    var iterator = FlatIterator(result)
    while True:
        try:
            var offset = iterator.__next__()
            store_scalar_value(ptr, offset, dtype, converted)
        except StopIteration:
            break
    keep_alive(result)
    return result^


def _full_infer(
    imm shape: List[Int], value: ScalarValue, order: UInt8
) raises -> NDArray:
    var dtype = infer_full_dtype(value)
    return _full_with(shape, value, dtype, order)


def full(
    imm shape: List[Int],
    value: Bool,
    dtype: DTypeDesc,
    order: UInt8 = ORDER_C,
) raises -> NDArray:
    """Return an array filled with ``value`` (NumPy ``np.full``)."""
    return _full_with(shape, ScalarValue.from_bool(value), dtype, order)


def full(
    imm shape: List[Int],
    value: Int,
    dtype: DTypeDesc,
    order: UInt8 = ORDER_C,
) raises -> NDArray:
    return _full_with(shape, ScalarValue.from_int(value), dtype, order)


def full(
    imm shape: List[Int],
    value: UInt64,
    dtype: DTypeDesc,
    order: UInt8 = ORDER_C,
) raises -> NDArray:
    return _full_with(shape, ScalarValue.from_uint(value), dtype, order)


def full(
    imm shape: List[Int],
    value: Float64,
    dtype: DTypeDesc,
    order: UInt8 = ORDER_C,
) raises -> NDArray:
    return _full_with(shape, ScalarValue.from_float(value), dtype, order)


def full(
    imm shape: List[Int],
    value: ComplexSIMD[DType.float64, 1],
    dtype: DTypeDesc,
    order: UInt8 = ORDER_C,
) raises -> NDArray:
    return _full_with(shape, ScalarValue.from_complex(value), dtype, order)


def full(
    imm shape: List[Int],
    value: ComplexSIMD[DType.float32, 1],
    dtype: DTypeDesc,
    order: UInt8 = ORDER_C,
) raises -> NDArray:
    return _full_with(
        shape,
        ScalarValue.from_complex_scalar[DType.float32](value),
        dtype,
        order,
    )


def full(
    imm shape: List[Int],
    value: ScalarValue,
    dtype: DTypeDesc,
    order: UInt8 = ORDER_C,
) raises -> NDArray:
    return _full_with(shape, value, dtype, order)


def full(
    imm shape: List[Int], value: Bool, order: UInt8 = ORDER_C
) raises -> NDArray:
    return _full_infer(shape, ScalarValue.from_bool(value), order)


def full(
    imm shape: List[Int], value: Int, order: UInt8 = ORDER_C
) raises -> NDArray:
    return _full_infer(shape, ScalarValue.from_int(value), order)


def full(
    imm shape: List[Int], value: UInt64, order: UInt8 = ORDER_C
) raises -> NDArray:
    return _full_infer(shape, ScalarValue.from_uint(value), order)


def full(
    imm shape: List[Int], value: Float64, order: UInt8 = ORDER_C
) raises -> NDArray:
    return _full_infer(shape, ScalarValue.from_float(value), order)


def full(
    imm shape: List[Int],
    value: ComplexSIMD[DType.float64, 1],
    order: UInt8 = ORDER_C,
) raises -> NDArray:
    return _full_infer(shape, ScalarValue.from_complex(value), order)


def full(
    imm shape: List[Int],
    value: ComplexSIMD[DType.float32, 1],
    order: UInt8 = ORDER_C,
) raises -> NDArray:
    return _full_infer(
        shape, ScalarValue.from_complex_scalar[DType.float32](value), order
    )


def full(
    imm shape: List[Int], value: ScalarValue, order: UInt8 = ORDER_C
) raises -> NDArray:
    return _full_infer(shape, value, order)


# ---------------------------------------------------------------------------
# Step 13: advanced indexing helpers
# ---------------------------------------------------------------------------


def _spec_from[T: Copyable](value: T) -> IndexSpec:
    """Convert one variadic subscript element, accepting ``NDArray`` indices."""
    comptime if T == NDArray:
        return IndexSpec.advanced(rebind[NDArray](value)._index_ref())
    elif T == IndexArrayRef:
        return IndexSpec.advanced(rebind[IndexArrayRef](value))
    elif T == Bool:
        # ``a[True]`` / ``a[False]`` are 0-D boolean advanced indices, not new
        # axes (``None`` is the payload-less new-axis literal).
        var scalar = NDArray(rebind[Bool](value))
        return IndexSpec.advanced(scalar._index_ref())
    else:
        return index_spec(value)


struct _AdvComponent(ImplicitlyCopyable, Movable):
    """One broadcast advanced-index operand and its source-axis mapping."""

    var values: NDArray
    var shape: List[Int]
    var source_axis: Int
    var source_stride: Int
    var source_dim: Int
    var eff_strides: List[Int]

    def __init__(
        out self,
        var values: NDArray,
        imm shape: List[Int],
        source_axis: Int,
        source_stride: Int,
        source_dim: Int,
    ):
        self.values = values^
        self.shape = shape.copy()
        self.source_axis = source_axis
        self.source_stride = source_stride
        self.source_dim = source_dim
        self.eff_strides = List[Int](length=len(shape), fill=0)

    def __init__(out self, *, copy: Self):
        self.values = copy.values
        self.shape = copy.shape.copy()
        self.source_axis = copy.source_axis
        self.source_stride = copy.source_stride
        self.source_dim = copy.source_dim
        self.eff_strides = copy.eff_strides.copy()


struct _AdvPlan(Movable):
    """Resolved advanced-index geometry (intermediate and final views)."""

    var fixed_offset: Int
    var basic_shape: List[Int]
    var basic_src_strides: List[Int]
    var components: List[_AdvComponent]
    var bcast_shape: List[Int]
    var intermediate_shape: List[Int]
    var shape: List[Int]
    var permutation: List[Int]
    var nbefore: Int
    var is_adjacent: Bool

    def __init__(out self):
        self.fixed_offset = 0
        self.basic_shape = List[Int]()
        self.basic_src_strides = List[Int]()
        self.components = List[_AdvComponent]()
        self.bcast_shape = List[Int]()
        self.intermediate_shape = List[Int]()
        self.shape = List[Int]()
        self.permutation = List[Int]()
        self.nbefore = 0
        self.is_adjacent = True


def _array_from_index_ref(handle: IndexArrayRef) -> NDArray:
    """Rebuild a shallow ``NDArray`` handle from an ``IndexArrayRef``."""
    return NDArray(
        buffer=handle.buffer.copy(),
        meta=handle.meta.copy(),
        offset=handle.offset,
        flags=handle.flags,
    )


def _canonical_index_array(array: NDArray) raises -> NDArray:
    """Materialize an index array as a C-contiguous owning ``int64`` copy."""
    return array.astype(
        DTypeDesc(DTypeCode.INT64), order="C", casting="unsafe", copy=True
    )


def _normalize_int64_array(mut values: NDArray, axis: Int, dim: Int) raises:
    """Normalize negative indices in place; raise NumPy's bounds ``IndexError``.
    """
    var ptr = values._buffer[].ptr
    for i in range(values.size()):
        var offset = values._offset + i * 8
        var value = Int(load_scalar[DType.int64](ptr, offset))
        if value < 0:
            value += dim
        if value < 0 or value >= dim:
            var original = Int(load_scalar[DType.int64](ptr, offset))
            raise Error(
                String(
                    "IndexError: index ",
                    original,
                    " is out of bounds for axis ",
                    axis,
                    " with size ",
                    dim,
                )
            )
        store_scalar[DType.int64](ptr, offset, Int64(value))
    keep_alive(values)


def _advanced_shapes_text(imm shapes: List[List[Int]]) -> String:
    """Space-joined advanced-index shapes for NumPy's broadcast error."""
    var text = String()
    for i in range(len(shapes)):
        if i > 0:
            text += String(" ")
        text += shape_text(shapes[i])
    return text^


def _element_c_strides(imm shape: List[Int]) -> List[Int]:
    """Row-major strides in elements (used for broadcast index arrays)."""
    var strides = List[Int](length=len(shape), fill=1)
    var acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    return strides^


def _advanced_intermediate_strides(
    imm bcast_shape: List[Int],
    imm basic_shape: List[Int],
    imm basic_src_strides: List[Int],
    itemsize: Int,
) -> List[Int]:
    """NumPy's intermediate-copy strides.

    The advanced broadcast axes are C-ordered around a contiguous copy of
    the basic subspace.  Subspace axes follow the source view's stride sort
    (descending absolute stride, ties by ascending axis), so C bases become
    C-ordered, F bases become F-ordered, and transposed or negative-stride
    bases keep their own memory order.  ``newaxis`` entries have a source
    stride of 0 and therefore sort as the fastest axes.  A zero-size
    intermediate gets all-zero strides.
    """
    var nb = len(bcast_shape)
    var nbasic = len(basic_shape)
    var strides = List[Int](length=nb + nbasic, fill=0)
    var size = 1
    for i in range(nb):
        size *= bcast_shape[i]
    for i in range(nbasic):
        size *= basic_shape[i]
    if size == 0:
        return strides^

    var subspace_size = 1
    for i in range(nbasic):
        subspace_size *= basic_shape[i]

    var acc = itemsize * subspace_size
    for i in range(nb - 1, -1, -1):
        strides[i] = acc
        acc *= bcast_shape[i]

    # Stable insertion sort by descending |stride|, ties by ascending axis,
    # matching PyArray_CreateSortedStridePerm's comparator.
    var order = List[Int](length=nbasic, fill=0)
    for i in range(nbasic):
        order[i] = i
    for i in range(1, nbasic):
        var value = order[i]
        var value_stride = basic_src_strides[value]
        if value_stride < 0:
            value_stride = -value_stride
        var j = i - 1
        while j >= 0:
            var other_stride = basic_src_strides[order[j]]
            if other_stride < 0:
                other_stride = -other_stride
            var shift = other_stride < value_stride
            if other_stride == value_stride:
                shift = order[j] > value
            if not shift:
                break
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = value

    acc = itemsize
    for k in range(nbasic - 1, -1, -1):
        var axis = order[k]
        strides[nb + axis] = acc
        acc *= basic_shape[axis]
    return strides^


def _raise_advanced_assign_shape(rhs: NDArray, imm target: List[Int]) raises:
    """NumPy's exact assignment-broadcast ``ValueError``."""
    raise Error(
        String(
            "ValueError: shape mismatch: value array of shape ",
            _array_shape_text(rhs),
            " could not be broadcast to indexing result of shape ",
            shape_text(target),
        )
    )


def _shape_list(array: NDArray) -> List[Int]:
    var shape = List[Int]()
    for axis in range(array.ndim()):
        shape.append(array.shape(axis))
    return shape^


def _strides_list(array: NDArray) -> List[Int]:
    var strides = List[Int]()
    for axis in range(array.ndim()):
        strides.append(array.stride(axis))
    return strides^


def nonzero(a: NDArray) raises -> List[NDArray]:
    """Return the indices of nonzero elements (NumPy ``np.nonzero``).

    The result is one 1-D ``int64`` array per input axis, holding coordinates
    in C order.  A 0-D input raises NumPy's exact ``ValueError``.
    """
    if a.ndim() == 0:
        raise Error(
            "ValueError: Calling nonzero on 0d arrays is not allowed. Use"
            " np.atleast_1d(scalar).nonzero() instead."
        )

    var coords = List[List[Int]]()
    for _ in range(a.ndim()):
        coords.append(List[Int]())

    var dtype = a.dtype()
    var ptr = a._buffer[].ptr
    var iterator = FlatIterator(a)
    var total = a.size()
    for flat in range(total):
        var offset = iterator.__next__()
        if load_scalar_value(ptr, offset, dtype).as_bool():
            var remaining = flat
            for axis in range(a.ndim() - 1, -1, -1):
                var coord = remaining % a.shape(axis)
                remaining //= a.shape(axis)
                coords[axis].append(coord)
    keep_alive(a)

    var result = List[NDArray]()
    for axis in range(a.ndim()):
        var count = len(coords[axis])
        var shape = List[Int]()
        shape.append(count)
        var column = NDArray(shape, DTypeDesc(DTypeCode.INT64))
        var column_ptr = column._buffer[].ptr
        for i in range(count):
            store_scalar[DType.int64](column_ptr, i * 8, Int64(coords[axis][i]))
        keep_alive(column)
        result.append(column^)
    return result^


# -- 3-argument where -------------------------------------------------------

comptime _WEAK_KIND_BOOL = UInt8(0)
comptime _WEAK_KIND_INT = UInt8(1)
comptime _WEAK_KIND_FLOAT = UInt8(2)
comptime _WEAK_KIND_COMPLEX = UInt8(3)


def _weak_kind_of(array: NDArray) -> UInt8:
    """Classify a Python-scalar temporary (``bool``/int/float/complex)."""
    var code = array.dtype().code
    if code == DTypeCode.BOOL:
        return _WEAK_KIND_BOOL
    if code == DTypeCode.FLOAT64:
        return _WEAK_KIND_FLOAT
    if code == DTypeCode.COMPLEX128:
        return _WEAK_KIND_COMPLEX
    return _WEAK_KIND_INT


def _weak_int_parts(array: NDArray) raises -> Tuple[Bool, UInt64]:
    """Sign and magnitude of a weak Python-int temporary."""
    var value = python_from_raw(
        load_scalar_value(array.data_ptr(), 0, array.dtype())
    )
    if value.tag == SCALAR_INT:
        var signed = value._int
        if signed < 0:
            var bits = UInt64(bitcast[DType.uint64](signed))
            return (True, (~bits) + UInt64(1))
        return (False, UInt64(signed))
    if value.tag == SCALAR_UINT:
        return (False, value._uint)
    raise Error("TypeError: weak scalar is not a Python int")


def _check_weak_int64(negative: Bool, magnitude: UInt64) raises:
    """Two-Python-scalar ``where`` only accepts values representable in int64.
    """
    if negative:
        if magnitude > UInt64(9223372036854775808):
            raise Error(
                "OverflowError: Python int too large to convert to C long"
            )
    elif magnitude > UInt64(9223372036854775807):
        raise Error("OverflowError: Python int too large to convert to C long")


def _where_narrow(weak: NDArray, other: DTypeCode) raises -> DTypeCode:
    """Result dtype for one weak Python scalar and one strong operand."""
    var kind = _weak_kind_of(weak)
    if kind == _WEAK_KIND_BOOL:
        return other
    if kind == _WEAK_KIND_FLOAT:
        return weak_scalar_result_type(other, ScalarKind.FLOAT)
    if kind == _WEAK_KIND_COMPLEX:
        if other == DTypeCode.FLOAT16 or other == DTypeCode.FLOAT32:
            return DTypeCode.COMPLEX64
        if other == DTypeCode.COMPLEX64:
            return DTypeCode.COMPLEX64
        return DTypeCode.COMPLEX128
    var parts = _weak_int_parts(weak)
    if other == DTypeCode.BOOL:
        check_weak_int_fits(other, parts[0], parts[1])
        return DTypeCode.INT64
    check_weak_int_fits(other, parts[0], parts[1])
    return other


def _where_result_code(x: NDArray, y: NDArray) raises -> DTypeCode:
    """``np.result_type`` for ``where``, including NEP 50 weak scalars."""
    var x_weak = x.is_weak_scalar()
    var y_weak = y.is_weak_scalar()
    if x_weak and y_weak:
        var kx = _weak_kind_of(x)
        var ky = _weak_kind_of(y)
        if kx == _WEAK_KIND_COMPLEX or ky == _WEAK_KIND_COMPLEX:
            return DTypeCode.COMPLEX128
        if kx == _WEAK_KIND_FLOAT or ky == _WEAK_KIND_FLOAT:
            return DTypeCode.FLOAT64
        if kx == _WEAK_KIND_INT and ky == _WEAK_KIND_INT:
            var px = _weak_int_parts(x)
            var py = _weak_int_parts(y)
            _check_weak_int64(px[0], px[1])
            _check_weak_int64(py[0], py[1])
            return DTypeCode.INT64
        if kx == _WEAK_KIND_INT or ky == _WEAK_KIND_INT:
            return DTypeCode.INT64
        return DTypeCode.BOOL
    if x_weak:
        return _where_narrow(x, y.dtype().code)
    if y_weak:
        return _where_narrow(y, x.dtype().code)
    return result_type(x.dtype().code, y.dtype().code)


def where(condition: NDArray, x: NDArray, y: NDArray) raises -> NDArray:
    """Elementwise selection (NumPy ``np.where(condition, x, y)``).

    All three operands broadcast together; the result dtype follows
    ``np.result_type(x, y)`` with NEP 50 weak Python scalars.
    """
    var shapes = List[List[Int]]()
    shapes.append(_shape_list(condition))
    shapes.append(_shape_list(x))
    shapes.append(_shape_list(y))
    var bcast = List[Int]()
    for i in range(len(shapes)):
        var merged = try_broadcast_shapes(bcast, shapes[i])
        if not merged:
            raise Error(
                String(
                    (
                        "ValueError: operands could not be broadcast together"
                        " with shapes "
                    ),
                    shapes_text(shapes),
                    " ",
                )
            )
        bcast = merged.value().copy()

    var dtype = DTypeDesc(_where_result_code(x, y))
    var result = NDArray(bcast.copy(), dtype)
    var total = result.size()
    if total == 0:
        return result^

    var cond_strides = effective_strides(
        shapes[0], _strides_list(condition), bcast
    )
    var x_strides = effective_strides(shapes[1], _strides_list(x), bcast)
    var y_strides = effective_strides(shapes[2], _strides_list(y), bcast)
    var cond_ptr = condition._buffer[].ptr
    var cond_dtype = condition.dtype()
    var x_ptr = x._buffer[].ptr
    var x_dtype = x.dtype()
    var y_ptr = y._buffer[].ptr
    var y_dtype = y.dtype()
    var out_ptr = result._buffer[].ptr
    var itemsize = result.itemsize()
    var index = List[Int](length=len(bcast), fill=0)

    for flat in range(total):
        var cond_off = condition._offset
        var x_off = x._offset
        var y_off = y._offset
        for axis in range(len(bcast)):
            var coord = index[axis]
            cond_off += coord * cond_strides[axis]
            x_off += coord * x_strides[axis]
            y_off += coord * y_strides[axis]

        var truth = load_scalar_value(cond_ptr, cond_off, cond_dtype).as_bool()
        var src_ptr = x_ptr
        var src_off = x_off
        var src_dtype = x_dtype
        if not truth:
            src_ptr = y_ptr
            src_off = y_off
            src_dtype = y_dtype
        store_scalar_value(
            out_ptr,
            flat * itemsize,
            dtype,
            load_scalar_value(src_ptr, src_off, src_dtype),
        )

        var axis = len(bcast) - 1
        while axis >= 0:
            index[axis] += 1
            if index[axis] < bcast[axis]:
                break
            index[axis] = 0
            axis -= 1

    keep_alive(condition)
    keep_alive(x)
    keep_alive(y)
    keep_alive(result)
    return result^
