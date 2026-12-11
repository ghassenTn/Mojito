"""Basic indexing descriptors and view planning (Step 05).

This module is deliberately independent of :mod:`mojito.array`: it holds the
user-facing index descriptors, the Python-slice helpers, and a pure planner that
turns an index list into a byte offset + shape + byte strides.  ``NDArray`` calls
the planner and then wraps the result in a shared-buffer view.

Index elements mirror NumPy's basic-indexing grammar:

* :class:`IndexSpec` with ``KIND_INDEX`` — select one coordinate, drop the axis;
* :class:`IndexSpec` with ``KIND_SLICE`` — Python slice; negative steps allowed;
* :class:`IndexSpec` with ``KIND_NEWAXIS`` — insert an extent-1 axis, stride 0;
* :class:`IndexSpec` with ``KIND_ELLIPSIS`` — expand to the missing full slices.

``SliceSpec`` and the ``slc`` helper family build slice descriptors for the
general :meth:`NDArray.get_view` API.  Native ``a[...]`` subscripting uses a
variadic parameter pack and additionally accepts Python slice literals, integer
literals, ``None`` (new axis) and ``...`` (ellipsis) directly.

NumPy 2.5.5 semantics pinned here (see 02_NUMPY_CORE_FINDINGS.md §4.3 and the
Step 05 oracle probes):

* at most one ellipsis;
* too many consuming indices raises before any bounds check;
* a non-empty slice applies ``start * stride`` and multiplies the stride by
  ``step``;
* an empty slice contributes **zero** offset and leaves the stride unchanged
  (NumPy's ``PySlice_GetIndicesEx`` path sets ``step = 1`` and ``start = 0``);
* a new axis always has extent 1 and byte stride 0;
* the result rank is ``ndim - integer_count + newaxis_count`` and must stay
  within ``[0, MAXDIMS]``.
"""

from std.builtin.builtin_slice import ContiguousSlice, Slice
from std.collections import List, Optional
from std.memory import ArcPointer

from mojito import MAXDIMS
from mojito.memory import Buffer
from mojito.meta import ArrayMeta

# ---------------------------------------------------------------------------
# Literal types
# ---------------------------------------------------------------------------

comptime EllipsisType = __mlir_type.`!lit.ellipsis`
"""The type of the builtin ``...`` literal in Mojo 1.2."""

# ---------------------------------------------------------------------------
# Kinds
# ---------------------------------------------------------------------------

comptime KIND_INDEX = UInt8(0)
"""Select one coordinate and drop the axis."""

comptime KIND_SLICE = UInt8(1)
"""Python slice descriptor; keeps the axis."""

comptime KIND_NEWAXIS = UInt8(2)
"""Insert an extent-1 axis with byte stride 0."""

comptime KIND_ELLIPSIS = UInt8(3)
"""Expand to the missing full slices (at most one per index list)."""

comptime KIND_ARRAY = UInt8(4)
"""Advanced index: an integer array or boolean mask (Step 13)."""


# ---------------------------------------------------------------------------
# Type-erased advanced-index array handle
# ---------------------------------------------------------------------------


struct IndexArrayRef(ImplicitlyCopyable, Movable):
    """A shallow, type-erased handle to an ``NDArray`` used as an index.

    ``indexing.mojo`` deliberately does not import ``array.mojo`` (the latter
    imports this module), so an advanced-index descriptor stores the array's
    shared buffer handle and inline SBO metadata directly.  ``NDArray``
    converts to/from this reference in ``array.mojo``; copying bumps the
    ``Buffer`` refcount and copies the inline ``ArrayMeta`` with zero heap
    allocations for ``ndim <= 6``.
    """

    var buffer: ArcPointer[Buffer]
    var meta: ArrayMeta
    var offset: Int
    var flags: UInt8

    def __init__(
        out self,
        var buffer: ArcPointer[Buffer],
        var meta: ArrayMeta,
        offset: Int,
        flags: UInt8,
    ):
        self.buffer = buffer^
        self.meta = meta^
        self.offset = offset
        self.flags = flags

    def __init__(out self, *, copy: Self):
        self.buffer = copy.buffer.copy()
        self.meta = copy.meta.copy()
        self.offset = copy.offset
        self.flags = copy.flags


# ---------------------------------------------------------------------------
# SliceSpec and helpers
# ---------------------------------------------------------------------------


struct SliceSpec(ImplicitlyCopyable, Movable):
    """A Python slice value: three optional integer fields.

    ``stop`` follows Python's ``slice`` spelling (exclusive).  A missing field
    is ``None``, exactly like Python's ``slice(None, None, None)``.
    """

    var start: Optional[Int]
    var stop: Optional[Int]
    var step: Optional[Int]

    def __init__(
        out self,
        start: Optional[Int] = None,
        stop: Optional[Int] = None,
        step: Optional[Int] = None,
    ):
        self.start = start
        self.stop = stop
        self.step = step


def slc(start: Int, stop: Int, step: Optional[Int] = None) -> SliceSpec:
    """Build ``start:stop[:step]`` as a :class:`SliceSpec`."""
    return SliceSpec(start, stop, step)


def slc_from(start: Int, step: Optional[Int] = None) -> SliceSpec:
    """Build ``start:[:step]`` (open upper bound)."""
    return SliceSpec(start, None, step)


def slc_to(stop: Int, step: Optional[Int] = None) -> SliceSpec:
    """Build ``:stop[:step]`` (open lower bound)."""
    return SliceSpec(None, stop, step)


def slc_all(step: Optional[Int] = None) -> SliceSpec:
    """Build ``[:]`` or ``[::step]``."""
    return SliceSpec(None, None, step)


# ---------------------------------------------------------------------------
# IndexSpec
# ---------------------------------------------------------------------------


struct IndexSpec(ImplicitlyCopyable, Movable):
    """One index element: integer, slice, new axis, ellipsis or array.

    ``kind`` selects which fields are meaningful.  Integer indices live in
    ``index``; slice fields live in ``start``/``stop``/``step``; new-axis and
    ellipsis descriptors carry no payload; ``KIND_ARRAY`` descriptors carry a
    type-erased :class:`IndexArrayRef` in ``array`` (integer fancy index or
    boolean mask).
    """

    var kind: UInt8
    var index: Int
    var start: Optional[Int]
    var stop: Optional[Int]
    var step: Optional[Int]
    var array: Optional[IndexArrayRef]

    def __init__(out self):
        self.kind = KIND_INDEX
        self.index = 0
        self.start = None
        self.stop = None
        self.step = None
        self.array = None

    @implicit
    def __init__(out self, index: Int):
        self.kind = KIND_INDEX
        self.index = index
        self.start = None
        self.stop = None
        self.step = None
        self.array = None

    @implicit
    def __init__(out self, span: SliceSpec):
        self.kind = KIND_SLICE
        self.index = 0
        self.start = span.start
        self.stop = span.stop
        self.step = span.step
        self.array = None

    @implicit
    def __init__(out self, span: Slice):
        self.kind = KIND_SLICE
        self.index = 0
        self.start = span.start
        self.stop = span.end
        self.step = span.step
        self.array = None

    @implicit
    def __init__(out self, span: ContiguousSlice):
        self.kind = KIND_SLICE
        self.index = 0
        self.start = span.start
        self.stop = span.end
        self.step = None
        self.array = None

    @implicit
    def __init__(out self, handle: IndexArrayRef):
        self.kind = KIND_ARRAY
        self.index = 0
        self.start = None
        self.stop = None
        self.step = None
        self.array = Optional(handle)

    @staticmethod
    def select(index: Int) -> Self:
        """Integer index descriptor."""
        return Self(index)

    @staticmethod
    def span(span: SliceSpec) -> Self:
        """Slice index descriptor."""
        return Self(span)

    @staticmethod
    def advanced(handle: IndexArrayRef) -> Self:
        """Advanced (integer array or boolean mask) descriptor."""
        var result = Self()
        result.kind = KIND_ARRAY
        result.array = Optional(handle)
        return result^

    @staticmethod
    def new_axis() -> Self:
        """New-axis descriptor (``None`` in NumPy)."""
        var result = Self()
        result.kind = KIND_NEWAXIS
        return result^

    @staticmethod
    def ellipsis() -> Self:
        """Ellipsis descriptor (``...`` in NumPy)."""
        var result = Self()
        result.kind = KIND_ELLIPSIS
        return result^

    @staticmethod
    def full_slice() -> Self:
        """``slice(None, None, None)`` descriptor."""
        return Self(SliceSpec())


comptime NewAxis = IndexSpec.new_axis()
"""Insert a new length-1 axis (NumPy ``None``)."""

comptime Ellipsis = IndexSpec.ellipsis()
"""Expand to the missing trailing full slices (NumPy ``...``)."""


# ---------------------------------------------------------------------------
# Pack dispatch
# ---------------------------------------------------------------------------


def index_spec[T: Copyable](value: T) -> IndexSpec:
    """Convert one variadic subscript element to an :class:`IndexSpec`.

    Python slice literals arrive as ``ContiguousSlice`` (no step) or ``Slice``;
    integer literals arrive as ``Int``; the builtin ``...`` is the MLIR
    ``!lit.ellipsis`` type.  A literal ``None`` has no nameable public type in
    Mojo 1.2, so every remaining type is treated as a new axis (the only other
    payload-less basic-index element).

    ``rebind`` is required because ``comptime if T == ...`` branches are
    evaluated per instantiation but Mojo does not refine ``T`` for implicit
    argument conversion; ``rebind`` statically asserts the already-known type.
    """
    comptime if T == Int:
        return IndexSpec.select(rebind[Int](value))
    elif T == Slice:
        var span = rebind[Slice](value)
        return IndexSpec(SliceSpec(span.start, span.end, span.step))
    elif T == ContiguousSlice:
        var span = rebind[ContiguousSlice](value)
        return IndexSpec(SliceSpec(span.start, span.end, None))
    elif T == EllipsisType:
        return IndexSpec.ellipsis()
    elif T == IndexSpec:
        return rebind[IndexSpec](value)
    elif T == SliceSpec:
        return IndexSpec(rebind[SliceSpec](value))
    elif T == IndexArrayRef:
        return IndexSpec.advanced(rebind[IndexArrayRef](value))
    else:
        return IndexSpec.new_axis()


# ---------------------------------------------------------------------------
# View plan
# ---------------------------------------------------------------------------


struct IndexPlan(Movable):
    """Resolved view geometry: absolute byte offset, shape and byte strides."""

    var offset: Int
    var shape: List[Int]
    var strides: List[Int]

    def __init__(out self, offset: Int):
        self.offset = offset
        self.shape = List[Int]()
        self.strides = List[Int]()


@always_inline
def _slice_length(start: Int, stop: Int, step: Int) -> Int:
    """Number of elements selected by a normalized Python slice."""
    if step > 0:
        if stop <= start:
            return 0
        return (stop - start + step - 1) // step
    if stop >= start:
        return 0
    return (start - stop - step - 1) // (-step)


def plan_basic_index(
    ndim: Int,
    shape: List[Int],
    strides: List[Int],
    offset: Int,
    specs: List[IndexSpec],
) raises -> IndexPlan:
    """Resolve a basic-index list into a pure view plan.

    Args:
        ndim: Source rank.
        shape: Source extents (length ``ndim``).
        strides: Source byte strides (length ``ndim``).
        offset: Source byte offset.
        specs: Basic-index descriptors.

    Returns:
        The absolute byte offset, shape and byte strides of the view.

    Raises:
        Error: Tagged ``IndexError``/``ValueError`` with NumPy 2.5.5 text.
    """
    # Count consuming indices and validate the ellipsis before touching axes.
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

    if consumed > ndim:
        raise Error(
            String(
                "IndexError: too many indices for array: array is ",
                ndim,
                "-dimensional, but ",
                consumed,
                " were indexed",
            )
        )

    # Expand the ellipsis (or append one) into full slices.
    var expanded = List[IndexSpec]()
    var missing = ndim - consumed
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

    # Rank check happens after expansion, exactly like NumPy's
    # HAS_NEWAXIS/HAS_FANCY guard.
    var result_ndim = 0
    for i in range(len(expanded)):
        if expanded[i].kind != KIND_INDEX:
            result_ndim += 1
    if result_ndim > MAXDIMS:
        raise Error(
            String(
                "IndexError: number of dimensions must be within [0, ",
                MAXDIMS,
                "], indexing result would have ",
                result_ndim,
            )
        )

    var plan = IndexPlan(offset)
    var axis = 0
    for i in range(len(expanded)):
        var spec = expanded[i]
        if spec.kind == KIND_INDEX:
            var dim = shape[axis]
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
            plan.offset += normalized * strides[axis]
            axis += 1
        elif spec.kind == KIND_NEWAXIS:
            plan.shape.append(1)
            plan.strides.append(0)
        else:
            var dim = shape[axis]
            var raw_step = spec.step.value() if spec.step else 1
            if raw_step == 0:
                raise Error("ValueError: slice step cannot be zero")
            var span = Slice(spec.start, spec.stop, spec.step)
            var normalized = span.indices(dim)
            var start = normalized[0]
            var stop = normalized[1]
            var step = normalized[2]
            var length = _slice_length(start, stop, step)
            if length <= 0:
                # NumPy: empty slices point at the base and keep the stride.
                plan.shape.append(0)
                plan.strides.append(strides[axis])
            else:
                plan.offset += start * strides[axis]
                plan.shape.append(length)
                plan.strides.append(strides[axis] * step)
            axis += 1

    return plan^


# ---------------------------------------------------------------------------
# Axis-manipulation errors
# ---------------------------------------------------------------------------


def normalize_axis(axis: Int, ndim: Int) raises -> Int:
    """Normalize a negative axis; raise NumPy's ``AxisError`` when invalid."""
    var normalized = axis + ndim if axis < 0 else axis
    if normalized < 0 or normalized >= ndim:
        raise Error(
            String(
                "AxisError: axis ",
                axis,
                " is out of bounds for array of dimension ",
                ndim,
            )
        )
    return normalized


def normalize_swap_axis(axis: Int, ndim: Int, label: String) raises -> Int:
    """Normalize one ``swapaxes`` argument with NumPy's ``axis1:``/``axis2:``.
    """
    var normalized = axis + ndim if axis < 0 else axis
    if normalized < 0 or normalized >= ndim:
        raise Error(
            String(
                "AxisError: ",
                label,
                ": axis ",
                axis,
                " is out of bounds for array of dimension ",
                ndim,
            )
        )
    return normalized
