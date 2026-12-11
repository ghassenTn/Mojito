"""Mojito — an architecturally faithful NumPy port in Mojo.

v1.4.0 (ABI_VERSION = 1 frozen) covers the numeric in-memory subset of NumPy
2.5.5: 14 dtypes, inline SBO-6 strided views, casting, broadcasting ufuncs,
pairwise reductions, shape operations, creation, printing, advanced indexing,
``may_share_memory`` / A1 span-overlap safety, the complete AVX2/FMA
LAPACK-grade ``mojito.linalg`` subpackage, O(n log n) sorting / O(n)
introselect, the complete FFT surface (packed real transforms and a
mixed-radix 2/3/5 engine) plus top-level windows, the AVX2 SIMD-accelerated
``mojito.random`` module, and NumPy-compatible binary I/O (``mojito.io``,
``.npy``/``.npz``).
See ``README.md`` at the repository root and ``docs/KNOWN_DIVERGENCES.md``.

Build/test:
    ./tests/run_tests.sh
"""

comptime VERSION = "1.4.0"
comptime ORACLE_NUMPY_VERSION = "2.5.5"
comptime MAXDIMS = 64
comptime ABI_VERSION = 1  # Frozen in v1.3.1 (ArrayMeta SBO_NDIM=6, 120 B; NDArray 144 B)

# Step 11 — public creation API.  These re-exports give callers the NumPy-style
# top-level surface (``np.array``, ``np.arange``, ...) while the implementation
# lives in :mod:`mojito.creation`.
from mojito.creation import (
    arange,
    array,
    asarray,
    diag,
    empty_like,
    eye,
    full_like,
    geomspace,
    identity,
    linspace,
    logspace,
    ones,
    ones_like,
    tril,
    triu,
    unsafe_from_span,
    zeros_like,
)

# Step 12 — printing / string formatting.  ``print(a)``, ``String(a)`` and
# ``repr(a)`` are provided by ``NDArray``'s ``Writable`` conformance; these
# functions expose the explicit NumPy-style surface as well.
from mojito.printing import (
    PrintOptions,
    array_repr,
    array_str,
    get_printoptions,
    reset_printoptions,
    set_printoptions,
)

# Step 13 / v1.3.1 — advanced indexing and memory-overlap helpers.
from mojito.array import may_share_memory, nonzero, where

# Step 14 / v1.3 — linear algebra and sorting.
import mojito.linalg as linalg
from mojito.linalg._blas_level3 import (
    dot,
    matmul,
    trace_core as trace,
    vecdot,
)
from mojito.sorting import (
    argpartition,
    argsort,
    partition,
    searchsorted,
    sort,
)

# Step 17 — v1.1 FFT package, top-level windows and `i0`.
import mojito.fft as fft
from mojito.fft._windows import (
    bartlett,
    blackman,
    hamming,
    hanning,
    i0,
    kaiser,
)

# Step 18 — v1.2 AVX2 SIMD random package.
import mojito.random as random

# Step 21 — v1.4.0 NumPy-compatible binary I/O (`.npy` / `.npz`).
import mojito.io as io
from mojito.io import (
    LoadResult,
    NpzFile,
    load,
    save,
    savez,
    savez_compressed,
)
