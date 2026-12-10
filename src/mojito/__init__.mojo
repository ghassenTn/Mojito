"""Mojito — an architecturally faithful NumPy port in Mojo.

v1.3.0 covers the numeric in-memory subset of NumPy 2.5.5: 14 dtypes, strided
views, casting, broadcasting ufuncs, reductions, shape operations, creation,
printing, advanced indexing, the complete AVX2/FMA LAPACK-grade ``mojito.linalg``
subpackage, sorting, the complete FFT surface plus top-level windows, and the
AVX2 SIMD-accelerated ``mojito.random`` module.
See ``README.md`` at the repository root and ``docs/KNOWN_DIVERGENCES.md``.

Build/test:
    ./tests/run_tests.sh
"""

comptime VERSION = "1.3.0"
comptime ORACLE_NUMPY_VERSION = "2.5.5"
comptime MAXDIMS = 64
comptime ABI_VERSION = 1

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

# Step 13 — advanced indexing helpers.
from mojito.array import nonzero, where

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
