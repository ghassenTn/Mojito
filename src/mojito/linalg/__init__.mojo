"""``mojito.linalg`` — AVX2/FMA LAPACK-grade linear algebra with NumPy 2.5.5 parity."""

from mojito.linalg._blas_level3 import dot, matmul, trace, vecdot
from mojito.linalg._cholesky import cholesky
from mojito.linalg._common import (
    EigResult,
    EighResult,
    LstsqResult,
    QRRawResult,
    QRResult,
    SVDResult,
    SlogdetResult,
)
from mojito.linalg._eig import eig, eigvals
from mojito.linalg._eigh import eigh, eigvalsh
from mojito.linalg._lu import det, inv, slogdet, solve
from mojito.linalg._norms import cond, matrix_norm, norm, vector_norm
from mojito.linalg._qr import qr, qr_r, qr_raw
from mojito.linalg._svd import lstsq, matrix_rank, pinv, svd, svdvals
from mojito.linalg._tensor import (
    cross,
    diagonal,
    matrix_power,
    matrix_transpose,
    multi_dot,
    outer,
    tensordot,
    tensorinv,
    tensorsolve,
)
