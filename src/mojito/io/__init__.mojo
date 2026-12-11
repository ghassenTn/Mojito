"""``mojito.io`` — NumPy-compatible ``.npy`` / ``.npz`` binary I/O (v1.4.0).

The public surface mirrors ``numpy.save``/``load``/``savez``/
``savez_compressed`` with typed Mojo results (:class:`LoadResult`,
:class:`NpzFile`).  Lower-level ``.npy``, ZIP, CRC-32, and raw DEFLATE helpers
are exported for tests and advanced users.

This package is pure Mojo: it performs no zlib FFI and no ``dlopen``.
"""

from mojito.io._crc32 import crc32
from mojito.io._deflate import deflate
from mojito.io._inflate import inflate
from mojito.io._npy import npy_bytes, read_npy_file, write_npy
from mojito.io._npz import (
    LoadResult,
    NpzFile,
    load,
    read_npz_bytes,
    read_npz_file,
    save,
    savez,
    savez_compressed,
    write_npz,
)

from mojito.io._zip import read_zip, write_zip
