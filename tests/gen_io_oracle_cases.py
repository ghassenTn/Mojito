#!/usr/bin/env python3
"""Generate the bidirectional NumPy 2.5.5 I/O oracle case set (v1.4.0).

Writes, under ``build/io_oracle/numpy/``:

* ``.npy`` files for all 14 dtypes, eight shapes, C/F storage and a
  non-contiguous transposed view, plus version 2/3 envelopes;
* ``.npz`` archives (STORED, DEFLATED, ZIP64 local headers, raw members,
  an empty archive, and a duplicate-name archive).

Alongside them it writes three text files consumed by the Mojo reader/writer and
the Python verifier:

* ``read_cases.txt``  — ordered ``npy|name`` / ``npz|name`` rows;
* ``expected.txt``    — canonical manifest the Mojo reader must reproduce;
* ``write_cases.txt`` — ``npy|name|dtype|shape|order|hex`` rows the Mojo
  writer must reproduce byte-for-byte, plus
  ``npzwrite|archive|source|compressed|keys`` rows for semantic archive
  comparison.
"""

from __future__ import annotations

import io
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "io_oracle"
NUMPY_DIR = OUT / "numpy"

DTYPES = (
    "bool",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float16",
    "float32",
    "float64",
    "complex64",
    "complex128",
)

SHAPES = (
    (),
    (0,),
    (1,),
    (4,),
    (2, 3),
    (3, 0),
    (2, 3, 4),
    (2, 2, 2, 2, 2, 2, 2),
)


def shape_text(shape) -> str:
    """Render a tuple like the Mojito fixture grammar."""
    if len(shape) == 0:
        return "()"
    return ",".join(str(int(s)) for s in shape)


def make_array(dtype: str, shape) -> np.ndarray:
    """Build a deterministic array with NaN/Inf/-0.0 pathology coverage."""
    n = int(np.prod(shape, dtype=np.int64)) if len(shape) else 1
    index = np.arange(n, dtype=np.int64)
    if dtype == "bool":
        array = (index * 37 % 101) % 2 == 0
    elif dtype.startswith("int") or dtype.startswith("uint"):
        array = (index * 37 % 101 - 50).astype(dtype)
    elif dtype.startswith("complex"):
        real = (index * 37 % 101) * 0.25 - 3.0
        imag = (index * 13 % 71) * 0.5 - 2.0
        array = (real + 1j * imag).astype(dtype)
    else:
        array = ((index * 37 % 101) * 0.25 - 3.0).astype(dtype)
    array = array.reshape(shape)
    if array.size >= 4 and array.dtype.kind in "fc":
        flat = array.reshape(-1)
        flat[0] = np.nan
        flat[1] = np.inf
        flat[2] = -np.inf
        if array.dtype.kind == "f":
            flat[3] = -0.0
    return array


def c_hex(array: np.ndarray) -> str:
    """Logical C-order payload bytes as lowercase hex."""
    return np.ascontiguousarray(array).tobytes().hex()


def npy_manifest_line(name: str, array: np.ndarray, order: str) -> str:
    """One ``npy|`` manifest row."""
    return (
        f"npy|{name}|{array.dtype.name}|{shape_text(array.shape)}|{order}|"
        f"{c_hex(array)}"
    )


def write_npy_cases(read_lines, write_lines, expected) -> None:
    """Emit every ``.npy`` reference file and its manifest rows."""
    for dtype in DTYPES:
        for shape_index, shape in enumerate(SHAPES):
            array = make_array(dtype, shape)
            orders = ["C"]
            if array.ndim >= 2 and array.size > 0:
                orders.append("F")
            for order in orders:
                if array.ndim == 0:
                    stored = np.array(array, copy=True, order="C")
                elif order == "C":
                    stored = np.ascontiguousarray(array)
                else:
                    stored = np.asfortranarray(array)
                stored_order = (
                    "F"
                    if stored.flags.f_contiguous
                    and not stored.flags.c_contiguous
                    else "C"
                )
                name = f"npy_{dtype}_{shape_index}_{order}.npy"
                with open(NUMPY_DIR / name, "wb") as handle:
                    np.save(handle, stored, allow_pickle=False)
                read_lines.append(f"npy|{name}")
                expected.append(npy_manifest_line(name, array, stored_order))
                write_lines.append(npy_manifest_line(name, array, stored_order))
            if array.ndim == 2 and array.size > 0:
                name = f"npy_{dtype}_{shape_index}_NC.npy"
                transposed = array.T
                with open(NUMPY_DIR / name, "wb") as handle:
                    np.save(handle, transposed, allow_pickle=False)
                view_order = (
                    "F"
                    if transposed.flags.f_contiguous
                    and not transposed.flags.c_contiguous
                    else "C"
                )
                read_lines.append(f"npy|{name}")
                expected.append(npy_manifest_line(name, transposed, view_order))
                write_lines.append(
                    npy_manifest_line(name, transposed, view_order)
                )

    # Version 2 and version 3 envelopes (read-only: the writer always emits v1
    # when the header field fits in uint16, which is byte-identical).
    versioned = (
        ("ver2_f8.npy", make_array("float64", (2, 3)), (2, 0)),
        ("ver3_c16.npy", make_array("complex128", (3, 2)), (3, 0)),
    )
    for name, array, version in versioned:
        with open(NUMPY_DIR / name, "wb") as handle:
            np.lib.format.write_array(
                handle, array, version=version, allow_pickle=False
            )
        read_lines.append(f"npy|{name}")
        expected.append(npy_manifest_line(name, array, "C"))


def npz_expected(archive: str, expected) -> None:
    """Emit manifest rows for one ``.npz`` file by reading it back with NumPy."""
    path = NUMPY_DIR / archive
    order = []
    members = {}
    with zipfile.ZipFile(path) as zf:
        for member in zf.namelist():
            key = member[:-4] if member.endswith(".npy") else member
            if key not in members:
                order.append(key)
            members[key] = member
    expected.append(f"npz_files|{archive}|{','.join(order)}")
    with zipfile.ZipFile(path) as zf:
        for key in order:
            raw = zf.read(members[key])
            try:
                array = np.lib.format.read_array(
                    io.BytesIO(raw), allow_pickle=False
                )
            except Exception:
                expected.append(f"npz_raw|{archive}|{key}|{raw.hex()}")
                continue
            expected.append(
                f"npz_entry|{archive}|{key}|{array.dtype.name}|"
                f"{shape_text(array.shape)}|{c_hex(array)}"
            )


def write_npz_cases(read_lines, write_lines, expected) -> None:
    """Emit the ``.npz`` reference archives and manifest rows."""
    x = np.arange(6, dtype="<f8").reshape(2, 3)
    y = np.array([1 + 2j, 3 - 4j], dtype="<c16")
    empty_array = np.zeros((0, 3), dtype="<i2")
    scalar = np.array(7, dtype="<i4")
    multi = (
        ("m0", np.arange(24, dtype="<i4").reshape(2, 3, 4)),
        ("m1", np.linspace(-1.0, 1.0, 5, dtype="<f8")),
        ("m2", np.array(True)),
        ("m3", np.zeros((2, 0), dtype="<u2")),
    )
    np.savez(
        NUMPY_DIR / "stored.npz",
        x=x,
        y=y,
        empty=empty_array,
        scalar=scalar,
    )
    np.savez_compressed(NUMPY_DIR / "deflated.npz", x=x, y=y)
    np.savez(NUMPY_DIR / "multi.npz", **dict(multi))
    np.savez(NUMPY_DIR / "fortran.npz", f=np.asfortranarray(x))
    np.savez(NUMPY_DIR / "empty.npz")
    with zipfile.ZipFile(NUMPY_DIR / "zip64.npz", "w") as archive:
        buffer = io.BytesIO()
        np.save(buffer, x)
        with archive.open("x.npy", "w", force_zip64=True) as member:
            member.write(buffer.getvalue())
    with zipfile.ZipFile(NUMPY_DIR / "extra.npz", "w") as archive:
        buffer = io.BytesIO()
        np.save(buffer, x)
        archive.writestr("x.npy", buffer.getvalue())
        archive.writestr("note.txt", b"hello world")
        archive.writestr("blob.bin", b"rawbytes")
    with zipfile.ZipFile(NUMPY_DIR / "dup.npz", "w") as archive:
        first = io.BytesIO()
        np.save(first, np.array([1, 2], dtype="<i4"))
        last = io.BytesIO()
        np.save(last, np.array([3, 4, 5], dtype="<i4"))
        archive.writestr("d.npy", first.getvalue())
        archive.writestr("d.npy", last.getvalue())

    archives = (
        "stored.npz",
        "deflated.npz",
        "multi.npz",
        "fortran.npz",
        "empty.npz",
        "zip64.npz",
        "extra.npz",
        "dup.npz",
    )
    for archive in archives:
        read_lines.append(f"npz|{archive}")
        npz_expected(archive, expected)

    # Writer cases: names resolved from the reference manifest by key.
    write_lines.append("npzwrite|mojo_stored.npz|stored.npz|0|x,y,empty,scalar")
    write_lines.append("npzwrite|mojo_deflated.npz|deflated.npz|1|x,y")
    write_lines.append("npzwrite|mojo_multi.npz|multi.npz|0|m0,m1,m2,m3")
    write_lines.append("npzwrite|mojo_fortran.npz|fortran.npz|0|f")
    write_lines.append("npzwrite|mojo_empty.npz|empty.npz|0|")


def main() -> None:
    """Generate the case set under ``build/io_oracle/``."""
    if OUT.exists():
        shutil.rmtree(OUT)
    NUMPY_DIR.mkdir(parents=True)

    read_lines: list[str] = []
    write_lines: list[str] = []
    expected: list[str] = []
    write_npy_cases(read_lines, write_lines, expected)
    write_npz_cases(read_lines, write_lines, expected)

    (OUT / "read_cases.txt").write_text(
        "\n".join(read_lines) + "\n", encoding="utf-8"
    )
    (OUT / "expected.txt").write_text(
        "\n".join(expected) + "\n", encoding="utf-8"
    )
    (OUT / "write_cases.txt").write_text(
        "\n".join(write_lines) + "\n", encoding="utf-8"
    )
    print(
        f"oracle cases: {len(read_lines)} files, {len(expected)} expected rows,"
        f" {len(write_lines)} writer rows"
    )
    if np.__version__ != "2.5.5":
        raise SystemExit(f"oracle must be NumPy 2.5.5, found {np.__version__}")


if __name__ == "__main__":
    sys.exit(main())
