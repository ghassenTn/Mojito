#!/usr/bin/env python3
"""Verify the Mojito↔NumPy binary I/O cross-oracle (v1.4.0).

Two modes:

``compare EXPECTED ACTUAL``
    Require the Mojito reader's canonical manifest to match, line for line, the
    manifest derived from the NumPy 2.5.5 reference files.

``numpy-load MOJITO_DIR NUMPY_DIR WRITE_CASES``
    Load every Mojito-written file with NumPy 2.5.5.  ``.npy`` files must be
    byte-identical to the NumPy reference; ``.npz`` archives are compared for
    member names, dtype, shape, and values, and must pass
    ``zipfile.ZipFile.testzip()``.

Run under the oracle venv with ``PYTHONDONTWRITEBYTECODE=1``.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np


def compare_manifests(expected_path: Path, actual_path: Path) -> int:
    """Compare two canonical manifests exactly."""
    expected = expected_path.read_text(encoding="utf-8").splitlines()
    actual = actual_path.read_text(encoding="utf-8").splitlines()
    if expected == actual:
        print(f"manifest OK: {len(expected)} rows")
        return 0
    print(
        f"manifest MISMATCH: expected {len(expected)} rows,"
        f" got {len(actual)} rows"
    )
    for index in range(max(len(expected), len(actual))):
        left = expected[index] if index < len(expected) else "<missing>"
        right = actual[index] if index < len(actual) else "<missing>"
        if left != right:
            print(f"first mismatch at row {index}")
            print(f"  expected: {left[:200]}")
            print(f"  actual:   {right[:200]}")
            break
    return 1


def parse_write_cases(path: Path):
    """Yield ``(npy, name, dtype, shape, order, hex)`` and npz rows."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        parts = line.split("|")
        rows.append(parts)
    return rows


def compare_npy(reference: Path, written: Path, label: str) -> list[str]:
    """Require byte identity plus equal dtype/shape/values."""
    failures = []
    reference_bytes = reference.read_bytes()
    written_bytes = written.read_bytes()
    if reference_bytes != written_bytes:
        failures.append(
            f"{label}: bytes differ ({len(reference_bytes)} vs"
            f" {len(written_bytes)})"
        )
    left = np.load(reference, allow_pickle=False)
    right = np.load(written, allow_pickle=False)
    if left.dtype != right.dtype:
        failures.append(f"{label}: dtype {left.dtype} vs {right.dtype}")
    if left.shape != right.shape:
        failures.append(f"{label}: shape {left.shape} vs {right.shape}")
    if left.tobytes(order="A") != right.tobytes(order="A"):
        failures.append(f"{label}: payload bytes differ")
    return failures


def compare_npz(reference: Path, written: Path, label: str) -> list[str]:
    """Compare archive members semantically and validate the ZIP container."""
    failures = []
    with zipfile.ZipFile(written) as archive:
        bad = archive.testzip()
        if bad is not None:
            failures.append(f"{label}: corrupted ZIP member {bad}")
    left = np.load(reference, allow_pickle=False)
    right = np.load(written, allow_pickle=False)
    if sorted(left.files) != sorted(right.files):
        failures.append(f"{label}: keys {left.files} vs {right.files}")
        return failures
    for key in left.files:
        a = left[key]
        b = right[key]
        if a.dtype != b.dtype:
            failures.append(f"{label}:{key}: dtype {a.dtype} vs {b.dtype}")
            continue
        if a.shape != b.shape:
            failures.append(f"{label}:{key}: shape {a.shape} vs {b.shape}")
            continue
        if not np.array_equal(a, b, equal_nan=True):
            failures.append(f"{label}:{key}: values differ")
    return failures


def numpy_load(mojito_dir: Path, numpy_dir: Path, cases_path: Path) -> int:
    """Verify every Mojito output against its NumPy reference."""
    failures: list[str] = []
    npy_count = 0
    npz_count = 0
    for parts in parse_write_cases(cases_path):
        if parts[0] == "npy":
            name = parts[1]
            failures.extend(
                compare_npy(numpy_dir / name, mojito_dir / name, name)
            )
            npy_count += 1
        elif parts[0] == "npzwrite":
            name = parts[1]
            source = parts[2]
            failures.extend(
                compare_npz(
                    numpy_dir / source, mojito_dir / name, name
                )
            )
            npz_count += 1
        else:
            failures.append(f"bad write case row: {'|'.join(parts)}")
    if failures:
        print(f"numpy-load FAILED ({len(failures)} problems)")
        for failure in failures[:20]:
            print("  " + failure)
        return 1
    print(
        f"numpy-load OK: {npy_count} byte-identical .npy,"
        f" {npz_count} semantic .npz"
    )
    return 0


def main(argv: list[str]) -> int:
    """Dispatch the selected verification mode."""
    if len(argv) == 3 and argv[0] == "compare":
        return compare_manifests(Path(argv[1]), Path(argv[2]))
    if len(argv) == 4 and argv[0] == "numpy-load":
        return numpy_load(Path(argv[1]), Path(argv[2]), Path(argv[3]))
    print(
        "usage: verify_io_oracle.py compare EXPECTED ACTUAL\n"
        "       verify_io_oracle.py numpy-load MOJITO_DIR NUMPY_DIR WRITE_CASES"
    )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
