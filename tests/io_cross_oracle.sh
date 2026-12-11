#!/usr/bin/env bash
# Bidirectional NumPy 2.5.5 <-> Mojito binary I/O cross-oracle (v1.4.0).
#
#   1. NumPy writes the deterministic case set (npy/npz) + expected manifest.
#   2. Mojito reads every file through load() and reproduces the manifest.
#   3. Manifests are compared exactly.
#   4. Mojito writes the same set via save/savez/savez_compressed.
#   5. NumPy loads every Mojito output; .npy files must be byte-identical.
#   6. Corrupt inputs must raise the tagged errors.
#
# Every artifact stays under build/io_oracle/; the tree is wiped at start.
#
# Usage: ./tests/io_cross_oracle.sh
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

WORKSPACE="$(realpath "$ROOT/..")"
MOJO="${MOJO:-$WORKSPACE/mojo_sdk/.venv/bin/mojo}"
PYTHON="${PYTHON:-$WORKSPACE/numpy_python_version/.venv/bin/python}"
ORACLE="$ROOT/build/io_oracle"

if [[ ! -x "$MOJO" ]]; then
  echo "FAIL: mojo not found at $MOJO" >&2
  exit 1
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "FAIL: oracle python not found at $PYTHON" >&2
  exit 1
fi

rm -rf "$ORACLE"

echo "== [1/6] NumPy oracle cases"
"$PYTHON" tests/gen_io_oracle_cases.py
mkdir -p "$ORACLE/mojito" "$ORACLE/errors" "$ORACLE/bin"

echo "== [2/6] Mojito reader"
"$MOJO" build -O3 -I src -I tests tests/io_oracle_reader.mojo \
  -o "$ORACLE/bin/reader"
"$ORACLE/bin/reader"

echo "== [3/6] manifest comparison"
"$PYTHON" tests/verify_io_oracle.py compare \
  "$ORACLE/expected.txt" "$ORACLE/mojito_read.txt"

echo "== [4/6] Mojito writer"
"$MOJO" build -O3 -I src -I tests tests/io_oracle_writer.mojo \
  -o "$ORACLE/bin/writer"
"$ORACLE/bin/writer"

echo "== [5/6] NumPy loads Mojito output"
"$PYTHON" tests/verify_io_oracle.py numpy-load \
  "$ORACLE/mojito" "$ORACLE/numpy" "$ORACLE/write_cases.txt"

echo "== [6/6] tagged error cases"
"$MOJO" build -O3 -I src -I tests tests/io_oracle_errors.mojo \
  -o "$ORACLE/bin/errors"
"$ORACLE/bin/errors"

echo "io_cross_oracle: PASS"
