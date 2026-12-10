#!/usr/bin/env bash
# Differential test runner (Steps 00+).
#
# Regenerates every fixture with the authoritative NumPy 2.5.5 venv, then runs each
# tests/test_*.mojo program. Exits nonzero if fixture generation or any test fails.
set -euo pipefail

# The Mojo launcher is a Python entrypoint; never let it write __pycache__ into the
# read-only SDK venv while running this project's tests.
export PYTHONDONTWRITEBYTECODE=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

WORKSPACE="$(realpath "$ROOT/..")"
MOJO="${MOJO:-$WORKSPACE/mojo_sdk/.venv/bin/mojo}"
PYTHON="${PYTHON:-$WORKSPACE/numpy_python_version/.venv/bin/python}"

if [[ ! -x "$MOJO" ]]; then
  echo "ERROR: mojo not found at $MOJO (set MOJO=...)" >&2
  exit 2
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: oracle python not found at $PYTHON (set PYTHON=...)" >&2
  exit 2
fi

BUILD="${BUILD:-$ROOT/build}"
mkdir -p "$BUILD"

echo "== oracle: $("$PYTHON" -c 'import numpy, platform; print("NumPy", numpy.__version__, "/ Python", platform.python_version())')"
"$PYTHON" tests/gen_fixtures.py

echo "== precompiling mojito package"
"$MOJO" precompile src/mojito -o "$BUILD/mojito.mojoc"

tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT

status=0
for test_file in tests/test_*.mojo; do
  echo "== $test_file"
  if ! "$MOJO" run -I "$BUILD" -I tests "$test_file" >"$tmp" 2>&1; then
    grep -v 'Crashpad' "$tmp" || true
    status=1
    continue
  fi
  grep -v 'Crashpad' "$tmp" || true
done

if [[ "$status" -ne 0 ]]; then
  echo "FAIL: one or more test files failed" >&2
  exit 1
fi
echo "== all test files passed"
