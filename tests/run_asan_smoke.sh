#!/usr/bin/env bash
# Targeted AddressSanitizer (ASan) verification harness for Mojito (v1.3.1+).
#
# Compiles and executes key memory-safety, lifetime, SBO, sorting, and linalg
# test suites with Mojo 1.2's LLVM AddressSanitizer (`--sanitize address`) at
# both -O3 (catching ASAP destruction & AVX2 OOB bugs) and -O1 on
# test_memory_safety.mojo (testing lower optimization / distinct lifetime
# lowering without triggering Mojo 1.2's -O0 Variant[_NoneType] 0-byte store
# ASan bug inside std.testing.TestSuite).
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

WORKSPACE="$(realpath "$ROOT/..")"
MOJO="${MOJO:-$WORKSPACE/mojo_sdk/.venv/bin/mojo}"
BUILD="${BUILD:-$ROOT/build}"
ASAN_DIR="$BUILD/asan"

if [[ ! -x "$MOJO" ]]; then
  echo "ERROR: mojo not found at $MOJO (set MOJO=...)" >&2
  exit 2
fi

mkdir -p "$BUILD" "$ASAN_DIR"

echo "== precompiling mojito package"
"$MOJO" precompile src/mojito -o "$BUILD/mojito.mojoc"

SUITES=(
  "tests/test_memory.mojo"
  "tests/test_array.mojo"
  "tests/test_linalg_sorting.mojo"
  "tests/test_linalg_solvers.mojo"
  "tests/test_fft_v14.mojo"
  "tests/test_io.mojo"
  "tests/test_io_errors.mojo"
)
if [[ -f "tests/test_memory_safety.mojo" ]]; then
  SUITES=("tests/test_memory_safety.mojo" "${SUITES[@]}")
fi

run_asan() {
  local opt="$1"
  local test_file="$2"
  local base
  base="$(basename "$test_file" .mojo)"
  local bin="$ASAN_DIR/${base}_${opt}"
  echo "== [ASan -${opt}] building & running $test_file"
  "$MOJO" build "-${opt}" --sanitize address -I "$BUILD" -I tests "$test_file" -o "$bin" 2>&1 | grep -v 'Crashpad' || true
  if [[ ! -x "$bin" ]]; then
    echo "FAIL: ASan build failed for $test_file (-${opt})" >&2
    return 1
  fi
  # Note: Mojo 1.2's std.collections.List[UInt32] uses dangling ptr 0x4 when empty,
  # which triggers libasan.so.6's 8-byte container-annotation alignment check.
  # Disabling detect_container_overflow keeps 100% of heap/stack OOB and UAF checks.
  ASAN_OPTIONS="detect_leaks=0:detect_container_overflow=0:halt_on_error=1:abort_on_error=1" "$bin"
}

status=0
for s in "${SUITES[@]}"; do
  if ! run_asan "O3" "$s"; then
    status=1
  fi
done

# Run test_memory_safety.mojo at -O1 as well (distinct lifetime lowering;
# Mojo 1.2 -O0 --sanitize address aborts inside std::utils::variant::Variant
# on zero-sized _NoneType before TestSuite invokes any test).
if [[ -f "tests/test_memory_safety.mojo" ]]; then
  if ! run_asan "O1" "tests/test_memory_safety.mojo"; then
    status=1
  fi
fi

if [[ "$status" -ne 0 ]]; then
  echo "FAIL: one or more ASan suites reported errors" >&2
  exit 1
fi
echo "== all ASan smoke suites passed (0 AddressSanitizer errors)"
