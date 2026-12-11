#!/usr/bin/env bash
# Differential test runner (Mojito v1.3.1+).
#
# Regenerates every fixture with the authoritative NumPy 2.5.5 venv, precompiles
# the mojito package once, then executes every tests/test_*.mojo suite across an
# LPT-ordered parallel worker pool with deterministic per-suite logs and exit
# aggregation.
#
# Usage:
#   ./tests/run_tests.sh                        # default parallel (JOBS=4, MOJO_THREADS=2)
#   ./tests/run_tests.sh -j 6                   # override worker count
#   ./tests/run_tests.sh --serial               # sequential execution (JOBS=1)
#   ./tests/run_tests.sh --no-gen               # skip gen_fixtures.py
#   ./tests/run_tests.sh --no-gen tests/test_array.mojo ...
set -euo pipefail

# The Mojo launcher and oracle are Python entrypoints; never let them write
# __pycache__ into the read-only SDK or NumPy venvs.
export PYTHONDONTWRITEBYTECODE=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

WORKSPACE="$(realpath "$ROOT/..")"
MOJO="${MOJO:-$WORKSPACE/mojo_sdk/.venv/bin/mojo}"
PYTHON="${PYTHON:-$WORKSPACE/numpy_python_version/.venv/bin/python}"
BUILD="${BUILD:-$ROOT/build}"

NCPU="$(nproc 2>/dev/null || echo 4)"
DEFAULT_JOBS=4
if [[ "$NCPU" -lt "$DEFAULT_JOBS" ]]; then
  DEFAULT_JOBS="$NCPU"
fi

JOBS="${JOBS:-$DEFAULT_JOBS}"
MOJO_THREADS="${MOJO_THREADS:-2}"
RUN_GEN=1
SUITES=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --serial)
      JOBS=1
      MOJO_THREADS=0
      shift
      ;;
    --no-gen)
      RUN_GEN=0
      shift
      ;;
    -j|--jobs)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: $1 requires an integer argument" >&2
        exit 2
      fi
      JOBS="$2"
      shift 2
      ;;
    -j*)
      JOBS="${1#-j}"
      shift
      ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      SUITES+=("$1")
      shift
      ;;
  esac
done

if [[ ! -x "$MOJO" ]]; then
  echo "ERROR: mojo not found at $MOJO (set MOJO=...)" >&2
  exit 2
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: oracle python not found at $PYTHON (set PYTHON=...)" >&2
  exit 2
fi

mkdir -p "$BUILD"

WALL_START="$(date +%s)"

if [[ "$RUN_GEN" -eq 1 ]]; then
  echo "== oracle: $("$PYTHON" -c 'import numpy, platform; print("NumPy", numpy.__version__, "/ Python", platform.python_version())')"
  "$PYTHON" tests/gen_fixtures.py
fi

echo "== precompiling mojito package"
"$MOJO" precompile src/mojito -o "$BUILD/mojito.mojoc"

# Build canonical suite list (alphabetical) when no explicit suites were given.
if [[ ${#SUITES[@]} -eq 0 ]]; then
  for f in tests/test_*.mojo; do
    SUITES+=("$f")
  done
fi

# Longest-Processing-Time (LPT) dispatch order (measured on host) to eliminate tail stragglers.
HEAVY_FIRST=(
  "tests/test_unary_ufunc.mojo"
  "tests/test_ufunc.mojo"
  "tests/test_linalg_properties.mojo"
  "tests/test_linalg_solvers.mojo"
  "tests/test_linalg_fixtures.mojo"
  "tests/test_linalg_decompositions.mojo"
  "tests/test_linalg_norms_tensor.mojo"
  "tests/test_linalg_errors.mojo"
  "tests/test_linalg_sorting.mojo"
  "tests/test_reduce.mojo"
  "tests/test_random_fixtures.mojo"
  "tests/test_random_errors.mojo"
  "tests/test_fft_nd.mojo"
  "tests/test_fft_properties.mojo"
  "tests/test_creation.mojo"
  "tests/test_random_properties.mojo"
  "tests/test_casting.mojo"
  "tests/test_fft_errors.mojo"
  "tests/test_random_resampling.mojo"
  "tests/test_shape.mojo"
)

DISPATCH=()
declare -A SEEN=()

# First queue heavy suites that are present in SUITES.
declare -A WANTED=()
for s in "${SUITES[@]}"; do
  WANTED["$s"]=1
done
for h in "${HEAVY_FIRST[@]}"; do
  if [[ -n "${WANTED[$h]:-}" && -z "${SEEN[$h]:-}" ]]; then
    DISPATCH+=("$h")
    SEEN["$h"]=1
  fi
done
for s in "${SUITES[@]}"; do
  if [[ -z "${SEEN[$s]:-}" ]]; then
    DISPATCH+=("$s")
    SEEN["$s"]=1
  fi
done

LOGDIR="$(mktemp -d)"
trap 'rm -rf "$LOGDIR"' EXIT

echo "== running ${#DISPATCH[@]} test suites (JOBS=$JOBS, MOJO_THREADS=$MOJO_THREADS)"

export MOJO BUILD LOGDIR MOJO_THREADS

_run_one_suite() {
  local test_file="$1"
  local base
  base="$(basename "$test_file" .mojo)"
  local raw="$LOGDIR/${base}.raw"
  local log="$LOGDIR/${base}.log"
  local rc_file="$LOGDIR/${base}.rc"
  local time_file="$LOGDIR/${base}.time"

  local t0 t1 elapsed rc=0
  t0="$(date +%s%3N)"
  if [[ "$MOJO_THREADS" -gt 0 ]]; then
    "$MOJO" run -j "$MOJO_THREADS" -I "$BUILD" -I tests "$test_file" >"$raw" 2>&1 || rc=$?
  else
    "$MOJO" run -I "$BUILD" -I tests "$test_file" >"$raw" 2>&1 || rc=$?
  fi
  t1="$(date +%s%3N)"
  elapsed=$(( t1 - t0 ))
  grep -v 'Crashpad' "$raw" >"$log" || true
  rm -f "$raw"
  printf '%d\n' "$rc" >"$rc_file"
  printf '%d\n' "$elapsed" >"$time_file"
}
export -f _run_one_suite

if [[ "$JOBS" -le 1 ]]; then
  for s in "${DISPATCH[@]}"; do
    _run_one_suite "$s"
  done
else
  printf '%s\0' "${DISPATCH[@]}" | xargs -0 -n 1 -P "$JOBS" bash -c '_run_one_suite "$1"' _
fi

# Emit deterministic per-suite logs in canonical order and aggregate exit codes.
status=0
passed=0
failed_suites=()
for test_file in "${SUITES[@]}"; do
  base="$(basename "$test_file" .mojo)"
  rc="$(cat "$LOGDIR/${base}.rc")"
  ms="$(cat "$LOGDIR/${base}.time")"
  sec="$(awk -v m="$ms" 'BEGIN { printf "%.2f", m / 1000.0 }')"
  if [[ "$rc" -eq 0 ]]; then
    echo "== $test_file [PASS, ${sec}s]"
    passed=$(( passed + 1 ))
  else
    echo "== $test_file [FAIL rc=$rc, ${sec}s]"
    status=1
    failed_suites+=("$test_file")
  fi
  cat "$LOGDIR/${base}.log"
done

WALL_END="$(date +%s)"
WALL_ELAPSED=$(( WALL_END - WALL_START ))

echo "== summary: ${passed}/${#SUITES[@]} suites passed in ${WALL_ELAPSED}s (JOBS=$JOBS, MOJO_THREADS=$MOJO_THREADS)"

if [[ "$status" -ne 0 ]]; then
  echo "FAIL: failed suites: ${failed_suites[*]}" >&2
  exit 1
fi
echo "== all test files passed"
