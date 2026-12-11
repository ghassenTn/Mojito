#!/usr/bin/env bash
# Step 15 benchmark driver.
#
# Builds the Mojo benchmark binaries (release, -O3 is the default), runs the
# NumPy 2.5.5 oracle and both suites pinned to one CPU, then joins the
# machine-readable RESULT| lines into a Markdown comparison table.
#
# Usage:
#   ./benchmarks/run_benchmarks.sh              # build + run everything
#   ./benchmarks/run_benchmarks.sh --no-build   # reuse build/bench_*
#
# The oracle runs with OPENBLAS_NUM_THREADS=1: the Mojo v1 matmul is a
# pure-Mojo single-threaded kernel, so a single-threaded BLAS comparison is the
# only meaningful one.
set -euo pipefail

# The Mojo launcher and the oracle are Python entrypoints; never let them write
# __pycache__ into the read-only SDK/NumPy venvs.
export PYTHONDONTWRITEBYTECODE=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
WORKSPACE="$(realpath "$ROOT/..")"
MOJO="${MOJO:-$WORKSPACE/mojo_sdk/.venv/bin/mojo}"
PYTHON="${PYTHON:-$WORKSPACE/numpy_python_version/.venv/bin/python}"
BUILD="${BUILD:-$ROOT/build}"
PIN_CPU="${PIN_CPU:-2}"
PIN=()
if command -v taskset >/dev/null 2>&1; then
  PIN=(taskset -c "$PIN_CPU")
fi

if [[ ! -x "$MOJO" ]]; then
  echo "ERROR: mojo not found at $MOJO (set MOJO=...)" >&2
  exit 2
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: oracle python not found at $PYTHON (set PYTHON=...)" >&2
  exit 2
fi

mkdir -p "$BUILD"

if [[ "${1:-}" != "--no-build" ]]; then
  echo "== precompiling mojito package"
  "$MOJO" precompile src/mojito -o "$BUILD/mojito.mojoc"
  for name in bench_elementwise bench_reduce bench_views_linalg bench_fft bench_random bench_linalg bench_sorting bench_io; do
    echo "== building $name"
    "$MOJO" build -O3 -I "$BUILD" -I benchmarks \
      "benchmarks/$name.mojo" -o "$BUILD/$name"
  done
fi

echo "== running NumPy oracle (OPENBLAS_NUM_THREADS=1, CPU $PIN_CPU)"
OPENBLAS_NUM_THREADS=1 "${PIN[@]}" "$PYTHON" \
  benchmarks/bench_numpy_oracle.py >"$BUILD/oracle.txt"

for name in bench_elementwise bench_reduce bench_views_linalg bench_fft bench_random bench_linalg bench_sorting bench_io; do
  echo "== running $name"
  "${PIN[@]}" "$BUILD/$name" >"$BUILD/$name.txt"
done

"$PYTHON" - "$BUILD" <<'PY'
import pathlib
import sys

build = pathlib.Path(sys.argv[1])
files = ["oracle.txt", "bench_elementwise.txt", "bench_reduce.txt",
         "bench_views_linalg.txt", "bench_fft.txt", "bench_random.txt",
         "bench_linalg.txt", "bench_sorting.txt", "bench_io.txt"]


def load(name):
    rows = {}
    for line in (build / name).read_text().splitlines():
        if not line.startswith("RESULT|"):
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 5:
            continue
        tol = None
        for extra in parts[5:]:
            if extra.startswith("tol:"):
                tol = float(extra[4:])
        rows[parts[1]] = (int(parts[2]), int(parts[3]), parts[4], tol)
    return rows


oracle = load("oracle.txt")
mojo = {}
for name in files[1:]:
    mojo.update(load(name))

def fmt(ns):
    if ns < 1000:
        return f"{ns} ns"
    if ns < 1_000_000:
        return f"{ns / 1e3:.1f} µs"
    return f"{ns / 1e6:.2f} ms"

print()
print("| workload | NumPy min | Mojo min | Mojo/Numpy | speedup | checksum |")
print("|---|---:|---:|---:|---:|:--:|")
bad = 0
for key in oracle:
    if key not in mojo:
        print(f"| {key} | {fmt(oracle[key][0])} | (missing) | | | |")
        bad += 1
        continue
    o_min, _, o_sum, o_tol = oracle[key]
    m_min, _, m_sum, m_tol = mojo[key]
    ratio = m_min / o_min
    tol = o_tol if o_tol is not None else m_tol
    if tol is not None:
        o_val = float(o_sum)
        m_val = float(m_sum)
        scale = max(abs(o_val), abs(m_val))
        same = abs(o_val - m_val) <= tol * scale if scale else o_val == m_val
        label = f"same (tol {tol:g})" if same else "DIFF"
    else:
        same = o_sum == m_sum
        label = "same" if same else "DIFF"
    bad += not same
    print(
        f"| {key} | {fmt(o_min)} | {fmt(m_min)} | "
        f"{ratio:.2f}× | {1 / ratio:.2f}× | {label} |"
    )
print()
print(f"{len(oracle) - bad}/{len(oracle)} workloads match the NumPy checksum")
sys.exit(1 if bad else 0)
PY
