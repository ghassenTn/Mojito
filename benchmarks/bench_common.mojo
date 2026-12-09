"""Shared benchmark timing utilities (Step 15).

Every benchmark binary prints machine-readable lines

    RESULT|<name>|<min_ns>|<median_ns>|<checksum>

which ``run_benchmarks.sh`` joins with the NumPy 2.5.5 oracle output.  Timing
uses ``std.time.perf_counter_ns`` and reports both the minimum (least-noise)
and the median of a warm run, per the Step 15 measurement protocol.

The harness deliberately keeps the measured region to one public API call
(elementwise ufunc, reduction, view creation, matmul), so allocation and
dispatch overhead is included exactly as a user would see it.  Each result is
folded into a checksum that is printed, preventing dead-code elimination.
"""

from std.collections import List
from std.time import perf_counter_ns


comptime WARMUP_ITERS = 5
"""Untimed calls before sampling starts (cold cache / allocator warm-up)."""


def now_ns() -> Int:
    """Monotonic wall-clock nanoseconds as a host ``Int``."""
    return Int(perf_counter_ns())


def _insertion_sort(mut values: List[Int]):
    """Sort ascending (``List.sort`` is unavailable in Mojo 1.2)."""
    var n = len(values)
    for i in range(1, n):
        var key = values[i]
        var j = i - 1
        while j >= 0 and values[j] > key:
            values[j + 1] = values[j]
            j -= 1
        values[j + 1] = key


struct Samples(Movable):
    """Collected timings (ns) for one benchmark case."""

    var name: String
    var times: List[Int]
    var checksum: Float64
    var tol: Optional[Float64]
    """Relative checksum tolerance; ``None`` keeps the v1.0 exact comparison."""

    def __init__(out self, name: String, tol: Optional[Float64] = None):
        self.name = name
        self.times = List[Int]()
        self.checksum = 0.0
        self.tol = tol

    def add(mut self, elapsed_ns: Int, sample: Float64):
        self.times.append(elapsed_ns)
        self.checksum += sample

    def min_ns(self) -> Int:
        var best = self.times[0]
        for i in range(1, len(self.times)):
            if self.times[i] < best:
                best = self.times[i]
        return best

    def median_ns(self) -> Int:
        var sorted = self.times.copy()
        _insertion_sort(sorted)
        return sorted[len(sorted) // 2]

    def report(self):
        """Emit one ``RESULT|...`` line for the shell formatter.

        Rows created with a ``tol`` carry the extra ``|tol:<rel>`` field that
        ``run_benchmarks.sh`` uses for a numeric checksum comparison; the v1.0
        rows keep the exact string comparison.
        """
        if self.tol:
            print(
                String(
                    "RESULT|",
                    self.name,
                    "|",
                    self.min_ns(),
                    "|",
                    self.median_ns(),
                    "|",
                    self.checksum,
                    "|tol:",
                    self.tol.value(),
                )
            )
            return
        print(
            "RESULT|",
            self.name,
            "|",
            self.min_ns(),
            "|",
            self.median_ns(),
            "|",
            self.checksum,
        )


def repeat_count(size: Int) -> Int:
    """Sample count scaled down for large workloads (keeps runs short)."""
    if size >= 1000000:
        return 21
    if size >= 100000:
        return 31
    return 51
