"""Line-oriented differential-fixture parser (blueprint §16.3).

Fixture grammar (UTF-8 text):

    # comment lines and blank lines are ignored
    case|<name>|<arg0>|<arg1>|...
    expect_<tag>|<value>

A `case` starts a new case and every following `expect_*` line belongs to it until the
next `case`.  Values never contain `|`; arrays are encoded as
`shape=...;dtype=...;strides=...;flags=...` in later steps.

This module is deliberately dependency-free so Step 01+ tests can use it unchanged.
"""

from std.math import abs, sqrt
from std.pathlib import Path


def parse_int_list(text: String) raises -> List[Int]:
    """Parse a ``(2, 3)`` / ``2,3`` / ``()`` shape spelling."""
    var result = List[Int]()
    var trimmed = String(String(text).strip())
    if trimmed.startswith("("):
        var without_open = String(trimmed[byte=1:])
        trimmed = without_open
    var length = trimmed.byte_length()
    if length > 0:
        var tail = String(trimmed[byte=length - 1 :])
        if tail == ")":
            var without_close = String(trimmed[byte=0 : length - 1])
            trimmed = without_close
            length -= 1
    if length == 0:
        return result^
    for raw in trimmed.split(","):
        result.append(Int(String(String(raw).strip())))
    return result^


def parse_decimal(text: String) raises -> Float64:
    """Parse a plain decimal float (``-1.25e-12``), independent of libc."""
    var source = String(String(text).strip())
    var length = source.byte_length()
    var index = 0
    var sign = 1.0
    if index < length:
        var first = ord(source[byte=index])
        if first == 45:  # '-'
            sign = -1.0
            index += 1
        elif first == 43:  # '+'
            index += 1
    var mantissa = 0.0
    var digits = 0
    while index < length:
        var c = ord(source[byte=index])
        if c < 48 or c > 57:
            break
        mantissa = mantissa * 10.0 + Float64(c - 48)
        index += 1
    if index < length and ord(source[byte=index]) == 46:  # '.'
        index += 1
        while index < length:
            var c = ord(source[byte=index])
            if c < 48 or c > 57:
                break
            mantissa = mantissa * 10.0 + Float64(c - 48)
            digits += 1
            index += 1
    var exponent = 0
    if index < length:
        var marker = ord(source[byte=index])
        if marker == 101 or marker == 69:  # 'e' / 'E'
            index += 1
            var exponent_sign = 1
            if index < length:
                var c = ord(source[byte=index])
                if c == 45:
                    exponent_sign = -1
                    index += 1
                elif c == 43:
                    index += 1
            while index < length:
                var c = ord(source[byte=index])
                if c < 48 or c > 57:
                    break
                exponent = exponent * 10 + (c - 48)
                index += 1
            exponent *= exponent_sign
    var scale = 1.0
    var steps = digits - exponent
    if steps > 0:
        for _ in range(steps):
            scale *= 10.0
        mantissa /= scale
    elif steps < 0:
        for _ in range(-steps):
            scale *= 10.0
        mantissa *= scale
    return sign * mantissa


struct CloseExpectation(Movable):
    """One parsed ``expect_close`` line.

    Grammar: ``expect_close|<dtype>|<shape>|<rtol>|<atol>|<hex>``.  ``hex`` is
    the raw little-endian payload in logical C order (the same codec as the
    Step 14 ``dtype:shape:hex`` tokens).
    """

    var dtype: String
    var shape: List[Int]
    var rtol: Float64
    var atol: Float64
    var payload: String

    def __init__(
        out self,
        dtype: String,
        shape: List[Int],
        rtol: Float64,
        atol: Float64,
        payload: String,
    ):
        self.dtype = dtype
        self.shape = shape.copy()
        self.rtol = rtol
        self.atol = atol
        self.payload = payload

    def count(self) -> Int:
        var total = 1
        for dim in self.shape:
            total *= dim
        return total


def close_matches(
    imm actual: List[Float64],
    imm expected: List[Float64],
    rtol: Float64,
    atol: Float64,
) -> Bool:
    """Relative-RMS comparison with an absolute floor and a 100x outlier gate.

    NaNs must match position for position (the ``kaiser`` tail relies on it).
    Complex values are compared as interleaved re/im entries.
    """
    var count = len(expected)
    if len(actual) != count:
        return False
    if count == 0:
        return True
    var max_ref = 0.0
    var sum_ref2 = 0.0
    var sum_diff2 = 0.0
    var max_diff = 0.0
    for i in range(count):
        var want = expected[i]
        var got = actual[i]
        var want_nan = want != want
        var got_nan = got != got
        if want_nan or got_nan:
            if want_nan != got_nan:
                return False
            continue
        var magnitude = abs(want)
        if magnitude > max_ref:
            max_ref = magnitude
        sum_ref2 += want * want
        var difference = got - want
        var error = abs(difference)
        sum_diff2 += difference * difference
        if error > max_diff:
            max_diff = error
    var limit = atol + rtol * max_ref
    if max_diff > 100.0 * limit:
        return False
    var rms_ref = sqrt(sum_ref2 / Float64(count))
    var rms_error = sqrt(sum_diff2 / Float64(count))
    return rms_error <= atol + rtol * rms_ref


struct FixtureCase(Movable):
    """One fixture case with its arguments and raw expectation lines."""

    var name: String
    var args: List[String]
    var expects: List[String]

    def __init__(out self, name: String):
        self.name = name
        self.args = List[String]()
        self.expects = List[String]()

    def arg(self, index: Int) -> String:
        """Return argument `index`, or an empty string if it is absent."""
        if index < 0 or index >= len(self.args):
            return String()
        return self.args[index]

    def arg_is(self, index: Int, value: String) -> Bool:
        if index < 0 or index >= len(self.args):
            return False
        return self.args[index] == value

    def expect_value(self, tag: String) raises -> String:
        """Return the value of the first `expect_<tag>|value` line."""
        for line in self.expects:
            var parts = line.split("|")
            if len(parts) >= 2 and String(parts[0]).strip() == tag:
                return String(parts[1])
        raise Error(String("fixture case '", self.name, "' has no ", tag))

    def expect_int(self, tag: String) raises -> Int:
        return Int(self.expect_value(tag))

    def expect_bool(self, tag: String) raises -> Bool:
        var value = self.expect_value(tag)
        if value == "true" or value == "True" or value == "1":
            return True
        if value == "false" or value == "False" or value == "0":
            return False
        raise Error(
            String(
                "fixture case '",
                self.name,
                "': ",
                tag,
                " is not a bool: ",
                value,
            )
        )

    def expect_count(self, tag: String) -> Int:
        var count = 0
        for line in self.expects:
            var parts = line.split("|")
            if len(parts) >= 1 and String(parts[0]).strip() == tag:
                count += 1
        return count

    def expect_close(self, tag: String) raises -> CloseExpectation:
        """Parse the first ``expect_close|<dtype>|<shape>|<rtol>|<atol>|<hex>``."""
        for line in self.expects:
            var parts = line.split("|")
            if len(parts) >= 6 and String(parts[0]).strip() == tag:
                return CloseExpectation(
                    String(String(parts[1]).strip()),
                    parse_int_list(String(parts[2])),
                    parse_decimal(String(parts[3])),
                    parse_decimal(String(parts[4])),
                    String(String(parts[5]).strip()),
                )
        raise Error(String("fixture case '", self.name, "' has no ", tag))


struct FixtureFile(Movable):
    """Parsed fixture file: an ordered list of cases."""

    var cases: List[FixtureCase]

    def __init__(out self):
        self.cases = List[FixtureCase]()

    def find(self, name: String) -> Int:
        """Index of the first case with this name, or -1."""
        for i in range(len(self.cases)):
            if self.cases[i].name == name:
                return i
        return -1

    def find_single(self, name: String, a0: String) -> Int:
        for i in range(len(self.cases)):
            if self.cases[i].name == name and self.cases[i].arg_is(0, a0):
                return i
        return -1

    def find_pair(self, name: String, a0: String, a1: String) -> Int:
        for i in range(len(self.cases)):
            if (
                self.cases[i].name == name
                and self.cases[i].arg_is(0, a0)
                and self.cases[i].arg_is(1, a1)
            ):
                return i
        return -1

    def find_triple(
        self, name: String, a0: String, a1: String, a2: String
    ) -> Int:
        for i in range(len(self.cases)):
            if (
                self.cases[i].name == name
                and self.cases[i].arg_is(0, a0)
                and self.cases[i].arg_is(1, a1)
                and self.cases[i].arg_is(2, a2)
            ):
                return i
        return -1


def parse_fixtures(text: String) raises -> FixtureFile:
    """Parse fixture text into cases. Raises on malformed input."""
    var result = FixtureFile()
    var current = -1

    for raw in text.splitlines():
        var line = String(String(raw).strip())
        if line.byte_length() == 0:
            continue
        if line.startswith("#"):
            continue

        var parts = line.split("|")
        if len(parts) == 0:
            continue
        var tag = String(String(parts[0]).strip())

        if tag == "case":
            if len(parts) < 2:
                raise Error(String("fixture: 'case' needs a name: ", line))
            var name = String(String(parts[1]).strip())
            result.cases.append(FixtureCase(name))
            current = len(result.cases) - 1
            for i in range(2, len(parts)):
                result.cases[current].args.append(
                    String(String(parts[i]).strip())
                )
        elif tag.startswith("expect_"):
            if current < 0:
                raise Error(
                    String("fixture: expectation before any case: ", line)
                )
            # Keep the raw line so expectations that intentionally end in
            # whitespace (NumPy broadcast messages) stay exact.
            result.cases[current].expects.append(String(raw))
        else:
            raise Error(String("fixture: unknown line: ", line))

    return result^


def load_fixtures(path: String) raises -> FixtureFile:
    """Read and parse a fixture file from disk."""
    var file = Path(path)
    return parse_fixtures(file.read_text())
