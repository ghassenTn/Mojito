"""Step 00 smoke tests: package imports and toolchain sanity."""

from std.testing import assert_equal, assert_true, TestSuite

from mojito import ABI_VERSION, MAXDIMS, ORACLE_NUMPY_VERSION, VERSION


def test_package_constants() raises:
    assert_equal(VERSION, "1.1.0")
    assert_equal(ORACLE_NUMPY_VERSION, "2.5.5")
    assert_equal(MAXDIMS, 64)
    assert_equal(ABI_VERSION, 1)


def test_integer_semantics() raises:
    # Phase-1 verified: floor division, divisor-signed remainder, wrapping overflow.
    assert_equal(7 // 2, 3)
    assert_equal(-7 // 2, -4)
    assert_equal(7 % -2, -1)
    assert_equal(-7 % 2, 1)
    assert_equal(Int8(127) + Int8(1), Int8(-128))


def test_string_and_list() raises:
    var parts = String("case|promote|int8").split("|")
    assert_equal(len(parts), 3)
    assert_equal(String(parts[1]), "promote")
    var values = List[Int]()
    values.append(3)
    values.append(4)
    assert_equal(len(values), 2)
    assert_equal(values[0] + values[1], 7)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
