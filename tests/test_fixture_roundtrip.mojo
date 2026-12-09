"""Step 00 gate: parse the NumPy 2.5.5 fixture file and verify every seeded value.

These tests do not implement dtype logic yet (Step 01 does); they prove that the fixture
pipeline is complete and trustworthy end to end.
"""

from std.testing import assert_equal, assert_true, TestSuite

from fixture_io import FixtureFile, load_fixtures, parse_fixtures

comptime FIXTURE_PATH = "tests/fixtures/step00.txt"


def test_case_count() raises:
    var fx = load_fixtures(FIXTURE_PATH)
    assert_equal(len(fx.cases), 10)


def test_promotion_int8_uint8() raises:
    var fx = load_fixtures(FIXTURE_PATH)
    var i = fx.find_pair("promote", "int8", "uint8")
    assert_true(i >= 0)
    assert_equal(fx.cases[i].expect_value("expect_dtype"), "int16")


def test_promotion_int32_float32() raises:
    var fx = load_fixtures(FIXTURE_PATH)
    var i = fx.find_pair("promote", "int32", "float32")
    assert_true(i >= 0)
    assert_equal(fx.cases[i].expect_value("expect_dtype"), "float64")


def test_promotion_uint64_int8() raises:
    var fx = load_fixtures(FIXTURE_PATH)
    var i = fx.find_pair("promote", "uint64", "int8")
    assert_true(i >= 0)
    assert_equal(fx.cases[i].expect_value("expect_dtype"), "float64")


def test_promotion_float16_float64() raises:
    var fx = load_fixtures(FIXTURE_PATH)
    var i = fx.find_pair("promote", "float16", "float64")
    assert_true(i >= 0)
    assert_equal(fx.cases[i].expect_value("expect_dtype"), "float64")


def test_promotion_complex64_float64() raises:
    var fx = load_fixtures(FIXTURE_PATH)
    var i = fx.find_pair("promote", "complex64", "float64")
    assert_true(i >= 0)
    assert_equal(fx.cases[i].expect_value("expect_dtype"), "complex128")


def test_can_cast_safe_true() raises:
    var fx = load_fixtures(FIXTURE_PATH)
    var i = fx.find_triple("can_cast", "int32", "float64", "safe")
    assert_true(i >= 0)
    assert_true(fx.cases[i].expect_bool("expect_bool"))


def test_can_cast_safe_false() raises:
    var fx = load_fixtures(FIXTURE_PATH)
    var i = fx.find_triple("can_cast", "int32", "float32", "safe")
    assert_true(i >= 0)
    assert_true(not fx.cases[i].expect_bool("expect_bool"))


def test_can_cast_unsafe_true() raises:
    var fx = load_fixtures(FIXTURE_PATH)
    var i = fx.find_triple("can_cast", "float64", "int32", "unsafe")
    assert_true(i >= 0)
    assert_true(fx.cases[i].expect_bool("expect_bool"))


def test_describe_bool() raises:
    var fx = load_fixtures(FIXTURE_PATH)
    var i = fx.find_single("describe", "bool")
    assert_true(i >= 0)
    assert_equal(fx.cases[i].expect_int("expect_itemsize"), 1)
    assert_equal(fx.cases[i].expect_int("expect_alignment"), 1)
    assert_equal(fx.cases[i].expect_value("expect_kind"), "b")
    assert_equal(fx.cases[i].expect_value("expect_name"), "bool")


def test_describe_complex128() raises:
    var fx = load_fixtures(FIXTURE_PATH)
    var i = fx.find_single("describe", "complex128")
    assert_true(i >= 0)
    assert_equal(fx.cases[i].expect_int("expect_itemsize"), 16)
    assert_equal(fx.cases[i].expect_int("expect_alignment"), 8)
    assert_equal(fx.cases[i].expect_value("expect_kind"), "c")
    assert_equal(fx.cases[i].expect_value("expect_name"), "complex128")


def test_inline_parse_and_comments() raises:
    var fx = parse_fixtures(
        String(
            "# header\n",
            "case|promote|int8|uint8\n",
            "\n",
            "expect_dtype|int16\n",
            "case|describe|bool\n",
            "expect_itemsize|1\n",
        )
    )
    assert_equal(len(fx.cases), 2)
    assert_equal(fx.cases[0].name, "promote")
    assert_equal(fx.cases[0].arg(0), "int8")
    assert_equal(fx.cases[0].expect_value("expect_dtype"), "int16")
    assert_equal(fx.cases[1].name, "describe")
    assert_equal(fx.cases[1].expect_count("expect_itemsize"), 1)


def test_malformed_expectation_raises() raises:
    var raised = False
    try:
        var bad = parse_fixtures(String("expect_dtype|int16\n"))
        _ = bad
    except:
        raised = True
    assert_true(raised)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
