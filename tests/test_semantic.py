from __future__ import annotations

import unittest
from pathlib import Path

from lumina.parser import parse
from lumina.semantic import SemanticError, analyze


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "semantic"


class SemanticTests(unittest.TestCase):
    def test_existing_and_phase_two_valid_programs_type_check(self) -> None:
        paths = [
            ROOT / "examples" / filename
            for filename in (
                "basics.lum",
                "factorial.lum",
                "fibonacci.lum",
                "input_output.lum",
                "loops.lum",
                "precedence.lum",
            )
        ]
        paths.append(EXAMPLES / "valid.lum")
        for path in paths:
            with self.subTest(path=path.name):
                analyze(parse(path.read_text(encoding="utf-8")))

    def test_string_and_char_literals_keep_distinct_static_types(self) -> None:
        source = """
        fn takesString(string value) -> void {}
        fn main() -> void {
            takesString("x");
            char value = 'x';
        }
        """
        analyze(parse(source))

    def test_return_analysis_and_literal_types(self) -> None:
        analyze(
            parse(
                """
                fn choose(bool enabled) -> int {
                    if (enabled) { return 1; } else { return 2; }
                }
                fn main() -> void {
                    string singleCharacterString = "x";
                    char singleCharacter = 'x';
                    println(choose(true), singleCharacterString, singleCharacter);
                }
                """
            )
        )
        with self.assertRaisesRegex(
            SemanticError,
            "SEM001: type mismatch in initializer for 'value': expected string, got char",
        ):
            analyze(parse("fn main() -> void { string value = 'x'; }"))

    def test_definite_assignment_merges_control_flow(self) -> None:
        analyze(
            parse(
                """
                fn main() -> void {
                    bool ready = true;
                    int value;
                    if (ready) { value = 1; } else { value = 2; }
                    println(value);
                }
                """
            )
        )
        cases = [
            (
                "fn main() -> void { int value; println(value); }",
                "variable 'value' may be uninitialized",
            ),
            (
                "fn main() -> void { bool ready = true; int value; "
                "if (ready) { value = 1; } println(value); }",
                "variable 'value' may be uninitialized",
            ),
            (
                "fn main() -> void { int value; while (true) { value = 1; } "
                "println(value); }",
                "variable 'value' may be uninitialized",
            ),
            (
                "fn main() -> void { int value = value; }",
                "variable 'value' may be uninitialized",
            ),
        ]
        for source, expected_message in cases:
            with self.subTest(source=source):
                with self.assertRaises(SemanticError) as raised:
                    analyze(parse(source))
                self.assertIn("SEM010", str(raised.exception))
                self.assertIn(expected_message, str(raised.exception))

    def test_short_circuit_rhs_does_not_definitely_initialize(self) -> None:
        for operator, initial in (("&&", "false"), ("||", "true")):
            source = (
                "fn main() -> void { bool flag = "
                f"{initial}; int value; flag {operator} ((value = 1) == 1); "
                "println(value); }"
            )
            with self.subTest(operator=operator):
                with self.assertRaisesRegex(
                    SemanticError, "SEM010: variable 'value' may be uninitialized"
                ):
                    analyze(parse(source))

    def test_semantic_diagnostics_include_source_locations(self) -> None:
        with self.assertRaises(SemanticError) as raised:
            analyze(parse("fn main() -> void {\n    println(missing);\n}"))
        self.assertEqual((raised.exception.line, raised.exception.column), (2, 11))
        self.assertTrue(str(raised.exception).startswith("2:11: SEM002:"))

    def test_int_literals_and_constant_arithmetic_obey_signed_64_bit_range(self) -> None:
        analyze(
            parse(
                "fn main() -> void { "
                "int low = -9223372036854775808; "
                "int high = 9223372036854775807; }"
            )
        )
        for source in (
            "fn main() -> void { int value = 9223372036854775808; }",
            "fn main() -> void { int value = -9223372036854775809; }",
            "fn main() -> void { int value = 9223372036854775807 + 1; }",
            "fn main() -> void { int value = -9223372036854775808 - 1; }",
        ):
            with self.subTest(source=source):
                with self.assertRaises(SemanticError) as raised:
                    analyze(parse(source))
                self.assertIn("SEM011", str(raised.exception))

    def test_rejects_expected_semantic_errors(self) -> None:
        error_dir = EXAMPLES / "errors"
        for path in error_dir.glob("*.lum"):
            expected = (error_dir / "expected" / f"{path.stem}.txt").read_text(
                encoding="utf-8"
            ).strip()
            with self.subTest(path=path.name):
                with self.assertRaises(SemanticError) as raised:
                    analyze(parse(path.read_text(encoding="utf-8")))
                self.assertEqual(str(raised.exception), expected)

    def test_rejects_invalid_scope_and_loop_control(self) -> None:
        cases = {
            "same-scope duplicate": (
                "fn main() -> void { int value = 1; int value = 2; }",
                "1:36: SEM007: duplicate declaration of 'value' in the same scope",
            ),
            "out-of-scope name": (
                "fn main() -> void { { int value = 1; } println(value); }",
                "1:46: SEM002: undeclared variable 'value'",
            ),
            "break outside loop": (
                "fn main() -> void { break; }",
                "1:21: SEM008: break is only valid inside a loop",
            ),
        }
        for label, (source, expected) in cases.items():
            with self.subTest(label=label):
                with self.assertRaises(SemanticError) as raised:
                    analyze(parse(source))
                self.assertEqual(str(raised.exception), expected)


if __name__ == "__main__":
    unittest.main()
