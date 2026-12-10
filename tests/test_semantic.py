from __future__ import annotations

import unittest
from pathlib import Path

from lumina.parser import parse
from lumina.semantic import SemanticError, analyze


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "semantic"


class SemanticTests(unittest.TestCase):
    def test_string_character_indexing_is_readable_char(self) -> None:
        analyze(
            parse(
                'fn main() -> void { string text = "Lumina"; char c = text[1]; println(c); }'
            )
        )

    def test_string_character_mutation_is_rejected(self) -> None:
        with self.assertRaisesRegex(
            SemanticError, "cannot modify characters in a string"
        ):
            analyze(
                parse(
                    'fn main() -> void { string text = "Lumina"; text[0] = \'X\'; }'
                )
            )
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

    def test_ternary_checks_condition_branches_and_reference_types(self) -> None:
        analyze(
            parse(
                """
                class Base {}
                class First extends Base {}
                class Second extends Base {}
                fn main() -> void {
                    bool choose = true;
                    Base value = choose ? new First() : new Second();
                    string text = choose ? null : "available";
                }
                """
            )
        )
        cases = (
            ("fn main() -> void { int value = 1 ? 2 : 3; }", "ternary condition"),
            (
                'fn main() -> void { int value = true ? 2 : "three"; }',
                "ternary expression",
            ),
        )
        for source, context in cases:
            with self.subTest(context=context):
                with self.assertRaises(SemanticError) as raised:
                    analyze(parse(source))
                self.assertIn("SEM001", str(raised.exception))
                self.assertIn(context, str(raised.exception))
                self.assertIsNotNone(raised.exception.line)
                self.assertIsNotNone(raised.exception.column)

    def test_ternary_definite_assignment_requires_both_branches(self) -> None:
        analyze(
            parse(
                "fn main() -> void { bool choose = true; int value; "
                "int result = choose ? (value = 1) : (value = 2); "
                "println(value, result); }"
            )
        )
        with self.assertRaisesRegex(
            SemanticError, "SEM010: variable 'value' may be uninitialized"
        ):
            analyze(
                parse(
                    "fn main() -> void { bool choose = true; int value; "
                    "int result = choose ? (value = 1) : 2; println(value); }"
                )
            )

    def test_explicit_casts_accept_compatible_types_and_reject_invalid_types(self) -> None:
        analyze(
            parse(
                "class Base {} class Child extends Base {} "
                "fn main() -> void { int number = int(\"4\"); "
                "float decimal = float(number); Base base = new Child(); "
                "Child child = cast<Child>(base); println(decimal, child); }"
            )
        )
        invalid_sources = (
            "fn main() -> void { int value = int(new Missing()); }",
            "fn main() -> void { char value = char(true); }",
            (
                "class First {} class Second {} "
                "fn main() -> void { First value = new First(); "
                "Second other = cast<Second>(value); }"
            ),
        )
        for source in invalid_sources:
            with self.subTest(source=source):
                with self.assertRaises(SemanticError):
                    analyze(parse(source))

    def test_del_rejects_later_use_and_allows_same_scope_redeclaration(self) -> None:
        analyze(
            parse(
                "class Node {} "
                "fn preserve(Node root) -> Node { Node saved = root; "
                "del root; return saved; } "
                "fn main() -> void { int value = 1; del value; "
                "int value = 2; println(value); }"
            )
        )
        with self.assertRaisesRegex(
            SemanticError, "SEM002: variable 'value' has been deleted"
        ):
            analyze(
                parse(
                    "fn main() -> void { int value = 1; del value; "
                    "println(value); }"
                )
            )
        with self.assertRaisesRegex(
            SemanticError, "SEM002: variable 'value' has been deleted"
        ):
            analyze(
                parse(
                    "fn main() -> void { bool remove = true; int value = 1; "
                    "if (remove) del value; println(value); }"
                )
            )
        with self.assertRaisesRegex(
            SemanticError, "SEM003: cannot delete const variable 'value'"
        ):
            analyze(
                parse("fn main() -> void { const int value = 1; del value; }")
            )

    def test_del_supports_global_redeclaration_and_rejects_deleted_global_use(
        self,
    ) -> None:
        analyze(
            parse(
                "int value = 1; del value; int value = 2; "
                "fn main() -> void { println(value); }"
            )
        )
        with self.assertRaisesRegex(
            SemanticError, "SEM002: variable 'value' has been deleted"
        ):
            analyze(
                parse(
                    "int value = 1; del value; "
                    "fn main() -> void { println(value); }"
                )
            )

    def test_switch_validates_case_types_constants_and_duplicates(self) -> None:
        analyze(
            parse(
                "const int selected = 2; fn main() -> void { "
                "switch (selected) { case 1 + 1: break; "
                "case 3: break; default: break; } }"
            )
        )
        cases = (
            (
                'fn main() -> void { switch (1) { case "one": break; } }',
                "matching comparable type",
            ),
            (
                "fn main() -> void { switch (1) { case 1: break; "
                "case 1 + 0: break; } }",
                "duplicate switch case value",
            ),
            (
                "fn main() -> void { int value = 1; "
                "switch (value) { case value: break; } }",
                "compile-time constant",
            ),
            (
                "fn main() -> void { switch (1) { default: break; "
                "default: break; } }",
                "only one default case",
            ),
        )
        for source, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaises(SemanticError) as raised:
                    analyze(parse(source))
                self.assertIn(expected, str(raised.exception))

    def test_semantic_diagnostics_include_source_locations(self) -> None:
        with self.assertRaises(SemanticError) as raised:
            analyze(parse("fn main() -> void {\n    println(missing);\n}"))
        self.assertEqual((raised.exception.line, raised.exception.column), (2, 13))
        self.assertTrue(str(raised.exception).startswith("2:13: SEM002:"))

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
                "1:48: SEM002: undeclared variable 'value'",
            ),
            "break outside loop": (
                "fn main() -> void { break; }",
                "1:21: SEM008: break is only valid inside a loop or switch",
            ),
        }
        for label, (source, expected) in cases.items():
            with self.subTest(label=label):
                with self.assertRaises(SemanticError) as raised:
                    analyze(parse(source))
                self.assertEqual(str(raised.exception), expected)


if __name__ == "__main__":
    unittest.main()
