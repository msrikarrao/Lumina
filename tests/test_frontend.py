from __future__ import annotations

import unittest
from pathlib import Path

from lumina.ast import (
    AssignExpr,
    BinaryExpr,
    DecrementExpr,
    DeleteStmt,
    ExprStmt,
    ImportDecl,
    IncrementExpr,
    SwitchStmt,
    TernaryExpr,
    VarDecl,
    VarDeclGroup,
    format_ast,
)
from lumina.lexer import LexError, LexErrors, Lexer, TokenType, format_tokens
from lumina.parser import ParseError, Parser, parse


ROOT = Path(__file__).resolve().parents[1]


class LexerTests(unittest.TestCase):
    def test_tracks_positions_and_skips_both_comment_forms(self) -> None:
        tokens = Lexer("int x; // line\n/* block\ncomment */ true").scan_tokens()
        self.assertEqual(
            [(token.type, token.line, token.column) for token in tokens],
            [
                (TokenType.TYPE_INT, 1, 1),
                (TokenType.IDENTIFIER, 1, 5),
                (TokenType.SEMICOLON, 1, 6),
                (TokenType.TRUE, 3, 12),
                (TokenType.EOF, 3, 16),
            ],
        )

    def test_invalid_characters_and_malformed_literals_report_location(self) -> None:
        with self.assertRaisesRegex(LexError, "1:1: invalid character"):
            Lexer("@").scan_tokens()
        with self.assertRaisesRegex(LexError, "char literal must contain"):
            Lexer("'ab'").scan_tokens()
        with self.assertRaisesRegex(LexError, "unterminated block comment"):
            Lexer("/* unfinished").scan_tokens()

    def test_rejects_malformed_numeric_exponents_and_suffixes_at_literal_start(self) -> None:
        for source in ("1e", "1e+", "1.5e-", "12abc"):
            with self.subTest(source=source):
                with self.assertRaises(LexError) as raised:
                    Lexer(source).scan_tokens()
                self.assertEqual((raised.exception.line, raised.exception.column), (1, 1))

    def test_scans_function_arrow_and_exponent_float(self) -> None:
        tokens = Lexer("fn f() -> float { float x = 1.25e2; }").scan_tokens()
        self.assertIn(TokenType.ARROW, [token.type for token in tokens])
        float_token = next(
            token for token in tokens if token.type is TokenType.FLOAT_LITERAL
        )
        self.assertEqual(float_token.literal, 125.0)

    def test_scans_increment_and_arithmetic_compound_operators(self) -> None:
        tokens = Lexer(
            "i++ total += value i-- total -= value "
            "product *= factor quotient /= divisor remainder %= divisor"
        ).scan_tokens()
        self.assertEqual(
            [token.type for token in tokens[:-1]],
            [
                TokenType.IDENTIFIER,
                TokenType.PLUS_PLUS,
                TokenType.IDENTIFIER,
                TokenType.PLUS_EQUAL,
                TokenType.IDENTIFIER,
                TokenType.IDENTIFIER,
                TokenType.MINUS_MINUS,
                TokenType.IDENTIFIER,
                TokenType.MINUS_EQUAL,
                TokenType.IDENTIFIER,
                TokenType.IDENTIFIER,
                TokenType.STAR_EQUAL,
                TokenType.IDENTIFIER,
                TokenType.IDENTIFIER,
                TokenType.SLASH_EQUAL,
                TokenType.IDENTIFIER,
                TokenType.IDENTIFIER,
                TokenType.PERCENT_EQUAL,
                TokenType.IDENTIFIER,
            ],
        )

    def test_scans_ternary_delimiters(self) -> None:
        tokens = Lexer("flag ? first : second").scan_tokens()
        self.assertEqual(
            [token.type for token in tokens[:-1]],
            [
                TokenType.IDENTIFIER,
                TokenType.QUESTION,
                TokenType.IDENTIFIER,
                TokenType.COLON,
                TokenType.IDENTIFIER,
            ],
        )


class ParserTests(unittest.TestCase):
    def test_precedence_and_associativity(self) -> None:
        program = parse("int x = 1 + 2 * 3 - 4;")
        declaration = program.declarations[0]
        self.assertIsInstance(declaration, VarDecl)
        expression = declaration.initializer
        self.assertIsInstance(expression, BinaryExpr)
        self.assertEqual(expression.operator, "-")
        self.assertEqual(expression.left.operator, "+")
        self.assertEqual(expression.left.right.operator, "*")

    def test_parses_increment_and_add_assign_expressions(self) -> None:
        program = parse(
            "fn main() -> void { int i = 0; i++; int total = 0; total += i; }"
        )
        increment_statement = program.declarations[0].body.statements[1]
        self.assertIsInstance(increment_statement, ExprStmt)
        self.assertIsInstance(increment_statement.expression, IncrementExpr)
        addition_statement = program.declarations[0].body.statements[3]
        self.assertIsInstance(addition_statement, ExprStmt)
        self.assertIsInstance(addition_statement.expression, AssignExpr)
        self.assertIsInstance(addition_statement.expression.value, BinaryExpr)
        self.assertEqual(addition_statement.expression.value.operator, "+")

    def test_parses_decrement_and_subtract_assign_expressions(self) -> None:
        program = parse(
            "fn main() -> void { int i = 1; i--; int total = 4; total -= i; }"
        )
        decrement_statement = program.declarations[0].body.statements[1]
        self.assertIsInstance(decrement_statement, ExprStmt)
        self.assertIsInstance(decrement_statement.expression, DecrementExpr)
        subtraction_statement = program.declarations[0].body.statements[3]
        self.assertIsInstance(subtraction_statement, ExprStmt)
        self.assertIsInstance(subtraction_statement.expression, AssignExpr)
        self.assertIsInstance(subtraction_statement.expression.value, BinaryExpr)
        self.assertEqual(subtraction_statement.expression.value.operator, "-")

    def test_parses_multiply_divide_and_remainder_assignments(self) -> None:
        program = parse(
            "fn main() -> void { "
            "int value = 12; value *= 2; value /= 3; value %= 5; }"
        )
        statements = program.declarations[0].body.statements
        operators = [
            statement.expression.value.operator
            for statement in statements[1:]
        ]
        self.assertEqual(operators, ["*", "/", "%"])

    def test_parses_ternary_precedence_and_nested_branches(self) -> None:
        program = parse(
            "bool flag = true; int value = flag || false ? 1 : "
            "flag ? 2 : 3;"
        )
        expression = program.declarations[1].initializer
        self.assertIsInstance(expression, TernaryExpr)
        self.assertIsInstance(expression.condition, BinaryExpr)
        self.assertEqual(expression.condition.operator, "||")
        self.assertIsInstance(expression.false_branch, TernaryExpr)

    def test_parses_multiple_class_fields_with_one_type(self) -> None:
        program = parse(
            "class Node { public int value; public Node left, right; }"
        )
        fields = program.declarations[0].fields
        self.assertEqual([field.name for field in fields], ["value", "left", "right"])
        self.assertEqual(
            [field.type_ref.name for field in fields], ["int", "Node", "Node"]
        )

    def test_parses_del_statement(self) -> None:
        program = parse("fn main() -> void { int value = 1; del value; }")
        statement = program.declarations[0].body.statements[1]
        self.assertIsInstance(statement, DeleteStmt)
        self.assertEqual(statement.name, "value")

    def test_parses_switch_cases_and_default(self) -> None:
        program = parse(
            "fn main() -> void { switch (2) { case 1: break; "
            "case 1 + 1: println(2); default: break; } }"
        )
        statement = program.declarations[0].body.statements[0]
        self.assertIsInstance(statement, SwitchStmt)
        self.assertEqual(len(statement.cases), 3)
        self.assertIsNone(statement.cases[2].value)

    def test_parses_multiple_local_declarations(self) -> None:
        program = parse("fn main() -> void { int first, second; }")
        declaration = program.declarations[0].body.statements[0]
        self.assertIsInstance(declaration, VarDeclGroup)
        self.assertEqual(
            [item.name for item in declaration.declarations], ["first", "second"]
        )

    def test_parses_top_level_module_imports(self) -> None:
        program = parse("import math; import String;")
        self.assertEqual(
            [declaration.module_name for declaration in program.declarations],
            ["math", "String"],
        )
        self.assertTrue(all(isinstance(item, ImportDecl) for item in program.declarations))
        with self.assertRaisesRegex(ParseError, "imports must appear before declarations"):
            parse("fn main() -> void {} import math;")

    def test_parses_all_example_programs(self) -> None:
        for path in (ROOT / "examples").glob("*.lum"):
            if path.name == "lex_error_test.lum":
                continue
            with self.subTest(path=path.name):
                parse(path.read_text(encoding="utf-8"))

    def test_lex_error_example_reports_its_invalid_characters(self) -> None:
        path = ROOT / "examples" / "lex_error_test.lum"
        with self.assertRaises(LexErrors) as raised:
            Lexer(path.read_text(encoding="utf-8")).scan_tokens()
        self.assertEqual(
            [(error.line, error.column) for error in raised.exception.errors],
            [(2, 13), (3, 13)],
        )

    def test_expected_precedence_dumps_match(self) -> None:
        source = (ROOT / "examples" / "precedence.lum").read_text(encoding="utf-8")
        tokens = Lexer(source).scan_tokens()
        expected_tokens = (
            ROOT / "examples" / "expected" / "precedence.tokens.txt"
        ).read_text(encoding="utf-8").rstrip()
        self.assertEqual(format_tokens(tokens), expected_tokens)
        expected_ast = (
            ROOT / "examples" / "expected" / "precedence.ast.txt"
        ).read_text(encoding="utf-8").rstrip()
        self.assertEqual(format_ast(Parser(tokens).parse()), expected_ast)

    def test_reports_syntax_errors_at_unexpected_token(self) -> None:
        with self.assertRaisesRegex(ParseError, "expected ';' after declaration"):
            parse("int x = 1")

    def test_ast_nodes_retain_source_positions_without_changing_tree_dump(self) -> None:
        declaration = parse("int value = 1;").declarations[0]
        self.assertEqual((declaration.line, declaration.column), (1, 1))
        self.assertEqual(
            (declaration.initializer.line, declaration.initializer.column), (1, 13)
        )


if __name__ == "__main__":
    unittest.main()
