from __future__ import annotations

import unittest
from pathlib import Path

from lumina.ast import BinaryExpr, ImportDecl, VarDecl, format_ast
from lumina.lexer import LexError, Lexer, TokenType, format_tokens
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

    def test_parses_top_level_module_imports(self) -> None:
        program = parse("import math; import string;")
        self.assertEqual(
            [declaration.module_name for declaration in program.declarations],
            ["math", "string"],
        )
        self.assertTrue(all(isinstance(item, ImportDecl) for item in program.declarations))
        with self.assertRaisesRegex(ParseError, "imports must appear before declarations"):
            parse("fn main() -> void {} import math;")

    def test_parses_all_example_programs(self) -> None:
        for path in (ROOT / "examples").glob("*.lum"):
            with self.subTest(path=path.name):
                parse(path.read_text(encoding="utf-8"))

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
