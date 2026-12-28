from __future__ import annotations

import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lumina.cache import _CACHE_MAGIC, _CACHE_VERSION, cache_path, load_cached_program
from lumina.cli import main
from lumina.diagnostics import format_diagnostic
from lumina.lexer import LexError, Lexer
from lumina.parser import ParseError
from lumina.repl import ReplSession, _eof_token, run_repl
from lumina.semantic import SemanticError, SemanticErrors
from lumina.vm import LuminaRuntimeError


class BytecodeCacheTests(unittest.TestCase):
    def test_cli_writes_and_loads_cached_bytecode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "main.lum"
            source_path.write_text(
                'fn main() -> void { println("cached"); }', encoding="utf-8"
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path)]), 0)
            self.assertEqual(output.getvalue(), "cached\n")
            self.assertTrue(cache_path(source_path).is_file())
            self.assertIsNotNone(load_cached_program(source_path))

            output = io.StringIO()
            with patch("lumina.cli.compile_program", side_effect=AssertionError):
                with contextlib.redirect_stdout(output):
                    self.assertEqual(main([str(source_path)]), 0)
            self.assertEqual(output.getvalue(), "cached\n")

    def test_cache_writes_binary_format_and_preserves_bytecode_flag(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "main.lum"
            source_path.write_text(
                'fn main() -> void { print("hi "); println("lum"); }', encoding="utf-8"
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path)]), 0)
            self.assertEqual(output.getvalue(), "hi lum\n")
            raw = cache_path(source_path).read_bytes()
            magic, version, _ = struct.unpack_from(">4sII", raw, 0)
            self.assertEqual(magic, _CACHE_MAGIC)
            self.assertEqual(version, _CACHE_VERSION)

            bytecode_output = io.StringIO()
            with patch("lumina.cli.compile_program", side_effect=AssertionError):
                with contextlib.redirect_stdout(bytecode_output):
                    self.assertEqual(main(["--bytecode", str(source_path), "--no-color"]), 0)
            self.assertIn("=== bytecode:", bytecode_output.getvalue())
            self.assertIn("Constants:", bytecode_output.getvalue())
            self.assertIn("Chunk main", bytecode_output.getvalue())

    def test_cache_format_version_magic_and_corruption_invalidate_bytecode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "main.lum"
            source_path.write_text("fn main() -> void {}", encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path)]), 0)
            artifact_path = cache_path(source_path)
            raw = artifact_path.read_bytes()

            bad_version = raw[:4] + struct.pack(">I", _CACHE_VERSION - 1) + raw[8:]
            artifact_path.write_bytes(bad_version)
            self.assertIsNone(load_cached_program(source_path))

            artifact_path.write_bytes(b"NOPE" + raw[4:])
            self.assertIsNone(load_cached_program(source_path))

            artifact_path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))
            self.assertIsNone(load_cached_program(source_path))

            artifact_path.write_bytes(raw[:10])
            self.assertIsNone(load_cached_program(source_path))

            artifact_path.write_bytes(raw + b"\x00")
            self.assertIsNone(load_cached_program(source_path))

            artifact_path.write_text(json.dumps({"format": "lumina-bytecode", "version": 2}), encoding="utf-8")
            self.assertIsNone(load_cached_program(source_path))

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path)]), 0)
            self.assertTrue(cache_path(source_path).read_bytes().startswith(_CACHE_MAGIC))

    def test_cache_round_trips_to_chars_and_explicit_casts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "chars_casts.lum"
            source_path.write_text(
                """
                import String;
                import array;
                fn main() -> void {
                    const char[] chars = String.toChars("Lum");
                    const int code = int(char(65));
                    float ratio = float(int(3.9));
                    char picked = array.len(chars) > 0 ? chars[0] : 'x';
                    switch (picked) {
                        case 'L': print(string(picked)); break;
                        default: print("?");
                    }
                    println(code, ratio, cast<char>(66), array.len(String.toChars("")));
                }
                """,
                encoding="utf-8",
            )
            first = io.StringIO()
            with contextlib.redirect_stdout(first):
                self.assertEqual(main([str(source_path)]), 0)
            self.assertEqual(first.getvalue(), "L65 3.0 B 0\n")
            self.assertTrue(cache_path(source_path).read_bytes().startswith(_CACHE_MAGIC))

            second = io.StringIO()
            with patch("lumina.cli.compile_program", side_effect=AssertionError):
                with contextlib.redirect_stdout(second):
                    self.assertEqual(main([str(source_path)]), 0)
            self.assertEqual(second.getvalue(), "L65 3.0 B 0\n")

            bytecode_output = io.StringIO()
            with patch("lumina.cli.compile_program", side_effect=AssertionError):
                with contextlib.redirect_stdout(bytecode_output):
                    self.assertEqual(main(["--bytecode", str(source_path), "--no-color"]), 0)
            self.assertIn("STRING_TO_CHARS", bytecode_output.getvalue())
            self.assertIn("CAST", bytecode_output.getvalue())

    def test_import_changes_invalidate_cache_and_recompile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            imported_path = root / "helper.lum"
            imported_path.write_text(
                "fn value() -> int { return 1; }", encoding="utf-8"
            )
            source_path = root / "main.lum"
            source_path.write_text(
                "import helper; "
                "fn main() -> void { println(helper.value()); }",
                encoding="utf-8",
            )

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path)]), 0)
            self.assertEqual(output.getvalue(), "1\n")
            self.assertIsNotNone(load_cached_program(source_path))
            imported_path.write_text(
                "fn value() -> int { return 2; }", encoding="utf-8"
            )
            self.assertIsNone(load_cached_program(source_path))

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path)]), 0)
            self.assertEqual(output.getvalue(), "2\n")
            self.assertIsNotNone(load_cached_program(source_path))

            source_path.write_text(
                "import helper; "
                "fn main() -> void { println(helper.value() + 1); }",
                encoding="utf-8",
            )
            self.assertIsNone(load_cached_program(source_path))


class ReplSessionTests(unittest.TestCase):
    def test_bindings_and_imports_persist_across_submissions(self) -> None:
        output = io.StringIO()
        session = ReplSession(stdout=output)
        session.submit("import math;")
        session.submit("const int base = 40;")
        session.submit("println(base + 2);")
        session.submit("println(math.abs(-base));")
        self.assertEqual(output.getvalue(), "42\n40\n")

    def test_const_reassignment_is_rejected_across_submissions(self) -> None:
        session = ReplSession(stdout=io.StringIO())
        session.submit("const int fixed = 1;")
        with self.assertRaises(SemanticErrors):
            session.submit("fixed = 2;")

    def test_cli_starts_repl_without_a_source_path(self) -> None:
        with patch("lumina.cli.run_repl", return_value=0) as start_repl:
            self.assertEqual(main([]), 0)
            self.assertEqual(main(["--repl"]), 0)
        self.assertEqual(start_repl.call_count, 2)

    def test_repl_reports_exact_caret_columns_and_recovers(self) -> None:
        output = io.StringIO()
        errors = io.StringIO()
        commands = io.StringIO(
            "const int x = 1;\n"
            "del x;\n"
            "println(1 / 0); // divide\n"
            "fn broken() -> { }\n"
            "println(x + 4); // still alive\n"
            ":quit\n"
        )
        self.assertEqual(run_repl(stdin=commands, stdout=output, stderr=errors), 0)
        error_text = errors.getvalue()
        self.assertIn("<repl>:1:1: error[SEM003]: cannot delete const variable 'x'", error_text)
        self.assertIn("<repl>:1:11: error: division by zero", error_text)
        self.assertIn("1 | println(1 / 0); // divide\n              ^", error_text)
        self.assertIn("<repl>:1:16: error: expected data type", error_text)
        self.assertIn("5\n", output.getvalue())

    def test_repl_eof_with_incomplete_lex_error_does_not_crash(self) -> None:
        output = io.StringIO()
        errors = io.StringIO()
        commands = io.StringIO('if (true) { string s = "unterminated\n')
        self.assertEqual(run_repl(stdin=commands, stdout=output, stderr=errors), 0)
        self.assertIn("newline in string literal", errors.getvalue())
        self.assertIn("^^^^^^^^^^^^^", errors.getvalue())
        token = _eof_token('if (true) { "unterminated')
        self.assertEqual((token.line, token.column), (1, 26))

    def test_repl_preserves_oop_and_constructor_only_this_errors(self) -> None:
        session = ReplSession(stdout=io.StringIO())
        session.submit(
            """
            class Counter {
                private int value;
                public Counter(int start) { this.value = start; }
                public fn get() -> int { return value; }
            }
            """
        )
        with self.assertRaises(SemanticErrors) as raised:
            session.submit(
                """
                class Bad {
                    private int value;
                    public fn read() -> int { return this.value; }
                }
                """
            )
        self.assertIn("only valid inside a constructor", str(raised.exception))

    def test_diagnostics_handle_none_end_spans_tabs_and_trailing_newline(self) -> None:
        err = SemanticError("SEM002", "missing", 1, 2, None, None)
        err.end_line = None
        err.end_column = None
        rendered = format_diagnostic(Path("sample.lum"), "\tfoo\n", err)
        self.assertIn("1 |     foo", rendered)
        self.assertIn("        ^", rendered)

        eof_err = ParseError("expected ';'", Lexer("int x = 1\n").scan_tokens()[-1])
        rendered_eof = format_diagnostic(Path("eof.lum"), "int x = 1\n", eof_err)
        self.assertIn("eof.lum:2:1: error: expected ';'", rendered_eof)
        self.assertIn("2 | ", rendered_eof)

        with self.assertRaises(LexError) as lex_raised:
            Lexer("'ab'").scan_tokens()
        self.assertEqual((lex_raised.exception.line, lex_raised.exception.column), (1, 1))
        self.assertEqual((lex_raised.exception.end_line, lex_raised.exception.end_column), (1, 5))

        with self.assertRaises(LuminaRuntimeError):
            session = ReplSession(stdout=io.StringIO())
            session.submit("println(1 / 0);")


if __name__ == "__main__":
    unittest.main()
