from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lumina.cache import cache_path, load_cached_program
from lumina.cli import main
from lumina.repl import ReplSession
from lumina.semantic import SemanticErrors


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

    def test_cache_format_version_invalidates_old_bytecode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "main.lum"
            source_path.write_text("fn main() -> void {}", encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path)]), 0)
            artifact_path = cache_path(source_path)
            document = json.loads(artifact_path.read_text(encoding="utf-8"))
            document["version"] -= 1
            artifact_path.write_text(json.dumps(document), encoding="utf-8")
            self.assertIsNone(load_cached_program(source_path))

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


if __name__ == "__main__":
    unittest.main()
