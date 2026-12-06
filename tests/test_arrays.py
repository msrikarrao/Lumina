from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from lumina.bytecode import Op, compile_program
from lumina.cli import main
from lumina.parser import ParseError, parse
from lumina.semantic import SemanticError, analyze
from lumina.vm import LuminaRuntimeError, VirtualMachine


ROOT = Path(__file__).resolve().parents[1]
ARRAY_EXAMPLES = ROOT / "examples" / "arrays"


def execute(source: str) -> str:
    output = io.StringIO()
    VirtualMachine(stdout=output).run(compile_program(parse(source)))
    return output.getvalue()


class ArrayTests(unittest.TestCase):
    def test_accumulation_and_array_operations_sample(self) -> None:
        source = (ARRAY_EXAMPLES / "accumulate.lum").read_text(encoding="utf-8")
        expected = (
            ARRAY_EXAMPLES / "expected" / "accumulate.txt"
        ).read_text(encoding="utf-8").rstrip()
        self.assertEqual(execute(source), expected + "\n")
        bytecode = compile_program(parse(source))
        main_instructions = bytecode.functions["main"].instructions
        self.assertTrue(any(item.op is Op.ARRAY_BUILD for item in main_instructions))
        self.assertTrue(any(item.op is Op.ARRAY_GET for item in main_instructions))
        self.assertTrue(any(item.op is Op.ARRAY_SET for item in main_instructions))

    def test_all_supported_array_element_types_and_empty_context(self) -> None:
        source = """
        const string[] tags = ["a", "b"];
        bool[] flags = [true, false];
        char[] letters = ['x', 'y'];
        float[] values = [];
        int[] numbers;
        fn echo(float[] items) -> float[] { return items; }
        fn main() -> void {
            numbers = [1, 2];
            values = echo(values);
            println(tags, flags, letters, values, numbers[0]);
        }
        """
        self.assertEqual(execute(source), "[a, b] [true, false] [x, y] [] 1\n")

    def test_arrays_share_storage_when_passed_and_assigned(self) -> None:
        source = """
        fn update(int[] values) -> void { values[0] = 9; }
        fn main() -> void {
            int[] values = [1];
            int[] alias = values;
            update(values);
            println(alias[0]);
        }
        """
        self.assertEqual(execute(source), "9\n")

    def test_rejects_bad_array_types_literals_and_indexes(self) -> None:
        invalid_sources = (
            "void[] values;",
            "int[][] values;",
            "fn main() -> void { int[] values = [1, 2.0]; }",
            "fn main() -> void { int value = [1][0.5]; }",
            "fn main() -> void { int value = [1][true]; }",
            "fn main() -> void { int value = 1[0]; }",
            "fn takes(int[] values) -> void {} fn main() -> void { takes([true]); }",
            "fn get() -> int[] { return [true]; } fn main() -> void {}",
            "fn main() -> void { int[] values = [1]; println(array.len(1)); }",
        )
        for source in invalid_sources:
            with self.subTest(source=source):
                with self.assertRaises((ParseError, SemanticError)):
                    analyze(parse(source))

    def test_empty_literals_use_declaration_parameter_and_return_types(self) -> None:
        source = """
        fn create() -> int[] { return []; }
        fn count(int[] values) -> int {
            return array.len(values);
        }
        fn main() -> void {
            int[] values = [];
            println(count([]), array.len(create()), array.len(values));
        }
        """
        self.assertEqual(execute(source), "0 0 0\n")

    def test_const_array_cannot_be_mutated(self) -> None:
        source = (
            ARRAY_EXAMPLES / "const_mutation_error.lum"
        ).read_text(encoding="utf-8")
        expected = (
            ARRAY_EXAMPLES / "expected" / "const_mutation_error.txt"
        ).read_text(encoding="utf-8").strip()
        with self.assertRaises(SemanticError) as raised:
            analyze(parse(source))
        self.assertEqual(str(raised.exception), expected)

    def test_array_index_bounds_are_checked_at_runtime(self) -> None:
        source = (ARRAY_EXAMPLES / "bounds_error.lum").read_text(encoding="utf-8")
        expected = (
            ARRAY_EXAMPLES / "expected" / "bounds_error.txt"
        ).read_text(encoding="utf-8").strip()
        with self.assertRaises(LuminaRuntimeError) as raised:
            execute(source)
        self.assertEqual(str(raised.exception), expected)
        with self.assertRaisesRegex(LuminaRuntimeError, "array index -1 out of bounds"):
            execute("fn main() -> void { int[] values = [1]; values[-1] = 2; }")

    def test_cli_inspection_and_execution_support_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "arrays.lum"
            source_path.write_text(
                "fn main() -> void { "
                "int[] values = [4, 5]; println(array.len(values), values[0]); }",
                encoding="utf-8",
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path), "--tokens"]), 0)
            self.assertIn("LEFT_BRACKET", output.getvalue())

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path), "--ast"]), 0)
            self.assertIn("ArrayLiteralExpr", output.getvalue())

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path), "--bytecode"]), 0)
            self.assertIn("ARRAY_BUILD", output.getvalue())

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path)]), 0)
            self.assertEqual(output.getvalue(), "2 4\n")


if __name__ == "__main__":
    unittest.main()
