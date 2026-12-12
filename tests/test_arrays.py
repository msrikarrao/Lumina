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
        import array;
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

    def test_multidimensional_arrays_support_allocation_literals_and_classes(
        self,
    ) -> None:
        source = """
        import array;
        class Account { public int balance; }
        class Grid {
            public fn echo(int[][] values) -> int[][] { return values; }
        }
        fn echo(string[][] values) -> string[][] { return values; }
        fn main() -> void {
            int[][] matrix = new int[2][3];
            matrix[1][2] = 8;
            int[][][] cube = new int[2][2][2];
            cube[1][0][1] = 5;
            int[][] literal = [[1, 2], [3, 4]];
            float[][] decimals = new float[1][2];
            bool[][] flags = new bool[1][1];
            string[][] words = new string[2][2];
            Account[][] accounts = new Account[1][2];
            Account[][] accountLiterals = [[new Account()], [null]];
            Account account = new Account();
            Grid grid = new Grid();
            accounts[0][0] = account;
            accounts[0][0].balance = 9;
            int[][] methodResult = grid.echo(matrix);
            string[][] selected = true ? words : null;
            switch (array.len(matrix)) {
                case 2: matrix[0][1] = 7; break;
                default: break;
            }
            println(
                matrix, methodResult, cube, literal, decimals, flags,
                echo(selected),
                array.len(accounts),
                array.len(accounts[0]), accounts[0][0].balance,
                accountLiterals
            );
        }
        """
        analyze(parse(source))
        self.assertEqual(
            execute(source),
            "[[0, 7, 0], [0, 0, 8]] [[0, 7, 0], [0, 0, 8]] "
            "[[[0, 0], [0, 0]], [[0, 5], [0, 0]]] "
            "[[1, 2], [3, 4]] [[0.0, 0.0]] [[false]] "
            "[[null, null], [null, null]] 1 2 9 "
            "[[Account{balance: 0}], [null]]\n",
        )

    def test_multidimensional_array_types_and_const_mutation(self) -> None:
        analyze(
            parse(
                "class Account {} fn accepts(Account[][] value) -> Account[][] "
                "{ return value; } fn main() -> void { "
                "Account[][] values = new Account[2][3]; "
                "values = accepts(values); }"
            )
        )
        with self.assertRaisesRegex(
            SemanticError, "cannot modify elements of const array 'values'"
        ):
            analyze(
                parse(
                    "fn main() -> void { const int[][] values = new int[1][1]; "
                    "values[0][0] = 1; }"
                )
            )

    def test_compound_assignment_updates_indexed_array_elements_once(self) -> None:
        source = """
        int indexCalls = 0;
        fn nextIndex() -> int {
            indexCalls += 1;
            return 0;
        }
        fn main() -> void {
            int[][] values = new int[1][1];
            values[nextIndex()][nextIndex()] += 5;
            println(values, indexCalls);
        }
        """
        analyze(parse(source))
        self.assertEqual(execute(source), "[[5]] 2\n")
        with self.assertRaisesRegex(
            SemanticError, "cannot modify elements of const array 'values'"
        ):
            analyze(
                parse(
                    "fn main() -> void { const int[][] values = new int[1][1]; "
                    "values[0][0] += 1; }"
                )
            )

    def test_rejects_bad_array_types_literals_and_indexes(self) -> None:
        invalid_sources = (
            "void[] values;",
            "void[][] values;",
            "fn main() -> void { int[][] values = new int[2][true]; }",
            "fn main() -> void { int[] values = [1, 2.0]; }",
            "fn main() -> void { int value = [1][0.5]; }",
            "fn main() -> void { int value = [1][true]; }",
            "fn main() -> void { int value = 1[0]; }",
            "fn takes(int[] values) -> void {} fn main() -> void { takes([true]); }",
            "fn get() -> int[] { return [true]; } fn main() -> void {}",
            "import array; fn main() -> void { int[] values = [1]; println(array.len(1)); }",
        )
        for source in invalid_sources:
            with self.subTest(source=source):
                with self.assertRaises((ParseError, SemanticError)):
                    analyze(parse(source))

    def test_empty_literals_use_declaration_parameter_and_return_types(self) -> None:
        source = """
        import array;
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
        with self.assertRaisesRegex(LuminaRuntimeError, "cannot index null"):
            execute("fn main() -> void { int[] values = null; println(values[0]); }")

    def test_cli_inspection_and_execution_support_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "arrays.lum"
            source_path.write_text(
                "import array; fn main() -> void { int[][] values = new int[2][2]; "
                "values[0][0] = 4; "
                "println(array.len(values), values[0][0], [[5]][0][0]); }",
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
            self.assertIn("NewArrayExpr", output.getvalue())

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path), "--bytecode"]), 0)
            self.assertIn("ARRAY_BUILD", output.getvalue())
            self.assertIn("ARRAY_NEW", output.getvalue())

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path)]), 0)
            self.assertEqual(output.getvalue(), "2 4 5\n")


if __name__ == "__main__":
    unittest.main()
