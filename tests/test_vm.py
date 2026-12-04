from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from lumina.bytecode import Op, compile_program, format_bytecode
from lumina.cli import main
from lumina.parser import parse
from lumina.vm import LuminaRuntimeError, VirtualMachine


ROOT = Path(__file__).resolve().parents[1]


def execute(source: str, user_input: str = "") -> tuple[str, object]:
    output = io.StringIO()
    result = VirtualMachine(
        stdin=io.StringIO(user_input),
        stdout=output,
    ).run(compile_program(parse(source)))
    return output.getvalue(), result


class VirtualMachineTests(unittest.TestCase):
    def test_runs_recursive_factorial_and_fibonacci_samples(self) -> None:
        for filename, expected in (("factorial.lum", "120\n"), ("fibonacci.lum", "21\n")):
            source = (ROOT / "examples" / filename).read_text(encoding="utf-8")
            with self.subTest(filename=filename):
                output, _ = execute(source)
                self.assertEqual(output, expected)

    def test_runs_loop_sample_with_break_and_continue(self) -> None:
        source = (ROOT / "examples" / "loops.lum").read_text(encoding="utf-8")
        output, _ = execute(source)
        self.assertEqual(output, "3\n2\n1\n25\n")

    def test_globals_short_circuit_functions_and_string_output(self) -> None:
        source = """
        int base = 40;
        fn plusTwo(int value) -> int { return value + 2; }
        fn main() -> void {
            bool changed = false;
            bool skipped = false && (changed = true);
            print(plusTwo(base), skipped, changed, "ok" + "!");
        }
        """
        output, _ = execute(source)
        self.assertEqual(output, "42 false false ok!\n")

    def test_input_and_output_builtins(self) -> None:
        source = (ROOT / "examples" / "input_output.lum").read_text(encoding="utf-8")
        output, _ = execute(source, "Ada\n")
        self.assertEqual(output, "Enter your name: Hello, Ada\n")

    def test_integer_division_and_remainder_truncate_toward_zero(self) -> None:
        output, _ = execute(
            "fn main() -> void { print(-7 / 3, -7 % 3, 7 / -3, 7 % -3); }"
        )
        self.assertEqual(output, "-2 -1 -2 1\n")

    def test_compiler_emits_patched_jumps_and_calls(self) -> None:
        source = """
        fn twice(int value) -> int { return value * 2; }
        fn main() -> void {
            int total = 0;
            for (int i = 0; i < 3; i = i + 1) {
                if (i == 1) { continue; }
                total = total + twice(i);
            }
            print(total);
        }
        """
        program = compile_program(parse(source))
        main_code = program.functions["main"]
        self.assertTrue(any(instruction.op is Op.CALL for instruction in main_code.instructions))
        self.assertTrue(any(instruction.op is Op.JUMP_IF_FALSE for instruction in main_code.instructions))
        self.assertIn("Chunk main", format_bytecode(program))
        output = io.StringIO()
        VirtualMachine(stdout=output).run(program)
        self.assertEqual(output.getvalue(), "4\n")

    def test_runtime_division_by_zero_has_source_location(self) -> None:
        path = ROOT / "examples" / "runtime" / "division_by_zero.lum"
        expected = (
            ROOT / "examples" / "runtime" / "expected" / "division_by_zero.txt"
        ).read_text(encoding="utf-8").strip()
        with self.assertRaises(LuminaRuntimeError) as raised:
            execute(path.read_text(encoding="utf-8"))
        self.assertEqual(str(raised.exception), expected)

    def test_runtime_checks_dynamic_integer_overflow(self) -> None:
        path = ROOT / "examples" / "runtime" / "integer_overflow.lum"
        expected = (
            ROOT / "examples" / "runtime" / "expected" / "integer_overflow.txt"
        ).read_text(encoding="utf-8").strip()
        with self.assertRaises(LuminaRuntimeError) as raised:
            execute(path.read_text(encoding="utf-8"))
        self.assertEqual(str(raised.exception), expected)

    def test_runtime_rejects_input_eof(self) -> None:
        with self.assertRaisesRegex(LuminaRuntimeError, "input reached end of file"):
            execute('fn main() -> void { string name = input("Name? "); }')


class CliTests(unittest.TestCase):
    def test_runs_lumina_file_and_supports_inspection_flags(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "hello.lum"
            source_path.write_text(
                'fn main() -> void { print("hello"); }\n',
                encoding="utf-8",
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path)]), 0)
            self.assertEqual(output.getvalue(), "hello\n")

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path), "--tokens"]), 0)
            self.assertIn("FN 'fn'", output.getvalue())

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path), "--ast"]), 0)
            self.assertIn("FunctionDecl", output.getvalue())

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path), "--bytecode"]), 0)
            self.assertIn("Chunk main", output.getvalue())

    def test_reports_compile_errors_to_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "invalid.lum"
            source_path.write_text(
                "fn main() -> void { print(missing); }\n",
                encoding="utf-8",
            )
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                self.assertEqual(main([str(source_path)]), 1)
            self.assertIn("SEM002", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
