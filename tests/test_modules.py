from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

from lumina.bytecode import compile_program
from lumina.parser import parse
from lumina.semantic import SemanticError
from lumina.vm import LuminaRuntimeError, VirtualMachine


ROOT = Path(__file__).resolve().parents[1]
MODULE_EXAMPLES = ROOT / "examples" / "modules"


def execute(source: str) -> str:
    output = io.StringIO()
    VirtualMachine(stdout=output).run(compile_program(parse(source)))
    return output.getvalue()


class ModuleTests(unittest.TestCase):
    def test_math_and_string_module_samples(self) -> None:
        for module_name, sample_name in (("math", "math"), ("String", "string")):
            source_path = MODULE_EXAMPLES / f"{sample_name}.lum"
            expected = (
                MODULE_EXAMPLES / "expected" / f"{sample_name}.txt"
            ).read_text(encoding="utf-8").rstrip()
            with self.subTest(module=module_name):
                self.assertEqual(
                    execute(source_path.read_text(encoding="utf-8")),
                    expected + "\n",
                )

    def test_io_module_reads_and_writes_utf8_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.txt"
            output_path = Path(directory) / "output.txt"
            input_path.write_text("Lumina\n", encoding="utf-8")
            source_input = str(input_path).replace("\\", "\\\\")
            source_output = str(output_path).replace("\\", "\\\\")
            source = (
                "import io; import String; "
                "fn main() -> void { "
                f' string contents = io.readFile("{source_input}"); '
                f' io.writeFile("{source_output}", contents); '
                ' println(String.concat("copied ", String.toString(String.len(contents)))); '
                "}"
            )
            expected = (
                MODULE_EXAMPLES / "expected" / "io.txt"
            ).read_text(encoding="utf-8").rstrip()
            self.assertEqual(execute(source), expected + "\n")
            self.assertEqual(output_path.read_text(encoding="utf-8"), "Lumina\n")

    def test_module_and_member_errors_are_compile_time_errors(self) -> None:
        cases = {
            "unknown module": (
                "fn main() -> void { other.abs(1); }",
                "unknown module 'other'",
            ),
            "missing import": (
                "fn main() -> void { math.abs(1); }",
                "module 'math' is not imported",
            ),
            "unknown member": (
                "import math; fn main() -> void { math.missing(1); }",
                "unknown function math.missing",
            ),
            "argument count": (
                "import io; fn main() -> void { io.writeFile(\"out.txt\"); }",
                "io.writeFile expects 2 argument(s), got 1",
            ),
            "overload argument count": (
                "import math; fn main() -> void { math.abs(1, 2); }",
                "math.abs expects 1 argument(s), got 2",
            ),
            "argument type": (
                "import math; fn main() -> void { math.sqrt(9); }",
                "arguments to math.sqrt: expected (float), got (int)",
            ),
            "member value": (
                "import math; fn main() -> void { println(math.abs); }",
                "module members must be called",
            ),
            "unknown import": (
                "import unknown;",
                "unknown module 'unknown'",
            ),
            "old string module name": (
                "import string;",
                "unknown module 'string'",
            ),
            "removed term module": (
                "import term;",
                "unknown module 'term'",
            ),
            "duplicate import": (
                "import math; import math;",
                "module 'math' is imported more than once",
            ),
        }
        for label, (source, expected) in cases.items():
            with self.subTest(label=label):
                with self.assertRaises(SemanticError) as raised:
                    compile_program(parse(source))
                self.assertIn(expected, str(raised.exception))

    def test_conversion_and_math_domain_failures_are_runtime_errors(self) -> None:
        cases = (
            (
                'import String; fn main() -> void { println(String.toInt("not a number")); }',
                "String.toInt cannot convert",
            ),
            (
                "import String; fn main() -> void { "
                "char[] chars = String.toChars(null); }",
                "String.toChars cannot convert null",
            ),
            (
                'import String; fn main() -> void { println(String.toChars("a")[1]); }',
                "array index 1 out of bounds for length 1",
            ),
            (
                "import math; fn main() -> void { println(math.sqrt(-1.0)); }",
                "math.sqrt domain error",
            ),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                with self.assertRaises(LuminaRuntimeError) as raised:
                    execute(source)
                self.assertIn(expected, str(raised.exception))

    def test_to_chars_returns_mutable_char_array_and_empty_array(self) -> None:
        source = """
        import String;
        fn main() -> void {
            char[] chars = String.toChars("abc");
            chars[1] = 'x';
            const char[] fixed = String.toChars("ok");
            println(chars, chars[0], chars[1], fixed, array.len(String.toChars("")));
        }
        """
        self.assertEqual(execute(source), "['a', 'x', 'c'] a x ['o', 'k'] 0\n")

    def test_to_chars_semantics_validate_arguments_elements_and_const(self) -> None:
        invalid_sources = (
            "import String; fn main() -> void { String.toChars(1); }",
            'import String; fn main() -> void { char[] chars = String.toChars("a"); chars[0] = "b"; }',
            'import String; fn main() -> void { char[] chars = String.toChars("a"); chars[true] = \'b\'; }',
            'import String; fn main() -> void { const char[] chars = String.toChars("a"); chars[0] = \'b\'; }',
        )
        for source in invalid_sources:
            with self.subTest(source=source):
                with self.assertRaises(SemanticError):
                    compile_program(parse(source))

    def test_file_failures_are_reported_as_runtime_errors(self) -> None:
        with self.assertRaisesRegex(LuminaRuntimeError, "io.readFile failed"):
            execute('import io; fn main() -> void { println(io.readFile("missing-file.lum")); }')
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory)).replace("\\", "\\\\")
            source = f'import io; fn main() -> void {{ io.writeFile("{path}", "data"); }}'
            with self.assertRaisesRegex(LuminaRuntimeError, "io.writeFile failed"):
                execute(source)


if __name__ == "__main__":
    unittest.main()
