from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from lumina.bytecode import compile_program
from lumina.cli import main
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
    def test_relative_file_imports_link_namespaced_exports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            module_dir = root / "pkg"
            module_dir.mkdir()
            (module_dir / "shared.lum").write_text(
                "const int VALUE = 6; "
                "fn twice(int value) -> int { return value * 2; } "
                "fn internal() -> int { { int twice = 0; } return twice(VALUE); } "
                "fn announce() -> void { print(\"module:\"); } "
                "class Base {} class Derived extends Base {}",
                encoding="utf-8",
            )
            (module_dir / "util.lum").write_text(
                "import shared; "
                "fn answer() -> int { return shared.twice(shared.VALUE); }",
                encoding="utf-8",
            )
            source_path = root / "main.lum"
            source_path.write_text(
                "import \"pkg/shared.lum\"; import \"pkg/util.lum\"; "
                "const int VALUE = 99; "
                "fn twice(int value) -> int { return value; } "
                "fn main() -> void { "
                "shared.Base base = shared.Derived(new shared.Derived()); "
                "shared.Derived derived = cast<shared.Derived>(base); "
                "shared.Derived[] items = new shared.Derived[1]; "
                "items[0] = derived; "
                "shared.announce(); "
                "println(util.answer(), shared.internal(), VALUE, "
                "derived == null, items[0] == null); }",
                encoding="utf-8",
            )
            program = compile_program(
                parse(source_path.read_text(encoding="utf-8")), source_path
            )
            output = io.StringIO()
            VirtualMachine(stdout=output).run(program)
            self.assertEqual(output.getvalue(), "module:12 12 99 false false\n")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(source_path)]), 0)
            self.assertEqual(output.getvalue(), "module:12 12 99 false false\n")

    def test_circular_file_imports_report_the_chain(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "first.lum").write_text(
                "import second;", encoding="utf-8"
            )
            (root / "second.lum").write_text(
                "import first;", encoding="utf-8"
            )
            source_path = root / "main.lum"
            source_path.write_text(
                "import first; fn main() -> void {}", encoding="utf-8"
            )
            with self.assertRaisesRegex(SemanticError, "circular import detected"):
                compile_program(
                    parse(source_path.read_text(encoding="utf-8")), source_path
                )

    def test_explicit_casts_work_in_constants_switches_and_arrays(self) -> None:
        source = """
        fn main() -> void {
            int selected = int("2");
            const char letter = char(65);
            const int fixed = int("3");
            int[] values = [int(1.9), int(letter)];
            switch (selected) {
                case int("2"):
                    print(string(letter));
                    break;
                default:
                    print("wrong");
            }
            del selected;
            int selected = int(5.8);
            println(values, selected, fixed);
        }
        """
        self.assertEqual(execute(source), "A[1, 65] 5 3\n")

    def test_explicit_cast_runtime_range_and_null_errors(self) -> None:
        cases = (
            (
                'fn main() -> void { println(int("9223372036854775808")); }',
                "signed 64-bit integer overflow",
            ),
            (
                "class Base {} fn main() -> void { "
                "Base value = null; println(Base(value)); }",
                "cannot cast null to 'Base'",
            ),
            (
                "class Base {} class Child extends Base {} "
                "fn main() -> void { Base value = new Base(); "
                "println(Child(value)); }",
                "cannot cast 'Base' to 'Child'",
            ),
        )
        for source, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(LuminaRuntimeError, expected):
                    execute(source)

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

    def test_array_module_helpers_do_not_require_an_import(self) -> None:
        source = """
        fn main() -> void {
            int[] values = [1, 2];
            array.set(values, 1, array.get(values, 0) + 4);
            println(array.len(values), values);
        }
        """
        self.assertEqual(execute(source), "2 [1, 5]\n")

        self.assertEqual(execute("import array; " + source), "2 [1, 5]\n")

    def test_collections_and_convert_modules(self) -> None:
        source = """
        import collections;
        import convert;
        fn main() -> void {
            map values = collections.create();
            collections.put(values, "answer", "42");
            print("answer:");
            println(convert.format(convert.parseInt(collections.get(values, "answer"))),
                    collections.containsKey(values, "answer"),
                    collections.size(values));
            println(collections.remove(values, "answer"), collections.size(values));
            del values;
            map values = collections.create();
            println(collections.size(values));
        }
        """
        self.assertEqual(execute(source), "answer:42 true 1\ntrue 0\n0\n")

    def test_collections_map_prefixed_helpers(self) -> None:
        source = """
        import collections;
        fn main() -> void {
            map values = collections.mapNew();
            collections.mapPut(values, "answer", "42");
            println(collections.mapHas(values, "answer"),
                    collections.mapGet(values, "answer"),
                    collections.mapSize(values));
            println(collections.mapRemove(values, "answer"),
                    collections.mapHas(values, "answer"));
        }
        """
        self.assertEqual(execute(source), "true 42 1\ntrue false\n")

    def test_collections_and_convert_require_imports_and_static_types(self) -> None:
        cases = (
            (
                'fn main() -> void { map value = collections.create(); }',
                "module 'collections' is not imported",
            ),
            (
                "fn main() -> void { map value = null; }",
                "module 'collections' is not imported",
            ),
            (
                'import collections; fn main() -> void { '
                'const map value = collections.create(); '
                'collections.put(value, "key", "value"); }',
                "cannot modify const map 'value'",
            ),
            (
                'import collections; fn main() -> void { '
                'const map value = collections.mapNew(); '
                'collections.mapPut(value, "key", "value"); }',
                "cannot modify const map 'value'",
            ),
            (
                "fn main() -> void { map value = null; del value; "
                "const map fixed = collections.create(); del fixed; }",
                "module 'collections' is not imported",
            ),
        )
        for source, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(SemanticError, expected):
                    compile_program(parse(source))
        with self.assertRaisesRegex(SemanticError, "cannot delete const variable 'fixed'"):
            compile_program(
                parse(
                    "import collections; fn main() -> void { "
                    "const map fixed = collections.create(); del fixed; }"
                )
            )
        with self.assertRaisesRegex(SemanticError, "module 'convert' is not imported"):
            compile_program(
                parse('fn main() -> void { println(convert.parseInt("1")); }')
            )
        with self.assertRaises(SemanticError):
            compile_program(
                parse(
                    'import collections; fn main() -> void { '
                    'map values = collections.create(); '
                    'collections.put(values, 1, "value"); }'
                )
            )

    def test_collections_and_convert_runtime_errors(self) -> None:
        cases = (
            (
                'import collections; fn main() -> void { '
                'map values = collections.create(); '
                'println(collections.get(values, "missing")); }',
                "collections.get has no value for key 'missing'",
            ),
            (
                'import collections; fn main() -> void { '
                'map values = null; println(collections.size(values)); }',
                "collections.size cannot use null map",
            ),
            (
                'import convert; fn main() -> void { println(convert.parseInt("bad")); }',
                "convert.parseInt cannot convert 'bad'",
            ),
            (
                "import convert; fn main() -> void { println(convert.parseBool(null)); }",
                "convert.parseBool cannot convert null",
            ),
            (
                "import convert; fn main() -> void { println(convert.format(null)); }",
                "convert.format cannot format null",
            ),
            (
                'import convert; fn main() -> void { println(convert.parseFloat("NaN")); }',
                "convert.parseFloat cannot convert 'NaN'",
            ),
        )
        for source, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(LuminaRuntimeError, expected):
                    execute(source)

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
        import array;
        fn main() -> void {
            char[] chars = String.toChars("abc");
            chars[1] = 'x';
            const char[] fixed = String.toChars("ok");
            println(chars, chars[0], chars[1], fixed, array.len(String.toChars("")));
        }
        """
        self.assertEqual(execute(source), "['a', 'x', 'c'] a x ['o', 'k'] 0\n")

    def test_to_chars_works_with_const_arrays_delete_switch_and_ternary(self) -> None:
        source = """
        import String;
        import array;
        fn main() -> void {
            const char[] fixed = String.toChars("Lumina");
            char selected = true ? fixed[0] : 'x';
            switch (selected) {
                case 'L': print(fixed[0]); break;
                default: print("wrong");
            }
            println(array.len(fixed), fixed[5]);
            char[] chars = String.toChars("");
            del chars;
            char[] chars = String.toChars("VM");
            println(chars, chars[0]);
        }
        """
        self.assertEqual(execute(source), "L6 a\n['V', 'M'] V\n")

    def test_to_chars_semantics_validate_arguments_elements_and_const(self) -> None:
        invalid_sources = (
            "import String; fn main() -> void { String.toChars(1); }",
            'import String; fn main() -> void { char[] chars = String.toChars("a"); chars[0] = "b"; }',
            'import String; fn main() -> void { char[] chars = String.toChars("a"); chars[true] = \'b\'; }',
            'import String; fn main() -> void { const char[] chars = String.toChars("a"); chars[0] = \'b\'; }',
            'import String; fn main() -> void { const char[] chars = String.toChars("a"); del chars; }',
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
