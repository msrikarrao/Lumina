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

    def test_module_class_members_and_inherited_members_win_over_globals(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "base.lum").write_text(
                "const int count = 100; "
                "class Parent { "
                "private int count; "
                "public Parent(int count) { this.count = count; } "
                "public fn getCount() -> int { return count; } "
                "}",
                encoding="utf-8",
            )
            (root / "derived.lum").write_text(
                "import base; "
                "const int count = 999; "
                "fn helper() -> int { return 888; } "
                "class Child extends base.Parent { "
                "public Child(int c) { super(c); } "
                "public fn helper() -> int { return 7; } "
                "public fn total() -> int { return getCount() + helper() + base.count; } "
                "}",
                encoding="utf-8",
            )
            source_path = root / "main.lum"
            source_path.write_text(
                "import derived; "
                "fn main() -> void { "
                "derived.Child c = new derived.Child(4); "
                "int derived = derived.count; "
                "println(derived, c.getCount(), c.total()); "
                "}",
                encoding="utf-8",
            )
            program = compile_program(
                parse(source_path.read_text(encoding="utf-8")), source_path
            )
            output = io.StringIO()
            VirtualMachine(stdout=output).run(program)
            self.assertEqual(output.getvalue(), "999 4 111\n")

    def test_transitive_import_change_invalidates_binary_cache_and_cli_flags(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            leaf = root / "leaf.lum"
            leaf.write_text("fn value() -> int { return 10; }", encoding="utf-8")
            (root / "mid.lum").write_text(
                "import leaf; fn value() -> int { return leaf.value() + 5; }",
                encoding="utf-8",
            )
            entry = root / "main.lum"
            entry.write_text(
                "import mid; fn main() -> void { println(mid.value()); }",
                encoding="utf-8",
            )
            first = io.StringIO()
            with contextlib.redirect_stdout(first):
                self.assertEqual(main([str(entry)]), 0)
            self.assertEqual(first.getvalue(), "15\n")

            for flag, marker in (
                ("--tokens", "=== tokens:"),
                ("--ast", "=== ast:"),
                ("--bytecode", "=== bytecode:"),
            ):
                inspected = io.StringIO()
                with contextlib.redirect_stdout(inspected):
                    self.assertEqual(main([flag, str(entry), "--no-color"]), 0)
                self.assertIn(marker, inspected.getvalue())

            leaf.write_text("fn value() -> int { return 20; }", encoding="utf-8")
            second = io.StringIO()
            with contextlib.redirect_stdout(second):
                self.assertEqual(main([str(entry)]), 0)
            self.assertEqual(second.getvalue(), "25\n")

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

    def test_path_fs_and_json_require_explicit_imports(self) -> None:
        cases = (
            ('fn main() -> void { path.join("a", "b"); }', "module 'path' is not imported"),
            ('fn main() -> void { fs.exists("a"); }', "module 'fs' is not imported"),
            ('fn main() -> void { json.isValid("{}"); }', "module 'json' is not imported"),
            (
                'import json; class Box {} fn main() -> void { Box b = new Box(); json.stringify(b); }',
                "expected JSON-serializable value, got Box",
            ),
            (
                'import json; fn main() -> void { const string s = json.stringify(1); del s; }',
                "cannot delete const variable 's'",
            ),
        )
        for source, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(SemanticError, expected):
                    compile_program(parse(source))

    def test_path_fs_and_json_round_trip_with_binary_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            escaped_root = str(root).replace("\\", "\\\\")
            source_path = root / "modules_demo.lum"
            source_path.write_text(
                f"""
                import path;
                import fs;
                import json;
                import collections;
                import array;
                fn main() -> void {{
                    string sub = path.join("{escaped_root}", "sub/../data");
                    fs.mkdir(sub);
                    string file = path.join(sub, "cfg.json");
                    map cfg = collections.create();
                    collections.put(cfg, "name", "lumina");
                    collections.put(cfg, "empty", null);
                    const string encoded = json.stringify(cfg);
                    fs.writeText(file, encoded);
                    string raw = fs.readText(file);
                    map loaded = json.parseMap(raw);
                    int[] nums = json.parseIntArray("[1,2,3]");
                    string[] names = json.parseStringArray("[\\"a\\",\\"b\\"]");
                    print(path.base(file), path.ext(file), path.hasExt(file, "json"), " ");
                    println(
                        fs.isFile(file),
                        fs.isDir(sub),
                        array.len(fs.listDir(sub)),
                        json.isValid(raw),
                        collections.get(loaded, "name"),
                        json.parseInt("42"),
                        json.parseFloat("2.5"),
                        json.parseBool("true"),
                        json.parseString("\\"ok\\""),
                        nums,
                        names,
                        json.stringify(null)
                    );
                    del raw;
                    println(fs.remove(file), fs.exists(file));
                }}
                """,
                encoding="utf-8",
            )
            first = io.StringIO()
            with contextlib.redirect_stdout(first):
                self.assertEqual(main([str(source_path)]), 0)
            expected = "cfg.json .json true true true 1 true lumina 42 2.5 true ok [1, 2, 3] [a, b] null\ntrue false\n"
            self.assertEqual(first.getvalue(), expected)

            second = io.StringIO()
            with contextlib.redirect_stdout(second):
                self.assertEqual(main([str(source_path)]), 0)
            self.assertEqual(second.getvalue(), expected)

    def test_path_fs_and_json_runtime_errors_are_clear_and_catchable(self) -> None:
        cases = (
            ('import path; fn main() -> void { path.join(null, "a"); }', "path.join cannot use null"),
            ('import fs; fn main() -> void { fs.readText(null); }', "fs.readText cannot use null"),
            ('import fs; fn main() -> void { fs.readText("missing_xyz.txt"); }', "fs.readText failed"),
            ('import json; fn main() -> void { json.isValid(null); }', "json.isValid cannot use null"),
            ('import json; fn main() -> void { json.parseInt("{bad}"); }', "json.parseInt invalid JSON"),
            ('import json; fn main() -> void { json.parseInt("true"); }', "json.parseInt expected a JSON integer"),
            ('import json; fn main() -> void { json.parseFloat("false"); }', "json.parseFloat expected a JSON number"),
            ('import json; fn main() -> void { json.parseIntArray("[1,true]"); }', "json.parseIntArray expected a JSON integer array"),
            (
                'import json; import collections; fn main() -> void { '
                'map m = json.parseMap("{\\"n\\":1}"); }',
                "json.parseMap expected a JSON object with string or null values",
            ),
        )
        for source, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(LuminaRuntimeError, expected):
                    execute(source)

        with tempfile.TemporaryDirectory() as directory:
            escaped = str(Path(directory)).replace("\\", "\\\\")
            with self.assertRaisesRegex(LuminaRuntimeError, "fs.remove cannot remove directory"):
                execute(f'import fs; fn main() -> void {{ fs.remove("{escaped}"); }}')

        caught = execute(
            'import json; fn main() -> void { try { json.parseInt("nope"); } '
            'catch (string err) { println(err); } }'
        )
        self.assertIn("json.parseInt invalid JSON", caught)

    def test_regex_text_time_and_date_require_explicit_imports(self) -> None:
        cases = (
            ('fn main() -> void { regex.test("a", "a"); }', "module 'regex' is not imported"),
            ('fn main() -> void { text.trim(" a "); }', "module 'text' is not imported"),
            ('fn main() -> void { time.now(); }', "module 'time' is not imported"),
            ('fn main() -> void { date.isLeapYear(2024); }', "module 'date' is not imported"),
            (
                'import text; fn main() -> void { const string s = text.upper("hi"); del s; }',
                "cannot delete const variable 's'",
            ),
            (
                'import date; fn main() -> void { const string d = date.addDays("2026-01-01", 1); del d; }',
                "cannot delete const variable 'd'",
            ),
        )
        for source, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(SemanticError, expected):
                    compile_program(parse(source))

    def test_regex_text_time_and_date_round_trip_with_binary_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "rt_td.lum"
            source_path.write_text(
                """
                import regex;
                import text;
                import time;
                import date;
                fn main() -> void {
                    string cleaned = text.trim("  Lumina 2026-12-28  ");
                    string[] digits = regex.findAll("[0-9]+", cleaned);
                    string joined = text.join("-", digits);
                    int ts = time.parseIso("2026-12-28T00:00:00Z");
                    const string formatted = time.formatUtc(ts);
                    string nextDay = date.addDays(date.fromEpoch(ts), 4);
                    print(regex.match("[0-9]+-[0-9]+-[0-9]+", joined), " ");
                    println(
                        regex.replace("[0-9]+", "X", cleaned),
                        text.lower(text.repeat("ab", 2)),
                        text.startsWith(cleaned, "Lumina"),
                        text.endsWith(cleaned, "28"),
                        text.contains(cleaned, "2026"),
                        text.split("a,b,c", ","),
                        formatted,
                        date.year(nextDay),
                        date.month(nextDay),
                        date.day(nextDay),
                        date.diffDays(nextDay, "2026-12-28"),
                        date.isLeapYear(2024),
                        date.isValid("2026-02-29")
                    );
                    del nextDay;
                }
                """,
                encoding="utf-8",
            )
            expected = (
                "true Lumina X-X-X abab true true true [a, b, c] "
                "2026-12-28T00:00:00Z 2027 1 1 4 true false\n"
            )
            first = io.StringIO()
            with contextlib.redirect_stdout(first):
                self.assertEqual(main([str(source_path)]), 0)
            self.assertEqual(first.getvalue(), expected)

            second = io.StringIO()
            with contextlib.redirect_stdout(second):
                self.assertEqual(main([str(source_path)]), 0)
            self.assertEqual(second.getvalue(), expected)

    def test_regex_text_time_and_date_runtime_errors_are_clear_and_catchable(self) -> None:
        cases = (
            ('import regex; fn main() -> void { regex.test("[unclosed", "a"); }', "regex.test invalid regex"),
            ('import regex; fn main() -> void { regex.find(null, "a"); }', "regex.find cannot use null"),
            ('import text; fn main() -> void { text.split("abc", ""); }', "text.split separator cannot be empty"),
            ('import text; fn main() -> void { text.repeat("x", -1); }', "text.repeat count cannot be negative"),
            ('import text; fn main() -> void { text.trim(null); }', "text.trim cannot use null"),
            ('import time; fn main() -> void { time.parseIso("not-a-time"); }', "time.parseIso invalid timestamp"),
            ('import time; fn main() -> void { time.parseIso(null); }', "time.parseIso cannot use null"),
            ('import date; fn main() -> void { date.addDays("2026-13-01", 1); }', "date.addDays invalid date"),
            ('import date; fn main() -> void { date.isValid(null); }', "date.isValid cannot use null"),
            ('import date; fn main() -> void { date.isLeapYear(0); }', "date.isLeapYear year out of range"),
        )
        for source, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(LuminaRuntimeError, expected):
                    execute(source)

        caught = execute(
            'import regex; fn main() -> void { try { regex.match("(", "x"); } '
            'catch (string err) { println(err); } }'
        )
        self.assertIn("regex.match invalid regex", caught)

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
