from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lumina.bytecode import Op, compile_program
from lumina.parser import ParseError, parse
from lumina.semantic import SemanticError, analyze
from lumina.vm import LuminaRuntimeError, VirtualMachine


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "oop.lum"
EXPECTED = ROOT / "examples" / "expected" / "oop.txt"


class OOPTests(unittest.TestCase):
    def test_oop_sample_compiles_and_runs_from_cli(self) -> None:
        source = SAMPLE.read_text(encoding="utf-8")
        bytecode = compile_program(parse(source))
        main_instructions = bytecode.functions["main"].instructions
        self.assertTrue(any(item.op is Op.NEW_OBJECT for item in main_instructions))
        self.assertTrue(any(item.op is Op.CALL_METHOD for item in main_instructions))
        self.assertTrue(
            any(
                item.op is Op.SUPER_CALL
                for item in bytecode.functions["PremiumAccount.__init__"].instructions
            )
        )
        self.assertTrue(
            any(
                item.op is Op.SUPER_CALL
                for item in bytecode.functions["PremiumAccount.getBalance"].instructions
            )
        )

        with tempfile.TemporaryDirectory() as directory:
            sample_path = Path(directory) / "oop.lum"
            sample_path.write_text(source, encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "lumina" / "cli.py"),
                    str(sample_path),
                ],
                cwd=directory,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = EXPECTED.read_text(encoding="utf-8").rstrip() + "\n"
        self.assertEqual(result.stdout, expected)

    def test_class_defaults_inheritance_and_dynamic_dispatch(self) -> None:
        source = """
        class Base {
            public fn value() -> int { return 1; }
        }
        class Child extends Base {
            public fn value() -> int { return 2; }
        }
        fn main() -> void {
            Base base = new Child();
            println(base.value());
        }
        """
        program = compile_program(parse(source))
        output = io.StringIO()
        VirtualMachine(stdout=output).run(program)
        self.assertEqual(output.getvalue(), "2\n")

    def test_avl_tree_example_compiles_implicit_method_calls(self) -> None:
        source = """
        class AVLTree {
            private int height;
            private fn Balance() -> int { return height; }
            public fn insert(int value) -> int {
                height = value;
                return Balance();
            }
        }
        fn main() -> void {
            AVLTree tree = new AVLTree();
            println(tree.insert(1));
        }
        """
        program = compile_program(parse(source))
        self.assertIn("AVLTree.Balance", program.functions)
        self.assertIn("AVLTree.insert", program.functions)

    def test_checks_class_types_visibility_and_super_context(self) -> None:
        invalid_sources = (
            "class Bad { public void value; } fn main() -> void {}",
            "class A extends Missing {} fn main() -> void {}",
            "class A { private int value; } fn main() -> void { "
            "A item = new A(); println(item.value); }",
            "class A { public fn f() -> int { return 1; } } "
            "fn main() -> void { A item = new A(); item.f(true); }",
            "fn main() -> void { println(this); }",
            "class A { public int value; public fn f() -> int { "
            "return this.value; } } fn main() -> void {}",
            "fn main() -> void { super(); }",
            "class A { public A(int value) {} } "
            "class B extends A { public B() {} } fn main() -> void {}",
        )
        for source in invalid_sources:
            with self.subTest(source=source):
                with self.assertRaises((ParseError, SemanticError)):
                    analyze(parse(source))

    def test_private_members_are_available_inside_declaring_class(self) -> None:
        source = """
        class Vault {
            private int balance;
            public Vault(int balance) { this.balance = balance; }
            private fn read() -> int { return balance; }
            public fn value() -> int { return read(); }
        }
        fn main() -> void {
            const Vault vault = new Vault(7);
            println(vault.value());
        }
        """
        stream = io.StringIO()
        VirtualMachine(stdout=stream).run(compile_program(parse(source)))
        self.assertEqual(stream.getvalue(), "7\n")

    def test_null_class_references_fields_calls_returns_and_equality(self) -> None:
        source = """
        class Link {
            public Link next;
            public fn hasNext() -> bool { return next != null; }
        }
        fn identity(Link value) -> Link { return value; }
        fn empty() -> Link { return null; }
        fn main() -> void {
            Link first = new Link();
            Link missing = empty();
            first.next = null;
            println(
                first.next == null,
                first.hasNext(),
                identity(null) == null,
                missing == null,
                first == null
            );
            first.next = first;
            println(first.next == first, first.hasNext());
        }
        """
        stream = io.StringIO()
        VirtualMachine(stdout=stream).run(compile_program(parse(source)))
        self.assertEqual(stream.getvalue(), "true false true true false\ntrue true\n")

    def test_null_is_not_assignable_to_primitives_and_dereference_fails_cleanly(
        self,
    ) -> None:
        with self.assertRaisesRegex(SemanticError, "expected int, got null"):
            analyze(parse("fn main() -> void { int value = null; }"))

        sources = (
            (
                "class Link { public Link next; } "
                "fn main() -> void { Link link = null; println(link.next); }",
                "cannot access field 'next' on null",
            ),
            (
                "class Link { public fn read() -> int { return 1; } } "
                "fn main() -> void { Link link = null; link.read(); }",
                "cannot call method 'read' on null",
            ),
        )
        for source, expected in sources:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(LuminaRuntimeError, expected):
                    VirtualMachine(stdout=io.StringIO()).run(
                        compile_program(parse(source))
                    )

    def test_cli_inspection_modes_accept_oop_sample(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sample_path = Path(directory) / "oop.lum"
            sample_path.write_text(
                SAMPLE.read_text(encoding="utf-8"), encoding="utf-8"
            )
            for flag, expected in (
                ("--tokens", "CLASS 'class'"),
                ("--ast", "ClassDecl"),
                ("--bytecode", "NEW_OBJECT"),
            ):
                with self.subTest(flag=flag):
                    result = subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / "lumina" / "cli.py"),
                            str(sample_path),
                            flag,
                        ],
                        cwd=directory,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(expected, result.stdout)


if __name__ == "__main__":
    unittest.main()
