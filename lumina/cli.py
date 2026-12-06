from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if __package__ in {None, ""}:
    package_directory = os.path.dirname(os.path.abspath(__file__))
    project_directory = os.path.dirname(package_directory)
    sys.path[:] = [
        path
        for path in sys.path
        if os.path.abspath(path or os.curdir) != package_directory
    ]
    if project_directory not in sys.path:
        sys.path.insert(0, project_directory)

from lumina.ast import format_ast
from lumina.bytecode import compile_program, format_bytecode
from lumina.lexer import LexError, Lexer, format_tokens
from lumina.parser import ParseError, Parser
from lumina.semantic import SemanticError
from lumina.vm import LuminaRuntimeError, VirtualMachine


def main(argv: list[str] | None = None) -> int:
    argument_parser = argparse.ArgumentParser(
        prog="lumina",
        description="Compile and run a Lumina v0.1 program",
    )
    argument_parser.add_argument("file", type=Path, help="source file (.lum)")
    inspection = argument_parser.add_mutually_exclusive_group()
    inspection.add_argument("--tokens", action="store_true", help="print tokens")
    inspection.add_argument("--ast", action="store_true", help="print parsed AST")
    inspection.add_argument(
        "--bytecode", action="store_true", help="compile and print bytecode"
    )
    args = argument_parser.parse_args(argv)

    if args.file.suffix.lower() != ".lum":
        print("lumina: source file must use the .lum extension", file=sys.stderr)
        return 2
    try:
        source = args.file.read_text(encoding="utf-8")
    except OSError as error:
        print(f"lumina: cannot read {args.file}: {error}", file=sys.stderr)
        return 2

    try:
        tokens = Lexer(source).scan_tokens()
        if args.tokens:
            print(format_tokens(tokens))
            return 0
        program = Parser(tokens).parse()
        if args.ast:
            print(format_ast(program))
            return 0
        bytecode = compile_program(program)
    except (LexError, ParseError, SemanticError) as error:
        print(f"lumina: {error}", file=sys.stderr)
        return 1

    if args.bytecode:
        print(format_bytecode(bytecode))
        return 0

    try:
        VirtualMachine().run(bytecode)
    except LuminaRuntimeError as error:
        print(f"lumina: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
