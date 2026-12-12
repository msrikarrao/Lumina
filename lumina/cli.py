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

from lumina.ansi import init as _ansi_init, styled
from lumina.ast import format_ast
from lumina.bytecode import compile_program, format_bytecode
from lumina.cache import load_cached_program, write_cached_program
from lumina.diagnostics import format_diagnostic
from lumina.lexer import LexError, LexErrors, Lexer, format_tokens
from lumina.parser import ParseError, ParseErrors, Parser
from lumina.repl import run_repl
from lumina.semantic import SemanticError, SemanticErrors
from lumina.vm import LuminaRuntimeError, VirtualMachine


def _header(text: str) -> str:
    return styled(text, "cyan", bold=True)


def _error(text: str) -> str:
    return styled(text, "red", bold=True)


def _report_error(path: Path, source: str, error: object) -> None:
    print(_error(format_diagnostic(path, source, error)), file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    argument_parser = argparse.ArgumentParser(
        prog="lumina",
        description="Compile and run a Lumina v0.1 program",
    )
    argument_parser.add_argument(
        "file", type=Path, nargs="?", help="source file (.lum)"
    )
    argument_parser.add_argument(
        "--repl", action="store_true", help="start an interactive REPL"
    )
    inspection = argument_parser.add_mutually_exclusive_group()
    inspection.add_argument("--tokens", action="store_true", help="print tokens")
    inspection.add_argument("--ast", action="store_true", help="print parsed AST")
    inspection.add_argument(
        "--bytecode", action="store_true", help="compile and print bytecode"
    )
    color = argument_parser.add_mutually_exclusive_group()
    color.add_argument("--color", action="store_true", help="force ANSI colors")
    color.add_argument("--no-color", action="store_true", help="disable ANSI colors")
    args = argument_parser.parse_args(argv)
    if args.color:
        _ansi_init(force=True)
    elif args.no_color:
        _ansi_init(force=False)
    else:
        _ansi_init()

    if args.repl:
        if args.file is not None:
            argument_parser.error("--repl cannot be used with a source file")
        return run_repl()
    if args.file is None:
        return run_repl()
    if args.file.suffix.lower() != ".lum":
        print(_error("lumina: source file must use the .lum extension"), file=sys.stderr)
        return 2
    try:
        source = args.file.read_text(encoding="utf-8")
    except OSError as error:
        print(_error(f"lumina: cannot read {args.file}: {error}"), file=sys.stderr)
        return 2

    bytecode = None if args.tokens or args.ast else load_cached_program(args.file)
    try:
        if bytecode is None:
            tokens = Lexer(source).scan_tokens()
        if args.tokens:
            print(_header(f"=== tokens: {args.file} ==="))
            print(format_tokens(tokens))
            return 0
        if bytecode is None:
            program = Parser(tokens).parse()
            if args.ast:
                print(_header(f"=== ast: {args.file} ==="))
                print(format_ast(program))
                return 0
            bytecode = compile_program(program, args.file)
            try:
                write_cached_program(args.file, bytecode)
            except OSError as error:
                print(
                    _error(f"lumina: cannot write bytecode cache: {error}"),
                    file=sys.stderr,
                )
    except LexErrors as error:
        for e in error.errors:
            _report_error(args.file, source, e)
        return 1
    except ParseErrors as error:
        for e in error.errors:
            _report_error(args.file, source, e)
        return 1
    except SemanticErrors as error:
        for e in error.errors:
            _report_error(args.file, source, e)
        return 1
    except (LexError, ParseError, SemanticError) as error:
        _report_error(args.file, source, error)
        return 1

    if args.bytecode:
        print(_header(f"=== bytecode: {args.file} ==="))
        print(format_bytecode(bytecode))
        return 0

    try:
        VirtualMachine().run(bytecode)
    except LuminaRuntimeError as error:
        _report_error(args.file, source, error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
