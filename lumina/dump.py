from __future__ import annotations

import argparse
from pathlib import Path

from lumina.ast import format_ast
from lumina.lexer import Lexer, format_tokens
from lumina.parser import Parser


def main() -> None:
    argument_parser = argparse.ArgumentParser(description="Inspect Lumina Phase 1 output")
    argument_parser.add_argument("file", type=Path)
    argument_parser.add_argument(
        "--tokens", action="store_true", help="print the token stream"
    )
    argument_parser.add_argument("--ast", action="store_true", help="print the AST")
    args = argument_parser.parse_args()

    source = args.file.read_text(encoding="utf-8")
    tokens = Lexer(source).scan_tokens()
    if args.tokens:
        print(format_tokens(tokens))
    if args.ast or not args.tokens:
        print(format_ast(Parser(tokens).parse()))


if __name__ == "__main__":
    main()
