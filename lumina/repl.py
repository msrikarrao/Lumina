from __future__ import annotations

import sys
from pathlib import Path
from typing import TextIO

from lumina.ast import FunctionDecl, ImportDecl, Program, TopLevel
from lumina.bytecode import BytecodeProgram, CodeChunk, compile_program
from lumina.diagnostics import format_diagnostic
from lumina.lexer import LexError, LexErrors, Lexer, Token, TokenType
from lumina.parser import ParseError, ParseErrors, Parser
from lumina.semantic import SemanticError, SemanticErrors
from lumina.vm import LuminaRuntimeError, VirtualMachine


class ReplSession:
    def __init__(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        source_path: Path | None = None,
    ) -> None:
        self.source_path = source_path or (Path.cwd() / "repl.lum")
        self.vm = VirtualMachine(stdin=stdin, stdout=stdout)
        self.imports: list[ImportDecl] = []
        self.declarations: list[TopLevel] = []
        self.bytecode: BytecodeProgram | None = None
        self.cell_index = 0

    def submit(self, source: str) -> object:
        if not source.strip():
            return None
        program, is_top_level = self._parse_submission(source)
        candidate_imports = [
            *self.imports,
            *(
                declaration
                for declaration in program.declarations
                if isinstance(declaration, ImportDecl)
            ),
        ]
        candidate_declarations = [
            *self.declarations,
            *(
                declaration
                for declaration in program.declarations
                if not isinstance(declaration, ImportDecl)
            ),
        ]
        helper_name: str | None = None
        if not is_top_level:
            helper_name = self._next_helper_name()
            helper = self._parse_helper(source, helper_name)
            candidate_declarations.append(helper)

        aggregate = Program(
            [*candidate_imports, *candidate_declarations], line=1, column=1
        )
        bytecode = compile_program(aggregate, self.source_path)
        initializer_prefix = (
            len(self.bytecode.initializer.instructions) - 2
            if self.bytecode is not None
            else 0
        )
        self.vm.install_program(bytecode, preserve_globals=self.bytecode is not None)
        if helper_name is not None:
            try:
                result = self.vm.execute_function(helper_name)
            except Exception:
                self.vm.program = self.bytecode
                raise
            self.imports = candidate_imports
            self.declarations = candidate_declarations
            self.bytecode = bytecode
            return result
        self.imports = candidate_imports
        self.declarations = candidate_declarations
        self.bytecode = bytecode
        initializer = bytecode.initializer
        if initializer_prefix >= len(initializer.instructions):
            return None
        delta = CodeChunk(
            "<repl>",
            initializer.instructions[initializer_prefix:],
            0,
            0,
        )
        return self.vm.execute_chunk(delta)

    def _parse_submission(self, source: str) -> tuple[Program, bool]:
        tokens = Lexer(source).scan_tokens()
        try:
            return Parser(tokens).parse(), True
        except (ParseError, ParseErrors):
            if tokens and tokens[0].type in {
                TokenType.IMPORT,
                TokenType.FN,
                TokenType.CLASS,
            }:
                raise
            return Program([], line=1, column=1), False

    def _parse_helper(self, source: str, name: str) -> FunctionDecl:
        source_tokens = Lexer(source).scan_tokens()
        header_tokens = Lexer(f"fn {name}() -> void {{").scan_tokens()[:-1]
        eof = source_tokens[-1]
        closing_brace = Token(
            TokenType.RIGHT_BRACE,
            "}",
            None,
            eof.line,
            eof.column,
            eof.line,
            eof.column,
        )
        program = Parser([*header_tokens, *source_tokens[:-1], closing_brace, eof]).parse()
        declaration = program.declarations[0]
        if not isinstance(declaration, FunctionDecl):
            raise ValueError("invalid REPL submission")
        return declaration

    def _next_helper_name(self) -> str:
        while True:
            self.cell_index += 1
            name = f"__lumina_repl_cell_{self.cell_index}"
            if not any(
                isinstance(declaration, FunctionDecl) and declaration.name == name
                for declaration in self.declarations
            ):
                return name


def run_repl(
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    source_path: Path | None = None,
) -> int:
    input_stream = stdin if stdin is not None else sys.stdin
    output_stream = stdout if stdout is not None else sys.stdout
    error_stream = stderr if stderr is not None else sys.stderr
    session = ReplSession(input_stream, output_stream, source_path)
    pending = ""
    while True:
        output_stream.write("...> " if pending else "lum> ")
        output_stream.flush()
        line = input_stream.readline()
        if line == "":
            if pending:
                _report_repl_error(error_stream, pending, ParseError("incomplete input", _eof_token(pending)))
            output_stream.write("\n")
            return 0
        if not pending and line.strip() in {":exit", ":quit"}:
            return 0
        if not pending and line.strip() == ":help":
            output_stream.write("Enter Lumina declarations or statements. :quit exits.\n")
            continue
        pending += line
        if _needs_more_input(pending):
            continue
        try:
            session.submit(pending)
        except LexErrors as error:
            for item in error.errors:
                _report_repl_error(error_stream, pending, item)
        except ParseErrors as error:
            for item in error.errors:
                _report_repl_error(error_stream, pending, item)
        except SemanticErrors as error:
            for item in error.errors:
                _report_repl_error(error_stream, pending, item)
        except (LexError, ParseError, SemanticError, LuminaRuntimeError) as error:
            _report_repl_error(error_stream, pending, error)
        pending = ""


def _needs_more_input(source: str) -> bool:
    try:
        tokens = Lexer(source).scan_tokens()
    except (LexError, LexErrors):
        return False
    depth = 0
    for token in tokens:
        if token.type in {
            TokenType.LEFT_PAREN,
            TokenType.LEFT_BRACE,
            TokenType.LEFT_BRACKET,
        }:
            depth += 1
        elif token.type in {
            TokenType.RIGHT_PAREN,
            TokenType.RIGHT_BRACE,
            TokenType.RIGHT_BRACKET,
        }:
            depth -= 1
    return depth > 0


def _eof_token(source: str) -> Token:
    lines = source.split("\n")
    line = len(lines)
    column = len(lines[-1]) + 1
    return Token(TokenType.EOF, "", None, line, column, line, column)


def _report_repl_error(stream: TextIO, source: str, error: object) -> None:
    print(format_diagnostic(Path("<repl>"), source, error), file=stream)
