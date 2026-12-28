from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class TokenType(Enum):
    EOF = auto()
    IDENTIFIER = auto()
    IMPORT = auto()
    INT_LITERAL = auto()
    FLOAT_LITERAL = auto()
    STRING_LITERAL = auto()
    CHAR_LITERAL = auto()

    FN = auto()
    CAST = auto()
    CLASS = auto()
    NEW = auto()
    THIS = auto()
    EXTENDS = auto()
    SUPER = auto()
    PUBLIC = auto()
    PRIVATE = auto()
    CONST = auto()
    DEL = auto()
    IF = auto()
    ELSE = auto()
    WHILE = auto()
    FOR = auto()
    SWITCH = auto()
    CASE = auto()
    DEFAULT = auto()
    TRY = auto()
    CATCH = auto()
    BREAK = auto()
    CONTINUE = auto()
    RETURN = auto()
    TRUE = auto()
    FALSE = auto()
    NULL = auto()
    TYPE_INT = auto()
    TYPE_FLOAT = auto()
    TYPE_BOOL = auto()
    TYPE_CHAR = auto()
    TYPE_STRING = auto()
    TYPE_VOID = auto()

    LEFT_PAREN = auto()
    RIGHT_PAREN = auto()
    LEFT_BRACE = auto()
    RIGHT_BRACE = auto()
    LEFT_BRACKET = auto()
    RIGHT_BRACKET = auto()
    COMMA = auto()
    DOT = auto()
    SEMICOLON = auto()
    QUESTION = auto()
    COLON = auto()
    ARROW = auto()
    PLUS = auto()
    PLUS_PLUS = auto()
    PLUS_EQUAL = auto()
    MINUS = auto()
    MINUS_MINUS = auto()
    MINUS_EQUAL = auto()
    STAR = auto()
    STAR_EQUAL = auto()
    SLASH = auto()
    SLASH_EQUAL = auto()
    PERCENT = auto()
    PERCENT_EQUAL = auto()
    BANG = auto()
    BANG_EQUAL = auto()
    EQUAL = auto()
    EQUAL_EQUAL = auto()
    LESS = auto()
    LESS_EQUAL = auto()
    GREATER = auto()
    GREATER_EQUAL = auto()
    AND_AND = auto()
    OR_OR = auto()


KEYWORDS: dict[str, TokenType] = {
    "import": TokenType.IMPORT,
    "fn": TokenType.FN,
    "cast": TokenType.CAST,
    "class": TokenType.CLASS,
    "new": TokenType.NEW,
    "this": TokenType.THIS,
    "extends": TokenType.EXTENDS,
    "super": TokenType.SUPER,
    "public": TokenType.PUBLIC,
    "private": TokenType.PRIVATE,
    "const": TokenType.CONST,
    "del": TokenType.DEL,
    "if": TokenType.IF,
    "else": TokenType.ELSE,
    "while": TokenType.WHILE,
    "for": TokenType.FOR,
    "switch": TokenType.SWITCH,
    "case": TokenType.CASE,
    "default": TokenType.DEFAULT,
    "try": TokenType.TRY,
    "catch": TokenType.CATCH,
    "break": TokenType.BREAK,
    "continue": TokenType.CONTINUE,
    "return": TokenType.RETURN,
    "true": TokenType.TRUE,
    "false": TokenType.FALSE,
    "null": TokenType.NULL,
    "int": TokenType.TYPE_INT,
    "float": TokenType.TYPE_FLOAT,
    "bool": TokenType.TYPE_BOOL,
    "char": TokenType.TYPE_CHAR,
    "string": TokenType.TYPE_STRING,
    "void": TokenType.TYPE_VOID,
}

_SINGLE_CHAR_TOKENS: dict[str, TokenType] = {
    "(": TokenType.LEFT_PAREN,
    ")": TokenType.RIGHT_PAREN,
    "{": TokenType.LEFT_BRACE,
    "}": TokenType.RIGHT_BRACE,
    "[": TokenType.LEFT_BRACKET,
    "]": TokenType.RIGHT_BRACKET,
    ",": TokenType.COMMA,
    ".": TokenType.DOT,
    ";": TokenType.SEMICOLON,
    "?": TokenType.QUESTION,
    ":": TokenType.COLON,
}


@dataclass(frozen=True)
class Token:
    type: TokenType
    lexeme: str
    literal: object
    line: int
    column: int
    end_line: int
    end_column: int

    def __str__(self) -> str:
        value = "" if self.literal is None else f" {self.literal!r}"
        return f"{self.line}:{self.column} {self.type.name} {self.lexeme!r}{value}"


class LexError(Exception):
    def __init__(
        self,
        message: str,
        line: int,
        column: int,
        end_line: int | None = None,
        end_column: int | None = None,
    ) -> None:
        self.message = message
        self.line = line
        self.column = column
        self.end_line = end_line if end_line is not None else line
        self.end_column = end_column if end_column is not None else column + 1
        super().__init__(f"{line}:{column}: {message}")


class LexErrors(LexError):
    def __init__(self, errors: list[LexError]) -> None:
        self.errors = errors
        first = errors[0]
        super().__init__(
            first.message,
            first.line,
            first.column,
            first.end_line,
            first.end_column,
        )
        self.args = ("\n".join(str(e) for e in errors),)


class Lexer:
    def __init__(self, source: str) -> None:
        self.source = source
        self.tokens: list[Token] = []
        self.start = 0
        self.current = 0
        self.line = 1
        self.column = 1
        self.start_line = 1
        self.start_column = 1

    def scan_tokens(self) -> list[Token]:
        errors: list[LexError] = []
        while not self._is_at_end():
            self.start = self.current
            self.start_line = self.line
            self.start_column = self.column
            try:
                self._scan_token()
            except LexError as error:
                errors.append(error)
        self.tokens.append(
            Token(
                TokenType.EOF,
                "",
                None,
                self.line,
                self.column,
                self.line,
                self.column,
            )
        )
        if errors:
            raise LexErrors(errors)
        return self.tokens

    def _scan_token(self) -> None:
        char = self._advance()
        if char in " \r\t":
            return
        if char == "\n":
            self.line += 1
            self.column = 1
            return
        if char == "/" and self._match("/"):
            while self._peek() not in ("\n", "\0"):
                self._advance()
            return
        if char == "/" and self._match("*"):
            self._block_comment()
            return
        if char == "/":
            self._add_token(
                TokenType.SLASH_EQUAL if self._match("=") else TokenType.SLASH
            )
            return
        if char == "*":
            self._add_token(
                TokenType.STAR_EQUAL if self._match("=") else TokenType.STAR
            )
            return
        if char == "%":
            self._add_token(
                TokenType.PERCENT_EQUAL if self._match("=") else TokenType.PERCENT
            )
            return
        if char == "-":
            if self._match(">"):
                self._add_token(TokenType.ARROW)
            elif self._match("-"):
                self._add_token(TokenType.MINUS_MINUS)
            elif self._match("="):
                self._add_token(TokenType.MINUS_EQUAL)
            else:
                self._add_token(TokenType.MINUS)
            return
        if char == "+":
            if self._match("+"):
                self._add_token(TokenType.PLUS_PLUS)
            elif self._match("="):
                self._add_token(TokenType.PLUS_EQUAL)
            else:
                self._add_token(TokenType.PLUS)
            return
        if char in _SINGLE_CHAR_TOKENS:
            self._add_token(_SINGLE_CHAR_TOKENS[char])
            return
        if char == "!":
            self._add_token(
                TokenType.BANG_EQUAL if self._match("=") else TokenType.BANG
            )
            return
        if char == "=":
            self._add_token(
                TokenType.EQUAL_EQUAL if self._match("=") else TokenType.EQUAL
            )
            return
        if char == "<":
            self._add_token(
                TokenType.LESS_EQUAL if self._match("=") else TokenType.LESS
            )
            return
        if char == ">":
            self._add_token(
                TokenType.GREATER_EQUAL if self._match("=") else TokenType.GREATER
            )
            return
        if char == "&" and self._match("&"):
            self._add_token(TokenType.AND_AND)
            return
        if char == "|" and self._match("|"):
            self._add_token(TokenType.OR_OR)
            return
        if char == '"':
            self._string('"', TokenType.STRING_LITERAL)
            return
        if char == "'":
            self._string("'", TokenType.CHAR_LITERAL)
            return
        if char.isdigit():
            self._number()
            return
        if char.isalpha() or char == "_":
            self._identifier()
            return
        raise LexError(f"invalid character {char!r}", self.start_line, self.start_column)

    def _block_comment(self) -> None:
        while not self._is_at_end():
            if self._peek() == "*" and self._peek_next() == "/":
                self._advance()
                self._advance()
                return
            if self._advance() == "\n":
                self.line += 1
                self.column = 1
        raise LexError(
            "unterminated block comment",
            self.start_line,
            self.start_column,
            self.start_line,
            self.start_column + 2,
        )

    def _string(self, quote: str, token_type: TokenType) -> None:
        chars: list[str] = []
        escapes = {
            "n": "\n",
            "r": "\r",
            "t": "\t",
            "0": "\0",
            "\\": "\\",
            '"': '"',
            "'": "'",
        }
        while not self._is_at_end() and self._peek() != quote:
            char = self._advance()
            if char == "\n":
                raise LexError(
                    "newline in string literal",
                    self.start_line,
                    self.start_column,
                    self.line,
                    max(self.start_column + 1, self.column - 1),
                )
            if char == "\\":
                if self._is_at_end():
                    break
                escaped = self._advance()
                if escaped not in escapes:
                    raise LexError(
                        f"invalid escape sequence \\{escaped}",
                        self.line,
                        self.column - 2,
                        self.line,
                        self.column,
                    )
                chars.append(escapes[escaped])
            else:
                chars.append(char)
        if self._is_at_end():
            raise LexError(
                "unterminated string literal",
                self.start_line,
                self.start_column,
                self.line,
                self.column,
            )
        self._advance()
        value = "".join(chars)
        if token_type is TokenType.CHAR_LITERAL and len(value) != 1:
            raise LexError(
                "char literal must contain exactly one character",
                self.start_line,
                self.start_column,
                self.line,
                self.column,
            )
        self._add_token(token_type, value)

    def _number(self) -> None:
        while self._peek().isdigit():
            self._advance()
        is_float = False
        if self._peek() == "." and self._peek_next().isdigit():
            is_float = True
            self._advance()
            while self._peek().isdigit():
                self._advance()
        if self._peek() in ("e", "E"):
            self._advance()
            if self._peek() in ("+", "-"):
                self._advance()
            if not self._peek().isdigit():
                raise LexError(
                    "malformed exponent in numeric literal",
                    self.start_line,
                    self.start_column,
                    self.line,
                    self.column,
                )
            is_float = True
            while self._peek().isdigit():
                self._advance()
        if self._peek().isalpha() or self._peek() == "_":
            raise LexError(
                "invalid suffix in numeric literal",
                self.start_line,
                self.start_column,
                self.line,
                self.column,
            )
        text = self.source[self.start : self.current]
        value: int | float = float(text) if is_float else int(text)
        self._add_token(
            TokenType.FLOAT_LITERAL if is_float else TokenType.INT_LITERAL, value
        )

    def _identifier(self) -> None:
        while self._peek().isalnum() or self._peek() == "_":
            self._advance()
        text = self.source[self.start : self.current]
        self._add_token(KEYWORDS.get(text, TokenType.IDENTIFIER))

    def _add_token(self, token_type: TokenType, literal: object = None) -> None:
        self.tokens.append(
            Token(
                token_type,
                self.source[self.start : self.current],
                literal,
                self.start_line,
                self.start_column,
                self.line,
                self.column,
            )
        )

    def _advance(self) -> str:
        char = self.source[self.current]
        self.current += 1
        self.column += 1
        return char

    def _match(self, expected: str) -> bool:
        if self._is_at_end() or self.source[self.current] != expected:
            return False
        self.current += 1
        self.column += 1
        return True

    def _peek(self) -> str:
        return "\0" if self._is_at_end() else self.source[self.current]

    def _peek_next(self) -> str:
        next_index = self.current + 1
        return "\0" if next_index >= len(self.source) else self.source[next_index]

    def _is_at_end(self) -> bool:
        return self.current >= len(self.source)


def lex(source: str) -> list[Token]:
    return Lexer(source).scan_tokens()


def format_tokens(tokens: list[Token]) -> str:
    return "\n".join(str(token) for token in tokens)
