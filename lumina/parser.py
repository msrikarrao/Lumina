from __future__ import annotations

from collections.abc import Callable

from lumina.ast import (
    AssignExpr,
    ArrayLiteralExpr,
    BinaryExpr,
    BlockStmt,
    BreakStmt,
    CallExpr,
    CastExpr,
    ClassDecl,
    ClassField,
    ClassMethod,
    CompoundAssignExpr,
    ContinueStmt,
    ConstructorDecl,
    DecrementExpr,
    DeleteStmt,
    Expr,
    ExprStmt,
    ForStmt,
    FunctionDecl,
    IfStmt,
    ImportDecl,
    IncrementExpr,
    IndexExpr,
    LiteralExpr,
    MemberExpr,
    NameExpr,
    NewArrayExpr,
    NewExpr,
    Parameter,
    Program,
    ReturnStmt,
    Stmt,
    SwitchCase,
    SwitchStmt,
    SuperExpr,
    TernaryExpr,
    ThisExpr,
    TopLevel,
    TryStmt,
    TypeRef,
    UnaryExpr,
    VarDecl,
    VarDeclGroup,
    WhileStmt,
)
from lumina.lexer import Lexer, Token, TokenType


class ParseError(Exception):
    def __init__(self, message: str, token: Token) -> None:
        self.message = message
        self.token = token
        self.line = token.line
        self.column = token.column
        self.end_line = token.end_line
        self.end_column = token.end_column
        where = "end of file" if token.type is TokenType.EOF else repr(token.lexeme)
        super().__init__(f"{token.line}:{token.column}: {message} at {where}")


class ParseErrors(ParseError):
    def __init__(self, errors: list[ParseError]) -> None:
        self.errors = errors
        first = errors[0]
        super().__init__(first.message, first.token)
        self.args = ("\n".join(str(e) for e in errors),)


class TokenStream:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.current = 0

    def peek(self) -> Token:
        return self.tokens[self.current]

    def previous(self) -> Token:
        return self.tokens[self.current - 1]

    def advance(self) -> Token:
        if not self.is_at_end():
            self.current += 1
        return self.previous()

    def is_at_end(self) -> bool:
        return self.peek().type is TokenType.EOF

    def check(self, *types: TokenType) -> bool:
        return self.peek().type in types

    def match(self, *types: TokenType) -> bool:
        if self.check(*types):
            self.advance()
            return True
        return False

    def consume(self, token_type: TokenType, message: str) -> Token:
        if self.check(token_type):
            return self.advance()
        raise ParseError(message, self.peek())


class Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.stream = TokenStream(tokens)
        self._errors: list[ParseError] = []

    def parse(self) -> Program:
        declarations: list[TopLevel] = []
        seen_declaration = False
        while not self.stream.is_at_end():
            try:
                if self.stream.match(TokenType.IMPORT):
                    if seen_declaration:
                        raise ParseError(
                            "imports must appear before declarations",
                            self.stream.previous(),
                        )
                    declarations.append(self._import_declaration())
                elif self.stream.match(TokenType.CLASS):
                    seen_declaration = True
                    declarations.append(self._class_declaration())
                elif self.stream.match(TokenType.FN):
                    seen_declaration = True
                    declarations.append(self._function_declaration())
                elif self.stream.check(TokenType.DEL):
                    seen_declaration = True
                    declarations.append(self._statement())
                else:
                    seen_declaration = True
                    declaration = self._var_declaration()
                    if isinstance(declaration, VarDeclGroup):
                        declarations.extend(declaration.declarations)
                    else:
                        declarations.append(declaration)
            except ParseError as error:
                self._errors.append(error)
                self._synchronize()
        if self._errors:
            raise ParseErrors(self._errors)
        if declarations:
            return Program(
                declarations,
                line=declarations[0].line,
                column=declarations[0].column,
            )
        return Program(declarations, line=1, column=1)

    def _synchronize(self) -> None:
        """Skip tokens until a likely statement or declaration boundary."""
        while not self.stream.is_at_end():
            if self.stream.previous().type is TokenType.SEMICOLON:
                return
            if self.stream.previous().type is TokenType.RIGHT_BRACE:
                return
            if self.stream.check(
                TokenType.FN,
                TokenType.CLASS,
                TokenType.IMPORT,
                TokenType.IF,
                TokenType.WHILE,
                TokenType.FOR,
                TokenType.SWITCH,
                TokenType.RETURN,
                TokenType.DEL,
            ):
                return
            self.stream.advance()

    def _import_declaration(self) -> ImportDecl:
        start = self.stream.previous()
        module_path: str | None = None
        if self.stream.check(TokenType.STRING_LITERAL):
            token = self.stream.advance()
            module_path = str(token.literal)
            module_name = module_path.replace("\\", "/").rsplit("/", 1)[-1]
            if module_name.lower().endswith(".lum"):
                module_name = module_name[:-4]
            if not module_name:
                raise ParseError("expected module path after 'import'", token)
        else:
            if not self.stream.check(TokenType.IDENTIFIER, TokenType.TYPE_STRING):
                raise ParseError("expected module name after 'import'", self.stream.peek())
            module_name = self.stream.advance().lexeme
        self.stream.consume(TokenType.SEMICOLON, "expected ';' after import")
        return ImportDecl(
            module_name, module_path, line=start.line, column=start.column
        )

    def _class_declaration(self) -> ClassDecl:
        start = self.stream.previous()
        name = self.stream.consume(
            TokenType.IDENTIFIER, "expected class name"
        ).lexeme
        superclass = None
        if self.stream.match(TokenType.EXTENDS):
            superclass = self._qualified_identifier(
                "expected superclass name after 'extends'"
            )
        self.stream.consume(TokenType.LEFT_BRACE, "expected '{' after class name")
        fields: list[ClassField] = []
        methods: list[ClassMethod] = []
        constructor: ConstructorDecl | None = None
        while not self.stream.check(TokenType.RIGHT_BRACE, TokenType.EOF):
            visibility_token = self.stream.peek()
            if self.stream.match(TokenType.PUBLIC):
                visibility = "public"
            elif self.stream.match(TokenType.PRIVATE):
                visibility = "private"
            else:
                raise ParseError(
                    "expected 'public' or 'private' before class member",
                    visibility_token,
                )
            if self.stream.match(TokenType.FN):
                function = self._function_declaration()
                methods.append(ClassMethod(function, visibility,
                    line=function.line, column=function.column))
            elif (
                self.stream.check(TokenType.IDENTIFIER)
                and self.stream.peek().lexeme == name
                and self.stream.tokens[self.stream.current + 1].type
                is TokenType.LEFT_PAREN
            ):
                if constructor is not None:
                    raise ParseError("class may declare only one constructor", self.stream.peek())
                constructor_token = self.stream.advance()
                self.stream.consume(
                    TokenType.LEFT_PAREN, "expected '(' after constructor name"
                )
                parameters = self._parameters()
                body = self._block()
                constructor = ConstructorDecl(
                    name,
                    parameters,
                    body,
                    visibility,
                    line=constructor_token.line,
                    column=constructor_token.column,
                )
            else:
                type_ref = self._type_ref()
                while True:
                    field_name = self.stream.consume(
                        TokenType.IDENTIFIER, "expected field name"
                    ).lexeme
                    fields.append(
                        ClassField(
                            type_ref,
                            field_name,
                            visibility,
                            line=type_ref.line,
                            column=type_ref.column,
                        )
                    )
                    if not self.stream.match(TokenType.COMMA):
                        break
                self.stream.consume(
                    TokenType.SEMICOLON, "expected ';' after class field"
                )
        self.stream.consume(TokenType.RIGHT_BRACE, "expected '}' after class body")
        return ClassDecl(
            name,
            superclass,
            fields,
            methods,
            constructor,
            line=start.line,
            column=start.column,
        )

    def _function_declaration(self) -> FunctionDecl:
        start = self.stream.previous()
        name = self.stream.consume(TokenType.IDENTIFIER, "expected function name").lexeme
        self.stream.consume(TokenType.LEFT_PAREN, "expected '(' after function name")
        parameters = self._parameters()
        self.stream.consume(TokenType.ARROW, "expected '->' before return type")
        return_type = self._type_ref()
        body = self._block()
        return FunctionDecl(
            name,
            parameters,
            return_type,
            body,
            line=start.line,
            column=start.column,
        )

    def _parameters(self) -> list[Parameter]:
        parameters: list[Parameter] = []
        if not self.stream.check(TokenType.RIGHT_PAREN):
            while True:
                type_ref = self._type_ref()
                param_name = self.stream.consume(
                    TokenType.IDENTIFIER, "expected parameter name"
                ).lexeme
                parameters.append(
                    Parameter(
                        type_ref,
                        param_name,
                        line=type_ref.line,
                        column=type_ref.column,
                    )
                )
                if not self.stream.match(TokenType.COMMA):
                    break
        self.stream.consume(TokenType.RIGHT_PAREN, "expected ')' after parameters")
        return parameters

    def _type_ref(self) -> TypeRef:
        if self.stream.check(TokenType.IDENTIFIER):
            token = self.stream.advance()
            name = self._qualified_identifier_tail(token.lexeme)
        elif self.stream.check(
            TokenType.TYPE_INT,
            TokenType.TYPE_FLOAT,
            TokenType.TYPE_BOOL,
            TokenType.TYPE_CHAR,
            TokenType.TYPE_STRING,
            TokenType.TYPE_VOID,
        ):
            token = self.stream.advance()
            name = token.lexeme
        else:
            raise ParseError("expected data type", self.stream.peek())
        while self.stream.match(TokenType.LEFT_BRACKET):
            self.stream.consume(
                TokenType.RIGHT_BRACKET, "expected ']' in array type"
            )
            name += "[]"
        return TypeRef(name, line=token.line, column=token.column)

    def _qualified_identifier(self, message: str) -> str:
        token = self.stream.consume(TokenType.IDENTIFIER, message)
        return self._qualified_identifier_tail(token.lexeme)

    def _qualified_identifier_tail(self, name: str) -> str:
        while self.stream.match(TokenType.DOT):
            name += "." + self.stream.consume(
                TokenType.IDENTIFIER, "expected name after '.'"
            ).lexeme
        return name

    def _var_declaration(
        self, expect_semicolon: bool = True
    ) -> VarDecl | VarDeclGroup:
        start = self.stream.peek()
        is_const = self.stream.match(TokenType.CONST)
        type_ref = self._type_ref()
        declarations: list[VarDecl] = []
        while True:
            name = self.stream.consume(
                TokenType.IDENTIFIER, "expected variable name"
            ).lexeme
            initializer: Expr | None = None
            if self.stream.match(TokenType.EQUAL):
                initializer = self._expression()
            declarations.append(
                VarDecl(
                    type_ref,
                    name,
                    initializer,
                    is_const,
                    line=start.line,
                    column=start.column,
                )
            )
            if not self.stream.match(TokenType.COMMA):
                break
        if expect_semicolon:
            self.stream.consume(TokenType.SEMICOLON, "expected ';' after declaration")
        if len(declarations) == 1:
            return declarations[0]
        return VarDeclGroup(
            declarations,
            line=start.line,
            column=start.column,
        )

    def _statement(self) -> Stmt:
        if self.stream.match(TokenType.LEFT_BRACE):
            return self._block_after_open()
        if self.stream.match(TokenType.DEL):
            keyword = self.stream.previous()
            name = self.stream.consume(
                TokenType.IDENTIFIER, "expected variable name after 'del'"
            )
            self.stream.consume(TokenType.SEMICOLON, "expected ';' after 'del'")
            return DeleteStmt(
                name.lexeme, line=keyword.line, column=keyword.column
            )
        if self.stream.match(TokenType.IF):
            return self._if_statement()
        if self.stream.match(TokenType.WHILE):
            return self._while_statement()
        if self.stream.match(TokenType.SWITCH):
            return self._switch_statement()
        if self.stream.match(TokenType.TRY):
            return self._try_statement()
        if self.stream.match(TokenType.FOR):
            return self._for_statement()
        if self.stream.match(TokenType.BREAK):
            keyword = self.stream.previous()
            self.stream.consume(TokenType.SEMICOLON, "expected ';' after break")
            return BreakStmt(line=keyword.line, column=keyword.column)
        if self.stream.match(TokenType.CONTINUE):
            keyword = self.stream.previous()
            self.stream.consume(TokenType.SEMICOLON, "expected ';' after continue")
            return ContinueStmt(line=keyword.line, column=keyword.column)
        if self.stream.match(TokenType.RETURN):
            keyword = self.stream.previous()
            value = None if self.stream.check(TokenType.SEMICOLON) else self._expression()
            self.stream.consume(TokenType.SEMICOLON, "expected ';' after return")
            return ReturnStmt(value, line=keyword.line, column=keyword.column)
        if self._is_var_declaration():
            return self._var_declaration()
        expression = self._expression()
        self.stream.consume(TokenType.SEMICOLON, "expected ';' after expression")
        return ExprStmt(
            expression, line=expression.line, column=expression.column
        )

    def _block(self) -> BlockStmt:
        self.stream.consume(TokenType.LEFT_BRACE, "expected '{' before function body")
        return self._block_after_open()

    def _block_after_open(self) -> BlockStmt:
        start = self.stream.previous()
        statements: list[Stmt] = []
        while not self.stream.check(TokenType.RIGHT_BRACE, TokenType.EOF):
            statements.append(self._statement())
        self.stream.consume(TokenType.RIGHT_BRACE, "expected '}' after block")
        return BlockStmt(statements, line=start.line, column=start.column)

    def _if_statement(self) -> IfStmt:
        start = self.stream.previous()
        self.stream.consume(TokenType.LEFT_PAREN, "expected '(' after if")
        condition = self._expression()
        self.stream.consume(TokenType.RIGHT_PAREN, "expected ')' after condition")
        then_branch = self._statement()
        else_branch = self._statement() if self.stream.match(TokenType.ELSE) else None
        return IfStmt(
            condition,
            then_branch,
            else_branch,
            line=start.line,
            column=start.column,
        )

    def _while_statement(self) -> WhileStmt:
        start = self.stream.previous()
        self.stream.consume(TokenType.LEFT_PAREN, "expected '(' after while")
        condition = self._expression()
        self.stream.consume(TokenType.RIGHT_PAREN, "expected ')' after condition")
        return WhileStmt(
            condition,
            self._statement(),
            line=start.line,
            column=start.column,
        )

    def _try_statement(self) -> TryStmt:
        start = self.stream.previous()
        self.stream.consume(TokenType.LEFT_BRACE, "expected '{' after 'try'")
        tryBlock = self._block_after_open()
        self.stream.consume(TokenType.CATCH, "expected 'catch' after try block")
        self.stream.consume(TokenType.LEFT_PAREN, "expected '(' after 'catch'")
        isConst = self.stream.match(TokenType.CONST)
        errorType = self._type_ref()
        errorName = self.stream.consume(
            TokenType.IDENTIFIER, "expected error variable name in catch"
        ).lexeme
        self.stream.consume(TokenType.RIGHT_PAREN, "expected ')' after catch binding")
        self.stream.consume(TokenType.LEFT_BRACE, "expected '{' before catch block")
        catchBlock = self._block_after_open()
        return TryStmt(
            tryBlock,
            errorType,
            errorName,
            catchBlock,
            isConst,
            line=start.line,
            column=start.column,
        )

    def _switch_statement(self) -> SwitchStmt:
        start = self.stream.previous()
        self.stream.consume(TokenType.LEFT_PAREN, "expected '(' after 'switch'")
        expression = self._expression()
        self.stream.consume(TokenType.RIGHT_PAREN, "expected ')' after switch value")
        self.stream.consume(TokenType.LEFT_BRACE, "expected '{' before switch cases")
        cases: list[SwitchCase] = []
        while not self.stream.check(TokenType.RIGHT_BRACE, TokenType.EOF):
            if self.stream.match(TokenType.CASE):
                case_start = self.stream.previous()
                value = self._expression()
            elif self.stream.match(TokenType.DEFAULT):
                case_start = self.stream.previous()
                value = None
            else:
                raise ParseError(
                    "expected 'case' or 'default' in switch",
                    self.stream.peek(),
                )
            self.stream.consume(TokenType.COLON, "expected ':' after switch label")
            statements: list[Stmt] = []
            while not self.stream.check(
                TokenType.CASE,
                TokenType.DEFAULT,
                TokenType.RIGHT_BRACE,
                TokenType.EOF,
            ):
                statements.append(self._statement())
            cases.append(
                SwitchCase(
                    value,
                    statements,
                    line=case_start.line,
                    column=case_start.column,
                )
            )
        self.stream.consume(TokenType.RIGHT_BRACE, "expected '}' after switch cases")
        return SwitchStmt(
            expression,
            cases,
            line=start.line,
            column=start.column,
        )

    def _for_statement(self) -> ForStmt:
        start = self.stream.previous()
        self.stream.consume(TokenType.LEFT_PAREN, "expected '(' after for")
        if self.stream.match(TokenType.SEMICOLON):
            initializer: VarDecl | VarDeclGroup | Expr | None = None
        elif self._is_var_declaration():
            initializer = self._var_declaration()
        else:
            initializer = self._expression()
            self.stream.consume(
                TokenType.SEMICOLON, "expected ';' after for-loop initializer"
            )
        condition = (
            None
            if self.stream.check(TokenType.SEMICOLON)
            else self._expression()
        )
        self.stream.consume(
            TokenType.SEMICOLON, "expected ';' after for-loop condition"
        )
        increment = (
            None
            if self.stream.check(TokenType.RIGHT_PAREN)
            else self._expression()
        )
        self.stream.consume(TokenType.RIGHT_PAREN, "expected ')' after for clauses")
        return ForStmt(
            initializer,
            condition,
            increment,
            self._statement(),
            line=start.line,
            column=start.column,
        )

    def _is_var_declaration(self) -> bool:
        if self.stream.check(TokenType.CONST):
            return True
        if self.stream.check(
            TokenType.TYPE_INT,
            TokenType.TYPE_FLOAT,
            TokenType.TYPE_BOOL,
            TokenType.TYPE_CHAR,
            TokenType.TYPE_STRING,
            TokenType.TYPE_VOID,
        ):
            return True
        if not self.stream.check(TokenType.IDENTIFIER):
            return False
        next_index = self.stream.current + 1
        while (
            self.stream.tokens[next_index].type is TokenType.DOT
            and self.stream.tokens[next_index + 1].type is TokenType.IDENTIFIER
        ):
            next_index += 2
        while (
            self.stream.tokens[next_index].type is TokenType.LEFT_BRACKET
            and self.stream.tokens[next_index + 1].type is TokenType.RIGHT_BRACKET
        ):
            next_index += 2
        return self.stream.tokens[next_index].type is TokenType.IDENTIFIER

    def _expression(self) -> Expr:
        return self._assignment()

    def _assignment(self) -> Expr:
        expression = self._ternary()
        if self.stream.match(TokenType.EQUAL):
            value = self._assignment()
            return AssignExpr(
                expression,
                value,
                line=expression.line,
                column=expression.column,
            )
        compound_operators = (
            (TokenType.PLUS_EQUAL, "+"),
            (TokenType.MINUS_EQUAL, "-"),
            (TokenType.STAR_EQUAL, "*"),
            (TokenType.SLASH_EQUAL, "/"),
            (TokenType.PERCENT_EQUAL, "%"),
        )
        for token_type, binary_operator in compound_operators:
            if not self.stream.match(token_type):
                continue
            operator = self.stream.previous()
            if not isinstance(expression, (NameExpr, MemberExpr, IndexExpr)):
                raise ParseError(
                    f"left side of {operator.lexeme!r} must be a variable, "
                    "field, or array element",
                    operator,
                )
            value = self._assignment()
            if isinstance(expression, (MemberExpr, IndexExpr)):
                return CompoundAssignExpr(
                    expression,
                    binary_operator,
                    value,
                    line=operator.line,
                    column=operator.column,
                    end_line=operator.end_line,
                    end_column=operator.end_column,
                )
            current_value = NameExpr(
                expression.name,
                line=expression.line,
                column=expression.column,
            )
            operation = BinaryExpr(
                current_value,
                binary_operator,
                value,
                line=operator.line,
                column=operator.column,
                end_line=operator.end_line,
                end_column=operator.end_column,
            )
            return AssignExpr(
                expression,
                operation,
                line=operator.line,
                column=operator.column,
                end_line=operator.end_line,
                end_column=operator.end_column,
            )
        return expression

    def _ternary(self) -> Expr:
        condition = self._logical_or()
        if not self.stream.match(TokenType.QUESTION):
            return condition
        operator = self.stream.previous()
        true_branch = self._expression()
        self.stream.consume(TokenType.COLON, "expected ':' in conditional expression")
        false_branch = self._assignment()
        return TernaryExpr(
            condition,
            true_branch,
            false_branch,
            line=operator.line,
            column=operator.column,
        )

    def _logical_or(self) -> Expr:
        return self._left_associative(self._logical_and, TokenType.OR_OR)

    def _logical_and(self) -> Expr:
        return self._left_associative(self._equality, TokenType.AND_AND)

    def _equality(self) -> Expr:
        return self._left_associative(
            self._comparison, TokenType.EQUAL_EQUAL, TokenType.BANG_EQUAL
        )

    def _comparison(self) -> Expr:
        return self._left_associative(
            self._term,
            TokenType.GREATER,
            TokenType.GREATER_EQUAL,
            TokenType.LESS,
            TokenType.LESS_EQUAL,
        )

    def _term(self) -> Expr:
        return self._left_associative(self._factor, TokenType.PLUS, TokenType.MINUS)

    def _factor(self) -> Expr:
        return self._left_associative(
            self._unary, TokenType.STAR, TokenType.SLASH, TokenType.PERCENT
        )

    def _left_associative(
        self, next_level: Callable[[], Expr], *operators: TokenType
    ) -> Expr:
        expression = next_level()
        while self.stream.match(*operators):
            operator_token = self.stream.previous()
            operator = operator_token.lexeme
            right = next_level()
            expression = BinaryExpr(
                expression,
                operator,
                right,
                line=operator_token.line,
                column=operator_token.column,
                end_line=operator_token.end_line,
                end_column=operator_token.end_column,
            )
        return expression

    def _unary(self) -> Expr:
        if self.stream.match(TokenType.BANG, TokenType.MINUS, TokenType.PLUS):
            token = self.stream.previous()
            return UnaryExpr(
                token.lexeme,
                self._unary(),
                line=token.line,
                column=token.column,
            )
        return self._call()

    def _call(self) -> Expr:
        expression = self._primary()
        while True:
            if self.stream.match(TokenType.DOT):
                dot = self.stream.previous()
                name = self.stream.consume(
                    TokenType.IDENTIFIER, "expected member name after '.'"
                )
                expression = MemberExpr(
                    expression,
                    name.lexeme,
                    line=dot.line,
                    column=dot.column,
                )
            elif self.stream.match(TokenType.LEFT_BRACKET):
                bracket = self.stream.previous()
                index = self._expression()
                self.stream.consume(TokenType.RIGHT_BRACKET, "expected ']' after index")
                expression = IndexExpr(
                    expression,
                    index,
                    line=bracket.line,
                    column=bracket.column,
                )
            elif self.stream.match(TokenType.LEFT_PAREN):
                arguments: list[Expr] = []
                if not self.stream.check(TokenType.RIGHT_PAREN):
                    while True:
                        arguments.append(self._expression())
                        if not self.stream.match(TokenType.COMMA):
                            break
                self.stream.consume(
                    TokenType.RIGHT_PAREN, "expected ')' after arguments"
                )
                expression = CallExpr(
                    expression,
                    arguments,
                    line=expression.line,
                    column=expression.column,
                )
            elif self.stream.match(TokenType.PLUS_PLUS):
                operator = self.stream.previous()
                if not isinstance(expression, NameExpr):
                    raise ParseError(
                        "left side of '++' must be a variable", operator
                    )
                expression = IncrementExpr(
                    expression,
                    line=operator.line,
                    column=operator.column,
                )
            elif self.stream.match(TokenType.MINUS_MINUS):
                operator = self.stream.previous()
                if not isinstance(expression, NameExpr):
                    raise ParseError(
                        "left side of '--' must be a variable", operator
                    )
                expression = DecrementExpr(
                    expression,
                    line=operator.line,
                    column=operator.column,
                )
            else:
                break
        return expression

    def _primary(self) -> Expr:
        if self.stream.match(TokenType.CAST):
            token = self.stream.previous()
            self.stream.consume(TokenType.LESS, "expected '<' after 'cast'")
            target_type = self._type_ref()
            self.stream.consume(TokenType.GREATER, "expected '>' after cast type")
            self.stream.consume(TokenType.LEFT_PAREN, "expected '(' after cast type")
            operand = self._expression()
            self.stream.consume(TokenType.RIGHT_PAREN, "expected ')' after cast")
            return CastExpr(
                target_type, operand, line=token.line, column=token.column
            )
        cast_types = {
            TokenType.TYPE_INT,
            TokenType.TYPE_FLOAT,
            TokenType.TYPE_BOOL,
            TokenType.TYPE_CHAR,
            TokenType.TYPE_STRING,
        }
        if (
            self.stream.check(*cast_types)
            and self.stream.tokens[self.stream.current + 1].type
            is TokenType.LEFT_PAREN
        ):
            token = self.stream.advance()
            self.stream.advance()
            operand = self._expression()
            self.stream.consume(TokenType.RIGHT_PAREN, "expected ')' after cast")
            return CastExpr(
                TypeRef(token.lexeme, line=token.line, column=token.column),
                operand,
                line=token.line,
                column=token.column,
            )
        if self.stream.match(TokenType.NEW):
            start = self.stream.previous()
            if self.stream.check(
                TokenType.TYPE_INT,
                TokenType.TYPE_FLOAT,
                TokenType.TYPE_BOOL,
                TokenType.TYPE_CHAR,
                TokenType.TYPE_STRING,
                TokenType.TYPE_VOID,
            ):
                element_type = self.stream.advance()
                return self._new_array(start, element_type.lexeme)
            class_name = self._qualified_identifier(
                "expected class name after 'new'"
            )
            if self.stream.check(TokenType.LEFT_BRACKET):
                return self._new_array(start, class_name)
            self.stream.consume(TokenType.LEFT_PAREN, "expected '(' after class name")
            return NewExpr(
                class_name,
                self._arguments(),
                line=start.line,
                column=start.column,
            )
        if self.stream.match(TokenType.THIS):
            token = self.stream.previous()
            return ThisExpr(
                line=token.line,
                column=token.column,
                end_line=token.end_line,
                end_column=token.end_column,
            )
        if self.stream.match(TokenType.SUPER):
            token = self.stream.previous()
            return SuperExpr(
                line=token.line,
                column=token.column,
                end_line=token.end_line,
                end_column=token.end_column,
            )
        if self.stream.match(TokenType.LEFT_BRACKET):
            start = self.stream.previous()
            elements: list[Expr] = []
            if not self.stream.check(TokenType.RIGHT_BRACKET):
                while True:
                    elements.append(self._expression())
                    if not self.stream.match(TokenType.COMMA):
                        break
            self.stream.consume(TokenType.RIGHT_BRACKET, "expected ']' after array literal")
            return ArrayLiteralExpr(
                elements,
                line=start.line,
                column=start.column,
            )
        if self.stream.match(TokenType.FALSE):
            token = self.stream.previous()
            return LiteralExpr(
                False,
                "bool",
                line=token.line,
                column=token.column,
                end_line=token.end_line,
                end_column=token.end_column,
            )
        if self.stream.match(TokenType.TRUE):
            token = self.stream.previous()
            return LiteralExpr(
                True,
                "bool",
                line=token.line,
                column=token.column,
                end_line=token.end_line,
                end_column=token.end_column,
            )
        if self.stream.match(TokenType.NULL):
            token = self.stream.previous()
            return LiteralExpr(
                None,
                "null",
                line=token.line,
                column=token.column,
                end_line=token.end_line,
                end_column=token.end_column,
            )
        if self.stream.check(
            TokenType.INT_LITERAL,
            TokenType.FLOAT_LITERAL,
            TokenType.STRING_LITERAL,
            TokenType.CHAR_LITERAL,
        ):
            token = self.stream.advance()
            literal_types = {
                TokenType.INT_LITERAL: "int",
                TokenType.FLOAT_LITERAL: "float",
                TokenType.STRING_LITERAL: "string",
                TokenType.CHAR_LITERAL: "char",
            }
            return LiteralExpr(
                token.literal,
                literal_types[token.type],
                line=token.line,
                column=token.column,
                end_line=token.end_line,
                end_column=token.end_column,
            )
        if self.stream.match(TokenType.IDENTIFIER):
            token = self.stream.previous()
            return NameExpr(
                token.lexeme,
                line=token.line,
                column=token.column,
                end_line=token.end_line,
                end_column=token.end_column,
            )
        if self.stream.match(TokenType.TYPE_STRING):
            token = self.stream.previous()
            return NameExpr(
                "string",
                line=token.line,
                column=token.column,
                end_line=token.end_line,
                end_column=token.end_column,
            )
        if self.stream.match(TokenType.LEFT_PAREN):
            expression = self._expression()
            self.stream.consume(TokenType.RIGHT_PAREN, "expected ')' after expression")
            return expression
        raise ParseError("expected expression", self.stream.peek())

    def _new_array(self, start: Token, element_type: str) -> NewArrayExpr:
        dimensions: list[Expr] = []
        while self.stream.match(TokenType.LEFT_BRACKET):
            dimensions.append(self._expression())
            self.stream.consume(
                TokenType.RIGHT_BRACKET, "expected ']' after array size"
            )
        if not dimensions:
            raise ParseError(
                "expected '[' after array element type", self.stream.peek()
            )
        return NewArrayExpr(
            element_type,
            dimensions,
            line=start.line,
            column=start.column,
        )

    def _arguments(self) -> list[Expr]:
        arguments: list[Expr] = []
        if not self.stream.check(TokenType.RIGHT_PAREN):
            while True:
                arguments.append(self._expression())
                if not self.stream.match(TokenType.COMMA):
                    break
        self.stream.consume(TokenType.RIGHT_PAREN, "expected ')' after arguments")
        return arguments


def parse(source: str) -> Program:
    return Parser(Lexer(source).scan_tokens()).parse()
