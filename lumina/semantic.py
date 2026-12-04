from __future__ import annotations

from dataclasses import dataclass
from typing import NoReturn

from lumina.ast import (
    AssignExpr,
    BinaryExpr,
    BlockStmt,
    BreakStmt,
    CallExpr,
    ContinueStmt,
    Expr,
    ExprStmt,
    ForStmt,
    FunctionDecl,
    IfStmt,
    ImportDecl,
    LiteralExpr,
    MemberExpr,
    NameExpr,
    Node,
    Program,
    ReturnStmt,
    Stmt,
    TopLevel,
    TypeRef,
    UnaryExpr,
    VarDecl,
    WhileStmt,
)

_VALUE_TYPES = {"int", "float", "bool", "char", "string"}
_ALL_TYPES = _VALUE_TYPES | {"void"}
_INT_MIN = -(2**63)
_INT_MAX = 2**63 - 1
_MODULE_NAMES = {"math", "io", "string"}


@dataclass(frozen=True)
class VariableSymbol:
    type_name: str
    is_const: bool
    symbol_id: int


@dataclass(frozen=True)
class FunctionSymbol:
    parameter_types: tuple[str, ...]
    return_type: str


@dataclass(frozen=True)
class NativeSignature:
    parameter_types: tuple[str, ...]
    return_type: str


_MODULE_SIGNATURES: dict[str, dict[str, tuple[NativeSignature, ...]]] = {
    "math": {
        "abs": (
            NativeSignature(("int",), "int"),
            NativeSignature(("float",), "float"),
        ),
        "min": (
            NativeSignature(("int", "int"), "int"),
            NativeSignature(("float", "float"), "float"),
        ),
        "max": (
            NativeSignature(("int", "int"), "int"),
            NativeSignature(("float", "float"), "float"),
        ),
        "pow": (NativeSignature(("float", "float"), "float"),),
        "sqrt": (NativeSignature(("float",), "float"),),
    },
    "io": {
        "readFile": (NativeSignature(("string",), "string"),),
        "writeFile": (NativeSignature(("string", "string"), "void"),),
    },
    "string": {
        "len": (NativeSignature(("string",), "int"),),
        "substr": (NativeSignature(("string", "int", "int"), "string"),),
        "concat": (NativeSignature(("string", "string"), "string"),),
        "toInt": (NativeSignature(("string",), "int"),),
        "toString": (
            NativeSignature(("int",), "string"),
            NativeSignature(("float",), "string"),
            NativeSignature(("bool",), "string"),
            NativeSignature(("char",), "string"),
            NativeSignature(("string",), "string"),
        ),
    },
}


class SemanticError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        line: int | None = None,
        column: int | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.line = line
        self.column = column
        location = f"{line}:{column}: " if line is not None and column is not None else ""
        super().__init__(f"{location}{code}: {message}")


class SemanticAnalyzer:
    def __init__(self) -> None:
        self.scopes: list[dict[str, VariableSymbol]] = []
        self.functions: dict[str, FunctionSymbol] = {}
        self.imported_modules: set[str] = set()
        self.current_return_type: str | None = None
        self.loop_depth = 0
        self.initialized: set[int] = set()
        self.global_initialized: set[int] = set()
        self.next_symbol_id = 0

    def analyze(self, program: Program) -> Program:
        self.scopes = [{}]
        self.functions = {}
        self.imported_modules = set()
        self.current_return_type = None
        self.loop_depth = 0
        self.initialized = set()
        self.global_initialized = set()
        self.next_symbol_id = 0
        self._declare_top_level(program.declarations)

        for declaration in program.declarations:
            if isinstance(declaration, VarDecl):
                self._check_variable(declaration, already_declared=True)
            elif not isinstance(declaration, (FunctionDecl, ImportDecl)):
                self._fail(
                    "SEM008",
                    "only functions and variables are allowed at top level",
                    declaration,
                )

        self.global_initialized = set(self.initialized)
        for declaration in program.declarations:
            if isinstance(declaration, FunctionDecl):
                self._check_function(declaration)
        return program

    def _declare_top_level(self, declarations: list[TopLevel]) -> None:
        global_scope = self.scopes[0]
        for declaration in declarations:
            if not isinstance(declaration, ImportDecl):
                continue
            if declaration.module_name not in _MODULE_SIGNATURES:
                self._fail(
                    "SEM004",
                    f"unknown module {declaration.module_name!r}",
                    declaration,
                )
            if declaration.module_name in self.imported_modules:
                self._fail(
                    "SEM004",
                    f"module {declaration.module_name!r} is imported more than once",
                    declaration,
                )
            self.imported_modules.add(declaration.module_name)

        for declaration in declarations:
            if isinstance(declaration, FunctionDecl):
                if declaration.name in {"print", "input"} | _MODULE_NAMES:
                    self._fail(
                        "SEM007",
                        f"function name {declaration.name!r} is reserved",
                        declaration,
                    )
                if declaration.name in global_scope or declaration.name in self.functions:
                    self._fail(
                        "SEM007",
                        f"duplicate top-level name {declaration.name!r}",
                        declaration,
                    )
                parameter_types = tuple(
                    self._checked_type(parameter.type_ref, allow_void=False)
                    for parameter in declaration.parameters
                )
                return_type = self._checked_type(
                    declaration.return_type, allow_void=True
                )
                self.functions[declaration.name] = FunctionSymbol(
                    parameter_types, return_type
                )
            elif isinstance(declaration, VarDecl):
                if declaration.name in _MODULE_NAMES:
                    self._fail(
                        "SEM007",
                        f"module name {declaration.name!r} is reserved",
                        declaration,
                    )
                if declaration.name in global_scope or declaration.name in self.functions:
                    self._fail(
                        "SEM007",
                        f"duplicate top-level name {declaration.name!r}",
                        declaration,
                    )
                type_name = self._checked_type(declaration.type_ref, allow_void=False)
                global_scope[declaration.name] = self._new_symbol(
                    type_name, declaration.is_const
                )

    def _check_function(self, function: FunctionDecl) -> None:
        signature = self.functions[function.name]
        self.current_return_type = signature.return_type
        self.loop_depth = 0
        self.initialized = set(self.global_initialized)
        self.scopes.append({})
        try:
            for parameter, type_name in zip(
                function.parameters, signature.parameter_types
            ):
                self._declare_local(
                    parameter.name,
                    self._new_symbol(type_name, is_const=False),
                    parameter,
                )
                self.initialized.add(self.scopes[-1][parameter.name].symbol_id)
            always_returns = self._check_statements(function.body.statements)
            if signature.return_type != "void" and not always_returns:
                self._fail(
                    "SEM006",
                    f"function {function.name!r} may finish without returning "
                    f"{signature.return_type}",
                    function,
                )
        finally:
            self.scopes.pop()
            self.current_return_type = None
            self.initialized = set(self.global_initialized)

    def _check_variable(
        self, declaration: VarDecl, already_declared: bool = False
    ) -> None:
        type_name = self._checked_type(declaration.type_ref, allow_void=False)
        if declaration.is_const and declaration.initializer is None:
            self._fail(
                "SEM009",
                f"const variable {declaration.name!r} requires an initializer",
                declaration,
            )
        symbol: VariableSymbol
        if not already_declared:
            symbol = self._new_symbol(type_name, declaration.is_const)
            self._declare_local(declaration.name, symbol, declaration)
        else:
            symbol = self.scopes[0][declaration.name]
        if declaration.initializer is not None:
            actual_type = self._expression_type(declaration.initializer)
            self._require_assignable(
                type_name,
                actual_type,
                f"initializer for {declaration.name!r}",
                declaration.initializer,
            )
            self.initialized.add(symbol.symbol_id)

    def _check_statement(self, statement: Stmt) -> bool:
        if isinstance(statement, VarDecl):
            self._check_variable(statement)
            return False
        if isinstance(statement, BlockStmt):
            return self._check_block(statement)
        if isinstance(statement, IfStmt):
            self._require_bool(statement.condition, "if condition")
            before = set(self.initialized)
            then_returns = self._check_scoped_statement(statement.then_branch)
            then_state = set(self.initialized)
            self.initialized = set(before)
            else_returns = (
                self._check_scoped_statement(statement.else_branch)
                if statement.else_branch is not None
                else False
            )
            else_state = set(self.initialized)
            if then_returns and not else_returns:
                self.initialized = else_state
            elif else_returns and not then_returns:
                self.initialized = then_state
            else:
                self.initialized = then_state & else_state
            return then_returns and else_returns
        if isinstance(statement, WhileStmt):
            self._require_bool(statement.condition, "while condition")
            before = set(self.initialized)
            self.loop_depth += 1
            try:
                self._check_scoped_statement(statement.body)
            finally:
                self.loop_depth -= 1
                self.initialized = before
            return False
        if isinstance(statement, ForStmt):
            self.scopes.append({})
            try:
                if isinstance(statement.initializer, VarDecl):
                    self._check_variable(statement.initializer)
                elif isinstance(statement.initializer, Expr):
                    self._expression_type(statement.initializer)
                if statement.condition is not None:
                    self._require_bool(statement.condition, "for condition")
                before_loop = set(self.initialized)
                if statement.increment is not None:
                    increment = statement.increment
                else:
                    increment = None
                self.loop_depth += 1
                try:
                    self._check_scoped_statement(statement.body)
                    if increment is not None:
                        self._expression_type(increment)
                finally:
                    self.loop_depth -= 1
                    self.initialized = before_loop
            finally:
                loop_local_ids = {
                    symbol.symbol_id for symbol in self.scopes[-1].values()
                }
                self.scopes.pop()
                self.initialized.difference_update(loop_local_ids)
            return False
        if isinstance(statement, BreakStmt):
            if self.loop_depth == 0:
                self._fail("SEM008", "break is only valid inside a loop", statement)
            return False
        if isinstance(statement, ContinueStmt):
            if self.loop_depth == 0:
                self._fail(
                    "SEM008", "continue is only valid inside a loop", statement
                )
            return False
        if isinstance(statement, ReturnStmt):
            if self.current_return_type is None:
                self._fail(
                    "SEM008", "return is only valid inside a function", statement
                )
            if statement.value is None:
                if self.current_return_type != "void":
                    self._fail(
                        "SEM005",
                        f"expected return value of type {self.current_return_type}",
                        statement,
                    )
            else:
                actual_type = self._expression_type(statement.value)
                if self.current_return_type == "void":
                    self._fail(
                        "SEM005", "void function cannot return a value", statement
                    )
                self._require_assignable(
                    self.current_return_type,
                    actual_type,
                    "return value",
                    statement.value,
                )
            return True
        if isinstance(statement, ExprStmt):
            self._expression_type(statement.expression)
            return False
        self._fail(
            "SEM009",
            f"unsupported statement {type(statement).__name__}",
            statement,
        )

    def _check_block(self, block: BlockStmt) -> bool:
        self.scopes.append({})
        try:
            return self._check_statements(block.statements)
        finally:
            local_ids = {
                symbol.symbol_id for symbol in self.scopes[-1].values()
            }
            self.scopes.pop()
            self.initialized.difference_update(local_ids)

    def _check_scoped_statement(self, statement: Stmt) -> bool:
        self.scopes.append({})
        try:
            return self._check_statement(statement)
        finally:
            local_ids = {
                symbol.symbol_id for symbol in self.scopes[-1].values()
            }
            self.scopes.pop()
            self.initialized.difference_update(local_ids)

    def _check_statements(self, statements: list[Stmt]) -> bool:
        always_returns = False
        for statement in statements:
            statement_returns = self._check_statement(statement)
            always_returns = always_returns or statement_returns
        return always_returns

    def _expression_type(self, expression: Expr) -> str:
        if isinstance(expression, LiteralExpr):
            if expression.type_name is not None:
                if (
                    expression.type_name == "int"
                    and isinstance(expression.value, int)
                    and not _INT_MIN <= expression.value <= _INT_MAX
                ):
                    self._fail(
                        "SEM011",
                        f"integer literal is outside signed 64-bit range: "
                        f"{expression.value}",
                        expression,
                    )
                return expression.type_name
            if expression.value is None:
                return "null"
            if isinstance(expression.value, bool):
                return "bool"
            if isinstance(expression.value, int):
                return "int"
            if isinstance(expression.value, float):
                return "float"
            if isinstance(expression.value, str):
                return "char" if len(expression.value) == 1 else "string"
            self._fail("SEM009", "unsupported literal value", expression)

        if isinstance(expression, NameExpr):
            symbol = self._find_variable(expression.name)
            if symbol is None:
                if expression.name in self.functions:
                    self._fail(
                        "SEM002",
                        f"function {expression.name!r} is not a variable",
                        expression,
                    )
                self._fail(
                    "SEM002",
                    f"undeclared variable {expression.name!r}",
                    expression,
                )
            if symbol.symbol_id not in self.initialized:
                self._fail(
                    "SEM010",
                    f"variable {expression.name!r} may be uninitialized",
                    expression,
                )
            return symbol.type_name

        if isinstance(expression, AssignExpr):
            if not isinstance(expression.target, NameExpr):
                self._fail(
                    "SEM009",
                    "assignment target must be a variable name",
                    expression.target,
                )
            symbol = self._find_variable(expression.target.name)
            if symbol is None:
                self._fail(
                    "SEM002",
                    f"undeclared variable {expression.target.name!r}",
                    expression.target,
                )
            if symbol.is_const:
                self._fail(
                    "SEM003",
                    f"cannot assign to const variable {expression.target.name!r}",
                    expression.target,
                )
            value_type = self._expression_type(expression.value)
            self._require_assignable(
                symbol.type_name,
                value_type,
                f"assignment to {expression.target.name!r}",
                expression.value,
            )
            self.initialized.add(symbol.symbol_id)
            return symbol.type_name

        if isinstance(expression, UnaryExpr):
            if (
                expression.operator == "-"
                and isinstance(expression.operand, LiteralExpr)
                and expression.operand.type_name == "int"
                and expression.operand.value == _INT_MAX + 1
            ):
                return "int"
            operand_type = self._expression_type(expression.operand)
            if expression.operator == "!":
                if operand_type != "bool":
                    self._type_mismatch(
                        "bool", operand_type, "operand of '!'", expression
                    )
                return "bool"
            if operand_type not in {"int", "float"}:
                self._type_mismatch(
                    "int or float", operand_type, "unary operand", expression
                )
            if operand_type == "int":
                value = self._integer_constant(expression)
                if value is not None:
                    self._check_integer_range(value, expression)
            return operand_type

        if isinstance(expression, BinaryExpr):
            left_type = self._expression_type(expression.left)
            after_left = set(self.initialized)
            right_type = self._expression_type(expression.right)
            if expression.operator in {"&&", "||"}:
                self.initialized.intersection_update(after_left)
            result_type = self._binary_type(
                expression.operator, left_type, right_type, expression
            )
            if (
                result_type == "int"
                and expression.operator in {"+", "-", "*"}
                and left_type == right_type == "int"
            ):
                left_value = self._integer_constant(expression.left)
                right_value = self._integer_constant(expression.right)
                if left_value is not None and right_value is not None:
                    if expression.operator == "+":
                        value = left_value + right_value
                    elif expression.operator == "-":
                        value = left_value - right_value
                    else:
                        value = left_value * right_value
                    self._check_integer_range(value, expression)
            return result_type

        if isinstance(expression, CallExpr):
            return self._call_type(expression)
        if isinstance(expression, MemberExpr):
            self._fail(
                "SEM004",
                "module members must be called",
                expression,
            )

        self._fail(
            "SEM009",
            f"unsupported expression {type(expression).__name__}",
            expression,
        )

    def _binary_type(
        self, operator: str, left: str, right: str, node: Node
    ) -> str:
        if operator in {"&&", "||"}:
            if left != "bool" or right != "bool":
                self._type_mismatch(
                    "bool and bool", f"{left} and {right}", operator, node
                )
            return "bool"
        if operator in {"==", "!="}:
            if not self._same_equality_type(left, right):
                self._type_mismatch(
                    "matching comparable types", f"{left} and {right}", operator, node
                )
            return "bool"
        if operator in {"<", "<=", ">", ">="}:
            if left != right or left not in {"int", "float", "char"}:
                self._type_mismatch(
                    "matching numeric or char types",
                    f"{left} and {right}",
                    operator,
                    node,
                )
            return "bool"
        if operator == "+" and left == right == "string":
            return "string"
        if left != right or left not in {"int", "float"}:
            self._type_mismatch(
                "matching numeric types", f"{left} and {right}", operator, node
            )
        if operator == "%" and left != "int":
            self._type_mismatch("int", left, "operands of '%'", node)
        return left

    def _call_type(self, call: CallExpr) -> str:
        if isinstance(call.callee, MemberExpr):
            return self._module_call_type(call.callee, call.arguments, call)
        if not isinstance(call.callee, NameExpr):
            self._fail("SEM004", "only named functions can be called", call)
        name = call.callee.name
        if name == "print":
            for argument in call.arguments:
                argument_type = self._expression_type(argument)
                if argument_type == "void":
                    self._type_mismatch(
                        "printable value", "void", "print argument", argument
                    )
            return "void"
        if name == "input":
            if len(call.arguments) > 1:
                self._fail(
                    "SEM004",
                    "input expects zero or one string argument",
                    call,
                )
            if call.arguments:
                prompt_type = self._expression_type(call.arguments[0])
                self._require_assignable(
                    "string", prompt_type, "input prompt", call.arguments[0]
                )
            return "string"
        if self._find_variable(name) is not None:
            self._fail("SEM004", f"variable {name!r} is not callable", call)
        function = self.functions.get(name)
        if function is None:
            self._fail("SEM004", f"undeclared function {name!r}", call)
        if len(call.arguments) != len(function.parameter_types):
            self._fail(
                "SEM004",
                f"function {name!r} expects {len(function.parameter_types)} "
                f"argument(s), got {len(call.arguments)}",
                call,
            )
        for index, (argument, expected_type) in enumerate(
            zip(call.arguments, function.parameter_types), start=1
        ):
            actual_type = self._expression_type(argument)
            self._require_assignable(
                expected_type,
                actual_type,
                f"argument {index} to {name!r}",
                argument,
            )
        return function.return_type

    def _module_call_type(
        self, member: MemberExpr, arguments: list[Expr], call: CallExpr
    ) -> str:
        if not isinstance(member.object, NameExpr):
            self._fail(
                "SEM004",
                "module calls must use a module name and one member",
                member,
            )
        module_name = member.object.name
        module = _MODULE_SIGNATURES.get(module_name)
        if module is None:
            self._fail("SEM004", f"unknown module {module_name!r}", member.object)
        if module_name not in self.imported_modules:
            self._fail(
                "SEM004",
                f"module {module_name!r} is not imported; add 'import "
                f"{module_name};'",
                member.object,
            )
        overloads = module.get(member.name)
        if overloads is None:
            self._fail(
                "SEM004",
                f"unknown function {module_name}.{member.name}",
                member,
            )

        argument_types = [self._expression_type(argument) for argument in arguments]
        arity_matches = [
            signature
            for signature in overloads
            if len(signature.parameter_types) == len(arguments)
        ]
        if not arity_matches:
            counts = sorted({len(signature.parameter_types) for signature in overloads})
            expected_counts = " or ".join(str(count) for count in counts)
            self._fail(
                "SEM004",
                f"{module_name}.{member.name} expects {expected_counts} "
                f"argument(s), got {len(arguments)}",
                call,
            )

        for signature in arity_matches:
            if all(
                expected == actual or (expected == "string" and actual == "null")
                for expected, actual in zip(
                    signature.parameter_types, argument_types
                )
            ):
                return signature.return_type

        expected = " or ".join(
            "(" + ", ".join(signature.parameter_types) + ")"
            for signature in arity_matches
        )
        actual = "(" + ", ".join(argument_types) + ")"
        self._type_mismatch(
            expected,
            actual,
            f"arguments to {module_name}.{member.name}",
            call,
        )

    def _same_equality_type(self, left: str, right: str) -> bool:
        if left == right and left in _VALUE_TYPES | {"null"}:
            return True
        return (left == "null" and right == "string") or (
            left == "string" and right == "null"
        )

    def _require_bool(self, expression: Expr, context: str) -> None:
        actual_type = self._expression_type(expression)
        if actual_type != "bool":
            self._type_mismatch("bool", actual_type, context, expression)

    def _require_assignable(
        self, expected: str, actual: str, context: str, node: Node
    ) -> None:
        if expected == actual or (expected == "string" and actual == "null"):
            return
        self._type_mismatch(expected, actual, context, node)

    def _type_mismatch(
        self, expected: str, actual: str, context: str, node: Node
    ) -> None:
        self._fail(
            "SEM001",
            f"type mismatch in {context}: expected {expected}, got {actual}",
            node,
        )

    def _checked_type(self, type_ref: TypeRef, allow_void: bool) -> str:
        type_name = type_ref.name
        if type_name not in _ALL_TYPES:
            self._fail("SEM009", f"unknown type {type_name!r}", type_ref)
        if type_name == "void" and not allow_void:
            self._fail(
                "SEM009",
                "void is only valid as a function return type",
                type_ref,
            )
        return type_name

    def _declare_local(
        self, name: str, symbol: VariableSymbol, node: Node | None = None
    ) -> None:
        if name in _MODULE_NAMES:
            self._fail("SEM007", f"module name {name!r} is reserved", node)
        scope = self.scopes[-1]
        if name in scope:
            self._fail(
                "SEM007",
                f"duplicate declaration of {name!r} in the same scope",
                node,
            )
        scope[name] = symbol

    def _new_symbol(self, type_name: str, is_const: bool) -> VariableSymbol:
        symbol = VariableSymbol(type_name, is_const, self.next_symbol_id)
        self.next_symbol_id += 1
        return symbol

    def _integer_constant(self, expression: Expr) -> int | None:
        if isinstance(expression, LiteralExpr):
            if expression.type_name == "int" and isinstance(expression.value, int):
                return expression.value
            return None
        if isinstance(expression, UnaryExpr) and expression.operator in {"+", "-"}:
            value = self._integer_constant(expression.operand)
            if value is not None:
                return value if expression.operator == "+" else -value
        if isinstance(expression, BinaryExpr) and expression.operator in {
            "+",
            "-",
            "*",
        }:
            left = self._integer_constant(expression.left)
            right = self._integer_constant(expression.right)
            if left is not None and right is not None:
                if expression.operator == "+":
                    return left + right
                if expression.operator == "-":
                    return left - right
                return left * right
        return None

    def _check_integer_range(self, value: int, node: Node) -> None:
        if not _INT_MIN <= value <= _INT_MAX:
            self._fail(
                "SEM011",
                f"integer constant is outside signed 64-bit range: {value}",
                node,
            )

    def _find_variable(self, name: str) -> VariableSymbol | None:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def _fail(
        self, code: str, message: str, node: Node | None = None
    ) -> NoReturn:
        raise SemanticError(
            code,
            message,
            node.line if node is not None else None,
            node.column if node is not None else None,
        )


def analyze(program: Program) -> Program:
    return SemanticAnalyzer().analyze(program)
