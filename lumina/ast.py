from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TypeAlias


@dataclass(frozen=True, kw_only=True)
class Node:
    line: int | None = None
    column: int | None = None
    end_line: int | None = None
    end_column: int | None = None

    def __post_init__(self) -> None:
        if self.end_line is None:
            object.__setattr__(self, "end_line", self.line)
        if self.end_column is None and self.column is not None:
            object.__setattr__(self, "end_column", self.column + 1)


@dataclass(frozen=True)
class TypeRef(Node):
    name: str


@dataclass(frozen=True)
class Parameter(Node):
    type_ref: TypeRef
    name: str


@dataclass(frozen=True)
class FunctionDecl(Node):
    name: str
    parameters: list[Parameter]
    return_type: TypeRef
    body: BlockStmt


@dataclass(frozen=True)
class ImportDecl(Node):
    module_name: str
    module_path: str | None = None


@dataclass(frozen=True)
class ClassField(Node):
    type_ref: TypeRef
    name: str
    visibility: str


@dataclass(frozen=True)
class ClassMethod(Node):
    function: FunctionDecl
    visibility: str


@dataclass(frozen=True)
class ConstructorDecl(Node):
    name: str
    parameters: list[Parameter]
    body: BlockStmt
    visibility: str


@dataclass(frozen=True)
class ClassDecl(Node):
    name: str
    superclass: str | None
    fields: list[ClassField]
    methods: list[ClassMethod]
    constructor: ConstructorDecl | None


@dataclass(frozen=True)
class VarDecl(Node):
    type_ref: TypeRef
    name: str
    initializer: Expr | None
    is_const: bool = False


@dataclass(frozen=True)
class VarDeclGroup(Node):
    declarations: list[VarDecl]


@dataclass(frozen=True)
class DeleteStmt(Node):
    name: str


@dataclass(frozen=True)
class BlockStmt(Node):
    statements: list[Stmt]


@dataclass(frozen=True)
class IfStmt(Node):
    condition: Expr
    then_branch: Stmt
    else_branch: Stmt | None


@dataclass(frozen=True)
class WhileStmt(Node):
    condition: Expr
    body: Stmt


@dataclass(frozen=True)
class ForStmt(Node):
    initializer: VarDecl | VarDeclGroup | Expr | None
    condition: Expr | None
    increment: Expr | None
    body: Stmt


@dataclass(frozen=True)
class SwitchCase(Node):
    value: Expr | None
    statements: list[Stmt]


@dataclass(frozen=True)
class SwitchStmt(Node):
    expression: Expr
    cases: list[SwitchCase]


@dataclass(frozen=True)
class TryStmt(Node):
    try_block: BlockStmt
    error_type: TypeRef
    error_name: str
    catch_block: BlockStmt
    error_is_const: bool = False


@dataclass(frozen=True)
class BreakStmt(Node):
    pass


@dataclass(frozen=True)
class ContinueStmt(Node):
    pass


@dataclass(frozen=True)
class ReturnStmt(Node):
    value: Expr | None


@dataclass(frozen=True)
class ExprStmt(Node):
    expression: Expr


@dataclass(frozen=True)
class LiteralExpr(Node):
    value: object
    type_name: str | None = None


@dataclass(frozen=True)
class NameExpr(Node):
    name: str


@dataclass(frozen=True)
class MemberExpr(Node):
    object: Expr
    name: str


@dataclass(frozen=True)
class ThisExpr(Node):
    pass


@dataclass(frozen=True)
class SuperExpr(Node):
    pass


@dataclass(frozen=True)
class NewExpr(Node):
    class_name: str
    arguments: list[Expr]


@dataclass(frozen=True)
class NewArrayExpr(Node):
    element_type: str
    dimensions: list[Expr]


@dataclass(frozen=True)
class ArrayLiteralExpr(Node):
    elements: list[Expr]


@dataclass(frozen=True)
class IndexExpr(Node):
    array: Expr
    index: Expr


@dataclass(frozen=True)
class IncrementExpr(Node):
    target: Expr


@dataclass(frozen=True)
class DecrementExpr(Node):
    target: Expr


@dataclass(frozen=True)
class UnaryExpr(Node):
    operator: str
    operand: Expr


@dataclass(frozen=True)
class CastExpr(Node):
    target_type: TypeRef
    operand: Expr


@dataclass(frozen=True)
class BinaryExpr(Node):
    left: Expr
    operator: str
    right: Expr


@dataclass(frozen=True)
class TernaryExpr(Node):
    condition: Expr
    true_branch: Expr
    false_branch: Expr


@dataclass(frozen=True)
class AssignExpr(Node):
    target: Expr
    value: Expr


@dataclass(frozen=True)
class CompoundAssignExpr(Node):
    target: Expr
    operator: str
    value: Expr


@dataclass(frozen=True)
class CallExpr(Node):
    callee: Expr
    arguments: list[Expr]


Expr: TypeAlias = (
    LiteralExpr
    | NameExpr
    | MemberExpr
    | ThisExpr
    | SuperExpr
    | NewExpr
    | NewArrayExpr
    | ArrayLiteralExpr
    | IndexExpr
    | IncrementExpr
    | DecrementExpr
    | UnaryExpr
    | CastExpr
    | BinaryExpr
    | TernaryExpr
    | AssignExpr
    | CompoundAssignExpr
    | CallExpr
)
Stmt: TypeAlias = (
    VarDecl
    | VarDeclGroup
    | DeleteStmt
    | BlockStmt
    | IfStmt
    | WhileStmt
    | ForStmt
    | SwitchStmt
    | TryStmt
    | BreakStmt
    | ContinueStmt
    | ReturnStmt
    | ExprStmt
)
TopLevel: TypeAlias = ImportDecl | ClassDecl | FunctionDecl | Stmt


@dataclass(frozen=True)
class Program(Node):
    declarations: list[TopLevel]


def format_ast(node: object) -> str:
    """Render the AST as a stable, indented tree for front-end inspection."""
    lines: list[str] = []
    _format_node(node, 0, lines)
    return "\n".join(lines)


def _format_node(node: object, depth: int, lines: list[str]) -> None:
    indent = "  " * depth
    if isinstance(node, list):
        if not node:
            lines.append(f"{indent}[]")
        for item in node:
            _format_node(item, depth, lines)
        return
    if node is None:
        lines.append(f"{indent}None")
        return
    if not hasattr(node, "__dataclass_fields__"):
        lines.append(f"{indent}{node!r}")
        return

    lines.append(f"{indent}{type(node).__name__}")
    for field in fields(node):
        if field.name in {"line", "column", "end_line", "end_column"}:
            continue
        value = getattr(node, field.name)
        if hasattr(value, "__dataclass_fields__") or isinstance(value, list):
            lines.append(f"{indent}  {field.name}:")
            _format_node(value, depth + 2, lines)
        else:
            lines.append(f"{indent}  {field.name}: {value!r}")
