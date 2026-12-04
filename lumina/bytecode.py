from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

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
    LiteralExpr,
    MemberExpr,
    NameExpr,
    Program,
    ReturnStmt,
    Stmt,
    UnaryExpr,
    VarDecl,
    WhileStmt,
)
from lumina.semantic import analyze


class Op(Enum):
    CONSTANT = auto()
    LOAD_LOCAL = auto()
    STORE_LOCAL = auto()
    LOAD_GLOBAL = auto()
    STORE_GLOBAL = auto()
    DUP = auto()
    POP = auto()
    ADD = auto()
    SUBTRACT = auto()
    MULTIPLY = auto()
    DIVIDE = auto()
    MODULO = auto()
    NEGATE = auto()
    NOT = auto()
    EQUAL = auto()
    NOT_EQUAL = auto()
    LESS = auto()
    LESS_EQUAL = auto()
    GREATER = auto()
    GREATER_EQUAL = auto()
    JUMP = auto()
    JUMP_IF_FALSE = auto()
    JUMP_IF_TRUE = auto()
    CALL = auto()
    CALL_MODULE = auto()
    RETURN = auto()


@dataclass(frozen=True)
class Instruction:
    op: Op
    operand: int | tuple[str, int] | tuple[str, str, int] | None = None
    line: int | None = None
    column: int | None = None


@dataclass(frozen=True)
class CodeChunk:
    name: str
    instructions: list[Instruction]
    parameter_count: int
    local_count: int


@dataclass(frozen=True)
class BytecodeProgram:
    constants: list[object]
    global_names: list[str]
    functions: dict[str, CodeChunk]
    initializer: CodeChunk


@dataclass
class _LoopContext:
    continue_target: int | None
    break_jumps: list[int]
    continue_jumps: list[int]


class BytecodeCompiler:
    def __init__(self) -> None:
        self.constants: list[object] = []
        self.global_names: list[str] = []
        self.global_slots: dict[str, int] = {}
        self.functions: dict[str, CodeChunk] = {}
        self.instructions: list[Instruction] = []
        self.scopes: list[dict[str, int]] = []
        self.local_count = 0
        self.loops: list[_LoopContext] = []

    def compile(self, program: Program) -> BytecodeProgram:
        checked_program = analyze(program)
        self.constants = []
        self.global_names = []
        self.global_slots = {}
        self.functions = {}

        for declaration in checked_program.declarations:
            if isinstance(declaration, VarDecl):
                self.global_slots[declaration.name] = len(self.global_names)
                self.global_names.append(declaration.name)

        initializer = self._compile_initializer(checked_program)
        functions = {
            declaration.name: self._compile_function(declaration)
            for declaration in checked_program.declarations
            if isinstance(declaration, FunctionDecl)
        }
        return BytecodeProgram(
            self.constants,
            self.global_names,
            functions,
            initializer,
        )

    def _compile_initializer(self, program: Program) -> CodeChunk:
        self._begin_chunk()
        for declaration in program.declarations:
            if isinstance(declaration, VarDecl) and declaration.initializer is not None:
                self._compile_expression(declaration.initializer)
                self._emit(
                    Op.STORE_GLOBAL,
                    self.global_slots[declaration.name],
                    declaration,
                )
        self._emit(Op.CONSTANT, self._add_constant(None), program)
        self._emit(Op.RETURN, node=program)
        return self._finish_chunk("<globals>", 0)

    def _compile_function(self, function: FunctionDecl) -> CodeChunk:
        self._begin_chunk()
        self.scopes.append({})
        try:
            for parameter in function.parameters:
                self._declare_local(parameter.name)
            for statement in function.body.statements:
                self._compile_statement(statement)
            self._emit(Op.CONSTANT, self._add_constant(None), function)
            self._emit(Op.RETURN, node=function)
            return self._finish_chunk(function.name, len(function.parameters))
        finally:
            self.scopes.clear()
            self.loops.clear()

    def _begin_chunk(self) -> None:
        self.instructions = []
        self.scopes = []
        self.local_count = 0
        self.loops = []

    def _finish_chunk(self, name: str, parameter_count: int) -> CodeChunk:
        return CodeChunk(
            name,
            self.instructions,
            parameter_count,
            self.local_count,
        )

    def _compile_statement(self, statement: Stmt) -> None:
        if isinstance(statement, VarDecl):
            slot = self._declare_local(statement.name)
            if statement.initializer is not None:
                self._compile_expression(statement.initializer)
                self._emit(Op.STORE_LOCAL, slot, statement)
            return
        if isinstance(statement, BlockStmt):
            self.scopes.append({})
            try:
                for child in statement.statements:
                    self._compile_statement(child)
            finally:
                self.scopes.pop()
            return
        if isinstance(statement, ExprStmt):
            self._compile_expression(statement.expression)
            self._emit(Op.POP, node=statement)
            return
        if isinstance(statement, IfStmt):
            self._compile_expression(statement.condition)
            else_jump = self._emit(Op.JUMP_IF_FALSE, -1, statement)
            self._compile_scoped(statement.then_branch)
            if statement.else_branch is not None:
                end_jump = self._emit(Op.JUMP, -1, statement)
                self._patch(else_jump, len(self.instructions))
                self._compile_scoped(statement.else_branch)
                self._patch(end_jump, len(self.instructions))
            else:
                self._patch(else_jump, len(self.instructions))
            return
        if isinstance(statement, WhileStmt):
            condition_start = len(self.instructions)
            self._compile_expression(statement.condition)
            exit_jump = self._emit(Op.JUMP_IF_FALSE, -1, statement)
            loop = _LoopContext(condition_start, [], [])
            self.loops.append(loop)
            self._compile_scoped(statement.body)
            self._emit(Op.JUMP, condition_start, statement)
            exit_target = len(self.instructions)
            self._patch(exit_jump, exit_target)
            self._patch_loop_jumps(loop, exit_target, condition_start)
            self.loops.pop()
            return
        if isinstance(statement, ForStmt):
            self.scopes.append({})
            try:
                if isinstance(statement.initializer, VarDecl):
                    self._compile_statement(statement.initializer)
                elif isinstance(statement.initializer, Expr):
                    self._compile_expression(statement.initializer)
                    self._emit(Op.POP, node=statement)

                condition_start = len(self.instructions)
                exit_jump: int | None = None
                if statement.condition is not None:
                    self._compile_expression(statement.condition)
                    exit_jump = self._emit(Op.JUMP_IF_FALSE, -1, statement)

                loop = _LoopContext(None, [], [])
                self.loops.append(loop)
                self._compile_scoped(statement.body)
                increment_start = len(self.instructions)
                if statement.increment is not None:
                    self._compile_expression(statement.increment)
                    self._emit(Op.POP, node=statement)
                self._emit(Op.JUMP, condition_start, statement)
                exit_target = len(self.instructions)
                if exit_jump is not None:
                    self._patch(exit_jump, exit_target)
                self._patch_loop_jumps(loop, exit_target, increment_start)
                self.loops.pop()
            finally:
                self.scopes.pop()
            return
        if isinstance(statement, BreakStmt):
            if not self.loops:
                raise ValueError("unvalidated break statement")
            jump = self._emit(Op.JUMP, -1, statement)
            self.loops[-1].break_jumps.append(jump)
            return
        if isinstance(statement, ContinueStmt):
            if not self.loops:
                raise ValueError("unvalidated continue statement")
            loop = self.loops[-1]
            if loop.continue_target is None:
                loop.continue_jumps.append(
                    self._emit(Op.JUMP, -1, statement)
                )
            else:
                self._emit(Op.JUMP, loop.continue_target, statement)
            return
        if isinstance(statement, ReturnStmt):
            if statement.value is None:
                self._emit(Op.CONSTANT, self._add_constant(None), statement)
            else:
                self._compile_expression(statement.value)
            self._emit(Op.RETURN, node=statement)
            return
        raise ValueError(f"unsupported statement: {type(statement).__name__}")

    def _compile_scoped(self, statement: Stmt) -> None:
        self.scopes.append({})
        try:
            self._compile_statement(statement)
        finally:
            self.scopes.pop()

    def _compile_expression(self, expression: Expr) -> None:
        if isinstance(expression, LiteralExpr):
            self._emit(
                Op.CONSTANT, self._add_constant(expression.value), expression
            )
            return
        if isinstance(expression, NameExpr):
            kind, slot = self._resolve_name(expression.name)
            self._emit(
                Op.LOAD_LOCAL if kind == "local" else Op.LOAD_GLOBAL,
                slot,
                expression,
            )
            return
        if isinstance(expression, AssignExpr):
            if not isinstance(expression.target, NameExpr):
                raise ValueError("unvalidated assignment target")
            self._compile_expression(expression.value)
            self._emit(Op.DUP, node=expression)
            kind, slot = self._resolve_name(expression.target.name)
            self._emit(
                Op.STORE_LOCAL if kind == "local" else Op.STORE_GLOBAL,
                slot,
                expression,
            )
            return
        if isinstance(expression, UnaryExpr):
            self._compile_expression(expression.operand)
            operation = {"!": Op.NOT, "-": Op.NEGATE, "+": None}[
                expression.operator
            ]
            if operation is not None:
                self._emit(operation, node=expression)
            return
        if isinstance(expression, BinaryExpr):
            self._compile_binary(expression)
            return
        if isinstance(expression, CallExpr):
            for argument in expression.arguments:
                self._compile_expression(argument)
            if isinstance(expression.callee, NameExpr):
                self._emit(
                    Op.CALL,
                    (expression.callee.name, len(expression.arguments)),
                    expression,
                )
            elif (
                isinstance(expression.callee, MemberExpr)
                and isinstance(expression.callee.object, NameExpr)
            ):
                self._emit(
                    Op.CALL_MODULE,
                    (
                        expression.callee.object.name,
                        expression.callee.name,
                        len(expression.arguments),
                    ),
                    expression,
                )
            else:
                raise ValueError("unvalidated call target")
            return
        if isinstance(expression, MemberExpr):
            raise ValueError("unvalidated module member value")
        raise ValueError(f"unsupported expression: {type(expression).__name__}")

    def _compile_binary(self, expression: BinaryExpr) -> None:
        if expression.operator == "&&":
            self._compile_expression(expression.left)
            self._emit(Op.DUP, node=expression)
            end_jump = self._emit(Op.JUMP_IF_FALSE, -1, expression)
            self._emit(Op.POP, node=expression)
            self._compile_expression(expression.right)
            self._patch(end_jump, len(self.instructions))
            return
        if expression.operator == "||":
            self._compile_expression(expression.left)
            self._emit(Op.DUP, node=expression)
            end_jump = self._emit(Op.JUMP_IF_TRUE, -1, expression)
            self._emit(Op.POP, node=expression)
            self._compile_expression(expression.right)
            self._patch(end_jump, len(self.instructions))
            return

        self._compile_expression(expression.left)
        self._compile_expression(expression.right)
        operations = {
            "+": Op.ADD,
            "-": Op.SUBTRACT,
            "*": Op.MULTIPLY,
            "/": Op.DIVIDE,
            "%": Op.MODULO,
            "==": Op.EQUAL,
            "!=": Op.NOT_EQUAL,
            "<": Op.LESS,
            "<=": Op.LESS_EQUAL,
            ">": Op.GREATER,
            ">=": Op.GREATER_EQUAL,
        }
        self._emit(operations[expression.operator], node=expression)

    def _declare_local(self, name: str) -> int:
        slot = self.local_count
        self.local_count += 1
        self.scopes[-1][name] = slot
        return slot

    def _resolve_name(self, name: str) -> tuple[str, int]:
        for scope in reversed(self.scopes):
            if name in scope:
                return "local", scope[name]
        if name in self.global_slots:
            return "global", self.global_slots[name]
        raise ValueError(f"unresolved variable {name!r} in checked AST")

    def _add_constant(self, value: object) -> int:
        self.constants.append(value)
        return len(self.constants) - 1

    def _emit(
        self,
        op: Op,
        operand: int | tuple[str, int] | tuple[str, str, int] | None = None,
        node: object | None = None,
    ) -> int:
        line = getattr(node, "line", None)
        column = getattr(node, "column", None)
        self.instructions.append(Instruction(op, operand, line, column))
        return len(self.instructions) - 1

    def _patch(self, index: int, target: int) -> None:
        instruction = self.instructions[index]
        self.instructions[index] = Instruction(
            instruction.op,
            target,
            instruction.line,
            instruction.column,
        )

    def _patch_loop_jumps(
        self, loop: _LoopContext, break_target: int, continue_target: int
    ) -> None:
        for jump in loop.break_jumps:
            self._patch(jump, break_target)
        for jump in loop.continue_jumps:
            self._patch(jump, continue_target)


def compile_program(program: Program) -> BytecodeProgram:
    return BytecodeCompiler().compile(program)


def format_bytecode(program: BytecodeProgram) -> str:
    lines = ["Constants:"]
    lines.extend(f"  {index}: {value!r}" for index, value in enumerate(program.constants))
    lines.append("Globals:")
    lines.extend(f"  {index}: {name}" for index, name in enumerate(program.global_names))
    chunks = [program.initializer, *program.functions.values()]
    for chunk in chunks:
        lines.append(
            f"Chunk {chunk.name} (params={chunk.parameter_count}, locals={chunk.local_count}):"
        )
        for index, instruction in enumerate(chunk.instructions):
            operand = (
                ""
                if instruction.operand is None
                else f" {instruction.operand!r}"
            )
            location = (
                f" ; {instruction.line}:{instruction.column}"
                if instruction.line is not None
                else ""
            )
            lines.append(f"  {index:04d} {instruction.op.name}{operand}{location}")
    return "\n".join(lines)
