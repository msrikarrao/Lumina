from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path

from lumina.ast import (
    AssignExpr,
    ArrayLiteralExpr,
    BinaryExpr,
    BlockStmt,
    BreakStmt,
    CallExpr,
    CastExpr,
    ClassDecl,
    CompoundAssignExpr,
    ContinueStmt,
    DecrementExpr,
    DeleteStmt,
    Expr,
    ExprStmt,
    ForStmt,
    FunctionDecl,
    IfStmt,
    IncrementExpr,
    IndexExpr,
    LiteralExpr,
    MemberExpr,
    NameExpr,
    NewArrayExpr,
    NewExpr,
    Program,
    ReturnStmt,
    Stmt,
    SwitchStmt,
    SuperExpr,
    TernaryExpr,
    ThisExpr,
    TryStmt,
    UnaryExpr,
    VarDecl,
    VarDeclGroup,
    WhileStmt,
)
from lumina.semantic import analyze
from lumina.modules import load_imports


class Op(Enum):
    CONSTANT = auto()
    LOAD_LOCAL = auto()
    STORE_LOCAL = auto()
    DELETE_LOCAL = auto()
    LOAD_GLOBAL = auto()
    STORE_GLOBAL = auto()
    DELETE_GLOBAL = auto()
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
    STRING_TO_CHARS = auto()
    ARRAY_BUILD = auto()
    ARRAY_NEW = auto()
    ARRAY_GET = auto()
    ARRAY_SET = auto()
    ARRAY_COMPOUND = auto()
    NEW_OBJECT = auto()
    GET_FIELD = auto()
    SET_FIELD = auto()
    CALL_METHOD = auto()
    SUPER_CALL = auto()
    INCREMENT = auto()
    DECREMENT = auto()
    RETURN = auto()
    CAST = auto()


@dataclass(frozen=True)
class Instruction:
    op: Op
    operand: int | str | tuple[str, int] | tuple[str, str, int] | None = None
    line: int | None = None
    column: int | None = None
    end_line: int | None = None
    end_column: int | None = None


@dataclass(frozen=True)
class ExceptionHandler:
    start: int
    end: int
    target: int
    error_slot: int


@dataclass(frozen=True)
class CodeChunk:
    name: str
    instructions: list[Instruction]
    parameter_count: int
    local_count: int
    handlers: list[ExceptionHandler] = field(default_factory=list)


@dataclass(frozen=True)
class BytecodeProgram:
    constants: list[object]
    global_names: list[str]
    functions: dict[str, CodeChunk]
    initializer: CodeChunk
    class_fields: dict[str, dict[str, str]] = field(default_factory=dict)
    class_parents: dict[str, str | None] = field(default_factory=dict)
    class_methods: dict[str, dict[str, str]] = field(default_factory=dict)
    class_constructors: dict[str, str] = field(default_factory=dict)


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
        self.current_class: str | None = None
        self._class_declarations: list[ClassDecl] = []
        self.instructions: list[Instruction] = []
        self.scopes: list[dict[str, int]] = []
        self.local_count = 0
        self.max_local_count = 0
        self.loops: list[_LoopContext] = []
        self.break_contexts: list[list[int]] = []
        self.handlers: list[ExceptionHandler] = []

    def compile(self, program: Program) -> BytecodeProgram:
        checked_program = analyze(program)
        self.constants = []
        self.global_names = []
        self.global_slots = {}
        self.functions = {}
        for declaration in checked_program.declarations:
            if (
                isinstance(declaration, VarDecl)
                and declaration.name not in self.global_slots
            ):
                self.global_slots[declaration.name] = len(self.global_names)
                self.global_names.append(declaration.name)

        self._class_declarations = [
            declaration
            for declaration in checked_program.declarations
            if isinstance(declaration, ClassDecl)
        ]
        initializer = self._compile_initializer(checked_program)
        functions = {
            declaration.name: self._compile_function(declaration)
            for declaration in checked_program.declarations
            if isinstance(declaration, FunctionDecl)
        }
        class_fields, class_parents, class_methods, class_constructors = (
            self._compile_classes(checked_program.declarations, functions)
        )
        return BytecodeProgram(
            self.constants,
            self.global_names,
            functions,
            initializer,
            class_fields,
            class_parents,
            class_methods,
            class_constructors,
        )

    def _compile_classes(
        self, declarations: list[object], functions: dict[str, CodeChunk]
    ) -> tuple[
        dict[str, dict[str, str]],
        dict[str, str | None],
        dict[str, dict[str, str]],
        dict[str, str],
    ]:
        classes = [
            declaration
            for declaration in declarations
            if isinstance(declaration, ClassDecl)
        ]
        self._class_declarations = classes
        class_fields: dict[str, dict[str, str]] = {}
        class_parents = {
            declaration.name: declaration.superclass for declaration in classes
        }
        class_methods: dict[str, dict[str, str]] = {}
        class_constructors: dict[str, str] = {}

        def compile_class(class_decl: ClassDecl) -> None:
            if class_decl.name in class_fields:
                return
            fields = (
                dict(class_fields[class_decl.superclass])
                if class_decl.superclass is not None
                else {}
            )
            fields.update(
                (item.name, item.type_ref.name) for item in class_decl.fields
            )
            class_fields[class_decl.name] = fields
            methods = (
                dict(class_methods[class_decl.superclass])
                if class_decl.superclass is not None
                else {}
            )
            for method in class_decl.methods:
                key = f"{class_decl.name}.{method.function.name}"
                functions[key] = self._compile_class_function(
                    method.function, class_decl.name
                )
                methods[method.function.name] = key
            class_methods[class_decl.name] = methods
            constructor_key = f"{class_decl.name}.__init__"
            functions[constructor_key] = self._compile_constructor(class_decl)
            class_constructors[class_decl.name] = constructor_key

        pending = list(classes)
        while pending:
            ready = next(
                (
                    declaration
                    for declaration in pending
                    if declaration.superclass is None
                    or declaration.superclass in class_fields
                ),
                None,
            )
            if ready is None:
                raise ValueError("unvalidated class inheritance")
            compile_class(ready)
            pending.remove(ready)
        return class_fields, class_parents, class_methods, class_constructors

    def _compile_class_function(
        self, function: FunctionDecl, class_name: str
    ) -> CodeChunk:
        self._begin_chunk()
        self.current_class = class_name
        self.scopes.append({})
        try:
            self._declare_local("this")
            for parameter in function.parameters:
                self._declare_local(parameter.name)
            for statement in function.body.statements:
                self._compile_statement(statement)
            self._emit(Op.CONSTANT, self._add_constant(None), function)
            self._emit(Op.RETURN, node=function)
            return self._finish_chunk(
                f"{class_name}.{function.name}", len(function.parameters) + 1
            )
        finally:
            self.scopes.clear()
            self.loops.clear()
            self.current_class = None

    def _compile_constructor(self, class_decl: ClassDecl) -> CodeChunk:
        self._begin_chunk()
        self.current_class = class_decl.name
        self.scopes.append({})
        try:
            self._declare_local("this")
            constructor = class_decl.constructor
            if constructor is not None:
                for parameter in constructor.parameters:
                    self._declare_local(parameter.name)
                has_super = bool(
                    constructor.body.statements
                    and isinstance(constructor.body.statements[0], ExprStmt)
                    and isinstance(
                        constructor.body.statements[0].expression, CallExpr
                    )
                    and isinstance(
                        constructor.body.statements[0].expression.callee, SuperExpr
                    )
                )
                if class_decl.superclass is not None and not has_super:
                    self._emit(Op.LOAD_LOCAL, 0, constructor)
                    self._emit(
                        Op.SUPER_CALL,
                        (class_decl.superclass, "__init__", 0),
                        constructor,
                    )
                    self._emit(Op.POP, node=constructor)
                for statement in constructor.body.statements:
                    self._compile_statement(statement)
                name = constructor.name
                parameter_count = len(constructor.parameters) + 1
                node: object = constructor
            else:
                if class_decl.superclass is not None:
                    self._emit(Op.LOAD_LOCAL, 0, class_decl)
                    self._emit(
                        Op.SUPER_CALL,
                        (class_decl.superclass, "__init__", 0),
                        class_decl,
                    )
                    self._emit(Op.POP, node=class_decl)
                name = class_decl.name
                parameter_count = 1
                node = class_decl
            self._emit(Op.CONSTANT, self._add_constant(None), node)
            self._emit(Op.RETURN, node=node)
            return self._finish_chunk(
                f"{class_decl.name}.__init__", parameter_count
            )
        finally:
            self.scopes.clear()
            self.loops.clear()
            self.current_class = None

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
            elif isinstance(declaration, DeleteStmt):
                self._emit(
                    Op.DELETE_GLOBAL,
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
        self.max_local_count = 0
        self.loops = []
        self.break_contexts = []
        self.handlers = []

    def _finish_chunk(self, name: str, parameter_count: int) -> CodeChunk:
        return CodeChunk(
            name,
            self.instructions,
            parameter_count,
            self.max_local_count,
            self.handlers,
        )

    def _compile_statement(self, statement: Stmt) -> None:
        if isinstance(statement, VarDecl):
            slot = self._declare_local(statement.name)
            if statement.initializer is not None:
                self._compile_expression(statement.initializer)
                self._emit(Op.STORE_LOCAL, slot, statement)
            return
        if isinstance(statement, VarDeclGroup):
            for declaration in statement.declarations:
                self._compile_statement(declaration)
            return
        if isinstance(statement, DeleteStmt):
            resolved = self._resolve_name_optional(statement.name)
            if resolved is None:
                raise ValueError(f"unresolved variable {statement.name!r}")
            kind, slot = resolved
            self._emit(
                Op.DELETE_LOCAL if kind == "local" else Op.DELETE_GLOBAL,
                slot,
                statement,
            )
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
        if isinstance(statement, SwitchStmt):
            self._compile_switch(statement)
            return
        if isinstance(statement, TryStmt):
            self._compileTry(statement)
            return
        if isinstance(statement, WhileStmt):
            condition_start = len(self.instructions)
            self._compile_expression(statement.condition)
            exit_jump = self._emit(Op.JUMP_IF_FALSE, -1, statement)
            loop = _LoopContext(condition_start, [], [])
            self.loops.append(loop)
            self.break_contexts.append(loop.break_jumps)
            self._compile_scoped(statement.body)
            self._emit(Op.JUMP, condition_start, statement)
            exit_target = len(self.instructions)
            self._patch(exit_jump, exit_target)
            self._patch_loop_jumps(loop, exit_target, condition_start)
            self.break_contexts.pop()
            self.loops.pop()
            return
        if isinstance(statement, ForStmt):
            self.scopes.append({})
            try:
                if isinstance(statement.initializer, VarDecl):
                    self._compile_statement(statement.initializer)
                elif isinstance(statement.initializer, VarDeclGroup):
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
                self.break_contexts.append(loop.break_jumps)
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
                self.break_contexts.pop()
                self.loops.pop()
            finally:
                self.scopes.pop()
            return
        if isinstance(statement, BreakStmt):
            if not self.break_contexts:
                raise ValueError("unvalidated break statement")
            jump = self._emit(Op.JUMP, -1, statement)
            self.break_contexts[-1].append(jump)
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

    def _compile_switch(self, statement: SwitchStmt) -> None:
        saved_local_count = self.local_count
        self.scopes.append({})
        selector_slot = self._declare_local("<switch>")
        self._compile_expression(statement.expression)
        self._emit(Op.STORE_LOCAL, selector_slot, statement)

        dispatch_jumps: list[tuple[int, int]] = []
        default_case: int | None = None
        for case_index, case in enumerate(statement.cases):
            if case.value is None:
                default_case = case_index
                continue
            self._emit(Op.LOAD_LOCAL, selector_slot, case)
            self._compile_expression(case.value)
            self._emit(Op.EQUAL, node=case)
            dispatch_jumps.append(
                (self._emit(Op.JUMP_IF_TRUE, -1, case), case_index)
            )
        default_jump = self._emit(Op.JUMP, -1, statement)

        case_targets: list[int] = []
        break_jumps: list[int] = []
        self.break_contexts.append(break_jumps)
        try:
            for case in statement.cases:
                case_targets.append(len(self.instructions))
                self.scopes.append({})
                try:
                    for child in case.statements:
                        self._compile_statement(child)
                finally:
                    self.scopes.pop()
        finally:
            self.break_contexts.pop()

        cleanup_target = len(self.instructions)
        for jump, case_index in dispatch_jumps:
            self._patch(jump, case_targets[case_index])
        self._patch(
            default_jump,
            case_targets[default_case]
            if default_case is not None
            else cleanup_target,
        )
        for jump in break_jumps:
            self._patch(jump, cleanup_target)
        self._emit(Op.DELETE_LOCAL, selector_slot, statement)
        self.scopes.pop()
        self.local_count = saved_local_count

    def _compileTry(self, statement: TryStmt) -> None:
        start = len(self.instructions)
        self._compile_scoped(statement.try_block)
        end = len(self.instructions)
        skipCatch = self._emit(Op.JUMP, -1, statement)
        catchTarget = len(self.instructions)
        self.scopes.append({})
        try:
            errorSlot = self._declare_local(statement.error_name)
            for child in statement.catch_block.statements:
                self._compile_statement(child)
        finally:
            self.scopes.pop()
        self._patch(skipCatch, len(self.instructions))
        self.handlers.append(ExceptionHandler(start, end, catchTarget, errorSlot))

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
            resolved = self._resolve_name_optional(expression.name)
            if resolved is not None:
                kind, slot = resolved
                self._emit(
                    Op.LOAD_LOCAL if kind == "local" else Op.LOAD_GLOBAL,
                    slot,
                    expression,
                )
            elif self._class_field_exists(self.current_class, expression.name):
                self._emit(Op.LOAD_LOCAL, 0, expression)
                self._emit(Op.GET_FIELD, expression.name, expression)
            else:
                raise ValueError(f"unresolved variable {expression.name!r}")
            return
        if isinstance(expression, AssignExpr):
            if isinstance(expression.target, MemberExpr):
                self._compile_expression(expression.target.object)
                self._compile_expression(expression.value)
                self._emit(Op.SET_FIELD, expression.target.name, expression)
                return
            if isinstance(expression.target, IndexExpr):
                self._compile_expression(expression.target.array)
                self._compile_expression(expression.target.index)
                self._compile_expression(expression.value)
                self._emit(Op.ARRAY_SET, node=expression)
                return
            if not isinstance(expression.target, NameExpr):
                raise ValueError("unvalidated assignment target")
            resolved = self._resolve_name_optional(expression.target.name)
            if resolved is not None:
                self._compile_expression(expression.value)
                self._emit(Op.DUP, node=expression)
                kind, slot = resolved
                self._emit(
                    Op.STORE_LOCAL if kind == "local" else Op.STORE_GLOBAL,
                    slot,
                    expression,
                )
            elif self._class_field_exists(
                self.current_class, expression.target.name
            ):
                self._emit(Op.LOAD_LOCAL, 0, expression)
                self._compile_expression(expression.value)
                self._emit(Op.SET_FIELD, expression.target.name, expression)
            else:
                raise ValueError(
                    f"unresolved assignment target {expression.target.name!r}"
                )
            return
        if isinstance(expression, CompoundAssignExpr):
            operation = {
                "+": Op.ADD,
                "-": Op.SUBTRACT,
                "*": Op.MULTIPLY,
                "/": Op.DIVIDE,
                "%": Op.MODULO,
            }[expression.operator]
            if isinstance(expression.target, MemberExpr):
                self._compile_expression(expression.target.object)
                self._emit(Op.DUP, node=expression)
                self._emit(Op.GET_FIELD, expression.target.name, expression)
                self._compile_expression(expression.value)
                self._emit(operation, node=expression)
                self._emit(Op.SET_FIELD, expression.target.name, expression)
                return
            if isinstance(expression.target, IndexExpr):
                self._compile_expression(expression.target.array)
                self._compile_expression(expression.target.index)
                self._compile_expression(expression.value)
                self._emit(Op.ARRAY_COMPOUND, expression.operator, expression)
                return
            raise ValueError("unvalidated compound assignment target")
        if isinstance(expression, ArrayLiteralExpr):
            for element in expression.elements:
                self._compile_expression(element)
            self._emit(Op.ARRAY_BUILD, len(expression.elements), expression)
            return
        if isinstance(expression, NewArrayExpr):
            for size in expression.dimensions:
                self._compile_expression(size)
            self._emit(
                Op.ARRAY_NEW,
                (expression.element_type, len(expression.dimensions)),
                expression,
            )
            return
        if isinstance(expression, IndexExpr):
            self._compile_expression(expression.array)
            self._compile_expression(expression.index)
            self._emit(Op.ARRAY_GET, node=expression)
            return
        if isinstance(expression, MemberExpr):
            self._compile_expression(expression.object)
            self._emit(Op.GET_FIELD, expression.name, expression)
            return
        if isinstance(expression, ThisExpr):
            self._emit(Op.LOAD_LOCAL, 0, expression)
            return
        if isinstance(expression, SuperExpr):
            raise ValueError("unvalidated super expression")
        if isinstance(expression, NewExpr):
            for argument in expression.arguments:
                self._compile_expression(argument)
            self._emit(
                Op.NEW_OBJECT,
                (expression.class_name, len(expression.arguments)),
                expression,
            )
            self._emit(Op.POP, node=expression)
            return
        if isinstance(expression, IncrementExpr):
            if not isinstance(expression.target, NameExpr):
                raise ValueError("unvalidated increment target")
            resolved = self._resolve_name_optional(expression.target.name)
            if resolved is None and self._class_field_exists(
                self.current_class, expression.target.name
            ):
                self._emit(Op.LOAD_LOCAL, 0, expression)
                self._emit(Op.DUP, node=expression)
                self._emit(Op.GET_FIELD, expression.target.name, expression)
                self._emit(Op.INCREMENT, node=expression)
                self._emit(Op.SET_FIELD, expression.target.name, expression)
                return
            if resolved is None:
                raise ValueError("unresolved increment target")
            kind, slot = resolved
            load_op = Op.LOAD_LOCAL if kind == "local" else Op.LOAD_GLOBAL
            store_op = Op.STORE_LOCAL if kind == "local" else Op.STORE_GLOBAL
            self._emit(load_op, slot, expression)
            self._emit(Op.INCREMENT, node=expression)
            self._emit(Op.DUP, node=expression)
            self._emit(store_op, slot, expression)
            return
        if isinstance(expression, DecrementExpr):
            if not isinstance(expression.target, NameExpr):
                raise ValueError("unvalidated decrement target")
            resolved = self._resolve_name_optional(expression.target.name)
            if resolved is None and self._class_field_exists(
                self.current_class, expression.target.name
            ):
                self._emit(Op.LOAD_LOCAL, 0, expression)
                self._emit(Op.DUP, node=expression)
                self._emit(Op.GET_FIELD, expression.target.name, expression)
                self._emit(Op.DECREMENT, node=expression)
                self._emit(Op.SET_FIELD, expression.target.name, expression)
                return
            if resolved is None:
                raise ValueError("unresolved decrement target")
            kind, slot = resolved
            load_op = Op.LOAD_LOCAL if kind == "local" else Op.LOAD_GLOBAL
            store_op = Op.STORE_LOCAL if kind == "local" else Op.STORE_GLOBAL
            self._emit(load_op, slot, expression)
            self._emit(Op.DECREMENT, node=expression)
            self._emit(Op.DUP, node=expression)
            self._emit(store_op, slot, expression)
            return
        if isinstance(expression, UnaryExpr):
            self._compile_expression(expression.operand)
            operation = {"!": Op.NOT, "-": Op.NEGATE, "+": None}[
                expression.operator
            ]
            if operation is not None:
                self._emit(operation, node=expression)
            return
        if isinstance(expression, CastExpr):
            self._compile_expression(expression.operand)
            self._emit(Op.CAST, expression.target_type.name, expression)
            return
        if isinstance(expression, BinaryExpr):
            self._compile_binary(expression)
            return
        if isinstance(expression, TernaryExpr):
            self._compile_expression(expression.condition)
            false_jump = self._emit(Op.JUMP_IF_FALSE, -1, expression)
            self._compile_expression(expression.true_branch)
            end_jump = self._emit(Op.JUMP, -1, expression)
            self._patch(false_jump, len(self.instructions))
            self._compile_expression(expression.false_branch)
            self._patch(end_jump, len(self.instructions))
            return
        if isinstance(expression, CallExpr):
            if isinstance(expression.callee, NameExpr):
                if any(
                    declaration.name == expression.callee.name
                    for declaration in self._class_declarations
                ):
                    self._compile_expression(expression.arguments[0])
                    self._emit(Op.CAST, expression.callee.name, expression)
                    return
                if (
                    self.current_class is not None
                    and self._class_method_exists(
                        self.current_class, expression.callee.name
                    )
                ):
                    self._emit(Op.LOAD_LOCAL, 0, expression)
                    for argument in expression.arguments:
                        self._compile_expression(argument)
                    self._emit(
                        Op.CALL_METHOD,
                        (expression.callee.name, len(expression.arguments)),
                        expression,
                    )
                    return
                for argument in expression.arguments:
                    self._compile_expression(argument)
                self._emit(
                    Op.CALL,
                    (expression.callee.name, len(expression.arguments)),
                    expression,
                )
            elif isinstance(expression.callee, SuperExpr):
                if self.current_class is None:
                    raise ValueError("unvalidated super constructor call")
                parent = self._class_parent(self.current_class)
                if parent is None:
                    raise ValueError("unvalidated superclass constructor call")
                self._emit(Op.LOAD_LOCAL, 0, expression)
                for argument in expression.arguments:
                    self._compile_expression(argument)
                self._emit(
                    Op.SUPER_CALL,
                    (parent, "__init__", len(expression.arguments)),
                    expression,
                )
            elif isinstance(expression.callee, MemberExpr) and isinstance(
                expression.callee.object, SuperExpr
            ):
                if self.current_class is None:
                    raise ValueError("unvalidated super method call")
                parent = self._class_parent(self.current_class)
                if parent is None:
                    raise ValueError("unvalidated super method call")
                self._emit(Op.LOAD_LOCAL, 0, expression)
                for argument in expression.arguments:
                    self._compile_expression(argument)
                self._emit(
                    Op.SUPER_CALL,
                    (parent, expression.callee.name, len(expression.arguments)),
                    expression,
                )
            elif isinstance(expression.callee, MemberExpr) and isinstance(
                expression.callee.object, NameExpr
            ) and expression.callee.object.name in {
                "math", "tensor", "ml", "nn", "env", "sys", "process", "term", "console", "color", "GUI", "gui", "random", "net", "http", "io", "String", "array", "collections", "collectionsmap", "convert", "convertparse", "path", "fs", "json", "regex", "text", "time", "date", "timedate"
            }:
                if (
                    expression.callee.object.name == "String"
                    and expression.callee.name == "toChars"
                ):
                    self._compile_expression(expression.arguments[0])
                    self._emit(Op.STRING_TO_CHARS, node=expression)
                else:
                    for argument in expression.arguments:
                        self._compile_expression(argument)
                    self._emit(
                        Op.CALL_MODULE,
                        (
                            expression.callee.object.name,
                            expression.callee.name,
                            len(expression.arguments),
                        ),
                        expression,
                    )
            elif isinstance(expression.callee, MemberExpr):
                self._compile_expression(expression.callee.object)
                for argument in expression.arguments:
                    self._compile_expression(argument)
                self._emit(
                    Op.CALL_METHOD,
                    (expression.callee.name, len(expression.arguments)),
                    expression,
                )
            else:
                raise ValueError("unvalidated call target")
            return
        raise ValueError(f"unsupported expression: {type(expression).__name__}")

    def _class_parent(self, class_name: str) -> str | None:
        for declaration in self._class_declarations:
            if declaration.name == class_name:
                return declaration.superclass
        return None

    def _class_field_exists(
        self, class_name: str | None, field_name: str
    ) -> bool:
        if class_name is None:
            return False
        declaration = next(
            (
                item
                for item in self._class_declarations
                if item.name == class_name
            ),
            None,
        )
        if declaration is None:
            return False
        if any(item.name == field_name for item in declaration.fields):
            return True
        return self._class_field_exists(declaration.superclass, field_name)

    def _class_method_exists(
        self, class_name: str, method_name: str
    ) -> bool:
        declaration = next(
            (
                item
                for item in self._class_declarations
                if item.name == class_name
            ),
            None,
        )
        if declaration is None:
            return False
        if any(
            item.function.name == method_name for item in declaration.methods
        ):
            return True
        return (
            declaration.superclass is not None
            and self._class_method_exists(declaration.superclass, method_name)
        )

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
        if self.local_count > self.max_local_count:
            self.max_local_count = self.local_count
        self.scopes[-1][name] = slot
        return slot

    def _resolve_name(self, name: str) -> tuple[str, int]:
        resolved = self._resolve_name_optional(name)
        if resolved is not None:
            return resolved
        raise ValueError(f"unresolved variable {name!r} in checked AST")

    def _resolve_name_optional(self, name: str) -> tuple[str, int] | None:
        for scope in reversed(self.scopes):
            if name in scope:
                return "local", scope[name]
        if name in self.global_slots:
            return "global", self.global_slots[name]
        return None

    def _add_constant(self, value: object) -> int:
        self.constants.append(value)
        return len(self.constants) - 1

    def _emit(
        self,
        op: Op,
        operand: int | str | tuple[str, int] | tuple[str, str, int] | None = None,
        node: object | None = None,
    ) -> int:
        line = getattr(node, "line", None)
        column = getattr(node, "column", None)
        end_line = getattr(node, "end_line", line)
        end_column = getattr(node, "end_column", column)
        self.instructions.append(
            Instruction(op, operand, line, column, end_line, end_column)
        )
        return len(self.instructions) - 1

    def _patch(self, index: int, target: int) -> None:
        instruction = self.instructions[index]
        self.instructions[index] = Instruction(
            instruction.op,
            target,
            instruction.line,
            instruction.column,
            instruction.end_line,
            instruction.end_column,
        )

    def _patch_loop_jumps(
        self, loop: _LoopContext, break_target: int, continue_target: int
    ) -> None:
        for jump in loop.break_jumps:
            self._patch(jump, break_target)
        for jump in loop.continue_jumps:
            self._patch(jump, continue_target)


def compile_program(
    program: Program, source_path: Path | None = None
) -> BytecodeProgram:
    if source_path is not None:
        program = load_imports(program, source_path)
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
        if chunk.handlers:
            lines.append("  Handlers:")
            for handler in chunk.handlers:
                lines.append(
                    f"    try [{handler.start:04d}..{handler.end:04d}) "
                    f"-> catch {handler.target:04d} (error={handler.error_slot})"
                )
    return "\n".join(lines)
