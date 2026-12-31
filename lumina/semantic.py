from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import NoReturn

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
    CompoundAssignExpr,
    ContinueStmt,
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
    Node,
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

_VALUE_TYPES = {"int", "float", "bool", "char", "string"}
_REFERENCE_TYPES = {"map", "tensor", "gui", "widget"}
_ALL_TYPES = _VALUE_TYPES | _REFERENCE_TYPES | {"void"}
_INT_MIN = -(2**63)
_INT_MAX = 2**63 - 1
_ALWAYS_RESERVED_MODULES = {
    "math",
    "tensor",
    "ml",
    "nn",
    "env",
    "sys",
    "process",
    "term",
    "console",
    "color",
    "io",
    "String",
    "array",
    "collections",
    "collectionsmap",
    "convert",
    "convertparse",
}
_MODULE_NAMES = _ALWAYS_RESERVED_MODULES | {
    "path",
    "fs",
    "json",
    "regex",
    "text",
    "time",
    "timedate",
    "date",
}
_ARRAY_ELEMENT_TYPES = _VALUE_TYPES
_NOT_CONSTANT = object()
_MODULE_ALIASES = {"gui": "GUI"}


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
class FieldSymbol:
    type_name: str
    visibility: str
    owner: str


@dataclass(frozen=True)
class MethodSymbol:
    parameter_types: tuple[str, ...]
    return_type: str
    visibility: str
    owner: str


@dataclass
class ClassSymbol:
    superclass: str | None
    fields: dict[str, FieldSymbol]
    methods: dict[str, MethodSymbol]
    constructor: tuple[tuple[str, ...], str] | None = None
    constructor_visibility: str = "public"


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
    "String": {
        "len": (NativeSignature(("string",), "int"),),
        "substr": (NativeSignature(("string", "int", "int"), "string"),),
        "concat": (NativeSignature(("string", "string"), "string"),),
        "toInt": (NativeSignature(("string",), "int"),),
        "toFloat": (NativeSignature(("string",), "float"),),
        "toChars": (NativeSignature(("string",), "char[]"),),
        "toString": (
            NativeSignature(("int",), "string"),
            NativeSignature(("float",), "string"),
            NativeSignature(("bool",), "string"),
            NativeSignature(("char",), "string"),
            NativeSignature(("string",), "string"),
        ),
    },
    "array": {
        "len": tuple(
            NativeSignature((f"{element_type}[]",), "int")
            for element_type in sorted(_ARRAY_ELEMENT_TYPES)
        ),
    },
    "collections": {
        "create": (NativeSignature((), "map"),),
        "mapNew": (NativeSignature((), "map"),),
        "put": (NativeSignature(("map", "string", "string"), "void"),),
        "mapPut": (NativeSignature(("map", "string", "string"), "void"),),
        "get": (NativeSignature(("map", "string"), "string"),),
        "mapGet": (NativeSignature(("map", "string"), "string"),),
        "containsKey": (NativeSignature(("map", "string"), "bool"),),
        "mapHas": (NativeSignature(("map", "string"), "bool"),),
        "remove": (NativeSignature(("map", "string"), "bool"),),
        "mapRemove": (NativeSignature(("map", "string"), "bool"),),
        "size": (NativeSignature(("map",), "int"),),
        "mapSize": (NativeSignature(("map",), "int"),),
    },
    "collectionsmap": {
        "create": (NativeSignature((), "map"),),
        "new": (NativeSignature((), "map"),),
        "set": (NativeSignature(("map", "string", "string"), "void"),),
        "get": (NativeSignature(("map", "string"), "string"),),
        "has": (NativeSignature(("map", "string"), "bool"),),
        "remove": (NativeSignature(("map", "string"), "bool"),),
        "clear": (NativeSignature(("map",), "void"),),
        "size": (NativeSignature(("map",), "int"),),
        "keys": (NativeSignature(("map",), "string[]"),),
        "values": (NativeSignature(("map",), "string[]"),),
        "isEmpty": (NativeSignature(("map",), "bool"),),
    },
    "convert": {
        "parseInt": (NativeSignature(("string",), "int"),),
        "parseFloat": (NativeSignature(("string",), "float"),),
        "parseBool": (NativeSignature(("string",), "bool"),),
        "format": tuple(
            NativeSignature((value_type,), "string")
            for value_type in sorted(_VALUE_TYPES)
        ),
    },
    "convertparse": {
        "toInt": (NativeSignature(("string",), "int"),),
        "toFloat": (NativeSignature(("string",), "float"),),
        "toBool": (NativeSignature(("string",), "bool"),),
        "toChar": (NativeSignature(("string",), "char"),),
        "toString": tuple(
            NativeSignature((value_type,), "string")
            for value_type in sorted(_VALUE_TYPES)
        ),
        "isInt": (NativeSignature(("string",), "bool"),),
        "isFloat": (NativeSignature(("string",), "bool"),),
        "isBool": (NativeSignature(("string",), "bool"),),
    },
    "path": {
        "join": (NativeSignature(("string", "string"), "string"),),
        "normalize": (NativeSignature(("string",), "string"),),
        "base": (NativeSignature(("string",), "string"),),
        "dir": (NativeSignature(("string",), "string"),),
        "ext": (NativeSignature(("string",), "string"),),
        "hasExt": (NativeSignature(("string", "string"), "bool"),),
    },
    "fs": {
        "exists": (NativeSignature(("string",), "bool"),),
        "isFile": (NativeSignature(("string",), "bool"),),
        "isDir": (NativeSignature(("string",), "bool"),),
        "readText": (NativeSignature(("string",), "string"),),
        "writeText": (NativeSignature(("string", "string"), "void"),),
        "listDir": (NativeSignature(("string",), "string[]"),),
        "mkdir": (NativeSignature(("string",), "void"),),
        "remove": (NativeSignature(("string",), "bool"),),
    },
    "json": {
        "isValid": (NativeSignature(("string",), "bool"),),
        "parseString": (NativeSignature(("string",), "string"),),
        "parseInt": (NativeSignature(("string",), "int"),),
        "parseFloat": (NativeSignature(("string",), "float"),),
        "parseBool": (NativeSignature(("string",), "bool"),),
        "parseStringArray": (NativeSignature(("string",), "string[]"),),
        "parseIntArray": (NativeSignature(("string",), "int[]"),),
        "parseMap": (NativeSignature(("string",), "map"),),
    },
    "regex": {
        "test": (NativeSignature(("string", "string"), "bool"),),
        "match": (NativeSignature(("string", "string"), "bool"),),
        "find": (NativeSignature(("string", "string"), "string"),),
        "findAll": (NativeSignature(("string", "string"), "string[]"),),
        "replace": (NativeSignature(("string", "string", "string"), "string"),),
        "split": (NativeSignature(("string", "string"), "string[]"),),
        "trim": (NativeSignature(("string",), "string"),),
        "trimStart": (NativeSignature(("string",), "string"),),
        "trimEnd": (NativeSignature(("string",), "string"),),
        "upper": (NativeSignature(("string",), "string"),),
        "lower": (NativeSignature(("string",), "string"),),
        "startsWith": (NativeSignature(("string", "string"), "bool"),),
        "endsWith": (NativeSignature(("string", "string"), "bool"),),
        "contains": (NativeSignature(("string", "string"), "bool"),),
        "literalReplace": (NativeSignature(("string", "string", "string"), "string"),),
        "literalSplit": (NativeSignature(("string", "string"), "string[]"),),
        "join": (NativeSignature(("string", "string[]"), "string"),),
        "repeat": (NativeSignature(("string", "int"), "string"),),
    },
    "text": {
        "trim": (NativeSignature(("string",), "string"),),
        "trimStart": (NativeSignature(("string",), "string"),),
        "trimEnd": (NativeSignature(("string",), "string"),),
        "upper": (NativeSignature(("string",), "string"),),
        "lower": (NativeSignature(("string",), "string"),),
        "startsWith": (NativeSignature(("string", "string"), "bool"),),
        "endsWith": (NativeSignature(("string", "string"), "bool"),),
        "contains": (NativeSignature(("string", "string"), "bool"),),
        "replace": (NativeSignature(("string", "string", "string"), "string"),),
        "split": (NativeSignature(("string", "string"), "string[]"),),
        "join": (NativeSignature(("string", "string[]"), "string"),),
        "repeat": (NativeSignature(("string", "int"), "string"),),
    },
    "time": {
        "now": (NativeSignature((), "int"),),
        "nowMs": (NativeSignature((), "int"),),
        "monotonicMs": (NativeSignature((), "int"),),
        "formatUtc": (NativeSignature(("int",), "string"),),
        "parseIso": (NativeSignature(("string",), "int"),),
    },
    "date": {
        "todayUtc": (NativeSignature((), "string"),),
        "fromEpoch": (NativeSignature(("int",), "string"),),
        "isValid": (NativeSignature(("string",), "bool"),),
        "year": (NativeSignature(("string",), "int"),),
        "month": (NativeSignature(("string",), "int"),),
        "day": (NativeSignature(("string",), "int"),),
        "weekday": (NativeSignature(("string",), "int"),),
        "addDays": (NativeSignature(("string", "int"), "string"),),
        "diffDays": (NativeSignature(("string", "string"), "int"),),
        "isLeapYear": (NativeSignature(("int",), "bool"),),
    },
    "timedate": {
        "now": (NativeSignature((), "int"),),
        "nowMs": (NativeSignature((), "int"),),
        "monotonicMs": (NativeSignature((), "int"),),
        "formatUtc": (NativeSignature(("int",), "string"),),
        "parseIso": (NativeSignature(("string",), "int"),),
        "todayUtc": (NativeSignature((), "string"),),
        "fromEpoch": (NativeSignature(("int",), "string"),),
        "isValidDate": (NativeSignature(("string",), "bool"),),
        "year": (NativeSignature(("string",), "int"),),
        "month": (NativeSignature(("string",), "int"),),
        "day": (NativeSignature(("string",), "int"),),
        "weekday": (NativeSignature(("string",), "int"),),
        "addDays": (NativeSignature(("string", "int"), "string"),),
        "diffDays": (NativeSignature(("string", "string"), "int"),),
        "isLeapYear": (NativeSignature(("int",), "bool"),),
    },
    "tensor": {
        "fromArray": (NativeSignature(("float[]",), "tensor"),),
        "ones": (NativeSignature(("int", "int"), "tensor"),),
        "zeros": (NativeSignature(("int", "int"), "tensor"),),
        "reshape": (NativeSignature(("tensor", "int", "int"), "tensor"),),
        "add": (NativeSignature(("tensor", "tensor"), "tensor"),),
        "matmul": (NativeSignature(("tensor", "tensor"), "tensor"),),
        "relu": (NativeSignature(("tensor",), "tensor"),),
        "sigmoid": (NativeSignature(("tensor",), "tensor"),),
        "tanh": (NativeSignature(("tensor",), "tensor"),),
        "flatten": (NativeSignature(("tensor",), "tensor"),),
        "sum": (NativeSignature(("tensor",), "float"),),
        "mean": (NativeSignature(("tensor",), "float"),),
        "shape": (NativeSignature(("tensor",), "int[]"),),
        "get": (NativeSignature(("tensor", "int"), "float"),),
        "set": (NativeSignature(("tensor", "int", "float"), "void"),),
    },
    "ml": {
        "sigmoid": (NativeSignature(("tensor",), "tensor"),),
        "relu": (NativeSignature(("tensor",), "tensor"),),
        "tanh": (NativeSignature(("tensor",), "tensor"),),
    },
    "nn": {
        "dense": (NativeSignature(("tensor", "int", "int"), "tensor"),),
        "softmax": (NativeSignature(("tensor",), "tensor"),),
        "lossMSE": (NativeSignature(("tensor", "tensor"), "float"),),
    },
    "ml": {
        "linearFit": (
            NativeSignature(("tensor", "tensor"), "tensor"),
        ),
        "linearPredict": (NativeSignature(("tensor", "tensor"), "tensor"),),
    },
    "env": {
        "get": (NativeSignature(("string",), "string"),),
        "set": (NativeSignature(("string", "string"), "void"),),
        "has": (NativeSignature(("string",), "bool"),),
        "remove": (NativeSignature(("string",), "bool"),),
        "keys": (NativeSignature((), "string[]"),),
    },
    "sys": {
        "platform": (NativeSignature((), "string"),),
        "pythonVersion": (NativeSignature((), "string"),),
        "pythonExecutable": (NativeSignature((), "string"),),
        "arch": (NativeSignature((), "string"),),
        "hostname": (NativeSignature((), "string"),),
        "cwd": (NativeSignature((), "string"),),
        "chdir": (NativeSignature(("string",), "void"),),
        "argv": (NativeSignature((), "string[]"),),
    },
    "process": {
        "run": (NativeSignature(("string",), "int"),),
        "runOutput": (NativeSignature(("string",), "string"),),
        "isInstalled": (NativeSignature(("string",), "bool"),),
    },
    "term": {
        "clear": (NativeSignature((), "void"),),
        "cursorHome": (NativeSignature((), "void"),),
        "cursorUp": (NativeSignature(("int",), "void"),),
        "cursorDown": (NativeSignature(("int",), "void"),),
        "hideCursor": (NativeSignature((), "void"),),
        "showCursor": (NativeSignature((), "void"),),
        "title": (NativeSignature(("string",), "void"),),
    },
    "console": {
        "write": (NativeSignature(("string",), "void"),),
        "writeln": (NativeSignature(("string",), "void"),),
        "success": (NativeSignature(("string",), "void"),),
        "warning": (NativeSignature(("string",), "void"),),
        "error": (NativeSignature(("string",), "void"),),
    },
    "color": {
        "supportsColor": (NativeSignature((), "bool"),),
        "red": (NativeSignature(("string",), "string"),),
        "green": (NativeSignature(("string",), "string"),),
        "yellow": (NativeSignature(("string",), "string"),),
        "blue": (NativeSignature(("string",), "string"),),
        "magenta": (NativeSignature(("string",), "string"),),
        "cyan": (NativeSignature(("string",), "string"),),
        "bold": (NativeSignature(("string",), "string"),),
        "dim": (NativeSignature(("string",), "string"),),
        "reset": (NativeSignature(("string",), "string"),),
    },
    "random": {
        "seed": (NativeSignature(("int",), "void"),),
        "intRange": (
            NativeSignature(("int", "int"), "int"),
        ),
        "nextFloat": (NativeSignature((), "float"),),
        "choice": tuple(
            NativeSignature((f"{element_type}[]",), element_type)
            for element_type in sorted(_ARRAY_ELEMENT_TYPES)
        ),
    },
    "net": {
        "get": (NativeSignature(("string", "int"), "string"),),
        "status": (NativeSignature(("string", "int"), "int"),),
        "postJson": (NativeSignature(("string", "string", "int"), "string"),),
    },
    "http": {
        "get": (NativeSignature(("string", "int"), "string"),),
        "status": (NativeSignature(("string", "int"), "int"),),
        "postJson": (NativeSignature(("string", "string", "int"), "string"),),
    },
    "GUI": {
        "createWindow": (NativeSignature(("string", "int", "int"), "gui"),),
        "addLabel": (
            NativeSignature(("gui", "string", "int", "int", "int", "int"), "widget"),
        ),
        "addButton": (
            NativeSignature(("gui", "string", "int", "int", "int", "int"), "widget"),
        ),
        "addInput": (NativeSignature(("gui", "int", "int", "int", "int"), "widget"),),
        "bindCallback": (
            NativeSignature(("widget", "string"), "void"),
        ),
        "invokeCallback": (NativeSignature(("widget",), "void"),),
        "setLabel": (
            (NativeSignature(("widget", "string"), "void")),
            (NativeSignature(("gui", "string"), "void")),
        ),
        "addButton": (
            NativeSignature(("gui", "string", "int", "int", "int", "int"), "widget"),
            NativeSignature(("gui", "string", "string"), "widget"),
        ),
        "show": (NativeSignature(("gui",), "void"),),
        "getInput": (NativeSignature(("widget",), "string"),),
        "processEvents": (NativeSignature(("gui", "int"), "void"),),
        "runEventLoop": (NativeSignature(("gui",), "void"),),
        "closeWindow": (NativeSignature(("gui",), "void"),),
        "closeWidget": (NativeSignature(("widget",), "void"),),
    },
}


class SemanticError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        line: int | None = None,
        column: int | None = None,
        end_line: int | None = None,
        end_column: int | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.line = line
        self.column = column
        self.end_line = end_line if end_line is not None else line
        self.end_column = (
            end_column
            if end_column is not None
            else (column + 1 if column is not None else None)
        )
        location = f"{line}:{column}: " if line is not None and column is not None else ""
        super().__init__(f"{location}{code}: {message}")


class SemanticErrors(SemanticError):
    def __init__(self, errors: list[SemanticError]) -> None:
        self.errors = errors
        first = errors[0]
        super().__init__(
            first.code,
            first.message,
            first.line,
            first.column,
            first.end_line,
            first.end_column,
        )
        self.args = ("\n".join(str(e) for e in errors),)


class SemanticAnalyzer:
    def __init__(self) -> None:
        self.scopes: list[dict[str, VariableSymbol]] = []
        self.functions: dict[str, FunctionSymbol] = {}
        self.classes: dict[str, ClassSymbol] = {}
        self.imported_modules: set[str] = set()
        self.requested_modules: set[str] = set()
        self.current_return_type: str | None = None
        self.loop_depth = 0
        self.break_depth = 0
        self.initialized: set[int] = set()
        self.deleted: set[int] = set()
        self.constant_values: dict[int, object] = {}
        self.global_initialized: set[int] = set()
        self.global_deleted: set[int] = set()
        self.next_symbol_id = 0
        self.current_class: str | None = None
        self.in_constructor = False

    def analyze(self, program: Program) -> Program:
        self.scopes = [{}]
        self.functions = {}
        self.classes = {}
        self.imported_modules = set()
        self.requested_modules = set()
        self.current_return_type = None
        self.loop_depth = 0
        self.break_depth = 0
        self.initialized = set()
        self.deleted = set()
        self.constant_values = {}
        self.global_initialized = set()
        self.global_deleted = set()
        self.next_symbol_id = 0
        self.current_class = None
        self.in_constructor = False
        self.requested_modules = {
            declaration.module_name
            for declaration in program.declarations
            if isinstance(declaration, ImportDecl)
        }
        errors: list[SemanticError] = []
        try:
            self._declare_classes(program.declarations)
        except SemanticError as error:
            errors.append(error)
        try:
            self._declare_top_level(program.declarations)
        except SemanticError as error:
            errors.append(error)

        for declaration in program.declarations:
            try:
                if isinstance(declaration, VarDecl):
                    self._check_variable(declaration, already_declared=True)
                elif isinstance(declaration, DeleteStmt):
                    self._check_statement(declaration)
                elif not isinstance(declaration, (FunctionDecl, ImportDecl, ClassDecl)):
                    self._fail(
                        "SEM008",
                        "only functions and variables are allowed at top level",
                        declaration,
                    )
            except SemanticError as error:
                errors.append(error)

        self.global_initialized = set(self.initialized)
        self.global_deleted = set(self.deleted)
        for declaration in program.declarations:
            try:
                if isinstance(declaration, FunctionDecl):
                    self._check_function(declaration)
                elif isinstance(declaration, ClassDecl):
                    self._check_class_bodies(declaration)
            except SemanticErrors as multi:
                errors.extend(multi.errors)
            except SemanticError as error:
                errors.append(error)
        if errors:
            raise SemanticErrors(errors)
        return program

    def _declare_classes(self, declarations: list[TopLevel]) -> None:
        class_declarations = [
            declaration
            for declaration in declarations
            if isinstance(declaration, ClassDecl)
        ]
        for declaration in class_declarations:
            if declaration.name in _MODULE_NAMES | {"print", "println", "input"}:
                self._fail(
                    "SEM007",
                    f"class name {declaration.name!r} is reserved",
                    declaration,
                )
            if declaration.name in self.classes:
                self._fail(
                    "SEM007",
                    f"duplicate class {declaration.name!r}",
                    declaration,
                )
            self.classes[declaration.name] = ClassSymbol(
                declaration.superclass, {}, {}
            )
        for declaration in class_declarations:
            if declaration.superclass is not None:
                if declaration.superclass not in self.classes:
                    self._fail(
                        "SEM009",
                        f"unknown superclass {declaration.superclass!r}",
                        declaration,
                    )
                if declaration.superclass == declaration.name:
                    self._fail("SEM009", "class cannot extend itself", declaration)
            info = self.classes[declaration.name]
            for field in declaration.fields:
                if field.name in info.fields:
                    self._fail(
                        "SEM007",
                        f"duplicate field {field.name!r} in class "
                        f"{declaration.name!r}",
                        field,
                    )
                type_name = self._checked_type(field.type_ref, allow_void=False)
                info.fields[field.name] = FieldSymbol(
                    type_name, field.visibility, declaration.name
                )
            for method in declaration.methods:
                function = method.function
                if function.name in info.methods:
                    self._fail(
                        "SEM007",
                        f"duplicate method {function.name!r} in class "
                        f"{declaration.name!r}",
                        function,
                    )
                if function.name in info.fields:
                    self._fail(
                        "SEM007",
                        f"class member {function.name!r} is declared more than once",
                        function,
                    )
                parameters = tuple(
                    self._checked_type(parameter.type_ref, allow_void=False)
                    for parameter in function.parameters
                )
                return_type = self._checked_type(
                    function.return_type, allow_void=True
                )
                info.methods[function.name] = MethodSymbol(
                    parameters, return_type, method.visibility, declaration.name
                )
            if declaration.constructor is not None:
                constructor = declaration.constructor
                if constructor.name != declaration.name:
                    self._fail(
                        "SEM009",
                        "constructor name must match its class",
                        constructor,
                    )
                info.constructor = (
                    tuple(
                        self._checked_type(parameter.type_ref, allow_void=False)
                        for parameter in constructor.parameters
                    ),
                    "void",
                )
                info.constructor_visibility = constructor.visibility
            duplicate_member = set(info.fields) & set(info.methods)
            if duplicate_member:
                member_name = sorted(duplicate_member)[0]
                self._fail(
                    "SEM007",
                    f"class member {member_name!r} is declared more than once",
                    declaration,
                )
        self._check_inheritance_cycles(class_declarations)
        for declaration in class_declarations:
            if declaration.superclass is not None:
                for field in declaration.fields:
                    if self._lookup_field(
                        declaration.superclass, field.name
                    ) is not None:
                        self._fail(
                            "SEM007",
                            f"field {field.name!r} shadows an inherited field",
                            field,
                        )
                    if self._lookup_method(
                        declaration.superclass, field.name
                    ) is not None:
                        self._fail(
                            "SEM007",
                            f"field {field.name!r} conflicts with an inherited method",
                            field,
                        )
                for method in declaration.methods:
                    if self._lookup_field(
                        declaration.superclass, method.function.name
                    ) is not None:
                        self._fail(
                            "SEM007",
                            f"method {method.function.name!r} conflicts with an "
                            "inherited field",
                            method.function,
                        )
                self._check_method_overrides(declaration)

    def _check_inheritance_cycles(self, declarations: list[ClassDecl]) -> None:
        for declaration in declarations:
            visited: set[str] = set()
            current: str | None = declaration.name
            while current is not None:
                if current in visited:
                    self._fail(
                        "SEM009",
                        f"inheritance cycle involving class {current!r}",
                        declaration,
                    )
                visited.add(current)
                current = self.classes[current].superclass

    def _check_method_overrides(self, declaration: ClassDecl) -> None:
        info = self.classes[declaration.name]
        for name, method in info.methods.items():
            inherited = self._lookup_method(info.superclass, name)
            if inherited is not None and (
                method.parameter_types != inherited.parameter_types
                or method.return_type != inherited.return_type
            ):
                self._fail(
                    "SEM001",
                    f"override of {name!r} must match inherited signature",
                    next(item.function for item in declaration.methods
                         if item.function.name == name),
                )
            if (
                inherited is not None
                and inherited.visibility == "public"
                and method.visibility == "private"
            ):
                self._fail(
                    "SEM004",
                    f"override of public method {name!r} cannot be private",
                    next(
                        item.function
                        for item in declaration.methods
                        if item.function.name == name
                    ),
                )

    def _check_class_bodies(self, declaration: ClassDecl) -> None:
        if (
            declaration.superclass is not None
            and declaration.superclass not in self.classes
        ):
            return
        self.current_class = declaration.name
        for member in declaration.methods:
            self._check_callable(
                member.function.parameters,
                self.classes[declaration.name].methods[member.function.name].return_type,
                member.function.body,
                member.function.name,
                is_constructor=False,
                declaration_node=member.function,
            )
        if declaration.constructor is not None:
            constructor = declaration.constructor
            parent = self.classes[declaration.name].superclass
            super_calls = [
                (index, statement)
                for index, statement in enumerate(constructor.body.statements)
                if isinstance(statement, ExprStmt)
                and isinstance(statement.expression, CallExpr)
                and isinstance(statement.expression.callee, SuperExpr)
            ]
            if len(super_calls) > 1 or (
                super_calls and super_calls[0][0] != 0
            ):
                self._fail(
                    "SEM004",
                    "'super(...)' must appear at most once as the first "
                    "constructor statement",
                    constructor,
                )
            if parent is not None and not super_calls:
                parent_constructor = self._lookup_constructor(parent)
                if parent_constructor is not None and parent_constructor[0]:
                    self._fail(
                        "SEM004",
                        "constructor must call 'super(...)' with required "
                        "arguments",
                        constructor,
                    )
                if (
                    parent_constructor is not None
                    and parent_constructor[1] == "private"
                ):
                    self._fail(
                        "SEM004",
                        f"constructor of class {parent!r} is private",
                        constructor,
                    )
            self._check_callable(
                constructor.parameters,
                "void",
                constructor.body,
                constructor.name,
                is_constructor=True,
                declaration_node=constructor,
            )
        elif declaration.superclass is not None:
            inherited_constructor = self._lookup_constructor(declaration.superclass)
            if inherited_constructor is not None and inherited_constructor[0]:
                self._fail(
                    "SEM004",
                    "class without a constructor requires a zero-argument "
                    "superclass constructor",
                    declaration,
                )
            if (
                inherited_constructor is not None
                and inherited_constructor[1] == "private"
            ):
                self._fail(
                    "SEM004",
                    f"constructor of class {declaration.superclass!r} is private",
                    declaration,
                )
        self.current_class = None

    def _declare_top_level(self, declarations: list[TopLevel]) -> None:
        global_scope = self.scopes[0]
        for declaration in declarations:
            if not isinstance(declaration, ImportDecl):
                continue
            module_name = _MODULE_ALIASES.get(declaration.module_name, declaration.module_name)
            if module_name not in _MODULE_SIGNATURES:
                self._fail(
                    "SEM004",
                    f"unknown module {declaration.module_name!r}",
                    declaration,
                )
            if module_name in self.imported_modules:
                self._fail(
                    "SEM004",
                    f"module {declaration.module_name!r} is imported more than once",
                    declaration,
                )
            self.imported_modules.add(module_name)

        deleted_globals: set[str] = set()
        for declaration in declarations:
            if isinstance(declaration, FunctionDecl):
                if declaration.name in {"print", "println", "input"} | _MODULE_NAMES:
                    self._fail(
                        "SEM007",
                        f"function name {declaration.name!r} is reserved",
                        declaration,
                    )
                if (
                    declaration.name in global_scope
                    or declaration.name in self.functions
                    or declaration.name in self.classes
                ):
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
                if declaration.name in global_scope:
                    if declaration.name not in deleted_globals:
                        self._fail(
                            "SEM007",
                            f"duplicate top-level name {declaration.name!r}",
                            declaration,
                        )
                    existing = global_scope[declaration.name]
                    type_name = self._checked_type(
                        declaration.type_ref, allow_void=False
                    )
                    if (
                        existing.type_name != type_name
                        or existing.is_const != declaration.is_const
                    ):
                        self._type_mismatch(
                            existing.type_name,
                            type_name,
                            f"redeclaration of {declaration.name!r} after 'del'",
                            declaration,
                        )
                    deleted_globals.remove(declaration.name)
                    continue
                if (
                    declaration.name in self.functions
                    or declaration.name in self.classes
                ):
                    self._fail(
                        "SEM007",
                        f"duplicate top-level name {declaration.name!r}",
                        declaration,
                    )
                type_name = self._checked_type(declaration.type_ref, allow_void=False)
                global_scope[declaration.name] = self._new_symbol(
                    type_name, declaration.is_const
                )
            elif isinstance(declaration, DeleteStmt):
                if declaration.name in global_scope:
                    deleted_globals.add(declaration.name)

    def _check_function(self, function: FunctionDecl) -> None:
        signature = self.functions[function.name]
        self._check_callable(
            function.parameters,
            signature.return_type,
            function.body,
            function.name,
            is_constructor=False,
            declaration_node=function,
        )

    def _check_callable(
        self,
        parameters: list[Parameter],
        return_type: str,
        body: BlockStmt,
        name: str,
        is_constructor: bool,
        declaration_node: Node,
    ) -> None:
        self.current_return_type = return_type
        self.in_constructor = is_constructor
        self.loop_depth = 0
        self.break_depth = 0
        self.initialized = set(self.global_initialized)
        self.deleted = set(self.global_deleted)
        self.scopes.append({})
        errors: list[SemanticError] = []
        try:
            if self.current_class is not None:
                this_symbol = self._new_symbol(self.current_class, is_const=False)
                self._declare_local("this", this_symbol)
                self.initialized.add(this_symbol.symbol_id)
            for parameter in parameters:
                type_name = self._checked_type(parameter.type_ref, allow_void=False)
                self._declare_local(
                    parameter.name,
                    self._new_symbol(type_name, is_const=False),
                    parameter,
                )
                self.initialized.add(self.scopes[-1][parameter.name].symbol_id)
            always_returns = False
            for statement in body.statements:
                try:
                    statement_returns = self._check_statement(statement)
                    always_returns = always_returns or statement_returns
                except SemanticError as error:
                    errors.append(error)
            if not errors and return_type != "void" and not always_returns:
                errors.append(SemanticError(
                    "SEM006",
                    f"function {name!r} may finish without returning {return_type}",
                    declaration_node.line if declaration_node is not None else None,
                    declaration_node.column if declaration_node is not None else None,
                ))
        finally:
            self.scopes.pop()
            self.current_return_type = None
            self.initialized = set(self.global_initialized)
            self.deleted = set(self.global_deleted)
            self.in_constructor = False
        if errors:
            if len(errors) == 1:
                raise errors[0]
            raise SemanticErrors(errors)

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
        initializer_shape: tuple[int, ...] | None = None
        if declaration.initializer is not None and type_name == "tensor":
            initializer_shape = self._infer_tensor_shape(declaration.initializer)
        effective_type = (
            self._annotate_tensor("tensor", initializer_shape)
            if initializer_shape is not None
            else type_name
        )
        if not already_declared:
            symbol = self._new_symbol(effective_type, declaration.is_const)
            self._declare_local(declaration.name, symbol, declaration)
        else:
            symbol = self.scopes[0][declaration.name]
            self.deleted.discard(symbol.symbol_id)
            self.initialized.discard(symbol.symbol_id)
        if declaration.initializer is not None:
            actual_type = self._expression_type(
                declaration.initializer, expected_type=type_name
            )
            self._require_assignable(
                effective_type,
                actual_type,
                f"initializer for {declaration.name!r}",
                declaration.initializer,
            )
            self.initialized.add(symbol.symbol_id)
            if declaration.is_const:
                constant_value = self._constant_value(declaration.initializer)
                if constant_value is not _NOT_CONSTANT:
                    self.constant_values[symbol.symbol_id] = constant_value

    def _check_statement(self, statement: Stmt) -> bool:
        if isinstance(statement, VarDecl):
            self._check_variable(statement)
            return False
        if isinstance(statement, VarDeclGroup):
            for declaration in statement.declarations:
                self._check_variable(declaration)
            return False
        if isinstance(statement, DeleteStmt):
            symbol = self._find_variable(statement.name)
            if symbol is None:
                self._fail(
                    "SEM002",
                    f"undeclared variable {statement.name!r}",
                    statement,
                )
            if symbol.symbol_id in self.deleted:
                self._fail(
                    "SEM002",
                    f"variable {statement.name!r} has already been deleted",
                    statement,
                )
            if symbol.is_const:
                self._fail(
                    "SEM003",
                    f"cannot delete const variable {statement.name!r}",
                    statement,
                )
            self.deleted.add(symbol.symbol_id)
            self.initialized.discard(symbol.symbol_id)
            return False
        if isinstance(statement, BlockStmt):
            return self._check_block(statement)
        if isinstance(statement, IfStmt):
            self._require_bool(statement.condition, "if condition")
            before = set(self.initialized)
            before_deleted = set(self.deleted)
            then_returns = self._check_scoped_statement(statement.then_branch)
            then_state = set(self.initialized)
            then_deleted = set(self.deleted)
            self.initialized = set(before)
            self.deleted = set(before_deleted)
            else_returns = (
                self._check_scoped_statement(statement.else_branch)
                if statement.else_branch is not None
                else False
            )
            else_state = set(self.initialized)
            else_deleted = set(self.deleted)
            if then_returns and not else_returns:
                self.initialized = else_state
                self.deleted = else_deleted
            elif else_returns and not then_returns:
                self.initialized = then_state
                self.deleted = then_deleted
            else:
                self.initialized = then_state & else_state
                self.deleted = then_deleted | else_deleted
            return then_returns and else_returns
        if isinstance(statement, WhileStmt):
            self._require_bool(statement.condition, "while condition")
            before = set(self.initialized)
            before_deleted = set(self.deleted)
            self.loop_depth += 1
            self.break_depth += 1
            try:
                self._check_scoped_statement(statement.body)
            finally:
                self.loop_depth -= 1
                self.break_depth -= 1
                self.initialized = before
                self.deleted.update(before_deleted)
            return False
        if isinstance(statement, ForStmt):
            self.scopes.append({})
            try:
                if isinstance(statement.initializer, VarDecl):
                    self._check_variable(statement.initializer)
                elif isinstance(statement.initializer, VarDeclGroup):
                    for declaration in statement.initializer.declarations:
                        self._check_variable(declaration)
                elif isinstance(statement.initializer, Expr):
                    self._expression_type(statement.initializer)
                if statement.condition is not None:
                    self._require_bool(statement.condition, "for condition")
                before_loop = set(self.initialized)
                before_deleted = set(self.deleted)
                if statement.increment is not None:
                    increment = statement.increment
                else:
                    increment = None
                self.loop_depth += 1
                self.break_depth += 1
                try:
                    self._check_scoped_statement(statement.body)
                    if increment is not None:
                        self._expression_type(increment)
                finally:
                    self.loop_depth -= 1
                    self.break_depth -= 1
                    self.initialized = before_loop
                    self.deleted.update(before_deleted)
            finally:
                loop_local_ids = {
                    symbol.symbol_id for symbol in self.scopes[-1].values()
                }
                self.scopes.pop()
                self.initialized.difference_update(loop_local_ids)
                self.deleted.difference_update(loop_local_ids)
                for symbol_id in loop_local_ids:
                    self.constant_values.pop(symbol_id, None)
            return False
        if isinstance(statement, SwitchStmt):
            return self._check_switch(statement)
        if isinstance(statement, TryStmt):
            return self._checkTry(statement)
        if isinstance(statement, BreakStmt):
            if self.break_depth == 0:
                self._fail(
                    "SEM008",
                    "break is only valid inside a loop or switch",
                    statement,
                )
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
                actual_type = self._expression_type(
                    statement.value, expected_type=self.current_return_type
                )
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

    def _check_switch(self, statement: SwitchStmt) -> bool:
        selector_type = self._expression_type(statement.expression)
        if not self._same_equality_type(selector_type, selector_type):
            self._type_mismatch(
                "comparable value", selector_type, "switch selector", statement
            )

        before = set(self.initialized)
        before_deleted = set(self.deleted)
        seen_values: set[tuple[str, object]] = set()
        default_seen = False
        case_returns: list[bool] = []
        deleted_states: list[set[int]] = []
        self.break_depth += 1
        try:
            for case in statement.cases:
                if case.value is None:
                    if default_seen:
                        self._fail(
                            "SEM007", "switch may contain only one default case", case
                        )
                    default_seen = True
                else:
                    self.initialized = set(before)
                    self.deleted = set(before_deleted)
                    case_type = self._expression_type(case.value)
                    if not self._same_equality_type(selector_type, case_type):
                        self._type_mismatch(
                            "matching comparable type",
                            case_type,
                            "switch case",
                            case,
                        )
                    value = self._constant_value(case.value)
                    if value is _NOT_CONSTANT:
                        self._fail(
                            "SEM009",
                            "switch case label must be a compile-time constant",
                            case,
                        )
                    key = (case_type, value)
                    if key in seen_values:
                        self._fail(
                            "SEM007",
                            f"duplicate switch case value {value!r}",
                            case,
                        )
                    seen_values.add(key)

                self.initialized = set(before)
                self.deleted = set(before_deleted)
                self.scopes.append({})
                try:
                    returns = self._check_statements(case.statements)
                    case_returns.append(returns)
                    if not returns:
                        deleted_states.append(set(self.deleted))
                finally:
                    local_ids = {
                        symbol.symbol_id for symbol in self.scopes[-1].values()
                    }
                    self.scopes.pop()
                    self.initialized.difference_update(local_ids)
                    self.deleted.difference_update(local_ids)
                    for symbol_id in local_ids:
                        self.constant_values.pop(symbol_id, None)
        finally:
            self.break_depth -= 1

        self.initialized = before
        self.deleted = before_deleted.union(*deleted_states)
        return default_seen and bool(case_returns) and all(case_returns)

    def _checkTry(self, statement: TryStmt) -> bool:
        beforeInit = set(self.initialized)
        beforeDeleted = set(self.deleted)
        tryReturns = self._check_block(statement.try_block)
        tryInit = set(self.initialized)
        tryDeleted = set(self.deleted)

        errorType = self._checked_type(statement.error_type, allow_void=False)
        if errorType != "string":
            self._type_mismatch("string", errorType, "catch binding", statement.error_type)

        self.initialized = set(beforeInit)
        self.deleted = set(beforeDeleted)
        self.scopes.append({})
        try:
            symbol = self._new_symbol("string", statement.error_is_const)
            self.scopes[-1][statement.error_name] = symbol
            self.initialized.add(symbol.symbol_id)
            catchReturns = self._check_statements(statement.catch_block.statements)
            catchInit = set(self.initialized)
            catchDeleted = set(self.deleted)
        finally:
            localIds = {item.symbol_id for item in self.scopes[-1].values()}
            self.scopes.pop()
            self.initialized.difference_update(localIds)
            self.deleted.difference_update(localIds)
            for itemId in localIds:
                self.constant_values.pop(itemId, None)
        catchInit.difference_update(localIds)
        catchDeleted.difference_update(localIds)

        if tryReturns and catchReturns:
            self.initialized = beforeInit
            self.deleted = beforeDeleted
            return True
        if tryReturns:
            self.initialized = catchInit
            self.deleted = catchDeleted
            return False
        if catchReturns:
            self.initialized = tryInit
            self.deleted = tryDeleted
            return False
        self.initialized = tryInit & catchInit
        self.deleted = tryDeleted | catchDeleted
        return False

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
            self.deleted.difference_update(local_ids)
            for symbol_id in local_ids:
                self.constant_values.pop(symbol_id, None)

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
            self.deleted.difference_update(local_ids)
            for symbol_id in local_ids:
                self.constant_values.pop(symbol_id, None)

    def _check_statements(self, statements: list[Stmt]) -> bool:
        always_returns = False
        for statement in statements:
            statement_returns = self._check_statement(statement)
            always_returns = always_returns or statement_returns
        return always_returns

    def _expression_type(
        self, expression: Expr, expected_type: str | None = None
    ) -> str:
        if isinstance(expression, NewExpr):
            info = self.classes.get(expression.class_name)
            if info is None:
                self._fail(
                    "SEM004",
                    f"unknown class {expression.class_name!r}",
                    expression,
                )
            signature = self._lookup_constructor(expression.class_name)
            expected_types = signature[0] if signature is not None else ()
            visibility = (
                signature[1]
                if signature is not None
                else "public"
            )
            if visibility == "private" and self.current_class != expression.class_name:
                self._fail(
                    "SEM004",
                    f"constructor of class {expression.class_name!r} is private",
                    expression,
                )
            self._check_arguments(
                expression.arguments,
                expected_types,
                f"constructor of {expression.class_name!r}",
                expression,
            )
            return expression.class_name

        if isinstance(expression, CastExpr):
            target_type = self._checked_type(
                expression.target_type, allow_void=False
            )
            source_type = self._expression_type(expression.operand)
            self._validate_cast(source_type, target_type, expression)
            return target_type

        if isinstance(expression, NewArrayExpr):
            if not self._is_valid_array_value_type(expression.element_type):
                self._fail(
                    "SEM009",
                    f"invalid array element type {expression.element_type!r}",
                    expression,
                )
            for size in expression.dimensions:
                size_type = self._expression_type(size)
                if size_type != "int":
                    self._type_mismatch("int", size_type, "array size", size)
            return expression.element_type + "[]" * len(expression.dimensions)

        if isinstance(expression, ThisExpr):
            if self.current_class is None or not self.in_constructor:
                self._fail(
                    "SEM004",
                    "'this' is only valid inside a constructor",
                    expression,
                )
            return self.current_class

        if isinstance(expression, SuperExpr):
            self._fail(
                "SEM004",
                "'super' must be used to call a parent constructor or method",
                expression,
            )

        if isinstance(expression, ArrayLiteralExpr):
            expected_element_type = (
                expected_type[:-2]
                if expected_type is not None and expected_type.endswith("[]")
                else None
            )
            if not expression.elements:
                if (
                    expected_element_type is None
                    or not self._is_valid_array_value_type(expected_element_type)
                ):
                    self._fail(
                        "SEM001",
                        "empty array literal requires an expected array type",
                        expression,
                    )
                return expected_type
            element_type = expected_element_type
            for element in expression.elements:
                actual_type = self._expression_type(
                    element, expected_type=element_type
                )
                if actual_type == "null" and element_type is None:
                    self._fail(
                        "SEM001",
                        "array elements need an expected reference type for null",
                        element,
                    )
                if element_type is None:
                    if not self._is_valid_array_value_type(actual_type):
                        self._fail(
                            "SEM001",
                            "array elements must have one non-void value type",
                            element,
                        )
                    element_type = actual_type
                else:
                    self._require_assignable(
                        element_type, actual_type, "array element", element
                    )
            return f"{element_type}[]"

        if isinstance(expression, IndexExpr):
            target_type = self._expression_type(expression.array)
            index_type = self._expression_type(expression.index)
            if target_type != "string" and not target_type.endswith("[]"):
                self._type_mismatch(
                    "array or string", target_type, "index target", expression.array
                )
            if index_type != "int":
                self._type_mismatch("int", index_type, "array index", expression.index)
            return "char" if target_type == "string" else target_type[:-2]

        if isinstance(expression, MemberExpr):
            if (
                isinstance(expression.object, NameExpr)
                and expression.object.name in _MODULE_NAMES
            ):
                self._fail(
                    "SEM004",
                    "module members must be called",
                    expression,
                )
            object_type = self._expression_type(expression.object)
            field = self._lookup_field(object_type, expression.name)
            if field is None:
                self._fail(
                    "SEM004",
                    f"class {object_type!r} has no field {expression.name!r}",
                    expression,
                )
            if field.visibility == "private" and field.owner != self.current_class:
                self._fail(
                    "SEM004",
                    f"field {expression.name!r} is private in class "
                    f"{field.owner!r}",
                    expression,
                )
            return field.type_name

        if isinstance(expression, IncrementExpr):
            if not isinstance(expression.target, NameExpr):
                self._fail("SEM009", "'++' target must be a variable", expression)
            symbol = self._find_variable(expression.target.name)
            if symbol is None:
                field = self._implicit_field(expression.target.name, expression.target)
                if field is not None:
                    if field.type_name not in {"int", "float"}:
                        self._type_mismatch(
                            "int or float",
                            field.type_name,
                            "operand of '++'",
                            expression,
                        )
                    return field.type_name
                self._fail(
                    "SEM002",
                    f"undeclared variable {expression.target.name!r}",
                    expression.target,
                )
            self._require_live_binding(
                symbol, expression.target.name, expression
            )
            if symbol.is_const:
                self._fail(
                    "SEM003",
                    f"cannot assign to const variable {expression.target.name!r}",
                    expression.target,
                )
            if symbol.symbol_id not in self.initialized:
                self._fail(
                    "SEM010",
                    f"variable {expression.target.name!r} may be uninitialized",
                    expression.target,
                )
            if symbol.type_name not in {"int", "float"}:
                self._type_mismatch(
                    "int or float", symbol.type_name, "operand of '++'", expression
                )
            return symbol.type_name

        if isinstance(expression, DecrementExpr):
            if not isinstance(expression.target, NameExpr):
                self._fail("SEM009", "'--' target must be a variable", expression)
            symbol = self._find_variable(expression.target.name)
            if symbol is None:
                field = self._implicit_field(expression.target.name, expression.target)
                if field is not None:
                    if field.type_name not in {"int", "float"}:
                        self._type_mismatch(
                            "int or float",
                            field.type_name,
                            "operand of '--'",
                            expression,
                        )
                    return field.type_name
                self._fail(
                    "SEM002",
                    f"undeclared variable {expression.target.name!r}",
                    expression.target,
                )
            self._require_live_binding(
                symbol, expression.target.name, expression
            )
            if symbol.is_const:
                self._fail(
                    "SEM003",
                    f"cannot assign to const variable {expression.target.name!r}",
                    expression.target,
                )
            if symbol.symbol_id not in self.initialized:
                self._fail(
                    "SEM010",
                    f"variable {expression.target.name!r} may be uninitialized",
                    expression.target,
                )
            if symbol.type_name not in {"int", "float"}:
                self._type_mismatch(
                    "int or float", symbol.type_name, "operand of '--'", expression
                )
            return symbol.type_name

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
                field = self._implicit_field(expression.name, expression)
                if field is not None:
                    return field.type_name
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
            self._require_live_binding(symbol, expression.name, expression)
            if symbol.symbol_id not in self.initialized:
                self._fail(
                    "SEM010",
                    f"variable {expression.name!r} may be uninitialized",
                    expression,
                )
            return symbol.type_name

        if isinstance(expression, AssignExpr):
            if isinstance(expression.target, MemberExpr):
                root_name = self._root_variable_name(expression.target)
                symbol = (
                    self._find_variable(root_name)
                    if root_name is not None
                    else None
                )
                if symbol is not None and symbol.is_const:
                    self._fail(
                        "SEM003",
                        f"cannot modify fields through const object {root_name!r}",
                        expression.target,
                    )
                field_type = self._expression_type(expression.target)
                value_type = self._expression_type(
                    expression.value, expected_type=field_type
                )
                self._require_assignable(
                    field_type,
                    value_type,
                    "object field assignment",
                    expression.value,
                )
                return field_type
            if isinstance(expression.target, IndexExpr):
                target = expression.target
                target_type = self._expression_type(target.array)
                if target_type == "string":
                    self._fail(
                        "SEM003",
                        "cannot modify characters in a string",
                        target.array,
                    )
                root_name = self._root_variable_name(target.array)
                symbol = (
                    self._find_variable(root_name)
                    if root_name is not None
                    else None
                )
                if symbol is not None and symbol.is_const:
                    self._fail(
                        "SEM003",
                        f"cannot modify elements of const array {root_name!r}",
                        target.array,
                    )
                element_type = self._expression_type(target)
                value_type = self._expression_type(
                    expression.value, expected_type=element_type
                )
                self._require_assignable(
                    element_type,
                    value_type,
                    "array element assignment",
                    expression.value,
                )
                return element_type
            if not isinstance(expression.target, NameExpr):
                self._fail(
                    "SEM009",
                    "assignment target must be a variable or array element",
                    expression.target,
                )
            symbol = self._find_variable(expression.target.name)
            if symbol is None:
                field = self._implicit_field(
                    expression.target.name, expression.target
                )
                if field is not None:
                    value_type = self._expression_type(
                        expression.value, expected_type=field.type_name
                    )
                    self._require_assignable(
                        field.type_name,
                        value_type,
                        f"assignment to field {expression.target.name!r}",
                        expression.value,
                    )
                    return field.type_name
                self._fail(
                    "SEM002",
                    f"undeclared variable {expression.target.name!r}",
                    expression.target,
                )
            self._require_live_binding(
                symbol, expression.target.name, expression
            )
            if symbol.is_const:
                self._fail(
                    "SEM003",
                    f"cannot assign to const variable {expression.target.name!r}",
                    expression.target,
                )
            value_type = self._expression_type(expression.value)
            if (
                symbol.type_name.startswith("tensor[")
                and not value_type.startswith("tensor[")
            ):
                self._type_mismatch(
                    symbol.type_name,
                    value_type,
                    f"assignment to {expression.target.name!r}",
                    expression.value,
                )
            if symbol.type_name.startswith("tensor[") and value_type.startswith("tensor["):
                expected_shape = self._tensor_shape_from_type(symbol.type_name)
                value_shape = self._tensor_shape_from_type(value_type)
                if expected_shape is not None and value_shape is not None and expected_shape != value_shape:
                    self._fail(
                        "SEM004",
                        f"cannot assign tensor{value_shape} to {expression.target.name!r} of tensor{expected_shape}",
                        expression.value,
                    )
            self._require_assignable(
                symbol.type_name,
                value_type,
                f"assignment to {expression.target.name!r}",
                expression.value,
            )
            self.initialized.add(symbol.symbol_id)
            return symbol.type_name

        if isinstance(expression, CompoundAssignExpr):
            if isinstance(expression.target, IndexExpr):
                target_type = self._expression_type(expression.target.array)
                if target_type == "string":
                    self._fail(
                        "SEM003",
                        "cannot modify characters in a string",
                        expression.target.array,
                    )
                root_name = self._root_variable_name(expression.target.array)
                symbol = (
                    self._find_variable(root_name)
                    if root_name is not None
                    else None
                )
                if symbol is not None and symbol.is_const:
                    self._fail(
                        "SEM003",
                        f"cannot modify elements of const array {root_name!r}",
                        expression.target,
                    )
                target_type = self._expression_type(expression.target)
                value_type = self._expression_type(expression.value)
                result_type = self._binary_type(
                    expression.operator, target_type, value_type, expression
                )
                self._require_assignable(
                    target_type,
                    result_type,
                    "compound array element assignment",
                    expression,
                )
                return target_type
            if isinstance(expression.target, MemberExpr):
                root_name = self._root_variable_name(expression.target)
                symbol = (
                    self._find_variable(root_name)
                    if root_name is not None
                    else None
                )
                if symbol is not None and symbol.is_const:
                    self._fail(
                        "SEM003",
                        f"cannot modify fields through const object {root_name!r}",
                        expression.target,
                    )
                field_type = self._expression_type(expression.target)
                value_type = self._expression_type(expression.value)
                result_type = self._binary_type(
                    expression.operator, field_type, value_type, expression
                )
                self._require_assignable(
                    field_type,
                    result_type,
                    "compound field assignment",
                    expression,
                )
                return field_type
            self._fail(
                "SEM009",
                "compound assignment target must be a field or array element",
                expression.target,
            )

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

        if isinstance(expression, TernaryExpr):
            self._require_bool(expression.condition, "ternary condition")
            branch_input = set(self.initialized)
            true_type = self._expression_type(
                expression.true_branch, expected_type=expected_type
            )
            true_state = set(self.initialized)
            self.initialized = set(branch_input)
            false_type = self._expression_type(
                expression.false_branch, expected_type=expected_type
            )
            false_state = set(self.initialized)
            self.initialized = true_state & false_state
            return self._common_ternary_type(true_type, false_type, expression)

        if isinstance(expression, CallExpr):
            return self._call_type(expression)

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
        if isinstance(call.callee, SuperExpr):
            if self.current_class is None or not self.in_constructor:
                self._fail(
                    "SEM004",
                    "'super(...)' is only valid inside a constructor",
                    call,
                )
            parent = self.classes[self.current_class].superclass
            if parent is None:
                self._fail(
                    "SEM004",
                    "class has no superclass constructor to call",
                    call,
                )
            signature = self._lookup_constructor(parent)
            expected_types = signature[0] if signature is not None else ()
            visibility = signature[1] if signature is not None else "public"
            if visibility != "public":
                self._fail(
                    "SEM004",
                    f"constructor of class {parent!r} is private",
                    call,
                )
            self._check_arguments(
                call.arguments, expected_types, f"constructor of {parent!r}", call
            )
            return "void"
        if isinstance(call.callee, MemberExpr):
            if isinstance(call.callee.object, SuperExpr):
                if self.current_class is None:
                    self._fail(
                        "SEM004", "'super' is only valid inside a class", call
                    )
                parent = self.classes[self.current_class].superclass
                if parent is None:
                    self._fail("SEM004", "class has no superclass", call)
                return self._check_method_call(
                    parent,
                    call.callee.name,
                    call.arguments,
                    call,
                )
            if (
                isinstance(call.callee.object, NameExpr)
                and call.callee.object.name not in _MODULE_NAMES
                and self._find_variable(call.callee.object.name) is None
            ):
                return self._module_call_type(
                    call.callee, call.arguments, call
                )
            if not (
                isinstance(call.callee.object, NameExpr)
                and call.callee.object.name in _MODULE_NAMES
            ):
                object_type = self._expression_type(call.callee.object)
                return self._check_method_call(
                    object_type,
                    call.callee.name,
                    call.arguments,
                    call,
                )
            return self._module_call_type(call.callee, call.arguments, call)
        if not isinstance(call.callee, NameExpr):
            self._fail("SEM004", "only named functions can be called", call)
        name = call.callee.name
        if name in self.classes and self._find_variable(name) is None:
            if len(call.arguments) != 1:
                self._fail(
                    "SEM004",
                    f"class cast {name!r} expects 1 argument(s), "
                    f"got {len(call.arguments)}",
                    call,
                )
            source_type = self._expression_type(call.arguments[0])
            self._validate_cast(source_type, name, call)
            return name
        if name in {"print", "println"}:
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
        if self.current_class is not None:
            method = self._lookup_method(self.current_class, name)
            if method is not None:
                return self._check_method_call(
                    self.current_class,
                    name,
                    call.arguments,
                    call,
                )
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
            actual_type = self._expression_type(
                argument, expected_type=expected_type
            )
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
        module_name = _MODULE_ALIASES.get(member.object.name, member.object.name)
        module = _MODULE_SIGNATURES.get(module_name)
        if module is None:
            self._fail("SEM004", f"unknown module {module_name!r}", member.object)
        if module_name != "array" and module_name not in self.imported_modules:
            self._fail(
                "SEM004",
                f"module {module_name!r} is not imported; add 'import "
                f"{module_name};'",
                member.object,
            )
        if module_name == "array" and member.name == "len":
            if len(arguments) != 1:
                self._fail(
                    "SEM004",
                    f"array.len expects 1 argument(s), got {len(arguments)}",
                    call,
                )
            argument = arguments[0]
            expected_type = (
                "int[]"
                if isinstance(argument, ArrayLiteralExpr) and not argument.elements
                else None
            )
            argument_type = self._expression_type(
                argument, expected_type=expected_type
            )
            if not argument_type.endswith("[]"):
                self._type_mismatch(
                    "array", argument_type, "arguments to array.len", argument
                )
            return "int"
        if module_name == "array" and member.name == "get":
            if len(arguments) != 2:
                self._fail(
                    "SEM004",
                    f"array.get expects 2 argument(s), got {len(arguments)}",
                    call,
                )
            array_type = self._expression_type(arguments[0])
            if not array_type.endswith("[]"):
                self._type_mismatch("array", array_type, "argument 1 to array.get", arguments[0])
            index_type = self._expression_type(arguments[1])
            if index_type != "int":
                self._type_mismatch("int", index_type, "argument 2 to array.get", arguments[1])
            return array_type[:-2]
        if module_name == "array" and member.name == "set":
            if len(arguments) != 3:
                self._fail(
                    "SEM004",
                    f"array.set expects 3 argument(s), got {len(arguments)}",
                    call,
                )
            array_expr = arguments[0]
            root_name = self._root_variable_name(array_expr)
            symbol = self._find_variable(root_name) if root_name is not None else None
            if symbol is not None and symbol.is_const:
                self._fail(
                    "SEM003",
                    f"cannot modify elements of const array {root_name!r}",
                    array_expr,
                )
            array_type = self._expression_type(array_expr)
            if not array_type.endswith("[]"):
                self._type_mismatch("array", array_type, "argument 1 to array.set", array_expr)
            index_type = self._expression_type(arguments[1])
            if index_type != "int":
                self._type_mismatch("int", index_type, "argument 2 to array.set", arguments[1])
            element_type = array_type[:-2]
            value_type = self._expression_type(arguments[2], expected_type=element_type)
            self._require_assignable(element_type, value_type, "argument 3 to array.set", arguments[2])
            return "void"
        if module_name == "collections" and member.name in {
            "put",
            "mapPut",
            "remove",
            "mapRemove",
        }:
            if arguments:
                root_name = self._root_variable_name(arguments[0])
                symbol = (
                    self._find_variable(root_name)
                    if root_name is not None
                    else None
                )
                if symbol is not None and symbol.is_const:
                    self._fail(
                        "SEM003",
                        f"cannot modify const map {root_name!r}",
                        arguments[0],
                    )
        if module_name == "convert" and member.name == "format":
            if len(arguments) != 1:
                self._fail(
                    "SEM004",
                    f"convert.format expects 1 argument(s), got {len(arguments)}",
                    call,
                )
            value_type = self._expression_type(arguments[0])
            if value_type == "null":
                return "string"
            if value_type not in _VALUE_TYPES:
                self._type_mismatch(
                    "printable primitive value", value_type,
                    "argument to convert.format", arguments[0]
                )
            return "string"
        if module_name == "json" and member.name == "stringify":
            if len(arguments) != 1:
                self._fail(
                    "SEM004",
                    f"json.stringify expects 1 argument(s), got {len(arguments)}",
                    call,
                )
            valueType = self._expression_type(arguments[0])
            if (
                valueType == "null"
                or valueType == "map"
                or valueType in _VALUE_TYPES
                or (
                    valueType.endswith("[]")
                    and self._array_base_type(valueType) in _VALUE_TYPES
                )
            ):
                return "string"
            self._type_mismatch(
                "JSON-serializable value",
                valueType,
                "argument to json.stringify",
                arguments[0],
            )
        if module_name in {"tensor", "ml", "nn"}:
            return self._tensor_call_type(
                module_name, member.name, arguments, call
            )
        overloads = module.get(member.name)
        if overloads is None:
            self._fail(
                "SEM004",
                f"unknown function {module_name}.{member.name}",
                member,
            )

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

        expected_types = (
            arity_matches[0].parameter_types
            if len(arity_matches) == 1
            else (None,) * len(arguments)
        )
        argument_types = [
            self._expression_type(argument, expected_type=expected_type)
            for argument, expected_type in zip(arguments, expected_types)
        ]
        for signature in arity_matches:
            if all(
                expected == actual
                or (self._is_reference_type(expected) and actual == "null")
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

    def _tensor_call_type(
        self,
        module_name: str,
        member: str,
        arguments: list[Expr],
        call: CallExpr,
    ) -> str:
        if module_name == "tensor" and member == "reshape" and len(arguments) >= 3:
            shape = self._infer_constant_shape(arguments[1:])
            source_shape = self._infer_tensor_shape(arguments[0])
            if shape is not None and source_shape is not None:
                if self._tensor_element_count(shape) != self._tensor_element_count(source_shape):
                    self._fail(
                        "SEM004",
                        f"tensor.reshape size mismatch: {source_shape} cannot reshape to {shape}",
                        call,
                    )
            return self._annotate_tensor("tensor", shape)
        if module_name == "nn" and member == "dense":
            if len(arguments) != 3:
                self._fail(
                    "SEM004",
                    f"nn.dense expects 3 argument(s), got {len(arguments)}",
                    call,
                )
            input_type = self._expression_type(arguments[0])
            self._require_assignable(
                "tensor",
                input_type,
                "argument 1 to nn.dense",
                arguments[0],
            )
            units_type = self._expression_type(arguments[1])
            in_features_type = self._expression_type(arguments[2])
            if units_type != "int":
                self._type_mismatch("int", units_type, "argument 2 to nn.dense", arguments[1])
            if in_features_type != "int":
                self._type_mismatch("int", in_features_type, "argument 3 to nn.dense", arguments[2])
            units = self._constant_int(arguments[1])
            in_features = self._constant_int(arguments[2])
            if units is not None and in_features is not None:
                input_shape = self._infer_tensor_shape(arguments[0])
                if input_shape is not None and (
                    len(input_shape) != 1 or input_shape[0] != in_features
                ):
                    self._fail(
                        "SEM004",
                        f"nn.dense expects input of shape [{in_features}], got {input_shape}",
                        arguments[0],
                    )
            return self._annotate_tensor("tensor", (units,) if units is not None else None)
        overloads = _MODULE_SIGNATURES[module_name].get(member)
        if overloads is None:
            self._fail("SEM004", f"unknown function {module_name}.{member}", call)
        arity_matches = [
            signature
            for signature in overloads
            if len(signature.parameter_types) == len(arguments)
        ]
        if not arity_matches:
            counts = sorted({len(signature.parameter_types) for signature in overloads})
            self._fail(
                "SEM004",
                f"{module_name}.{member} expects "
                + " or ".join(str(count) for count in counts)
                + f" argument(s), got {len(arguments)}",
                call,
            )
        expected_types = (
            arity_matches[0].parameter_types
            if len(arity_matches) == 1
            else (None,) * len(arguments)
        )
        argument_types = [
            self._expression_type(argument, expected_type=expected_type)
            for argument, expected_type in zip(arguments, expected_types)
        ]
        for signature in arity_matches:
            if all(
                expected == actual
                or (self._is_reference_type(expected) and actual == "null")
                or (self._is_tensor_type(expected) and self._is_tensor_type(actual))
                for expected, actual in zip(signature.parameter_types, argument_types)
            ):
                self._check_tensor_operands(
                    module_name, member, arguments, signature, call
                )
                return self._annotate_tensor_return(
                    module_name, member, arguments, signature
                )
        expected = " or ".join(
            "(" + ", ".join(signature.parameter_types) + ")"
            for signature in arity_matches
        )
        actual = "(" + ", ".join(argument_types) + ")"
        self._type_mismatch(
            expected,
            actual,
            f"arguments to {module_name}.{member}",
            call,
        )

    def _annotate_tensor_return(
        self,
        module_name: str,
        member: str,
        arguments: list[Expr],
        signature: NativeSignature,
    ) -> str:
        if signature.return_type != "tensor":
            return signature.return_type
        if member == "reshape":
            shape = self._infer_constant_shape(arguments[1:])
            if shape is not None:
                return self._annotate_tensor("tensor", shape)
            return "tensor"
        if member == "flatten":
            inner = self._infer_tensor_shape(arguments[0])
            if inner is not None:
                return self._annotate_tensor("tensor", (self._tensor_element_count(inner),))
            return "tensor"
        if member in {"relu", "sigmoid", "tanh"}:
            inner = self._infer_tensor_shape(arguments[0])
            return self._annotate_tensor("tensor", inner)
        if member == "add":
            left = self._infer_tensor_shape(arguments[0])
            return self._annotate_tensor("tensor", left)
        if member == "matmul":
            left = self._infer_tensor_shape(arguments[0])
            right = self._infer_tensor_shape(arguments[1])
            if left is not None and right is not None:
                return self._annotate_tensor(
                    "tensor", list(left[:-1]) + [right[-1]]
                )
            return "tensor"
        if member == "ones" or member == "zeros":
            shape = self._infer_constant_shape(arguments[:2])
            return self._annotate_tensor("tensor", shape)
        if member == "fromArray":
            length = self._array_literal_length(arguments[0])
            return self._annotate_tensor("tensor", (length,) if length is not None else None)
        return "tensor"

    def _check_tensor_operands(
        self,
        module_name: str,
        member: str,
        arguments: list[Expr],
        signature: NativeSignature,
        call: CallExpr,
    ) -> None:
        def _is_tensor_type(self, type_name: str) -> bool:
            return type_name == "tensor" or self._tensor_shape_from_type(type_name) is not None

        for index, (argument, expected_type) in enumerate(
            zip(arguments, signature.parameter_types), start=1
        ):
            if expected_type == "tensor":
                root_name = self._root_variable_name(argument)
                symbol = (
                    self._find_variable(root_name) if root_name is not None else None
                )
                if symbol is not None and symbol.is_const:
                    if member in {"set"}:
                        self._fail(
                            "SEM003",
                            f"cannot modify const tensor {root_name!r}",
                            argument,
                        )
                actual = self._expression_type(argument)
                if not self._is_tensor_type(actual):
                    self._type_mismatch(
                        "tensor", actual, f"argument {index} to {module_name}.{member}", argument
                    )
        if member == "matmul" and len(arguments) == 2:
            left_shape = self._infer_tensor_shape(arguments[0])
            right_shape = self._infer_tensor_shape(arguments[1])
            if left_shape is not None and right_shape is not None:
                if len(left_shape) != len(right_shape):
                    self._fail(
                        "SEM004",
                        f"tensor.matmul expects matching ranks, got {left_shape} and {right_shape}",
                        call,
                    )
                if len(left_shape) > 2:
                    for axis in range(len(left_shape) - 2):
                        if left_shape[axis] != right_shape[axis]:
                            self._fail(
                                "SEM004",
                                f"tensor.matmul batch shape mismatch: {left_shape} and {right_shape}",
                                call,
                            )
                if left_shape[-1] != right_shape[-2]:
                    self._fail(
                        "SEM004",
                        f"tensor.matmul shape mismatch: {left_shape} and {right_shape}",
                        call,
                    )
        if member == "reshape":
            if len(arguments) < 3:
                return
            shape = self._infer_constant_shape(arguments[1:])
            source_shape = self._infer_tensor_shape(arguments[0])
            if shape is not None and source_shape is not None:
                if self._tensor_element_count(shape) != self._tensor_element_count(source_shape):
                    self._fail(
                        "SEM004",
                        f"tensor.reshape size mismatch: {source_shape} cannot reshape to {shape}",
                        call,
                    )

    def _infer_tensor_shape(self, expression: Expr) -> tuple[int, ...] | None:
        if isinstance(expression, NameExpr):
            symbol = self._find_variable(expression.name)
            if symbol is not None:
                return self._tensor_shape_from_type(symbol.type_name)
            return None
        if isinstance(expression, CallExpr) and isinstance(expression.callee, MemberExpr):
            module_name = (
                expression.callee.object.name
                if isinstance(expression.callee.object, NameExpr)
                else None
            )
            member = expression.callee.name
            if module_name == "tensor" and member in {"ones", "zeros"}:
                dims = self._infer_constant_shape(expression.arguments[:2])
                if dims is not None:
                    return dims
            if module_name == "tensor" and member == "reshape":
                source_shape = self._infer_tensor_shape(expression.arguments[0])
                shape = self._infer_constant_shape(expression.arguments[1:])
                if source_shape is not None and shape is not None:
                    if self._tensor_element_count(shape) != self._tensor_element_count(source_shape):
                        self._fail(
                            "SEM004",
                            f"tensor.reshape size mismatch: {source_shape} cannot reshape to {shape}",
                            expression,
                        )
                    return shape
                return shape
            if module_name == "tensor" and member == "fromArray":
                length = self._array_literal_length(expression.arguments[0])
                return (length,) if length is not None else None
            if module_name == "tensor" and member == "flatten":
                inner = self._infer_tensor_shape(expression.arguments[0])
                return (self._tensor_element_count(inner),) if inner is not None else None
            if module_name in {"tensor", "ml"} and member in {"relu", "sigmoid", "tanh"}:
                inner = self._infer_tensor_shape(expression.arguments[0])
                return inner
            if module_name == "nn" and member == "dense":
                units = self._constant_int(expression.arguments[1])
                return (units,) if units is not None else None
            if module_name == "tensor" and member == "add":
                left = self._infer_tensor_shape(expression.arguments[0])
                right = self._infer_tensor_shape(expression.arguments[1])
                if left is not None and right is not None and left == right:
                    return left
                return None
        if isinstance(expression, ArrayLiteralExpr):
            return (len(expression.elements),)
        return None

    def _tensor_shape_from_type(self, type_name: str) -> tuple[int, ...] | None:
        if not type_name.startswith("tensor["):
            return None
        body = type_name[len("tensor["):-1]
        try:
            return tuple(int(part) for part in body.split(","))
        except ValueError:
            return None

    def _annotate_tensor(self, type_name: str, shape: tuple[int, ...] | None) -> str:
        if shape is None:
            return type_name
        return "tensor[" + ",".join(str(dim) for dim in shape) + "]"

    def _infer_constant_shape(
        self, expressions: list[Expr]
    ) -> tuple[int, ...] | None:
        dims: list[int] = []
        for expression in expressions:
            value = self._constant_int(expression)
            if value is None:
                return None
            if value <= 0:
                self._fail(
                    "SEM004",
                    f"tensor dimensions must be positive, got {value}",
                    expression,
                )
            dims.append(value)
        return tuple(dims)

    def _constant_int(self, expression: Expr) -> int | None:
        if isinstance(expression, LiteralExpr) and type(expression.value) is int:
            return expression.value
        return None

    def _tensor_element_count(self, shape: tuple[int, ...]) -> int:
        total = 1
        for dimension in shape:
            total *= dimension
        return total

    def _array_literal_length(self, expression: Expr) -> int | None:
        if isinstance(expression, ArrayLiteralExpr):
            return len(expression.elements)
        return None

    def _check_method_call(
        self,
        class_name: str,
        method_name: str,
        arguments: list[Expr],
        call: CallExpr,
    ) -> str:
        method = self._lookup_method(class_name, method_name)
        if method is None:
            self._fail(
                "SEM004",
                f"class {class_name!r} has no method {method_name!r}",
                call,
            )
        if method.visibility == "private" and method.owner != self.current_class:
            self._fail(
                "SEM004",
                f"method {method_name!r} is private in class {method.owner!r}",
                call,
            )
        self._check_arguments(
            arguments,
            method.parameter_types,
            f"method {method_name!r}",
            call,
        )
        return method.return_type

    def _check_arguments(
        self,
        arguments: list[Expr],
        expected_types: tuple[str, ...],
        context: str,
        node: Node,
    ) -> None:
        if len(arguments) != len(expected_types):
            self._fail(
                "SEM004",
                f"{context} expects {len(expected_types)} argument(s), "
                f"got {len(arguments)}",
                node,
            )
        for index, (argument, expected_type) in enumerate(
            zip(arguments, expected_types), start=1
        ):
            actual_type = self._expression_type(
                argument, expected_type=expected_type
            )
            self._require_assignable(
                expected_type,
                actual_type,
                f"argument {index} to {context}",
                argument,
            )

    def _lookup_field(
        self, class_name: str | None, field_name: str
    ) -> FieldSymbol | None:
        if class_name is None or class_name not in self.classes:
            return None
        info = self.classes[class_name]
        field_symbol = info.fields.get(field_name)
        if field_symbol is not None:
            return field_symbol
        return self._lookup_field(info.superclass, field_name)

    def _implicit_field(self, name: str, node: Node) -> FieldSymbol | None:
        if self.current_class is None:
            return None
        field_symbol = self._lookup_field(self.current_class, name)
        if (
            field_symbol is not None
            and field_symbol.visibility == "private"
            and field_symbol.owner != self.current_class
        ):
            self._fail(
                "SEM004",
                f"field {name!r} is private in class {field_symbol.owner!r}",
                node,
            )
        return field_symbol

    def _lookup_method(
        self, class_name: str | None, method_name: str
    ) -> MethodSymbol | None:
        if class_name is None or class_name not in self.classes:
            return None
        info = self.classes[class_name]
        method = info.methods.get(method_name)
        if method is not None:
            return method
        return self._lookup_method(info.superclass, method_name)

    def _lookup_constructor(
        self, class_name: str
    ) -> tuple[tuple[str, ...], str] | None:
        info = self.classes[class_name]
        if info.constructor is None:
            return ((), info.constructor_visibility)
        return (info.constructor[0], info.constructor_visibility)

    def _is_subclass(self, child: str, parent: str) -> bool:
        current: str | None = child
        while current is not None:
            if current == parent:
                return True
            current = self.classes[current].superclass
        return False

    def _validate_cast(self, source: str, target: str, node: Node) -> None:
        if source == target:
            return
        primitive_types = _VALUE_TYPES
        if source in primitive_types and target in primitive_types:
            if (source, target) in {("bool", "char"), ("char", "bool")}:
                self._fail(
                    "SEM001",
                    f"cannot cast {source!r} to {target!r}",
                    node,
                )
            return
        if source == "null" and (
            target == "string" or target == "map" or target in self.classes
        ):
            return
        if (
            source in self.classes
            and target in self.classes
            and (self._is_subclass(source, target) or self._is_subclass(target, source))
        ):
            return
        self._fail(
            "SEM001",
            f"cannot cast {source!r} to {target!r}",
            node,
        )

    def _common_ternary_type(self, left: str, right: str, node: Node) -> str:
        if left == right:
            return left
        if left == "null" and self._is_reference_type(right):
            return right
        if right == "null" and self._is_reference_type(left):
            return left
        if left in self.classes and right in self.classes:
            ancestors: set[str] = set()
            current: str | None = left
            while current is not None:
                ancestors.add(current)
                current = self.classes[current].superclass
            current = right
            while current is not None:
                if current in ancestors:
                    return current
                current = self.classes[current].superclass
        self._type_mismatch(
            "compatible branch types",
            f"{left} and {right}",
            "ternary expression",
            node,
        )

    def _same_equality_type(self, left: str, right: str) -> bool:
        if left == right and (
            left in _VALUE_TYPES | {"null"}
            or self._is_reference_type(left)
        ):
            return True
        if left == "null" and self._is_reference_type(right):
            return True
        if right == "null" and self._is_reference_type(left):
            return True
        return (
            left in self.classes
            and right in self.classes
            and (self._is_subclass(left, right) or self._is_subclass(right, left))
        )

    def _require_bool(self, expression: Expr, context: str) -> None:
        actual_type = self._expression_type(expression)
        if actual_type != "bool":
            self._type_mismatch("bool", actual_type, context, expression)

    def _require_assignable(
        self, expected: str, actual: str, context: str, node: Node
    ) -> None:
        if (
            expected == actual
            or (self._is_reference_type(expected) and actual == "null")
            or (self._is_tensor_type(expected) and self._is_tensor_type(actual))
            or (
                expected in self.classes
                and actual in self.classes
                and self._is_subclass(actual, expected)
            )
        ):
            return
        self._type_mismatch(expected, actual, context, node)

    def _require_live_binding(
        self, symbol: VariableSymbol, name: str, node: Node
    ) -> None:
        if symbol.symbol_id in self.deleted:
            self._fail("SEM002", f"variable {name!r} has been deleted", node)

    def _type_mismatch(
        self, expected: str, actual: str, context: str, node: Node
    ) -> NoReturn:
        self._fail(
            "SEM001",
            f"type mismatch in {context}: expected {expected}, got {actual}",
            node,
        )

    def _checked_type(self, type_ref: TypeRef, allow_void: bool) -> str:
        type_name = type_ref.name
        if (
            self._array_base_type(type_name) == "map"
            and "collections" not in self.requested_modules
        ):
            self._fail(
                "SEM004",
                "module 'collections' is not imported; add 'import collections;'",
                type_ref,
            )
        if type_name.endswith("[]"):
            if not self._is_valid_array_value_type(type_name):
                self._fail(
                    "SEM009",
                    f"invalid array element type {self._array_base_type(type_name)!r}",
                    type_ref,
                )
            return type_name
        if type_name not in _ALL_TYPES and type_name not in self.classes:
            self._fail("SEM009", f"unknown type {type_name!r}", type_ref)
        if type_name == "void" and not allow_void:
            self._fail(
                "SEM009",
                "void is only valid as a function return type",
                type_ref,
            )
        return type_name

    def _array_base_type(self, type_name: str) -> str:
        while type_name.endswith("[]"):
            type_name = type_name[:-2]
        return type_name

    def _is_valid_array_value_type(self, type_name: str) -> bool:
        base_type = self._array_base_type(type_name)
        return (
            base_type in _VALUE_TYPES
            or base_type in _REFERENCE_TYPES
            or base_type in self.classes
        )

    def _is_tensor_type(self, type_name: str) -> bool:
        return type_name == "tensor" or self._tensor_shape_from_type(type_name) is not None

    def _is_reference_type(self, type_name: str) -> bool:
        return (
            type_name == "string"
            or self._is_tensor_type(type_name)
            or type_name in _REFERENCE_TYPES
            or type_name in self.classes
            or type_name.endswith("[]")
        )

    def _root_variable_name(self, expression: Expr) -> str | None:
        while isinstance(expression, (MemberExpr, IndexExpr)):
            expression = (
                expression.object
                if isinstance(expression, MemberExpr)
                else expression.array
            )
        return expression.name if isinstance(expression, NameExpr) else None

    def _declare_local(
        self, name: str, symbol: VariableSymbol, node: Node | None = None
    ) -> None:
        if name in _ALWAYS_RESERVED_MODULES or (
            name in _MODULE_NAMES and name in self.requested_modules
        ):
            self._fail("SEM007", f"module name {name!r} is reserved", node)
        scope = self.scopes[-1]
        if name in scope:
            previous = scope[name]
            if previous.symbol_id not in self.deleted:
                self._fail(
                    "SEM007",
                    f"duplicate declaration of {name!r} in the same scope",
                    node,
                )
            self.deleted.discard(previous.symbol_id)
        scope[name] = symbol

    def _new_symbol(self, type_name: str, is_const: bool) -> VariableSymbol:
        symbol = VariableSymbol(type_name, is_const, self.next_symbol_id)
        self.next_symbol_id += 1
        return symbol

    def _integer_constant(self, expression: Expr) -> int | None:
        if isinstance(expression, CastExpr):
            value = self._constant_value(expression)
            return value if type(value) is int else None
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

    def _castOperandSource(self, expression: Expr) -> str | None:
        if isinstance(expression, LiteralExpr):
            return expression.type_name
        if isinstance(expression, CastExpr):
            return expression.target_type.name
        if isinstance(expression, NameExpr):
            symbol = self._find_variable(expression.name)
            return symbol.type_name if symbol is not None else None
        return None

    def _constant_value(self, expression: Expr) -> object:
        if isinstance(expression, LiteralExpr):
            return expression.value
        if isinstance(expression, CastExpr):
            value = self._constant_value(expression.operand)
            if value is _NOT_CONSTANT:
                return _NOT_CONSTANT
            target = expression.target_type.name
            source = self._castOperandSource(expression.operand)
            try:
                if target == "string" and type(value) in {int, float, bool, str}:
                    return str(value).lower() if type(value) is bool else str(value)
                if target == "int":
                    convertedInt: int | None = None
                    if source == "char" and isinstance(value, str):
                        try:
                            convertedInt = int(value, 10)
                        except ValueError:
                            convertedInt = ord(value)
                    elif type(value) in {int, float, bool}:
                        convertedInt = int(value)
                    elif isinstance(value, str):
                        convertedInt = int(value, 10)
                    if convertedInt is not None and _INT_MIN <= convertedInt <= _INT_MAX:
                        return convertedInt
                    return _NOT_CONSTANT
                if target == "float":
                    convertedFloat: float | None = None
                    if type(value) in {int, float, bool}:
                        convertedFloat = float(value)
                    elif isinstance(value, str):
                        convertedFloat = float(value)
                    if convertedFloat is not None and math.isfinite(convertedFloat):
                        return convertedFloat
                    return _NOT_CONSTANT
                if target == "bool":
                    if type(value) is bool:
                        return value
                    if type(value) in {int, float}:
                        return value != 0
                    if isinstance(value, str) and value.lower() in {"true", "false"}:
                        return value.lower() == "true"
                if target == "char":
                    if isinstance(value, str) and len(value) == 1:
                        return value
                    if type(value) in {int, float}:
                        codepoint = int(value)
                        if 0 <= codepoint <= 0x10FFFF and not 0xD800 <= codepoint <= 0xDFFF:
                            return chr(codepoint)
            except (ValueError, OverflowError):
                return _NOT_CONSTANT
            return _NOT_CONSTANT
        if isinstance(expression, NameExpr):
            symbol = self._find_variable(expression.name)
            if symbol is not None and symbol.is_const:
                return self.constant_values.get(symbol.symbol_id, _NOT_CONSTANT)
        if isinstance(expression, UnaryExpr):
            value = self._constant_value(expression.operand)
            if value is _NOT_CONSTANT:
                return _NOT_CONSTANT
            if expression.operator == "!" and type(value) is bool:
                return not value
            if expression.operator == "+" and type(value) in {int, float}:
                return value
            if expression.operator == "-" and type(value) in {int, float}:
                return -value
            return _NOT_CONSTANT
        if isinstance(expression, BinaryExpr):
            left = self._constant_value(expression.left)
            if left is _NOT_CONSTANT:
                return _NOT_CONSTANT
            if expression.operator == "&&" and left is False:
                return False
            if expression.operator == "||" and left is True:
                return True
            right = self._constant_value(expression.right)
            if right is _NOT_CONSTANT:
                return _NOT_CONSTANT
            if expression.operator == "&&" and type(left) is type(right) is bool:
                return left and right
            if expression.operator == "||" and type(left) is type(right) is bool:
                return left or right
            if expression.operator == "==":
                return left == right
            if expression.operator == "!=":
                return left != right
            if expression.operator in {"<", "<=", ">", ">="}:
                if expression.operator == "<":
                    return left < right
                if expression.operator == "<=":
                    return left <= right
                if expression.operator == ">":
                    return left > right
                return left >= right
            if expression.operator == "+" and type(left) is type(right) is str:
                return left + right
            if (
                type(left) in {int, float}
                and type(left) is type(right)
                and expression.operator in {"+", "-", "*", "/", "%"}
            ):
                if expression.operator in {"/", "%"} and right == 0:
                    return _NOT_CONSTANT
                if expression.operator == "+":
                    return left + right
                if expression.operator == "-":
                    return left - right
                if expression.operator == "*":
                    return left * right
                if expression.operator == "/" and type(left) is int:
                    quotient = abs(left) // abs(right)
                    return -quotient if (left < 0) != (right < 0) else quotient
                if expression.operator == "/":
                    return left / right
                quotient = abs(left) // abs(right)
                if (left < 0) != (right < 0):
                    quotient = -quotient
                return left - quotient * right
        if isinstance(expression, TernaryExpr):
            condition = self._constant_value(expression.condition)
            if condition is _NOT_CONSTANT or type(condition) is not bool:
                return _NOT_CONSTANT
            branch = (
                expression.true_branch if condition else expression.false_branch
            )
            return self._constant_value(branch)
        return _NOT_CONSTANT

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
            node.end_line if node is not None else None,
            node.end_column if node is not None else None,
        )


def analyze(
    program: Program, source_path: Path | None = None
) -> Program:
    if source_path is not None:
        from lumina.modules import load_imports

        program = load_imports(program, source_path)
    return SemanticAnalyzer().analyze(program)
