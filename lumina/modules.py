from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from pathlib import Path

from lumina import ast
from lumina.lexer import Lexer
from lumina.parser import Parser
from lumina.semantic import SemanticError

_BUILTIN_MODULES = {
    "String",
    "array",
    "collections",
    "collectionsmap",
    "convert",
    "convertparse",
    "date",
    "fs",
    "io",
    "json",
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
    "GUI",
    "gui",
    "random",
    "net",
    "http",
    "path",
    "regex",
    "text",
    "time",
    "timedate",
}


class _Module:
    def __init__(
        self, path: Path, alias: str, program: ast.Program, index: int
    ) -> None:
        self.path = path
        self.alias = alias
        self.program = program
        self.index = index
        self.dependencies: dict[str, _Module] = {}
        self.symbols: dict[str, str] = {}
        self.symbol_kinds: dict[str, object] = {}


class _ModuleLoader:
    def __init__(self, entry_path: Path) -> None:
        self.entry_path = entry_path.resolve()
        self.modules: dict[Path, _Module] = {}
        self.active: list[Path] = []
        self.order: list[_Module] = []
        self.builtin_imports: list[ast.ImportDecl] = []
        self.builtin_names: set[str] = set()

    def load(self, entry: ast.Program) -> ast.Program:
        entry_dependencies = self._load_dependencies(entry, self.entry_path.parent)
        declarations: list[ast.TopLevel] = []
        for module in self.order:
            declarations.extend(self._rewrite_module(module))
        for declaration in entry.declarations:
            if isinstance(declaration, ast.ImportDecl):
                if declaration.module_name in _BUILTIN_MODULES:
                    self._add_builtin(declaration)
                continue
            declarations.append(self._rewrite_node(declaration, {}, entry_dependencies))
        return ast.Program(
            [*self.builtin_imports, *declarations],
            line=entry.line,
            column=entry.column,
        )

    def _load_dependencies(
        self, program: ast.Program, base_path: Path
    ) -> dict[str, _Module]:
        dependencies: dict[str, _Module] = {}
        imported_names: set[str] = set()
        for declaration in program.declarations:
            if not isinstance(declaration, ast.ImportDecl):
                continue
            if declaration.module_name in imported_names:
                raise SemanticError(
                    "SEM004",
                    f"module {declaration.module_name!r} is imported more than once",
                    declaration.line,
                    declaration.column,
                )
            imported_names.add(declaration.module_name)
            if (
                declaration.module_path is None
                and declaration.module_name in _BUILTIN_MODULES
            ):
                self._add_builtin(declaration)
                continue
            if declaration.module_name in _BUILTIN_MODULES:
                raise SemanticError(
                    "SEM004",
                    f"local module name {declaration.module_name!r} conflicts "
                    "with a built-in module",
                    declaration.line,
                    declaration.column,
                )
            relative_path = (
                declaration.module_path or f"{declaration.module_name}.lum"
            )
            path = (base_path / relative_path).resolve()
            if path.suffix.lower() != ".lum":
                raise SemanticError(
                    "SEM004",
                    "imported source files must use the .lum extension",
                    declaration.line,
                    declaration.column,
                )
            if not path.is_file() and declaration.module_path is None:
                raise SemanticError(
                    "SEM004",
                    f"unknown module {declaration.module_name!r}",
                    declaration.line,
                    declaration.column,
                )
            module = self._load_module(
                path, declaration.module_name, declaration
            )
            dependencies[declaration.module_name] = module
        declared_names = {
            declaration.name
            for declaration in program.declarations
            if isinstance(
                declaration, (ast.FunctionDecl, ast.ClassDecl, ast.VarDecl)
            )
        }
        for declaration in program.declarations:
            if not isinstance(declaration, ast.ImportDecl):
                continue
            alias = declaration.module_name
            if alias not in dependencies:
                continue
            if alias in declared_names:
                raise SemanticError(
                    "SEM007",
                    f"module name {alias!r} conflicts with a top-level declaration",
                    declaration.line,
                    declaration.column,
                )
        return dependencies

    def _load_module(
        self, path: Path, alias: str, declaration: ast.ImportDecl
    ) -> _Module:
        if path in self.active:
            cycle = self.active[self.active.index(path) :] + [path]
            chain = " -> ".join(item.name for item in cycle)
            raise SemanticError(
                "SEM004",
                f"circular import detected: {chain}",
                declaration.line,
                declaration.column,
            )
        if path in self.modules:
            module = self.modules[path]
            if module.alias != alias:
                raise SemanticError(
                    "SEM004",
                    f"module path {str(path)!r} is already imported as "
                    f"{module.alias!r}",
                    declaration.line,
                    declaration.column,
                )
            return module
        try:
            source = path.read_text(encoding="utf-8")
        except OSError as error:
            raise SemanticError(
                "SEM004",
                f"cannot read imported module {str(path)!r}: {error}",
                declaration.line,
                declaration.column,
            ) from error
        program = Parser(Lexer(source).scan_tokens()).parse()
        module = _Module(path, alias, program, len(self.modules))
        self.modules[path] = module
        self.active.append(path)
        try:
            module.dependencies = self._load_dependencies(program, path.parent)
        finally:
            self.active.pop()
        for item in program.declarations:
            if isinstance(item, (ast.FunctionDecl, ast.ClassDecl, ast.VarDecl)):
                if item.name in module.symbols:
                    previous_kind = module.symbol_kinds[item.name]
                    if not (
                        isinstance(previous_kind, ast.VarDecl)
                        and isinstance(item, ast.VarDecl)
                    ):
                        raise SemanticError(
                            "SEM007",
                            f"duplicate top-level name {item.name!r} "
                            f"in module {alias!r}",
                            item.line,
                            item.column,
                        )
                else:
                    module.symbols[item.name] = (
                        f"__lumina_module_{module.index}_{item.name}"
                    )
                    module.symbol_kinds[item.name] = item
        self.order.append(module)
        return module

    def _rewrite_module(self, module: _Module) -> list[ast.TopLevel]:
        rewritten: list[ast.TopLevel] = []
        for declaration in module.program.declarations:
            if isinstance(declaration, ast.ImportDecl):
                continue
            if isinstance(declaration, ast.FunctionDecl):
                rewritten.append(
                    self._rewrite_function(
                        declaration,
                        module.symbols[declaration.name],
                        module,
                    )
                )
            elif isinstance(declaration, ast.VarDecl):
                rewritten.append(
                    replace(
                        declaration,
                        name=module.symbols[declaration.name],
                        type_ref=self._rewrite_type(
                            declaration.type_ref, module, module.dependencies
                        ),
                        initializer=self._rewrite_node(
                            declaration.initializer, module.symbols,
                            module.dependencies,
                        ),
                    )
                )
            elif isinstance(declaration, ast.ClassDecl):
                rewritten.append(self._rewrite_class(declaration, module))
            elif isinstance(declaration, ast.DeleteStmt):
                rewritten.append(
                    replace(
                        declaration,
                        name=module.symbols.get(
                            declaration.name, declaration.name
                        ),
                    )
                )
            else:
                rewritten.append(
                    self._rewrite_node(
                        declaration, module.symbols, module.dependencies
                    )
                )
        return rewritten

    def _rewrite_function(
        self,
        function: ast.FunctionDecl,
        name: str,
        module: _Module,
        extraShadowed: set[str] | None = None,
    ) -> ast.FunctionDecl:
        shadowed = {parameter.name for parameter in function.parameters}
        if extraShadowed:
            shadowed.update(extraShadowed)
        return replace(
            function,
            name=name,
            parameters=[
                replace(
                    parameter,
                    type_ref=self._rewrite_type(
                        parameter.type_ref, module, module.dependencies
                    ),
                )
                for parameter in function.parameters
            ],
            return_type=self._rewrite_type(
                function.return_type, module, module.dependencies
            ),
            body=replace(
                function.body,
                statements=self._rewrite_sequence(
                    function.body.statements,
                    module.symbols,
                    module.dependencies,
                    shadowed,
                ),
            ),
        )

    def _classMemberNames(
        self, declaration: ast.ClassDecl, module: _Module
    ) -> set[str]:
        names: set[str] = set()
        current: tuple[ast.ClassDecl, _Module] | None = (declaration, module)
        visited: set[tuple[Path, str]] = set()
        while current is not None:
            cls, owner = current
            key = (owner.path, cls.name)
            if key in visited:
                break
            visited.add(key)
            names.update(field.name for field in cls.fields)
            names.update(method.function.name for method in cls.methods)
            current = self._findSuperclass(cls, owner)
        return names

    def _findSuperclass(
        self, cls: ast.ClassDecl, owner: _Module
    ) -> tuple[ast.ClassDecl, _Module] | None:
        if cls.superclass is None:
            return None
        targetModule = owner
        targetName = cls.superclass
        if "." in targetName:
            alias, member = targetName.split(".", 1)
            imported = owner.dependencies.get(alias)
            if imported is None:
                return None
            targetModule = imported
            targetName = member
        symbol = targetModule.symbol_kinds.get(targetName)
        if isinstance(symbol, ast.ClassDecl):
            return symbol, targetModule
        return None

    def _rewrite_class(
        self, declaration: ast.ClassDecl, module: _Module
    ) -> ast.ClassDecl:
        class_name = module.symbols[declaration.name]
        memberNames = self._classMemberNames(declaration, module)
        fields = [
            replace(
                item,
                type_ref=self._rewrite_type(
                    item.type_ref, module, module.dependencies
                ),
            )
            for item in declaration.fields
        ]
        methods = [
            replace(
                item,
                function=self._rewrite_function(
                    item.function, item.function.name, module, memberNames
                ),
            )
            for item in declaration.methods
        ]
        constructor = declaration.constructor
        if constructor is not None:
            shadowed = {
                parameter.name for parameter in constructor.parameters
            } | memberNames
            constructor = replace(
                constructor,
                name=class_name,
                parameters=[
                    replace(
                        parameter,
                        type_ref=self._rewrite_type(
                            parameter.type_ref, module, module.dependencies
                        ),
                    )
                    for parameter in constructor.parameters
                ],
                body=replace(
                    constructor.body,
                    statements=self._rewrite_sequence(
                        constructor.body.statements,
                        module.symbols,
                        module.dependencies,
                        shadowed,
                    ),
                ),
            )
        return replace(
            declaration,
            name=class_name,
            superclass=(
                self._resolve_type_name(declaration.superclass, module, module.dependencies)
                if declaration.superclass is not None
                else None
            ),
            fields=fields,
            methods=methods,
            constructor=constructor,
        )

    def _rewrite_type(
        self,
        type_ref: ast.TypeRef,
        module: _Module,
        dependencies: dict[str, _Module],
    ) -> ast.TypeRef:
        base_name = type_ref.name
        suffix = ""
        while base_name.endswith("[]"):
            base_name = base_name[:-2]
            suffix += "[]"
        resolved = self._resolve_type_name(base_name, module, dependencies)
        return replace(type_ref, name=resolved + suffix)

    def _resolve_type_name(
        self,
        name: str,
        module: _Module,
        dependencies: dict[str, _Module],
    ) -> str:
        if "." in name:
            alias, member = name.split(".", 1)
            imported = dependencies.get(alias)
            if imported is not None:
                return imported.symbols.get(member, f"{alias}.{member}")
        return module.symbols.get(name, name)

    def _rewrite_node(
        self,
        node: object,
        symbols: dict[str, str],
        dependencies: dict[str, _Module],
        shadowed: set[str] | None = None,
    ) -> object:
        if node is None:
            return None
        shadowed = shadowed if shadowed is not None else set()
        if isinstance(node, ast.FunctionDecl):
            function_shadowed = shadowed.copy()
            function_shadowed.update(
                parameter.name for parameter in node.parameters
            )
            return replace(
                node,
                parameters=[
                    replace(
                        parameter,
                        type_ref=self._rewrite_type(
                            parameter.type_ref,
                            self._active_module(symbols),
                            dependencies,
                        ),
                    )
                    for parameter in node.parameters
                ],
                return_type=self._rewrite_type(
                    node.return_type, self._active_module(symbols), dependencies
                ),
                body=replace(
                    node.body,
                    statements=self._rewrite_sequence(
                        node.body.statements,
                        symbols,
                        dependencies,
                        function_shadowed,
                    ),
                ),
            )
        if isinstance(node, ast.ConstructorDecl):
            constructor_shadowed = shadowed.copy()
            constructor_shadowed.update(
                parameter.name for parameter in node.parameters
            )
            return replace(
                node,
                parameters=[
                    replace(
                        parameter,
                        type_ref=self._rewrite_type(
                            parameter.type_ref,
                            self._active_module(symbols),
                            dependencies,
                        ),
                    )
                    for parameter in node.parameters
                ],
                body=replace(
                    node.body,
                    statements=self._rewrite_sequence(
                        node.body.statements,
                        symbols,
                        dependencies,
                        constructor_shadowed,
                    ),
                ),
            )
        if isinstance(node, ast.ClassDecl):
            return replace(
                node,
                superclass=(
                    self._resolve_type_name(
                        node.superclass, self._active_module(symbols), dependencies
                    )
                    if node.superclass is not None
                    else None
                ),
                fields=[
                    replace(
                        item,
                        type_ref=self._rewrite_type(
                            item.type_ref,
                            self._active_module(symbols),
                            dependencies,
                        ),
                    )
                    for item in node.fields
                ],
                methods=[
                    replace(
                        item,
                        function=self._rewrite_node(
                            item.function, symbols, dependencies
                        ),
                    )
                    for item in node.methods
                ],
                constructor=self._rewrite_node(
                    node.constructor, symbols, dependencies
                ),
            )
        if isinstance(node, ast.VarDecl):
            rewritten = replace(
                node,
                type_ref=self._rewrite_type(
                    node.type_ref, self._active_module(symbols), dependencies
                ),
                initializer=self._rewrite_node(
                    node.initializer, symbols, dependencies, shadowed
                ),
            )
            shadowed.add(node.name)
            return rewritten
        if isinstance(node, ast.VarDeclGroup):
            return replace(
                node,
                declarations=[
                    self._rewrite_node(item, symbols, dependencies, shadowed)
                    for item in node.declarations
                ],
            )
        if isinstance(node, ast.DeleteStmt):
            return replace(
                node,
                name=(
                    node.name
                    if node.name in shadowed
                    else symbols.get(node.name, node.name)
                ),
            )
        if isinstance(node, ast.BlockStmt):
            return replace(
                node,
                statements=self._rewrite_sequence(
                    node.statements, symbols, dependencies, shadowed.copy()
                ),
            )
        if isinstance(node, ast.IfStmt):
            return replace(
                node,
                condition=self._rewrite_node(
                    node.condition, symbols, dependencies, shadowed
                ),
                then_branch=self._rewrite_node(
                    node.then_branch, symbols, dependencies, shadowed.copy()
                ),
                else_branch=self._rewrite_node(
                    node.else_branch, symbols, dependencies, shadowed.copy()
                ),
            )
        if isinstance(node, ast.WhileStmt):
            return replace(
                node,
                condition=self._rewrite_node(
                    node.condition, symbols, dependencies, shadowed
                ),
                body=self._rewrite_node(
                    node.body, symbols, dependencies, shadowed.copy()
                ),
            )
        if isinstance(node, ast.ForStmt):
            loop_shadowed = shadowed.copy()
            return replace(
                node,
                initializer=self._rewrite_node(
                    node.initializer, symbols, dependencies, loop_shadowed
                ),
                condition=self._rewrite_node(
                    node.condition, symbols, dependencies, loop_shadowed
                ),
                increment=self._rewrite_node(
                    node.increment, symbols, dependencies, loop_shadowed
                ),
                body=self._rewrite_node(
                    node.body, symbols, dependencies, loop_shadowed.copy()
                ),
            )
        if isinstance(node, ast.TryStmt):
            catchShadowed = shadowed.copy()
            catchShadowed.add(node.error_name)
            return replace(
                node,
                try_block=self._rewrite_node(
                    node.try_block, symbols, dependencies, shadowed.copy()
                ),
                error_type=self._rewrite_type(
                    node.error_type, self._active_module(symbols), dependencies
                ),
                catch_block=self._rewrite_node(
                    node.catch_block, symbols, dependencies, catchShadowed
                ),
            )
        if isinstance(node, ast.SwitchCase):
            return replace(
                node,
                value=self._rewrite_node(
                    node.value, symbols, dependencies, shadowed
                ),
                statements=self._rewrite_sequence(
                    node.statements, symbols, dependencies, shadowed.copy()
                ),
            )
        if isinstance(node, ast.NameExpr):
            return replace(
                node,
                name=(
                    symbols.get(node.name, node.name)
                    if node.name not in shadowed
                    else node.name
                ),
            )
        if isinstance(node, ast.MemberExpr):
            if (
                isinstance(node.object, ast.NameExpr)
                and node.object.name not in shadowed
            ):
                module = dependencies.get(node.object.name)
                if module is not None and node.name in module.symbols:
                    return ast.NameExpr(
                        module.symbols[node.name],
                        line=node.line,
                        column=node.column,
                    )
            return replace(
                node,
                object=self._rewrite_node(
                    node.object, symbols, dependencies, shadowed
                ),
            )
        if isinstance(node, ast.NewExpr):
            return replace(
                node,
                class_name=self._resolve_type_name(
                    node.class_name, self._active_module(symbols), dependencies
                ),
                arguments=[
                    self._rewrite_node(item, symbols, dependencies, shadowed)
                    for item in node.arguments
                ],
            )
        if isinstance(node, ast.NewArrayExpr):
            return replace(
                node,
                element_type=self._resolve_type_name(
                    node.element_type, self._active_module(symbols), dependencies
                ),
                dimensions=[
                    self._rewrite_node(item, symbols, dependencies, shadowed)
                    for item in node.dimensions
                ],
            )
        if isinstance(node, list):
            return self._rewrite_sequence(node, symbols, dependencies, shadowed)
        if not is_dataclass(node):
            return node
        updates: dict[str, object] = {}
        for item in fields(node):
            if item.name in {"line", "column", "end_line", "end_column"}:
                continue
            value = getattr(node, item.name)
            if isinstance(value, ast.TypeRef):
                updates[item.name] = self._rewrite_type(
                    value, self._active_module(symbols), dependencies
                )
            elif is_dataclass(value) or isinstance(value, list):
                updates[item.name] = self._rewrite_node(
                    value, symbols, dependencies, shadowed
                )
        return replace(node, **updates) if updates else node

    def _active_module(self, symbols: dict[str, str]) -> _Module:
        for module in self.modules.values():
            if module.symbols is symbols:
                return module
        return _Module(self.entry_path, "", ast.Program([]), -1)

    def _rewrite_sequence(
        self,
        nodes: list[object],
        symbols: dict[str, str],
        dependencies: dict[str, _Module],
        shadowed: set[str],
    ) -> list[object]:
        rewritten: list[object] = []
        for node in nodes:
            rewritten.append(
                self._rewrite_node(node, symbols, dependencies, shadowed)
            )
        return rewritten

    def _add_builtin(self, declaration: ast.ImportDecl) -> None:
        if declaration.module_name not in self.builtin_names:
            self.builtin_names.add(declaration.module_name)
            self.builtin_imports.append(declaration)


def load_imports(program: ast.Program, source_path: Path) -> ast.Program:
    return _ModuleLoader(source_path).load(program)
