from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from lumina.ast import ImportDecl
from lumina.bytecode import BytecodeProgram, CodeChunk, Instruction, Op
from lumina.lexer import Lexer
from lumina.parser import Parser

_CACHE_FORMAT = "lumina-bytecode"
_CACHE_VERSION = 2
_BUILTIN_MODULES = {"String", "array", "collections", "convert", "io", "math"}


def cache_path(source_path: Path) -> Path:
    return source_path.with_suffix(".lumc")


def load_cached_program(source_path: Path) -> BytecodeProgram | None:
    artifact_path = cache_path(source_path)
    try:
        document = json.loads(artifact_path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            return None
        if document.get("format") != _CACHE_FORMAT:
            return None
        if document.get("version") != _CACHE_VERSION:
            return None
        if document.get("entry") != str(source_path.resolve()):
            return None
        sources = document.get("sources")
        if not _sources_are_current(sources):
            return None
        return _program_from_data(document.get("program"))
    except (OSError, TypeError, ValueError, KeyError):
        return None


def write_cached_program(source_path: Path, program: BytecodeProgram) -> None:
    document = {
        "format": _CACHE_FORMAT,
        "version": _CACHE_VERSION,
        "entry": str(source_path.resolve()),
        "sources": source_metadata(source_path),
        "program": _program_to_data(program),
    }
    artifact_path = cache_path(source_path)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{artifact_path.name}.", suffix=".tmp", dir=artifact_path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(document, stream, ensure_ascii=False, separators=(",", ":"))
        temporary_path.replace(artifact_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def source_metadata(source_path: Path) -> list[dict[str, str]]:
    paths: list[Path] = []
    _collect_source_paths(source_path.resolve(), set(), paths)
    return [
        {"path": str(path), "sha256": _source_hash(path)}
        for path in sorted(paths, key=str)
    ]


def _collect_source_paths(
    source_path: Path, seen: set[Path], paths: list[Path]
) -> None:
    if source_path in seen:
        return
    seen.add(source_path)
    paths.append(source_path)
    source = source_path.read_text(encoding="utf-8")
    program = Parser(Lexer(source).scan_tokens()).parse()
    for declaration in program.declarations:
        if not isinstance(declaration, ImportDecl):
            continue
        if declaration.module_name in _BUILTIN_MODULES:
            continue
        relative_path = declaration.module_path or f"{declaration.module_name}.lum"
        _collect_source_paths((source_path.parent / relative_path).resolve(), seen, paths)


def _source_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sources_are_current(sources: object) -> bool:
    if not isinstance(sources, list) or not sources:
        return False
    for source in sources:
        if not isinstance(source, dict):
            return False
        path = source.get("path")
        expected_hash = source.get("sha256")
        if not isinstance(path, str) or not isinstance(expected_hash, str):
            return False
        try:
            if _source_hash(Path(path)) != expected_hash:
                return False
        except OSError:
            return False
    return True


def _program_to_data(program: BytecodeProgram) -> dict[str, object]:
    return {
        "constants": [_value_to_data(value) for value in program.constants],
        "globalNames": program.global_names,
        "functions": {
            name: _chunk_to_data(chunk) for name, chunk in program.functions.items()
        },
        "initializer": _chunk_to_data(program.initializer),
        "classFields": program.class_fields,
        "classParents": program.class_parents,
        "classMethods": program.class_methods,
        "classConstructors": program.class_constructors,
    }


def _program_from_data(data: object) -> BytecodeProgram:
    if not isinstance(data, dict):
        raise ValueError("invalid bytecode program")
    constants = data.get("constants")
    global_names = data.get("globalNames")
    functions = data.get("functions")
    if not isinstance(constants, list) or not isinstance(global_names, list):
        raise ValueError("invalid bytecode program")
    if not isinstance(functions, dict):
        raise ValueError("invalid bytecode program")
    if not all(isinstance(name, str) for name in global_names):
        raise ValueError("invalid global names")
    return BytecodeProgram(
        [_value_from_data(value) for value in constants],
        list(global_names),
        {
            _string(name): _chunk_from_data(chunk)
            for name, chunk in functions.items()
        },
        _chunk_from_data(data.get("initializer")),
        _string_map(data.get("classFields"), nested=True),
        _optional_string_map(data.get("classParents")),
        _string_map(data.get("classMethods"), nested=True),
        _string_map(data.get("classConstructors")),
    )


def _chunk_to_data(chunk: CodeChunk) -> dict[str, object]:
    return {
        "name": chunk.name,
        "instructions": [
            {
                "op": instruction.op.name,
                "operand": _value_to_data(instruction.operand),
                "line": instruction.line,
                "column": instruction.column,
                "endLine": instruction.end_line,
                "endColumn": instruction.end_column,
            }
            for instruction in chunk.instructions
        ],
        "parameterCount": chunk.parameter_count,
        "localCount": chunk.local_count,
    }


def _chunk_from_data(data: object) -> CodeChunk:
    if not isinstance(data, dict):
        raise ValueError("invalid bytecode chunk")
    instructions = data.get("instructions")
    if not isinstance(instructions, list):
        raise ValueError("invalid bytecode instructions")
    return CodeChunk(
        _string(data.get("name")),
        [_instruction_from_data(instruction) for instruction in instructions],
        _non_negative_int(data.get("parameterCount")),
        _non_negative_int(data.get("localCount")),
    )


def _instruction_from_data(data: object) -> Instruction:
    if not isinstance(data, dict):
        raise ValueError("invalid instruction")
    try:
        op = Op[_string(data.get("op"))]
    except KeyError as error:
        raise ValueError("unknown opcode") from error
    return Instruction(
        op,
        _operand_from_data(data.get("operand")),
        _optional_int(data.get("line")),
        _optional_int(data.get("column")),
        _optional_int(data.get("endLine")),
        _optional_int(data.get("endColumn")),
    )


def _value_to_data(value: object) -> object:
    if value is None or type(value) in {bool, int, float, str}:
        if type(value) is float and not math.isfinite(value):
            raise ValueError("non-finite bytecode constant")
        return value
    if isinstance(value, tuple):
        return [_value_to_data(item) for item in value]
    raise TypeError("unsupported bytecode value")


def _value_from_data(value: object) -> object:
    if value is None or type(value) in {bool, int, float, str}:
        if type(value) is float and not math.isfinite(value):
            raise ValueError("non-finite bytecode constant")
        return value
    if isinstance(value, list):
        return tuple(_value_from_data(item) for item in value)
    raise ValueError("invalid bytecode value")


def _operand_from_data(value: object) -> int | str | tuple[object, ...] | None:
    decoded = _value_from_data(value)
    if decoded is None or type(decoded) in {int, str} or isinstance(decoded, tuple):
        return decoded
    raise ValueError("invalid instruction operand")


def _string(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("expected string")
    return value


def _non_negative_int(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected non-negative integer")
    return value


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if type(value) is not int:
        raise ValueError("expected integer")
    return value


def _string_map(data: object, nested: bool = False) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("expected mapping")
    result: dict[str, Any] = {}
    for key, value in data.items():
        name = _string(key)
        if nested:
            result[name] = _string_map(value)
        else:
            result[name] = _string(value)
    return result


def _optional_string_map(data: object) -> dict[str, str | None]:
    if not isinstance(data, dict):
        raise ValueError("expected mapping")
    result: dict[str, str | None] = {}
    for key, value in data.items():
        result[_string(key)] = None if value is None else _string(value)
    return result
