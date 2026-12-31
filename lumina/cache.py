from __future__ import annotations

import hashlib
import math
import os
import struct
import tempfile
import zlib
from pathlib import Path

from lumina.ast import ImportDecl
from lumina.bytecode import BytecodeProgram, CodeChunk, ExceptionHandler, Instruction, Op
from lumina.lexer import Lexer
from lumina.parser import Parser

_CACHE_MAGIC = b"LUMC"
_CACHE_VERSION = 4
_HEADER_STRUCT = struct.Struct(">4sII")
_FLOAT_STRUCT = struct.Struct(">d")
_DIGEST_SIZE = 32
_BUILTIN_MODULES = {
    "String",
    "array",
    "collections",
    "convert",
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
}
_OPCODES: tuple[Op, ...] = tuple(Op)
_OPCODE_IDS: dict[Op, int] = {op: index for index, op in enumerate(_OPCODES)}

_VAL_NONE = 0
_VAL_FALSE = 1
_VAL_TRUE = 2
_VAL_INT = 3
_VAL_FLOAT = 4
_VAL_STR = 5
_VAL_TUPLE = 6

_OP_NONE = 0
_OP_INT = 1
_OP_STR = 2
_OP_TUPLE = 3

_LOC_LINE = 0x01
_LOC_COLUMN = 0x02
_LOC_END_LINE = 0x04
_LOC_END_COLUMN = 0x08


class _BinaryWriter:
    def __init__(self) -> None:
        self._buffer = bytearray()

    def toBytes(self) -> bytes:
        return bytes(self._buffer)

    def writeByte(self, value: int) -> None:
        self._buffer.append(value & 0xFF)

    def writeRaw(self, data: bytes) -> None:
        self._buffer.extend(data)

    def writeVarUint(self, value: int) -> None:
        if type(value) is not int or value < 0:
            raise ValueError("expected non-negative integer")
        while value >= 0x80:
            self._buffer.append((value & 0x7F) | 0x80)
            value >>= 7
        self._buffer.append(value)

    def writeZigZag(self, value: int) -> None:
        if type(value) is not int:
            raise ValueError("expected integer")
        encoded = (value << 1) if value >= 0 else ((-value << 1) - 1)
        self.writeVarUint(encoded)

    def writeString(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError("expected string")
        raw = value.encode("utf-8")
        self.writeVarUint(len(raw))
        self._buffer.extend(raw)

    def writeValue(self, value: object) -> None:
        if value is None:
            self.writeByte(_VAL_NONE)
            return
        if type(value) is bool:
            self.writeByte(_VAL_TRUE if value else _VAL_FALSE)
            return
        if type(value) is int:
            self.writeByte(_VAL_INT)
            self.writeZigZag(value)
            return
        if type(value) is float:
            if not math.isfinite(value):
                raise ValueError("non-finite bytecode constant")
            self.writeByte(_VAL_FLOAT)
            self._buffer.extend(_FLOAT_STRUCT.pack(value))
            return
        if isinstance(value, str):
            self.writeByte(_VAL_STR)
            self.writeString(value)
            return
        if isinstance(value, tuple):
            self.writeByte(_VAL_TUPLE)
            self.writeVarUint(len(value))
            for item in value:
                self.writeValue(item)
            return
        raise TypeError("unsupported bytecode value")

    def writeOperand(self, value: object) -> int:
        if value is None:
            return _OP_NONE
        if type(value) is int:
            return _OP_INT
        if isinstance(value, str):
            return _OP_STR
        if isinstance(value, tuple):
            return _OP_TUPLE
        raise TypeError("unsupported instruction operand")

    def writeInstruction(self, instruction: Instruction) -> None:
        opId = _OPCODE_IDS.get(instruction.op)
        if opId is None:
            raise ValueError("unknown opcode")
        operandTag = self.writeOperand(instruction.operand)
        locFlags = 0
        if instruction.line is not None:
            locFlags |= _LOC_LINE
        if instruction.column is not None:
            locFlags |= _LOC_COLUMN
        if instruction.end_line is not None:
            locFlags |= _LOC_END_LINE
        if instruction.end_column is not None:
            locFlags |= _LOC_END_COLUMN
        self.writeVarUint(opId)
        self.writeByte((operandTag << 4) | locFlags)
        if operandTag == _OP_INT and type(instruction.operand) is int:
            self.writeZigZag(instruction.operand)
        elif operandTag == _OP_STR and isinstance(instruction.operand, str):
            self.writeString(instruction.operand)
        elif operandTag == _OP_TUPLE and isinstance(instruction.operand, tuple):
            self.writeVarUint(len(instruction.operand))
            for item in instruction.operand:
                self.writeValue(item)
        if instruction.line is not None:
            self.writeZigZag(instruction.line)
        if instruction.column is not None:
            self.writeZigZag(instruction.column)
        if instruction.end_line is not None:
            self.writeZigZag(instruction.end_line)
        if instruction.end_column is not None:
            self.writeZigZag(instruction.end_column)

    def writeChunk(self, chunk: CodeChunk) -> None:
        self.writeString(chunk.name)
        self.writeVarUint(chunk.parameter_count)
        self.writeVarUint(chunk.local_count)
        self.writeVarUint(len(chunk.instructions))
        for instruction in chunk.instructions:
            self.writeInstruction(instruction)
        self.writeVarUint(len(chunk.handlers))
        for handler in chunk.handlers:
            self.writeVarUint(handler.start)
            self.writeVarUint(handler.end)
            self.writeVarUint(handler.target)
            self.writeVarUint(handler.error_slot)

    def writeStringMap(self, mapping: dict[str, str]) -> None:
        self.writeVarUint(len(mapping))
        for key in sorted(mapping):
            self.writeString(key)
            self.writeString(mapping[key])

    def writeNestedStringMap(self, mapping: dict[str, dict[str, str]]) -> None:
        self.writeVarUint(len(mapping))
        for key in sorted(mapping):
            self.writeString(key)
            self.writeStringMap(mapping[key])

    def writeOptionalStringMap(self, mapping: dict[str, str | None]) -> None:
        self.writeVarUint(len(mapping))
        for key in sorted(mapping):
            self.writeString(key)
            parent = mapping[key]
            if parent is None:
                self.writeByte(0)
            else:
                self.writeByte(1)
                self.writeString(parent)


class _BinaryReader:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self.offset = 0

    def remaining(self) -> int:
        return len(self._data) - self.offset

    def readByte(self) -> int:
        if self.offset >= len(self._data):
            raise ValueError("unexpected end of binary cache")
        value = self._data[self.offset]
        self.offset += 1
        return value

    def readRaw(self, length: int) -> bytes:
        if length < 0 or length > self.remaining():
            raise ValueError("truncated binary cache")
        end = self.offset + length
        raw = self._data[self.offset : end]
        self.offset = end
        return raw

    def readVarUint(self) -> int:
        result = 0
        shift = 0
        while True:
            byte = self.readByte()
            result |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                return result
            shift += 7

    def readZigZag(self) -> int:
        encoded = self.readVarUint()
        return (encoded >> 1) ^ -(encoded & 1)

    def readString(self) -> str:
        length = self.readVarUint()
        return self.readRaw(length).decode("utf-8")

    def readValue(self) -> object:
        tag = self.readByte()
        if tag == _VAL_NONE:
            return None
        if tag == _VAL_FALSE:
            return False
        if tag == _VAL_TRUE:
            return True
        if tag == _VAL_INT:
            return self.readZigZag()
        if tag == _VAL_FLOAT:
            value = _FLOAT_STRUCT.unpack(self.readRaw(_FLOAT_STRUCT.size))[0]
            if not math.isfinite(value):
                raise ValueError("non-finite bytecode constant")
            return value
        if tag == _VAL_STR:
            return self.readString()
        if tag == _VAL_TUPLE:
            count = self.readVarUint()
            if count > self.remaining():
                raise ValueError("invalid tuple length")
            return tuple(self.readValue() for _ in range(count))
        raise ValueError("invalid bytecode value tag")

    def readInstruction(self) -> Instruction:
        opId = self.readVarUint()
        if opId >= len(_OPCODES):
            raise ValueError("unknown opcode")
        meta = self.readByte()
        operandTag = meta >> 4
        locFlags = meta & 0x0F
        operand: int | str | tuple[object, ...] | None
        if operandTag == _OP_NONE:
            operand = None
        elif operandTag == _OP_INT:
            operand = self.readZigZag()
        elif operandTag == _OP_STR:
            operand = self.readString()
        elif operandTag == _OP_TUPLE:
            count = self.readVarUint()
            if count > self.remaining():
                raise ValueError("invalid operand tuple length")
            operand = tuple(self.readValue() for _ in range(count))
        else:
            raise ValueError("invalid operand tag")
        line = self.readZigZag() if locFlags & _LOC_LINE else None
        column = self.readZigZag() if locFlags & _LOC_COLUMN else None
        endLine = self.readZigZag() if locFlags & _LOC_END_LINE else None
        endColumn = self.readZigZag() if locFlags & _LOC_END_COLUMN else None
        return Instruction(_OPCODES[opId], operand, line, column, endLine, endColumn)

    def readChunk(self) -> CodeChunk:
        name = self.readString()
        parameterCount = self.readVarUint()
        localCount = self.readVarUint()
        instructionCount = self.readVarUint()
        if instructionCount > self.remaining():
            raise ValueError("invalid instruction count")
        instructions = [self.readInstruction() for _ in range(instructionCount)]
        handlerCount = self.readVarUint()
        if handlerCount > self.remaining():
            raise ValueError("invalid handler count")
        handlers: list[ExceptionHandler] = []
        for _ in range(handlerCount):
            start = self.readVarUint()
            end = self.readVarUint()
            target = self.readVarUint()
            errorSlot = self.readVarUint()
            if start > end or end > instructionCount or target > instructionCount:
                raise ValueError("invalid exception handler range")
            if errorSlot >= localCount:
                raise ValueError("invalid exception handler slot")
            handlers.append(ExceptionHandler(start, end, target, errorSlot))
        return CodeChunk(name, instructions, parameterCount, localCount, handlers)

    def readStringMap(self) -> dict[str, str]:
        count = self.readVarUint()
        if count > self.remaining():
            raise ValueError("invalid mapping length")
        result: dict[str, str] = {}
        for _ in range(count):
            key = self.readString()
            result[key] = self.readString()
        return result

    def readNestedStringMap(self) -> dict[str, dict[str, str]]:
        count = self.readVarUint()
        if count > self.remaining():
            raise ValueError("invalid nested mapping length")
        result: dict[str, dict[str, str]] = {}
        for _ in range(count):
            key = self.readString()
            result[key] = self.readStringMap()
        return result

    def readOptionalStringMap(self) -> dict[str, str | None]:
        count = self.readVarUint()
        if count > self.remaining():
            raise ValueError("invalid optional mapping length")
        result: dict[str, str | None] = {}
        for _ in range(count):
            key = self.readString()
            flag = self.readByte()
            if flag == 0:
                result[key] = None
            elif flag == 1:
                result[key] = self.readString()
            else:
                raise ValueError("invalid optional string flag")
        return result


def cache_path(source_path: Path) -> Path:
    return source_path.with_suffix(".lumc")


def load_cached_program(source_path: Path) -> BytecodeProgram | None:
    artifactPath = cache_path(source_path)
    try:
        raw = artifactPath.read_bytes()
        if len(raw) < _HEADER_STRUCT.size:
            return None
        magic, version, storedChecksum = _HEADER_STRUCT.unpack_from(raw, 0)
        if magic != _CACHE_MAGIC or version != _CACHE_VERSION:
            return None
        payload = raw[_HEADER_STRUCT.size :]
        if (zlib.crc32(payload) & 0xFFFFFFFF) != storedChecksum:
            return None
        reader = _BinaryReader(payload)
        if reader.readString() != str(source_path.resolve()):
            return None
        if not _digestsAreCurrent(reader):
            return None
        program = _decodeProgram(reader)
        if reader.remaining() != 0:
            return None
        return program
    except (OSError, struct.error, TypeError, ValueError, KeyError, IndexError):
        return None


def write_cached_program(source_path: Path, program: BytecodeProgram) -> None:
    payload = _encodeCachePayload(source_path, program)
    checksum = zlib.crc32(payload) & 0xFFFFFFFF
    header = _HEADER_STRUCT.pack(_CACHE_MAGIC, _CACHE_VERSION, checksum)
    artifactPath = cache_path(source_path)
    descriptor, temporaryName = tempfile.mkstemp(
        prefix=f".{artifactPath.name}.", suffix=".tmp", dir=artifactPath.parent
    )
    temporaryPath = Path(temporaryName)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(header)
            stream.write(payload)
        temporaryPath.replace(artifactPath)
    finally:
        temporaryPath.unlink(missing_ok=True)


def source_metadata(source_path: Path) -> list[dict[str, str]]:
    return [
        {"path": path, "sha256": digest.hex()}
        for path, digest in _sourceDigests(source_path)
    ]


def _encodeCachePayload(sourcePath: Path, program: BytecodeProgram) -> bytes:
    writer = _BinaryWriter()
    writer.writeString(str(sourcePath.resolve()))
    digests = _sourceDigests(sourcePath)
    writer.writeVarUint(len(digests))
    for path, digest in digests:
        writer.writeString(path)
        writer.writeRaw(digest)
    writer.writeVarUint(len(program.constants))
    for value in program.constants:
        writer.writeValue(value)
    writer.writeVarUint(len(program.global_names))
    for name in program.global_names:
        writer.writeString(name)
    writer.writeChunk(program.initializer)
    writer.writeVarUint(len(program.functions))
    for name in sorted(program.functions):
        writer.writeString(name)
        writer.writeChunk(program.functions[name])
    writer.writeNestedStringMap(program.class_fields)
    writer.writeOptionalStringMap(program.class_parents)
    writer.writeNestedStringMap(program.class_methods)
    writer.writeStringMap(program.class_constructors)
    return writer.toBytes()


def _decodeProgram(reader: _BinaryReader) -> BytecodeProgram:
    constantCount = reader.readVarUint()
    if constantCount > reader.remaining():
        raise ValueError("invalid constant count")
    constants = [reader.readValue() for _ in range(constantCount)]
    globalCount = reader.readVarUint()
    if globalCount > reader.remaining():
        raise ValueError("invalid global count")
    globalNames = [reader.readString() for _ in range(globalCount)]
    initializer = reader.readChunk()
    functionCount = reader.readVarUint()
    if functionCount > reader.remaining():
        raise ValueError("invalid function count")
    functions: dict[str, CodeChunk] = {}
    for _ in range(functionCount):
        name = reader.readString()
        functions[name] = reader.readChunk()
    classFields = reader.readNestedStringMap()
    classParents = reader.readOptionalStringMap()
    classMethods = reader.readNestedStringMap()
    classConstructors = reader.readStringMap()
    return BytecodeProgram(
        constants,
        globalNames,
        functions,
        initializer,
        classFields,
        classParents,
        classMethods,
        classConstructors,
    )


def _sourceDigests(sourcePath: Path) -> list[tuple[str, bytes]]:
    paths: list[Path] = []
    _collectSourcePaths(sourcePath.resolve(), set(), paths)
    return [
        (str(path), _sourceDigest(path))
        for path in sorted(paths, key=str)
    ]


def _collectSourcePaths(
    sourcePath: Path, seen: set[Path], paths: list[Path]
) -> None:
    if sourcePath in seen:
        return
    seen.add(sourcePath)
    paths.append(sourcePath)
    source = sourcePath.read_text(encoding="utf-8")
    program = Parser(Lexer(source).scan_tokens()).parse()
    for declaration in program.declarations:
        if not isinstance(declaration, ImportDecl):
            continue
        if declaration.module_path is None and declaration.module_name in _BUILTIN_MODULES:
            continue
        relativePath = declaration.module_path or f"{declaration.module_name}.lum"
        _collectSourcePaths((sourcePath.parent / relativePath).resolve(), seen, paths)


def _sourceDigest(path: Path) -> bytes:
    return hashlib.sha256(path.read_bytes()).digest()


def _digestsAreCurrent(reader: _BinaryReader) -> bool:
    sourceCount = reader.readVarUint()
    if sourceCount == 0 or sourceCount > reader.remaining():
        return False
    for _ in range(sourceCount):
        path = reader.readString()
        expectedDigest = reader.readRaw(_DIGEST_SIZE)
        try:
            if _sourceDigest(Path(path)) != expectedDigest:
                return False
        except OSError:
            return False
    return True
