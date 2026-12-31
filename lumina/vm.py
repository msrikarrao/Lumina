from __future__ import annotations

import calendar as calendarlib
import datetime as datetimelib
import json as jsonlib
import math as mathlib
import os
import platform
import posixpath
import re as relib
import shutil
import subprocess
import sys
import time as timelib
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TextIO

from lumina.bytecode import BytecodeProgram, CodeChunk, Instruction, Op

_INT_MIN = -(2**63)
_INT_MAX = 2**63 - 1
_PROCESS_TIMEOUT_SECONDS = 30
_UNINITIALIZED = object()


class LuminaRuntimeError(Exception):
    def __init__(
        self,
        message: str,
        function_name: str,
        line: int | None,
        column: int | None,
        end_line: int | None = None,
        end_column: int | None = None,
    ) -> None:
        self.message = message
        self.function_name = function_name
        self.line = line
        self.column = column
        self.end_line = end_line if end_line is not None else line
        self.end_column = (
            end_column
            if end_column is not None
            else (column + 1 if column is not None else None)
        )
        location = f"{line}:{column}: " if line is not None and column is not None else ""
        super().__init__(f"{location}runtime error in {function_name}: {message}")


@dataclass
class _Frame:
    chunk: CodeChunk
    instruction_pointer: int
    locals: list[object]
    stack_base: int


@dataclass
class _ArrayObject:
    values: list[object]


@dataclass
class _CharArrayObject(_ArrayObject):
    pass


@dataclass
class _TensorObject:
    values: list[float]
    shape: list[int]


@dataclass
class _GuiWidgetObject:
    widget_id: int
    kind: str
    widget: object
    window: "_GuiWindowObject | None" = None
    callback: str | None = None


@dataclass
class _GuiWindowObject:
    window_id: int
    title: str
    root: object
    widgets: dict[int, _GuiWidgetObject]
    next_widget_id: int = 1


@dataclass(eq=False)
class _MapObject:
    values: dict[str, str | None]


@dataclass(eq=False)
class _Object:
    class_name: str
    fields: dict[str, object]


NativeFunction = Callable[[list[object], _Frame, Instruction], object]


class VirtualMachine:
    def __init__(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        self.stdin = stdin if stdin is not None else sys.stdin
        self.stdout = stdout if stdout is not None else sys.stdout
        self.program: BytecodeProgram | None = None
        self.globals: list[object] = []
        self.stack: list[object] = []
        self.frames: list[_Frame] = []
        self.last_result: object = None
        self.gui_windows: dict[int, "_GuiWindowObject"] = {}
        self.gui_widgets: dict[int, "_GuiWidgetObject"] = {}
        self._gui_counter = 0
        self.module_functions: dict[tuple[str, str], NativeFunction] = {
            ("math", "abs"): self._math_abs,
            ("math", "min"): self._math_min,
            ("math", "max"): self._math_max,
            ("math", "pow"): self._math_pow,
            ("math", "sqrt"): self._math_sqrt,
            ("tensor", "fromArray"): self._tensor_from_array,
            ("tensor", "ones"): self._tensor_ones,
            ("tensor", "zeros"): self._tensor_zeros,
            ("tensor", "reshape"): self._tensor_reshape,
            ("tensor", "add"): self._tensor_add,
            ("tensor", "matmul"): self._tensor_matmul,
            ("tensor", "relu"): self._tensor_relu,
            ("tensor", "sigmoid"): self._tensor_sigmoid,
            ("tensor", "tanh"): self._tensor_tanh,
            ("tensor", "sum"): self._tensor_sum,
            ("tensor", "mean"): self._tensor_mean,
            ("tensor", "shape"): self._tensor_shape,
            ("tensor", "flatten"): self._tensor_flatten,
            ("tensor", "get"): self._tensor_get,
            ("tensor", "set"): self._tensor_set,
            ("ml", "sigmoid"): self._tensor_sigmoid,
            ("ml", "relu"): self._tensor_relu,
            ("nn", "dense"): self._nn_dense,
            ("nn", "softmax"): self._nn_softmax,
            ("nn", "lossMSE"): self._nn_loss_mse,
            ("ml", "linearFit"): self._ml_linear_fit,
            ("ml", "linearPredict"): self._ml_linear_predict,
            ("env", "get"): self._env_get,
            ("env", "set"): self._env_set,
            ("env", "has"): self._env_has,
            ("env", "remove"): self._env_remove,
            ("env", "keys"): self._env_keys,
            ("sys", "platform"): self._sys_platform,
            ("sys", "pythonVersion"): self._sys_python_version,
            ("sys", "pythonExecutable"): self._sys_python_executable,
            ("sys", "arch"): self._sys_arch,
            ("sys", "hostname"): self._sys_hostname,
            ("sys", "cwd"): self._sys_cwd,
            ("sys", "chdir"): self._sys_chdir,
            ("sys", "argv"): self._sys_argv,
            ("process", "run"): self._process_run,
            ("process", "runOutput"): self._process_run_output,
            ("process", "isInstalled"): self._process_is_installed,
            ("term", "clear"): self._term_clear,
            ("term", "cursorHome"): self._term_cursor_home,
            ("term", "cursorUp"): self._term_cursor_up,
            ("term", "cursorDown"): self._term_cursor_down,
            ("term", "hideCursor"): self._term_hide_cursor,
            ("term", "showCursor"): self._term_show_cursor,
            ("term", "title"): self._term_title,
            ("console", "write"): self._console_write,
            ("console", "writeln"): self._console_writeln,
            ("console", "success"): self._console_success,
            ("console", "warning"): self._console_warning,
            ("console", "error"): self._console_error,
            ("color", "supportsColor"): self._color_supports_color,
            ("color", "red"): self._color_wrap("31"),
            ("color", "green"): self._color_wrap("32"),
            ("color", "yellow"): self._color_wrap("33"),
            ("color", "blue"): self._color_wrap("34"),
            ("color", "magenta"): self._color_wrap("35"),
            ("color", "cyan"): self._color_wrap("36"),
            ("color", "bold"): self._color_wrap("1"),
            ("color", "dim"): self._color_wrap("2"),
            ("color", "reset"): self._color_wrap("0"),
            ("random", "seed"): self._random_seed,
            ("random", "intRange"): self._random_int_range,
            ("random", "nextFloat"): self._random_next_float,
            ("random", "choice"): self._random_choice,
            ("net", "get"): self._http_get,
            ("net", "status"): self._http_status,
            ("net", "postJson"): self._http_post_json,
            ("http", "get"): self._http_get,
            ("http", "status"): self._http_status,
            ("http", "postJson"): self._http_post_json,
            ("GUI", "createWindow"): self._gui_create_window,
            ("GUI", "addLabel"): self._gui_add_label,
            ("GUI", "addButton"): self._gui_add_button,
            ("GUI", "addInput"): self._gui_add_input,
            ("GUI", "bindCallback"): self._gui_bind_callback,
            ("GUI", "invokeCallback"): self._gui_invoke_callback_op,
            ("GUI", "setLabel"): self._gui_set_label,
            ("GUI", "show"): self._gui_show,
            ("GUI", "getInput"): self._gui_get_input,
            ("GUI", "processEvents"): self._gui_process_events,
            ("GUI", "runEventLoop"): self._gui_run_event_loop,
            ("GUI", "closeWindow"): self._gui_close_window,
            ("GUI", "closeWidget"): self._gui_close_widget,
            ("io", "readFile"): self._io_read_file,
            ("io", "writeFile"): self._io_write_file,
            ("String", "len"): self._string_len,
            ("String", "substr"): self._string_substr,
            ("String", "concat"): self._string_concat,
            ("String", "toInt"): self._string_to_int,
            ("String", "toFloat"): self._string_to_float,
            ("String", "toChars"): self._string_to_chars,
            ("String", "toString"): self._string_to_string,
            ("array", "len"): self._array_len,
            ("array", "get"): self._array_get_native,
            ("array", "set"): self._array_set_native,
            ("collections", "create"): self._collections_create,
            ("collections", "mapNew"): self._collections_create,
            ("collections", "put"): self._collections_put,
            ("collections", "mapPut"): self._collections_put,
            ("collections", "get"): self._collections_get,
            ("collections", "mapGet"): self._collections_get,
            ("collections", "containsKey"): self._collections_contains_key,
            ("collections", "mapHas"): self._collections_contains_key,
            ("collections", "remove"): self._collections_remove,
            ("collections", "mapRemove"): self._collections_remove,
            ("collections", "size"): self._collections_size,
            ("collections", "mapSize"): self._collections_size,
            ("collectionsmap", "create"): self._collections_create,
            ("collectionsmap", "new"): self._collections_create,
            ("collectionsmap", "set"): self._collections_put,
            ("collectionsmap", "get"): self._collections_get,
            ("collectionsmap", "has"): self._collections_contains_key,
            ("collectionsmap", "remove"): self._collections_remove,
            ("collectionsmap", "clear"): self._collectionsmap_clear,
            ("collectionsmap", "size"): self._collections_size,
            ("collectionsmap", "keys"): self._collectionsmap_keys,
            ("collectionsmap", "values"): self._collectionsmap_values,
            ("collectionsmap", "isEmpty"): self._collectionsmap_is_empty,
            ("convert", "parseInt"): self._convert_parse_int,
            ("convert", "parseFloat"): self._convert_parse_float,
            ("convert", "parseBool"): self._convert_parse_bool,
            ("convert", "format"): self._convert_format,
            ("convertparse", "toInt"): self._convert_parse_int,
            ("convertparse", "toFloat"): self._convert_parse_float,
            ("convertparse", "toBool"): self._convert_parse_bool,
            ("convertparse", "toChar"): self._convertparse_to_char,
            ("convertparse", "toString"): self._convert_format,
            ("convertparse", "isInt"): self._convertparse_is_int,
            ("convertparse", "isFloat"): self._convertparse_is_float,
            ("convertparse", "isBool"): self._convertparse_is_bool,
            ("path", "join"): self._pathJoin,
            ("path", "normalize"): self._pathNormalize,
            ("path", "base"): self._pathBase,
            ("path", "dir"): self._pathDir,
            ("path", "ext"): self._pathExt,
            ("path", "hasExt"): self._pathHasExt,
            ("fs", "exists"): self._fsExists,
            ("fs", "isFile"): self._fsIsFile,
            ("fs", "isDir"): self._fsIsDir,
            ("fs", "readText"): self._fsReadText,
            ("fs", "writeText"): self._fsWriteText,
            ("fs", "listDir"): self._fsListDir,
            ("fs", "mkdir"): self._fsMkdir,
            ("fs", "remove"): self._fsRemove,
            ("json", "stringify"): self._jsonStringify,
            ("json", "isValid"): self._jsonIsValid,
            ("json", "parseString"): self._jsonParseString,
            ("json", "parseInt"): self._jsonParseInt,
            ("json", "parseFloat"): self._jsonParseFloat,
            ("json", "parseBool"): self._jsonParseBool,
            ("json", "parseStringArray"): self._jsonParseStringArray,
            ("json", "parseIntArray"): self._jsonParseIntArray,
            ("json", "parseMap"): self._jsonParseMap,
            ("regex", "test"): self._regexTest,
            ("regex", "match"): self._regexMatch,
            ("regex", "find"): self._regexFind,
            ("regex", "findAll"): self._regexFindAll,
            ("regex", "replace"): self._regexReplace,
            ("regex", "split"): self._regexSplit,
            ("regex", "trim"): self._textTrim,
            ("regex", "trimStart"): self._textTrimStart,
            ("regex", "trimEnd"): self._textTrimEnd,
            ("regex", "upper"): self._textUpper,
            ("regex", "lower"): self._textLower,
            ("regex", "startsWith"): self._textStartsWith,
            ("regex", "endsWith"): self._textEndsWith,
            ("regex", "contains"): self._textContains,
            ("regex", "literalReplace"): self._textReplace,
            ("regex", "literalSplit"): self._textSplit,
            ("regex", "join"): self._textJoin,
            ("regex", "repeat"): self._textRepeat,
            ("text", "trim"): self._textTrim,
            ("text", "trimStart"): self._textTrimStart,
            ("text", "trimEnd"): self._textTrimEnd,
            ("text", "upper"): self._textUpper,
            ("text", "lower"): self._textLower,
            ("text", "startsWith"): self._textStartsWith,
            ("text", "endsWith"): self._textEndsWith,
            ("text", "contains"): self._textContains,
            ("text", "replace"): self._textReplace,
            ("text", "split"): self._textSplit,
            ("text", "join"): self._textJoin,
            ("text", "repeat"): self._textRepeat,
            ("time", "now"): self._timeNow,
            ("time", "nowMs"): self._timeNowMs,
            ("time", "monotonicMs"): self._timeMonotonicMs,
            ("time", "formatUtc"): self._timeFormatUtc,
            ("time", "parseIso"): self._timeParseIso,
            ("date", "todayUtc"): self._dateTodayUtc,
            ("date", "fromEpoch"): self._dateFromEpoch,
            ("date", "isValid"): self._dateIsValid,
            ("date", "year"): self._dateYear,
            ("date", "month"): self._dateMonth,
            ("date", "day"): self._dateDay,
            ("date", "weekday"): self._dateWeekday,
            ("date", "addDays"): self._dateAddDays,
            ("date", "diffDays"): self._dateDiffDays,
            ("date", "isLeapYear"): self._dateIsLeapYear,
            ("timedate", "now"): self._timeNow,
            ("timedate", "nowMs"): self._timeNowMs,
            ("timedate", "monotonicMs"): self._timeMonotonicMs,
            ("timedate", "formatUtc"): self._timeFormatUtc,
            ("timedate", "parseIso"): self._timeParseIso,
            ("timedate", "todayUtc"): self._dateTodayUtc,
            ("timedate", "fromEpoch"): self._dateFromEpoch,
            ("timedate", "isValidDate"): self._dateIsValid,
            ("timedate", "year"): self._dateYear,
            ("timedate", "month"): self._dateMonth,
            ("timedate", "day"): self._dateDay,
            ("timedate", "weekday"): self._dateWeekday,
            ("timedate", "addDays"): self._dateAddDays,
            ("timedate", "diffDays"): self._dateDiffDays,
            ("timedate", "isLeapYear"): self._dateIsLeapYear,
        }

    def run(self, program: BytecodeProgram) -> object:
        self.install_program(program)
        self.execute_chunk(program.initializer)

        main = program.functions.get("main")
        if main is None:
            raise LuminaRuntimeError("program has no 'main' function", "<program>", None, None)
        if main.parameter_count != 0:
            raise LuminaRuntimeError(
                "'main' must not have parameters", "main", None, None
            )
        return self.execute_chunk(main)

    def install_program(
        self, program: BytecodeProgram, preserve_globals: bool = False
    ) -> None:
        previous_globals: dict[str, object] = {}
        if preserve_globals and self.program is not None:
            previous_globals = dict(zip(self.program.global_names, self.globals))
        self.program = program
        self.globals = [
            previous_globals.get(name, _UNINITIALIZED)
            for name in program.global_names
        ]
        self.stack = []
        self.frames = []
        self.last_result = None

    def execute_chunk(
        self, chunk: CodeChunk, arguments: list[object] | None = None
    ) -> object:
        if self.program is None:
            raise LuminaRuntimeError("no bytecode program loaded", "<program>", None, None)
        if self.frames or self.stack:
            raise LuminaRuntimeError("virtual machine is already executing", "<program>", None, None)
        try:
            return self._execute_chunk(chunk, arguments or [])
        finally:
            self.stack.clear()
            self.frames.clear()

    def execute_function(
        self, name: str, arguments: list[object] | None = None
    ) -> object:
        if self.program is None:
            raise LuminaRuntimeError("no bytecode program loaded", "<program>", None, None)
        chunk = self.program.functions.get(name)
        if chunk is None:
            raise LuminaRuntimeError(
                f"unknown function {name!r}", "<program>", None, None
            )
        return self.execute_chunk(chunk, arguments)

    def _execute_chunk(self, chunk: CodeChunk, arguments: list[object]) -> object:
        if len(arguments) != chunk.parameter_count:
            raise LuminaRuntimeError(
                f"function {chunk.name!r} expected {chunk.parameter_count} "
                f"argument(s), got {len(arguments)}",
                chunk.name,
                None,
                None,
            )
        locals_values = [_UNINITIALIZED for _ in range(chunk.local_count)]
        locals_values[: len(arguments)] = arguments
        base_depth = len(self.frames)
        self.frames.append(
            _Frame(chunk, 0, locals_values, len(self.stack))
        )
        while len(self.frames) > base_depth:
            try:
                self._execute_instruction()
            except LuminaRuntimeError as error:
                if not self._unwindToHandler(base_depth, error):
                    raise
        return self.last_result

    def _unwindToHandler(self, baseDepth: int, error: LuminaRuntimeError) -> bool:
        for index in range(len(self.frames) - 1, baseDepth - 1, -1):
            frame = self.frames[index]
            faultIp = frame.instruction_pointer - 1
            for handler in frame.chunk.handlers:
                if handler.start <= faultIp < handler.end:
                    del self.frames[index + 1 :]
                    del self.stack[frame.stack_base :]
                    if 0 <= handler.error_slot < len(frame.locals):
                        frame.locals[handler.error_slot] = error.message
                    else:
                        return False
                    frame.instruction_pointer = handler.target
                    return True
        return False

    def _execute_instruction(self) -> None:
        stack_before = self.stack.copy()
        try:
            self._execute_instruction_inner()
        except LuminaRuntimeError:
            self.stack[:] = stack_before
            raise

    def _execute_instruction_inner(self) -> None:
        frame = self.frames[-1]
        if frame.instruction_pointer >= len(frame.chunk.instructions):
            self._raise_runtime_error(
                frame,
                None,
                "instruction pointer moved beyond function bytecode",
            )
        instruction = frame.chunk.instructions[frame.instruction_pointer]
        frame.instruction_pointer += 1
        op = instruction.op

        if op is Op.CONSTANT:
            if self.program is None or not isinstance(instruction.operand, int):
                self._raise_runtime_error(frame, instruction, "invalid constant operand")
            try:
                self.stack.append(self.program.constants[instruction.operand])
            except IndexError:
                self._raise_runtime_error(frame, instruction, "constant index out of range")
            return
        if op in {Op.LOAD_LOCAL, Op.STORE_LOCAL, Op.DELETE_LOCAL}:
            slot = self._integer_operand(frame, instruction)
            if slot < 0 or slot >= len(frame.locals):
                self._raise_runtime_error(frame, instruction, "local slot out of range")
            if op is Op.LOAD_LOCAL:
                value = frame.locals[slot]
                if value is _UNINITIALIZED:
                    self._raise_runtime_error(
                        frame, instruction, "read of uninitialized local"
                    )
                self.stack.append(value)
            elif op is Op.DELETE_LOCAL:
                self._gui_dispose(frame.locals[slot])
                frame.locals[slot] = _UNINITIALIZED
            else:
                frame.locals[slot] = self._pop(frame, instruction)
            return
        if op in {Op.LOAD_GLOBAL, Op.STORE_GLOBAL, Op.DELETE_GLOBAL}:
            slot = self._integer_operand(frame, instruction)
            if slot < 0 or slot >= len(self.globals):
                self._raise_runtime_error(frame, instruction, "global slot out of range")
            if op is Op.LOAD_GLOBAL:
                value = self.globals[slot]
                if value is _UNINITIALIZED:
                    self._raise_runtime_error(
                        frame, instruction, "read of uninitialized global"
                    )
                self.stack.append(value)
            elif op is Op.DELETE_GLOBAL:
                self._gui_dispose(self.globals[slot])
                self.globals[slot] = _UNINITIALIZED
            else:
                self.globals[slot] = self._pop(frame, instruction)
            return
        if op is Op.DUP:
            if not self.stack:
                self._raise_runtime_error(frame, instruction, "operand stack underflow")
            self.stack.append(self.stack[-1])
            return
        if op is Op.POP:
            self._pop(frame, instruction)
            return
        if op is Op.STRING_TO_CHARS:
            value = self._pop(frame, instruction)
            self.stack.append(
                self._string_to_chars_value(value, frame, instruction)
            )
            return
        if op is Op.ARRAY_BUILD:
            count = self._integer_operand(frame, instruction)
            if count < 0 or count > len(self.stack):
                self._raise_runtime_error(frame, instruction, "invalid array size")
            values = self.stack[-count:] if count else []
            if count:
                del self.stack[-count:]
            self.stack.append(_ArrayObject(values))
            return
        if op is Op.ARRAY_NEW:
            operand = instruction.operand
            if (
                not isinstance(operand, tuple)
                or len(operand) != 2
                or not isinstance(operand[0], str)
                or type(operand[1]) is not int
                or operand[1] < 1
            ):
                self._raise_runtime_error(frame, instruction, "invalid array type")
            element_type, dimension_count = operand
            valid_element_type = element_type in {
                "int", "float", "bool", "char", "string"
            } or (
                self.program is not None
                and element_type in self.program.class_fields
            )
            if not valid_element_type:
                self._raise_runtime_error(frame, instruction, "invalid array type")
            reversed_sizes = [
                self._pop(frame, instruction) for _ in range(dimension_count)
            ]
            sizes = list(reversed(reversed_sizes))
            if any(type(size) is not int for size in sizes):
                self._raise_runtime_error(
                    frame, instruction, "array size must be an int"
                )
            if any(size < 0 for size in sizes):
                self._raise_runtime_error(
                    frame, instruction, "array size cannot be negative"
                )
            default_value = self._default_array_value(element_type)

            def build_array(depth: int) -> _ArrayObject:
                if depth == len(sizes) - 1:
                    return _ArrayObject([default_value] * sizes[depth])
                return _ArrayObject(
                    [build_array(depth + 1) for _ in range(sizes[depth])]
                )

            self.stack.append(build_array(0))
            return
        if op is Op.ARRAY_GET:
            index = self._pop(frame, instruction)
            array = self._pop(frame, instruction)
            self.stack.append(self._array_get(frame, instruction, array, index))
            return
        if op is Op.ARRAY_SET:
            value = self._pop(frame, instruction)
            index = self._pop(frame, instruction)
            array = self._pop(frame, instruction)
            self._array_set(frame, instruction, array, index, value)
            self.stack.append(value)
            return
        if op is Op.ARRAY_COMPOUND:
            operations = {
                "+": Op.ADD,
                "-": Op.SUBTRACT,
                "*": Op.MULTIPLY,
                "/": Op.DIVIDE,
                "%": Op.MODULO,
            }
            if not isinstance(instruction.operand, str):
                self._raise_runtime_error(
                    frame, instruction, "invalid compound array operator"
                )
            operation = operations.get(instruction.operand)
            if operation is None:
                self._raise_runtime_error(
                    frame, instruction, "invalid compound array operator"
                )
            value = self._pop(frame, instruction)
            index = self._pop(frame, instruction)
            array = self._pop(frame, instruction)
            current_value = self._array_get(frame, instruction, array, index)
            binary_instruction = Instruction(
                operation,
                line=instruction.line,
                column=instruction.column,
                end_line=instruction.end_line,
                end_column=instruction.end_column,
            )
            result = self._binary_operation(
                frame, binary_instruction, current_value, value
            )
            self._array_set(frame, instruction, array, index, result)
            self.stack.append(result)
            return
        if op is Op.NEW_OBJECT:
            operand = instruction.operand
            if (
                not isinstance(operand, tuple)
                or len(operand) != 2
                or not isinstance(operand[0], str)
                or type(operand[1]) is not int
            ):
                self._raise_runtime_error(frame, instruction, "invalid object operand")
            class_name, count = operand
            if count < 0 or count > len(self.stack):
                self._raise_runtime_error(frame, instruction, "invalid constructor arguments")
            if self.program is None or class_name not in self.program.class_fields:
                self._raise_runtime_error(
                    frame, instruction, f"unknown class {class_name!r}"
                )
            fields = {
                name: self._default_field_value(type_name)
                for name, type_name in self.program.class_fields[class_name].items()
            }
            instance = _Object(class_name, fields)
            arguments = self.stack[-count:] if count else []
            if count:
                del self.stack[-count:]
            constructor_key = self.program.class_constructors.get(class_name)
            constructor = (
                self.program.functions.get(constructor_key)
                if constructor_key is not None
                else None
            )
            if constructor is None or constructor.parameter_count != count + 1:
                self._raise_runtime_error(
                    frame,
                    instruction,
                    f"class {class_name!r} constructor argument count mismatch",
                )
            self.stack.append(instance)
            locals_values = [_UNINITIALIZED for _ in range(constructor.local_count)]
            locals_values[0] = instance
            locals_values[1 : count + 1] = arguments
            self.frames.append(
                _Frame(constructor, 0, locals_values, len(self.stack))
            )
            return
        if op is Op.GET_FIELD:
            field_name = self._string_operand(frame, instruction)
            instance = self._pop(frame, instruction)
            self.stack.append(
                self._object_get(frame, instruction, instance, field_name)
            )
            return
        if op is Op.SET_FIELD:
            field_name = self._string_operand(frame, instruction)
            value = self._pop(frame, instruction)
            instance = self._pop(frame, instruction)
            self._object_set(frame, instruction, instance, field_name, value)
            self.stack.append(value)
            return
        if op is Op.CALL_METHOD:
            operand = instruction.operand
            if (
                not isinstance(operand, tuple)
                or len(operand) != 2
                or not isinstance(operand[0], str)
                or type(operand[1]) is not int
            ):
                self._raise_runtime_error(
                    frame, instruction, "invalid method call operand"
                )
            method_name, argument_count = operand
            arguments = self._pop_arguments(frame, instruction, argument_count)
            instance = self._pop(frame, instruction)
            if not isinstance(instance, _Object):
                message = (
                    f"cannot call method {method_name!r} on null"
                    if instance is None
                    else "method call target is not an object"
                )
                self._raise_runtime_error(
                    frame, instruction, message
                )
            if self.program is None:
                self._raise_runtime_error(frame, instruction, "no bytecode program loaded")
            method_key = self.program.class_methods.get(
                instance.class_name, {}
            ).get(method_name)
            if method_key is None:
                self._raise_runtime_error(
                    frame,
                    instruction,
                    f"class {instance.class_name!r} has no method {method_name!r}",
                )
            self._push_object_call(
                frame, instruction, method_key, instance, arguments
            )
            return
        if op is Op.SUPER_CALL:
            operand = instruction.operand
            if (
                not isinstance(operand, tuple)
                or len(operand) != 3
                or not isinstance(operand[0], str)
                or not isinstance(operand[1], str)
                or type(operand[2]) is not int
            ):
                self._raise_runtime_error(
                    frame, instruction, "invalid super call operand"
                )
            class_name, method_name, argument_count = operand
            arguments = self._pop_arguments(frame, instruction, argument_count)
            instance = self._pop(frame, instruction)
            if not isinstance(instance, _Object):
                self._raise_runtime_error(
                    frame, instruction, "super call target is not an object"
                )
            if self.program is None:
                self._raise_runtime_error(frame, instruction, "no bytecode program loaded")
            if method_name == "__init__":
                method_key = self.program.class_constructors.get(class_name)
            else:
                method_key = self.program.class_methods.get(class_name, {}).get(
                    method_name
                )
            if method_key is None:
                self._raise_runtime_error(
                    frame,
                    instruction,
                    f"class {class_name!r} has no method {method_name!r}",
                )
            self._push_object_call(
                frame, instruction, method_key, instance, arguments
            )
            return
        if op in {
            Op.ADD,
            Op.SUBTRACT,
            Op.MULTIPLY,
            Op.DIVIDE,
            Op.MODULO,
            Op.EQUAL,
            Op.NOT_EQUAL,
            Op.LESS,
            Op.LESS_EQUAL,
            Op.GREATER,
            Op.GREATER_EQUAL,
        }:
            right = self._pop(frame, instruction)
            left = self._pop(frame, instruction)
            self.stack.append(self._binary_operation(frame, instruction, left, right))
            return
        if op is Op.NEGATE:
            value = self._pop(frame, instruction)
            if type(value) is int:
                self.stack.append(self._checked_int(frame, instruction, -value))
            elif type(value) is float:
                self.stack.append(-value)
            else:
                self._raise_runtime_error(frame, instruction, "unary '-' needs a number")
            return
        if op is Op.NOT:
            value = self._pop(frame, instruction)
            if type(value) is not bool:
                self._raise_runtime_error(frame, instruction, "unary '!' needs a bool")
            self.stack.append(not value)
            return
        if op is Op.CAST:
            target_type = self._string_operand(frame, instruction)
            value = self._pop(frame, instruction)
            self.stack.append(
                self._cast_value(frame, instruction, value, target_type)
            )
            return
        if op is Op.INCREMENT:
            value = self._pop(frame, instruction)
            if type(value) is int:
                self.stack.append(self._checked_int(frame, instruction, value + 1))
            elif type(value) is float:
                self.stack.append(value + 1.0)
            else:
                self._raise_runtime_error(
                    frame, instruction, "'++' requires an int or float"
                )
            return
        if op is Op.DECREMENT:
            value = self._pop(frame, instruction)
            if type(value) is int:
                self.stack.append(self._checked_int(frame, instruction, value - 1))
            elif type(value) is float:
                self.stack.append(value - 1.0)
            else:
                self._raise_runtime_error(
                    frame, instruction, "'--' requires an int or float"
                )
            return
        if op is Op.JUMP:
            frame.instruction_pointer = self._jump_target(frame, instruction)
            return
        if op in {Op.JUMP_IF_FALSE, Op.JUMP_IF_TRUE}:
            condition = self._pop(frame, instruction)
            if type(condition) is not bool:
                self._raise_runtime_error(
                    frame, instruction, "conditional jump requires a bool"
                )
            should_jump = (
                not condition if op is Op.JUMP_IF_FALSE else condition
            )
            if should_jump:
                frame.instruction_pointer = self._jump_target(frame, instruction)
            return
        if op is Op.CALL:
            self._call(frame, instruction)
            return
        if op is Op.CALL_MODULE:
            self._call_module(frame, instruction)
            return
        if op is Op.RETURN:
            result = self._pop(frame, instruction)
            returning = self.frames.pop()
            del self.stack[returning.stack_base :]
            if self.frames:
                self.stack.append(result)
            else:
                self.last_result = result
            return
        self._raise_runtime_error(frame, instruction, f"unknown opcode {op!r}")

    def _call(self, caller: _Frame, instruction: Instruction) -> None:
        operand = instruction.operand
        if (
            not isinstance(operand, tuple)
            or len(operand) != 2
            or not isinstance(operand[0], str)
            or type(operand[1]) is not int
        ):
            self._raise_runtime_error(caller, instruction, "invalid call operand")
        name, argument_count = operand
        if argument_count < 0 or argument_count > len(self.stack):
            self._raise_runtime_error(caller, instruction, "invalid call argument count")
        arguments = self.stack[-argument_count:] if argument_count else []
        if argument_count:
            del self.stack[-argument_count:]

        if name in {"print", "println"}:
            parts: list[str] = []
            previous: str | None = None
            for value in arguments:
                part = self._display_value(value)
                if (
                    previous is not None
                    and not previous[-1:].isspace()
                    and not part[:1].isspace()
                ):
                    parts.append(" ")
                parts.append(part)
                previous = part
            rendered = "".join(parts)
            self.stdout.write(rendered + ("\n" if name == "println" else ""))
            self.stack.append(None)
            return
        if name == "input":
            if argument_count > 1:
                self._raise_runtime_error(
                    caller, instruction, "input accepts zero or one argument"
                )
            if arguments:
                prompt = arguments[0]
                if not isinstance(prompt, str):
                    self._raise_runtime_error(
                        caller, instruction, "input prompt must be a string"
                    )
                self.stdout.write(prompt)
                self.stdout.flush()
            value = self.stdin.readline()
            if value == "":
                self._raise_runtime_error(caller, instruction, "input reached end of file")
            self.stack.append(value.rstrip("\r\n"))
            return

        if self.program is None:
            self._raise_runtime_error(caller, instruction, "no bytecode program loaded")
        chunk = self.program.functions.get(name)
        if chunk is None:
            self._raise_runtime_error(
                caller, instruction, f"unknown function {name!r}"
            )
        if argument_count != chunk.parameter_count:
            self._raise_runtime_error(
                caller,
                instruction,
                f"function {name!r} expected {chunk.parameter_count} "
                f"argument(s), got {argument_count}",
            )
        self._push_frame(chunk, arguments)

    def _pop_arguments(
        self, frame: _Frame, instruction: Instruction, count: int
    ) -> list[object]:
        if count < 0 or count > len(self.stack):
            self._raise_runtime_error(
                frame, instruction, "invalid call argument count"
            )
        arguments = self.stack[-count:] if count else []
        if count:
            del self.stack[-count:]
        return arguments

    def _push_object_call(
        self,
        caller: _Frame,
        instruction: Instruction,
        function_name: str,
        instance: _Object,
        arguments: list[object],
    ) -> None:
        if self.program is None:
            self._raise_runtime_error(caller, instruction, "no bytecode program loaded")
        chunk = self.program.functions.get(function_name)
        if chunk is None:
            self._raise_runtime_error(
                caller, instruction, f"unknown method implementation {function_name!r}"
            )
        if len(arguments) + 1 != chunk.parameter_count:
            self._raise_runtime_error(
                caller,
                instruction,
                f"method {function_name!r} expected "
                f"{chunk.parameter_count - 1} argument(s), got {len(arguments)}",
            )
        self._push_frame(chunk, [instance, *arguments])

    def _push_frame(self, chunk: CodeChunk, arguments: list[object]) -> None:
        locals_values = [_UNINITIALIZED for _ in range(chunk.local_count)]
        locals_values[: len(arguments)] = arguments
        self.frames.append(
            _Frame(chunk, 0, locals_values, len(self.stack))
        )

    def _call_module(self, caller: _Frame, instruction: Instruction) -> None:
        operand = instruction.operand
        if (
            not isinstance(operand, tuple)
            or len(operand) != 3
            or not isinstance(operand[0], str)
            or not isinstance(operand[1], str)
            or type(operand[2]) is not int
        ):
            self._raise_runtime_error(
                caller, instruction, "invalid module call operand"
            )
        module_name, function_name, argument_count = operand
        if module_name == "gui":
            module_name = "GUI"
        if argument_count < 0 or argument_count > len(self.stack):
            self._raise_runtime_error(
                caller, instruction, "invalid module argument count"
            )
        arguments = self.stack[-argument_count:] if argument_count else []
        if argument_count:
            del self.stack[-argument_count:]
        native_function = self.module_functions.get((module_name, function_name))
        if native_function is None:
            self._raise_runtime_error(
                caller,
                instruction,
                f"unknown native function {module_name}.{function_name}",
            )
        self.stack.append(native_function(arguments, caller, instruction))

    def _math_abs(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        value = arguments[0]
        if type(value) is int:
            return self._checked_int(frame, instruction, abs(value))
        if type(value) is float:
            return abs(value)
        self._raise_runtime_error(
            frame, instruction, "math.abs expects an int or float"
        )

    def _math_min(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_numeric_pair(arguments, "math.min", frame, instruction)
        first, second = arguments
        if type(first) is int and type(second) is int:
            return min(first, second)
        return min(float(first), float(second))

    def _math_max(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_numeric_pair(arguments, "math.max", frame, instruction)
        first, second = arguments
        if type(first) is int and type(second) is int:
            return max(first, second)
        return max(float(first), float(second))

    def _math_pow(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        values = self._expect_native_float_arguments(
            arguments, 2, "math.pow", frame, instruction
        )
        try:
            return mathlib.pow(values[0], values[1])
        except ValueError:
            self._raise_runtime_error(frame, instruction, "math.pow domain error")
        except OverflowError:
            self._raise_runtime_error(frame, instruction, "math.pow range error")

    def _math_sqrt(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        values = self._expect_native_float_arguments(
            arguments, 1, "math.sqrt", frame, instruction
        )
        value = values[0]
        if value < 0:
            self._raise_runtime_error(frame, instruction, "math.sqrt domain error")
        return mathlib.sqrt(value)

    def _io_read_file(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        values = self._expect_native_string_arguments(
            arguments, 1, "io.readFile", frame, instruction
        )
        file_path = values[0]
        try:
            return Path(file_path).read_text(encoding="utf-8")
        except (OSError, UnicodeError, ValueError) as error:
            self._raise_runtime_error(
                frame, instruction, f"io.readFile failed for {file_path!r}: {error}"
            )

    def _io_write_file(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        values = self._expect_native_string_arguments(
            arguments, 2, "io.writeFile", frame, instruction
        )
        file_path, content = values
        try:
            Path(file_path).write_text(content, encoding="utf-8")
        except (OSError, UnicodeError, ValueError) as error:
            self._raise_runtime_error(
                frame, instruction, f"io.writeFile failed for {file_path!r}: {error}"
            )
        return None

    def _tensor_require(
        self, value: object, name: str, frame: _Frame, instruction: Instruction
    ) -> _TensorObject:
        if value is None:
            self._raise_runtime_error(frame, instruction, f"{name} received a null tensor")
        if not isinstance(value, _TensorObject):
            self._raise_runtime_error(frame, instruction, f"{name} expects a tensor")
        return value

    def _tensor_require_dims(
        self, shape: list[int], name: str, frame: _Frame, instruction: Instruction
    ) -> None:
        if any(dim <= 0 for dim in shape):
            self._raise_runtime_error(
                frame, instruction, f"{name} expects positive dimensions, got {shape}"
            )

    def _tensor_require_shape(
        self,
        first: _TensorObject,
        second: _TensorObject,
        name: str,
        frame: _Frame,
        instruction: Instruction,
    ) -> None:
        if first.shape != second.shape:
            self._raise_runtime_error(
                frame,
                instruction,
                f"{name} expects matching shapes, got {first.shape} and {second.shape}",
            )

    def _tensor_from_array(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        source = arguments[0]
        if not isinstance(source, _ArrayObject):
            self._raise_runtime_error(frame, instruction, "tensor.fromArray expects an array")
        self._tensor_require_dims([len(source.values)], "tensor.fromArray", frame, instruction)
        return _TensorObject([float(item) for item in source.values], [len(source.values)])

    def _tensor_ones(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        shape = [int(arguments[0]), int(arguments[1])]
        self._tensor_require_dims(shape, "tensor.ones", frame, instruction)
        return _TensorObject([1.0] * (shape[0] * shape[1]), shape)

    def _tensor_zeros(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        shape = [int(arguments[0]), int(arguments[1])]
        self._tensor_require_dims(shape, "tensor.zeros", frame, instruction)
        return _TensorObject([0.0] * (shape[0] * shape[1]), shape)

    def _tensor_reshape(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 3, frame, instruction)
        tensor = self._tensor_require(arguments[0], "tensor.reshape", frame, instruction)
        shape = [int(arguments[1]), int(arguments[2])]
        self._tensor_require_dims(shape, "tensor.reshape", frame, instruction)
        if len(tensor.values) != shape[0] * shape[1]:
            self._raise_runtime_error(
                frame,
                instruction,
                f"tensor.reshape size mismatch: {len(tensor.values)} elements cannot reshape to {shape}",
            )
        return _TensorObject(list(tensor.values), shape)

    def _tensor_add(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        first = self._tensor_require(arguments[0], "tensor.add", frame, instruction)
        second = self._tensor_require(arguments[1], "tensor.add", frame, instruction)
        self._tensor_require_shape(first, second, "tensor.add", frame, instruction)
        return _TensorObject(
            [a + b for a, b in zip(first.values, second.values)], list(first.shape)
        )

    def _tensor_size(self, shape: list[int]) -> int:
        size = 1
        for dimension in shape:
            size *= dimension
        return size

    def _tensor_matmul(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        left = self._tensor_require(arguments[0], "tensor.matmul", frame, instruction)
        right = self._tensor_require(arguments[1], "tensor.matmul", frame, instruction)
        if len(left.shape) != len(right.shape):
            self._raise_runtime_error(
                frame, instruction, "tensor.matmul expects tensors of the same rank"
            )
        if any(dim == 0 for dim in left.shape):
            self._raise_runtime_error(frame, instruction, "tensor.matmul expects non-empty tensors")
        if len(left.shape) > 2:
            for axis in range(len(left.shape) - 2):
                if left.shape[axis] != right.shape[axis]:
                    self._raise_runtime_error(
                        frame,
                        instruction,
                        f"tensor.matmul batch shape mismatch: {left.shape} and {right.shape}",
                    )
        if left.shape[-1] != right.shape[-2]:
            self._raise_runtime_error(
                frame,
                instruction,
                f"tensor.matmul shape mismatch: {left.shape} and {right.shape}",
            )
        result_shape = list(left.shape[:-1]) + [right.shape[-1]]
        result = [0.0] * self._tensor_size(result_shape)
        try:
            import numpy as _np

            left_array = _np.array(left.values, dtype=float).reshape(left.shape)
            right_array = _np.array(right.values, dtype=float).reshape(right.shape)
            product = left_array @ right_array
            return _TensorObject([float(value) for value in product.reshape(-1)], result_shape)
        except ImportError:
            pass
        batch = left.shape[:-2]
        rows, inner, cols = left.shape[-2], left.shape[-1], right.shape[-1]
        batch_size = self._tensor_size(batch) if batch else 1
        left_values = left.values
        right_values = right.values
        for batch_index in range(batch_size):
            batch_offset = batch_index * rows * inner
            right_offset = batch_index * inner * cols
            for i in range(rows):
                for j in range(cols):
                    total = 0.0
                    for k in range(inner):
                        total += left_values[batch_offset + i * inner + k] * right_values[right_offset + k * cols + j]
                    result[batch_index * rows * cols + i * cols + j] = total
        return _TensorObject(result, result_shape)

    def _tensor_relu(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        tensor = self._tensor_require(arguments[0], "tensor.relu", frame, instruction)
        return _TensorObject([max(0.0, value) for value in tensor.values], list(tensor.shape))

    def _tensor_sigmoid(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        tensor = self._tensor_require(arguments[0], "tensor.sigmoid", frame, instruction)
        return _TensorObject(
            [1.0 / (1.0 + mathlib.exp(-value)) for value in tensor.values],
            list(tensor.shape),
        )

    def _tensor_tanh(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        tensor = self._tensor_require(arguments[0], "tensor.tanh", frame, instruction)
        return _TensorObject(
            [mathlib.tanh(value) for value in tensor.values], list(tensor.shape)
        )

    def _tensor_sum(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        tensor = self._tensor_require(arguments[0], "tensor.sum", frame, instruction)
        return sum(tensor.values)

    def _tensor_mean(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        tensor = self._tensor_require(arguments[0], "tensor.mean", frame, instruction)
        if not tensor.values:
            self._raise_runtime_error(frame, instruction, "tensor.mean of empty tensor")
        return sum(tensor.values) / len(tensor.values)

    def _tensor_shape(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        tensor = self._tensor_require(arguments[0], "tensor.shape", frame, instruction)
        return _ArrayObject(list(tensor.shape))

    def _tensor_flatten(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        tensor = self._tensor_require(arguments[0], "tensor.flatten", frame, instruction)
        return _TensorObject(list(tensor.values), [len(tensor.values)])

    def _tensor_get(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        tensor = self._tensor_require(arguments[0], "tensor.get", frame, instruction)
        index = arguments[1]
        if type(index) is not int or index < 0 or index >= len(tensor.values):
            self._raise_runtime_error(
                frame, instruction, f"tensor.get index out of bounds: {index}"
            )
        return tensor.values[index]

    def _tensor_set(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 3, frame, instruction)
        tensor = self._tensor_require(arguments[0], "tensor.set", frame, instruction)
        index, value = arguments[1], arguments[2]
        if type(index) is not int or index < 0 or index >= len(tensor.values):
            self._raise_runtime_error(
                frame, instruction, f"tensor.set index out of bounds: {index}"
            )
        if type(value) not in {int, float}:
            self._raise_runtime_error(frame, instruction, "tensor.set expects a number")
        tensor.values[index] = float(value)
        return None

    def _nn_dense(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 3, frame, instruction)
        inputs = self._tensor_require(arguments[0], "nn.dense", frame, instruction)
        units = int(arguments[1])
        in_features = int(arguments[2])
        if len(inputs.shape) != 1 or inputs.shape[0] != in_features:
            self._raise_runtime_error(
                frame,
                instruction,
                f"nn.dense expects input of shape [{in_features}], got {inputs.shape}",
            )
        if units <= 0 or in_features <= 0:
            self._raise_runtime_error(frame, instruction, "nn.dense dimensions must be positive")
        seed = (in_features * 73856093) ^ (units * 19349663)
        weights = [
            self._pseudo_random(seed, index, in_features) for index in range(units * in_features)
        ]
        bias = [self._pseudo_random(seed, 1_000_003 + index, in_features) for index in range(units)]
        output = [
            sum(weights[row * in_features + col] * inputs.values[col] for col in range(in_features))
            + bias[row]
            for row in range(units)
        ]
        return _TensorObject(output, [units])

    def _pseudo_random(self, seed: int, index: int, span: int) -> float:
        state = (seed + index * 2654435761) % 2147483647
        state = (state * 48271) % 2147483647
        return (state / 2147483647.0) - 0.5

    def _color_wrap(self, code: str) -> NativeFunction:
        def wrap(
            arguments: list[object], frame: _Frame, instruction: Instruction
        ) -> object:
            self._expect_native_count(arguments, 1, frame, instruction)
            text = self._expectStringArg(arguments[0], "color", frame, instruction)
            if not self._stdout_is_tty():
                return text
            return f"\x1b[{code}m{text}\x1b[0m"

        return wrap

    def _stdout_is_tty(self) -> bool:
        try:
            return bool(self.stdout.isatty())
        except (AttributeError, ValueError):
            return False

    def _env_get(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        key = self._expectStringArg(arguments[0], "env.get", frame, instruction)
        return os.environ.get(key)

    def _env_set(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        key = self._expectStringArg(arguments[0], "env.set", frame, instruction)
        value = self._expectStringArg(arguments[1], "env.set", frame, instruction)
        os.environ[key] = value
        return None

    def _env_has(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        key = self._expectStringArg(arguments[0], "env.has", frame, instruction)
        return key in os.environ

    def _env_remove(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        key = self._expectStringArg(arguments[0], "env.remove", frame, instruction)
        return os.environ.pop(key, None) is not None

    def _env_keys(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return _ArrayObject(sorted(os.environ.keys()))

    def _sys_platform(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return sys.platform

    def _sys_python_version(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return platform.python_version()

    def _sys_python_executable(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return sys.executable

    def _sys_arch(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return platform.machine()

    def _sys_hostname(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return platform.node()

    def _sys_cwd(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return os.getcwd()

    def _sys_chdir(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        target = self._expectStringArg(arguments[0], "sys.chdir", frame, instruction)
        try:
            os.chdir(target)
        except OSError as error:
            self._raise_runtime_error(
                frame, instruction, f"sys.chdir failed for {target!r}: {error}"
            )
        return None

    def _sys_argv(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return _ArrayObject(list(sys.argv))

    def _process_run(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        command = self._expectStringArg(arguments[0], "process.run", frame, instruction)
        completed = self._run_process(command, frame, instruction)
        return completed.returncode

    def _process_run_output(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        command = self._expectStringArg(arguments[0], "process.runOutput", frame, instruction)
        completed = self._run_process(command, frame, instruction)
        if completed.returncode != 0:
            self._raise_runtime_error(
                frame,
                instruction,
                f"process.runOutput exited with {completed.returncode}: "
                f"{completed.stderr.decode('utf-8', errors='replace').strip()}",
            )
        return completed.stdout.decode("utf-8", errors="replace")

    def _process_is_installed(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        executable = self._expectStringArg(arguments[0], "process.isInstalled", frame, instruction)
        return shutil.which(executable) is not None

    def _run_process(
        self, command: str, frame: _Frame, instruction: Instruction
    ) -> subprocess.CompletedProcess:
        if not command.strip():
            self._raise_runtime_error(frame, instruction, "process.run received an empty command")
        try:
            return subprocess.run(
                command,
                shell=True,
                capture_output=True,
                timeout=_PROCESS_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            self._raise_runtime_error(
                frame, instruction, f"process.run timed out after {_PROCESS_TIMEOUT_SECONDS}s"
            )
        except OSError as error:
            self._raise_runtime_error(frame, instruction, f"process.run failed: {error}")

    def _term_clear(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        self.stdout.write("\x1b[2J\x1b[H")
        self.stdout.flush()
        return None

    def _term_cursor_home(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        self.stdout.write("\x1b[H")
        self.stdout.flush()
        return None

    def _term_cursor_up(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        count = self._expectIntArg(arguments[0], "term.cursorUp", frame, instruction)
        if count < 0:
            self._raise_runtime_error(frame, instruction, "term.cursorUp expects a non-negative count")
        self.stdout.write(f"\x1b[{count}A")
        self.stdout.flush()
        return None

    def _term_cursor_down(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        count = self._expectIntArg(arguments[0], "term.cursorDown", frame, instruction)
        if count < 0:
            self._raise_runtime_error(frame, instruction, "term.cursorDown expects a non-negative count")
        self.stdout.write(f"\x1b[{count}B")
        self.stdout.flush()
        return None

    def _term_hide_cursor(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        self.stdout.write("\x1b[?25l")
        self.stdout.flush()
        return None

    def _term_show_cursor(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        self.stdout.write("\x1b[?25h")
        self.stdout.flush()
        return None

    def _term_title(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        title = self._expectStringArg(arguments[0], "term.title", frame, instruction)
        self.stdout.write(f"\x1b]0;{title}\x07")
        self.stdout.flush()
        return None

    def _console_write(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        text = self._expectStringArg(arguments[0], "console.write", frame, instruction)
        self.stdout.write(text)
        self.stdout.flush()
        return None

    def _console_writeln(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        text = self._expectStringArg(arguments[0], "console.writeln", frame, instruction)
        self.stdout.write(text + "\n")
        self.stdout.flush()
        return None

    def _console_success(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        text = self._expectStringArg(arguments[0], "console.success", frame, instruction)
        self.stdout.write(self._console_style("32", text) + "\n")
        self.stdout.flush()
        return None

    def _console_warning(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        text = self._expectStringArg(arguments[0], "console.warning", frame, instruction)
        self.stdout.write(self._console_style("33", text) + "\n")
        self.stdout.flush()
        return None

    def _console_error(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        text = self._expectStringArg(arguments[0], "console.error", frame, instruction)
        self.stdout.write(self._console_style("31", text) + "\n")
        self.stdout.flush()
        return None

    def _console_style(self, code: str, text: str) -> str:
        if not self._stdout_is_tty():
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def _color_supports_color(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return self._stdout_is_tty()

    def _nn_softmax(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        tensor = self._tensor_require(arguments[0], "nn.softmax", frame, instruction)
        if len(tensor.shape) != 2:
            self._raise_runtime_error(frame, instruction, "nn.softmax expects a 2D tensor")
        rows, cols = tensor.shape
        result = [0.0] * (rows * cols)
        for i in range(rows):
            row = tensor.values[i * cols:(i + 1) * cols]
            max_value = max(row)
            exponentials = [mathlib.exp(value - max_value) for value in row]
            total = sum(exponentials)
            for j in range(cols):
                result[i * cols + j] = exponentials[j] / total
        return _TensorObject(result, [rows, cols])

    def _nn_loss_mse(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        predicted = self._tensor_require(arguments[0], "nn.lossMSE", frame, instruction)
        actual = self._tensor_require(arguments[1], "nn.lossMSE", frame, instruction)
        if predicted.shape != actual.shape:
            self._raise_runtime_error(
                frame,
                instruction,
                f"nn.lossMSE shape mismatch: {predicted.shape} and {actual.shape}",
            )
        total = sum(
            (a - b) * (a - b)
            for a, b in zip(predicted.values, actual.values)
        )
        return total / len(predicted.values)

    def _ml_linear_fit(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        features = self._tensor_require(arguments[0], "ml.linearFit", frame, instruction)
        targets = self._tensor_require(arguments[1], "ml.linearFit", frame, instruction)
        if len(features.shape) != 2 or len(targets.shape) != 2:
            self._raise_runtime_error(frame, instruction, "ml.linearFit expects 2D tensors")
        rows, cols = features.shape
        if targets.shape[0] != rows or targets.shape[1] != 1:
            self._raise_runtime_error(
                frame,
                instruction,
                f"ml.linearFit target shape must be [{rows}, 1], got {targets.shape}",
            )
        try:
            import numpy as _np

            x = _np.array(features.values, dtype=float).reshape(rows, cols)
            y = _np.array(targets.values, dtype=float).reshape(rows, 1)
            coefficients, *_ = _np.linalg.lstsq(x, y, rcond=None)
            return _TensorObject([float(value) for value in coefficients.reshape(-1)], [cols, 1])
        except ImportError:
            pass
        xtx = [[0.0] * cols for _ in range(cols)]
        xty = [0.0] * cols
        for i in range(rows):
            for j in range(cols):
                xty[j] += features.values[i * cols + j] * targets.values[i]
                for k in range(cols):
                    xtx[j][k] += features.values[i * cols + j] * features.values[i * cols + k]
        for col in range(cols):
            xtx[col][col] += 1e-9
        for i in range(cols):
            for j in range(i + 1, cols):
                factor = xtx[j][i] / xtx[i][i]
                for k in range(i, cols):
                    xtx[j][k] -= factor * xtx[i][k]
                xty[j] -= factor * xty[i]
        coefficients = [0.0] * cols
        for i in range(cols - 1, -1, -1):
            accumulated = xty[i] - sum(
                xtx[i][j] * coefficients[j] for j in range(i + 1, cols)
            )
            coefficients[i] = accumulated / xtx[i][i]
        return _TensorObject(coefficients, [cols, 1])

    def _ml_linear_predict(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        coefficients = self._tensor_require(
            arguments[0], "ml.linearPredict", frame, instruction
        )
        features = self._tensor_require(arguments[1], "ml.linearPredict", frame, instruction)
        if len(features.shape) != 2 or len(coefficients.shape) != 2:
            self._raise_runtime_error(frame, instruction, "ml.linearPredict expects 2D tensors")
        rows, cols = features.shape
        if coefficients.shape != [cols, 1]:
            self._raise_runtime_error(
                frame,
                instruction,
                f"ml.linearPredict expects coefficients of shape [{cols}, 1], got {coefficients.shape}",
            )
        output = [
            sum(
                coefficients.values[j * 1] * features.values[i * cols + j]
                for j in range(cols)
            )
            for i in range(rows)
        ]
        return _TensorObject(output, [rows, 1])

    def _random_generator(self) -> "random.Random":
        generator = getattr(self, "_lumina_random", None)
        if generator is None:
            import random as randomlib

            generator = randomlib.Random()
            self._lumina_random = generator
        return generator

    def _random_seed(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        seed = self._expectIntArg(arguments[0], "random.seed", frame, instruction)
        import random as randomlib

        self._lumina_random = randomlib.Random(seed)
        return None

    def _random_int_range(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        low = self._expectIntArg(arguments[0], "random.intRange", frame, instruction)
        high = self._expectIntArg(arguments[1], "random.intRange", frame, instruction)
        if low > high:
            self._raise_runtime_error(
                frame, instruction, "random.intRange expects min <= max"
            )
        if high - low + 1 > 2**63 - 1:
            self._raise_runtime_error(
                frame, instruction, "random.intRange range is too large"
            )
        return self._random_generator().randint(low, high)

    def _random_next_float(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return self._random_generator().random()

    def _random_choice(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        source = arguments[0]
        if source is None:
            self._raise_runtime_error(frame, instruction, "random.choice received null")
        if not isinstance(source, _ArrayObject):
            self._raise_runtime_error(frame, instruction, "random.choice expects an array")
        if not source.values:
            self._raise_runtime_error(frame, instruction, "random.choice expects a non-empty array")
        return self._random_generator().choice(source.values)

    def _http_request(
        self,
        method: str,
        url: str,
        frame: _Frame,
        instruction: Instruction,
        timeout_sec: int,
        payload: str | None = None,
    ) -> tuple[int, bytes]:
        if url is None:
            self._raise_runtime_error(frame, instruction, "HTTP request received a null URL")
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            self._raise_runtime_error(
                frame, instruction, f"invalid URL scheme {parsed.scheme!r}; expected http or https"
            )
        if not parsed.netloc:
            self._raise_runtime_error(frame, instruction, f"invalid URL {url!r}: missing host")
        if timeout_sec < 1:
            self._raise_runtime_error(
                frame, instruction, "HTTP timeout must be at least 1 second"
            )
        headers = {"Accept": "application/json"}
        data = None
        if payload is not None:
            data = payload.encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            url, data=data, headers=headers, method=method
        )
        context = ssl.create_default_context()
        try:
            with urllib.request.urlopen(request, timeout=timeout_sec, context=context) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()
        except urllib.error.URLError as error:
            self._raise_runtime_error(
                frame, instruction, f"HTTP request failed for {url!r}: {error.reason}"
            )
        except TimeoutError:
            self._raise_runtime_error(
                frame, instruction, f"HTTP request timed out after {timeout_sec}s for {url!r}"
            )
        except OSError as error:
            self._raise_runtime_error(frame, instruction, f"HTTP request failed for {url!r}: {error}")

    def _http_get(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        url = self._expectStringArg(arguments[0], "net.get", frame, instruction)
        timeout = self._expectIntArg(arguments[1], "net.get", frame, instruction)
        status, body = self._http_request("GET", url, frame, instruction, timeout)
        if status < 200 or status >= 300:
            self._raise_runtime_error(
                frame, instruction, f"GET {url!r} returned HTTP {status}: {body.decode('utf-8', errors='replace')[:200]}"
            )
        return body.decode("utf-8", errors="replace")

    def _http_status(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        url = self._expectStringArg(arguments[0], "net.status", frame, instruction)
        timeout = self._expectIntArg(arguments[1], "net.status", frame, instruction)
        status, _ = self._http_request("GET", url, frame, instruction, timeout)
        return status

    def _http_post_json(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 3, frame, instruction)
        url = self._expectStringArg(arguments[0], "net.postJson", frame, instruction)
        payload = self._expectStringArg(arguments[1], "net.postJson", frame, instruction)
        timeout = self._expectIntArg(arguments[2], "net.postJson", frame, instruction)
        status, body = self._http_request("POST", url, frame, instruction, timeout, payload)
        if status < 200 or status >= 300:
            self._raise_runtime_error(
                frame, instruction, f"POST {url!r} returned HTTP {status}: {body.decode('utf-8', errors='replace')[:200]}"
            )
        return body.decode("utf-8", errors="replace")

    def _gui_require_window(self, value: object, name: str, frame: _Frame, instruction: Instruction) -> _GuiWindowObject:
        if value is None:
            self._raise_runtime_error(frame, instruction, f"{name} received a null window handle")
        if not isinstance(value, _GuiWindowObject):
            self._raise_runtime_error(frame, instruction, f"{name} expects a valid window handle")
        return value

    def _gui_require_widget(self, value: object, name: str, frame: _Frame, instruction: Instruction) -> _GuiWidgetObject:
        if value is None:
            self._raise_runtime_error(frame, instruction, f"{name} received a null widget handle")
        if not isinstance(value, _GuiWidgetObject):
            self._raise_runtime_error(frame, instruction, f"{name} expects a valid widget handle")
        return value

    def _gui_get_root(self, window: _GuiWindowObject, frame: _Frame, instruction: Instruction):
        root = window.root
        if root is None:
            self._raise_runtime_error(frame, instruction, "window has been closed")
        return root

    def _gui_create_window(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 3, frame, instruction)
        title = arguments[0]
        if title is None:
            self._raise_runtime_error(frame, instruction, "GUI.createWindow title cannot be null")
        if not isinstance(title, str):
            self._raise_runtime_error(frame, instruction, "GUI.createWindow title expects a string")
        width = self._expectIntArg(arguments[1], "GUI.createWindow", frame, instruction)
        height = self._expectIntArg(arguments[2], "GUI.createWindow", frame, instruction)
        if width <= 0 or height <= 0:
            self._raise_runtime_error(
                frame, instruction, "GUI.createWindow width and height must be positive"
            )
        import tkinter as tklib

        try:
            root = tklib.Tk()
        except Exception as error:
            self._raise_runtime_error(frame, instruction, f"GUI.createWindow failed to open a display: {error}")
        root.title(title)
        root.geometry(f"{width}x{height}")
        self._gui_counter += 1
        window = _GuiWindowObject(self._gui_counter, title, root, {})
        self.gui_windows[window.window_id] = window
        return window

    def _gui_add_widget(
        self,
        arguments: list[object],
        frame: _Frame,
        instruction: Instruction,
        kind: str,
    ) -> object:
        self._expect_native_count(arguments, 6, frame, instruction)
        window = self._gui_require_window(arguments[0], f"GUI.add{kind}", frame, instruction)
        text = arguments[1]
        if text is None:
            self._raise_runtime_error(frame, instruction, f"GUI.add{kind} label cannot be null")
        if not isinstance(text, str):
            self._raise_runtime_error(frame, instruction, f"GUI.add{kind} label expects a string")
        x = self._expectIntArg(arguments[2], f"GUI.add{kind}", frame, instruction)
        y = self._expectIntArg(arguments[3], f"GUI.add{kind}", frame, instruction)
        width = self._expectIntArg(arguments[4], f"GUI.add{kind}", frame, instruction)
        height = self._expectIntArg(arguments[5], f"GUI.add{kind}", frame, instruction)
        if width <= 0 or height <= 0:
            self._raise_runtime_error(
                frame, instruction, f"GUI.add{kind} width and height must be positive"
            )
        root = self._gui_get_root(window, frame, instruction)
        import tkinter as tklib

        try:
            if kind == "Label":
                widget = tklib.Label(root, text=text)
            elif kind == "Button":
                widget = tklib.Button(root, text=text)
            else:
                widget = tklib.Entry(root)
            widget.place(x=x, y=y, width=width, height=height)
        except Exception as error:
            self._raise_runtime_error(
                frame, instruction, f"GUI.add{kind} failed: {error}"
            )
        self._gui_counter += 1
        widget_id = self._gui_counter
        wrapper = _GuiWidgetObject(widget_id, kind, widget, window)
        window.widgets[widget_id] = wrapper
        self.gui_widgets[widget_id] = wrapper
        return wrapper

    def _gui_add_label(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        return self._gui_add_widget(arguments, frame, instruction, "Label")

    def _gui_add_button(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        if len(arguments) == 3:
            return self._gui_add_button_named(arguments, frame, instruction)
        return self._gui_add_widget(arguments, frame, instruction, "Button")

    def _gui_add_input(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 5, frame, instruction)
        window = self._gui_require_window(arguments[0], "GUI.addInput", frame, instruction)
        x = self._expectIntArg(arguments[1], "GUI.addInput", frame, instruction)
        y = self._expectIntArg(arguments[2], "GUI.addInput", frame, instruction)
        width = self._expectIntArg(arguments[3], "GUI.addInput", frame, instruction)
        height = self._expectIntArg(arguments[4], "GUI.addInput", frame, instruction)
        if width <= 0 or height <= 0:
            self._raise_runtime_error(
                frame, instruction, "GUI.addInput width and height must be positive"
            )
        root = self._gui_get_root(window, frame, instruction)
        import tkinter as tklib

        try:
            widget = tklib.Entry(root)
            widget.place(x=x, y=y, width=width, height=height)
        except Exception as error:
            self._raise_runtime_error(frame, instruction, f"GUI.addInput failed: {error}")
        self._gui_counter += 1
        widget_id = self._gui_counter
        wrapper = _GuiWidgetObject(widget_id, "Input", widget, window)
        window.widgets[widget_id] = wrapper
        self.gui_widgets[widget_id] = wrapper
        return wrapper

    def _gui_bind_callback(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        widget = self._gui_require_widget(arguments[0], "GUI.bindCallback", frame, instruction)
        name = arguments[1]
        if name is None:
            self._raise_runtime_error(frame, instruction, "GUI.bindCallback function name cannot be null")
        if not isinstance(name, str):
            self._raise_runtime_error(frame, instruction, "GUI.bindCallback expects a function name string")
        if self.program is None or name not in self.program.functions:
            self._raise_runtime_error(
                frame, instruction, f"GUI.bindCallback unknown function {name!r}"
            )
        widget.callback = name
        try:
            widget.widget.config(command=lambda: self._gui_invoke_callback(widget))
        except Exception as error:
            self._raise_runtime_error(
                frame, instruction, f"GUI.bindCallback failed on widget {widget.widget_id}: {error}"
            )
        return None

    def _gui_invoke_callback_op(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        widget = self._gui_require_widget(arguments[0], "GUI.invokeCallback", frame, instruction)
        if widget.callback is None:
            self._raise_runtime_error(
                frame, instruction, "GUI.invokeCallback requires a bound callback"
            )
        self._gui_invoke_callback(widget)
        return None

    def _gui_invoke_callback(self, widget: _GuiWidgetObject) -> None:
        if self.program is None or widget.callback is None:
            return
        chunk = self.program.functions.get(widget.callback)
        if chunk is None:
            return
        if chunk.parameter_count == 0:
            args: list[object] = []
        elif chunk.parameter_count == 1:
            args = [widget.widget_id]
        else:
            try:
                sys.stderr.write(
                    f"callback error in {widget.callback}: callbacks accept at most 1 parameter\n"
                )
                sys.stderr.flush()
            except Exception:
                pass
            return
        try:
            self._execute_chunk(chunk, args)
        except LuminaRuntimeError as error:
            try:
                sys.stderr.write(f"callback error in {widget.callback}: {error.message}\n")
                sys.stderr.flush()
            except Exception:
                pass

    def _gui_set_label(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        target = arguments[0]
        text = arguments[1]
        if text is None:
            self._raise_runtime_error(frame, instruction, "GUI.setLabel text cannot be null")
        if not isinstance(text, str):
            self._raise_runtime_error(frame, instruction, "GUI.setLabel expects a string")
        if isinstance(target, _GuiWindowObject):
            label = target.widgets.get(1)
            if label is None or label.kind != "Label":
                label = self._gui_make_label(target, text, frame, instruction)
            else:
                try:
                    label.widget.config(text=text)
                except Exception as error:
                    self._raise_runtime_error(
                        frame, instruction, f"GUI.setLabel failed: {error}"
                    )
            return None
        widget = self._gui_require_widget(target, "GUI.setLabel", frame, instruction)
        if widget.kind != "Label":
            self._raise_runtime_error(frame, instruction, "GUI.setLabel requires a label widget")
        try:
            widget.widget.config(text=text)
        except Exception as error:
            self._raise_runtime_error(frame, instruction, f"GUI.setLabel failed: {error}")
        return None

    def _gui_set_label_window(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        window = self._gui_require_window(arguments[0], "GUI.setLabel", frame, instruction)
        text = arguments[1]
        if text is None:
            self._raise_runtime_error(frame, instruction, "GUI.setLabel text cannot be null")
        if not isinstance(text, str):
            self._raise_runtime_error(frame, instruction, "GUI.setLabel expects a string")
        label = window.widgets.get(1)
        if label is None or label.kind != "Label":
            label = self._gui_make_label(window, text, frame, instruction)
        else:
            try:
                label.widget.config(text=text)
            except Exception as error:
                self._raise_runtime_error(
                    frame, instruction, f"GUI.setLabel failed: {error}"
                )
        return None

    def _gui_make_label(
        self, window: _GuiWindowObject, text: str, frame: _Frame, instruction: Instruction
    ) -> _GuiWidgetObject:
        root = self._gui_get_root(window, frame, instruction)
        import tkinter as tklib

        try:
            widget = tklib.Label(root, text=text)
            widget.place(x=20, y=20, width=360, height=40)
        except Exception as error:
            self._raise_runtime_error(
                frame, instruction, f"GUI label creation failed: {error}"
            )
        self._gui_counter += 1
        widget_id = self._gui_counter
        wrapper = _GuiWidgetObject(widget_id, "Label", widget, window)
        window.widgets[widget_id] = wrapper
        self.gui_widgets[widget_id] = wrapper
        return wrapper

    def _gui_add_button_named(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 3, frame, instruction)
        window = self._gui_require_window(arguments[0], "GUI.addButton", frame, instruction)
        text = arguments[1]
        callback_name = arguments[2]
        if text is None:
            self._raise_runtime_error(frame, instruction, "GUI.addButton label cannot be null")
        if not isinstance(text, str):
            self._raise_runtime_error(frame, instruction, "GUI.addButton label expects a string")
        if callback_name is None:
            self._raise_runtime_error(frame, instruction, "GUI.addButton callback name cannot be null")
        if not isinstance(callback_name, str):
            self._raise_runtime_error(frame, instruction, "GUI.addButton callback expects a function name string")
        if self.program is None or callback_name not in self.program.functions:
            self._raise_runtime_error(
                frame, instruction, f"GUI.addButton unknown function {callback_name!r}"
            )
        button = self._gui_add_button_raw(window, text, frame, instruction)
        button.callback = callback_name
        try:
            button.widget.config(command=lambda: self._gui_invoke_callback(button))
        except Exception as error:
            self._raise_runtime_error(
                frame, instruction, f"GUI.addButton bind failed: {error}"
            )
        return button

    def _gui_add_button_raw(
        self, window: _GuiWindowObject, text: str, frame: _Frame, instruction: Instruction
    ) -> _GuiWidgetObject:
        root = self._gui_get_root(window, frame, instruction)
        import tkinter as tklib

        try:
            widget = tklib.Button(root, text=text)
            widget.place(x=20, y=100, width=160, height=40)
        except Exception as error:
            self._raise_runtime_error(
                frame, instruction, f"GUI.addButton failed: {error}"
            )
        self._gui_counter += 1
        widget_id = self._gui_counter
        wrapper = _GuiWidgetObject(widget_id, "Button", widget, window)
        window.widgets[widget_id] = wrapper
        self.gui_widgets[widget_id] = wrapper
        return wrapper

    def _gui_show(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        window = self._gui_require_window(arguments[0], "GUI.show", frame, instruction)
        return self._gui_run_event_loop(arguments, frame, instruction)

    def _gui_get_input(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        widget = self._gui_require_widget(arguments[0], "GUI.getInput", frame, instruction)
        if widget.kind != "Input":
            self._raise_runtime_error(frame, instruction, "GUI.getInput requires an input widget")
        try:
            return widget.widget.get()
        except Exception as error:
            self._raise_runtime_error(frame, instruction, f"GUI.getInput failed: {error}")

    def _gui_process_events(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        window = self._gui_require_window(arguments[0], "GUI.processEvents", frame, instruction)
        millis = self._expectIntArg(arguments[1], "GUI.processEvents", frame, instruction)
        if millis < 0:
            self._raise_runtime_error(frame, instruction, "GUI.processEvents expects a non-negative duration")
        root = self._gui_get_root(window, frame, instruction)
        try:
            root.update()
            if millis > 0:
                root.update_idletasks()
        except Exception as error:
            self._raise_runtime_error(frame, instruction, f"GUI.processEvents failed: {error}")
        return None

    def _gui_run_event_loop(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        window = self._gui_require_window(arguments[0], "GUI.runEventLoop", frame, instruction)
        root = self._gui_get_root(window, frame, instruction)
        window._running = True
        try:
            root.mainloop()
        except Exception as error:
            self._raise_runtime_error(frame, instruction, f"GUI.runEventLoop failed: {error}")
        finally:
            window._running = False
        return None

    def _gui_close_window(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        window = self._gui_require_window(arguments[0], "GUI.closeWindow", frame, instruction)
        root = self._gui_get_root(window, frame, instruction)
        try:
            root.destroy()
        except Exception:
            pass
        window.root = None
        for widget in list(window.widgets.values()):
            self.gui_widgets.pop(widget.widget_id, None)
        self.gui_windows.pop(window.window_id, None)
        return None

    def _gui_close_widget(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        widget = self._gui_require_widget(arguments[0], "GUI.closeWidget", frame, instruction)
        try:
            widget.widget.destroy()
        except Exception:
            pass
        window = widget.window
        if window is not None:
            window.widgets.pop(widget.widget_id, None)
        self.gui_widgets.pop(widget.widget_id, None)
        return None

    def _gui_dispose(self, value: object) -> None:
        if isinstance(value, _GuiWindowObject):
            if value.root is not None:
                try:
                    value.root.destroy()
                except Exception:
                    pass
            value.root = None
            self.gui_windows.pop(value.window_id, None)
            for widget in list(value.widgets.values()):
                self.gui_widgets.pop(widget.widget_id, None)
        elif isinstance(value, _GuiWidgetObject):
            try:
                value.widget.destroy()
            except Exception:
                pass
            window = value.window
            if window is not None:
                window.widgets.pop(value.widget_id, None)
            self.gui_widgets.pop(value.widget_id, None)

    def _string_len(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        values = self._expect_native_string_arguments(
            arguments, 1, "String.len", frame, instruction
        )
        return self._checked_int(frame, instruction, len(values[0]))

    def _string_substr(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        if len(arguments) != 3:
            self._raise_runtime_error(
                frame, instruction, "String.substr expects 3 arguments"
            )
        value, start, length = arguments
        if (
            not isinstance(value, str)
            or type(start) is not int
            or type(length) is not int
        ):
            self._raise_runtime_error(
                frame, instruction, "String.substr expects (string, int, int)"
            )
        if start < 0 or length < 0 or start + length > len(value):
            self._raise_runtime_error(
                frame, instruction, "String.substr range is out of bounds"
            )
        return value[start : start + length]

    def _string_concat(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        values = self._expect_native_string_arguments(
            arguments, 2, "String.concat", frame, instruction
        )
        return values[0] + values[1]

    def _string_to_int(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        values = self._expect_native_string_arguments(
            arguments, 1, "String.toInt", frame, instruction
        )
        value = values[0]
        try:
            converted = int(value, 10)
        except ValueError:
            self._raise_runtime_error(
                frame, instruction, f"String.toInt cannot convert {value!r}"
            )
        return self._checked_int(frame, instruction, converted)

    def _string_to_float(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        values = self._expect_native_string_arguments(
            arguments, 1, "String.toFloat", frame, instruction
        )
        value = values[0]
        try:
            return float(value)
        except ValueError:
            self._raise_runtime_error(
                frame, instruction, f"String.toFloat cannot convert {value!r}"
            )

    def _string_to_chars(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        return self._string_to_chars_value(arguments[0], frame, instruction)

    def _string_to_chars_value(
        self, value: object, frame: _Frame, instruction: Instruction
    ) -> _CharArrayObject:
        if value is None:
            self._raise_runtime_error(
                frame, instruction, "String.toChars cannot convert null"
            )
        if not isinstance(value, str):
            self._raise_runtime_error(
                frame, instruction, "String.toChars expects a string argument"
            )
        return _CharArrayObject(list(value))

    def _string_to_string(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        return self._display_value(arguments[0])

    def _array_len(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        array = arguments[0]
        if not isinstance(array, _ArrayObject):
            self._raise_runtime_error(frame, instruction, "array.len expects an array")
        return self._checked_int(frame, instruction, len(array.values))

    def _array_get_native(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        return self._array_get(frame, instruction, arguments[0], arguments[1])

    def _array_set_native(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 3, frame, instruction)
        self._array_set(frame, instruction, arguments[0], arguments[1], arguments[2])
        return None

    def _collections_create(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return _MapObject({})

    def _collections_put(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 3, frame, instruction)
        collection = self._expect_map(
            arguments[0], "collections.put", frame, instruction
        )
        key = self._expect_map_key(
            arguments[1], "collections.put", frame, instruction
        )
        value = arguments[2]
        if value is not None and not isinstance(value, str):
            self._raise_runtime_error(
                frame, instruction, "collections.put expects a string value"
            )
        collection.values[key] = value
        return None

    def _collections_get(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        collection = self._expect_map(
            arguments[0], "collections.get", frame, instruction
        )
        key = self._expect_map_key(
            arguments[1], "collections.get", frame, instruction
        )
        if key not in collection.values:
            self._raise_runtime_error(
                frame, instruction, f"collections.get has no value for key {key!r}"
            )
        return collection.values[key]

    def _collections_contains_key(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        collection = self._expect_map(
            arguments[0], "collections.containsKey", frame, instruction
        )
        key = self._expect_map_key(
            arguments[1], "collections.containsKey", frame, instruction
        )
        return key in collection.values

    def _collections_remove(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        collection = self._expect_map(
            arguments[0], "collections.remove", frame, instruction
        )
        key = self._expect_map_key(
            arguments[1], "collections.remove", frame, instruction
        )
        if key not in collection.values:
            return False
        del collection.values[key]
        return True

    def _collections_size(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        collection = self._expect_map(
            arguments[0], "collections.size", frame, instruction
        )
        return self._checked_int(frame, instruction, len(collection.values))

    def _collectionsmap_clear(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        collection = self._expect_map(
            arguments[0], "collectionsmap.clear", frame, instruction
        )
        collection.values.clear()
        return None

    def _collectionsmap_keys(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        collection = self._expect_map(
            arguments[0], "collectionsmap.keys", frame, instruction
        )
        return _ArrayObject(list(collection.values.keys()))

    def _collectionsmap_values(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        collection = self._expect_map(
            arguments[0], "collectionsmap.values", frame, instruction
        )
        return _ArrayObject([v for v in collection.values.values()])

    def _collectionsmap_is_empty(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        collection = self._expect_map(
            arguments[0], "collectionsmap.isEmpty", frame, instruction
        )
        return len(collection.values) == 0

    def _convertparse_to_char(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        value = self._expect_conversion_string(
            arguments, "convertparse.toChar", frame, instruction
        )
        if len(value) != 1:
            self._raise_runtime_error(
                frame, instruction, f"convertparse.toChar expects single character, got {value!r}"
            )
        return value

    def _convertparse_is_int(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        value = self._expect_conversion_string(
            arguments, "convertparse.isInt", frame, instruction
        )
        try:
            int(value, 10)
            return True
        except ValueError:
            return False

    def _convertparse_is_float(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        value = self._expect_conversion_string(
            arguments, "convertparse.isFloat", frame, instruction
        )
        try:
            parsed = float(value)
            return mathlib.isfinite(parsed)
        except ValueError:
            return False

    def _convertparse_is_bool(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        value = self._expect_conversion_string(
            arguments, "convertparse.isBool", frame, instruction
        )
        normalized = value.strip().lower()
        return normalized in {"true", "false"}

    def _convert_parse_int(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        value = self._expect_conversion_string(
            arguments, "convert.parseInt", frame, instruction
        )
        try:
            parsed = int(value, 10)
        except ValueError:
            self._raise_runtime_error(
                frame, instruction, f"convert.parseInt cannot convert {value!r}"
            )
        return self._checked_int(frame, instruction, parsed)

    def _convert_parse_float(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        value = self._expect_conversion_string(
            arguments, "convert.parseFloat", frame, instruction
        )
        try:
            parsed = float(value)
        except ValueError:
            self._raise_runtime_error(
                frame, instruction, f"convert.parseFloat cannot convert {value!r}"
            )
        if not mathlib.isfinite(parsed):
            self._raise_runtime_error(
                frame, instruction, f"convert.parseFloat cannot convert {value!r}"
            )
        return parsed

    def _convert_parse_bool(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        value = self._expect_conversion_string(
            arguments, "convert.parseBool", frame, instruction
        )
        normalized = value.strip().lower()
        if normalized not in {"true", "false"}:
            self._raise_runtime_error(
                frame, instruction, f"convert.parseBool cannot convert {value!r}"
            )
        return normalized == "true"

    def _convert_format(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        if arguments[0] is None:
            self._raise_runtime_error(
                frame, instruction, "convert.format cannot format null"
            )
        return self._display_value(arguments[0])

    def _expectStringArg(
        self, value: object, name: str, frame: _Frame, instruction: Instruction
    ) -> str:
        if value is None:
            self._raise_runtime_error(frame, instruction, f"{name} cannot use null")
        if not isinstance(value, str):
            self._raise_runtime_error(frame, instruction, f"{name} expects a string")
        return value

    def _normalizePosix(self, raw: str) -> str:
        return posixpath.normpath(raw.replace("\\", "/"))

    def _pathJoin(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        left = self._expectStringArg(arguments[0], "path.join", frame, instruction)
        right = self._expectStringArg(arguments[1], "path.join", frame, instruction)
        return posixpath.normpath(
            posixpath.join(left.replace("\\", "/"), right.replace("\\", "/"))
        )

    def _pathNormalize(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        value = self._expectStringArg(arguments[0], "path.normalize", frame, instruction)
        return self._normalizePosix(value)

    def _pathBase(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        value = self._expectStringArg(arguments[0], "path.base", frame, instruction)
        return posixpath.basename(self._normalizePosix(value))

    def _pathDir(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        value = self._expectStringArg(arguments[0], "path.dir", frame, instruction)
        return posixpath.dirname(self._normalizePosix(value)) or "."

    def _pathExt(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        value = self._expectStringArg(arguments[0], "path.ext", frame, instruction)
        return posixpath.splitext(self._normalizePosix(value))[1]

    def _pathHasExt(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        value = self._expectStringArg(arguments[0], "path.hasExt", frame, instruction)
        suffix = self._expectStringArg(arguments[1], "path.hasExt", frame, instruction)
        if not suffix:
            return False
        normalizedSuffix = suffix if suffix.startswith(".") else f".{suffix}"
        return posixpath.splitext(self._normalizePosix(value))[1] == normalizedSuffix

    def _fsExists(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        target = self._expectStringArg(arguments[0], "fs.exists", frame, instruction)
        return Path(target).exists()

    def _fsIsFile(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        target = self._expectStringArg(arguments[0], "fs.isFile", frame, instruction)
        return Path(target).is_file()

    def _fsIsDir(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        target = self._expectStringArg(arguments[0], "fs.isDir", frame, instruction)
        return Path(target).is_dir()

    def _fsReadText(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        target = self._expectStringArg(arguments[0], "fs.readText", frame, instruction)
        try:
            return Path(target).read_text(encoding="utf-8")
        except (OSError, UnicodeError, ValueError) as error:
            self._raise_runtime_error(
                frame, instruction, f"fs.readText failed for {target!r}: {error}"
            )

    def _fsWriteText(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        target = self._expectStringArg(arguments[0], "fs.writeText", frame, instruction)
        content = self._expectStringArg(arguments[1], "fs.writeText", frame, instruction)
        try:
            Path(target).write_text(content, encoding="utf-8")
        except (OSError, UnicodeError, ValueError) as error:
            self._raise_runtime_error(
                frame, instruction, f"fs.writeText failed for {target!r}: {error}"
            )
        return None

    def _fsListDir(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        target = self._expectStringArg(arguments[0], "fs.listDir", frame, instruction)
        try:
            entries = sorted(item.name for item in Path(target).iterdir())
        except (OSError, ValueError) as error:
            self._raise_runtime_error(
                frame, instruction, f"fs.listDir failed for {target!r}: {error}"
            )
        return _ArrayObject(entries)

    def _fsMkdir(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        target = self._expectStringArg(arguments[0], "fs.mkdir", frame, instruction)
        try:
            Path(target).mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as error:
            self._raise_runtime_error(
                frame, instruction, f"fs.mkdir failed for {target!r}: {error}"
            )
        return None

    def _fsRemove(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        target = self._expectStringArg(arguments[0], "fs.remove", frame, instruction)
        pathObj = Path(target)
        if not pathObj.exists():
            return False
        if pathObj.is_dir():
            self._raise_runtime_error(
                frame, instruction, f"fs.remove cannot remove directory {target!r}"
            )
        try:
            pathObj.unlink()
        except (OSError, ValueError) as error:
            self._raise_runtime_error(
                frame, instruction, f"fs.remove failed for {target!r}: {error}"
            )
        return True

    def _toJsonValue(
        self, value: object, frame: _Frame, instruction: Instruction
    ) -> object:
        if value is None or type(value) in {bool, int, str}:
            return value
        if type(value) is float:
            if not mathlib.isfinite(value):
                self._raise_runtime_error(
                    frame, instruction, "json.stringify cannot encode non-finite float"
                )
            return value
        if isinstance(value, _ArrayObject):
            return [self._toJsonValue(item, frame, instruction) for item in value.values]
        if isinstance(value, _MapObject):
            return dict(value.values)
        self._raise_runtime_error(
            frame, instruction, "json.stringify received unsupported value"
        )

    def _jsonStringify(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        encoded = self._toJsonValue(arguments[0], frame, instruction)
        return jsonlib.dumps(
            encoded, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
        )

    def _parseJson(
        self, arguments: list[object], name: str, frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        raw = self._expectStringArg(arguments[0], name, frame, instruction)
        try:
            return jsonlib.loads(raw)
        except jsonlib.JSONDecodeError as error:
            self._raise_runtime_error(
                frame, instruction, f"{name} invalid JSON: {error.msg}"
            )

    def _jsonIsValid(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        raw = self._expectStringArg(arguments[0], "json.isValid", frame, instruction)
        try:
            jsonlib.loads(raw)
            return True
        except jsonlib.JSONDecodeError:
            return False

    def _jsonParseString(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        value = self._parseJson(arguments, "json.parseString", frame, instruction)
        if not isinstance(value, str):
            self._raise_runtime_error(
                frame, instruction, "json.parseString expected a JSON string"
            )
        return value

    def _jsonParseInt(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        value = self._parseJson(arguments, "json.parseInt", frame, instruction)
        if type(value) is not int:
            self._raise_runtime_error(
                frame, instruction, "json.parseInt expected a JSON integer"
            )
        return self._checked_int(frame, instruction, value)

    def _jsonParseFloat(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        value = self._parseJson(arguments, "json.parseFloat", frame, instruction)
        if type(value) not in {int, float}:
            self._raise_runtime_error(
                frame, instruction, "json.parseFloat expected a JSON number"
            )
        result = float(value)
        if not mathlib.isfinite(result):
            self._raise_runtime_error(
                frame, instruction, "json.parseFloat value is out of range"
            )
        return result

    def _jsonParseBool(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        value = self._parseJson(arguments, "json.parseBool", frame, instruction)
        if type(value) is not bool:
            self._raise_runtime_error(
                frame, instruction, "json.parseBool expected a JSON boolean"
            )
        return value

    def _jsonParseStringArray(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        value = self._parseJson(arguments, "json.parseStringArray", frame, instruction)
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            self._raise_runtime_error(
                frame, instruction, "json.parseStringArray expected a JSON string array"
            )
        return _ArrayObject(value)

    def _jsonParseIntArray(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        value = self._parseJson(arguments, "json.parseIntArray", frame, instruction)
        if not isinstance(value, list) or not all(type(item) is int for item in value):
            self._raise_runtime_error(
                frame, instruction, "json.parseIntArray expected a JSON integer array"
            )
        return _ArrayObject(
            [self._checked_int(frame, instruction, item) for item in value]
        )

    def _jsonParseMap(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        value = self._parseJson(arguments, "json.parseMap", frame, instruction)
        if not isinstance(value, dict) or not all(
            isinstance(key, str) and (item is None or isinstance(item, str))
            for key, item in value.items()
        ):
            self._raise_runtime_error(
                frame,
                instruction,
                "json.parseMap expected a JSON object with string or null values",
            )
        return _MapObject(dict(value))

    def _compileRegex(
        self, rawPattern: object, name: str, frame: _Frame, instruction: Instruction
    ) -> relib.Pattern[str]:
        pattern = self._expectStringArg(rawPattern, name, frame, instruction)
        try:
            return relib.compile(pattern)
        except relib.error as error:
            self._raise_runtime_error(
                frame, instruction, f"{name} invalid regex: {error}"
            )

    def _regexTest(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        compiled = self._compileRegex(arguments[0], "regex.test", frame, instruction)
        target = self._expectStringArg(arguments[1], "regex.test", frame, instruction)
        return compiled.search(target) is not None

    def _regexMatch(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        compiled = self._compileRegex(arguments[0], "regex.match", frame, instruction)
        target = self._expectStringArg(arguments[1], "regex.match", frame, instruction)
        return compiled.fullmatch(target) is not None

    def _regexFind(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        compiled = self._compileRegex(arguments[0], "regex.find", frame, instruction)
        target = self._expectStringArg(arguments[1], "regex.find", frame, instruction)
        match = compiled.search(target)
        return match.group(0) if match is not None else ""

    def _regexFindAll(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        compiled = self._compileRegex(arguments[0], "regex.findAll", frame, instruction)
        target = self._expectStringArg(arguments[1], "regex.findAll", frame, instruction)
        return _ArrayObject([match.group(0) for match in compiled.finditer(target)])

    def _regexReplace(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 3, frame, instruction)
        compiled = self._compileRegex(arguments[0], "regex.replace", frame, instruction)
        replacement = self._expectStringArg(
            arguments[1], "regex.replace", frame, instruction
        )
        target = self._expectStringArg(arguments[2], "regex.replace", frame, instruction)
        try:
            return compiled.sub(replacement, target)
        except relib.error as error:
            self._raise_runtime_error(
                frame, instruction, f"regex.replace invalid replacement: {error}"
            )

    def _regexSplit(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        compiled = self._compileRegex(arguments[0], "regex.split", frame, instruction)
        target = self._expectStringArg(arguments[1], "regex.split", frame, instruction)
        return _ArrayObject(compiled.split(target))

    def _textTrim(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        return self._expectStringArg(arguments[0], "text.trim", frame, instruction).strip()

    def _textTrimStart(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        return self._expectStringArg(
            arguments[0], "text.trimStart", frame, instruction
        ).lstrip()

    def _textTrimEnd(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        return self._expectStringArg(
            arguments[0], "text.trimEnd", frame, instruction
        ).rstrip()

    def _textUpper(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        return self._expectStringArg(arguments[0], "text.upper", frame, instruction).upper()

    def _textLower(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        return self._expectStringArg(arguments[0], "text.lower", frame, instruction).lower()

    def _textStartsWith(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        value = self._expectStringArg(arguments[0], "text.startsWith", frame, instruction)
        prefix = self._expectStringArg(arguments[1], "text.startsWith", frame, instruction)
        return value.startswith(prefix)

    def _textEndsWith(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        value = self._expectStringArg(arguments[0], "text.endsWith", frame, instruction)
        suffix = self._expectStringArg(arguments[1], "text.endsWith", frame, instruction)
        return value.endswith(suffix)

    def _textContains(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        value = self._expectStringArg(arguments[0], "text.contains", frame, instruction)
        needle = self._expectStringArg(arguments[1], "text.contains", frame, instruction)
        return needle in value

    def _textReplace(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 3, frame, instruction)
        value = self._expectStringArg(arguments[0], "text.replace", frame, instruction)
        old = self._expectStringArg(arguments[1], "text.replace", frame, instruction)
        new = self._expectStringArg(arguments[2], "text.replace", frame, instruction)
        return value.replace(old, new)

    def _textSplit(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        value = self._expectStringArg(arguments[0], "text.split", frame, instruction)
        sep = self._expectStringArg(arguments[1], "text.split", frame, instruction)
        if sep == "":
            self._raise_runtime_error(
                frame, instruction, "text.split separator cannot be empty"
            )
        return _ArrayObject(value.split(sep))

    def _textJoin(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        sep = self._expectStringArg(arguments[0], "text.join", frame, instruction)
        parts = arguments[1]
        if parts is None:
            self._raise_runtime_error(frame, instruction, "text.join cannot use null")
        if not isinstance(parts, _ArrayObject) or not all(
            isinstance(item, str) for item in parts.values
        ):
            self._raise_runtime_error(
                frame, instruction, "text.join expects a string array"
            )
        return sep.join(parts.values)

    def _textRepeat(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        value = self._expectStringArg(arguments[0], "text.repeat", frame, instruction)
        count = arguments[1]
        if type(count) is not int:
            self._raise_runtime_error(
                frame, instruction, "text.repeat expects an int count"
            )
        if count < 0:
            self._raise_runtime_error(
                frame, instruction, "text.repeat count cannot be negative"
            )
        return value * count

    def _timeNow(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return self._checked_int(frame, instruction, int(timelib.time()))

    def _timeNowMs(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return self._checked_int(frame, instruction, timelib.time_ns() // 1_000_000)

    def _timeMonotonicMs(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return self._checked_int(frame, instruction, timelib.monotonic_ns() // 1_000_000)

    def _epochToUtcDatetime(
        self, rawEpoch: object, name: str, frame: _Frame, instruction: Instruction
    ) -> datetimelib.datetime:
        if type(rawEpoch) is not int:
            self._raise_runtime_error(frame, instruction, f"{name} expects an int epoch")
        try:
            return datetimelib.datetime.fromtimestamp(
                rawEpoch, tz=datetimelib.timezone.utc
            )
        except (OSError, OverflowError, ValueError) as error:
            self._raise_runtime_error(
                frame, instruction, f"{name} invalid epoch {rawEpoch}: {error}"
            )

    def _timeFormatUtc(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        dt = self._epochToUtcDatetime(
            arguments[0], "time.formatUtc", frame, instruction
        )
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    def _timeParseIso(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        raw = self._expectStringArg(arguments[0], "time.parseIso", frame, instruction)
        normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        try:
            dt = datetimelib.datetime.fromisoformat(normalized)
        except ValueError as error:
            self._raise_runtime_error(
                frame, instruction, f"time.parseIso invalid timestamp {raw!r}: {error}"
            )
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetimelib.timezone.utc)
        return self._checked_int(frame, instruction, int(dt.timestamp()))

    def _parseIsoDate(
        self, rawValue: object, name: str, frame: _Frame, instruction: Instruction
    ) -> datetimelib.date:
        raw = self._expectStringArg(rawValue, name, frame, instruction)
        if len(raw) != 10:
            self._raise_runtime_error(
                frame, instruction, f"{name} expected ISO date YYYY-MM-DD, got {raw!r}"
            )
        try:
            return datetimelib.date.fromisoformat(raw)
        except ValueError as error:
            self._raise_runtime_error(
                frame, instruction, f"{name} invalid date {raw!r}: {error}"
            )

    def _dateTodayUtc(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 0, frame, instruction)
        return datetimelib.datetime.now(datetimelib.timezone.utc).date().isoformat()

    def _dateFromEpoch(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        dt = self._epochToUtcDatetime(
            arguments[0], "date.fromEpoch", frame, instruction
        )
        return dt.date().isoformat()

    def _dateIsValid(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        raw = self._expectStringArg(arguments[0], "date.isValid", frame, instruction)
        if len(raw) != 10:
            return False
        try:
            datetimelib.date.fromisoformat(raw)
            return True
        except ValueError:
            return False

    def _dateYear(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        return self._parseIsoDate(arguments[0], "date.year", frame, instruction).year

    def _dateMonth(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        return self._parseIsoDate(arguments[0], "date.month", frame, instruction).month

    def _dateDay(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        return self._parseIsoDate(arguments[0], "date.day", frame, instruction).day

    def _dateWeekday(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        return self._parseIsoDate(
            arguments[0], "date.weekday", frame, instruction
        ).weekday()

    def _dateAddDays(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        parsed = self._parseIsoDate(arguments[0], "date.addDays", frame, instruction)
        days = arguments[1]
        if type(days) is not int:
            self._raise_runtime_error(
                frame, instruction, "date.addDays expects an int day offset"
            )
        try:
            return (parsed + datetimelib.timedelta(days=days)).isoformat()
        except OverflowError as error:
            self._raise_runtime_error(
                frame, instruction, f"date.addDays overflow: {error}"
            )

    def _dateDiffDays(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 2, frame, instruction)
        left = self._parseIsoDate(arguments[0], "date.diffDays", frame, instruction)
        right = self._parseIsoDate(arguments[1], "date.diffDays", frame, instruction)
        return self._checked_int(frame, instruction, (left - right).days)

    def _dateIsLeapYear(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        year = arguments[0]
        if type(year) is not int:
            self._raise_runtime_error(
                frame, instruction, "date.isLeapYear expects an int year"
            )
        if not 1 <= year <= 9999:
            self._raise_runtime_error(
                frame, instruction, f"date.isLeapYear year out of range: {year}"
            )
        return calendarlib.isleap(year)

    def _expect_map(
        self,
        value: object,
        name: str,
        frame: _Frame,
        instruction: Instruction,
    ) -> _MapObject:
        if value is None:
            self._raise_runtime_error(frame, instruction, f"{name} cannot use null map")
        if not isinstance(value, _MapObject):
            self._raise_runtime_error(frame, instruction, f"{name} expects a map")
        return value

    def _expect_map_key(
        self,
        value: object,
        name: str,
        frame: _Frame,
        instruction: Instruction,
    ) -> str:
        if value is None:
            self._raise_runtime_error(frame, instruction, f"{name} cannot use null key")
        if not isinstance(value, str):
            self._raise_runtime_error(frame, instruction, f"{name} expects a string key")
        return value

    def _expect_conversion_string(
        self,
        arguments: list[object],
        name: str,
        frame: _Frame,
        instruction: Instruction,
    ) -> str:
        self._expect_native_count(arguments, 1, frame, instruction)
        value = arguments[0]
        if value is None:
            self._raise_runtime_error(frame, instruction, f"{name} cannot convert null")
        if not isinstance(value, str):
            self._raise_runtime_error(frame, instruction, f"{name} expects a string")
        return value

    def _expectIntArg(
        self, value: object, name: str, frame: _Frame, instruction: Instruction
    ) -> int:
        if type(value) is not int:
            self._raise_runtime_error(frame, instruction, f"{name} expects an int")
        return value

    def _expect_native_count(
        self,
        arguments: list[object],
        count: int,
        frame: _Frame,
        instruction: Instruction,
    ) -> None:
        if len(arguments) != count:
            self._raise_runtime_error(
                frame,
                instruction,
                f"native function expected {count} argument(s), got {len(arguments)}",
            )

    def _expect_native_string_arguments(
        self,
        arguments: list[object],
        count: int,
        name: str,
        frame: _Frame,
        instruction: Instruction,
    ) -> list[str]:
        self._expect_native_count(arguments, count, frame, instruction)
        values: list[str] = []
        for value in arguments:
            if not isinstance(value, str):
                self._raise_runtime_error(
                    frame, instruction, f"{name} expects string arguments"
                )
            values.append(value)
        return values

    def _expect_native_float_arguments(
        self,
        arguments: list[object],
        count: int,
        name: str,
        frame: _Frame,
        instruction: Instruction,
    ) -> list[float]:
        self._expect_native_count(arguments, count, frame, instruction)
        values: list[float] = []
        for value in arguments:
            if not isinstance(value, float):
                self._raise_runtime_error(
                    frame, instruction, f"{name} expects float arguments"
                )
            values.append(value)
        return values

    def _expect_native_numeric_pair(
        self,
        arguments: list[object],
        name: str,
        frame: _Frame,
        instruction: Instruction,
    ) -> None:
        self._expect_native_count(arguments, 2, frame, instruction)
        if (
            type(arguments[0]) not in {int, float}
            or type(arguments[0]) is not type(arguments[1])
        ):
            self._raise_runtime_error(
                frame, instruction, f"{name} expects two matching numeric arguments"
            )

    def _binary_operation(
        self,
        frame: _Frame,
        instruction: Instruction,
        left: object,
        right: object,
    ) -> object:
        op = instruction.op
        if op is Op.ADD and isinstance(left, str) and isinstance(right, str):
            return left + right
        if op in {Op.EQUAL, Op.NOT_EQUAL}:
            equal = left == right
            return equal if op is Op.EQUAL else not equal
        if op in {Op.LESS, Op.LESS_EQUAL, Op.GREATER, Op.GREATER_EQUAL}:
            if type(left) is not type(right) or type(left) not in {int, float, str}:
                self._raise_runtime_error(
                    frame, instruction, "comparison operands have incompatible types"
                )
            if op is Op.LESS:
                return left < right
            if op is Op.LESS_EQUAL:
                return left <= right
            if op is Op.GREATER:
                return left > right
            return left >= right
        if type(left) not in {int, float} or type(left) is not type(right):
            self._raise_runtime_error(
                frame, instruction, "arithmetic operands have incompatible types"
            )
        if op is Op.ADD:
            result = left + right
        elif op is Op.SUBTRACT:
            result = left - right
        elif op is Op.MULTIPLY:
            result = left * right
        elif op is Op.DIVIDE:
            if right == 0:
                self._raise_runtime_error(frame, instruction, "division by zero")
            if type(left) is int:
                quotient = abs(left) // abs(right)
                result = -quotient if (left < 0) != (right < 0) else quotient
            else:
                result = left / right
        elif op is Op.MODULO:
            if type(left) is not int:
                self._raise_runtime_error(frame, instruction, "'%' requires integers")
            if right == 0:
                self._raise_runtime_error(frame, instruction, "modulo by zero")
            quotient = abs(left) // abs(right)
            if (left < 0) != (right < 0):
                quotient = -quotient
            result = left - quotient * right
        else:
            self._raise_runtime_error(frame, instruction, "unsupported binary operation")
        if type(result) is int:
            return self._checked_int(frame, instruction, result)
        return result

    def _cast_value(
        self,
        frame: _Frame,
        instruction: Instruction,
        value: object,
        target_type: str,
    ) -> object:
        if target_type == "map" and (
            value is None or isinstance(value, _MapObject)
        ):
            return value
        if self.program is not None and target_type in self.program.class_fields:
            if value is None:
                self._raise_runtime_error(
                    frame, instruction, f"cannot cast null to {target_type!r}"
                )
            if not isinstance(value, _Object):
                self._raise_runtime_error(
                    frame,
                    instruction,
                    f"cannot cast non-object value to {target_type!r}",
                )
            if not self._is_instance_of(value.class_name, target_type):
                self._raise_runtime_error(
                    frame,
                    instruction,
                    f"cannot cast {value.class_name!r} to {target_type!r}",
                )
            return value

        try:
            if target_type == "string":
                return self._display_value(value)
            if target_type == "int":
                if type(value) is int:
                    return self._checked_int(frame, instruction, value)
                if type(value) is float:
                    return self._checked_int(frame, instruction, int(value))
                if type(value) is bool:
                    return int(value)
                if isinstance(value, str) and len(value) == 1:
                    try:
                        return self._checked_int(frame, instruction, int(value, 10))
                    except ValueError:
                        return ord(value)
                if isinstance(value, str):
                    return self._checked_int(frame, instruction, int(value, 10))
            elif target_type == "float":
                if type(value) in {int, float, bool}:
                    converted = float(value)
                elif isinstance(value, str):
                    converted = float(value)
                else:
                    converted = None
                if converted is not None and mathlib.isfinite(converted):
                    return converted
                if converted is not None:
                    self._raise_runtime_error(
                        frame, instruction, "float cast range error"
                    )
            elif target_type == "bool":
                if type(value) is bool:
                    return value
                if type(value) in {int, float}:
                    return value != 0
                if isinstance(value, str):
                    normalized = value.lower()
                    if normalized in {"true", "false"}:
                        return normalized == "true"
            elif target_type == "char":
                if isinstance(value, str):
                    if len(value) == 1:
                        return value
                    self._raise_runtime_error(
                        frame, instruction, "char cast requires exactly one character"
                    )
                if type(value) in {int, float}:
                    codepoint = int(value)
                    if 0 <= codepoint <= 0x10FFFF and not 0xD800 <= codepoint <= 0xDFFF:
                        return chr(codepoint)
                    self._raise_runtime_error(
                        frame, instruction, "char cast value is out of range"
                    )
        except (ValueError, OverflowError):
            self._raise_runtime_error(
                frame,
                instruction,
                f"cannot cast {self._display_value(value)!r} to {target_type!r}",
            )
        self._raise_runtime_error(
            frame,
            instruction,
            f"cannot cast {self._display_value(value)!r} to {target_type!r}",
        )

    def _is_instance_of(self, actual_type: str, target_type: str) -> bool:
        if self.program is None:
            return False
        current: str | None = actual_type
        while current is not None:
            if current == target_type:
                return True
            current = self.program.class_parents.get(current)
        return False

    def _checked_int(
        self, frame: _Frame, instruction: Instruction, value: int
    ) -> int:
        if not _INT_MIN <= value <= _INT_MAX:
            self._raise_runtime_error(
                frame, instruction, "signed 64-bit integer overflow"
            )
        return value

    def _display_value(self, value: object) -> str:
        if value is None:
            return "null"
        if type(value) is bool:
            return "true" if value else "false"
        if isinstance(value, _CharArrayObject):
            return "[" + ", ".join(
                f"'{item}'" for item in value.values
            ) + "]"
        if isinstance(value, _TensorObject):
            return "{" + ", ".join(str(item) for item in value.values) + "}"
        if isinstance(value, _MapObject):
            return "{" + ", ".join(
                f"{key!r}: {self._display_value(item)}"
                for key, item in value.values.items()
            ) + "}"
        if isinstance(value, _ArrayObject):
            return "[" + ", ".join(
                self._display_value(item) for item in value.values
            ) + "]"
        if isinstance(value, _GuiWindowObject):
            return f"window#{value.window_id} ({value.title!r}, {len(value.widgets)} widget(s))"
        if isinstance(value, _GuiWidgetObject):
            return f"widget#{value.widget_id} ({value.kind})"
        if isinstance(value, _Object):
            fields = ", ".join(
                f"{name}: {self._display_value(item)}"
                for name, item in value.fields.items()
            )
            return f"{value.class_name}{{{fields}}}"
        return str(value)

    def _default_field_value(self, type_name: str) -> object:
        if type_name.endswith("[]"):
            return None
        if type_name == "map":
            return None
        if self.program is not None and type_name in self.program.class_fields:
            return None
        return {
            "int": 0,
            "float": 0.0,
            "bool": False,
            "char": "\0",
            "string": "",
        }.get(type_name, _UNINITIALIZED)

    def _default_array_value(self, element_type: str) -> object:
        if element_type in {"string", "map"} or (
            self.program is not None
            and element_type in self.program.class_fields
        ):
            return None
        return {
            "int": 0,
            "float": 0.0,
            "bool": False,
            "char": "\0",
        }[element_type]

    def _object_get(
        self,
        frame: _Frame,
        instruction: Instruction,
        instance: object,
        field_name: str,
    ) -> object:
        if not isinstance(instance, _Object):
            message = (
                f"cannot access field {field_name!r} on null"
                if instance is None
                else "field access target is not an object"
            )
            self._raise_runtime_error(
                frame, instruction, message
            )
        if field_name not in instance.fields:
            self._raise_runtime_error(
                frame,
                instruction,
                f"class {instance.class_name!r} has no field {field_name!r}",
            )
        value = instance.fields[field_name]
        if value is _UNINITIALIZED:
            self._raise_runtime_error(
                frame, instruction, f"field {field_name!r} is uninitialized"
            )
        return value

    def _object_set(
        self,
        frame: _Frame,
        instruction: Instruction,
        instance: object,
        field_name: str,
        value: object,
    ) -> None:
        if not isinstance(instance, _Object):
            message = (
                f"cannot assign field {field_name!r} on null"
                if instance is None
                else "field assignment target is not an object"
            )
            self._raise_runtime_error(
                frame, instruction, message
            )
        if field_name not in instance.fields:
            self._raise_runtime_error(
                frame,
                instruction,
                f"class {instance.class_name!r} has no field {field_name!r}",
            )
        instance.fields[field_name] = value

    def _array_get(
        self,
        frame: _Frame,
        instruction: Instruction,
        array: object,
        index: object,
    ) -> object:
        if isinstance(array, str):
            if type(index) is not int:
                self._raise_runtime_error(frame, instruction, "string index must be an int")
            if index < 0 or index >= len(array):
                self._raise_runtime_error(
                    frame,
                    instruction,
                    f"string index {index} out of bounds for length {len(array)}",
                )
            return array[index]
        if not isinstance(array, _ArrayObject):
            message = (
                "cannot index null"
                if array is None
                else "index target is not an array"
            )
            self._raise_runtime_error(frame, instruction, message)
        if type(index) is not int:
            self._raise_runtime_error(frame, instruction, "array index must be an int")
        if index < 0 or index >= len(array.values):
            self._raise_runtime_error(
                frame,
                instruction,
                f"array index {index} out of bounds for length {len(array.values)}",
            )
        return array.values[index]

    def _array_set(
        self,
        frame: _Frame,
        instruction: Instruction,
        array: object,
        index: object,
        value: object,
    ) -> None:
        if isinstance(array, str):
            self._raise_runtime_error(
                frame, instruction, "cannot modify characters in a string"
            )
        if not isinstance(array, _ArrayObject):
            message = (
                "cannot index null"
                if array is None
                else "index target is not an array"
            )
            self._raise_runtime_error(frame, instruction, message)
        if type(index) is not int:
            self._raise_runtime_error(frame, instruction, "array index must be an int")
        if index < 0 or index >= len(array.values):
            self._raise_runtime_error(
                frame,
                instruction,
                f"array index {index} out of bounds for length {len(array.values)}",
            )
        array.values[index] = value

    def _pop(self, frame: _Frame, instruction: Instruction) -> object:
        if not self.stack:
            self._raise_runtime_error(frame, instruction, "operand stack underflow")
        return self.stack.pop()

    def _integer_operand(self, frame: _Frame, instruction: Instruction) -> int:
        if not isinstance(instruction.operand, int):
            self._raise_runtime_error(frame, instruction, "expected integer operand")
        return instruction.operand

    def _string_operand(self, frame: _Frame, instruction: Instruction) -> str:
        if not isinstance(instruction.operand, str):
            self._raise_runtime_error(frame, instruction, "expected string operand")
        return instruction.operand

    def _jump_target(self, frame: _Frame, instruction: Instruction) -> int:
        target = self._integer_operand(frame, instruction)
        if target < 0 or target >= len(frame.chunk.instructions):
            self._raise_runtime_error(frame, instruction, "jump target out of range")
        return target

    def _raise_runtime_error(
        self,
        frame: _Frame,
        instruction: Instruction | None,
        message: str,
    ) -> None:
        raise LuminaRuntimeError(
            message,
            frame.chunk.name,
            instruction.line if instruction is not None else None,
            instruction.column if instruction is not None else None,
            instruction.end_line if instruction is not None else None,
            instruction.end_column if instruction is not None else None,
        )


def run(program: BytecodeProgram, stdin: TextIO | None = None, stdout: TextIO | None = None) -> object:
    return VirtualMachine(stdin=stdin, stdout=stdout).run(program)
