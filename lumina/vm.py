from __future__ import annotations

import math as mathlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TextIO

from lumina.bytecode import BytecodeProgram, CodeChunk, Instruction, Op

_INT_MIN = -(2**63)
_INT_MAX = 2**63 - 1
_UNINITIALIZED = object()


class LuminaRuntimeError(Exception):
    def __init__(
        self,
        message: str,
        function_name: str,
        line: int | None,
        column: int | None,
    ) -> None:
        self.message = message
        self.function_name = function_name
        self.line = line
        self.column = column
        location = f"{line}:{column}: " if line is not None and column is not None else ""
        super().__init__(f"{location}runtime error in {function_name}: {message}")


@dataclass
class _Frame:
    chunk: CodeChunk
    instruction_pointer: int
    locals: list[object]
    stack_base: int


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
        self.module_functions: dict[tuple[str, str], NativeFunction] = {
            ("math", "abs"): self._math_abs,
            ("math", "min"): self._math_min,
            ("math", "max"): self._math_max,
            ("math", "pow"): self._math_pow,
            ("math", "sqrt"): self._math_sqrt,
            ("io", "readFile"): self._io_read_file,
            ("io", "writeFile"): self._io_write_file,
            ("string", "len"): self._string_len,
            ("string", "substr"): self._string_substr,
            ("string", "concat"): self._string_concat,
            ("string", "toInt"): self._string_to_int,
            ("string", "toString"): self._string_to_string,
        }

    def run(self, program: BytecodeProgram) -> object:
        self.program = program
        self.globals = [_UNINITIALIZED for _ in program.global_names]
        self.stack = []
        self.frames = []
        self.last_result = None
        self._execute_chunk(program.initializer, [])

        main = program.functions.get("main")
        if main is None:
            raise LuminaRuntimeError("program has no 'main' function", "<program>", None, None)
        if main.parameter_count != 0:
            raise LuminaRuntimeError(
                "'main' must not have parameters", "main", None, None
            )
        return self._execute_chunk(main, [])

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
            self._execute_instruction()
        return self.last_result

    def _execute_instruction(self) -> None:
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
        if op in {Op.LOAD_LOCAL, Op.STORE_LOCAL}:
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
            else:
                frame.locals[slot] = self._pop(frame, instruction)
            return
        if op in {Op.LOAD_GLOBAL, Op.STORE_GLOBAL}:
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

        if name == "print":
            rendered = " ".join(self._display_value(value) for value in arguments)
            self.stdout.write(rendered + "\n")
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
        locals_values = [_UNINITIALIZED for _ in range(chunk.local_count)]
        locals_values[:argument_count] = arguments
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

    def _string_len(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        values = self._expect_native_string_arguments(
            arguments, 1, "string.len", frame, instruction
        )
        return self._checked_int(frame, instruction, len(values[0]))

    def _string_substr(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        if len(arguments) != 3:
            self._raise_runtime_error(
                frame, instruction, "string.substr expects 3 arguments"
            )
        value, start, length = arguments
        if (
            not isinstance(value, str)
            or type(start) is not int
            or type(length) is not int
        ):
            self._raise_runtime_error(
                frame, instruction, "string.substr expects (string, int, int)"
            )
        if start < 0 or length < 0 or start + length > len(value):
            self._raise_runtime_error(
                frame, instruction, "string.substr range is out of bounds"
            )
        return value[start : start + length]

    def _string_concat(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        values = self._expect_native_string_arguments(
            arguments, 2, "string.concat", frame, instruction
        )
        return values[0] + values[1]

    def _string_to_int(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        values = self._expect_native_string_arguments(
            arguments, 1, "string.toInt", frame, instruction
        )
        value = values[0]
        try:
            converted = int(value, 10)
        except ValueError:
            self._raise_runtime_error(
                frame, instruction, f"string.toInt cannot convert {value!r}"
            )
        return self._checked_int(frame, instruction, converted)

    def _string_to_string(
        self, arguments: list[object], frame: _Frame, instruction: Instruction
    ) -> object:
        self._expect_native_count(arguments, 1, frame, instruction)
        return self._display_value(arguments[0])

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
        return str(value)

    def _pop(self, frame: _Frame, instruction: Instruction) -> object:
        if not self.stack:
            self._raise_runtime_error(frame, instruction, "operand stack underflow")
        return self.stack.pop()

    def _integer_operand(self, frame: _Frame, instruction: Instruction) -> int:
        if not isinstance(instruction.operand, int):
            self._raise_runtime_error(frame, instruction, "expected integer operand")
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
        )


def run(program: BytecodeProgram, stdin: TextIO | None = None, stdout: TextIO | None = None) -> object:
    return VirtualMachine(stdin=stdin, stdout=stdout).run(program)
