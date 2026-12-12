from __future__ import annotations

from pathlib import Path


def format_diagnostic(path: Path, source: str, error: object) -> str:
    message = str(getattr(error, "message", error))
    code = getattr(error, "code", None)
    line = getattr(error, "line", None)
    column = getattr(error, "column", None)
    label = f"error[{code}]" if code is not None else "error"
    if line is None or column is None:
        return f"{path}: {label}: {message}"
    header = f"{path}:{line}:{column}: {label}: {message}"
    source_lines = source.splitlines()
    if line < 1 or line > len(source_lines):
        return header
    source_line = source_lines[line - 1]
    start = max(0, column - 1)
    end_line = getattr(error, "end_line", line)
    end_column = getattr(error, "end_column", column + 1)
    end = (
        len(source_line)
        if end_line != line
        else min(len(source_line), max(start + 1, end_column - 1))
    )
    prefix = source_line[:start].expandtabs(4)
    span = source_line[start:end].expandtabs(4)
    gutter = str(line)
    marker = " " * (len(gutter) + 3 + len(prefix)) + "^" * max(1, len(span))
    return f"{header}\n{gutter} | {source_line.expandtabs(4)}\n{marker}"
