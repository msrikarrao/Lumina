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
    if source.endswith("\n") or source.endswith("\r"):
        source_lines.append("")
    if line < 1 or line > len(source_lines):
        return header
    source_line = source_lines[line - 1]
    start = max(0, column - 1)
    raw_end_line = getattr(error, "end_line", None)
    raw_end_column = getattr(error, "end_column", None)
    end_line = line if raw_end_line is None else raw_end_line
    end_column = column + 1 if raw_end_column is None else raw_end_column
    end = (
        len(source_line)
        if end_line != line
        else min(len(source_line), max(start + 1, end_column - 1))
    )
    prefix = source_line[:start].expandtabs(4)
    expanded_end = len(source_line[:end].expandtabs(4))
    span_width = max(1, expanded_end - len(prefix))
    gutter = str(line)
    marker = " " * (len(gutter) + 3 + len(prefix)) + "^" * span_width
    return f"{header}\n{gutter} | {source_line.expandtabs(4)}\n{marker}"
