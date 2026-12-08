from __future__ import annotations

import os
import sys
from typing import TextIO

_ENABLED: bool | None = None

_CODES: dict[str, str] = {
    "reset":   "\033[0m",
    "bold":    "\033[1m",
    "red":     "\033[31m",
    "green":   "\033[32m",
    "yellow":  "\033[33m",
    "blue":    "\033[34m",
    "magenta": "\033[35m",
    "cyan":    "\033[36m",
    "white":   "\033[37m",
}


def _enable_windows_ansi() -> bool:
    if sys.platform != "win32":
        return False
    enabled = False
    try:
        import ctypes
        import ctypes.wintypes
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        for std_handle in (-10, -11, -12):
            handle = kernel32.GetStdHandle(std_handle)
            mode = ctypes.wintypes.DWORD()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                enabled = bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
    except Exception:
        pass
    if not enabled:
        try:
            os.system("")
            enabled = True
        except Exception:
            pass
    return enabled


def _is_tty(stream: TextIO | None = None) -> bool:
    if stream is not None:
        return bool(getattr(stream, "isatty", lambda: False)())
    return any(
        bool(getattr(output, "isatty", lambda: False)())
        for output in (sys.stdout, sys.stderr)
    )


def init(force: bool | None = None, stream: TextIO | None = None) -> None:
    global _ENABLED
    if force is not None:
        _ENABLED = force
        if _ENABLED:
            _enable_windows_ansi()
        return
    if _ENABLED is not None:
        return
    if "NO_COLOR" in os.environ:
        _ENABLED = False
        return
    force_color = os.environ.get("FORCE_COLOR")
    if force_color is not None:
        _ENABLED = force_color != "0"
        if _ENABLED:
            _enable_windows_ansi()
        return
    if os.environ.get("TERM", "").lower() == "dumb":
        _ENABLED = False
        return
    _ENABLED = _is_tty(stream)
    if _ENABLED:
        _enable_windows_ansi()


def _is_enabled() -> bool:
    if _ENABLED is None:
        init()
    return bool(_ENABLED)


def colorize(text: str, *names: str) -> str:
    if not _is_enabled():
        return text
    prefix = "".join(_CODES[n] for n in names if n in _CODES)
    return f"{prefix}{text}{_CODES['reset']}"


def styled(text: str, color: str, bold: bool = False) -> str:
    if not _is_enabled():
        return text
    parts = ([_CODES["bold"]] if bold else []) + [_CODES.get(color, "")]
    return "".join(parts) + text + _CODES["reset"]


def strip_color(text: str) -> str:
    import re
    return re.sub(r"\033\[[0-9;]*m", "", text)
