<p align="center">
  <img src="assets/lumina-logo.png" alt="Lumina language logo" width="520">
</p>

# Lumina v0.1

Lumina is an early, statically typed procedural language. The current Python
implementation includes a lexer, parser, semantic analyzer, bytecode compiler,
stack-based VM, and command-line runner. It does not include object-oriented
features.

## Types

Declarations and function parameters use explicit types:

`int`, `float`, `bool`, `char`, `string`, and `void` (function returns only).

## Run a program

Run from the project directory with Python 3.10 or later:

```powershell
python -m lumina examples\factorial.lum
```

To install the `lumina` command:

```powershell
python -m pip install -e .
lumina examples\factorial.lum
```

The CLI also supports `--tokens`, `--ast`, and `--bytecode` for inspecting a
`.lum` file. Built-in `math`, `io`, and `string` modules require top-level
imports, such as `import math;`.

Run the test suite with:

```powershell
python -B -m unittest discover -s tests -v
```
