<p align="center">
  <img src="assets/lumina-logo.png" alt="Lumina language logo" width="520">
</p>

# Lumina v0.1

Lumina is an early, statically typed procedural language. The current Python
implementation includes a lexer, parser, semantic analyzer, bytecode compiler,
stack-based VM, and command-line runner. It supports procedural code and
single-dimensional typed arrays, plus classes with single inheritance.

## Types

Declarations and function parameters use explicit types:

`int`, `float`, `bool`, `char`, `string`, and `void` (function returns only).
Array types append `[]` to a non-void type, for example `int[]` or
`string[]`. Nested and `void[]` arrays are not supported. Array literals infer
their element type, while empty literals require a declared, parameter, or
return type such as `int[] values = [];`. Read and assign elements with
`values[index]`; indices must be `int` and out-of-range access is a runtime
error. A `const` array binding cannot be reassigned or mutated through that
binding. Arrays share their backing storage when assigned, passed to a function,
or returned.

The `collections` module provides the opaque `map` type, whose keys and values
are strings. Import `collections` before using `map`; `const` map bindings
cannot be deleted or mutated through that binding.

Strings also support read-only character indexing with `text[index]`, which
returns a `char`. String character values cannot be assigned or mutated.

Array helpers such as `array.len(values)`, `array.get(...)`, and `array.set(...)`
are available without importing `array`.
Use `i++` and `i--` to increment or decrement an `int` or `float` variable by
one, and `value += amount`, `value -= amount`, `value *= amount`,
`value /= amount`, or `value %= amount` as shorthand for arithmetic assignment.

Use `del name;` to clear a mutable variable binding. Reads or writes after
deletion are compile-time errors until the name is declared again in that
scope. `const` variables cannot be deleted.

`switch (value) { case constant: ... default: ... }` selects a case using
matching comparable types and compile-time constant labels. Cases fall through
in source order; `break;` exits the nearest loop or switch.

Conditional expressions use `condition ? trueExpr : falseExpr`. The condition
must be `bool`; branches must have compatible types. Class branches use their
nearest common superclass, and `null` is compatible with reference types. The
operator is lower precedence than `||`, right-associative, and
evaluates only the selected branch.

Explicit primitive casts use the target type as a call, for example
`int(value)` or `string(code)`. Use `cast<Derived>(base)` for class casts.
Primitive casts are checked for compatible types, integer/character range
errors are reported at runtime, and class casts are allowed only between
related classes. A class cast of `null` is a runtime error.

## Classes

Classes support public/private fields and methods, constructors named after the
class, and single inheritance. Instance methods use `fn`, fields are explicitly
typed, and constructors call parent constructors with `super(...)`:

```lum
class Account {
    private int balance;
    public string owner;

    public Account(string owner, int balance) {
        this.owner = owner;
        this.balance = balance;
    }

    public fn deposit(int amount) -> void {
        balance += amount;
    }

    public fn getBalance() -> int {
        return balance;
    }
}

class PremiumAccount extends Account {
    public PremiumAccount(string owner, int balance) {
        super(owner, balance);
    }

    public fn getBaseBalance() -> int {
        return super.getBalance();
    }
}

fn main() -> void {
    PremiumAccount account = new PremiumAccount("Ada", 10);
    account.deposit(5);
    println(account.owner, account.getBaseBalance());
}
```

Members require explicit visibility. Private members are accessible only from
their declaring class; public members are available on instances. Objects are
reference values, and `const` prevents rebinding or direct field mutation
through that binding. A class without a constructor has an implicit
zero-argument constructor. The explicit `this` expression is available only in
constructors. Methods can refer to their own fields and call their own methods
without a `this.` prefix. Class-typed variables, fields, parameters, and return
values may contain `null`; class references compare with `null`, and class-typed
fields default to `null`. Dereferencing a null reference is a runtime error.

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

## VS Code syntax highlighting

The `vscode-lumina` folder contains a local VS Code language extension for
`.lum` files, including syntax highlighting, colored variable names with
distinctly colored const variables when the Lumina Theme is selected, green
module names in import statements, and comment/bracket support.
Package and install it from the project directory:

```powershell
Push-Location vscode-lumina
npx --yes @vscode/vsce package
Pop-Location
code --install-extension vscode-lumina\lumina-language-0.1.2.vsix
```

Reload VS Code, then open a `.lum` file. The editor theme determines the exact
colors.

The CLI also supports `--tokens`, `--ast`, and `--bytecode` for inspecting a
`.lum` file. Normal runs cache compiled bytecode in a neighboring `.lumc` file;
the cache is refreshed when the source or any imported `.lum` file changes.
Run `lumina` or `lumina --repl` without a source path to start the interactive
REPL. Bindings and imported modules remain available across submissions.
Built-in `math`, `io`, `String`, `array`, `collections`, and `convert` modules
require top-level imports, such as `import math;`. The `String` namespace is
distinct from the `string` type keyword. `collections` provides `create`,
`create`/`mapNew`, `put`/`mapPut`, `get`/`mapGet`,
`containsKey`/`mapHas`, `remove`/`mapRemove`, and `size`/`mapSize`;
`convert` provides `parseInt`, `parseFloat`, `parseBool`, and `format`.
Local modules can be imported with `import helpers;` to load `helpers.lum`
beside the importing file, or with a relative path such as
`import "shared/helpers.lum";`. Imported functions, constants, and classes are
accessed through the module name (for example `helpers.calculate()` or
`helpers.Limit`); circular imports are rejected.

`print(...)` writes its arguments on the current line without adding a newline.
Use `println(...)` to append a newline; it also accepts zero arguments to end
the current line.

Run the test suite with:

```powershell
python -B -m unittest discover -s tests -v
```
