# Lumina regex and timedate Module Extension

## Summary

Extended Lumina compiler with enhanced standard modules:
- **`regex`**: Combined regex pattern matching and text manipulation (expanded from pattern-only)
- **`timedate`**: Combined timestamp/epoch handling and date operations

## Changes Made

### 1. Module Registry (lumina/modules.py)
- Added `timedate` to `_BUILTIN_MODULES` set
- Kept `regex` module (expanded functionality)

### 2. Semantic Analyzer (lumina/semantic.py)
- Added `timedate` to `_MODULE_NAMES` set
- Registered function signatures in `_MODULE_SIGNATURES` dict:
  - `regex`: 18 functions (expanded from 6 to include text operations)
  - `timedate`: 15 functions (time + date operations)

### 3. Bytecode Compiler (lumina/bytecode.py)
- Added `timedate` to module name check for CALL_MODULE dispatch
- `regex` already present, now handles expanded function set

### 4. Virtual Machine (lumina/vm.py)
- Registered expanded `regex` module function handlers
- Registered `timedate` module function handlers
- Both modules reuse existing implementations from prior modules

## Module Functions

### regex Module (Expanded)
Pattern matching (original):
- `test(pattern: string, text: string) -> bool`
- `match(pattern: string, text: string) -> bool`
- `find(pattern: string, text: string) -> string`
- `findAll(pattern: string, text: string) -> string[]`
- `replace(pattern: string, replacement: string, text: string) -> string`
- `split(pattern: string, text: string) -> string[]`

Text manipulation (newly added):
- `trim(text: string) -> string`
- `trimStart(text: string) -> string`
- `trimEnd(text: string) -> string`
- `upper(text: string) -> string`
- `lower(text: string) -> string`
- `startsWith(text: string, prefix: string) -> bool`
- `endsWith(text: string, suffix: string) -> bool`
- `contains(text: string, needle: string) -> bool`
- `literalReplace(text: string, old: string, new: string) -> string`
- `literalSplit(text: string, sep: string) -> string[]`
- `join(sep: string, parts: string[]) -> string`
- `repeat(text: string, count: int) -> string`

### timedate Module
Time operations:
- `now() -> int` (epoch seconds)
- `nowMs() -> int` (epoch milliseconds)
- `monotonicMs() -> int` (monotonic milliseconds)
- `formatUtc(epoch: int) -> string` (ISO 8601)
- `parseIso(timestamp: string) -> int` (to epoch)

Date operations:
- `todayUtc() -> string` (YYYY-MM-DD)
- `fromEpoch(epoch: int) -> string` (YYYY-MM-DD)
- `isValidDate(date: string) -> bool`
- `year(date: string) -> int`
- `month(date: string) -> int`
- `day(date: string) -> int`
- `weekday(date: string) -> int` (0=Monday, 6=Sunday)
- `addDays(date: string, days: int) -> string`
- `diffDays(date1: string, date2: string) -> int`
- `isLeapYear(year: int) -> bool`

## Runtime Behavior

### Error Handling
- Invalid regex patterns: Clear runtime error with pattern details
- Null string/pattern inputs: Runtime error naming the function
- Malformed date strings: Runtime error with ISO format expectation
- Out of range values: Checked and reported with context

### Type Safety
- Explicit `import` statements required before use
- All parameters and returns use explicit static types
- Works with `const` bindings (read-only operations)
- Compatible with `del` cleanup (non-const variables only)

### Module Distinctness
- `string` primitive type keyword remains distinct
- `String` imported module namespace remains distinct
- `regex` now combines pattern matching and text manipulation
- `timedate` combines timestamp and date operations

## Test Results

All existing tests pass: 119/119 OK

Demonstrated:
- Pattern matching with regex operations
- Text transformations (case, trim, split, join, repeat)
- Timestamp formatting and parsing
- Date component extraction and arithmetic
- Const binding compatibility
- Variable cleanup with del
- Runtime error handling
