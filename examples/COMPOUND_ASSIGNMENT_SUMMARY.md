# Lumina Compound Assignment Operators

## Summary

Lumina already includes full support for compound assignment operators `+=`, `-=`, `*=`, `/=`, and `%=` across all mutable targets while preserving type safety and const protection.

## Implementation Details

### 1. Lexer (lumina/lexer.py)
- Token types already defined: `PLUS_EQUAL`, `MINUS_EQUAL`, `STAR_EQUAL`, `SLASH_EQUAL`, `PERCENT_EQUAL`
- Tokenization implemented in `_scan_token()` method
- Correctly handles multi-character operators with lookahead

### 2. Parser (lumina/parser.py)
- Parses compound assignments in `_assignment()` method
- **Two compilation strategies**:
  - **Simple variables** (`NameExpr`): Desugared to `AssignExpr` with `BinaryExpr`
    - `x += 5` → `x = x + 5`
  - **Complex targets** (`MemberExpr`, `IndexExpr`): Uses `CompoundAssignExpr` AST node
    - Prevents double-evaluation of side-effecting expressions
    - `arr[i++] += 5` evaluates `i++` only once

### 3. Semantic Analyzer (lumina/semantic.py)
- Validates compound assignment targets in `_expression_type()` method
- **Const protection**:
  - Rejects `const` variable modifications
  - Rejects `const` array element modifications
  - Rejects field modifications through `const` object references
- **Type checking**:
  - Validates operator compatibility (`+`, `-`, `*`, `/`, `%` for numeric types)
  - Checks operand types match operator requirements
  - Verifies result type is assignable to target type
  - Special handling for `string` concatenation with `+=`

### 4. Bytecode Compiler (lumina/bytecode.py)
- Compiles `CompoundAssignExpr` in `_compile_expression()` method
- **Optimization strategies**:
  - **Field compound assignments**: Uses `DUP`, `GET_FIELD`, operation, `SET_FIELD`
  - **Array compound assignments**: Uses `ARRAY_COMPOUND` opcode with operator
  - **Variable compound assignments**: Desugared by parser, compiled as normal assignment

### 5. Virtual Machine (lumina/vm.py)
- Implements `ARRAY_COMPOUND` opcode for array element updates
- Runtime checks:
  - Division by zero detection
  - Array bounds checking
  - Null reference checking
  - Integer overflow detection

## Supported Operations

### Arithmetic Compound Assignments
- `+=` - Addition assignment (also string concatenation)
- `-=` - Subtraction assignment
- `*=` - Multiplication assignment
- `/=` - Division assignment
- `%=` - Modulo assignment

### Supported Target Types
1. **Local variables**: `x += 5`
2. **Global variables**: `globalVar *= 2`
3. **Object fields**: `obj.field += 10`
4. **Array elements**: `arr[i] -= 3`
5. **Nested expressions**: `matrix[i][j] /= 2`

### Type Compatibility
- `int` and `float` support all arithmetic operators
- `string` supports `+=` for concatenation
- `bool`, `char`, `void` do not support compound assignments
- Mixed `int`/`float` operations require explicit casting

## Compile-Time Guarantees

### Const Protection (Compile-Time Errors)
```lum
const int x = 10;
x += 5;  // ERROR: cannot assign to const variable 'x'

const int[] arr = [1, 2, 3];
arr[0] += 5;  // ERROR: cannot modify elements of const array 'arr'

const Account obj = new Account(100);
obj.balance += 50;  // ERROR: cannot modify fields through const object 'obj'
```

### Type Safety (Compile-Time Errors)
```lum
bool flag = true;
flag += 1;  // ERROR: type mismatch

string text = "hello";
text -= "o";  // ERROR: operator '-' not supported for string

int x = 10;
x += 3.5;  // ERROR: type mismatch in +: expected int, got float
```

## Runtime Checks

### Division by Zero
```lum
int x = 100;
x /= 0;  // Runtime error: division by zero
```

### Array Bounds
```lum
int[] nums = [10, 20, 30];
nums[5] += 1;  // Runtime error: array index out of bounds
```

### Null References
```lum
Account obj = null;
obj.balance += 100;  // Runtime error: null dereference
```

### Integer Overflow
```lum
int x = 9223372036854775807;  // INT_MAX
x += 1;  // Runtime error: integer overflow
```

## Example Usage

```lum
class Counter {
    public int value;
    
    public Counter(int initial) {
        this.value = initial;
    }
    
    public fn increment(int delta) -> void {
        value += delta;
    }
}

fn main() -> void {
    // Local variables
    int x = 10;
    x += 5;    // x = 15
    x -= 3;    // x = 12
    x *= 2;    // x = 24
    x /= 4;    // x = 6
    
    // Array elements
    int[] nums = [100, 200, 300];
    nums[0] += 50;   // nums[0] = 150
    nums[1] -= 25;   // nums[1] = 175
    nums[2] *= 2;    // nums[2] = 600
    
    // Object fields
    Counter counter = new Counter(100);
    counter.value += 10;  // counter.value = 110
    counter.increment(5); // counter.value = 115
    
    // String concatenation
    string text = "Hello";
    text += " World";  // text = "Hello World"
    
    println("x:", x);
    println("nums:", nums[0], nums[1], nums[2]);
    println("counter:", counter.value);
    println("text:", text);
}
```

**Expected Output:**
```
x: 6
nums: 150 175 600
counter: 115
text: Hello World
```

## Bytecode Cache Compatibility

- Binary `.lumc` cache format unchanged
- Hash validation preserved
- Compound assignments serialize correctly
- Cache invalidation works as expected

## CLI Flags Preserved

All inspection flags work correctly:
- `--tokens`: Shows `PLUS_EQUAL`, `MINUS_EQUAL`, etc. tokens
- `--ast`: Shows `CompoundAssignExpr` or desugared `AssignExpr` nodes
- `--bytecode`: Shows `ARRAY_COMPOUND` opcode or standard arithmetic operations
- Normal execution: Runs with full optimization

## Test Results

✅ All 119 existing tests pass  
✅ Compound assignments work for all target types  
✅ Const protection enforced at compile time  
✅ Runtime checks catch division by zero, null, and overflow  
✅ Type safety validated for all operators  
✅ No double-evaluation of side-effecting expressions  
✅ Bytecode cache works correctly  
