# Node Type Mapping -- tree-sitter AST Nodes Used by Stage 3

This document records the **exact tree-sitter node types** that
`chunk_extractor.py` treats as function, class, and method definitions for
each supported language.

All mappings were **verified against actual parsed output** from
`tree-sitter 0.25.2` with `tree-sitter-python 0.25.0`,
`tree-sitter-javascript 0.25.0`, and `tree-sitter-typescript 0.23.2`.

---

## Python

| Chunk type | tree-sitter node type(s) | Notes |
|------------|--------------------------|-------|
| **function** | `function_definition` | Includes `async def`. Top-level only. |
| **class** | `class_definition` | Entire class body is one chunk. |
| **method** | `function_definition` *(nested inside `class_definition` > `block`)* | Same node type as functions; distinguished by being a child of a class. |
| *(decorator wrapper)* | `decorated_definition` | Wraps a `function_definition` or `class_definition`. The extractor unwraps it but uses the `decorated_definition` span so decorator lines are included in `source_code`. |

### Python docstrings

Extracted from the **first `expression_statement` > `string`** node inside
the function/class `block`.

---

## JavaScript

| Chunk type | tree-sitter node type(s) | Notes |
|------------|--------------------------|-------|
| **function** | `function_declaration` | Top-level named functions (including `async`). |
| **function** *(arrow)* | `arrow_function` inside `variable_declarator` inside `lexical_declaration` | e.g. `const f = (x) => x * 2;`. The full `lexical_declaration` is used as the chunk span. |
| **class** | `class_declaration` | Entire class body is one chunk. |
| **method** | `method_definition` *(inside `class_body`)* | Includes `constructor`, getters, setters. |

### JavaScript "docstrings"

Since JS has no language-level docstrings, the extractor looks for
**contiguous `comment` siblings immediately preceding** the definition
node.  This catches JSDoc-style `/** ... */` blocks and `//` line
comments.

### export_statement

Functions and classes wrapped in `export_statement` (e.g.
`export function foo() {}`) are handled by looking inside the
`export_statement` node's children.

---

## TypeScript

| Chunk type | tree-sitter node type(s) | Notes |
|------------|--------------------------|-------|
| **function** | `function_declaration` | Same as JS. Includes `async`. |
| **function** *(arrow)* | `arrow_function` inside `variable_declarator` inside `lexical_declaration` | Same as JS. |
| **class** | `class_declaration` | Class name is a `type_identifier` (not `identifier`). |
| **method** | `method_definition` *(inside `class_body`)* | Same as JS. |

### TypeScript "docstrings"

Same preceding-comment strategy as JavaScript.

### TSX (.tsx files)

`.tsx` files are parsed with `tree_sitter_typescript.language_tsx()`, which
is a superset of the TypeScript grammar.  The same node types apply.

---

## Visual summary

```
Python:
  module
    ├── function_definition          → "function" chunk
    ├── decorated_definition         → unwrap, extract inner
    │     └── function_definition    → "function" chunk (span includes decorator)
    └── class_definition             → "class" chunk
          └── block
                ├── function_definition      → "method" chunk
                └── decorated_definition
                      └── function_definition → "method" chunk

JavaScript / TypeScript:
  program
    ├── function_declaration         → "function" chunk
    ├── lexical_declaration
    │     └── variable_declarator
    │           └── arrow_function   → "function" chunk (span = full declaration)
    ├── class_declaration            → "class" chunk
    │     └── class_body
    │           └── method_definition → "method" chunk
    └── export_statement             → look inside for any of the above
```
