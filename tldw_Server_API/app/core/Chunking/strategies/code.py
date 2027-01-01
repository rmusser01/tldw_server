"""
Code-aware chunking strategy that segments source files into logical blocks
(imports, classes, functions) across multiple languages using heuristic parsing.

Notes:
- Supports brace-based languages (C/C++/Java/C#/Go/Rust/JS/TS/Swift/Kotlin) and
  indentation-based languages (Python, Ruby) with best-effort detection.
- Plain strings and metadata use the same original source ranges.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from ._code_spans import CodeBlock, SourceCodeStrategy


@dataclass
class _Header:
    kind: str
    name: str | None
    line_index: int


class CodeChunkingStrategy(SourceCodeStrategy):
    """Heuristic, language-agnostic code chunker."""

    # Regex patterns for various languages
    PY_HEADER_RE = re.compile(r"^\s*(def|class)\s+([A-Za-z_][\w]*)[\(:]", re.UNICODE)
    # JS/TS
    JSTYPE_FUNC_RE = re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)\s*\(")
    JSTYPE_CLASS_RE = re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_][\w]*)\b")
    JSTYPE_EXPORT_DEFAULT_CLASS_RE = re.compile(r"^\s*export\s+default\s+class\s+([A-Za-z_][\w]*)\b")
    JSTYPE_CONST_ARROW_RE = re.compile(r"^\s*(?:export\s+)?const\s+([A-Za-z_]\w*)\s*=\s*\([^;{}]*\)\s*=>\s*\{\s*$")
    JSTYPE_CONST_FUNC_RE = re.compile(r"^\s*(?:export\s+)?const\s+([A-Za-z_]\w*)\s*=\s*function\s*\(")
    JSTYPE_EXPORT_DEFAULT_FUNC_NAMED_RE = re.compile(r"^\s*export\s+default\s+(?:async\s+)?function\s+([A-Za-z_]\w*)\s*\(")
    JSTYPE_EXPORT_DEFAULT_FUNC_ANON_RE = re.compile(r"^\s*export\s+default\s+(?:async\s+)?function\s*\(")
    JSTYPE_EXPORT_DEFAULT_ARROW_RE = re.compile(r"^\s*export\s+default\s*\([^;{}]*\)\s*=>\s*\{\s*$")
    TSTYPE_INTERFACE_RE = re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_][\w]*)\b")
    TSTYPE_TYPE_RE = re.compile(r"^\s*(?:export\s+)?type\s+([A-Za-z_][\w]*)\s*=")
    JSTYPE_METHOD_RE = re.compile(r"^\s*(?:public|private|protected|static|async)?\s*([A-Za-z_][\w]*)\s*\([^;{}]*\)\s*\{\s*$")
    # C/C++/Java/C# (very heuristic)
    C_LIKE_FUNC_RE = re.compile(r"^\s*(?:template\s*<[^>]+>\s*)?(?:[\w:\*\&\[\]<>]+\s+)+([A-Za-z_][\w]*)\s*\([^;{]*\)\s*(?:const\s*)?\{\s*$")
    C_LIKE_CLASS_RE = re.compile(r"^\s*(?:public|private|protected|abstract|final|sealed|partial|static)?\s*class\s+([A-Za-z_][\w]*)\b")
    GO_FUNC_RE = re.compile(r"^\s*func\s+(?:\([^)]*\)\s+)?([A-Za-z_]\w*)\s*\(")
    RUST_FUNC_RE = re.compile(r"^\s*fn\s+([A-Za-z_]\w*)\s*\(")
    RUST_TYPE_RE = re.compile(r"^\s*(struct|enum|trait|impl)\s+([A-Za-z_][\w]*)\b")
    RUBY_HEADER_RE = re.compile(r"^\s*(def|class|module)\s+([A-Za-z_][\w]*)")
    SHELL_FUNC_RE = re.compile(r"^\s*([A-Za-z_][\w]*)\s*\(\)\s*\{\s*$")

    IMPORT_LINE_RE = re.compile(
        r"^\s*(?:import\b|from\s+\S+\s+import\b|#include\b|using\s+\w+;|package\b)"
    )

    def _is_brace_lang(self, language: str) -> bool:
        return language.lower() in {
            'c', 'cpp', 'csharp', 'java', 'go', 'rust', 'swift', 'kotlin', 'javascript', 'typescript', 'tsx', 'jsx',
        }

    def _find_headers(self, lines: list[str], language: str) -> list[_Header]:
        headers: list[_Header] = []
        lang = language.lower()
        for idx, line in enumerate(lines):
            m = None
            if lang == 'python':
                m = self.PY_HEADER_RE.match(line)
                if m:
                    headers.append(_Header(m.group(1), m.group(2), idx))
                    continue
            if lang in ('javascript', 'typescript', 'tsx', 'jsx'):
                m = self.JSTYPE_EXPORT_DEFAULT_CLASS_RE.match(line)
                if m:
                    headers.append(_Header('class', m.group(1), idx))
                    continue
                m = self.JSTYPE_CLASS_RE.match(line)
                if m:
                    headers.append(_Header('class', m.group(1), idx))
                    continue
                m = self.JSTYPE_FUNC_RE.match(line)
                if m:
                    headers.append(_Header('function', m.group(1), idx))
                    continue
                m = self.JSTYPE_EXPORT_DEFAULT_FUNC_NAMED_RE.match(line)
                if m:
                    headers.append(_Header('function', m.group(1), idx))
                    continue
                m = self.JSTYPE_EXPORT_DEFAULT_FUNC_ANON_RE.match(line)
                if m:
                    headers.append(_Header('function', 'default', idx))
                    continue
                m = self.JSTYPE_EXPORT_DEFAULT_ARROW_RE.match(line)
                if m:
                    headers.append(_Header('function', 'default', idx))
                    continue
                m = self.JSTYPE_CONST_ARROW_RE.match(line)
                if m:
                    headers.append(_Header('function', m.group(1), idx))
                    continue
                m = self.JSTYPE_CONST_FUNC_RE.match(line)
                if m:
                    headers.append(_Header('function', m.group(1), idx))
                    continue
                m = self.TSTYPE_INTERFACE_RE.match(line)
                if m:
                    headers.append(_Header('interface', m.group(1), idx))
                    continue
                m = self.TSTYPE_TYPE_RE.match(line)
                if m:
                    headers.append(_Header('type', m.group(1), idx))
                    continue
                # methods will be handled inside class blocks via braces
            if lang in ('c', 'cpp', 'csharp', 'java'):
                m = self.C_LIKE_CLASS_RE.match(line)
                if m:
                    headers.append(_Header('class', m.group(1), idx))
                    continue
                m = self.C_LIKE_FUNC_RE.match(line)
                if m:
                    headers.append(_Header('function', m.group(1), idx))
                    continue
            if lang == 'go':
                m = self.GO_FUNC_RE.match(line)
                if m:
                    headers.append(_Header('func', m.group(1), idx))
                    continue
            if lang == 'rust':
                m = self.RUST_TYPE_RE.match(line)
                if m:
                    headers.append(_Header(m.group(1), m.group(2), idx))
                    continue
                m = self.RUST_FUNC_RE.match(line)
                if m:
                    headers.append(_Header('fn', m.group(1), idx))
                    continue
            if lang == 'ruby':
                m = self.RUBY_HEADER_RE.match(line)
                if m:
                    headers.append(_Header(m.group(1), m.group(2), idx))
                    continue
            # Shell-like
            m = self.SHELL_FUNC_RE.match(line)
            if m:
                headers.append(_Header('function', m.group(1), idx))
                continue
        headers.sort(key=lambda h: h.line_index)
        return headers

    def _indent(self, s: str) -> int:
        return len(s) - len(s.lstrip(' '))

    def _block_end_indent(self, lines: list[str], start_idx: int) -> int:
        return self._indent(lines[start_idx])

    def _find_block_for_header_indent(self, lines: list[str], header_idx: int) -> int:
        # For indentation-based (Python/Ruby). End before next header at same or shallower indent
        base_indent = self._indent(lines[header_idx])
        i = header_idx + 1
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                i += 1
                continue
            if self._indent(line) <= base_indent and (self.PY_HEADER_RE.match(line) or self.RUBY_HEADER_RE.match(line)):
                return i
            i += 1
        return len(lines)

    def _find_block_for_header_braces(self, lines: list[str], header_idx: int, next_header: int) -> int:
        # For brace languages: find first '{' after header, then match braces
        i = header_idx
        # find start brace
        brace_count = 0
        found = False
        while i < next_header:
            line = lines[i]
            if '{' in line:
                brace_count = line.count('{') - line.count('}')
                found = True
                if brace_count <= 0:
                    return i + 1
                i += 1
                break
            if line.rstrip().endswith(';'):
                return i + 1  # A declaration without a body cannot own the following symbol.
            # In some languages, the brace may be on the next line after signature
            i += 1
        if not found:
            # Fallback: single-line or no brace; use until next header or blank line
            j = header_idx + 1
            while j < next_header and lines[j].strip():
                j += 1
            return j
        # Now find when brace_count returns to zero from this point
        while i < len(lines):
            brace_count += lines[i].count('{') - lines[i].count('}')
            if brace_count <= 0:
                return i + 1
            i += 1
        return len(lines)

    def _extract_import_block(self, lines: list[str]) -> tuple[int, int]:
        # From start of file to last consecutive import-like line (skipping comments and blanks)
        start = 0
        end = 0
        i = 0
        seen_non_import = False
        while i < len(lines):
            s = lines[i]
            if not s.strip() or s.strip().startswith(('#', '//', '/*')):
                # Keep leading comments as part of header block until imports end
                if not seen_non_import:
                    end = i + 1
                i += 1
                continue
            if self.IMPORT_LINE_RE.match(s):
                end = i + 1
                i += 1
                continue
            # First non-import code line
            seen_non_import = True
            break
        return (start, end)

    def _symbol_blocks(self, text: str, lines: list[str], language: str) -> Iterator[CodeBlock]:
        headers = self._find_headers(lines, language)
        if not headers:
            return
        _, end = self._extract_import_block(lines)
        if end:
            yield CodeBlock(0, end, "imports")
        braces = self._is_brace_lang(language)
        for index, header in enumerate(headers):
            if header.line_index < end:
                continue  # Nested headers already belong to their enclosing declaration.
            if braces:
                next_header = headers[index + 1].line_index if index + 1 < len(headers) else len(lines)
                end = self._find_block_for_header_braces(lines, header.line_index, next_header)
            else:
                end = self._find_block_for_header_indent(lines, header.line_index)
            kind = "function" if header.kind in ("def", "func", "fn") else header.kind
            yield CodeBlock(header.line_index, end, kind, header.name)
