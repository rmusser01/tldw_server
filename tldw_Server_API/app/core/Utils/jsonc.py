"""Support JSON with line and block comments."""

from json import JSONDecodeError


def strip_jsonc_comments(text: str) -> str:
    """Replace comments with whitespace while preserving quoted strings."""
    result: list[str] = []
    in_string = False
    escape = False
    index = 0
    while index < len(text):
        char = text[index]
        next_char = text[index + 1] if index + 1 < len(text) else ""
        if in_string:
            result.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
        elif char == "/" and next_char == "/":
            index += 2
            while index < len(text) and text[index] not in "\r\n":
                index += 1
            result.append(" ")
            continue
        elif char == "/" and next_char == "*":
            end = text.find("*/", index + 2)
            if end == -1:
                raise JSONDecodeError("Unterminated block comment", text, index)
            result.append(" ")
            result.extend(char for char in text[index + 2 : end] if char in "\r\n")
            index = end + 2
            continue
        result.append(char)
        index += 1
    return "".join(result)
