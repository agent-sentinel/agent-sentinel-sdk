"""A tiny block-YAML subset so the local runtime needs no PyYAML.

Supported: two-space indented block maps, ``- `` lists (also at the parent
key's indent), ``key: value`` scalars (plain, single- and double-quoted, ints,
floats, ``true``/``false``/``null``/``~``), single-line flow collections
(``[a, b]``, ``{k: v}``, scalars only, nested one level deep), ``#`` comments
and blank lines.  Everything else (tabs, multi-line flow collections, anchors,
tags, block scalars, multiple documents, duplicate keys) raises
``YamlLiteError`` carrying the 1-based ``line``.  ``dumps`` output is also valid for PyYAML.
"""
from __future__ import annotations

import re
from typing import Any

__all__ = ["YamlLiteError", "dumps", "loads"]


class YamlLiteError(ValueError):
    """Unsupported or malformed YAML; ``line`` is 1-based (0 when unknown)."""

    def __init__(self, message: str, line: int = 0) -> None:
        super().__init__(f"line {line}: {message}" if line else message)
        self.message = message
        self.line = line


_INT = re.compile(r"^[-+]?[0-9]+$")
_FLOAT = re.compile(r"^[-+]?([0-9]+\.[0-9]*|\.[0-9]+)([eE][-+]?[0-9]+)?$")
_NULLS = ("null", "Null", "NULL", "~")
_TRUES = ("true", "True", "TRUE")
_FALSES = ("false", "False", "FALSE")
_YAML11_WORDS = frozenset(
    ("y", "n", "yes", "no", "on", "off", "null", "true", "false", "~", "=", "<<")
)
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "\\": "\\", '"': '"', "/": "/"}

# (line number, indent, text with comment stripped)
_Line = tuple[int, int, str]


# --------------------------------------------------------------------- loads


def _strip_comment(text: str, lineno: int) -> str:
    """Drop a trailing ``# comment`` while respecting quoted scalars."""
    i = 0
    while i < len(text):
        ch = text[i]
        if ch in "'\"[{":
            before = text[:i].rstrip()
            if i == 0 or (text[i - 1] == " " and (not before or before[-1] in ":-")):
                if ch in "[{":
                    end = _flow_end(text, i, lineno)
                    if end == -1:  # unclosed: the flow parser reports it
                        return text.rstrip()
                else:
                    end = _closing_quote(text, i)
                    if end == -1:
                        raise YamlLiteError("unterminated quoted string", lineno)
                i = end
        elif ch == "#" and (i == 0 or text[i - 1] == " "):
            return text[:i].rstrip()
        i += 1
    return text.rstrip()


def _tokenize(text: str) -> list[_Line]:
    lines: list[_Line] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        stripped = raw.lstrip(" ")
        if stripped.startswith("\t") or "\t" in raw[: len(raw) - len(stripped) + 1]:
            raise YamlLiteError("tabs are not allowed for indentation", lineno)
        body = _strip_comment(stripped, lineno)
        if not body:
            continue
        if body == "---" and not lines:
            continue
        if body in ("---", "...") or body.startswith("--- "):
            raise YamlLiteError("multiple documents are not supported", lineno)
        lines.append((lineno, len(raw) - len(stripped), body))
    return lines


def _unquote(token: str, lineno: int) -> str:
    quote = token[0]
    if len(token) < 2 or token[-1] != quote:
        raise YamlLiteError("unterminated quoted string", lineno)
    inner = token[1:-1]
    if quote == "'":
        return inner.replace("''", "'")
    out: list[str] = []
    i = 0
    while i < len(inner):
        ch = inner[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        i += 1
        esc = inner[i : i + 1]
        if esc in _ESCAPES:
            out.append(_ESCAPES[esc])
            i += 1
        elif esc in ("u", "x"):
            width = 4 if esc == "u" else 2
            digits = inner[i + 1 : i + 1 + width]
            try:
                out.append(chr(int(digits, 16)))
            except ValueError:
                raise YamlLiteError("bad escape in double-quoted string", lineno) from None
            i += 1 + width
        else:
            raise YamlLiteError(f"unsupported escape \\{esc}", lineno)
    return "".join(out)


def _closing_quote(text: str, start: int = 0) -> int:
    """Index of the quote closing the one at ``text[start]``, or -1."""
    quote = text[start]
    i = start + 1
    while i < len(text):
        if quote == "'" and text[i] == "'":
            if text[i + 1 : i + 2] == "'":
                i += 2
                continue
            return i
        if quote == '"':
            if text[i] == "\\":
                i += 2
                continue
            if text[i] == '"':
                return i
        i += 1
    return -1


def _flow_end(text: str, start: int, lineno: int) -> int:
    """Index of the bracket closing the flow collection at ``text[start]``, or -1.

    Linear time.  A quote only opens a quoted scalar at an item start, i.e. right
    after ``[``, ``{``, ``,`` or ``:``; elsewhere it is plain text (``it's``).
    """
    depth = 0
    prev = ","
    i = start
    while i < len(text):
        ch = text[i]
        if ch in "'\"" and prev in "[{,:":
            end = _closing_quote(text, i)
            if end == -1:
                raise YamlLiteError("unterminated quoted string", lineno)
            i = end + 1
            prev = "q"
            continue
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if depth == 0:
                return i
        if ch not in " \t":
            prev = ch
        i += 1
    return -1


_MAX_FLOW_DEPTH = 2  # a collection and one nested level


class _FlowParser:
    """Single-line ``[a, b]`` / ``{k: v}`` of scalars, nested one level deep."""

    def __init__(self, text: str, lineno: int) -> None:
        self.text = text
        self.lineno = lineno
        self.pos = 0

    def fail(self, message: str) -> YamlLiteError:
        return YamlLiteError(message, self.lineno)

    def parse(self) -> Any:
        value = self.collection(1)
        if self.pos != len(self.text):
            raise self.fail("unexpected text after flow collection")
        return value

    def skip_ws(self) -> str:
        """Skip blanks; return the next char (error when the line ends)."""
        text = self.text
        while self.pos < len(text) and text[self.pos] in " \t":
            self.pos += 1
        if self.pos >= len(text):
            raise self.fail("unclosed flow collection (multi-line flow is not supported)")
        return text[self.pos]

    def collection(self, depth: int) -> Any:
        if depth > _MAX_FLOW_DEPTH:
            raise self.fail("flow collections may nest at most one level deep")
        opener = self.text[self.pos]
        self.pos += 1
        return self.sequence(depth) if opener == "[" else self.mapping(depth)

    def quoted(self) -> str:
        end = _closing_quote(self.text, self.pos)
        if end == -1:
            raise self.fail("unterminated quoted string")
        token = self.text[self.pos : end + 1]
        self.pos = end + 1
        return _unquote(token, self.lineno)

    def plain(self) -> str:
        text = self.text
        start = i = self.pos
        while i < len(text):
            ch = text[i]
            if ch in ",[]{}":
                break
            if ch == "#" and i > 0 and text[i - 1] in " \t":
                raise self.fail("comment inside a flow collection (multi-line flow is not supported)")
            if ch == ":" and (i + 1 == len(text) or text[i + 1] in " \t,]}"):
                break
            i += 1
        self.pos = i
        token = text[start:i].rstrip()
        if not token:
            raise self.fail(f"unexpected {text[i : i + 1] or 'end'!r} in flow collection")
        return token

    def value(self, depth: int) -> Any:
        ch = self.text[self.pos]
        if ch in "[{":
            return self.collection(depth + 1)
        if ch in "'\"":
            return self.quoted()
        return _scalar(self.plain(), self.lineno)

    def separator(self, closer: str) -> None:
        """Consume a ``,`` or leave ``closer`` in place; anything else fails."""
        ch = self.skip_ws()
        if ch == ",":
            self.pos += 1
        elif ch != closer:
            raise self.fail(f"unexpected {ch!r} in flow collection")

    def sequence(self, depth: int) -> list:
        result: list = []
        while True:
            if self.skip_ws() == "]":
                self.pos += 1
                return result
            result.append(self.value(depth))
            self.separator("]")

    def mapping(self, depth: int) -> dict:
        result: dict = {}
        while True:
            ch = self.skip_ws()
            if ch == "}":
                self.pos += 1
                return result
            if ch in "[{":
                raise self.fail("flow collections cannot be mapping keys")
            key = self.quoted() if ch in "'\"" else self.plain()
            if self.skip_ws() != ":":
                raise self.fail("expected ':' after key in flow mapping")
            self.pos += 1
            if key in result:
                raise self.fail(f"duplicate key {key!r}")
            result[key] = None if self.skip_ws() in ",}" else self.value(depth)
            self.separator("}")


def _scalar(token: str, lineno: int) -> Any:
    if token == "":
        return None
    first = token[0]
    if first in "'\"":
        end = _closing_quote(token)
        if end != len(token) - 1:
            raise YamlLiteError("unterminated or trailing text after quoted string", lineno)
        return _unquote(token, lineno)
    if token == "{}":
        return {}
    if token == "[]":
        return []
    if first in "{[":
        return _FlowParser(token, lineno).parse()
    if first in "&*!|>%@`":
        raise YamlLiteError("anchors, tags and block scalars are not supported", lineno)
    if token in _NULLS:
        return None
    if token in _TRUES:
        return True
    if token in _FALSES:
        return False
    if _INT.match(token):
        return int(token)
    if _FLOAT.match(token):
        return float(token)
    if ": " in token or token.endswith(":"):
        raise YamlLiteError("nested mapping values are not allowed here", lineno)
    return token


def _split_key(text: str, lineno: int) -> tuple[str, str] | None:
    """Split ``key: rest``; ``None`` when ``text`` is not a mapping entry."""
    if text[0] in "[{":
        return None
    if text[0] in "'\"":
        end = _closing_quote(text)
        if end == -1:
            raise YamlLiteError("unterminated quoted string", lineno)
        after = text[end + 1 :]
        if after == ":" or after.startswith(": "):
            return _unquote(text[: end + 1], lineno), after[1:].strip()
        return None
    for i, ch in enumerate(text):
        if ch == ":" and (i + 1 == len(text) or text[i + 1] == " "):
            return text[:i].rstrip(), text[i + 1 :].strip()
    return None


def _is_item(text: str) -> bool:
    return text == "-" or text.startswith("- ")


class _Parser:
    def __init__(self, lines: list[_Line]) -> None:
        self.lines = lines
        self.pos = 0

    def parse(self) -> Any:
        if not self.lines:
            return None
        node = self.node(self.lines[0][1])
        if self.pos < len(self.lines):
            raise YamlLiteError("unexpected indentation or content", self.lines[self.pos][0])
        return node

    def node(self, indent: int) -> Any:
        lineno, _, text = self.lines[self.pos]
        if _is_item(text):
            return self.seq(indent)
        if _split_key(text, lineno) is not None:
            return self.mapping(indent)
        self.pos += 1
        return _scalar(text, lineno)

    def child(self, indent: int, allow_same_indent_list: bool) -> Any:
        """Value of a ``key:`` or ``-`` with nothing after it."""
        if self.pos < len(self.lines):
            _, nxt_indent, nxt_text = self.lines[self.pos]
            if nxt_indent > indent:
                return self.node(nxt_indent)
            if allow_same_indent_list and nxt_indent == indent and _is_item(nxt_text):
                return self.seq(indent)
        return None

    def mapping(self, indent: int) -> dict:
        result: dict = {}
        while self.pos < len(self.lines):
            lineno, line_indent, text = self.lines[self.pos]
            if line_indent < indent:
                break
            if line_indent > indent:
                raise YamlLiteError("unexpected indentation", lineno)
            if _is_item(text):
                break
            split = _split_key(text, lineno)
            if split is None:
                raise YamlLiteError("expected 'key: value'", lineno)
            key, rest = split
            if key in result:
                raise YamlLiteError(f"duplicate key {key!r}", lineno)
            self.pos += 1
            result[key] = self.child(indent, True) if rest == "" else _scalar(rest, lineno)
        return result

    def seq(self, indent: int) -> list:
        result: list = []
        while self.pos < len(self.lines):
            lineno, line_indent, text = self.lines[self.pos]
            if line_indent != indent or not _is_item(text):
                if line_indent > indent:
                    raise YamlLiteError("unexpected indentation", lineno)
                break
            rest = text[1:].strip()
            if rest == "":
                self.pos += 1
                result.append(self.child(indent, False))
            elif _is_item(rest) or _split_key(rest, lineno) is not None:
                # Re-seat the remainder as a line indented past the dash.
                inner = indent + (len(text) - len(text[1:].lstrip()))
                self.lines[self.pos] = (lineno, inner, rest)
                result.append(self.node(inner))
            else:
                self.pos += 1
                result.append(_scalar(rest, lineno))
        return result


def loads(text: str) -> Any:
    """Parse the supported YAML subset; raises ``YamlLiteError`` otherwise."""
    return _Parser(_tokenize(text)).parse()


# --------------------------------------------------------------------- dumps


def _quote(value: str) -> str:
    out = ['"']
    for ch in value:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        elif not ch.isprintable():
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _needs_quotes(value: str) -> bool:
    if value == "" or value != value.strip() or not value.isprintable():
        return True
    if value.lower() in _YAML11_WORDS:
        return True
    # digits, signs and dots may resolve to numbers, dates or sexagesimals.
    if value[0] in "0123456789+-.?:,[]{}#&*!|>'\"%@`":
        return True
    return ":" in value or "#" in value


def _fmt_str(value: str) -> str:
    return _quote(value) if _needs_quotes(value) else value


def _fmt_float(value: float) -> str:
    if value != value or value in (float("inf"), float("-inf")):
        raise YamlLiteError("cannot dump non-finite float")
    text = repr(value)
    if "e" in text:
        mantissa, exp = text.split("e")
        if "." not in mantissa:
            mantissa += ".0"
        if exp[0] not in "+-":
            exp = "+" + exp
        text = mantissa + "e" + exp
    return text


def _fmt_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _fmt_float(value)
    if isinstance(value, str):
        return _fmt_str(value)
    raise YamlLiteError(f"cannot dump value of type {type(value).__name__}")


def _is_block(value: Any) -> bool:
    return isinstance(value, (dict, list, tuple)) and len(value) > 0


def _emit(value: Any, indent: int, out: list[str], first_prefix: str = "") -> None:
    """Emit a block collection; ``first_prefix`` replaces the first line's indent."""
    pad = " " * indent
    prefix = first_prefix or pad
    if isinstance(value, dict):
        for n, (key, item) in enumerate(value.items()):
            if not isinstance(key, str):
                raise YamlLiteError("only string keys can be dumped")
            lead = prefix if n == 0 else pad
            head = lead + _fmt_str(key) + ":"
            if _is_block(item):
                out.append(head)
                _emit(item, indent + 2, out)
            else:
                out.append(head + " " + _fmt_flow(item))
    else:
        for n, item in enumerate(value):
            lead = prefix if n == 0 else pad
            if _is_block(item):
                if isinstance(item, dict):
                    _emit(item, indent + 2, out, lead + "- ")
                else:
                    out.append(lead + "-")
                    _emit(item, indent + 2, out)
            else:
                out.append(lead + "- " + _fmt_flow(item))


def _fmt_flow(value: Any) -> str:
    if isinstance(value, dict):
        return "{}"
    if isinstance(value, (list, tuple)):
        return "[]"
    return _fmt_scalar(value)


def dumps(obj: Any) -> str:
    """Serialise to the supported subset (PyYAML-compatible, two-space indent)."""
    out: list[str] = []
    if _is_block(obj):
        _emit(obj, 0, out)
    else:
        out.append(_fmt_flow(obj))
    return "\n".join(out) + "\n"
