"""Shell command tokenising and segmenting (no policy decisions live here)."""
from __future__ import annotations

import os
import re
import shlex

_MAX_DEPTH = 5
_MAX_SEGMENTS = 500
_SEPARATORS = frozenset(";|\n()")
_SHELLS = frozenset({"bash", "sh", "zsh", "dash", "ksh", "fish", "su"})
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SHELL_C_FLAG = re.compile(r"^-[A-Za-z]*c[A-Za-z]*$")
_SUBST = re.compile(r"`([^`]*)`|\$\(([^()]*)\)")
# Shell keywords that can sit in front of a command.
_KEYWORDS = frozenset({"{", "}", "!", "if", "then", "else", "elif", "while", "until", "do"})
# Command prefixes that wrap another command, and their flags that take a value.
_PREFIXES: dict[str, frozenset[str]] = {
    "sudo": frozenset({"-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "-U", "-r", "-t"}),
    "doas": frozenset({"-u", "-C"}),
    "env": frozenset({"-u", "-C"}),
    "nohup": frozenset(),
    "time": frozenset(),
    "xargs": frozenset({"-n", "-I", "-P", "-L", "-d", "-E", "-s", "-a"}),
    "command": frozenset(),
    "exec": frozenset({"-a"}),
    "builtin": frozenset(),
    "nice": frozenset({"-n"}),
    "timeout": frozenset({"-s", "-k"}),
}


class Segments(list[list[str]]):
    """List of token lists; ``unparsed`` is set when a quote could not be parsed."""

    unparsed = False
    truncated = False  # hit the segment cap; the rest was not inspected
    too_deep = False  # eval / sh -c nested past _MAX_DEPTH; the inner command was not inspected


def _split(command: str) -> list[str]:
    """Split on unquoted ``; && || | & newline ( )`` into pieces."""
    pieces: list[str] = []
    buf: list[str] = []
    quote = ""
    i, n = 0, len(command)
    while i < n:
        c = command[i]
        if quote:
            buf.append(c)
            if c == "\\" and quote == '"' and i + 1 < n:
                buf.append(command[i + 1])
                i += 2
                continue
            if c == quote:
                quote = ""
        elif c == "\\" and i + 1 < n:
            buf.append(c)
            buf.append(command[i + 1])
            i += 2
            continue
        elif c in "'\"":
            quote = c
            buf.append(c)
        elif c in _SEPARATORS or (
            c == "&" and not (i > 0 and command[i - 1] in "<>") and command[i + 1 : i + 2] != ">"
        ):
            pieces.append("".join(buf))
            buf = []
        else:
            buf.append(c)
        i += 1
    pieces.append("".join(buf))
    return [p for p in pieces if p.strip()]


def _tokenise(piece: str, out: Segments) -> list[str]:
    try:
        return shlex.split(piece)
    except ValueError:
        out.unparsed = True
        return [t.strip("'\"") for t in piece.split()]


def _strip_prefixes(tokens: list[str]) -> list[str]:
    while tokens:
        head = os.path.basename(tokens[0])
        if _ENV_ASSIGN.match(tokens[0]) or tokens[0] in _KEYWORDS:
            tokens = tokens[1:]
        elif head in _PREFIXES:
            takes_value = _PREFIXES[head]
            i = 1
            while i < len(tokens) and tokens[i].startswith("-") and tokens[i] != "--":
                i += 2 if tokens[i] in takes_value else 1
            if i < len(tokens) and tokens[i] == "--":
                i += 1
            if head == "timeout" and i < len(tokens):
                i += 1  # the duration
            tokens = tokens[i:]
        else:
            break
    return tokens


def _hoist_substitutions(command: str, out: Segments, depth: int) -> str:
    """Collect ``$(...)`` / backtick commands and leave ``$SUBST`` (still unresolvable) behind."""

    def repl(match: re.Match[str]) -> str:
        _collect(match.group(1) or match.group(2) or "", out, depth + 1)
        return "$SUBST"

    for _ in range(_MAX_DEPTH):
        hoisted = _SUBST.sub(repl, command)
        if hoisted == command:
            break
        command = hoisted
    else:
        if _SUBST.search(command):
            out.too_deep = True  # outer substitutions left unread
    return command


def _strip_continuations(command: str) -> str:
    """Remove backslash-newline pairs outside single quotes (the shell deletes them)."""
    if "\\\n" not in command:
        return command
    out: list[str] = []
    in_single = in_double = False
    i, n = 0, len(command)
    while i < n:
        c = command[i]
        if c == "'" and not in_double:
            in_single = not in_single
        elif c == '"' and not in_single:
            in_double = not in_double
        elif c == "\\" and not in_single and i + 1 < n:
            if command[i + 1] == "\n":
                i += 2
                continue
            out.append(c)
            out.append(command[i + 1])
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _collect(command: str, out: Segments, depth: int) -> None:
    if depth > _MAX_DEPTH:
        out.too_deep = True  # never silently skip: the caller blocks what it could not read
        return
    if len(out) >= _MAX_SEGMENTS:
        out.truncated = True
        return
    command = _strip_continuations(command)
    command = _hoist_substitutions(command, out, depth)
    for piece in _split(command):
        if len(out) >= _MAX_SEGMENTS:
            out.truncated = True
            return
        tokens = _strip_prefixes(_tokenise(piece, out))
        if not tokens:
            continue
        head = os.path.basename(tokens[0])
        if head == "eval" and len(tokens) > 1:
            _collect(" ".join(tokens[1:]), out, depth + 1)
            continue
        if head in _SHELLS:
            script = None
            for i, tok in enumerate(tokens[1:], start=1):
                if _SHELL_C_FLAG.match(tok):
                    script = tokens[i + 1] if i + 1 < len(tokens) else None
                    break
            if script is not None:
                _collect(script, out, depth + 1)
                continue
        out.append(tokens)


def segments(command: str) -> list[list[str]]:
    """Tokenised command segments, recursing into ``bash -c`` / ``eval`` strings."""
    out = Segments()
    _collect(command, out, 0)
    return out
