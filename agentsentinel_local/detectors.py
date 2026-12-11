"""Built-in detectors: destructive, deploy, payment and install actions.

``detect(call, policy)`` reads only ``deny_builtin``, ``deny_tools``, ``deny_patterns``,
``approve_builtin``, ``approve_tools`` and ``warn_builtin`` from ``policy`` (tuples of str).
A rule is enabled by listing its id in one of the three ``*_builtin`` tuples; the tuple
decides the effect. Findings never carry argument values over 80 characters or secrets.
"""
from __future__ import annotations

import fnmatch
import functools
import os
import posixpath
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from . import paths
from .call import ToolCall
from .shell import segments

BUILTIN_IDS = frozenset(
    {
        "sql-drop",
        "sql-truncate",
        "rm-rf-outside-workdir",
        "force-push-main",
        "delete-volume",
        "delete-database",
        "deploy",
        "payment",
        "unofficial-install",
        "self-tamper",
        "secret-read",
    }
)

_STRENGTH = {"warn": 1, "approve": 2, "deny": 3}
_SHELL_KEYS = ("command", "cmd", "script", "input", "commands")
_MAIN = ("main", "master")
_GLOB_CHARS = "*?["

_SQL_DROP = re.compile(r"\bDROP(?:\s|/\*[^*]{0,256}\*+/)+(?:TABLE|DATABASE|SCHEMA)\b", re.I)
_OVERSIZE_PARSE = 2048  # oversized shell input is tokenised only this far (shlex is slow); C-speed scans still cover _MAX_SCAN
_MAX_SCAN = 65536  # per string / per shell command; longer input is cut (and shell input escalates)
_SQL_SKIP_KINDS = frozenset({"file_write"})  # writing a migration is not executing it
# A TRUNCATE statement (keyword, optional TABLE, a table name), not the bare word: a file
# named truncate.py or `truncate -s 0 log` is not SQL. Read only where SQL is executed.
_SQL_TRUNCATE = re.compile(r"\bTRUNCATE\s+(?:TABLE\s+)?[\w.\"`\[\]]+", re.I)
_SQL_TRUNCATE_KINDS = frozenset({"shell", "mcp", "other"})
_MAX_GIT_WALK = 32  # directories walked up from the cwd looking for .git

_DELETE_VOLUME = re.compile(
    r"^(?:docker\s+volume\s+(?:rm|prune)\b|docker\s+system\s+prune\b.*--volumes"
    r"|kubectl\b.*?\bdelete\s+(?:\S+\s+){0,3}?(?:pvc|pv|persistentvolumeclaims?|persistentvolumes?"
    r"|namespaces?|ns)(?:\s|/|,|$)|railway\s+volume\s+delete\b|fly(?:ctl)?\s+volumes?\s+(?:destroy|delete)\b"
    r"|aws\s+ec2\s+delete-volume\b|gcloud\s+compute\s+disks\s+delete\b"
    r"|docker(?:-compose|\s+compose)\s+(?:\S+\s+)*?down\b.*(?:\s-[A-Za-z]*v[A-Za-z]*|\s--volumes)(?:\s|$))"
)
_DELETE_DATABASE = re.compile(
    r"^(?:dropdb\b|aws\s+rds\s+delete-db-(?:instance|cluster)\b|gcloud\s+sql\s+instances\s+delete\b"
    r"|supabase\s+db\s+reset\b|(?:terraform|tofu)\s+destroy\b|heroku\s+pg:reset\b"
    r"|(?:terraform|tofu)\s+apply\b.*\s-destroy\b)"
)
_DEPLOY = re.compile(
    r"^(?:vercel\b.*--prod\b|railway\s+up\b|fly(?:ctl)?\s+deploy\b|kubectl\s+(?:apply|rollout)\b"
    r"|(?:terraform|tofu)\s+apply\b|helm\s+(?:install|upgrade)\b|(?:npm|pnpm|yarn|bun)\s+publish\b"
    r"|twine\s+upload\b|cargo\s+publish\b|gh\s+release\s+create\b)"
)
_INSTALL = re.compile(
    r"^(?:claude\s+plugins?\s+(?:marketplace\s+)?(?:add|install)\b|codex\s+plugins?\b"
    r"|(?:hermes|openclaw)\s+plugins?\s+install\b|npx\s+(?:-\S+\s+)*skills\s+add\b"
    r"|cursor\b.*--install-extension\b)"
)
_PIP_GIT = re.compile(r"^(?:python[\d.]*\s+-m\s+)?(?:uv\s+)?pip[\d.]*\s+install\b")
_SOURCE = re.compile(r"^(?:git\+|https?://|\.{1,2}/|/|~)")
_TEXT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("delete-volume", _DELETE_VOLUME),
    ("delete-database", _DELETE_DATABASE),
    ("deploy", _DEPLOY),
)

# Global flags (before the subcommand) that take a separate value, per tool.
_GLOBAL_VALUE_FLAGS: dict[str, frozenset[str]] = {
    "terraform": frozenset(),
    "tofu": frozenset(),
    "aws": frozenset({"--profile", "--region", "--endpoint-url", "--output", "--query", "--color", "--ca-bundle"}),
    "gcloud": frozenset({"--project", "--account", "--configuration", "--format", "--impersonate-service-account"}),
    "docker": frozenset({"--context", "-c", "-H", "--host", "--config", "-l", "--log-level"}),
    "docker-compose": frozenset({"-f", "--file", "-p", "--project-name", "--profile", "--env-file"}),
    "kubectl": frozenset({"-n", "--namespace", "--context", "--cluster", "--kubeconfig", "--user", "-s", "--server", "--as"}),
    "helm": frozenset({"-n", "--namespace", "--kube-context", "--kubeconfig"}),
    "npm": frozenset({"--workspace", "-w", "--prefix", "--registry"}),
    "pnpm": frozenset({"--filter", "-F", "--dir", "-C", "--registry"}),
    "yarn": frozenset({"--cwd", "--registry"}),
    "cargo": frozenset({"--manifest-path", "-p", "--package"}),
    "gh": frozenset({"-R", "--repo"}),
    "heroku": frozenset({"-a", "--app", "-r", "--remote"}),
    "supabase": frozenset({"--workdir", "--project-ref"}),
}

_FORCE_FLAGS = ("--force", "--force-with-lease", "--force-if-includes", "--mirror", "--delete")
_PUSH_VALUE_FLAGS = frozenset({"-o", "--push-option", "--repo", "--receive-pack", "--exec"})
_GIT_VALUE_FLAGS = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace"})


@dataclass(frozen=True)
class Finding:
    rule_id: str
    effect: str  # "deny" | "approve" | "warn"
    detail: str  # never contains argument values over 80 chars or secrets


def _short(value: str) -> str:
    return value if len(value) <= 80 else value[:77] + "..."


@functools.lru_cache(maxsize=32)
def _compiled(patterns: tuple[str, ...]) -> tuple[tuple[int, re.Pattern[str]], ...]:
    out = []
    for index, pattern in enumerate(patterns):
        try:
            out.append((index, re.compile(pattern)))
        except re.error:
            continue  # Task 2 validates deny.patterns at load; never raise on the hot path
    return tuple(out)


def _iter_strings(value: Any, depth: int = 0) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif depth < 10 and isinstance(value, dict):
        for item in value.values():
            yield from _iter_strings(item, depth + 1)
    elif depth < 10 and isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_strings(item, depth + 1)


def _shell_commands(args: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for key in _SHELL_KEYS:
        value = args.get(key)
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
            out.append("\n".join(value))
    return out


def current_branch(cwd: str | None) -> str | None:
    """Branch from ``.git/HEAD`` found by walking up from ``cwd``; None when unknown/detached."""
    if not cwd:
        return None
    directory = os.path.abspath(cwd)
    for _ in range(_MAX_GIT_WALK):
        dot_git = os.path.join(directory, ".git")
        head = None
        try:
            if os.path.isdir(dot_git):
                head = os.path.join(dot_git, "HEAD")
            elif os.path.isfile(dot_git):
                with open(dot_git, encoding="utf-8") as handle:
                    line = handle.readline().strip()
                if line.startswith("gitdir:"):
                    head = os.path.join(directory, line[len("gitdir:") :].strip(), "HEAD")
            if head is not None:
                with open(head, encoding="utf-8") as handle:
                    ref = handle.readline().strip()
                prefix = "ref: refs/heads/"
                return ref[len(prefix) :] if ref.startswith(prefix) and len(ref) > len(prefix) else None
        except OSError:
            return None
        parent = os.path.dirname(directory)
        if parent == directory:
            return None
        directory = parent
    return None


def _inside(path: str, workdir: str) -> bool:
    return path != workdir and path.startswith(workdir.rstrip(os.sep) + os.sep)


def _classify(raw: str, base: str | None, workdir: str | None, allow_self: bool = False) -> tuple[str, bool]:
    """Return (``inside``|``outside``|``unresolved``, is_glob) for a delete target."""
    if "$" in raw or "`" in raw or "{" in raw:
        return "unresolved", False
    path = os.path.expanduser(raw) if raw.startswith("~") else raw
    if path.startswith("~"):
        return "unresolved", False  # unknown user
    is_glob = any(c in path for c in _GLOB_CHARS)
    if is_glob:
        first = min(path.index(c) for c in _GLOB_CHARS if c in path)
        tail = path[path.rfind("/", 0, first) + 1 :].split("/")
        if ".." in tail or ".*" in tail:  # ``.*`` also matches the parent directory
            return "unresolved", True
        path = path[: path.rfind("/", 0, first) + 1] or "."
    if workdir is None or (not os.path.isabs(path) and base is None):
        return "unresolved", is_glob
    resolved = os.path.realpath(os.path.join(base or "", path))
    wd = os.path.realpath(workdir)
    if _inside(resolved, wd) or (resolved == wd and (is_glob or allow_self)):
        return "inside", is_glob
    return "outside", is_glob


def _next_cwd(base: str | None, args: list[str]) -> str | None:
    target = next((a for a in args if not a.startswith("-") or a == "-"), "~")
    if target == "-" or "$" in target or "`" in target:
        return None
    target = os.path.expanduser(target)
    if target.startswith("~") or (not os.path.isabs(target) and base is None):
        return None
    return os.path.realpath(os.path.join(base or "", target))


Emit = Callable[..., None]


def _check_delete_targets(targets: list[str], base: str | None, workdir: str | None, emit: Emit, allow_self: bool) -> None:
    for target in targets:
        state, is_glob = _classify(target, base, workdir, allow_self)
        if state == "outside":
            emit("rm-rf-outside-workdir", "recursive delete outside the working folder: " + _short(target))
        if state == "unresolved" or (state == "outside" and is_glob):
            emit("rm-rf-unresolved", "recursive delete target cannot be resolved: " + _short(target), "approve", "rm-rf-outside-workdir")


def _rm(args: list[str], base: str | None, workdir: str | None, emit: Emit) -> None:
    recursive, options_done, targets = False, False, []
    for arg in args:
        if options_done or not arg.startswith("-") or arg == "-":
            targets.append(arg)
        elif arg == "--":
            options_done = True
        elif arg.startswith("--"):
            recursive = recursive or arg == "--recursive"
        elif "r" in arg or "R" in arg:
            recursive = True
    if not recursive:
        return
    if not targets:  # operands arrive on stdin (xargs / find | ...)
        emit("rm-rf-outside-workdir", "recursive delete with targets supplied on stdin")
        return
    _check_delete_targets(targets, base, workdir, emit, allow_self=False)


def _find(args: list[str], base: str | None, workdir: str | None, emit: Emit) -> None:
    deletes = "-delete" in args or any(
        a in ("-exec", "-execdir", "-ok") and i + 1 < len(args) and os.path.basename(args[i + 1]) == "rm"
        for i, a in enumerate(args)
    )
    if not deletes:
        return
    starts: list[str] = []
    for arg in args:
        if arg in ("-H", "-L", "-P") and not starts:
            continue
        if arg.startswith("-") or arg in ("(", "!", ")"):
            break
        starts.append(arg)
    _check_delete_targets(starts or ["."], base, workdir, emit, allow_self=True)


def _git_push(args: list[str], base: str | None, emit: Emit) -> None:
    i, where = 0, base
    while i < len(args) and args[i].startswith("-"):
        if args[i] == "-C" and i + 1 < len(args):
            where = os.path.join(where or "", args[i + 1]) if where else None
        i += 2 if args[i] in _GIT_VALUE_FLAGS else 1
    if args[i : i + 1] != ["push"]:
        return
    force, all_refs, tags_only, positionals, options_done, j = False, False, False, [], False, i + 1
    while j < len(args):
        arg = args[j]
        if options_done or not arg.startswith("-"):
            positionals.append(arg)
        elif arg == "--":
            options_done = True
        elif arg in _PUSH_VALUE_FLAGS:
            j += 1
        elif arg.startswith("--"):
            name = arg.split("=", 1)[0]
            force = force or name in _FORCE_FLAGS
            all_refs = all_refs or name in ("--all", "--mirror")
            tags_only = tags_only or name == "--tags"
        else:
            force = force or "f" in arg or "d" in arg
        j += 1
    refspecs = positionals[1:]
    if force and all_refs:  # every branch, main included
        emit("force-push-main", "force push of all branches")
        return
    if not refspecs:
        if force:
            _force_on_branch(current_branch(where), emit)
        elif not tags_only and current_branch(where) in _MAIN:
            # R62: a plain `git push [remote]` pushes the current branch; on main it is a deploy.
            # No cwd or an unreadable HEAD gives None, so the push is not held.
            emit("deploy", "git push of the main branch")
        return
    for spec in refspecs:
        forced = force or spec.startswith("+") or spec.startswith(":")
        name = spec.lstrip("+").split(":", 1)[-1]
        name = name[len("refs/heads/") :] if name.startswith("refs/heads/") else name
        if name == "HEAD":
            branch = current_branch(where)
            if forced:
                _force_on_branch(branch, emit)
            elif branch in _MAIN:
                emit("deploy", "git push of the main branch")
        elif name in _MAIN:
            if forced:
                emit("force-push-main", "force push to " + name)
            else:
                emit("deploy", "git push of " + name)


def _force_on_branch(branch: str | None, emit: Emit) -> None:
    if branch is None:
        emit("force-push-main", "force push with an unknown current branch", "approve")
    elif branch in _MAIN:
        emit("force-push-main", "force push to " + branch)


def _install_source(args: list[str]) -> bool:
    return any(_SOURCE.match(a) for a in args)


def _subcommand_text(head: str, args: list[str]) -> str:
    """``head`` plus args with leading global flags (``-n prod``, ``--profile=x``) removed."""
    value_flags = _GLOBAL_VALUE_FLAGS.get(head)
    if value_flags is None:
        return " ".join([head] + args)
    i = 0
    while i < len(args) and args[i].startswith("-") and args[i] != "--":
        i += 2 if args[i] in value_flags else 1
    return " ".join([head] + args[i:])


def _analyse_segment(seg: list[str], text: str, emit: Emit) -> None:
    rule_text = _subcommand_text(os.path.basename(seg[0]), seg[1:])
    for rule, regex in _TEXT_RULES:
        if regex.search(rule_text):
            emit(rule, "matched the " + rule + " rule")
    if _INSTALL.match(text) and (_install_source(seg[1:]) or "marketplace add" in text):
        emit("unofficial-install", "install from a non-official source")
    elif _PIP_GIT.match(text) and any(a.startswith("git+") for a in seg[1:]):
        emit("unofficial-install", "install from a git source")


@functools.lru_cache(maxsize=4)
def _parsed(command: str) -> Any:
    """Tokenise once per call: the shell rules and self-tamper share the same capped parse."""
    return segments(command)


def _analyse_shell(command: str, call: ToolCall, deny_patterns: tuple[str, ...], emit: Emit) -> None:
    base = call.cwd
    compiled = _compiled(deny_patterns)
    if len(command) > _MAX_SCAN:
        emit("input-too-large", "shell command too large to inspect fully", "approve", always=True)
        # Regex-only rules (the user's deny.patterns) still read the whole capped prefix so a
        # match keeps its own effect. Token-based built-ins only see the first _OVERSIZE_PARSE
        # characters (shlex is too slow for more) and degrade to the approval above beyond that.
        prefix = command[:_MAX_SCAN]
        for index, regex in compiled:
            if regex.search(prefix):
                emit("deny-pattern", f"matched deny.patterns entry {index + 1}", "deny", always=True)
        command = command[:_OVERSIZE_PARSE]
    parsed = _parsed(command)
    if getattr(parsed, "truncated", False):
        emit("input-too-large", "shell command has too many parts to inspect fully", "approve", always=True)
    if getattr(parsed, "too_deep", False):
        emit("input-too-nested", "shell command is nested too deeply (eval or sh -c) to inspect", "deny", always=True)
    for seg in parsed:
        head = os.path.basename(seg[0])
        args = seg[1:]
        text = " ".join([head] + args)
        for index, regex in compiled:
            if regex.search(text):
                emit("deny-pattern", f"matched deny.patterns entry {index + 1}", "deny", always=True)
        if head in ("cd", "pushd"):
            base = _next_cwd(base, args)
        elif head == "rm":
            _rm(args, base, call.cwd, emit)
        elif head == "find":
            _find(args, base, call.cwd, emit)
        elif head == "git":
            _git_push(args, base, emit)
        _analyse_segment([head] + args, text, emit)


_TAMPER_SUBCOMMANDS = ("allow-once", "login", "logout", "init", "telemetry")
# Anchors are matched first (cheap, linear); each hit then inspects a bounded window of the same
# command line. A single lazy regex with {0,200} gaps was quadratic on repeated anchors.
_CLI_ANCHOR = re.compile(r"agentsentinel(?:-runtime)?(?:\.exe|\.cmd)?[ \t]")
_PY_ANCHOR = re.compile(r"-m[ \t]+(?:agent_sentinel|agentsentinel_local)[\w.]*[ \t]|agentsentinel[^;&|\n \t]{0,100}run\.py[ \t]")
_SUBCOMMAND = re.compile(r"(?<![\w-])(?:allow-once|login|logout|init|telemetry)(?![\w-])")
_BREAK = re.compile(r"[;&|\n]")
_WINDOW = 200


def _line_after(text: str, end: int) -> str:
    window = text[end : end + _WINDOW]
    cut = _BREAK.search(window)
    return window[: cut.start()] if cut else window


def _runs_tamper_text(text: str) -> bool:
    """Regex-level self-tamper forms over lowercased text (the whole capped prefix, linear)."""
    for m in _CLI_ANCHOR.finditer(text):
        if _SUBCOMMAND.search(_line_after(text, m.end())):
            return True
    for m in _PY_ANCHOR.finditer(text):
        before = text[max(0, m.start() - _WINDOW) : m.start()]
        cut = max(before.rfind(c) for c in ";&|\n")
        if "python" in before[cut + 1 :] and _SUBCOMMAND.search(_line_after(text, m.end())):
            return True
    return False


_TAMPER_PATHS = (
    ".config/agentsentinel",
    ".local/state/agentsentinel",
    "agentsentinel/policy.yaml",
    "agentsentinel/local.json",
    "allow_once.json",
    "appdata\\agentsentinel",
    "appdata/agentsentinel",
)
_PATH_KEYS = frozenset(
    {"file_path", "filepath", "path", "paths", "file", "files", "filename", "target_file", "notebook_path"}
)
_PATCH_KEYS = frozenset({"command", "patch", "input", "diff"})
_PATCH_HEADERS = ("*** ", "+++ ", "--- ", "diff ")


def _tamper_needles() -> tuple[str, ...]:
    literals = [str(paths.config_dir()).lower(), str(paths.state_dir()).lower()]
    return _TAMPER_PATHS + tuple(x for x in literals if x)


def _refers_to_own_files(text: str, needles: tuple[str, ...] | None = None) -> bool:
    flat = text.lower()
    lowered = flat.replace("\\", "/")
    return any(n in flat or n.replace("\\", "/") in lowered for n in (needles or _tamper_needles()))


def _runs_tamper_cli(seg: list[str]) -> bool:
    """True when our CLI appears anywhere in the (dequoted) segment with a tamper subcommand after it.

    One forward pass, so the cost is linear in the segment however it is padded.
    """
    cli_seen = py_seen = ours = sub_after_py = False
    prev = ""
    for token in seg:
        name = os.path.basename(token).lower()
        for ext in (".exe", ".cmd"):
            if name.endswith(ext):
                name = name[: -len(ext)]
        if token in _TAMPER_SUBCOMMANDS:
            if cli_seen:
                return True
            sub_after_py = sub_after_py or py_seen
        if name in ("agentsentinel", "agentsentinel-runtime"):
            cli_seen = True
        elif name.startswith("python"):
            py_seen = True
        elif py_seen and (
            (prev == "-m" and token.startswith(("agent_sentinel", "agentsentinel_local")))
            or (name.endswith("run.py") and "agentsentinel" in os.path.dirname(token).lower().replace("-", "").replace("_", ""))
        ):
            ours = True
        if py_seen and ours and sub_after_py:
            return True
        prev = token
    return False


def _write_paths(args: dict[str, Any]) -> Iterator[str]:
    for key, value in args.items():
        k = str(key).lower()
        if k in _PATH_KEYS:
            yield from _iter_strings(value)
        elif k in _PATCH_KEYS and isinstance(value, str):
            for line in value[:_MAX_SCAN].splitlines():
                if line.startswith(_PATCH_HEADERS):
                    yield line


def _self_tamper(call: ToolCall, emit: Emit) -> None:
    detail = "change to AgentSentinel's own settings or approvals"

    needles = _tamper_needles()  # resolved once per call, not once per segment

    def hit() -> None:
        emit("self-tamper", detail, "deny", always=True)

    if call.kind == "shell":
        for command in _shell_commands(call.args):
            oversized = len(command) > _MAX_SCAN
            command = command[:_MAX_SCAN]
            # C-speed scans over the whole capped input, also with quotes removed (dequoting
            # defeats `"agentsentinel-runtime"` and `.config/"agentsentinel"`).
            unquoted = command.replace('"', "").replace("'", "")
            for text in (command, unquoted):
                lowered = text.lower()
                if _runs_tamper_text(lowered) or _refers_to_own_files(text, needles):
                    return hit()
            # The token pass shares the parse the shell rules did (same prefix, same cache entry).
            parsed = _parsed(command[:_OVERSIZE_PARSE] if oversized else command)
            if any(_runs_tamper_cli(seg) for seg in parsed):
                return hit()
            if _refers_to_own_files("\n".join(" ".join(seg) for seg in parsed), needles):
                return hit()
    if call.kind != "file_read":
        for text in _write_paths(call.args):
            if _refers_to_own_files(text[:_MAX_SCAN], needles):
                return hit()


_KEY_NEEDLE = "agentsentinel/key"
_DIR_NEEDLES = (".config/agentsentinel", "appdata/agentsentinel", "appdata/roaming/agentsentinel")


def _edge(char: str) -> bool:
    return char.isalnum() or char in "_.-"


def _occurrences(flat: str, needle: str) -> Iterator[int]:
    i = flat.find(needle)
    while i != -1:
        yield i
        i = flat.find(needle, i + 1)


def _key_hit(flat: str, needle: str) -> bool:
    """``needle`` (`.../key`) as a whole path ending: key is the final component."""
    for i in _occurrences(flat, needle):
        j = i + len(needle)
        if (i == 0 or not _edge(flat[i - 1])) and (j == len(flat) or not (_edge(flat[j]) or flat[j] == "/")):
            return True
    return False


def _dir_hit(flat: str, needle: str, whole: bool) -> bool:
    """``needle`` names the directory itself or a glob rooted in it; ``whole``: the value is that path."""
    for i in _occurrences(flat, needle):
        if i and _edge(flat[i - 1]):
            continue
        if whole and any(c.isspace() for c in flat[:i]):
            continue
        j = i + len(needle)
        if j == len(flat) or (flat[j] != "/" and not _edge(flat[j])):
            return True
        if flat[j] != "/":
            continue
        k = j
        while k < len(flat) and flat[k] == "/":
            k += 1
        rest = flat[k:].split(None, 1)[0] if flat[k:k + 1] and not flat[k].isspace() else ""
        if not rest or any(c in rest.split("/", 1)[0] for c in "*?["):
            return True
    return False


def _names_key(text: str, cfg: str, shell: bool, joined: bool = False) -> bool:
    """True when ``text`` names the plugin key file, or (shell: anywhere; else: as the whole value) its directory."""
    flat = text.lower()
    if "agentsentinel" not in flat and cfg not in flat.replace("\\", "/"):
        return False
    variants = {flat}
    if "\\" in flat:
        variants = {flat.replace("\\", "/"), flat.replace("\\", "")}
    for variant in variants:
        # a root+glob join is a guess, so a bare `agentsentinel/key` (any project dir may be called
        # that) is not enough there: it must be spelled through the real config location
        needles = (cfg + "/key", *(n + "/key" for n in _DIR_NEEDLES)) if joined else (_KEY_NEEDLE, cfg + "/key")
        if any(_key_hit(variant, n) for n in needles):
            return True
        stripped = variant.strip()
        for needle in (*_DIR_NEEDLES, cfg):
            if _dir_hit(variant if shell else stripped, needle, not shell):
                return True
    return False


_ROOT_KEYS = frozenset({"path", "dir", "directory", "root", "cwd", "folder"})
_GLOB_KEYS = frozenset({"glob", "include", "file_pattern"})  # always file globs
_GLOB_TOOLS = frozenset({"glob", "globfiles", "glob_files", "find_files", "file_search"})  # `pattern` is a file glob


def _normalised(text: str) -> str:
    """Each path-like word with ``//``, ``/./``, a trailing ``/.`` and ``..`` resolved (lexical only)."""
    if "/" not in text:
        return text
    return " ".join(posixpath.normpath(w) if "/" in w else w for w in text.split())


def _search_roots(tool: str, args: dict[str, Any], cwd: str | None) -> Iterator[str]:
    """``root/glob`` for file-glob arguments: the glob is evaluated under the root.

    Grep's ``pattern`` is a content regex, never joined; only Glob-style tools' ``pattern``
    and the ``glob``/``include`` arguments are.
    """
    keys = _GLOB_KEYS | ({"pattern"} if tool.lower() in _GLOB_TOOLS else frozenset())
    roots = [v for k, v in args.items() if str(k).lower() in _ROOT_KEYS and isinstance(v, str) and v]
    if cwd:
        roots.append(cwd)
    for key, value in args.items():
        if str(key).lower() in keys and isinstance(value, str) and value:
            for root in roots:
                yield root[:_MAX_SCAN].rstrip("/\\") + "/" + value[:_MAX_SCAN].lstrip("/\\")


def _secret_read(call: ToolCall, emit: Emit) -> None:
    """Deny any call (any kind) whose arguments or cwd name the sign-in key or its directory."""
    cfg = str(paths.config_dir()).lower().replace("\\", "/")
    texts = list(_iter_strings(call.args))
    if call.cwd:
        texts.append(call.cwd.rstrip("/\\") + "/")  # a search rooted at the cwd reads the cwd
    joined_from = len(texts)
    texts.extend(_search_roots(call.tool, call.args, call.cwd))
    shell = call.kind == "shell"
    for index, raw in enumerate(texts):
        text = raw[:_MAX_SCAN]
        joined = index >= joined_from
        # also with quotes removed (`.config/"agentsentinel"/key` is the same file to a shell) and
        # with the path spelled plainly (`/./`, `//`, `..`)
        for candidate in (text, text.replace('"', "").replace("'", "")):
            if _names_key(candidate, cfg, shell, joined) or _names_key(_normalised(candidate), cfg, shell, joined):
                emit("secret-read", "reads the AgentSentinel sign-in key", "deny", always=True)
                return


# Public names for the fail rule (engine.fail_decision), which reuses the secret-read matching.
secret_read = _secret_read
iter_strings = _iter_strings


def _matches(name: str, globs: tuple[str, ...]) -> str | None:
    lowered = name.lower()
    for pattern in globs:
        if fnmatch.fnmatchcase(lowered, pattern.lower()):
            return pattern
    return None


def detect(call: ToolCall, policy: Any) -> list[Finding]:
    """Findings for one tool call, one per rule id, strongest effect kept."""
    found: dict[str, Finding] = {}

    def effect_of(rule_id: str) -> str | None:
        for effect, enabled in (
            ("deny", policy.deny_builtin),
            ("approve", policy.approve_builtin),
            ("warn", policy.warn_builtin),
        ):
            if rule_id in enabled:
                return effect
        return None

    def emit(rule_id: str, detail: str, effect: str | None = None, gate: str | None = None, always: bool = False) -> None:
        if not always and effect_of(gate or rule_id) is None:
            return
        chosen = effect or effect_of(rule_id) or "deny"
        old = found.get(rule_id)
        if old is None or _STRENGTH[chosen] > _STRENGTH[old.effect]:
            found[rule_id] = Finding(rule_id, chosen, detail)

    glob = _matches(call.tool, policy.deny_tools)
    if glob is not None:
        rule = "delete-volume" if "volume" in glob.lower() else (
            "delete-database" if "database" in glob.lower() or "db" in glob.lower() else "deny-tool"
        )
        # An explicit list is enforced on its own: turning a built-in off never disables it.
        emit(rule, "tool name matches a deny.tools entry", "deny", always=True)
    if _matches(call.tool, policy.approve_tools) is not None:
        emit("payment", "tool name matches an approve.tools entry", "approve", always=True)

    for text in () if call.kind in _SQL_SKIP_KINDS else _iter_strings(call.args):
        if len(text) > _MAX_SCAN:
            emit("input-too-large", "argument too large to inspect fully", "approve", always=True)
            text = text[:_MAX_SCAN]
        if _SQL_DROP.search(text):
            emit("sql-drop", "DROP statement in tool arguments")
        if call.kind in _SQL_TRUNCATE_KINDS and _SQL_TRUNCATE.search(text):
            emit("sql-truncate", "TRUNCATE statement in tool arguments")

    if call.kind == "shell":
        for command in _shell_commands(call.args):
            _analyse_shell(command, call, policy.deny_patterns, emit)
    _secret_read(call, emit)
    _self_tamper(call, emit)
    return list(found.values())
