"""Console entry for ``agentsentinel-runtime``: route fast local commands, fail closed on a crash.

Only ``sys`` is imported at module level so a hook spawn pays for nothing else.
"""
import sys

FAST = {"check", "usage", "init", "ledger", "telemetry", "login", "logout", "status", "allow-once"}


def _flag(argv, name):
    for i, tok in enumerate(argv):
        if tok == name and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(name + "="):
            return tok[len(name) + 1:]
    return None


def _blocked():
    try:
        print("AgentSentinel could not evaluate this action and blocked it.", file=sys.stderr)
    except BaseException:  # noqa: BLE001
        pass
    return 2


def _fail_closed(argv):
    """Render a deny for the hook's harness when the whole install is broken."""
    try:
        from . import harness
        from .engine import fail_decision

        io = harness.get(_flag(argv, "--harness") or "")
    except BaseException:  # noqa: BLE001
        return _blocked()
    try:
        out, code = io.render(fail_decision(None, "internal error"), call=None)
        if out:
            sys.stdout.write(out + "\n")
            sys.stdout.flush()
        return code
    except BaseException:  # noqa: BLE001 - last resort: exit 2 blocks on Claude Code, Codex and Grok
        return _blocked()


LOCAL_USAGE = (
    "status | doctor --local [--harness NAME] | login | logout | telemetry on|off|status"
    " | allow-once ID | init | ledger export | check --harness NAME"
)


def _unknown(argv):
    from .naming import program

    name = program()
    if argv:
        print(f"{name}: unknown command {argv[0]!r}", file=sys.stderr)
    print(f"usage: {name} {LOCAL_USAGE}", file=sys.stderr)
    return 2


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if argv and (argv[0] in FAST or (argv[0] == "doctor" and "--local" in argv[1:])):
            from . import cli

            return cli.main(argv)
        try:
            from agent_sentinel.runtime import cli as runtime_cli
        except ModuleNotFoundError as exc:
            if not (exc.name or "").startswith("agent_sentinel"):
                raise
            return _unknown(argv)  # a plugin bundle carries only the local commands
        return runtime_cli.main(argv)
    except BaseException as exc:  # noqa: BLE001 - a broken install must still fail closed
        if argv and argv[0] == "usage":
            return 0
        if argv and argv[0] == "check":
            return _fail_closed(argv)
        if isinstance(exc, SystemExit):
            raise
        if isinstance(exc, KeyboardInterrupt):
            return 130
        try:
            from .naming import program

            name = program()
        except BaseException:  # noqa: BLE001
            name = "agentsentinel-runtime"
        print(f"{name}: failed ({type(exc).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
