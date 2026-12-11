"""Table-driven tests for shell command segmenting."""
from __future__ import annotations

import pytest

from agentsentinel_local.shell import segments

CASES = [
    ("simple", "ls -la", [["ls", "-la"]]),
    ("semicolon", "a; b", [["a"], ["b"]]),
    ("and", "cd / && rm -rf *", [["cd", "/"], ["rm", "-rf", "*"]]),
    ("or", "a || b", [["a"], ["b"]]),
    ("pipe", "cat x | grep y", [["cat", "x"], ["grep", "y"]]),
    ("newline", "a\nb", [["a"], ["b"]]),
    ("background", "a & b", [["a"], ["b"]]),
    ("redirect_amp_not_split", "a 2>&1", [["a", "2>&1"]]),
    ("quoted_separator_kept", "echo 'a; b && c'", [["echo", "a; b && c"]]),
    ("sudo", "sudo rm -rf ~", [["rm", "-rf", "~"]]),
    ("sudo_user_flag", "sudo -u root rm -rf /x", [["rm", "-rf", "/x"]]),
    ("env_prefix", "env FOO=1 rm -rf x", [["rm", "-rf", "x"]]),
    ("env_assignment", "FOO=1 rm -rf x", [["rm", "-rf", "x"]]),
    ("nohup_time", "nohup time rm x", [["rm", "x"]]),
    ("xargs", "find . | xargs rm -rf", [["find", "."], ["rm", "-rf"]]),
    ("xargs_flags", "xargs -n 1 -I {} rm -rf {}", [["rm", "-rf", "{}"]]),
    ("command_exec", "command exec rm x", [["rm", "x"]]),
    ("timeout", "timeout 10 rm x", [["rm", "x"]]),
    ("bash_c", 'bash -c "psql -c \'DROP TABLE x\'"', [["psql", "-c", "DROP TABLE x"]]),
    ("sh_lc", "sh -lc 'rm -rf /; ls'", [["rm", "-rf", "/"], ["ls"]]),
    ("sudo_bash_c", "sudo bash -c 'rm -rf /'", [["rm", "-rf", "/"]]),
    ("zsh_c_nested", "zsh -c \"bash -c 'rm x'\"", [["rm", "x"]]),
    ("eval", "eval rm -rf /x", [["rm", "-rf", "/x"]]),
    ("command_substitution", "echo $(rm -rf /x)", [["rm", "-rf", "/x"], ["echo", "$SUBST"]]),
    ("backticks", "echo `rm -rf /x`", [["rm", "-rf", "/x"], ["echo", "$SUBST"]]),
    ("subshell", "(cd / && rm -rf *)", [["cd", "/"], ["rm", "-rf", "*"]]),
    ("brace_group", "{ rm -rf /x; }", [["rm", "-rf", "/x"]]),
    ("escaped_semicolon", "find . -exec rm {} \\;", [["find", ".", "-exec", "rm", "{}", ";"]]),
    ("substitution_as_target", "rm -rf $(pwd)/x", [["pwd"], ["rm", "-rf", "$SUBST/x"]]),
    ("quoted_substitution", 'echo "$(rm x)"', [["rm", "x"], ["echo", "$SUBST"]]),
    ("line_continuation", "rm -rf \\\n/", [["rm", "-rf", "/"]]),
    ("line_continuation_in_word", "r\\\nm -rf /x", [["rm", "-rf", "/x"]]),
    ("continuation_kept_in_single_quotes", "echo 'a\\\nb'", [["echo", "a\\\nb"]]),
    ("continuation_after_apostrophe_in_double", "echo \"it's\" \\\nrm x", [["echo", "it's", "rm", "x"]]),
    ("empty", "", []),
]


@pytest.mark.parametrize("command,expected", [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_segments(command: str, expected: list) -> None:
    result = segments(command)
    assert list(map(list, result)) == expected
    assert result.unparsed is False  # type: ignore[attr-defined]


def test_unparsed_quote_falls_back_to_whitespace_split() -> None:
    result = segments("rm -rf 'unterminated")
    assert result.unparsed is True  # type: ignore[attr-defined]
    assert list(map(list, result)) == [["rm", "-rf", "unterminated"]]


def test_recursion_depth_is_bounded() -> None:
    command = "rm x"
    for _ in range(12):
        command = "bash -c " + repr(command)
    result = segments(command)  # must terminate
    assert isinstance(result, list)


def test_segment_count_is_capped_and_flagged() -> None:
    result = segments("ls;" * 5000)
    assert len(result) <= 500
    assert result.truncated is True  # type: ignore[attr-defined]
    assert segments("ls; ls").truncated is False  # type: ignore[attr-defined]
