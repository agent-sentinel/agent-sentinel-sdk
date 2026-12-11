from __future__ import annotations

import pytest

from agentsentinel_local import yaml_lite
from agentsentinel_local.yaml_lite import YamlLiteError

SAMPLE = {
    "version": 1,
    "mode": "enforce",
    "budget": {"daily_usd": 5.5, "enabled": True, "note": None},
    "tags": ["a", "b c", "d"],
    "rules": [
        {"name": "no-rm", "match": {"tool": "Bash", "pattern": "rm -rf # x: y"}, "deny": True},
        {"name": "second", "limits": [1, 2, 3]},
    ],
    "empty_map": {},
    "empty_list": [],
    "tricky": ["true", "null", "123", "1.5", "- dash", "", "  pad ", "it's", 'say "hi"', "a\nb"],
    "neg": -3,
    "nested": {"a": {"b": {"c": [{"d": 1, "e": [1, 2]}]}}},
}


def test_roundtrip() -> None:
    assert yaml_lite.loads(yaml_lite.dumps(SAMPLE)) == SAMPLE


def test_dumps_matches_pyyaml() -> None:
    yaml = pytest.importorskip("yaml")
    assert yaml.safe_load(yaml_lite.dumps(SAMPLE)) == SAMPLE


def test_loads_comments_blank_lines_and_scalars() -> None:
    text = """
# top comment
a: 1   # trailing
b: 2.5

c: true
d: false
e: null
f: "x # not comment: yes"
g: 'single # q'
h: plain # comment
i: ~
list:
  - 1
  - two

  # inner comment
  - key: v
    other: 2
"""
    assert yaml_lite.loads(text) == {
        "a": 1, "b": 2.5, "c": True, "d": False, "e": None,
        "f": "x # not comment: yes", "g": "single # q", "h": "plain", "i": None,
        "list": [1, "two", {"key": "v", "other": 2}],
    }


def test_loads_list_at_parent_indent() -> None:
    assert yaml_lite.loads("k:\n- 1\n- 2\n") == {"k": [1, 2]}


def test_loads_empty() -> None:
    assert yaml_lite.loads("") is None
    assert yaml_lite.loads("# only comment\n") is None


@pytest.mark.parametrize(
    "text,line",
    [
        ("a:\n\tb: 1\n", 2),
        ("a: {x: {y: {z: 1}}}\n", 1),
        ("ok: 1\nb: &anchor 1\n", 2),
        ("a: 1\n---\nb: 2\n", 2),
        ("a: [1, 2\n", 1),
        ("a: 1\n  b: 2\n", 2),
        ('a: "unterminated\n', 1),
        ("a: 1\na: 2\n", 2),
    ],
)
def test_unsupported_raises_with_line(text: str, line: int) -> None:
    with pytest.raises(YamlLiteError) as exc:
        yaml_lite.loads(text)
    assert exc.value.line == line
    assert isinstance(exc.value, ValueError)


def test_empty_flow_collections_allowed() -> None:
    assert yaml_lite.loads("a: {}\nb: []\n") == {"a": {}, "b": []}


def test_single_quote_escape_with_hash() -> None:
    assert yaml_lite.loads("p: 'it''s # x'\n") == {"p": "it's # x"}
    assert yaml_lite.loads("p: 'a''' # c\n") == {"p": "a'"}


def test_escaped_backslash_before_closing_quote() -> None:
    assert yaml_lite.loads('p: "C:\\\\dir\\\\"  # c\n') == {"p": "C:\\dir\\"}


@pytest.mark.parametrize(
    "obj",
    [
        [[1, 2], [3, [4, 5]], {"a": [{"b": 1}]}],
        [{"a": 1, "b": {"c": [1, 2]}}, "x"],
        {"f": [1e-05, 1.5e20, 0.1, -2.0], "k:ey": 1, "": 2},
        "scalar",
        {"p": "C:\\dir\\", "q": ["a\\", "\\\\"], "r": 'x\\"y'},
        {},
        [],
    ],
)
def test_roundtrip_shapes(obj) -> None:
    text = yaml_lite.dumps(obj)
    assert yaml_lite.loads(text) == obj
    yaml = pytest.importorskip("yaml")
    assert yaml.safe_load(text) == obj


# ------------------------------------------------- single-line flow collections

FLOW_ACCEPTED = [
    "k: [a, b, c]",
    "k: [1, 2.5, true, false, null, x]",
    "k: {a: 1, b: two, c: false, d: null}",
    "k: []",
    "k: {}",
    "k: [a, b,]",
    "k: {a: 1,}",
    "k: [  a  ,   b  ]",
    "k: {  a :  1  ,  b: 2  }",
    'k: ["a,b", \'c]\', "d # e"]',
    "k: {\"a b\": 1, 'c}': \"x, y\"}",
    "k: {a: [1, 2]}",
    "k: [a, b]  # trailing comment",
    'k: ["a # b"]  # comment',
    "- [a, b]\n- {k: v}\n- []",
    "k:\n  - [1, 2]\n  - {a: 1}",
    "k: ['it''s', \"q\\\"uote\", \"tab\\t\"]",
    "outer:\n  inner: {type: number, maximum: 5000}  # cents",
]


def test_flow_list_of_scalars() -> None:
    assert yaml_lite.loads("k: [a, 1, 2.5, true, null, 'q', \"r\"]") == {
        "k": ["a", 1, 2.5, True, None, "q", "r"]
    }


def test_flow_map_of_scalars() -> None:
    assert yaml_lite.loads("k: {a: 1, 'b c': x, \"d\": true}") == {
        "k": {"a": 1, "b c": "x", "d": True}
    }


def test_flow_empty() -> None:
    assert yaml_lite.loads("a: []\nb: {}\nc: [ ]\nd: { }") == {
        "a": [], "b": {}, "c": [], "d": {}
    }


def test_flow_trailing_comma() -> None:
    assert yaml_lite.loads("k: [a, b,]") == {"k": ["a", "b"]}
    assert yaml_lite.loads("k: {a: 1, b: 2,}") == {"k": {"a": 1, "b": 2}}
    with pytest.raises(YamlLiteError):
        yaml_lite.loads("k: [a,,b]")
    with pytest.raises(YamlLiteError):
        yaml_lite.loads("k: [,]")


def test_flow_quoted_specials() -> None:
    assert yaml_lite.loads('k: ["a,b", \'c]\', "d # e"]  # real comment') == {
        "k": ["a,b", "c]", "d # e"]
    }
    assert yaml_lite.loads("k: {'a}': \"b{\"}") == {"k": {"a}": "b{"}}


def test_flow_one_level_nesting() -> None:
    assert yaml_lite.loads("k: {a: [1, 2]}") == {"k": {"a": [1, 2]}}
    assert yaml_lite.loads("k: [{a: 1}, {b: x}]") == {"k": [{"a": 1}, {"b": "x"}]}


@pytest.mark.parametrize("text", ["k: [[[a]]]", "k: {a: {b: {c: 1}}}", "k: [{a: [1]}]"])
def test_flow_too_deep_rejected(text) -> None:
    with pytest.raises(YamlLiteError) as exc:
        yaml_lite.loads("x: 1\n" + text)
    assert exc.value.line == 2


def test_flow_multiline_rejected() -> None:
    with pytest.raises(YamlLiteError) as exc:
        yaml_lite.loads("a: 1\nk: [a,\n  b]\n")
    assert exc.value.line == 2


@pytest.mark.parametrize("text", ["k: [a, b", "k: [a, b # c]", "k: [a, b # c] # d", "k: {a: b # c}", "k: {a: 1", "k: [a, 'b]", "k: [a] b", "k: [a}"])
def test_flow_unclosed_rejected(text) -> None:
    with pytest.raises(YamlLiteError) as exc:
        yaml_lite.loads("a: 1\n" + text)
    assert exc.value.line == 2


def test_flow_duplicate_key_rejected() -> None:
    with pytest.raises(YamlLiteError) as exc:
        yaml_lite.loads("a: 1\nk: {x: 1, y: 2, x: 3}")
    assert exc.value.line == 2


@pytest.mark.parametrize("text", ["k: [a: b]", "k: {a: 1: 2}", "k: {a, b}", "k: {: 1}", "k: [:]"])
def test_flow_stray_punctuation_rejected(text) -> None:
    with pytest.raises(YamlLiteError) as exc:
        yaml_lite.loads(text)
    assert exc.value.line == 1


def test_flow_as_list_item() -> None:
    assert yaml_lite.loads("- [a, b]\n- {k: v}\n- {}") == [["a", "b"], {"k": "v"}, {}]
    assert yaml_lite.loads("k:\n  - [1, 2]\n  - {a: 1, b: [x]}") == {
        "k": [[1, 2], {"a": 1, "b": ["x"]}]
    }


@pytest.mark.parametrize("text", FLOW_ACCEPTED)
def test_flow_matches_pyyaml(text) -> None:
    yaml = pytest.importorskip("yaml")
    assert yaml_lite.loads(text) == yaml.safe_load(text)


def test_flow_roundtrips_through_dumps() -> None:
    value = yaml_lite.loads("k: {a: [1, 2], b: []}")
    assert yaml_lite.loads(yaml_lite.dumps(value)) == value


@pytest.mark.parametrize(
    "line",
    ["k: " + "[" * 65536, "k: " + "{a: " * 16000, "k: [" + "'a'," * 16000, "k: [" + '"\\' * 30000],
)
def test_flow_adversarial_is_fast(line) -> None:
    import time

    start = time.perf_counter()
    try:
        yaml_lite.loads(line)
    except YamlLiteError:
        pass
    assert time.perf_counter() - start < 0.2
