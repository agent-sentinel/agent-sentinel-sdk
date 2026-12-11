from __future__ import annotations

import pytest

from agentsentinel_local import presets, yaml_lite
from agentsentinel_local.constraints import validate_constraints
from agentsentinel_local.policy import LocalPolicy, PolicyError, load_policy


def _write(tmp_path, text):
    path = tmp_path / "policy.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _preset(name="coding-agent", **kw):
    return presets.render(name, **kw)


def test_missing_file_is_coding_defaults(tmp_path) -> None:
    policy = load_policy(tmp_path / "nope.yaml")
    assert isinstance(policy, LocalPolicy)
    assert policy.preset == "coding-agent"
    assert policy.daily_cap_usd == 10.0
    assert "rm-rf-outside-workdir" in policy.deny_builtin


@pytest.mark.parametrize("name", presets.NAMES)
def test_both_presets_load(tmp_path, name) -> None:
    policy = load_policy(_write(tmp_path, _preset(name)))
    assert policy.preset == name
    assert policy.daily_cap_usd == 10.0
    assert policy.spend_enabled is True
    assert policy.approve_builtin == ("deploy", "payment")
    assert policy.warn_builtin == ("unofficial-install",)


def test_personal_differs_only_as_specified() -> None:
    coding = load_policy_text("coding-agent")
    personal = load_policy_text("personal-agent")
    assert set(coding.deny_builtin) - set(personal.deny_builtin) == {"rm-rf-outside-workdir", "force-push-main"}
    assert set(personal.approve_tools) - set(coding.approve_tools) == {"*send_money*", "*purchase*"}
    assert coding.argument_constraints == personal.argument_constraints
    assert coding.deny_tools == personal.deny_tools


def load_policy_text(name):
    from agentsentinel_local.policy import parse_policy

    return parse_policy(_preset(name))


def test_value_tool_constraints() -> None:
    policy = load_policy_text("coding-agent")
    ac = policy.argument_constraints
    assert set(ac) == {
        "mcp__stripe__create_refund",
        "mcp__stripe__*payout*",
        "mcp__stripe__*payment_intent*",
        "mcp__shopify*__*refund*",
    }
    assert ac["mcp__stripe__create_refund"]["properties"]["amount"]["maximum"] == 5000
    assert ac["mcp__shopify*__*refund*"]["properties"]["amount"]["maximum"] == 50
    assert policy.value_units["mcp__stripe__create_refund"] == "minor"
    assert policy.value_units["mcp__shopify*__*refund*"] == "major"
    spec = ac["mcp__stripe__create_refund"]
    assert validate_constraints({"amount": 4000}, spec) == []
    assert validate_constraints({"amount": 9000}, spec)
    assert validate_constraints({"amount": "lots"}, spec)
    assert validate_constraints({"other": 1}, spec)


@pytest.mark.parametrize("name", presets.NAMES)
def test_pyyaml_agrees_with_yaml_lite(name) -> None:
    yaml = pytest.importorskip("yaml")
    text = _preset(name)
    assert yaml.safe_load(text) == yaml_lite.loads(text)


def test_render_options() -> None:
    policy = load_policy_text("coding-agent")
    from agentsentinel_local.policy import parse_policy

    p = parse_policy(_preset(daily_cap_usd=2.5, spend_enabled=False))
    assert p.daily_cap_usd == 2.5 and p.spend_enabled is False
    assert policy.spend_enabled is True
    with pytest.raises(ValueError):
        presets.render("nope")


def test_unknown_builtin_rejected(tmp_path) -> None:
    text = _preset().replace("- sql-drop", "- sql-explode")
    with pytest.raises(PolicyError, match="sql-explode"):
        load_policy(_write(tmp_path, text))


def test_bad_yaml_names_line(tmp_path) -> None:
    with pytest.raises(PolicyError, match="line 2"):
        load_policy(_write(tmp_path, "version: 1\ndeny: {a: 1, a: 2}\n"))


def test_negative_cap_rejected(tmp_path) -> None:
    with pytest.raises(PolicyError, match="daily_cap_usd"):
        load_policy(_write(tmp_path, "version: 1\nspend:\n  daily_cap_usd: -1\n"))


@pytest.mark.parametrize("bad", ["true", "'10'"])
def test_cap_must_be_number(tmp_path, bad) -> None:
    with pytest.raises(PolicyError, match="daily_cap_usd"):
        load_policy(_write(tmp_path, f"spend:\n  daily_cap_usd: {bad}\n"))


@pytest.mark.parametrize("word", ["yes", "no", "on", "off", "Yes", "ON"])
def test_spend_enabled_must_be_bool(tmp_path, word) -> None:
    with pytest.raises(PolicyError, match=r"spend\.enabled.*true or false"):
        load_policy(_write(tmp_path, f"spend:\n  enabled: {word}\n"))


def test_float_cap_ok(tmp_path) -> None:
    assert load_policy(_write(tmp_path, "spend:\n  daily_cap_usd: 0.5\n")).daily_cap_usd == 0.5


def test_unknown_top_level_key(tmp_path) -> None:
    with pytest.raises(PolicyError, match="colour"):
        load_policy(_write(tmp_path, "colour: red\n"))


def test_unknown_section_key(tmp_path) -> None:
    with pytest.raises(PolicyError, match="bogus"):
        load_policy(_write(tmp_path, "deny:\n  bogus: []\n"))


def test_version_must_be_1(tmp_path) -> None:
    with pytest.raises(PolicyError, match="version"):
        load_policy(_write(tmp_path, "version: 2\n"))


def test_invalid_regex_names_index(tmp_path) -> None:
    with pytest.raises(PolicyError, match=r"deny\.patterns\[1\]"):
        load_policy(_write(tmp_path, 'deny:\n  patterns:\n    - "ok"\n    - "(unclosed"\n'))


def test_valid_pattern_loaded(tmp_path) -> None:
    policy = load_policy(_write(tmp_path, 'deny:\n  patterns:\n    - "curl .*\\\\| sh"\n'))
    assert len(policy.deny_patterns) == 1


def test_constraint_value_must_be_mapping(tmp_path) -> None:
    with pytest.raises(PolicyError, match="argument_constraints"):
        load_policy(_write(tmp_path, 'argument_constraints:\n  "mcp__x__y": 5\n'))


def test_value_units_enum(tmp_path) -> None:
    with pytest.raises(PolicyError, match="value_units"):
        load_policy(_write(tmp_path, 'value_units:\n  "mcp__x__y": cents\n'))


def test_non_mapping_document(tmp_path) -> None:
    with pytest.raises(PolicyError):
        load_policy(_write(tmp_path, "- a\n- b\n"))


def _coding():
    return load_policy_text("coding-agent")


def test_spend_only_file_keeps_preset_protection(tmp_path) -> None:
    policy = load_policy(_write(tmp_path, "spend:\n  enabled: true\n"))
    base = _coding()
    assert policy.deny_builtin == base.deny_builtin and policy.deny_builtin
    assert policy.approve_builtin == base.approve_builtin
    assert policy.daily_cap_usd == 10.0
    assert len(policy.argument_constraints) == 4


def test_version_only_and_bare_section_fall_back(tmp_path) -> None:
    base = _coding()
    assert load_policy(_write(tmp_path, "version: 1\n")).deny_builtin == base.deny_builtin
    assert load_policy(_write(tmp_path, "deny:\n")).deny_builtin == base.deny_builtin
    assert load_policy(_write(tmp_path, "approve:\n  builtin:\n")).approve_builtin == base.approve_builtin
    assert load_policy(_write(tmp_path, "argument_constraints:\n")).argument_constraints == base.argument_constraints


def test_missing_subkey_falls_back_but_present_wins(tmp_path) -> None:
    base = _coding()
    policy = load_policy(_write(tmp_path, "deny:\n  tools:\n    - \"*x*\"\n"))
    assert policy.deny_tools == ("*x*",)
    assert policy.deny_builtin == base.deny_builtin


def test_explicit_empty_means_none(tmp_path) -> None:
    text = "deny:\n  builtin: []\n  tools: []\nargument_constraints: {}\nvalue_units: {}\n"
    policy = load_policy(_write(tmp_path, text))
    assert policy.deny_builtin == () and policy.deny_tools == ()
    assert policy.argument_constraints == {} and policy.value_units == {}
    assert policy.approve_builtin == _coding().approve_builtin


def test_personal_preset_is_the_fallback_base(tmp_path) -> None:
    policy = load_policy(_write(tmp_path, "preset: personal-agent\n"))
    assert "*purchase*" in policy.approve_tools
    assert "force-push-main" not in policy.deny_builtin


def test_unknown_preset_rejected(tmp_path) -> None:
    with pytest.raises(PolicyError, match="my-preset"):
        load_policy(_write(tmp_path, "preset: my-preset\n"))


@pytest.mark.parametrize(
    "body,match",
    [
        ("    required: amount\n", r"mcp__x__y\.required"),
        ("    required:\n      - 1\n", r"mcp__x__y\.required"),
        ("    properties: 5\n", r"mcp__x__y\.properties"),
        ("    properties:\n      amount: 5\n", r"properties\.amount"),
        ("    properties:\n      amount:\n        type: money\n", r"amount\.type"),
        ("    properties:\n      amount:\n        maximum: true\n", r"amount\.maximum"),
        ("    properties:\n      amount:\n        minimum: lots\n", r"amount\.minimum"),
        ("    properties:\n      amount:\n        maximum: .inf\n", r"amount\.maximum"),
    ],
)
def test_constraint_inner_shape(tmp_path, body, match) -> None:
    with pytest.raises(PolicyError, match=match):
        load_policy(_write(tmp_path, 'argument_constraints:\n  "mcp__x__y":\n' + body))


def test_policy_with_flow_syntax_loads(tmp_path) -> None:
    text = (
        "deny:\n"
        '  builtin: [sql-drop, sql-truncate, "rm-rf-outside-workdir"]\n'
        "argument_constraints:\n"
        '  "mcp__stripe__create_refund":\n'
        "    required: [amount]\n"
        "    properties:\n"
        "      amount: {type: number, maximum: 5000}  # cents\n"
    )
    policy = load_policy(_write(tmp_path, text))
    assert policy.deny_builtin == ("sql-drop", "sql-truncate", "rm-rf-outside-workdir")
    assert policy.argument_constraints["mcp__stripe__create_refund"] == {
        "required": ["amount"],
        "properties": {"amount": {"type": "number", "maximum": 5000}},
    }
