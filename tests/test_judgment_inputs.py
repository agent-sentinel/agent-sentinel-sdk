"""C10b: the SDK sends the text a judgment rule asks about, from the real call arguments."""
from __future__ import annotations

import json
from unittest.mock import Mock, patch

import pytest

from agent_sentinel.evidence_reporting import judgment_inputs
from agent_sentinel.guard import guarded_action
from agent_sentinel.ledger import Ledger
from agent_sentinel.policy import GatewayClient, PolicyEngine

ALLOW = {"decision": "allow", "reason_code": "POLICY_ALLOW", "decision_token": "t.s"}


def _resp(body, status=200):
    return Mock(status_code=status, json=lambda: body, text=json.dumps(body))


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENT_SENTINEL_HOME", raising=False)
    Ledger.reset()
    GatewayClient.configure(platform_url="https://api.test.com", api_token="tok", enabled=True)
    PolicyEngine.configure()
    PolicyEngine._apply_remote_policies([
        {"judged_arguments": {"send_email": ["body", "meta.note"]}},
        {"judged_arguments": {"send_email": ["body", "subject"]}},
    ])
    yield
    GatewayClient.reset()
    Ledger.reset()


def _payloads(fn, *args, **kwargs):
    seen = []

    def post(url, headers, payload=None, timeout=None):
        seen.append(payload)
        return _resp(ALLOW)

    with patch.object(GatewayClient, "_post_json", side_effect=post):
        fn(*args, **kwargs)
    return seen[0]


def test_paths_merge_as_union_across_policies():
    assert PolicyEngine.judged_arguments() == {"send_email": ["body", "meta.note", "subject"]}


def test_inputs_sent_for_judged_action_from_real_args_incl_dotted_path():
    @guarded_action("send_email", impact="low")
    def send_email(body, subject="hi", meta=None):
        return "ok"

    payload = _payloads(send_email, "hello there", meta={"note": "n1"})
    assert payload["judgment_inputs"] == {"body": "hello there", "meta.note": "n1", "subject": "hi"}


def test_non_string_json_encoded():
    @guarded_action("send_email", impact="low")
    def send_email(body, subject="x"):
        return "ok"

    payload = _payloads(send_email, {"b": 1, "a": [1, 2]})
    assert payload["judgment_inputs"]["body"] == '{"a": [1, 2], "b": 1}'


def test_not_sent_for_other_actions():
    @guarded_action("lookup", impact="low")
    def lookup(body):
        return "ok"

    assert "judgment_inputs" not in _payloads(lookup, "text")


def test_oversized_value_omitted_not_truncated():
    @guarded_action("send_email", impact="low")
    def send_email(body, subject="short"):
        return "ok"

    payload = _payloads(send_email, "x" * 8193)
    assert payload["judgment_inputs"] == {"subject": "short"}


def test_oversized_only_sends_no_key():
    @guarded_action("send_email", impact="low")
    def send_email(body, subject=None):
        return "ok"

    assert "judgment_inputs" not in _payloads(send_email, "x" * 9000)


def test_never_raises():
    def f(body):
        return None

    with patch.object(PolicyEngine, "judged_arguments", side_effect=RuntimeError("x")):
        assert judgment_inputs("send_email", f, ("a",), {}) is None
    assert judgment_inputs("send_email", f, (), {}) is None  # unbindable args


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ("plain", "plain"),
        (5, "5"),
        (1.5, "1.5"),
        (True, "true"),
        ({"b": 1, "a": [1, 2]}, '{"a": [1, 2], "b": 1}'),
        ([3, "x"], '[3, "x"]'),
    ],
)
def test_encoding_matches_the_platform(value, text):
    def f(body):
        return None

    assert judgment_inputs("send_email", f, (value,), {}) == {"body": text}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), {"a": float("nan")}])
def test_non_finite_is_omitted(value):
    def f(body):
        return None

    assert judgment_inputs("send_email", f, (value,), {}) is None
