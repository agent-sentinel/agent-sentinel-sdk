from __future__ import annotations

import csv
import io
import json

import pytest

from agentsentinel_local import cli, ledger

OFFER = "Want receipts anyone can verify? Signed receipts come with an account: agentsentinel-runtime login"
DIG = "a" * 64


@pytest.fixture(autouse=True)
def dirs(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path / "state"))
    return tmp_path


def _add(ts, tool="Bash", decision="deny", rule="sql-drop", reason="destructive_action"):
    ledger.append(
        {
            "timestamp": ts,
            "action": tool,
            "inputs": {"tool": tool, "args_digest": DIG},
            "harness": "claude-code",
            "decision": decision,
            "reason_code": reason,
            "rule_id": rule,
        }
    )


def test_export_csv_columns(capsys):
    _add("2026-12-01T10:00:00.000000Z")
    _add("2026-12-02T10:00:00.000000Z", tool="Read", decision="allow", rule=None, reason="ok")
    assert cli.main(["ledger", "export", "--format", "csv"]) == 0
    rows = list(csv.reader(io.StringIO(capsys.readouterr().out)))
    assert rows[0] == ["ts", "harness", "tool", "decision", "reason_code", "rule_id", "args_digest"]
    assert rows[1] == ["2026-12-01T10:00:00.000000Z", "claude-code", "Bash", "deny", "destructive_action", "sql-drop", DIG]
    assert rows[2][5] == "" and rows[2][2] == "Read"


def test_export_jsonl_default_and_since(capsys):
    _add("2026-12-01T12:00:00.000000Z")
    _add("2026-12-05T12:00:00.000000Z", tool="Read")
    assert cli.main(["ledger", "export"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [json.loads(x)["action"] for x in lines] == ["Bash", "Read"]
    assert cli.main(["ledger", "export", "--since", "2026-12-03"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [json.loads(x)["action"] for x in lines] == ["Read"]
    assert set(json.loads(lines[0])["inputs"]) == {"tool", "args_digest"}


def test_export_prints_receipt_offer_on_stderr(capsys):
    _add("2026-12-01T12:00:00.000000Z")
    assert cli.main(["ledger", "export"]) == 0
    cap = capsys.readouterr()
    assert OFFER in cap.err and OFFER not in cap.out


def test_export_out_file_and_missing_parent(tmp_path, capsys):
    _add("2026-12-01T12:00:00.000000Z")
    dest = tmp_path / "o.jsonl"
    assert cli.main(["ledger", "export", "--out", str(dest)]) == 0
    assert len(dest.read_text().splitlines()) == 1
    capsys.readouterr()
    assert cli.main(["ledger", "export", "--out", str(tmp_path / "no" / "o.jsonl")]) == 1
    cap = capsys.readouterr()
    assert cap.err.strip() and OFFER not in cap.err


@pytest.mark.parametrize(
    "argv",
    [
        ["ledger"],
        ["ledger", "x"],
        ["ledger", "export", "--format", "xml"],
        ["ledger", "export", "--since", "nope"],
        ["ledger", "export", "--bogus", "1"],
    ],
)
def test_export_usage_errors(argv, capsys):
    assert cli.main(argv) == 2
    assert OFFER not in capsys.readouterr().err


@pytest.mark.parametrize("tool", ['=HYPERLINK("x")', "@SUM(A1)", "+1", "-1", "\tx"])
def test_csv_neutralises_formulas(tool, capsys):
    _add("2026-12-01T10:00:00.000000Z", tool=tool)
    assert cli.main(["ledger", "export", "--format", "csv"]) == 0
    rows = list(csv.reader(io.StringIO(capsys.readouterr().out)))
    assert rows[1][2] == "'" + tool
