from agent_sentinel.policy import GatewayDecision


def test_gateway_decision_parses_missing_default_empty() -> None:
    plain = GatewayDecision.from_response({"decision": "deny", "reason_code": "denied_action"})
    assert plain.missing == []

    repair = GatewayDecision.from_response(
        {
            "decision": "deny",
            "reason_code": "evidence_missing",
            "missing": ["get_order"],
            "next_step": "call get_order first",
        }
    )
    assert repair.missing == ["get_order"]
    assert repair.next_step == "call get_order first"


def test_gateway_decision_ignores_non_list_missing() -> None:
    assert GatewayDecision.from_response({"decision": "deny", "reason_code": "x", "missing": "oops"}).missing == []
