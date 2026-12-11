"""Adapter base for harnesses whose wrapper maps the generic Decision JSON itself."""
from __future__ import annotations

import json

from ..call import ToolCall
from ..engine import Decision
from ._common import Adapter, classify_output


class JsonDecisionAdapter(Adapter):
    can_ask = True

    def render(
        self, decision: Decision, *, allow_once_id: str | None = None, call: ToolCall | None = None
    ) -> tuple[str, int]:
        return json.dumps(decision.to_json()), 0

    def classify(self, stdout: str, exit_code: int) -> str:
        words = {"allow": "allow", "deny": "deny", "approve": "ask"}
        return classify_output(stdout, exit_code, lambda body: words.get(body.get("decision")), empty=None, exit2=False)
