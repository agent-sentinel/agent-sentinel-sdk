"""Adapter-specific behaviour beyond the shared contract."""
from __future__ import annotations

import asyncio
import json

import pytest

from adapter_contract import apply_policy
from agent_sentinel.integrations.tool_executor import SentinelToolExecutor


def refund(order_id: str, amount: int) -> str:
    """Refund an order."""
    return f"refunded {order_id} {amount}"


async def refund_async(order_id: str) -> str:
    """Refund asynchronously."""
    return f"async refunded {order_id}"


def test_as_callable_keeps_signature_and_blocks_with_text():
    apply_policy({"denied_actions": ["refund"]})
    executor = SentinelToolExecutor({"refund": (refund, {})})
    guarded = executor.as_callable("refund")
    import inspect

    assert inspect.signature(guarded) == inspect.signature(refund)
    assert guarded.__doc__ == "Refund an order."
    payload = json.loads(guarded("A-1", 5))
    assert payload["blocked"] is True and payload["remediation"]


def test_as_callable_allows_positional_and_keyword_calls():
    executor = SentinelToolExecutor({"refund": (refund, {})})
    guarded = executor.as_callable("refund")
    assert guarded("A-1", 5) == "refunded A-1 5"
    assert guarded(order_id="A-1", amount=5) == "refunded A-1 5"


def test_as_callable_async_tool():
    executor = SentinelToolExecutor({"refund_async": (refund_async, {})})
    guarded = executor.as_callable("refund_async")
    assert asyncio.run(guarded("A-1")) == "async refunded A-1"
    apply_policy({"denied_actions": ["refund_async"]})
    assert json.loads(asyncio.run(guarded("A-1")))["blocked"] is True


def test_pydantic_ai_tool_schema_matches_original():
    pytest.importorskip("pydantic_ai")
    from agent_sentinel.integrations.pydantic_ai import SentinelPydanticAITools

    tool = SentinelPydanticAITools({"refund": (refund, {})}).tool("refund")
    schema = tool.function_schema.json_schema
    assert set(schema["properties"]) == {"order_id", "amount"}
    assert tool.name == "refund"


def test_llama_index_tool_metadata_matches_original():
    pytest.importorskip("llama_index.core")
    from agent_sentinel.integrations.llama_index import SentinelLlamaIndexTools

    tool = SentinelLlamaIndexTools({"refund": (refund, {})}).tool("refund")
    assert tool.metadata.name == "refund"
    assert tool.metadata.description.endswith("Refund an order.")
    assert set(tool.metadata.get_parameters_dict()["properties"]) == {"order_id", "amount"}


def test_llama_index_async_tool_runs_through_acall():
    pytest.importorskip("llama_index.core")
    from agent_sentinel.integrations.llama_index import SentinelLlamaIndexTools

    tool = SentinelLlamaIndexTools({"refund_async": (refund_async, {})}).tool("refund_async")
    assert asyncio.run(tool.acall(order_id="A-1")).content == "async refunded A-1"


def test_google_adk_declaration_matches_original():
    pytest.importorskip("google.adk")
    from agent_sentinel.integrations.google_adk import SentinelGoogleADKTools

    tool = SentinelGoogleADKTools({"refund": (refund, {})}).tool("refund")
    declaration = tool._get_declaration()
    assert declaration.name == "refund"
    # ADK 1.x fills ``parameters``; 2.x fills ``parameters_json_schema``.
    props = (
        declaration.parameters.properties
        if declaration.parameters is not None
        else declaration.parameters_json_schema["properties"]
    )
    assert set(props) == {"order_id", "amount"}


def test_package_exports_new_adapters():
    pytest.importorskip("pydantic_ai")
    pytest.importorskip("llama_index.core")
    pytest.importorskip("google.adk")
    from agent_sentinel import integrations

    for name in (
        "SentinelPydanticAITools",
        "SentinelLlamaIndexTools",
        "SentinelGoogleADKTools",
    ):
        assert name in integrations.__all__


def test_importing_integrations_does_not_load_heavy_frameworks():
    import subprocess
    import sys

    code = (
        "import sys, agent_sentinel.integrations;"
        "assert not any(m in sys.modules for m in "
        "('pydantic_ai','llama_index','google.adk')), 'eager framework import'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
