import asyncio
import types

from tensorust_router import TensorustRouteClassifier, request_hash


def ctx(text):
    return types.SimpleNamespace(structured_messages=[{"role": "user", "content": text}], raw_messages=[])


def test_hash_matches_between_string_and_parts():
    a = request_hash([{"role": "user", "content": "hi there"}])
    b = request_hash([{"role": "user", "content": [{"type": "text", "text": "hi there"}]}])
    assert a == b


def test_declines_without_tiers():
    c = TensorustRouteClassifier(tiers={})
    assert asyncio.run(c.classify(ctx("hello"))) is None


def test_tier_mapping_uses_aliases():
    c = TensorustRouteClassifier(tiers={"SIMPLE": "gpt-4o-mini", "COMPLEX": "openai/gpt-4o"})
    assert c.tier_for("openai/gpt-4o-mini", {"litellm": "gpt-4o-mini"}) == "SIMPLE"
    assert c.tier_for("openai/gpt-4o") == "COMPLEX"
    assert c.tier_for("meta/llama-3.3-70b-instruct") is None


def test_live_route_returns_a_configured_tier():
    c = TensorustRouteClassifier(tiers={"SIMPLE": "gpt-4o-mini", "MEDIUM": "meta-llama/llama-3.3-70b-instruct", "COMPLEX": "openai/gpt-4o"})
    tier = asyncio.run(c.classify(ctx("Write a two-line poem about rain.")))
    assert tier in {"SIMPLE", "MEDIUM", "COMPLEX"}
