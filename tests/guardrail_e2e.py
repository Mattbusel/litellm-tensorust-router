"""LiteLLM's own GenericGuardrailAPI client against the Tensorust grounding endpoint (request then response, same call id)."""
import asyncio, os, types, uuid
from litellm.proxy.guardrails.guardrail_hooks.generic_guardrail_api.generic_guardrail_api import GenericGuardrailAPI

g = GenericGuardrailAPI(api_base="https://router.tensorust.com", api_key=os.environ["TENSORUST_ROUTER_API_KEY"], guardrail_name="tensorust-grounding", event_hook=["pre_call", "post_call"])
CTX = "Context: Acme Corp reported revenue of 4.2 million dollars in 2025, up from 3.1 million in 2024. The CEO is Dana Lee. Acme has 120 employees in Ohio."
async def run(answer):
    log = types.SimpleNamespace(litellm_call_id=str(uuid.uuid4()), litellm_trace_id=None)
    msgs = [{"role": "system", "content": CTX}, {"role": "user", "content": "What was Acme revenue in 2025 and who runs it?"}]
    await g.apply_guardrail({"texts": [m["content"] for m in msgs], "structured_messages": msgs}, {"messages": msgs, "metadata": {}}, "request", log)
    try:
        await g.apply_guardrail({"texts": [answer]}, {"metadata": {}}, "response", log)
        return "passed"
    except Exception as e:
        return "blocked: " + str(e)[:220]
print("grounded:", asyncio.run(run("Acme Corp reported revenue of 4.2 million dollars in 2025, and the CEO is Dana Lee.")))
print("hallucinated:", asyncio.run(run("Acme Corp, run by CEO Robert Smith since its merger with Globex Industries, made 9.8 million dollars in 2025 across 450 employees in Texas.")))
