"""End-to-end: LiteLLM Auto Router (complexity_router, classifier_type custom) using the Tensorust classifier.
Deployments use mock_response, so no provider is called and nothing is spent."""
import asyncio, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import litellm
from litellm import Router
from tensorust_router import TensorustRouteClassifier

clf = TensorustRouteClassifier(tiers={"SIMPLE": "gpt-4o-mini", "MEDIUM": "meta-llama/llama-3.3-70b-instruct", "COMPLEX": "openai/gpt-4o"})
router = Router(model_list=[
    {"model_name": "smart", "litellm_params": {"model": "auto_router/complexity_router",
        "complexity_router_config": {"tiers": {"SIMPLE": "mini", "MEDIUM": "llama", "COMPLEX": "big"},
                                     "classifier_type": "custom", "classifier_plugin": clf}}},
    {"model_name": "mini", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-fake", "mock_response": "from mini"}},
    {"model_name": "llama", "litellm_params": {"model": "openai/llama-3.3-70b", "api_key": "sk-fake", "mock_response": "from llama"}},
    {"model_name": "big", "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-fake", "mock_response": "from big"}},
])

async def main():
    for p in ["Say hi in Spanish.", "Let f(x) be a degree 4 polynomial with real coefficients such that f(1)=2, f(2)=5, f(3)=10, f(4)=17, f(5)=50. Find f(6) and show every step."]:
        r = await router.acompletion(model="smart", messages=[{"role": "user", "content": p}])
        print(repr(p[:40]), "->", r.choices[0].message.content, "| model:", r.model)

asyncio.run(main())
