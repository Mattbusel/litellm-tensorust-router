# litellm-tensorust-router

Plugs the [Tensorust spend router](https://router.tensorust.com) into LiteLLM's Auto Router. Each request goes to the tier whose model is predicted to hold answer quality at the lowest cost. Your provider keys stay in LiteLLM.

On 6,637 held-out prompts from the public SPROUT benchmark, the router cut cost 85.6% against sending everything to GPT-4o, with quality 0.8493 vs 0.8482 (judge score 0 to 1). Method and full numbers: https://router.tensorust.com/v1/benchmark

## Install

```bash
pip install "git+https://github.com/Mattbusel/litellm-tensorust-router"
```

## LiteLLM proxy config

```yaml
model_list:
  - model_name: smart
    litellm_params:
      model: auto_router/complexity_router
      complexity_router_config:
        tiers: { SIMPLE: mini, MEDIUM: llama, COMPLEX: big }
        classifier_type: custom
        classifier_plugin: tensorust_router.classifier
        classifier_fallback: heuristic
  - model_name: mini
    litellm_params: { model: openai/gpt-4o-mini, api_key: os.environ/OPENAI_API_KEY }
  - model_name: llama
    litellm_params: { model: bedrock/meta.llama3-3-70b-instruct-v1:0 }
  - model_name: big
    litellm_params: { model: openai/gpt-4o, api_key: os.environ/OPENAI_API_KEY }

litellm_settings:
  callbacks: tensorust_router.savings_logger   # reports token usage so savings are measured
```

```bash
export TENSORUST_ROUTER_TIERS='{"SIMPLE":"gpt-4o-mini","MEDIUM":"meta-llama/llama-3.3-70b-instruct","COMPLEX":"openai/gpt-4o"}'
export TENSORUST_ROUTER_API_KEY=trk_live_...   # optional for evaluation (rate limited without one)
```

`TENSORUST_ROUTER_TIERS` maps each tier to the model it really serves, using any id from https://router.tensorust.com/v1/models. If the router is slow (2.5 s budget) or unreachable, the plugin declines and LiteLLM's `classifier_fallback` decides, so routing never blocks a request.

## Grounding guardrail (hallucination check)

The same key turns on a LiteLLM guardrail that checks each answer against the prompt it was given (RAG context, documents, tool results) and blocks or annotates answers that state numbers or names the prompt does not contain. It uses LiteLLM's built-in Generic Guardrail API, so no extra package is needed:

```yaml
guardrails:
  - guardrail_name: tensorust-grounding
    litellm_params:
      guardrail: generic_guardrail_api
      mode: [pre_call, post_call]          # pre_call stores the prompt, post_call checks the answer
      api_base: https://router.tensorust.com
      api_key: os.environ/TENSORUST_ROUTER_API_KEY
      unreachable_fallback: fail_open
      additional_provider_specific_params:
        on_flag: block                     # or: annotate
```

Measured on all 2,700 RAGTruth test responses (human-labelled hallucinations, MIT-licensed dataset): AUC 0.802, F1 0.651 (precision 0.536, recall 0.830) at the threshold chosen on the train split, against 0.518 for flagging everything. That is the lexical check, which makes no LLM call. Prompts are kept for at most 15 minutes to pair them with the answer, then deleted.

## What is sent

The message text (role and text parts) and the candidate model ids. No provider keys, no tool definitions, no images.

## Pricing

20% of measured savings: the difference between the baseline model's list price and the routed model's list price on the tokens the call used. No savings, no fee. Contact mattbusel@tensorust.com for a key.
