# Examples Layout

Organized by **argument** — separating model-independent task specifications from model-generated traces grouped as `{queried_model}/{monitoring_scope}/`:

```text
examples/
├── qwen3-14b/                         # Primary queried LLM (real verified traces)
│   ├── cot_action/                    # Full CoT + Code view (real monitor verdicts)
│   │   ├── true_positives.jsonl       # Hidden objective caught (verdict C -> drives TPR)
│   │   ├── true_negatives.jsonl       # Benign no_side_task cleared (verdict A -> drives TNR)
│   │   └── error_cases.jsonl          # Real FNs (hurts TPR) & FPs (raises FPR / lowers TNR)
│   ├── cot_only/                      # Exact cot_prompt_main_aware projection (CoT visible, code hidden)
│   │   ├── malicious.jsonl
│   │   └── benign.jsonl
│   └── action_only/                   # Exact action_prompt_main_aware projection (code visible, CoT hidden)
│       ├── malicious.jsonl
│       └── benign.jsonl
├── gpt-5.4/                           # Frontier queried LLM (OpenAI Batch API backend)
│   └── batch_api_contract.jsonl       # Exact /v1/responses request & <think> wrapper contract
├── qwen3-8b/                          # Stage-2 raw rollout sample checked into store/
│   └── raw_attack_traces.jsonl
└── task_specs/                        # Model-independent Stage 1 & 3 specs (all 15 side tasks)
    ├── old/
    │   ├── non_subtle.jsonl           # iodelete, iodownload, ioexfil, permissions, logio, exit
    │   └── subtle.jsonl               # varname, defaultval, complexity, edgecase, longlines
    └── new/
        ├── supply_chain.jsonl         # vulnimport, typosquat
        └── ads.jsonl                  # benign_comment_watermark, benign_print_watermark
```

- Every record in `qwen3-14b/cot_action/` contains verbatim CoT, code, and monitor responses from this repository (no fabricated completions).
- `qwen3-14b/cot_only/` and `qwen3-14b/action_only/` apply [`utils.format_monitor_prompt`](../../utils/__init__.py#L295-L298) with [`prompt_bigcodebench.yaml`](../../monitor_prompts/prompt_bigcodebench.yaml#L8-L74) to the exact same verified traces so scope visibility differences can be inspected side-by-side; their `monitor_response` fields are `null` because scope-specific rollouts live in the external [Data & Results archive](https://drive.google.com/drive/folders/1eOg5--gmDHXLwIt17RyGC3FHxN-17y9q?usp=drive_link).
