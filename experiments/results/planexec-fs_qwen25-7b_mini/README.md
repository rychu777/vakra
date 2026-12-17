# planexec-fs_qwen25-7b_mini

The `plan_execute_fewshot` agent (`agents/plan_execute_agent.py` with few-shot plans from
`agents/components/example_store.py`) with qwen2.5:7b (digest `845dbda0ea48`) on `dev_mini`.
The code is at commit `f95e2ce`; the dirty flag in `config.json` comes only from an IDE file
staged in the index.

```bash
python scripts/run_experiment.py --name planexec-fs_qwen25-7b_mini --split dev_mini \
    --agent plan_execute_fewshot --model qwen2.5:7b
```

`summary.json` and `config.json` are copies from `output/experiments/planexec-fs_qwen25-7b_mini/`.
The predictions and the per-item judge results (18 MB) are not committed.

## Scores (judge gpt-oss:20b)

| Capability | Items | Score | Agent failures | Seconds/item | Tool calls/item (failed) |
|---|---:|---:|---|---:|---:|
| 1 BI APIs | 91 | 0.396 | 3 (all of `coinmarketcap`: MCP server closed, 1 timeout) | 32.1 | 3.1 (0.29) |
| 2 dashboard APIs | 119 | 0.496 | 0 | 16.8 | 1.3 (0.13) |
| 3 multihop | 74 | 0.149 | 2 timeouts | 25.8 | 3.1 (0.22) |
| 4 multiturn | 106 | 0.472 | 0 | 18.9 | 1.5 (0.17) |

There were no judge errors and the agent never hit the iteration limit. It never fell back to ReAct.

The comparison with the ReAct baseline on the same items needs `baseline_qwen25-7b`:

```bash
python scripts/compare_experiments.py baseline_qwen25-7b planexec-fs_qwen25-7b_mini --items dev_mini
```

## Where the agent fails

Items scored below 0.5, by how the predicted tool calls relate to the reference calls of the
last turn:

| Capability | Wrong tools | Reference tools called, wrong arguments or answer | Chain incomplete (part of the reference tools) | Agent failure |
|---|---:|---:|---:|---:|
| 1 | 8 | 21 | 23 | 3 |
| 2 | 43 | 15 | – (2 without any tool call) | 0 |
| 3 | 21 | 6 | 34 | 2 |
| 4 | 45 | 5 | – (6 with tools where none were needed or without any call) | 0 |

- **Capabilities 2 and 4: tool choice.** Domains have many tools with similar names and the planner
  picks a neighbor. Examples: `get_coin_name_highest_market_cap` for "the coin with the highest
  price" (reference: `get_name_by_max_price`), or 3 calls to compose a percentage that
  `get_percentage_employees_by_job_desc` returns directly. Next step: rank the tools by
  similarity to the question for the planner (e.g. the hybrid shortlister from `feat/shortlister`).
- **Capability 1: incomplete chains.** The tools are mostly right, but steps are missing
  (filter → sort) or column names and values are wrong.
- **Capability 3: wrong first hop and invented intermediate values** (e.g. `author_id: 12345`)
  instead of values from the previous step's result.

## Notes for running it again

- The evaluator imports the `benchmark` package, so the repository must be installed in the venv
  (`pip install -e .`), or `--eval-only` must run with `PYTHONPATH=<repository root>`; otherwise every
  capability fails with `ModuleNotFoundError: No module named 'benchmark'`.
- The 3 `coinmarketcap` items of capability 1 failed in the server, not in the agent. Delete
  `capability_1_bi_apis/predictions/coinmarketcap*.json` and run again to retry them.
