# Experiments

All experiments run on the **same fixed splits** drawn from the public train set, through one script
that records the configuration of every run. This keeps results from different people and different
agent variants comparable item by item.

## One-time setup

```bash
pip install -e ".[init]" -r requirements_benchmark.txt   # pins mcp<2; with mcp 2.x the agent silently loops
python benchmark_setup.py --download-data
docker compose up -d
python scripts/make_dev_split.py                          # rebuilds data/dev and data/dev_mini from experiments/splits/
```

**On Windows**, start the containers with `docker-compose.windows.yml` instead of a plain `docker compose up -d`
(the file lists the one-time copy of the databases into a Docker volume). Through the default bind mount, SQLite
queries are up to over 100 times slower; a query that outlives the 30 s tool timeout keeps blocking the API
server, and the following tool calls and whole domains fail. `run_experiment.py` refuses to start on Windows
while the databases are bind-mounted, and records the mount type of each run in `config.json`.

| Split | Items per domain | Capability 1 | 2 | 3 | 4 | Total |
|---|---:|---:|---:|---:|---:|---:|
| `dev` (numbers for the paper) | ≤10 | 319 | 387 | 185 | 320 | 1211 |
| `dev_mini` (quick checks while developing) | ≤3 | 97 | 119 | 74 | 106 | 396 |

`dev_mini` is a subset of `dev`. The manifests in `experiments/splits/` hold only UUIDs and are committed;
the data itself stays in the git-ignored `data/`. **Do not resample** (`--resample`): it changes the items
and makes earlier results incomparable.

**`talkingdata` and `college_completion` are left out of capability 1** (`EXCLUDED_DOMAINS` in
`scripts/run_experiment.py`), so an experiment on `dev` covers 300 items there (1192 in total). Before each
item, the capability 1 server loads the item's joined tables into memory; `talkingdata` has a table of 32.5M
rows, `college_completion` joins a table of 1.3M rows with a wide one, and in both cases the server runs out
of memory in Docker (about 23 GB) and is killed, whatever the agent does. The domains stay in the split and
can be brought back on a machine with more memory. The other capabilities keep their items from these domains.

VAKRA has no official dev split, only train and test. If a method uses train examples (few-shot prompts,
example retrieval, prompt tuning), keep the `dev` items out of that pool.

## Running an experiment

```bash
python scripts/run_experiment.py --name baseline_qwen25-7b --model qwen2.5:7b \
    --ollama-base-url http://127.0.0.1:11434
```

- `--name` names the experiment; everything goes to `output/experiments/<name>/`.
- Defaults: all four capabilities, the `dev` split, the `react` agent (the organizers' ReAct agent),
  `--max-iterations 10`, `--top-k-tools 128`, `--timeout 300`, temperature 0.
- `--agent <variant>` runs another agent variant (see below).
- `--split dev_mini --capabilities 2` gives a quick run on one capability.
- Extra `benchmark_runner.py` flags go after `--`, e.g. `-- --phoenix`.
- `--dry-run` prints what would run and changes nothing.

**Resuming:** run the same command again. The runner skips domains that already have a predictions file.
Domains where **every** item failed (e.g. because Ollama was down) are listed in a warning; delete their
files to run them again.

**The configuration is enforced:** if the model or agent settings differ from an existing experiment,
the script refuses to start. A new configuration needs a new `--name`. This includes the model's Ollama
digest: the same tag (e.g. `qwen2.5:7b`) pulled at another time or in another quantization is a different
model, so everyone working on one experiment needs the same digest (`ollama list` shows its first 12 characters).

## Agent variants

Each variant of the system (e.g. with a policy guard or a planner) is registered in
`agents/registry.py` under a short name and run as its own experiment:

```bash
python scripts/run_experiment.py --name policy_guard_qwen25-7b --agent policy_guard --model qwen2.5:7b
```

To add a variant, implement the agent in `agents/`, write a builder with the parameters of
`build_react_agent` and add it to `AGENT_VARIANTS`; the docstring of `agents/registry.py` has the
details. A variant that changes only some capabilities returns the `react` agent for the others.
The variant name is part of the experiment config, so a new variant always needs a new `--name`.
Experiments from before the registry count as `react`.

Registered variants:

| Variant | Agent |
|---|---|
| `react` | the organizers' LangGraph ReAct agent (baseline) |
| `plan_execute` | planner + executor (`agents/plan_execute_agent.py`): a JSON plan with one tool per step, one executor call per step with only that tool bound, retries on errors and empty results, one replan, a separate answer call; falls back to `react` when the plan is unusable |
| `plan_execute_fewshot` | `plan_execute` with the plans of the most similar `data/train` questions as examples for the planner (`agents/components/example_store.py`); the items of `dev` (and so `dev_mini`) are never used as examples |

The tool shortlist size needs no new code: it is `--top-k-tools`, e.g. `--name topk5_qwen25-7b --top-k-tools 5`.
With the default 128, most domains are not shortlisted at all (only domains with more than 128 tools are).

### Hybrid tool shortlisting

The `hybrid_reranker` variant for capabilities 1–3 fuses BM25 and MiniLM ranks, then scores up to 60 candidates with the pinned Tool-Rank-4B checkpoint.
ReAct still chooses the tool calls and arguments from the resulting shortlist.
Tool-Rank runs on the CPU and uses the checkpoint in `data/models/Tool-Rank-4B` if present, or downloads the pinned Hugging Face revision on first use.

```bash
python scripts/run_experiment.py --name hybrid_c2_c3 --agent hybrid_reranker \
    --model qwen2.5:7b --capabilities 2 3 --top-k-tools 20
```

For a fixed local sample, run all variants on the same split and pass its manifest to `scripts/compare_tool_rankings.py`.
The report includes paired judge outcomes, tool ranking and coverage metrics, token and time costs, and tool calls to review against the reference trajectories.

```bash
python scripts/compare_tool_rankings.py data/dev_c2_c3_40/sample_manifest.json \
    baseline_qwen25-7b_c2-c3_40 baseline_qwen25-7b_k20_c2-c3_40 hybrid_reranker_qwen25-7b_c2-c3_40
```

## Sharing the work

Everyone runs the **same** experiment (same name and flags) on their own domains, without evaluation:

```bash
python scripts/run_experiment.py --name baseline_qwen25-7b --model qwen2.5:7b --capabilities 2 \
    --domain books --domain hockey --skip-eval
```

Then the `predictions/<domain>.json` files are copied into one directory and one person evaluates:

```bash
python scripts/run_experiment.py --name baseline_qwen25-7b --eval-only
```

## Evaluation

The judge is a model on the Ollama server given by `--ollama-base-url`. By default it is `gpt-oss:20b`,
the smaller model from the family of the organizers' judge, on the same server as the agent:

```bash
ollama pull gpt-oss:20b        # once, about 14 GB
python scripts/run_experiment.py --name baseline_qwen25-7b --eval-only
```

Once an agent is ready, it is evaluated with the organizers' judge model, `gpt-oss:120b`, on the GPU server:

```bash
python scripts/run_experiment.py --name <experiment> --eval-only --judge-model gpt-oss:120b \
    --ollama-base-url http://<gpu-server>:11434
```

- Keep the judge different from the agent model, so the agent does not grade its own answers.
- Compare only scores from the same judge. Each judge's results go to their own directory
  (`eval/<judge>/`), and `summary.json` lists them separately.
- `--re-eval` recomputes the scores, e.g. after predictions were replaced.

**A failed judge call scores 0.** The evaluator does not stop when the judge fails (server down,
unparsable output). It retries the call twice, then scores that turn 0. The summary counts these errors
per judge. To judge only the affected domains again, remove them from `results.json` and run
`--eval-only --domain <domain>`; the evaluator skips domains already present in `results.json`.
With `gpt-oss:20b`, about 1 judge call in 400 reasons until it hits the context limit and returns
nothing, and a retry does not help.

## Output

```
output/experiments/<name>/
  config.json        configuration and run history (git commit, mcp and Ollama versions, host, domains, judge)
  summary.json       per capability: items, successes, failures by reason, cost, tool calls, scores per judge
  capability_N_.../
    predictions/     predictions in the submission format (+ *_tools.json, run.log); each record also has
                     the cost and run statistics listed below
    runner.log       full agent log
    eval/<judge>/    per-item evaluator results (results.json) and eval.log, e.g. eval/gpt-oss-20b/
```

Each prediction record has, besides the answer and the tool call sequence:

| Field | Meaning |
|---|---|
| `status`, `error` | `success` or `error`; a failure is the iteration limit (`GraphRecursionError`), the timeout or another error |
| `duration_s` | wall time of the item |
| `llm_calls`, `input_tokens`, `output_tokens` | model calls (agent steps) and their tokens |
| `executed_tool_calls` | tool calls the agent made |
| `failed_tool_calls` | of these, calls where the tool raised or returned an error |
| `repeated_tool_calls` | of these, calls of a tool with the same arguments as an earlier call for the item |

The counts include the calls made before a timeout or an error. The three tool call counts are
recorded since 2026-11-30; summaries show `-` for older predictions (e.g. `baseline_qwen25-7b`).

Finished runs worth keeping are copied to `experiments/results/<name>/`, which is committed
(see `experiments/results/README.md`).

Error analysis: `scripts/error_analysis_script.py` (inputs: `data/dev/<capability>/input`, `.../output`,
`predictions/`, `eval/<judge>/results.json`).

## Comparing experiments

`scripts/compare_experiments.py` puts experiments side by side, item by item, on the same items:
scores per capability for one judge, and failures and mean cost per item. It writes Markdown or,
for the paper, LaTeX (booktabs):

```bash
python scripts/compare_experiments.py baseline_qwen25-7b policy_guard_qwen25-7b
python scripts/compare_experiments.py baseline_qwen25-7b topk5_qwen25-7b --items dev_mini --format latex --output results.tex
```

`--items dev_mini` compares on the `dev_mini` items, so an experiment that ran on `dev` can be
compared with quick runs on `dev_mini` without running it again. `--judge` picks the judge
(default `gpt-oss-20b`). Items without a prediction or a score count as 0 and are reported.
An experiment missing from `output/experiments/` is read from `experiments/results/`.
