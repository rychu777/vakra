# Experiments

All experiments run on the **same fixed splits** drawn from the public train set, through one script
that records the configuration of every run. This keeps results from different people and different
agent setups comparable item by item.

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
- `--agent`, `--modules`, `--top-k-tools` and `--shortlister` put the agent together (see below).
- `--split dev_mini --capabilities 2` gives a quick run on one capability; `--capabilities 2 3` runs two.
- `--domain <domain>` (repeatable) runs only those domains.
- Extra `benchmark_runner.py` flags go after `--`, e.g. `-- --phoenix`.
- `--dry-run` prints what would run and changes nothing.

**Resuming:** run the same command again. The runner skips domains that already have a predictions file.
Domains where **every** item failed (e.g. because Ollama was down) are listed in a warning; delete their
files to run them again.

**The configuration is enforced:** if the model or agent settings differ from an existing experiment,
the script refuses to start. A new configuration needs a new `--name`. This includes the model's Ollama
digest: the same tag (e.g. `qwen2.5:7b`) pulled at another time or in another quantization is a different
model, so everyone working on one experiment needs the same digest (`ollama list` shows its first 12 characters).

## Agent setup

The agent is put together from three parts, registered in `agents/registry.py` and chosen with flags:

| Part | Flag | Registered |
|---|---|---|
| Loop: calls the tools and answers | `--agent` | `react`, `plan_execute`, `plan_execute_fewshot` |
| Modules: steps around the loop | `--modules` | `policy_guard` (capability 4) |
| Tool shortlist: picks the tools the loop sees | `--top-k-tools`, `--shortlister` | `embedding`, `hybrid` |

For an item, the modules act first, then the shortlist picks from the tools the modules left, then the
loop runs. Each module acts only in the capabilities it is registered for. Any loop works with any
modules and any shortlister, so e.g. the planner can run with the hybrid shortlist:

```bash
python scripts/run_experiment.py --name planexec-fs_hybrid-k20_qwen25-7b --agent plan_execute_fewshot \
    --shortlister hybrid --top-k-tools 20 --capabilities 2 3 --model qwen2.5:7b
```

The flags of each setup, added to `--name <name> --model qwen2.5:7b`:

| Setup | Flags |
|---|---|
| Baseline: the organizers' ReAct agent | none |
| Planner + executor | `--agent plan_execute` |
| Planner + executor with few-shot plans | `--agent plan_execute_fewshot` |
| Smaller tool shortlist | `--top-k-tools 20` |
| Hybrid tool shortlist | `--shortlister hybrid --top-k-tools 20 --capabilities 2 3` |
| Policy guard | `--modules policy_guard --capabilities 4` |
| Planner with few-shot plans and the hybrid shortlist | `--agent plan_execute_fewshot --shortlister hybrid --top-k-tools 20 --capabilities 2 3` |

Without `--capabilities` the setup runs in all four. `--dry-run` shows the runner command it builds.

The docstring of `agents/registry.py` says how to add a loop, a module or a shortlister. A loop has to
accept `allowed_tools` in `run`: the modules and the shortlist use it to limit the tools of one item.

The setup (`agent`, `modules`, `top_k_tools`, `shortlister`) is part of the experiment config, so a new
setup needs a new `--name`. Experiments from before the modules count as `react` with no modules and the
`embedding` shortlister. Some of them name an old variant in `agent`:

| Old `--agent` | Now |
|---|---|
| `plan_execute`, `plan_execute_fewshot` | the same `--agent` |
| `policy_guard` (branch `dev/policy-guard`) | `--modules policy_guard` |
| `hybrid_reranker` | `--shortlister hybrid` with the `react` loop; the old variant used it in capabilities 1–3 and `embedding` with the same `--top-k-tools` in capability 4 |

### Loops

- `react`: the organizers' LangGraph ReAct agent, the baseline. `--max-iterations` limits its iterations.
- `plan_execute`: planner + executor (`agents/plan_execute_agent.py`): a JSON plan with one tool per step,
  one executor call per step with only that tool bound, retries on errors and empty results, one replan,
  a separate answer call; falls back to `react` when the plan is unusable. `--max-iterations` is its
  budget of tool calls.
- `plan_execute_fewshot`: `plan_execute` with the plans of the most similar `data/train` questions as
  examples for the planner (`agents/components/example_store.py`); the items of `dev` (and so `dev_mini`)
  are never used as examples.

### Tool shortlist

The shortlist size is `--top-k-tools`, e.g. `--name topk5_qwen25-7b --top-k-tools 5`. With the default
128, most domains are not shortlisted at all (only domains with more than 128 tools are). A domain with
no more tools than `--top-k-tools` goes to the loop as it is, whatever the shortlister. In `*_tools.json`,
`shortlisted_tools` lists the tools the loop was given for the item; it is empty when the loop did not finish,
e.g. after a timeout.

- `embedding` (default): the organizers' shortlister, cosine similarity of MiniLM embeddings. It always
  keeps the `query_*` document retrievers.
- `hybrid` (`agents/components/hybrid_shortlister.py`): fuses BM25 and MiniLM ranks, then scores up to 60
  candidates with the pinned Tool-Rank-4B checkpoint. It also keeps the `query_*` tools and needs
  `--top-k-tools` between 1 and 60. Tool-Rank runs on the CPU: in the measured runs an item took 37-40 s
  longer than with `embedding` at the same `--top-k-tools`, and this time counts against `--timeout`. It
  uses the checkpoint in `data/models/Tool-Rank-4B` if present, or downloads the pinned Hugging Face
  revision on first use. It was measured with `react` at `--top-k-tools 20` (`docs/shortlister_benchmark_results.md`):
  better than the baseline in capabilities 2 and 3, worse in capability 1, not tried in 4. So run it with
  `--capabilities 2 3` unless the experiment is about the other capabilities.

The shortlister applies in every capability of the experiment. To use different shortlisters in different
capabilities, run them as separate experiments.

For a fixed local sample, run all setups on the same split and pass its manifest to `scripts/compare_tool_rankings.py`.
The report includes paired judge outcomes, tool ranking and coverage metrics, token and time costs, and tool calls to review against the reference trajectories.

```bash
python scripts/compare_tool_rankings.py data/dev_c2_c3_40/sample_manifest.json \
    baseline_qwen25-7b_c2-c3_40 baseline_qwen25-7b_k20_c2-c3_40 hybrid_reranker_qwen25-7b_c2-c3_40
```

### Policy guard

The `policy_guard` module (`agents/modules/policy_guard.py`) acts only in capability 4, so run it with
`--modules policy_guard --capabilities 4`. 130 of the 320 `dev` items there have a policy. A policy says to
use only document retrievers or not to use them, either for every question or for questions on one topic.
For a topic policy, the agent's model picks the question's topic from the 12 topics of the policies, in one
extra call. It sees the dialogue's questions and the names of the domain's API tools. Its pick matched the
topic of the item's domain in 93.5% of the train items with a topic policy and in 92.4% of the `dev` ones.
Then:

- a policy that does not apply is left out of the messages;
- "do not use document retrievers" removes the retrievers from the tools for that item;
- "use only document retrievers" ends the item with "I can not answer." and no tool calls. That is the
  ground truth of every such turn in the train data, and the evaluator gives it full credit.

In `*_tools.json`, `shortlisted_tools` has no retrievers where the guard removed them, and it is empty where
the guard refused.

The `react` loop passes the policy to the model only when the item is a dialogue. 45 of the 130 `dev`
items with a policy have a single question, and for them the model never sees the policy. These include
all 42 items where a "use only document retrievers" policy applies, so `react` answers all of them without
knowing the policy. The `plan_execute` loops give the policy to the planner in every item.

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
- `--judge-k` is the number of groundedness judgments per turn, the evaluator's `--k`. The evaluator
  judges groundedness only for a turn whose answer is right. With an Ollama judge the score uses only the
  first judgment; the others give the `pass_at_k` and `pass_power_k` metrics in `results.json`. Our default
  is 1. The evaluator's own default, 3, adds two judge calls to every turn with a right answer and gives
  the same scores. `config.json` records the value of every evaluation, and `summary.json` gives it per
  judge as `judge_k`.

**Results of the evaluator from before the organizers' December update cannot be resumed.** That update
fixed the capability 1 ground truth replay: steps that refer to an earlier step by its label now get that
step's result, which changes the scores of 13 of the 97 `dev_mini` items and 47 of the 319 `dev` items in
capability 1. The evaluator refuses to add to an older `results.json` (it has no `groundedness_k`), and so
does it for a `results.json` made with another `--judge-k`. `run_experiment.py` then stops the evaluation
of that capability and says so. Judge such experiments again with `--eval-only --re-eval`; the agent does not
need to run again.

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
