# Committed results

Finished experiments the team wants to keep and share go here, one directory per experiment, under the
experiment's name. `output/` stays git-ignored for runs in progress.

Each directory is a full copy of `output/experiments/<name>/` (config, summary, predictions, judge results
and logs) plus a `README.md` with the scores and what was learned from the run:

```bash
rsync -a output/experiments/<name>/ experiments/results/<name>/
```

Copy a run only once it is finished and judged. `scripts/compare_experiments.py` reads an experiment from
here when `output/experiments/` does not have it, so committed runs can be compared without copying them back:

```bash
python scripts/compare_experiments.py baseline_qwen25-7b planexec-fs_qwen25-7b_mini --items dev_mini
```

| Experiment | Agent | Split | C1 | C2 | C3 | C4 |
|---|---|---|---:|---:|---:|---:|
| [`planexec-fs_qwen25-7b_mini`](planexec-fs_qwen25-7b_mini/README.md) | `plan_execute_fewshot` | `dev_mini` | 0.396 | 0.496 | 0.149 | 0.472 |

Scores are from the gpt-oss:20b judge.
