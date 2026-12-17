#!/usr/bin/env python3
"""Compare experiments item by item and print the result tables (Markdown or LaTeX).

All experiments are compared on the same items: those of their common split or, with --items,
those of another split, e.g. the dev_mini items of an experiment that ran on dev. Domains
excluded in any of the experiments are left out of all of them. An item without a prediction or
without a judge score counts as 0; such items are reported on stderr.

Examples:
    python scripts/compare_experiments.py baseline_qwen25-7b
    python scripts/compare_experiments.py baseline_qwen25-7b topk_5 topk_10 topk_20 --items dev_mini
    python scripts/compare_experiments.py baseline_qwen25-7b policy_guard --format latex --output results.tex
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from run_experiment import (
    CAPABILITIES,
    FAILURE_REASONS,
    LEGACY_CONFIG_DEFAULTS,
    REPO_ROOT,
    TOOL_FIELDS,
    domain_files,
    failure_reason,
    read_json,
    sum_tool_field,
)

EXPERIMENTS_DIR = REPO_ROOT / "output" / "experiments"
# Finished runs committed to git (experiments/results/README.md); used when output/experiments/ lacks the experiment.
COMMITTED_RESULTS_DIR = REPO_ROOT / "experiments" / "results"
CAPABILITY_LABELS = {capability.directory: f"C{capability_id}" for capability_id, capability in CAPABILITIES.items()}
SETUP_KEYS = ("agent", "modules", "model", "top_k_tools", "shortlister", "max_iterations", "split")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", help="Experiment names (directories under output/experiments/ or experiments/results/)")
    parser.add_argument("--items", help="Compare on the items of this split (default: the experiments' common split)")
    parser.add_argument(
        "--judge",
        default="gpt-oss-20b",
        help="Judge whose scores to use, as named under eval/ (default: gpt-oss-20b)",
    )
    parser.add_argument("--format", choices=["markdown", "latex"], default="markdown", help="Output format")
    parser.add_argument("--output", type=Path, help="Write the tables to this file instead of printing them")
    return parser.parse_args()


def warn(message: str) -> None:
    print(f"WARNING: {message}", file=sys.stderr)


def experiment_dir(experiment: str) -> Path:
    """The experiment's directory: the local run in output/experiments/, else the committed copy."""
    local = EXPERIMENTS_DIR / experiment
    committed = COMMITTED_RESULTS_DIR / experiment
    return committed if not local.exists() and committed.exists() else local


def load_config(experiment: str) -> dict:
    config_path = experiment_dir(experiment) / "config.json"
    if not config_path.exists():
        sys.exit(f"No experiment '{experiment}': {config_path.relative_to(REPO_ROOT)} does not exist")
    config = read_json(config_path)["config"]
    for key, value in LEGACY_CONFIG_DEFAULTS.items():
        config.setdefault(key, value)
    return config


def compared_items(configs: dict[str, dict], items_split: str | None) -> tuple[str, dict[str, set[str]]]:
    """The split whose items are compared and its UUIDs per capability directory."""
    splits = {config["split"] for config in configs.values()}
    if items_split is None:
        if len(splits) > 1:
            sys.exit(f"The experiments ran on different splits ({', '.join(sorted(splits))}); choose one with --items")
        items_split = splits.pop()

    excluded_domains: dict[str, set[str]] = {}
    for config in configs.values():
        for capability_dir, domains in config.get("excluded_domains", {}).items():
            excluded_domains.setdefault(capability_dir, set()).update(domains)

    manifest = read_json(REPO_ROOT / "experiments" / "splits" / f"{items_split}.json")
    items = {
        capability_dir: {
            uuid
            for domain, uuids in domains.items()
            if domain not in excluded_domains.get(capability_dir, set())
            for uuid in uuids
        }
        for capability_dir, domains in manifest["capabilities"].items()
    }
    return items_split, items


def load_records(capability_output_dir: Path) -> dict[str, dict]:
    return {
        record["uuid"]: record
        for path in domain_files(capability_output_dir / "predictions")
        for record in read_json(path)
    }


def load_scores(capability_output_dir: Path, judge: str) -> dict[str, float] | None:
    """Judge score per UUID, or None if this judge has not evaluated the capability."""
    results_path = capability_output_dir / "eval" / judge / "results.json"
    if not results_path.exists():
        return None
    results = read_json(results_path)
    return {
        dialogue["uuid"]: dialogue["score"]
        for domain in results.get("domains", {}).values()
        for dialogue in domain.get("dialogues", [])
    }


def capability_result(experiment: str, capability_dir: str, items: set[str], judge: str) -> dict:
    capability_output_dir = experiment_dir(experiment) / capability_dir
    records = load_records(capability_output_dir)
    found_records = [records[uuid] for uuid in items if uuid in records]
    missing_predictions = len(items) - len(found_records)
    if missing_predictions:
        warn(f"{experiment} {capability_dir}: {missing_predictions} of {len(items)} items have no prediction")

    scores = load_scores(capability_output_dir, judge)
    score = None
    if scores is not None:
        unscored = sum(uuid not in scores for uuid in items if uuid in records)
        if unscored:
            warn(f"{experiment} {capability_dir}: {unscored} predicted items have no score from {judge}")
        score = sum(scores.get(uuid, 0.0) for uuid in items) / max(len(items), 1)
    return {"items": len(items), "records": found_records, "score": score}


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}"


def mean_text(total: float | None, count: int, decimals: int) -> str:
    return "-" if total is None or count == 0 else f"{total / count:.{decimals}f}"


def quality_rows(results: dict[str, dict[str, dict]], capability_dirs: list[str]) -> list[list[str]]:
    rows = []
    for experiment, capability_results in results.items():
        scores = [capability_results[capability_dir]["score"] for capability_dir in capability_dirs]
        macro_mean = None if None in scores else sum(scores) / len(scores)
        rows.append([experiment, *(percent(score) for score in scores), percent(macro_mean)])
    return rows


def cost_rows(results: dict[str, dict[str, dict]]) -> list[list[str]]:
    rows = []
    for experiment, capability_results in results.items():
        records = [record for result in capability_results.values() for record in result["records"]]
        items = sum(result["items"] for result in capability_results.values())
        reasons = [failure_reason(record) for record in records]
        finished = sum(reason is None for reason in reasons) / max(items, 1)
        count = len(records)
        tool_totals = {tool_field: sum_tool_field(records, tool_field) for tool_field in TOOL_FIELDS}
        rows.append([
            experiment,
            percent(finished),
            *(str(reasons.count(reason)) for reason in FAILURE_REASONS),
            mean_text(sum(record.get("duration_s", 0) for record in records), count, 1),
            mean_text(sum(record.get("llm_calls", 0) for record in records), count, 1),
            mean_text(tool_totals["executed_tool_calls"], count, 1),
            mean_text(tool_totals["failed_tool_calls"], count, 2),
            mean_text(tool_totals["repeated_tool_calls"], count, 2),
            mean_text(sum(record.get("input_tokens", 0) for record in records), count, 0),
            mean_text(sum(record.get("output_tokens", 0) for record in records), count, 0),
        ])
    return rows


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def latex_escape(text: str) -> str:
    return text.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def latex_table(header: list[str], rows: list[list[str]], caption: str, environment: str = "table") -> str:
    lines = [
        rf"\begin{{{environment}}}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}",
        r"\toprule",
        " & ".join(latex_escape(cell) for cell in header) + r" \\",
        r"\midrule",
        *(" & ".join(latex_escape(cell) for cell in row) + r" \\" for row in rows),
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\end{{{environment}}}",
    ]
    return "\n".join(lines)


def setup_lines(configs: dict[str, dict]) -> list[str]:
    return [
        f"{experiment}: " + " ".join(f"{key}={config.get(key)}" for key in SETUP_KEYS)
        for experiment, config in configs.items()
    ]


def main() -> None:
    args = parse_args()
    configs = {experiment: load_config(experiment) for experiment in args.experiments}
    items_split, items = compared_items(configs, args.items)
    capability_dirs = [capability.directory for capability in CAPABILITIES.values() if capability.directory in items]

    results = {
        experiment: {
            capability_dir: capability_result(experiment, capability_dir, items[capability_dir], args.judge)
            for capability_dir in capability_dirs
        }
        for experiment in args.experiments
    }

    item_count = sum(len(items[capability_dir]) for capability_dir in capability_dirs)
    quality_header = ["Experiment", *(CAPABILITY_LABELS[capability_dir] for capability_dir in capability_dirs), "Mean"]
    cost_header = [
        "Experiment", "Finished %", "Iteration limit", "Timeout", "Other error", "Seconds", "LLM calls",
        "Tool calls", "Failed tool calls", "Repeated tool calls", "Input tokens", "Output tokens",
    ]
    quality_caption = (f"Score (%) on the {item_count} {items_split} items, judge {args.judge}; "
                       f"Mean is the unweighted mean of the capabilities.")
    cost_caption = (f"Failures (items) and mean cost per item on the {item_count} {items_split} items; "
                    f"- means not recorded.")

    if args.format == "latex":
        sections = [
            *(f"% {line}" for line in setup_lines(configs)),
            latex_table(quality_header, quality_rows(results, capability_dirs), quality_caption),
            latex_table(cost_header, cost_rows(results), cost_caption, environment="table*"),
        ]
    else:
        sections = [
            f"### Quality\n\n{quality_caption}\n\n{markdown_table(quality_header, quality_rows(results, capability_dirs))}",
            f"### Failures and cost\n\n{cost_caption}\n\n{markdown_table(cost_header, cost_rows(results))}",
            "### Setup\n\n" + "\n".join(f"- {line}" for line in setup_lines(configs)),
        ]
    text = "\n\n".join(sections) + "\n"

    if args.output:
        args.output.write_text(text, encoding="utf-8")
        print(f"Tables written to {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
