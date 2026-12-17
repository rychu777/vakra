#!/usr/bin/env python3
"""Compare shortlist metrics and paired VAKRA scores on a fixed sample."""

import argparse
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

from benchmark.utils import write_json_atomic
from compare_experiments import EXPERIMENTS_DIR, load_config, load_records, load_scores
from run_experiment import read_json


def calls(record: dict) -> list[dict]:
    return [
        call
        for turn in record.get("output", [])
        for call in turn.get("sequence", {}).get("tool_call", [])
    ]


def ranking_metrics(ranking: list[str], relevant: set[str]) -> dict:
    ranks = [rank for rank, name in enumerate(ranking[:20], 1) if name in relevant]
    dcg = sum(1 / math.log2(rank + 1) for rank in ranks)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(20, len(relevant)) + 1))
    return {
        "recall_at_20": len(ranks) / len(relevant),
        "ndcg_at_20": dcg / ideal,
        "mrr_at_20": 1 / ranks[0] if ranks else 0,
        "f1_at_20": 2 * len(ranks) / (len(relevant) + len(ranking[:20])),
    }


def paired_results(before: dict, after: dict, uuids: set[str]) -> dict:
    paired = sorted(uuids & before.keys() & after.keys())
    counts = Counter((before[uuid] == 1, after[uuid] == 1) for uuid in paired)
    return {
        "baseline_wrong_variant_wrong": counts[False, False],
        "baseline_wrong_variant_correct": counts[False, True],
        "baseline_correct_variant_wrong": counts[True, False],
        "baseline_correct_variant_correct": counts[True, True],
        "unpaired": len(uuids) - len(paired),
        "improved": [uuid for uuid in paired if after[uuid] > before[uuid]],
        "regressed": [uuid for uuid in paired if after[uuid] < before[uuid]],
    }


def capability_metrics(root: Path, ground_truth: dict, judge: str) -> tuple[dict, dict, list]:
    predictions = load_records(root)
    judge_scores = load_scores(root, judge) or {}
    tool_logs = {
        row["uuid"]: row
        for file in (root / "predictions").glob("*_tools.json")
        for row in read_json(file)
    }
    counters = Counter()
    shortlist_confusion = Counter()
    metrics = {}
    audit = []

    def observe(name, value):
        metrics.setdefault(name, []).append(value)

    for uuid, expected in ground_truth.items():
        relevant = {call["name"] for call in calls(expected)}
        predicted = predictions.get(uuid, {})
        tool_log = tool_logs.get(uuid)
        if uuid in judge_scores:
            observe("vakra_accuracy", judge_scores[uuid])
        if predicted:
            counters["predicted"] += 1
            counters["agent_errors"] += predicted["status"] == "error"
            for name in ("failed_tool_calls", "repeated_tool_calls", "executed_tool_calls",
                         "input_tokens", "output_tokens", "duration_s"):
                if name in predicted:
                    observe(name, predicted[name])
        if not tool_log or not relevant:
            continue
        ranking = tool_log["shortlisted_tools"]
        catalog_order = tool_log["all_tools"]
        catalog = set(catalog_order)
        candidates = tool_log.get("candidate_tools")
        if relevant - catalog:
            counters["reference_tool_missing_from_catalog"] += 1
        if candidates is not None:
            observe("recall_in_candidate_pool", len(relevant.intersection(candidates)) / len(relevant))
        if ranking or tool_log.get("tool_selection_s") is not None:
            found = len(relevant.intersection(ranking))
            selected = set(ranking) & catalog
            relevant_in_catalog = relevant & catalog
            shortlist_confusion.update({
                "true_positive": len(selected & relevant_in_catalog),
                "false_positive": len(selected - relevant_in_catalog),
                "false_negative": len(relevant_in_catalog - selected),
                "true_negative": len(catalog - (selected | relevant_in_catalog)),
            })
            observe("all_reference_tools_shortlisted", relevant.issubset(ranking))
            observe("shortlist_recall", found / len(relevant))
            observe("shortlist_precision", found / len(ranking) if ranking else 0)
            observe("shortlist_f1", 2 * found / (len(relevant) + len(ranking)))
            if tool_log.get("ranking_applied", ranking != catalog_order):
                # When the full catalog is passed in its original order, there is no rank.
                for name, value in ranking_metrics(ranking, relevant).items():
                    observe(name, value)
        if tool_log.get("tool_selection_s") is not None:
            observe("tool_selection_s", tool_log["tool_selection_s"])
        predicted_calls = calls(predicted)
        unexpected = [call for call in predicted_calls if call.get("name") not in relevant]
        missing_from_shortlist = relevant - set(ranking)
        missing_from_calls = relevant - {call.get("name") for call in predicted_calls}
        if unexpected or missing_from_shortlist or (predicted and missing_from_calls):
            audit.append({
                "uuid": uuid,
                "domain": expected["domain"],
                "score": judge_scores.get(uuid),
                "reference_output": [
                    {"query": turn["query"], "answer": turn["answer"]} for turn in expected["output"]
                ],
                "reference_calls": calls(expected),
                "predicted_calls": predicted_calls,
                "predicted_answers": [turn["answer"] for turn in predicted.get("output", [])],
                "calls_to_review": unexpected,
                "reference_tools_missing_from_candidates": sorted(relevant - set(candidates))
                if candidates is not None else None,
                "reference_tools_missing_from_shortlist": sorted(missing_from_shortlist),
                "reference_tools_missing_from_calls": sorted(missing_from_calls),
            })

    return {
        "expected": len(ground_truth),
        "scored": sum(uuid in judge_scores for uuid in ground_truth),
        **counters,
        "shortlist_confusion": dict(shortlist_confusion),
        "metrics": {name: {"mean": mean(values), "n": len(values)} for name, values in metrics.items()},
    }, judge_scores, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("experiments", nargs="+")
    parser.add_argument("--judge", default="gpt-oss-20b")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = read_json(args.manifest)
    split = args.manifest.parent.name
    for experiment in args.experiments:
        experiment_split = load_config(experiment)["split"]
        if experiment_split != split and manifest.get("source") != f"experiments/splits/{experiment_split}.json":
            parser.error(f"{experiment} ran on neither {split} nor its source split")

    report = {}
    all_scores = {experiment: {} for experiment in args.experiments}
    all_uuids = set()
    for capability, domains in manifest["capabilities"].items():
        uuids = {uuid for items in domains.values() for uuid in items}
        ground_truth = {
            row["uuid"]: row
            for domain in domains
            for row in read_json(args.manifest.parent / capability / "output" / f"{domain}.json")
            if row["uuid"] in uuids
        }
        if ground_truth.keys() != uuids:
            parser.error(f"{capability} ground truth does not match the sample manifest")
        results, scores, reviews = {}, {}, {}
        for experiment in args.experiments:
            root = EXPERIMENTS_DIR / experiment / capability
            results[experiment], scores[experiment], reviews[experiment] = capability_metrics(
                root, ground_truth, args.judge
            )
            all_scores[experiment].update(
                ((capability, uuid), value) for uuid, value in scores[experiment].items()
            )
        all_uuids.update((capability, uuid) for uuid in uuids)
        report[capability] = {
            "experiments": results,
            "paired_results": [
                {"baseline": before, "variant": after, **paired_results(scores[before], scores[after], uuids)}
                for before, after in combinations(args.experiments, 2)
            ],
            "tool_calls_to_review": reviews,
        }
    report["overall_paired_results"] = [
        {"baseline": before, "variant": after,
         **paired_results(all_scores[before], all_scores[after], all_uuids)}
        for before, after in combinations(args.experiments, 2)
    ]
    if args.output:
        write_json_atomic(args.output, report, ensure_ascii=False)
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
