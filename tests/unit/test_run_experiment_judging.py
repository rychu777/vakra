"""Tests for how scripts/run_experiment.py reads the evaluator's results.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from run_experiment import count_judge_errors, results_resume_problem  # noqa: E402


def turn(answer: str, groundedness: str | None, trials: list[str] = ()) -> dict:
    return {
        "metadata": {
            "score_explanation": {"answer": answer, "exactmatch": "Missing expected tool_responses.",
                                  "groundedness": groundedness},
            "groundedness_trials": [{"score": 0.0, "explanation": trial} for trial in trials],
        }
    }


def results(*turns: dict, **fields) -> dict:
    return {**fields, "domains": {"hockey": {"dialogues": [{"details": {"per_turn": list(turns)}}]}}}


def test_a_failed_groundedness_judgment_counts_once_although_its_trial_repeats_it():
    error = "Judge Error empty output."
    evaluated = results(
        turn("Correct.", error, trials=[error, "Grounded.", error]),
        turn(error, None),
        turn("Correct.", "Grounded.", trials=["Grounded.", error]),
    )

    assert count_judge_errors(evaluated) == 2


def test_results_without_judge_errors_count_zero():
    assert count_judge_errors(results(turn("Correct.", None))) == 0
    assert count_judge_errors({}) == 0


def test_resume_needs_results_of_the_current_evaluator_with_the_same_k():
    assert results_resume_problem(results(groundedness_k=1, metrics_version=2), judge_k=1) is None
    assert "--judge-k 3" in results_resume_problem(results(groundedness_k=3, metrics_version=2), judge_k=1)
    assert "older evaluator" in results_resume_problem(results(), judge_k=1)
