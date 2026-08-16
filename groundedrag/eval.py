"""Runs a labeled QA set through the agent and reports aggregate metrics:
mean groundedness score, % of answers accepted as grounded, and mean
retries needed. This is what you'd run in CI to catch regressions when you
change the prompt, the chunker, or the embedding model.
"""
from __future__ import annotations
import json
import statistics
from .agent import ask
from .llm import get_default_llm


def load_eval_set(path: str) -> list[dict]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def run_eval(eval_path: str, llm=None) -> dict:
    llm = llm or get_default_llm()
    items = load_eval_set(eval_path)
    results = []

    for item in items:
        result = ask(item["question"], llm)
        results.append(
            {
                "question": item["question"],
                "groundedness_score": result.groundedness_score,
                "grounded": result.grounded,
                "attempts": result.attempts,
            }
        )

    scores = [r["groundedness_score"] for r in results]
    report = {
        "n": len(results),
        "mean_groundedness": round(statistics.mean(scores), 3) if scores else 0.0,
        "pct_grounded": round(
            100 * sum(r["grounded"] for r in results) / len(results), 1
        )
        if results
        else 0.0,
        "mean_attempts": round(statistics.mean(r["attempts"] for r in results), 2)
        if results
        else 0.0,
        "results": results,
    }
    return report


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "eval/eval_set.jsonl"
    report = run_eval(path)
    print(json.dumps(report, indent=2))
