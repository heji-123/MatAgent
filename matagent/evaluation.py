from __future__ import annotations

import json
from collections import defaultdict
from statistics import mean
from typing import Any

import numpy as np

from .agent import MatAgent
from .config import RESULTS_DIR
from .data import load_tasks


PREDICTION_TOLERANCE_EV = 0.5
LOOKUP_TOLERANCE_EV = 1e-3
STRUCTURE_DENSITY_TOLERANCE = 0.05
SUMMARY_TOLERANCE = 0.02


def _answer_correct(category: str, expected: dict, payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    if category == "structure":
        return (
            payload.get("formula") == expected["formula"]
            and abs(float(payload.get("density", -1)) - float(expected["density"]))
            <= STRUCTURE_DENSITY_TOLERANCE
            and int(payload.get("n_sites", -1)) == int(expected["n_sites"])
        )
    if category == "lookup":
        return abs(float(payload.get("energy", 1e9)) - float(expected["energy"])) <= LOOKUP_TOLERANCE_EV
    if category == "prediction":
        return (
            abs(float(payload.get("energy", 1e9)) - float(expected["energy"]))
            <= PREDICTION_TOLERANCE_EV
        )
    if category == "summary":
        metric = expected["metric"]
        if metric not in payload:
            return False
        if metric == "count":
            return int(payload[metric]) == int(expected["value"])
        return abs(float(payload[metric]) - float(expected["value"])) <= SUMMARY_TOLERANCE
    return False


def evaluate(agent: MatAgent | None = None, save: bool = True) -> dict:
    agent = agent or MatAgent()
    tasks = load_tasks()
    rows: list[dict] = []
    category_stats: dict[str, dict] = defaultdict(
        lambda: {"n": 0, "tool_success": 0, "answer_correct": 0, "answer_n": 0}
    )

    answer_correct_total = 0
    answer_total = 0
    tool_success_total = 0
    completion_total = 0
    ranking_overlaps: list[float] = []
    rag_hits: list[float] = []
    latencies: list[float] = []

    for task in tasks:
        result = agent.ask(task["query"])
        expected = task["expected"]
        category = task["category"]
        tool_match = result.tool == expected["tool"]
        tool_success = bool(result.success and tool_match)
        tool_success_total += int(tool_success)
        completion_total += int(result.success)
        latencies.append(result.latency_ms)
        category_stats[category]["n"] += 1
        category_stats[category]["tool_success"] += int(tool_success)

        answer_correct = False
        extra: dict[str, Any] = {}
        if category in {"structure", "lookup", "prediction", "summary"}:
            answer_total += 1
            category_stats[category]["answer_n"] += 1
            answer_correct = _answer_correct(category, expected, result.payload)
            if answer_correct:
                answer_correct_total += 1
                category_stats[category]["answer_correct"] += 1
        elif category == "ranking":
            predicted = []
            if isinstance(result.payload, dict):
                predicted = [x["mp_id"] for x in result.payload.get("ranking", [])]
            overlap = len(set(predicted) & set(expected["top5"])) / 5.0
            ranking_overlaps.append(overlap)
            extra["top5_overlap"] = round(overlap, 4)
            extra["predicted_top5"] = predicted
        elif category == "rag":
            predicted_docs = []
            if isinstance(result.payload, dict):
                predicted_docs = [x["id"] for x in result.payload.get("results", [])]
            hit = 1.0 if expected["doc"] in predicted_docs else 0.0
            rag_hits.append(hit)
            extra["rag_hit_at_5"] = hit
            extra["predicted_docs"] = predicted_docs

        rows.append(
            {
                "id": task["id"],
                "category": category,
                "query": task["query"],
                "expected_tool": expected["tool"],
                "predicted_tool": result.tool,
                "tool_match": tool_match,
                "success": result.success,
                "answer_correct": bool(answer_correct) if category in {"structure", "lookup", "prediction", "summary"} else None,
                "error": result.error,
                "latency_ms": round(result.latency_ms, 3),
                **extra,
            }
        )

    metrics = {
        "n_tasks": len(tasks),
        "tool_call_success_rate": round(tool_success_total / len(tasks), 4),
        "task_completion_rate": round(completion_total / len(tasks), 4),
        "answer_accuracy": round(answer_correct_total / answer_total, 4),
        "answer_correct": answer_correct_total,
        "answer_total": answer_total,
        "top5_hit_rate": round(float(mean(ranking_overlaps)), 4),
        "rag_recall_at_5": round(float(mean(rag_hits)), 4),
        "avg_latency_ms": round(float(mean(latencies)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
        "by_category": {k: dict(v) for k, v in category_stats.items()},
        "model_metrics": agent.predictor.metrics(),
        "eval_definitions": {
            "tool_call_success": "expected tool selected and tool execution/validation succeeded",
            "answer_accuracy": "structure/lookup/prediction/summary tasks that passed their tolerances",
            "top5_hit_rate": "mean overlap between predicted top-5 and true top-5 over ranking tasks",
            "rag_recall_at_5": "fraction of RAG queries whose expected document appears in top-5",
            "prediction_tolerance_eV": PREDICTION_TOLERANCE_EV,
        },
    }

    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (RESULTS_DIR / "task_results.jsonl").write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
            encoding="utf-8",
        )
    return metrics
