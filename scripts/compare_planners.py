from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matagent.agent import MatAgent
from matagent.evaluation import evaluate
from matagent.llm_planner import LLMPlanner


def main() -> None:
    rule_metrics = evaluate(agent=MatAgent(), save=False)
    try:
        llm_metrics = evaluate(agent=MatAgent(planner=LLMPlanner()), save=False)
    except RuntimeError as exc:
        print(f"LLM comparison skipped: {exc}")
        return
    output = {
        "rule": rule_metrics,
        "llm": llm_metrics,
        "notes": "Both planners run the same 120 tasks. LLM results depend on the configured API key/model.",
    }
    (ROOT / "results" / "llm_vs_rule.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
