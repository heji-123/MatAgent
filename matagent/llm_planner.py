from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from .planner import Plan, PlanError


REQUIRED_ARGS = {
    "structure_info": ["cif"],
    "lookup_adsorption": ["mp_id", "plane"],
    "predict_adsorption": ["mp_id", "plane"],
    "rank_candidates": ["mp_ids", "plane"],
    "summary_stats": ["plane"],
    "rag_search": ["query"],
}

SYSTEM_PROMPT = """You are the planner for MatAgent, a materials-research tool agent.
Choose exactly one tool and produce JSON only. Do not explain.

Tools and argument schemas:
- structure_info: {"cif": "path/to/file.cif"}
- lookup_adsorption: {"mp_id": "mp-...", "plane": "111" or "100"}
- predict_adsorption: {"mp_id": "mp-...", "plane": "111" or "100"}
- rank_candidates: {"mp_ids": ["mp-...", ...], "plane": "111" or "100", "top_k": 5}
- summary_stats: {"plane": "111" or "100"}
- rag_search: {"query": "the user's question", "top_k": 5}

Rules:
- Use lookup_adsorption when the user asks to query known data.
- Use predict_adsorption when the user asks to predict with the surrogate model.
- Use rank_candidates when the user asks to rank a candidate list; copy every
  candidate mp-id from the query.
- Use structure_info only when a .cif path is present.
- Use rag_search for definition/principle/explanation questions.
- Use summary_stats for count/mean/max dataset statistics.
Return exactly: {"tool": "...", "args": {...}}
"""


class LLMPlanner:
    """LLM-backed planner using an OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        client: httpx.Client | None = None,
    ):
        self.api_key = api_key or os.getenv("MATAGENT_LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        self.base_url = (
            base_url
            or os.getenv("MATAGENT_LLM_BASE_URL")
            or os.getenv("DEEPSEEK_BASE_URL")
            or "https://api.deepseek.com"
        ).rstrip("/")
        self.model = (
            model
            or os.getenv("MATAGENT_LLM_MODEL")
            or os.getenv("DEEPSEEK_MODEL")
            or "deepseek-chat"
        )
        self.client = client or httpx.Client(timeout=60.0)
        if not self.api_key and client is None:
            raise RuntimeError(
                "No LLM API key. Set MATAGENT_LLM_API_KEY or DEEPSEEK_API_KEY; "
                "the default rule-based planner needs no key."
            )

    def _prompt(self, query: str) -> str:
        return f"{SYSTEM_PROMPT}\n\nUser query:\n{query}\n\nJSON plan:"

    def plan(self, query: str) -> Plan:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self._prompt(query)},
            ],
            "temperature": 0,
            "max_tokens": 700,
            "response_format": {"type": "json_object"},
        }
        response = self.client.post(
            f"{self.base_url}/chat/completions", headers=headers, json=payload
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.S)
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise PlanError(f"LLM returned non-JSON: {content[:200]}") from exc
        tool = parsed.get("tool")
        args = parsed.get("args") or {}
        if tool not in REQUIRED_ARGS:
            raise PlanError(f"LLM selected unknown tool: {tool}")
        missing = [key for key in REQUIRED_ARGS[tool] if key not in args]
        if missing:
            raise PlanError(f"LLM plan missing {missing} for {tool}")
        if tool == "rank_candidates":
            args.setdefault("top_k", 5)
        if tool == "rag_search":
            args.setdefault("top_k", 5)
        return Plan(tool, args, "llm planner")
