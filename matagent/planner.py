from __future__ import annotations

import re
from dataclasses import dataclass


class PlanError(ValueError):
    pass


@dataclass
class Plan:
    tool: str
    args: dict
    reason: str


PLANE_RE = re.compile(r"\((111|100)\)")
PLANE_TEXT_RE = re.compile(r"(111|100)\s*晶面")
MP_RE = re.compile(r"mp-\d+", flags=re.IGNORECASE)
CIF_RE = re.compile(r"([\w./\\-]+\.cif)", flags=re.IGNORECASE)
TOP_RE = re.compile(r"top[-\s]?(\d+)", flags=re.IGNORECASE)


class RuleBasedPlanner:
    """Rule-based planner for the tasks supported by the tool registry."""

    def plan(self, query: str) -> Plan:
        q = query.lower()
        mp_ids = MP_RE.findall(query)
        plane = self._plane(query)

        if "cif" in q or "结构解析" in query:
            match = CIF_RE.search(query)
            if match:
                return Plan("structure_info", {"cif": match.group(1)}, "CIF structure parsing")

        if "统计" in query or "样本数" in query:
            if plane:
                return Plan("summary_stats", {"plane": plane}, "dataset summary")

        if "排序" in query or "top-5" in q or "top 5" in q:
            if plane and mp_ids:
                return Plan(
                    "rank_candidates",
                    {"mp_ids": mp_ids, "plane": plane, "top_k": self._top_k(query)},
                    "candidate ranking",
                )

        if "预测" in query:
            if plane and mp_ids:
                return Plan(
                    "predict_adsorption",
                    {"mp_id": mp_ids[0], "plane": plane},
                    "surrogate property prediction",
                )

        if mp_ids and ("查询" in query or "吸附能" in query):
            if plane:
                return Plan(
                    "lookup_adsorption",
                    {"mp_id": mp_ids[0], "plane": plane},
                    "dataset lookup",
                )

        return Plan(
            "rag_search",
            {"query": query, "top_k": self._top_k(query)},
            "knowledge-base retrieval fallback",
        )

    @staticmethod
    def _plane(query: str) -> str | None:
        match = PLANE_RE.search(query) or PLANE_TEXT_RE.search(query)
        return match.group(1) if match else None

    @staticmethod
    def _top_k(query: str) -> int:
        match = TOP_RE.search(query)
        return int(match.group(1)) if match else 5
