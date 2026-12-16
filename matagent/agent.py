from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .models import PropertyPredictor
from .planner import Plan, PlanError, RuleBasedPlanner
from .rag import ChromaRAG
from .tools import (
    AdsorptionLookupTool,
    AdsorptionPredictTool,
    CandidateRankingTool,
    RagTool,
    StructureInfoTool,
    SummaryTool,
    ToolExecutor,
    ToolRegistry,
    ToolRetriever,
    Validator,
)


@dataclass
class AgentResult:
    query: str
    tool: str
    success: bool
    payload: Any = None
    error: str | None = None
    latency_ms: float = 0.0
    plan: Plan | None = None
    report: str | None = None


class Reporter:
    """Turn a validated payload into a compact, human-readable sentence."""

    def report(self, tool: str, payload: Any) -> str:
        if not isinstance(payload, dict):
            return str(payload)
        if tool == "structure_info":
            return f"{payload.get('formula')}，密度 {payload.get('density'):.3f} g/cm³，{payload.get('n_sites')} 个原子"
        if tool in {"lookup_adsorption", "predict_adsorption"}:
            return f"{payload.get('mp_id')} ({payload.get('plane')})：{payload.get('energy'):.3f} eV"
        if tool == "rank_candidates":
            ids = [item["mp_id"] for item in payload.get("ranking", [])]
            return "Top-" + "-".join(ids)
        if tool == "summary_stats":
            return f"({payload.get('plane')}) 样本数 {payload.get('count')}，平均 {payload.get('mean'):.3f} eV，最大 {payload.get('max'):.3f} eV"
        if tool == "rag_search":
            return "；".join(item["title"] for item in payload.get("results", []))
        return str(payload)


class MatAgent:
    def __init__(self, planner=None):
        self.predictor = PropertyPredictor()
        self.rag = ChromaRAG()
        self.registry = ToolRegistry(
            [
                StructureInfoTool(),
                AdsorptionLookupTool(),
                AdsorptionPredictTool(self.predictor),
                CandidateRankingTool(self.predictor),
                SummaryTool(),
                RagTool(self.rag),
            ]
        )
        self.planner = planner or RuleBasedPlanner()
        self.retriever = ToolRetriever()
        self.executor = ToolExecutor(self.registry)
        self.validator = Validator()
        self.reporter = Reporter()

    def ask(self, query: str) -> AgentResult:
        start = time.perf_counter()
        try:
            plan = self.planner.plan(query)
            self.retriever.retrieve(self.registry, plan.tool)
            result = self.executor.execute(plan)
            valid, error = self.validator.validate(result)
            return AgentResult(
                query=query,
                tool=plan.tool,
                success=valid,
                payload=result.payload if valid else None,
                error=error or result.error,
                latency_ms=(time.perf_counter() - start) * 1000,
                plan=plan,
                report=self.reporter.report(plan.tool, result.payload) if valid else None,
            )
        except (PlanError, KeyError, ValueError) as exc:
            return AgentResult(
                query=query,
                tool="",
                success=False,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=(time.perf_counter() - start) * 1000,
            )
