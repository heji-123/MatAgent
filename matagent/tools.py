from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .config import DATA_DIR
from .data import load_adsorption
from .models import PropertyPredictor
from .rag import ChromaRAG


@dataclass
class ToolResult:
    tool: str
    success: bool
    payload: Any = None
    latency_ms: float = 0.0
    error: str | None = None


class StructureInfoTool:
    name = "structure_info"

    def run(self, cif: str) -> dict:
        path = DATA_DIR / cif
        if not path.exists():
            raise FileNotFoundError(f"CIF not found: {cif}")
        structure = Structure.from_file(str(path))
        analyzer = SpacegroupAnalyzer(structure, symprec=1e-3)
        lattice = structure.lattice
        return {
            "formula": structure.composition.reduced_formula,
            "density": float(structure.density),
            "n_sites": len(structure),
            "lattice": {
                "a": float(lattice.a),
                "b": float(lattice.b),
                "c": float(lattice.c),
                "alpha": float(lattice.alpha),
                "beta": float(lattice.beta),
                "gamma": float(lattice.gamma),
            },
            "spacegroup": analyzer.get_space_group_symbol(),
        }


class AdsorptionLookupTool:
    name = "lookup_adsorption"

    def __init__(self):
        self.frames = {plane: load_adsorption(plane).set_index("mp_id") for plane in ("111", "100")}

    def run(self, mp_id: str, plane: str) -> dict:
        if plane not in self.frames:
            raise ValueError(f"unsupported plane: {plane}")
        if mp_id not in self.frames[plane].index:
            raise KeyError(f"mp-id not found for ({plane}): {mp_id}")
        return {
            "mp_id": mp_id,
            "plane": plane,
            "energy": float(self.frames[plane].loc[mp_id, "energy"]),
        }


class AdsorptionPredictTool:
    name = "predict_adsorption"

    def __init__(self, predictor: PropertyPredictor):
        self.predictor = predictor

    def run(self, mp_id: str, plane: str) -> dict:
        return {
            "mp_id": mp_id,
            "plane": plane,
            "energy": self.predictor.predict(mp_id, plane),
        }


class CandidateRankingTool:
    name = "rank_candidates"

    def __init__(self, predictor: PropertyPredictor):
        self.predictor = predictor

    def run(self, mp_ids: list[str], plane: str, top_k: int = 5) -> dict:
        ranked = self.predictor.rank(mp_ids, plane, top_k)
        return {"plane": plane, "top_k": top_k, "ranking": ranked}


class SummaryTool:
    name = "summary_stats"

    def __init__(self):
        self.frames = {plane: load_adsorption(plane) for plane in ("111", "100")}

    def run(self, plane: str) -> dict:
        values = self.frames[plane]["energy"]
        return {
            "plane": plane,
            "count": int(values.count()),
            "mean": float(values.mean()),
            "max": float(values.max()),
            "min": float(values.min()),
        }


class RagTool:
    name = "rag_search"

    def __init__(self, rag: ChromaRAG | None = None):
        self.rag = rag or ChromaRAG()

    def run(self, query: str, top_k: int = 5) -> dict:
        return {"query": query, "results": self.rag.search(query, top_k=top_k)}


class ToolRegistry:
    def __init__(self, tools: list[Any]):
        self._tools = {tool.name: tool for tool in tools}

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def call(self, name: str, args: dict) -> ToolResult:
        start = time.perf_counter()
        if name not in self._tools:
            return ToolResult(name, False, error=f"unknown tool: {name}")
        try:
            payload = self._tools[name].run(**args)
            return ToolResult(
                name,
                True,
                payload=payload,
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        except Exception as exc:
            return ToolResult(
                name,
                False,
                latency_ms=(time.perf_counter() - start) * 1000,
                error=f"{type(exc).__name__}: {exc}",
            )


class Validator:
    """Validate tool outputs before they are accepted as an answer."""

    def validate(self, result: ToolResult) -> tuple[bool, str | None]:
        if not result.success:
            return False, result.error or "tool failed"
        payload = result.payload
        if result.tool == "structure_info":
            ok = bool(payload.get("formula")) and float(payload.get("density", 0)) > 0
        elif result.tool in {"lookup_adsorption", "predict_adsorption"}:
            ok = isinstance(payload.get("energy"), (int, float))
        elif result.tool == "rank_candidates":
            ok = (
                isinstance(payload.get("ranking"), list)
                and 0 < len(payload["ranking"]) <= int(payload.get("top_k", 5))
            )
        elif result.tool == "summary_stats":
            ok = all(k in payload for k in ("count", "mean", "max", "min"))
        elif result.tool == "rag_search":
            ok = isinstance(payload.get("results"), list) and len(payload["results"]) > 0
        else:
            ok = True
        return ok, None if ok else "validator rejected payload"


class ToolRetriever:
    """Tool registry lookup; keeps the agent independent from concrete tools."""

    def retrieve(self, registry: ToolRegistry, name: str) -> str:
        if name not in registry.names:
            raise KeyError(f"tool not registered: {name}")
        return name


class ToolExecutor:
    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def execute(self, plan):
        return self.registry.call(plan.tool, plan.args)
