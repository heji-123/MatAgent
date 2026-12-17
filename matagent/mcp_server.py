from __future__ import annotations

from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import MCPServer

from .config import DATA_DIR
from .models import PropertyPredictor
from .rag import ChromaRAG
from .tools import (
    AdsorptionLookupTool,
    AdsorptionPredictTool,
    CandidateRankingTool,
    RagTool,
    StructureInfoTool,
    SummaryTool,
)


server = MCPServer(
    "MatAgent",
    version="0.1.0",
    instructions=(
        "Materials research tools: parse CIF structures, look up or predict H adsorption "
        "energies, rank candidate alloys, summarize the dataset, and search the local RAG corpus."
    ),
)


class _State:
    def __init__(self):
        predictor = PropertyPredictor()
        self.structure = StructureInfoTool()
        self.lookup = AdsorptionLookupTool()
        self.predict = AdsorptionPredictTool(predictor)
        self.rank = CandidateRankingTool(predictor)
        self.summary = SummaryTool()
        self.rag = RagTool(ChromaRAG())


_state: _State | None = None


def state() -> _State:
    global _state
    if _state is None:
        _state = _State()
    return _state


@server.tool()
def structure_info(cif: str) -> dict:
    """Parse a CIF file and return formula, density, lattice, symmetry and atom count.

    The path must be relative to the project's data/structures directory.
    """
    root = (DATA_DIR / "structures").resolve()
    path = (DATA_DIR / cif).resolve()
    if root not in path.parents:
        raise ValueError("cif must be a file under data/structures")
    return state().structure.run(cif)


@server.tool()
def lookup_adsorption(mp_id: str, plane: Literal["111", "100"]) -> dict:
    """Look up a known H adsorption energy for an mp-id and crystal facet."""
    return state().lookup.run(mp_id=mp_id, plane=plane)


@server.tool()
def predict_adsorption(mp_id: str, plane: Literal["111", "100"]) -> dict:
    """Predict H adsorption energy with the Ridge surrogate for an mp-id and facet."""
    return state().predict.run(mp_id=mp_id, plane=plane)


@server.tool()
def rank_candidates(
    mp_ids: list[str], plane: Literal["111", "100"], top_k: int = 5
) -> dict:
    """Rank candidate mp-ids by predicted H adsorption energy (lowest first)."""
    if not 1 <= top_k <= len(mp_ids):
        raise ValueError("top_k must be between 1 and the number of candidates")
    return state().rank.run(mp_ids=mp_ids, plane=plane, top_k=top_k)


@server.tool()
def summary_stats(plane: Literal["111", "100"]) -> dict:
    """Return count, mean, min and max H adsorption energy for one facet."""
    return state().summary.run(plane=plane)


@server.tool()
def rag_search(query: str, top_k: int = 5) -> dict:
    """Search the local materials RAG corpus and return the top-k documents."""
    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10")
    return state().rag.run(query=query, top_k=top_k)


if __name__ == "__main__":
    server.run()
