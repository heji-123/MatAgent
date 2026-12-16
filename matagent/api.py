from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .agent import MatAgent
from .config import RESULTS_DIR
from .evaluation import evaluate


class AskRequest(BaseModel):
    query: str


app = FastAPI(title="MatAgent", version="0.1.0")
_agent: MatAgent | None = None


def get_agent() -> MatAgent:
    global _agent
    if _agent is None:
        _agent = MatAgent()
    return _agent


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "matagent"}


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>MatAgent</title>
<style>body{font-family:system-ui;max-width:860px;margin:40px auto;padding:0 20px}
textarea{width:100%;height:80px}#out{white-space:pre-wrap;background:#f5f5f5;padding:16px;border-radius:8px}</style></head>
<body><h1>MatAgent</h1>
<p>材料研发工具编排 Agent · 本地演示</p>
<textarea id="q">读取 structures/Cu.cif，返回化学式、密度和原子数。</textarea><br>
<button onclick="ask()">提问</button>
<pre id="out"></pre>
<script>async function ask(){const q=document.getElementById('q').value;const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q})});document.getElementById('out').textContent=await r.text();}</script>
</body></html>"""


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="query is empty")
    result = get_agent().ask(request.query)
    return {
        "tool": result.tool,
        "success": result.success,
        "payload": result.payload,
        "error": result.error,
        "latency_ms": round(result.latency_ms, 3),
    }


@app.get("/metrics")
def metrics() -> Any:
    path = RESULTS_DIR / "metrics.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return evaluate()
