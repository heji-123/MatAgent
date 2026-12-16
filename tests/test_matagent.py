from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from matagent.agent import MatAgent
from matagent.api import app
from matagent.evaluation import evaluate
from matagent.llm_planner import LLMPlanner
from matagent.planner import RuleBasedPlanner


@pytest.fixture(scope="session")
def agent() -> MatAgent:
    return MatAgent()


def test_planner_routes():
    planner = RuleBasedPlanner()
    assert planner.plan("读取 structures/Cu.cif，返回化学式、密度和原子数。").tool == "structure_info"
    assert planner.plan("请查询 mp-1007755 在 (111) 晶面的 H 吸附能。").tool == "lookup_adsorption"
    assert planner.plan("请预测 mp-1007755 在 (111) 晶面的 H 吸附能。").tool == "predict_adsorption"
    assert planner.plan("请统计 (111) 晶面吸附能数据的样本数。").tool == "summary_stats"
    assert planner.plan("d 带中心如何定义？").tool == "rag_search"


def test_structure_agent(agent):
    result = agent.ask("读取 structures/Cu.cif，返回化学式、密度和原子数。")
    assert result.success
    assert result.payload["formula"] == "Cu"
    assert result.payload["n_sites"] == 4


def test_lookup_and_prediction(agent):
    lookup = agent.ask("请查询 mp-1007755 在 (111) 晶面的 H 吸附能。")
    assert lookup.success
    assert isinstance(lookup.payload["energy"], float)

    prediction = agent.ask("请预测 mp-1007755 在 (111) 晶面的 H 吸附能。")
    assert prediction.success
    assert isinstance(prediction.payload["energy"], float)


def test_rag_and_summary(agent):
    rag = agent.ask("H 吸附能的单位和符号约定是什么？")
    assert rag.success
    assert any(doc["id"] == "adsorption_energy" for doc in rag.payload["results"])

    summary = agent.ask("请统计 (111) 晶面吸附能数据的样本数。")
    assert summary.success
    assert summary.payload["count"] == 139


def test_evaluate_benchmark(agent):
    metrics = evaluate(agent=agent, save=False)
    assert metrics["n_tasks"] == 120
    assert 0 <= metrics["tool_call_success_rate"] <= 1
    assert 0 <= metrics["answer_accuracy"] <= 1
    assert 0 <= metrics["top5_hit_rate"] <= 1
    assert 0 <= metrics["rag_recall_at_5"] <= 1


def test_api():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    assert "MatAgent" in client.get("/").text
    response = client.post("/ask", json={"query": "读取 structures/Cu.cif，返回化学式、密度和原子数。"})
    assert response.status_code == 200
    assert response.json()["payload"]["formula"] == "Cu"


def test_llm_planner_parsing_without_network():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"tool":"structure_info","args":{"cif":"structures/Cu.cif"}}'
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    planner = LLMPlanner(api_key="test", client=client)
    plan = planner.plan("读取 structures/Cu.cif")
    assert plan.tool == "structure_info"
    assert plan.args["cif"] == "structures/Cu.cif"
