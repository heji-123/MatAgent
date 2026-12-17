# MatAgent

面向材料研发的工具编排 Agent：将自然语言问题转化为工具调用计划，调用结构解析、吸附能数据查询、代理模型预测、候选排序、统计汇总和文档检索工具，并返回经过校验的结果。

公开仓库：[github.com/heji-123/MatAgent](https://github.com/heji-123/MatAgent)

## 快速开始

```bash
python -m pip install -r requirements.txt
python scripts/build_assets.py
python -m matagent.cli evaluate
python -m matagent.cli ask "读取 structures/Cu.cif，返回化学式、密度和原子数。"
```

启动 HTTP 服务：

```bash
python -m uvicorn matagent.api:app --host 127.0.0.1 --port 8000
```

浏览器打开 `http://127.0.0.1:8000/` 即可使用交互页面。

运行测试：

```bash
python -m pytest -q
```

## 架构

```text
Planner
  ├── RuleBasedPlanner        把自然语言映射为工具调用计划
  └── LLMPlanner              调用 OpenAI-compatible Chat API 生成计划
Tool Retriever
  └── ToolRegistry            工具注册表与参数调用
Executor
  └── ToolExecutor            执行工具、捕获工具异常
Validator
  └── Validator               校验字段、数值范围和返回长度
Reporter
  └── Reporter                生成可读结果

Tools
  ├── structure_info          pymatgen 解析 CIF、密度、晶格、空间群
  ├── lookup_adsorption       查询本地 (111)/(100) 吸附能数据
  ├── predict_adsorption      Ridge 代理模型预测吸附能
  ├── rank_candidates         预测得分排序并返回 Top-k
  ├── summary_stats           数据集统计
  └── rag_search              ChromaDB + char-ngram TF-IDF 文档检索
```

## Planner

项目提供两种规划方式：

- `RuleBasedPlanner`：规则匹配，离线运行，适合固定流程和可复现评测；
- `LLMPlanner`：调用 OpenAI-compatible Chat API（如 DeepSeek），通过提示词生成 `{tool, args}` 计划。

## LLM Planner

```bash
$env:MATAGENT_LLM_API_KEY = "your-key"
$env:MATAGENT_LLM_BASE_URL = "https://api.deepseek.com"
$env:MATAGENT_LLM_MODEL = "deepseek-chat"
python scripts/compare_planners.py
```

`scripts/compare_planners.py` 会在同一套 120 条任务上分别运行规则 Planner 和 LLM Planner，结果写入 `results/llm_vs_rule.json`。环境变量配置见 `.env.example`。

同一套 120 条任务上的对比结果：

| Planner | Tool success | Answer accuracy | Top-5 | RAG Recall@5 | 平均延迟 |
|---|---:|---:|---:|---:|---:|
| Rule-based | **100%** | **92.05%** | **63.33%** | **100%** | 约 2 ms |
| LLM (DeepSeek) | **100%** | **92.05%** | **63.33%** | **100%** | 约 653 ms |

## MCP Server

MatAgent 提供 stdio MCP server，支持 `tools/list` 和 `tools/call`，把 6 类材料工具封装给支持 MCP 的客户端：

```text
structure_info       CIF 解析、化学式、密度、晶格、空间群
lookup_adsorption    查询已知吸附能
predict_adsorption   Ridge 代理模型预测
rank_candidates      候选合金排序
summary_stats        数据集统计
rag_search           ChromaDB RAG 检索
```

启动方式：

```bash
python -m matagent.mcp_server
```

客户端配置示例：

```json
{
  "mcpServers": {
    "matagent": {
      "command": "python",
      "args": ["-m", "matagent.mcp_server"],
      "cwd": "/path/to/MatAgent"
    }
  }
}
```

运行：

```bash
python -m pytest -q
```

## 数据

数据来自高熵合金 HER 项目，包含 (111)/(100) 晶面吸附能及 d 带相关特征：

- `(111)`：135 条特征样本，`(100)`：232 条有效特征样本；
- `adsorption_111.csv`：139 条吸附能记录，`adsorption_100.csv`：237 条；
- 按 `mp-id` 使用固定 seed 做 80/20 划分；
- CIF 结构、RAG 文档和 120 条任务集由 `scripts/build_assets.py` 生成。

数据结构与字段说明见 `data/README.md`。

## 工具和评测

结构解析、数据查询、性质预测、候选排序、统计汇总和 RAG 检索均封装为显式工具。评测集包含 120 条任务：

- 结构解析 5 条、数据查询 30 条、性质预测 47 条；
- 候选排序 12 条、知识检索 20 条、统计汇总 6 条。

评测指标：

- **Tool call success**：成功选中预期工具并完成执行与校验；
- **Answer accuracy**：结构、查询、预测、汇总任务的答案满足容差；
- **Top-5 hit rate**：候选排序任务中，预测 Top-5 与真实 Top-5 的集合重合比例；
- **RAG Recall@5**：期望文档出现在检索结果前 5 条的比例；
- **Task completion rate**：返回有效结果的任务比例。

当前结果（`results/metrics.json`）：

| 指标 | 结果 |
|---|---:|
| 任务数 | 120 |
| Tool call success | **100%** |
| Task completion | **100%** |
| Answer accuracy | **92.05%**（81/88） |
| Top-5 hit rate | **63.33%** |
| RAG Recall@5 | **100%**（19 篇文档 / 20 条查询） |
| 平均任务延迟 | **约 3 ms** |
| P95 延迟 | **约 15 ms** |

## 技术栈

Python、pymatgen、scikit-learn、ChromaDB、FastAPI、httpx、pytest。
