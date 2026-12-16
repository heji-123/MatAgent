# 数据说明

本项目使用高熵合金 HER 数据，来源于 Materials Project / Open Catalyst Project (OC20) 记录：

- `features_111.csv`：(111) 晶面特征与 H 吸附能（`Energy_111`），135 行；
- `features_100.csv`：(100) 晶面特征与 H 吸附能（`Energy_100`），237 行；
- `adsorption_111.csv`：139 条 (111) 吸附能记录，用于查询与统计工具；
- `adsorption_100.csv`：237 条 (100) 吸附能记录；
- `alloy_index.csv`：3,559 条合金索引；
- `splits_111.json`、`splits_100.json`：固定 seed 的 80/20 mp-id 划分；
- `structures/*.cif`：用于结构解析任务的 pymatgen 结构文件；
- `corpus/rag_docs.jsonl`：RAG 使用的领域文档；
- `tasks.json`：由 `scripts/build_assets.py` 生成的 120 条评测任务。
