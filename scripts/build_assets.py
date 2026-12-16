"""Prepare MatAgent datasets, structure fixtures, RAG documents and tasks."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifWriter
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CORPUS_DIR = DATA / "corpus"
STRUCT_DIR = DATA / "structures"
CORPUS_DIR.mkdir(parents=True, exist_ok=True)
STRUCT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
rng = random.Random(SEED)


def clean_features() -> None:
    mappings = {
        "111": {
            "columns": {
                "mp-id": "mp_id",
                "d_band_width (eV)": "d_band_width",
                "d_band_center(eV)": "d_band_center",
                "d_111": "d_spacing",
                "Energy_111": "energy",
            },
        },
        "100": {
            "columns": {
                "mp-id": "mp_id",
                "d_band_width (eV)": "d_band_width",
                "d_band_center(eV)": "d_band_center",
                "d_111 (Å)": "d_spacing",
                "Energy_100": "energy",
            },
        },
    }
    for plane, cfg in mappings.items():
        df = pd.read_csv(DATA / f"features_{plane}.csv")
        df = df.rename(columns=cfg["columns"])
        keep = ["mp_id", "d_band_width", "d_band_center", "d_spacing", "energy"]
        df = df[keep].dropna().drop_duplicates(subset=["mp_id"]).reset_index(drop=True)
        df.to_csv(DATA / f"features_{plane}_clean.csv", index=False)

        ads = pd.read_csv(DATA / f"adsorption_{plane}.csv")
        ads = ads.rename(columns={"mpid": "mp_id", "Energy_111": "energy", "Energy_100": "energy"})
        ads = ads[["mp_id", "formula", "energy"]].dropna().drop_duplicates(subset=["mp_id"])
        ads.to_csv(DATA / f"adsorption_{plane}_clean.csv", index=False)

        train_idx, test_idx = train_test_split(
            df.index.to_numpy(), test_size=0.2, random_state=SEED, shuffle=True
        )
        splits = {
            "train": df.loc[train_idx, "mp_id"].tolist(),
            "test": df.loc[test_idx, "mp_id"].tolist(),
        }
        (DATA / f"splits_{plane}.json").write_text(
            json.dumps(splits, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def build_structures() -> list[dict]:
    structures = {
        "Cu": Structure.from_spacegroup("Fm-3m", Lattice.cubic(3.615), ["Cu"], [[0, 0, 0]]),
        "Pt": Structure.from_spacegroup("Fm-3m", Lattice.cubic(3.924), ["Pt"], [[0, 0, 0]]),
        "Fe": Structure.from_spacegroup("Im-3m", Lattice.cubic(2.866), ["Fe"], [[0, 0, 0]]),
        "NaCl": Structure.from_spacegroup(
            "Fm-3m", Lattice.cubic(5.640), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
        ),
        "Cu3Pt": Structure(
            Lattice.cubic(3.75),
            ["Pt", "Cu", "Cu", "Cu"],
            [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
        ),
    }
    expected = []
    for name, structure in structures.items():
        path = STRUCT_DIR / f"{name}.cif"
        path.write_text(str(CifWriter(structure)), encoding="utf-8")
        expected.append(
            {
                "name": name,
                "path": f"structures/{name}.cif",
                "formula": structure.composition.reduced_formula,
                "density": round(float(structure.density), 4),
                "n_sites": len(structure),
            }
        )
    return expected


CORPUS = [
    (
        "d_band_center",
        "d 带中心与吸附",
        "d 带中心是过渡金属表面 d 态电子结构的一阶矩，通常相对于费米能级计算。"
        "Hammer–Nørskov 模型认为吸附质与表面 d 带的耦合强弱与 d 带中心相对费米能级的位置有关。"
        "d 带中心越高，反键态被推到费米能级以上的比例越大，吸附往往越强。",
    ),
    (
        "her_volcano",
        "HER 火山关系",
        "析氢反应 HER 的活性常用氢吸附自由能 ΔG_H* 描述。ΔG_H* 接近 0 时，"
        "氢中间体既不过强也不过弱地吸附，交换电流密度趋向火山曲线顶部。"
        "HER 活性还会受到动力学、pH、传质、催化剂稳定性和活性位点数量的影响。",
    ),
    (
        "adsorption_energy",
        "氢吸附能的定义",
        "在电催化表面模型中，H* 吸附能通常以相对参考态的能量差计算，单位为 eV。"
        "本项目的 (111) 和 (100) 晶面数据把 *H 吸附能作为 HER 活性的代理指标。"
        "能量越低表示 H 与表面结合越强，但过强会阻碍后续脱附过程。",
    ),
    (
        "materials_project",
        "Materials Project 与 OC20",
        "Materials Project 用 mp-id 唯一标识材料结构，提供化学式、晶体结构、空间群、"
        "形成能、带隙等计算数据。Open Catalyst Project OC20 是面向催化吸附的公开数据集，"
        "本项目使用 Materials Project / OC20 的吸附能子集来构建数据集。",
    ),
    (
        "pymatgen_structure",
        "pymatgen 结构处理",
        "pymatgen 可以用 Structure.from_file 读取 CIF，使用 composition.reduced_formula 获取约化化学式，"
        "用 structure.density 计算密度，用 lattice.a/b/c/alpha/beta/gamma 获取晶格参数，"
        "并用 SpacegroupAnalyzer 判断空间群。",
    ),
    (
        "ase_workflow",
        "ASE 工作流",
        "ASE 的 Atoms 对象可以读写 CIF 和 XYZ 结构，并连接各类 calculator。"
        "构建 slab 时通常先优化体相晶格，再切表面、设置真空层，然后用 BFGS 或 LBFGS 做结构弛豫。"
        "计算吸附能时需要统一能量参考态并记录收敛判据。",
    ),
    (
        "fairchem_uma",
        "FAIRChem UMA 势能模型",
        "FAIRChem 的 UMA 是面向 Open Catalyst 的机器学习势能模型，输入原子结构并输出能量与力。"
        "UMA 可以配合 ASE calculator 做吸附位点枚举、结构弛豫和高通量能量计算，"
        "适合在 DFT 之外做快速候选筛选。",
    ),
    (
        "comsol_multiphysics",
        "COMSOL 多物理场建模",
        "COMSOL 可以把电流分布、稀物质传递和表面反应耦合在同一个瞬态模型中。"
        "建模时要检查几何简化、网格收敛性、边界条件、求解器设置和材料参数单位。"
        "拉丁超立方采样常用于参数化生成训练数据；实验域和仿真域的分布差异需要单独校准。",
    ),
    (
        "si_secm",
        "SI-SECM 电化学波形项目",
        "本项目使用 COMSOL 瞬态模型生成 2,075 条带标签电化学波形，统一为 501 点，"
        "按 1,453/311/311 划分训练/验证/测试。模型是振幅/形状双通道 1D-CNN，"
        "并对比线性回归与 RBF-SVR；24 条实验波形用 AdaBN 与四折 Huber 校准。",
    ),
    (
        "matagent_architecture",
        "MatAgent 架构",
        "MatAgent 把材料研究问题建模成工具编排任务：Planner 拆分目标，Tool Retriever 选择结构解析、"
        "数据查询、性质预测、候选排序或文档检索工具，Executor 执行，Validator 检查单位、边界和结果一致性，"
        "Reporter 汇总候选与实验建议。",
    ),
    (
        "rag_evaluation",
        "RAG Recall@5",
        "本项目的 RAG 用 ChromaDB 保存文档向量，使用 TF-IDF 向量在离线环境下检索。"
        "Recall@5 是测试集中期望文档出现在返回前 5 条结果中的比例。"
        "这是一种检索指标，不等同于生成答案的准确性。",
    ),
    (
        "agent_evaluation",
        "Agent 工具评测",
        "MatAgent 的评测集把任务分为结构解析、数据查询、性质预测、候选排序、文档检索和统计汇总。"
        "工具调用成功率衡量 Agent 是否选对工具并成功执行；结果正确率衡量答案是否满足容差；"
        "Top-5 指标衡量排序结果与真实标签的重合度；任务完成率衡量是否返回有效结果。",
    ),
    (
        "high_entropy_screening",
        "高熵合金筛选项目",
        "该项目的合金数据包含 3,559 条材料索引和 373 条 *H 吸附能记录，"
        "使用 d 带中心、d 带宽度和晶面间距构造特征，并用 Ridge/Leave-One-Out 等方法做小样本回归。"
        "当前 MatAgent 的 111/100 晶面数据来自这份本地数据集。",
    ),
    (
        "splits_leakage",
        "训练集与测试集",
        "材料机器学习要避免同一材料的不同构型、不同晶面或同一来源的重复记录同时进入训练和测试。"
        "本项目按 mp-id 做确定性 80/20 划分，评估时只使用测试集 mp-id 的已知标签。"
        "预测工具只在训练集上拟合，测试集标签只用于评分。",
    ),
    (
        "uncertainty",
        "模型不确定性与校准",
        "小样本材料回归需要报告误差分布、残差和适用范围。"
        "Gaussian Process 可以通过核函数给出预测方差；Ridge 没有天然的不确定性估计，"
        "通常需要交叉验证、残差分析或 bootstrap 来给出置信区间。",
    ),
    (
        "data_workflow",
        "材料数据管线",
        "本项目的数据管线把原始 CSV 转成统一字段：mp_id、d_band_width、d_band_center、d_spacing、energy。"
        "读取数据后会去重、删除缺失值、检查能量单位（eV）和晶面间距单位（Å）。"
        "所有随机操作都有固定 seed，方便复现。",
    ),
    (
        "tool_schema",
        "Tool Schema 与校验",
        "MatAgent 的每个工具都有输入字段和返回结构。Planner 输出工具名与参数，"
        "Executor 调用工具，Validator 检查返回是否包含必需字段、能量是否在合理范围、排序长度是否正确。"
        "参数错误或工具超时可重试或转为人工审核。",
    ),
    (
        "ranking_evaluation",
        "Top-5 候选排序",
        "候选排序任务给定一组 mp-id 和一个晶面，要求按预测吸附能从低到高返回 Top-5。"
        "本项目的 Top-5 指标是预测 Top-5 与真实 Top-5 的集合重合比例（对 5 取平均），"
        "同时记录每个任务的候选数量，避免把 Top-5 解释成 Top-1 命中。",
    ),
    (
        "chd_project",
        "CHD 电化学界面项目",
        "SI-SECM 项目来源于电化学界面瞬态波形研究，核心是表面位点密度的定量分析。"
        "实验数据只有 24 条，模型需要从大量仿真波形迁移，并用 AdaBN 和四折 Huber 做域适配。",
    ),
]


RAG_QUERIES = [
    ("如何计算 d 带中心，它和吸附强弱有什么关系？", "d_band_center"),
    ("为什么 HER 活性通常用 ΔG_H* 接近 0 来描述？", "her_volcano"),
    ("H 吸附能的单位和符号约定是什么？", "adsorption_energy"),
    ("Materials Project 的 mp-id 有什么用途？", "materials_project"),
    ("pymatgen 如何读取 CIF、计算密度和获取空间群？", "pymatgen_structure"),
    ("ASE 中构建 slab 的常见流程是什么？", "ase_workflow"),
    ("FAIRChem UMA 在 OC20 上训练后能做什么？", "fairchem_uma"),
    ("COMSOL 如何耦合电流分布、稀物质传递和表面反应？", "comsol_multiphysics"),
    ("SI-SECM 项目中的 2,075 条波形如何划分数据？", "si_secm"),
    ("MatAgent 的 Planner、Executor、Validator 分别负责什么？", "matagent_architecture"),
    ("RAG 的 Recall@5 如何定义？", "rag_evaluation"),
    ("工具调用成功率和结果正确率分别衡量什么？", "agent_evaluation"),
    ("高熵合金项目里 373 条标签是什么？", "high_entropy_screening"),
    ("为什么要按 mp-id 划分训练集和测试集？", "splits_leakage"),
    ("小样本回归如何给出预测不确定性？", "uncertainty"),
    ("材料数据的字段和单位如何统一？", "data_workflow"),
    ("Tool Schema 和 Validator 的作用是什么？", "tool_schema"),
    ("Top-5 候选排序指标如何计算？", "ranking_evaluation"),
    ("项目里的 24 条实验波形为什么需要 1D-CNN？", "si_secm"),
    ("ChromaDB 在 RAG 中如何保存文档向量？", "rag_evaluation"),
]


def build_corpus() -> None:
    docs = [{"id": i, "title": t, "text": x} for i, t, x in CORPUS]
    with (CORPUS_DIR / "rag_docs.jsonl").open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")


def build_tasks(structures: list[dict]) -> None:
    tasks: list[dict] = []
    f111 = pd.read_csv(DATA / "features_111_clean.csv")
    f100 = pd.read_csv(DATA / "features_100_clean.csv")
    s111 = json.loads((DATA / "splits_111.json").read_text(encoding="utf-8"))
    s100 = json.loads((DATA / "splits_100.json").read_text(encoding="utf-8"))

    for i, item in enumerate(structures, 1):
        tasks.append(
            {
                "id": f"structure_{i:03d}",
                "category": "structure",
                "query": f"读取 {item['path']}，返回化学式、密度和原子数。",
                "expected": {
                    "tool": "structure_info",
                    "formula": item["formula"],
                    "density": item["density"],
                    "n_sites": item["n_sites"],
                },
            }
        )

    ads = {p: pd.read_csv(DATA / f"adsorption_{p}_clean.csv") for p in ("111", "100")}
    for plane in ("111", "100"):
        chosen = ads[plane].sample(n=15, random_state=SEED if plane == "111" else SEED + 1)
        for _, row in chosen.iterrows():
            tasks.append(
                {
                    "id": f"lookup_{plane}_{len(tasks):03d}",
                    "category": "lookup",
                    "query": f"请查询 {row.mp_id} 在 ({plane}) 晶面的 H 吸附能。",
                    "expected": {"tool": "lookup_adsorption", "energy": float(row.energy)},
                }
            )

    feature_map = {p: df.set_index("mp_id")["energy"].to_dict() for p, df in (("111", f111), ("100", f100))}
    for plane, mp_id in [
        *[("111", x) for x in s111["test"]],
        *[("100", x) for x in rng.sample(s100["test"], 20)],
    ]:
        tasks.append(
            {
                "id": f"predict_{plane}_{len(tasks):03d}",
                "category": "prediction",
                "query": f"请预测 {mp_id} 在 ({plane}) 晶面的 H 吸附能。",
                "expected": {"tool": "predict_adsorption", "energy": float(feature_map[plane][mp_id])},
            }
        )

    for plane, test_ids in (("111", s111["test"]), ("100", s100["test"])):
        for k in range(6):
            cand = rng.sample(test_ids, 15)
            true = feature_map[plane]
            top5 = sorted(cand, key=lambda x: true[x])[:5]
            tasks.append(
                {
                    "id": f"ranking_{plane}_{k:02d}",
                    "category": "ranking",
                    "query": "在候选列表 ["
                    + ", ".join(cand)
                    + f"] 中，按 ({plane}) 晶面预测吸附能从低到高排序，返回 Top-5 的 mp-id。",
                    "expected": {"tool": "rank_candidates", "top5": top5},
                    "meta": {"candidates": cand, "plane": plane},
                }
            )

    for q, doc in RAG_QUERIES:
        tasks.append(
            {
                "id": f"rag_{len(tasks):03d}",
                "category": "rag",
                "query": q,
                "expected": {"tool": "rag_search", "doc": doc},
            }
        )

    for plane in ("111", "100"):
        values = ads[plane]["energy"].to_numpy()
        for metric, expected_value in {
            "count": len(values),
            "mean": round(float(values.mean()), 4),
            "max": round(float(values.max()), 4),
        }.items():
            label = {"count": "样本数", "mean": "平均吸附能", "max": "最大吸附能"}[metric]
            tasks.append(
                {
                    "id": f"summary_{plane}_{metric}",
                    "category": "summary",
                    "query": f"请统计 ({plane}) 晶面吸附能数据的{label}。",
                    "expected": {"tool": "summary_stats", "metric": metric, "value": expected_value},
                }
            )

    assert len(tasks) == 120, len(tasks)
    (DATA / "tasks.json").write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    clean_features()
    structures = build_structures()
    build_corpus()
    build_tasks(structures)
    print("assets built")


if __name__ == "__main__":
    main()
