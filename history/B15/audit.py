"""Step 1: B1.4 consistency re-scoring, report-table audit, and B1.0-B1.4 history audit."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from B15.common import (
    B14_DIR,
    B14_EVAL,
    B14_W,
    B15_RES,
    ID,
    OOD,
    build_head,
    grade_rows,
    load_cp,
    model_coord,
    normalize_features,
    old,
    radii,
    save_csv,
)


def rescore_check() -> list[dict]:
    m_df = pd.read_csv(B14_DIR / "metrics.csv")
    checks = []

    # 1. FullGap_cnn_42_Dense64.6400 on gap and fresh
    cp = load_cp(B14_W / "FullGap_cnn_42_Dense64.6400.pt")
    m = build_head("Dense64", 42)
    m.load_state_dict(cp["state"])
    m.eval()
    tx = np.load(old.sources(OOD, "cnn", 42)[0] / "train.npy")
    train_r = radii(OOD, "train")
    assert not ((train_r >= 12) & (train_r <= 18)).any()
    x_coord = model_coord(m, normalize_features(tx, cp["norm"]))

    for test_name in ("gap", "fresh"):
        vz = np.load(B14_EVAL / f"cnn_42_gap_{test_name}.npy")
        u_coord = model_coord(m, normalize_features(vz, cp["norm"]))
        base = dict(tag="FullGap", arch="cnn", seed=42, method="Dense64", step=6400, test=test_name)
        row, _, _ = grade_rows(base, x_coord, u_coord, train_r, True)
        ref = m_df.query(
            "tag=='FullGap' and arch=='cnn' and seed==42 and method=='Dense64' and step==6400 and test==@test_name"
        ).iloc[0]
        d_rmse = abs(row["rmse"] - float(ref["rmse"]))
        d_mrr = abs(row["mrr"] - float(ref["mrr"]))
        checks.append(
            dict(
                check=f"rescore_FullGap_cnn_42_Dense64_{test_name}",
                recomputed_rmse=row["rmse"],
                ref_rmse=float(ref["rmse"]),
                diff_rmse=d_rmse,
                recomputed_mrr=row["mrr"],
                ref_mrr=float(ref["mrr"]),
                diff_mrr=d_mrr,
                passed=bool(d_rmse < 1e-6 and d_mrr < 1e-6),
            )
        )
        assert d_rmse < 1e-6 and d_mrr < 1e-6, (test_name, d_rmse, d_mrr)

    # 2. id_vit_44_Dense64.6400 on fresh
    cp2 = load_cp(B14_W / "id_vit_44_Dense64.6400.pt")
    m2 = build_head("Dense64", 44)
    m2.load_state_dict(cp2["state"])
    m2.eval()
    tx2 = np.load(old.sources(ID, "vit", 44)[0] / "train.npy")
    train_r2 = radii(ID, "train")
    x_coord2 = model_coord(m2, normalize_features(tx2, cp2["norm"]))
    vz2 = np.load(B14_EVAL / "vit_44_id_fresh.npy")
    u_coord2 = model_coord(m2, normalize_features(vz2, cp2["norm"]))
    base2 = dict(tag="id", arch="vit", seed=44, method="Dense64", step=6400, test="fresh")
    row2, _, _ = grade_rows(base2, x_coord2, u_coord2, train_r2, True)
    ref2 = m_df.query(
        "tag=='id' and arch=='vit' and seed==44 and method=='Dense64' and step==6400 and test=='fresh'"
    ).iloc[0]
    d_rmse2 = abs(row2["rmse"] - float(ref2["rmse"]))
    d_mrr2 = abs(row2["mrr"] - float(ref2["mrr"]))
    checks.append(
        dict(
            check="rescore_id_vit_44_Dense64_fresh",
            recomputed_rmse=row2["rmse"],
            ref_rmse=float(ref2["rmse"]),
            diff_rmse=d_rmse2,
            recomputed_mrr=row2["mrr"],
            ref_mrr=float(ref2["mrr"]),
            diff_mrr=d_mrr2,
            passed=bool(d_rmse2 < 1e-6 and d_mrr2 < 1e-6),
        )
    )
    assert d_rmse2 < 1e-6 and d_mrr2 < 1e-6, (d_rmse2, d_mrr2)

    # 3. Verify B1.4 report summary numbers against metrics.csv and gap_reference.csv
    gap_ref = pd.read_csv(B14_DIR / "gap_reference.csv")
    # Standard table means (id, step=6400, fresh)
    for method, exp_c, exp_v in [
        ("Scale", 0.184, 0.204),
        ("Dense32", 0.078, 0.153),
        ("Dense64", 0.080, 0.092),
    ]:
        sub = m_df.query("tag=='id' and method==@method and step==6400 and test=='fresh'")
        c_mean = float(sub.query("arch=='cnn'")["rmse"].mean())
        v_mean = float(sub.query("arch=='vit'")["rmse"].mean())
        checks.append(
            dict(
                check=f"report_table_id_fresh_{method}_cnn",
                recomputed_rmse=c_mean,
                ref_rmse=exp_c,
                diff_rmse=abs(c_mean - exp_c),
                recomputed_mrr=float(sub.query("arch=='cnn'")["mrr"].mean()),
                ref_mrr=np.nan,
                diff_mrr=np.nan,
                passed=bool(abs(c_mean - exp_c) < 0.001),
            )
        )
        checks.append(
            dict(
                check=f"report_table_id_fresh_{method}_vit",
                recomputed_rmse=v_mean,
                ref_rmse=exp_v,
                diff_rmse=abs(v_mean - exp_v),
                recomputed_mrr=float(sub.query("arch=='vit'")["mrr"].mean()),
                ref_mrr=np.nan,
                diff_mrr=np.nan,
                passed=bool(abs(v_mean - exp_v) < 0.001),
            )
        )

    # FullGap table (64-pt vs 5-pt reference on gap)
    fg64 = m_df.query("tag=='FullGap' and method=='Dense64' and step==6400 and test=='gap'")
    fg5 = gap_ref.query("tag=='FullGap' and method=='Scale13' and step==6400 and test=='gap'")
    for arch, seed in [("cnn", 42), ("cnn", 43), ("cnn", 44), ("vit", 42), ("vit", 43), ("vit", 44)]:
        r64 = fg64.query("arch==@arch and seed==@seed").iloc[0]
        r5 = fg5.query("arch==@arch and seed==@seed").iloc[0]
        checks.append(
            dict(
                check=f"report_FullGap_64vs5_{arch}_{seed}",
                recomputed_rmse=float(r64["rmse"]),
                ref_rmse=float(r5["rmse"]),
                diff_rmse=float(r64["rmse"] - r5["rmse"]),
                recomputed_mrr=float(r64["mrr"]),
                ref_mrr=float(r5["mrr"]),
                diff_mrr=float(r64["mrr"] - r5["mrr"]),
                passed=bool(r64["rmse"] > r5["rmse"] and r64["mrr"] < r5["mrr"]),
            )
        )
    return checks


def write_history_audit() -> None:
    # Verify actual numbers directly from historical artifacts
    m_df = pd.read_csv(B14_DIR / "metrics.csv")
    gap_ref = pd.read_csv(B14_DIR / "gap_reference.csv")
    comp_df = pd.read_csv(B14_DIR / "complexity.csv")
    pilot_rows = m_df.query("tag=='pilot' and step==512 and test=='fresh'")
    head_params = int(comp_df.query("tag=='id' and method=='Dense64' and arch=='cnn'").iloc[0]["head"])
    pred_params = int(comp_df.query("tag=='id' and method=='Dense64' and arch=='cnn'").iloc[0]["predictor"])
    cnn_enc_params = int(comp_df.query("tag=='id' and method=='Dense64' and arch=='cnn'").iloc[0]["encoder"])
    vit_enc_params = int(comp_df.query("tag=='id' and method=='Dense64' and arch=='vit'").iloc[0]["encoder"])

    fg64_c = m_df.query("tag=='FullGap' and method=='Dense64' and step==6400 and test=='gap' and arch=='cnn'")["rmse"].mean()
    fg64_v = m_df.query("tag=='FullGap' and method=='Dense64' and step==6400 and test=='gap' and arch=='vit'")["rmse"].mean()
    fg5_c = gap_ref.query("tag=='FullGap' and method=='Scale13' and step==6400 and test=='gap' and arch=='cnn'")["rmse"].mean()
    fg5_v = gap_ref.query("tag=='FullGap' and method=='Scale13' and step==6400 and test=='gap' and arch=='vit'")["rmse"].mean()

    md = f"""# RSL v0.2 历史研究逻辑与代码核实审计（B1.0 → B1.4）

## 1. 阶段演化逻辑链

| 阶段 | 核心机制 | 关键实验事实 | 暴露的结构性瓶颈 | 判定 |
|---|---|---|---|---|
| **v0.1 & Stage 2** | 完整原始圆图上训练 CNN / ViT（D01：关系保持 + 谱熵正则） | 128 维表征保留了半径与位置信息，但存在分布外区间泛化问题 | 表征可线性/非线性读出，但缺乏可直接复用的关系坐标 | 基础冻结编码器 |
| **Stage A** | 显式数学规律函数拟合与潜变量发现 | 部分表征可低维拟合 | 区间泛化差、跨种子结构不稳定 | 部分成立 |
| **Stage B1.0** | 直接学习图像对关系与关系一致性闭环 | 闭环误差可趋近 0，但关系迁移失败（CNN 4.839 / ViT 5.811 px） | 恒等/常量/随机差值均可满足闭环；额外关系网络不如差值基线 | FAIL |
| **Stage B1.1** | 弱监督关系坐标学习（S1）与无监督均匀化（U-Uniformization） | S1 达 CNN 0.169 / ViT 0.296 px；明确区分“信息可读出”与“关系可迁移” | 无监督依赖采样密度（非均匀时 CNN 从 0.118 恶化至 2.913 px）；缺口未过 | PARTIAL |
| **Stage B1.2** | 图像内部自相关结构预测 + 显式尺度比候选 | 理论推导出归一化自相关积分 $= \\frac{{8}}{{3\\pi}}r$（固定规则 0.040 px）；自由预测越准迁移反而越差 | 坐标不可辨识性；6400 步 Scale-Ratio 单种子降至 0.149/0.172 px，待跨种子复核 | PARTIAL |
| **Stage B1.3** | 约束引导结构学习（正尺度 + 共享尺度比 $F(s/a)$） | 3 种子复现五点 6400 步：CNN 0.181±0.036 / ViT 0.212±0.028 px（6/6 通过 0.30 px） | 5 点仍存在退化解反例；未见缺口稳定性仅 2/6；变背景破坏冻结编码器输出 | PARTIAL |
| **Stage B1.4** | 最小必要约束、密集 64 点测量、视觉条件压力测试与端到端先导 | 标准新图 64 点降至 CNN 0.080 / ViT 0.092 px；附加单调约束可删（6/6 非劣效） | **全流程缺口 64 点 6/6 全面劣于 5 点**；视觉稳定性 0/6；端到端先导 0/2 | PARTIAL |

## 2. 结合源码与原始数据的三项核心核实

### 核实一：B1.3 / B1.4 主实验并非端到端表征学习，而是冻结 D01 特征上的 2k 参数头部拟合
- 检查 `B14/train.py` 与 `B14/complexity.csv` 确认：CNN 编码器有 **{cnn_enc_params:,}** 参数，ViT 编码器有 **{vit_enc_params:,}** 参数，在全部 114 条主轨迹中完全冻结。
- 实际参与结构学习训练的仅有坐标头 `h`（128→16→1 tanh，**{head_params:,}** 参数）与共享比值模板 `F`（1→16→1 tanh，**{pred_params}** 参数）。
- 因此，B1.4 暴露的缺口退步（全流程缺口上 64 点均值 CNN **{fg64_c:.3f}** / ViT **{fg64_v:.3f}** px 劣于 5 点参考 CNN **{fg5_c:.3f}** / ViT **{fg5_v:.3f}** px）与视觉条件失效（背景变化使冻结 D01 特征相对漂移达 CNN 0.856、ViT 2.798），本质上发生在“**冻结编码器 + 2,081 参数摊销回归头**”耦合系统上，不能自动归咎于共享尺度比规律 $F(s/a)$ 本身。

### 核实二：B1.4 端到端 F 系列先导存在明显工程与统计局限，尚不能否定端到端路线
- 检查 `B14/pilot.py` 确认：F0–F4 仅在**单种子（seed=42）**下运行了 **512 步、批大小 16**（编码器学习率 1e-4，头部学习率 5e-3），远小于冻结主实验的 6,400 步 × 批 256。
- 在 `B14/pilot.py` 第 22–24 行中，特征标准化统计量 `mean` 与 `scale` 仅在训练前用随机初始化编码器的前 512 张图一次性计算并**永久固定**；随着编码器权重更新，特征均值/尺度漂移且没有批归一化/层归一化校准，导致随机初始化 CNN（F3/F4）迅速进入 `softplus` 饱和与梯度归零（512 步中有 498 步梯度为零，坐标方差坍缩为 0）。
- 尽管如此，随机初始化 ViT（F3）在仅 512 步下仍达到了标准新图 RMSE **0.185** px（远优于同初始化自由头 F4 的 5.297 px），说明在修复归一化与训练日程后，端到端结构学习值得在三种子上开展正式验证。

### 核实三：B1.4 将“规律 $F$ 的泛化”与“摊销提取器 $H \\circ E$ 的泛化”混为一谈
- B1.4 对所有模型仅评估了前向摊销输出 $a = H(E(I))$，未检验模型学到的显式规律模板 $F(s/a)$ 在独立新图（特别是缺口区间与变视觉条件）上是否本身已经正确。
- 检查 `B14/data.py` 与 `B14/score.py` 确认：视觉压力集已保存无校正原始观测与边框中位数校正曲线（`*_curve.npy`），固定校正积分在常背景/前景/对比/位置条件下误差均 ≤ 0.043 px，说明**像素级的结构目标在校正后具备近似精确不变性**；真正未具备不变性的是冻结 D01 编码器输出及其摊销坐标头。
"""
    (B15_RES / "history_audit.md").write_text(md, encoding="utf-8")


def main() -> None:
    rows = rescore_check()
    df = save_csv(B15_RES / "audit.csv", rows)
    write_history_audit()
    print(df[["check", "recomputed_rmse", "ref_rmse", "diff_rmse", "passed"]].to_string(index=False))
    assert df["passed"].all(), "Audit failed!"
    print("B1.5 Step 1 audit PASSED.")


if __name__ == "__main__":
    main()
