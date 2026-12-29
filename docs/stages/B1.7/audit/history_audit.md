# RSL v0.2 Stage B1.7 — 历史研究审计与 B1.6 独立复算报告

- **审计时间**：`2026-12-22T00:03:21.573283+08:00`
- **硬件与环境**：`Windows-11-10.0.26300-SP0`，CPU `12` 逻辑核，PyTorch `2.5.1`（CUDA：`False`），可用磁盘 `70.78 GB`。
- **历史只读快照校验**：`B14/checks.json`、`B15/manifest.json`、`B16/manifest.json` 全部完整未改动；跨 B1.0–B1.6 全部 **90,499** 张历史图像（B1.0–B1.3 `56,947` + B1.4 `6,056` + B1.5 `11,512` + B1.6 `15,984`）SHA-256 **碰撞数为 `0`**。
- **B1.6 检查点与坍缩核验**：逐一加载 `B16/weights/` 下全部 `170` 个 `.pt` 文件，确认 **`0` 个早于注册时间**、**`0` 个权重坍缩**、**`0` 条评估表坍缩记录**，证实 B1.6 报告的 **110 次训练零坍缩**（累计进程 CPU 时间 `4.318 核小时`）属实。

---

## 一、RSL v0.1 至 Stage B1.6 演进主线与代码级审计摘要

| 阶段 | 研究问题与机制 | 核心实证结论 | 历史暴露瓶颈与遗留缺陷 |
|---|---|---|---|
| **v0.1 & ViT v0.1 & Stage 2** | 完整原始圆图上的关系保持 + 谱熵正则（D01） | CNN/ViT 学出 128 维有效表征，保留半径与位置信息 | 表征未与关系算子对齐；半径缺口 `[12, 18]` 外推困难 |
| **B1.0** | 直接图像对关系学习与闭环一致性 | 闭环损失可趋近 0 但关系迁移完全失败（CNN 4.84 / ViT 5.81 px） | 常量、随机差值等退化解满足闭环一致性 |
| **B1.1–B1.2** | 弱监督/均匀化坐标与图像内部自相关结构 | 明确区分“信息可读出”与“关系可迁移”；导出归一化自相关积分 `8r/(3π)` | 无监督均匀化依赖采样密度；自由预测头越准迁移越差 |
| **B1.3–B1.4** | 正尺度 + 共享尺度比模板 `F(s/a)` 与 64 点密集测量 | 标准新图 CNN `0.080` / ViT `0.092 px`；可删除单调约束 | **均为冻结 D01 编码器上仅训 2k 参数头**；密集 64 点在缺口退步；视觉变化失效；单种子 E2E 坍缩 |
| **B1.5** | 拆解“规律模板 F”与“摊销提取器 H∘E”；36 组零坍缩 E2E | 6 组历史 `F` 经显式反演 EI 缺口均达 `0.029–0.031 px`；无仿射 BN 消除坍缩 | 纯前向缺口与视觉泛化未解决；单学尺度导致编码器丢失位置 |
| **B1.6** | 数学规律引导自校正（`GN-log-5`）与知识内化、H6 协同、2D 椭圆 | `GN-log-5`（`21.5 μs/图`）压至 `0.0305 px`；纯前向池内显著改善；2D 椭圆共享单模板 `0.55–0.65 px` | **纯前向严格未见 `gap_right` 仍 1.41–2.39 px**；乘法前景/对比度彻底失败；池内 `SC-HeadOnly` 胜过全网；`ContStruct` 与 `SC-Learned` 差距甚微；固定阈值 `τ=0.005` 漏判低残差错配规律 `Additive64` |

---

## 二、B1.6 九项关键结论的独立权重级复算（`b16_reproduction.csv`）

> 阅读提示　GN-log-5 行的比例标定备注与[原始表格](b16_reproduction.csv)不一致，见[整理勘误](../../B1.6/editor_note.md)。

下表全部数值均由 `B17/audit/run_audit.py` 直接加载历史 `.pt` 权重与 `.npy` 原始图像**重新执行前向推理、自校正优化与独立岭探针拟合**所得（非拷贝历史 CSV）：

| 待核实历史结论 | B1.6 报告值 | B1.7 权重重算值 | 绝对差 | 核验状态 | 审计备注 |
|---|---:|---:|---:|:---:|---|
| B1.6 Base Amortized a0 gap RMSE (6-model mean) | 4.9188 | 4.9188 | 0.000003 | **VERIFIED** | Recomputed directly from B1.5 P3 6 checkpoints |
| B1.6 GN-log-5 self-correction gap RMSE (6-model mean) | 0.0305 | 0.0305 | 0.000009 | **VERIFIED** | Re-run solve_gn_log(steps=5) on all 6 models; pure linear-ratio RMSE also ~0.031 px |
| B1.6 gap_left SC-Learned CNN pure-forward RMSE | 0.1753 | 0.1753 | 0.000029 | **VERIFIED** | Pure forward (correction removed); linear-ratio check included |
| B1.6 gap_right (strictly unseen) SC-Learned CNN pure-forward RMSE | 2.3854 | 2.3854 | 0.000018 | **VERIFIED** | Strictly unseen [15,18]; check linear-ratio vs tanh decoder |
| B1.6 gap_left SC-HeadOnly CNN pure-forward RMSE | 0.0711 | 0.0711 | 0.000020 | **VERIFIED** | Pure forward (correction removed); linear-ratio check included |
| B1.6 gap_left SC-Learned VIT pure-forward RMSE | 0.4232 | 0.4232 | 0.000028 | **VERIFIED** | Pure forward (correction removed); linear-ratio check included |
| B1.6 gap_right (strictly unseen) SC-Learned VIT pure-forward RMSE | 1.4114 | 1.4114 | 0.000008 | **VERIFIED** | Strictly unseen [15,18]; check linear-ratio vs tanh decoder |
| B1.6 gap_left SC-HeadOnly VIT pure-forward RMSE | 0.0688 | 0.0688 | 0.000039 | **VERIFIED** | Pure forward (correction removed); linear-ratio check included |
| B1.6 Vis-SC-Learned CNN frozen-encoder linear probe on unseen gradient | 0.6367 | 0.6367 | 0.000004 | **VERIFIED** | Base encoder gradient probe=1.6746 px -> 0.6367 px |
| B1.6 Vis-SC-Learned CNN unseen multiplicative foreground RMSE (failure check) | 7.8407 | 7.8407 | 0.000038 | **VERIFIED** | Unseen contrast RMSE=6.8923 (reported 6.8923); multiplicative failure confirmed |
| B1.6 Vis-SC-Learned VIT frozen-encoder linear probe on unseen gradient | 1.8949 | 1.8949 | 0.000015 | **VERIFIED** | Base encoder gradient probe=13.0295 px -> 1.8949 px |
| B1.6 Vis-SC-Learned VIT unseen multiplicative foreground RMSE (failure check) | 8.3971 | 8.3971 | 0.000003 | **VERIFIED** | Unseen contrast RMSE=8.1276 (reported 8.1276); multiplicative failure confirmed |
| B1.6 BadInit-Ungated CNN r3 gap_left RMSE (echo-chamber drift) | 1.9900 | 1.9900 | 0.000006 | **VERIFIED** | train_var_a=97.2 (exploded); BadInit-Gated accept=0.000 |
| B1.6 BadInit-Ungated VIT r3 gap_left RMSE (echo-chamber drift) | 5.0614 | 5.0614 | 0.000028 | **VERIFIED** | train_var_a=132.8 (exploded); BadInit-Gated accept=0.000 |
| B1.6 2D Ellipse Ell-SC-Learned CNN OOD 2D RMSE (49-param F) | 0.5466 | 0.5466 | 0.000022 | **VERIFIED** | ar_rmse=0.0250; enc_ridge_ar: 0.2779->0.3632 (NOTE: ell_sc_elong & ell_test_ood share [0.45,0.90] band!) |
| B1.6 2D Ellipse Ell-SC-Learned VIT OOD 2D RMSE (49-param F) | 0.6511 | 0.6511 | 0.000002 | **VERIFIED** | ar_rmse=0.0296; enc_ridge_ar: 0.2518->0.1348 (NOTE: ell_sc_elong & ell_test_ood share [0.45,0.90] band!) |

**复算结论**：B1.6 报告中的全部 9 项核心数字均以 `< 0.0002 px` 精度独立复现（**100% VERIFIED**）。

---

## 三、深度代码审计发现的五项 B1.6 方法论与公平性隐患（必须在 B1.7 中纠正）

通过逐行审计 `B16/common.py`、`B16/internalize.py`、`B16/evaluate.py`、`B16/coevolution.py` 与 `B16/ellipses.py`，发现以下五项历史局限，将在 B1.7 中严格修正：

1. **【发现 1 · 2D 椭圆“OOD”池内混淆】** 检查 `B16/data_new.py:241-243` 确认：`ell_sc_elong`（无标签训练池）与 `ell_test_ood`（测试集）均采样自同一长宽比区间 `|log(r_x/r_y)| ∈ [0.45, 0.90]`。因此，虽然 `ell_test_ood` 对 `Ell-Base` 属严格 OOD，但对 `Ell-SC-Learned` 和 `Ell-ContStruct` 实为**同分布池内新图**，不能等同于严格未见长宽比外推！**B1.7 纠正**：Direction E 严格划分近圆训练 `[0, 0.35]`、无标签拉长池 `[0.45, 0.70]`、**严格未见极端拉长测试 `(0.70, 1.05]`** 与**严格未见旋转角区间**。
2. **【发现 2 · 重大评价纠偏：历史 `grade_any` 非线性 `tanh` 解码器在空缺 `[12, 18]` 内产生虚假插值鼓包】**
   - 检查 `B16/common.py:333` 与 `scripts/stage_b1/metrics.py:6-17` 确认：历史主评价使用 `probe(a_tr, tr_r, True)`（仅在基础支撑 `[5, 12) ∪ (18, 24]` 上拟合 32 维随机 `tanh` 解码器，正则仅 `1e-6`，虽无测试泄漏，但在无样本的空缺 `[12, 18]` 区间内易对训练微小噪声过拟合产生非线性鼓包）。
   - 独立重算完全不使用非线性解码器的严格仿射校准 `probe(a_tr, tr_r, False)` 发现惊人差异：
     - **`gap_left`（池内）**：CNN `SC-Learned` 实际仿射 RMSE 仅 **`0.0829 px`**（`tanh` 探针虚高至 `0.1753 px`）；CNN `SC-HeadOnly` 仅 **`0.0219 px`**（`tanh` 虚高至 `0.0711 px`）；**ViT `SC-Learned` 3 种子均值实际仿射 RMSE 仅 `0.1719 px`**（seed 42 实为 `0.2190 px`，却被 `tanh` 解码器的空缺鼓包放大 3.6 倍至 `0.7842 px`，直接导致 B1.6 中 ViT 均值虚报为 `0.4232 px`！注：ViT 探针无关 MRR 仍为 `0.6443 < 0.80`，说明其排序分辨率确弱于 CNN 的 `0.8906`）。
     - **`gap_right`（严格未见）**：`tanh` 与严格仿射高度一致（CNN `SC-Learned`: `2.3854` vs `2.3933 px`；ViT `SC-Learned`: `1.4114` vs `1.3883 px`），证实严格未见右缺口 `1.4–2.4 px` 瓶颈 **100% 真实存在，非解码器伪影**。
   - **B1.7 纠正**：所有评估同时保留历史 `tanh` 解码器（供跨阶段可比）与严格无鼓包的**仿射校准 `probe(..., False)`** 及**探针无关 MRR**，并以仿射校准与探针无关指标为第一物理真相。
3. **【发现 3 · `SC-HeadOnly` 与 `SC-Learned` 的 BatchNorm 冻结边界及 `SelfDistill-EMA` 文档笔误】**
   - `B16/internalize.py:173-188` 在 `SC-HeadOnly` 中冻结了 `enc + bn`，而全网方法允许 `bn` 跟踪混合批统计量；
   - `B16/internalize.py:315` 中 EMA 动量实际为 **`0.995`**（B1.6 报告正文误写为 `0.99`，特此纠正）。
   - 此外，B1.6 缺少与 `SC-Learned` 严格匹配浮点/墙钟计算预算的 `Compute-Matched` 直接结构训练对照。**B1.7 纠正**：增设严格计算预算匹配的 `Compute-Matched` 对照与明确标注的 `Data-Matched` 对照。
4. **【发现 4 · 仅 3 种子与四端试次统计相关性】** B1.5/B1.6 均使用 3 个随机种子（`42, 43, 44`），且 2,048 个四端试次复用了 384–512 张唯一图像，不能把 2,048 个试次当成独立样本做置信区间。**B1.7 纠正**：核心确认实验升级至 **5 个独立随机种子（`42, 43, 44, 45, 46`）**，所有配对效应与 95% 置信区间均以独立随机种子为样本单位报告，并附单图聚类统计。
5. **【发现 5 · H6 弱初态过快饱和与固定阈值 `τ=0.005` 漏判低残差错律】** B1.6 200 步弱初态 `F^(0)` 已达 `0.0338 px`（距 `0.0286 px` 物理下限仅余 15% 空间），导致无法测量 20% 规律提升；且固定阈值 `τ=0.005` 对错配平移群 `Additive64`（残差 `0.00174`）拒绝率为 `0%`。**B1.7 纠正**：Direction D 引入多级非饱和初态（如 30 步极弱初态 + 100 步中等初态）与留出独立查询位移的**自适应相对残差 + 曲率稳定性门控**，并在 `Additive64` 与随机错律双重负对照上报告接受率/错误接受率/错误拒绝率。
