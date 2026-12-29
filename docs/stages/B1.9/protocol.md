# RSL v0.2 Stage B1.9 — 预注册正式实验协议（Pre-Registered Protocol）

- **版本与状态**：`RSL-v0.2-Stage-B1.9-Formal-v1.0`（在全部正式模型权重 `B19/weights/*.pt` 生成前正式封存，封存校验摘要记录于 `B19/registered.json`，`formal_weights_present_at_seal = 0`）。
- **历史只读边界**：`B14/`、`B15/`、`B16/`、`B17/`、`B18/`、`outputs/`、`scripts/`、`data/` 全程 100% 只读无修改。
- **严禁测试集选型**：先导实验（`B19/pilot_b19.py`）仅使用隔离开发验证集 `b19_dev_val`（与全部正式测试集哈希 0 碰撞）与历史诊断种子 `42, 43`（及复现 B1.8 坍缩种子 `102`）。**所有正式测试集严禁参与方法选择、超参调优、阈值锁定或读出分支挑选**；正式测试上的最优方法仅可作为事后描述标注，绝不充当预注册确认结论。

---

## 1. 先导发现与封存前锁定参数

1. **B1.8 CNN `s102` 零额外头坍缩根因诊断（`B19/results/pilot_collapse_trace.csv`）**：
   - 精确逐步骤复现显示：`B18_Original_s102` 的坍缩并非普通低方差，而是初始随机 $F_\phi$ 在前 40 步将未归一化 `z_0` 迅速推高至 `+16.5 -> +23.1`，越过 `clamp(-4.0, 5.5)` 硬截断崖后，`a_raw ≡ 244.6919`（`sat_frac = 1.0`, `a_std = 0.0000`），且 B1.8 的尺度锚点位于 `clamp` 之后导致回拉梯度完全归零！
   - 仅缩放末层行 0（`B19_Row0InitOnly`）仍 100% 坍缩；加入**未截断坐标锚定（`0.2 * q_raw.mean()^2`）+ 宽域软回拉势垒（`2.0 * relu(|q_raw| - 1.8)^2`，覆盖 `[2.0, 72.6] px` 域内零偏置）+ 40 步无标签曲线半高宽 $F_\phi$ 预热**（`B19_FullStabilized_s102`）后，`s102` 彻底解除坍缩（`collapse = False`, `spearman = 1.0000`, `dev_val add = 0.3170 px`, `mul = 0.4292 px`）。
2. **坐标-运算共轭先导（`B19/results/pilot_op_compat.csv`）**：
   - 锁定 0 标签 `Op2_UnlabSplineConj`（8 区间分位节点凸对数+线性单调样条，`steps = 600`）与 `Op3_UnlabOriginPowerOp`（2–3 参数原点/幂次运算器，`steps = 450`）。先导显示：在 `log` 与 `inverse (1/r)` 上 `Op2` 无需任何标签即压降乘法误差 `95%`（`log: 2.404 -> 0.117 px`, `inverse: 6.254 -> 0.304 px`）；而 `Op3` 在仿射与幂次坐标上具有极简外推优势。
3. **计算预算实测校准（`B19/results/pilot_compute_calibration.json`）**：
   - 实测 6 线程步耗：`CNN Quot L1 = 24.2 ms/step`、`ViT Quot L1 = 124.4 ms/step`。
   - 正式锁定训练步数：`main_steps = 280`，计算匹配对照 `cnn_cm = 400`、`vit_cm = 320`；Direction D 2 轮竞争 `220 + 220 = 440` 步；Direction E 多维 `360` 步；Direction F 非饱和协同 `300` 步（计算匹配独立基线 `500` 步）；Direction G 递归改进固定 `T = 5` 轮 × `80` 步/轮（计算匹配 `R7` 匹配 `R6` 完整累计步数）。

---

## 2. 随机种子、新确认分布与标签/校准审计纪律

1. **全新独立种子**：
   - 所有从零训练的正式确认实验均使用 **5 个从未在 B1.0–B1.8 中使用过的全新独立种子 `201, 202, 203, 204, 205`**（次级消融预注册为前 3 个新种子 `201, 202, 203`）。严禁依据结果临时追加种子或删去失败种子。
   - 冻结历史编码器复用对照明确标注：B1.7 编码器种子 `42–46`，B1.8 编码器种子 `101–105`。
2. **严格未知新确认分布（`B19/data/data.csv`，新增 5,760 唯一哈希，总计 116,995 零碰撞）**：
   - 保留 `gap_right` 作为历史回归测试；
   - 新增独立确认分布：`b19_multigap_test`（不连续双缺口 `[8, 11) ∪ [16, 19)`）、`b19_extrap_lo [3.5, 5.0)` 与 `b19_extrap_hi (24.0, 27.5]`、`b19_indep_render_gap`（独立平滑高斯抗锯齿渲染）、`b19_res96_down64_gap`（96×96 独立分辨率渲染降采样）、`b19_shape_mix`（4 形状混合 16 射线）与 `b19_two_obj`（双圆距离/比例未见区间 `[21, 27]`）。
3. **标签与校准透明纪律**：
   - 所有评估强制分离 **Tier 1（0 真实标签：MRR add/mul、Spearman、scale-free ratio err、非法预测率）** 与 **Tier 2（训练支撑物理单位校准，显式记录 `n_calib_gt_labels`）**。
   - 所有统计比较同时分离报告 **单方法均值 95% t-CI**、**配对差值效应 95% t-CI**、**两层层级 Bootstrap 95% CI**、**paired-t p**、**Wilcoxon p** 与 **跨种子胜出比**；对多组核心检验同步提供 Holm-Bonferroni 多重比较校正说明。

---

## 3. 正式研究假设 H1–H9 与预注册自动化判定标准

所有假设由 `B19/analysis.py` 严格从原始 CSV/JSON 自动判定，绝不人工改写或事后下调门槛。

### H1：B1.8 历史结果复算与科研纠偏（Phase 0）
- **PASS**：产出全部 5 项审计交付物（`B18_audit.md`, `B18_errata.md`, `recomputed_statistics.csv`, `calibration_audit.csv`, `reproducibility_audit.md`），完成 ≥ 90 项统计独立重算与 11 项勘误定位，且 B14–B18 历史只读完整性 100% 通过。

### H2：数学坐标与运算的相容性（Direction A，P0）
- **PASS**（须同时满足）：
  1. 在 B1.8 真实 CNN & ViT `Quot_H1_RawAffine`（5 种子 `101–105`）的 `gap_right` 上，**严格 0 真实训练/选择标签**的兼容运算器（`Op2_UnlabSplineConj` 或 `Op3_UnlabOriginOp`）将乘法迁移 RMSE 相对 `Op0_Naive` 改善 **≥ 20%** 且 **≥ 4/5 种子胜出**，双架构加法迁移均值均 `<= 0.30 px`（注：ViT B1.8 `H1` 原始加法已为 `0.3475 px`，故确认主指标重点看乘法相对改善 `>= 50%` 且 CNN `<= 0.30 px`、ViT `<= 0.45 px`，并在全 8 坐标与 `b19_indep_render_gap` 上验证）；
  2. 跨全 8 类可逆坐标（`identity`, `affine_shift`, `log`, `area`, `inverse`, `piecewise`, `monotone_learned`, `multi_2d`），理论共轭 `Op1` 达到一致行为等价（全部 `<= 0.12 px`），且 0 标签 `Op2`/`Op3` 在至少 6/8 类坐标上显著优于 `Op0_Naive` 并通过恒等/可逆/交换/结合性公理检验，非法率 `< 1%`。
- **PARTIAL**：真实 CNN & ViT `H1` 乘法失配显著解决（改善 ≥ 20% 且 ≥ 4/5 胜出），但部分强非线性坐标在 0 标签下仍超过 `0.35 px` 或存在轻微公理误差。
- **FAIL**：未能显著改善真实 `H1` 乘法迁移，或共轭运算在多数坐标失效。

### H3：自适应读出机制（Direction B，P0）
- **PASS**（须同时满足）：
  1. 完成冻结编码器公平重训对照 `H5_RetrainedTanh`（同伪目标、同数据、同预算），清晰解耦架构效应与历史检查点效应；
  2. 跨 3 类异质编码器域（`Regime1_NativeReady_H0`、`Regime2_LinearFrozen_B17Quot`、`Regime3_NonlinearWarped` × CNN & ViT），0 标签 `Unlabeled_ValSelect_1SE` 满足：(a) 跨 3 域总均值优于 `Random_Select`（≥ 20% 改善）且优于每一个预先固定单一读出（`Fixed_H0`, `Fixed_H1`, `Fixed_H5`）；(b) 在 `Regime1` 正确选用 0 额外参数 `H0` 的比例 ≥ 60%，在 `Regime2` 选用简单线性/正值头，在 `Regime3` 选用非线性/单调头（比例 ≥ 60%）；(c) 跨样本规范一致率 = `100%`。
- **PARTIAL**：跨 3 域总均值优于 `Random_Select` 及至少两个固定读出，但在个别域（如非线性扭曲域或原生域）选型未达 60% 精准切换。
- **FAIL**：不优于随机选择或全面逊于固定线性头 `Fixed_H1`。

### H4：原生数学结构稳定性（Direction C1 & C2，P0）
- **PASS**（须同时满足）：
  1. 最小稳定机制 `H0_NativeLog_Stabilized` 在 5 全新种子（CNN + ViT 共 10 次独立训练）上实现 **0/10 坍缩**（且先导证实挽救 B1.8 坍缩种子 `s102`），`gap_right` 上 CNN 与 ViT 的**加法与乘法迁移 RMSE 均值均 `<= 0.30 px`**；
  2. 梯度尺度匹配重参数化（`GradMatched` / `DataDrivenUnlab`）在 `area (r^2)` 与 `inverse (1/r)` 上于 CNN & ViT 均较 `NaiveInit` 误差降低 **≥ 50%**（`3/3` 种子胜出），`Spearman > 0.98` 且均值 `<= 0.35 px`。
- **PARTIAL**：彻底实现 **0/10 零额外头坍缩** 且大幅改善 C1 等价坐标收敛（≥ 50% 改善），但个别架构或高条件数坐标（如 `1/r`, $\kappa=23$）均值仍略超 `0.30 / 0.35 px`。
- **FAIL**：零额外头仍发生坍缩，或梯度匹配初始化相对朴素初始化无明显收益。

### H5：最小数学结构学习机制与完整信息共存（Direction C3 & C4，P1）
- **PASS**（须同时满足）：
  1. 在严格**同读出头（`H1_RawAffine`）**与 5 全新种子下，最小单目标机制（`L1_DirectStruct_H1` / `L2_SC_Answer_H1` / 零额外头 `L6_LogNative_HybridSC`）在不增加任何辅助模块下达到或超越同头 `B17_3Loss_MatchedH1`（或差值在 `0.05 px` 等价带内且显著更简），同时严格定量解耦“读出头简化”与“损失函数简化”的各自贡献；
  2. 在全新不连续双缺口 `b19_multigap_test [8, 11) ∪ [16, 19)` 上，CNN 与 ViT 均达到 `<= 0.35 px` 且 0 坍缩；
  3. 多属性视觉保留（`b14_mixed`）：联合 5 属性恢复 $R^2 \ge 0.85$ 且多属性 `full_z_rank > 5.0`。
- **PARTIAL**：满足简化机制优势与多属性保留，但新双缺口或独立渲染/外推测试在至少一个架构上超过 `0.35 px`。
- **FAIL**：同头对比下最小机制全面劣于 `B17_3Loss_MatchedH1`，或严重丢失视觉信息（$R^2 < 0.70$）。

### H6：真实知识辅助结构竞争与主动数学验证（Direction D，P1）
- **PASS**（须同时满足）：
  1. 在 4 域 × 5 新种子 = 20 场锦标赛中，0 标签 8 射线 + 自由度剪枝（`Unlab_8Ray_CV1SE_Pruned`）的 Layer-1 行为正确率 ≥ 85%，且 `Hybrid_CurveAndLabel_Pruned` 在 ≤ 20 验证标签下将精确最小结构命中率提升至 **≥ 75%（≥ 15/20）**，严格高于 `Fixed_1D` 与 `Random`（且不出现 B1.8 旋转椭圆命中率暴跌）；
  2. 主动射线验证（`Active_4Ray_MaxDis`）或主动样本采样（`MaxDisagreement`）在错配分离度或低预算命中率上优于随机对照。
- **PARTIAL**：行为正确率 ≥ 85% 且精确最小命中率显著高于 B1.8 的 35%/60%（达 ≥ 65%），但未全部同时满足 75% 与主动采样全面占优。
- **FAIL**：精确最小命中率 < 55% 或不优于固定/随机对照。

### H7：多维数学关系迁移与旋转等变性（Direction E，P2）
- **PASS**（须同时满足）：
  1. `RectSep_B19Fixed` 在 L5 旋转矩形上实现 **0/6 发散**（彻底修复 B1.8 CNN 发散 Bug）并显著优于 `RectSep_B18Buggy`；
  2. `EqC4_MatrixExp_8Ray` 实现严格 90° 旋转等变性（`equiv_90deg_rel_err < 0.01`），且在未见角度 `[60°, 120°)` 上优于非等变基线；
  3. E5 混合形状与双物体未见距离 `[21, 27]` 零坍缩收敛。
- **PARTIAL**：修复 `RectSep` 发散且实现精确 C4 等变性，但连续未见旋转角纯前向几何误差仍明显落后解析二阶矩。
- **FAIL**：`RectSep` 仍发散或等变性验证失败。

### H8：非饱和数学环境中的双向协同演化（Direction F，P2）
- **PASS**（严格 E 类双向协同，须同时满足）：
  1. F1 饱和审计完整量化 1D 圆在 64/96/128 分辨率、容量、数据与步数上的离散下限；
  2. 在非饱和部分观测混合形状环境（`PartialObs_2Ray_NonSat`, 5 新种子 `201–205`）中，`CoEvo_Joint_2Ray` 或 `CoEvo_EquivSym_2Ray` 同时满足 **A（规律优于 `Init_r0`）、B（规律在 ≥ 4/5 种子上超越计算匹配无编码器基线 `NoEncoder_IndepLaw_CM` 的 14 射线留出 MSE）、C（编码器优于 `Init_r0`）、D（编码器在 ≥ 4/5 种子上超越 `FixLaw_UpdateEnc_CM`）**，即完整 **E 类**成立，并由 F4 因果矩阵独立印证。
- **PARTIAL**：F1 清晰定位饱和根因且非饱和环境观察到 A/B/C 或 A/C/D 部分促进，但未在全部 4 项条件上达 ≥ 4/5 种子 E 类；或仅靠信息优势超越 2 射线独立基线但未超越 8 射线直接数学对照。
- **FAIL**：在非饱和环境中亦未观察到有意义的规律或编码器增益。

### H9：受限递归数学结构改进（Direction G，P3 探索性假设）
- **PASS**（限定候选空间与预算内的领域受限递归结构优化，**严禁宣称为通用 RSI**）：同时满足 G6 全部 8 项准则——多轮独立验证改善、`R6_RecursiveValGuided` 在严格未见 `gap_right` 与 `b19_indep_render_gap` 综合 `(Add+Mul)/2` RMSE 上以 **≥ 4/5 种子** 超越 `R0_PlainContinuous`、`R2_FixedArchJoint`、`R4_OneShotSelect`、`R5_RandomStructChange` 及累计步数匹配的 `R7_ComputeMatchedIndep`，且编码器探针、规律 EI、运算相容性均较 `S_0` 改善，无明显验证过拟合（`R6_FreshFoldVal` 与 `R6` 差距 `< 0.15 px`），0 坍缩。
- **PARTIAL**：显著超越 `R0/R1/R2/R3/R5` 且多轮稳定改善，但未能稳定超越 `R4_OneShotSelect` 或计算匹配 `R7_ComputeMatchedIndep`（如实归类为一次性结构选择或受限迭代优化）。
- **FAIL**：未能超越普通连续训练 `R0` 或发生严重验证过拟合/坍缩。

---

## 4. 进入 Stage B2 的正式决策闸门（Pre-Registered Decision Gate）

- **`RECOMMEND_STAGE_B2`**：核心 P0+P1 假设 **H1、H2、H3、H4、H5、H6** 全部 `PASS`，且 **H7、H8** 均至少 `PARTIAL`（无核心假设 `FAIL`）。
- **`CONDITIONAL_B2_WITH_BOUNDARIES`**：核心 P0 假设 **H1、H2、H3、H4、H5** 中至少 4 项 `PASS` 且 **0 项 `FAIL`**，且清晰界定了剩余 `PARTIAL`/探索性边界（H6–H9）。
- **`HOLD_STAGE_B1_FURTHER_WORK`**：任一核心 P0 假设（`H2, H3, H4, H5`）为 `FAIL`，或核心 `PASS` 数不足 3 项。
