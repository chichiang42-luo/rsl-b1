# RSL v0.2 Stage B1.8 — 预注册正式实验协议（Pre-Registered Protocol）

- **版本与状态**：`RSL-v0.2-Stage-B1.8-Formal-v1.0`（在所有正式训练权重 `B18/weights/*.pt` 生成前正式封存，校验摘要记录于 `B18/registered.json`）。
- **只读边界**：历史目录 `B14/`、`B15/`、`B16/`、`B17/`、`outputs/`、`scripts/`、`data/` 全程保持 100% 只读，任何 B1.8 脚本严禁修改上述目录。
- **隔离开发原则**：先导实验（Pilot A / Pilot B2 / Pilot C v3）仅使用历史种子 `42, 43` 与独立开发验证集 `pilot_val_gap`、`pilot_val_vis`；所有正式测试集从未参与方法选择、超参调节、门控阈值选定或架构决策。

---

## 1. 先导实验总结与正式锁定参数（严格于封存前确定）

1. **Pilot A（`B18/results/pilot_head_causal.csv`，冻结 B1.7 编码器，开发集 `pilot_val_gap` / `pilot_val_vis`）**：
   - 将 B1.7 历史两层 `tanh` 预测头 `H0_HistTanh` 替换为单层仿射读出 `H1_RawAffine` / `H2_LogAffine`（严格 0 真实标签，仅用学得 $F_\phi$ 的 `GN-log-5` 伪目标）后，开发缺口迁移误差下降 `74%–95%`（ViT Quotient `1.133 -> 0.163 px`，Standard `RSL-Unified` CNN `1.400 -> 0.258 px` / ViT `0.680 -> 0.177 px`），局部鼓包曲率下降 `3×–15×`。
2. **Pilot B2（`B18/results/pilot_minimal_mech.csv` & `pilot_compute_calibration.json`，从零训练 250 步，0 真实标签）**：
   - `H1_RawAffine` 与零额外预测头 `H5_NativeLogCoord`（`a = exp(0.5*z_0 + log 12)`，0 额外头参数）均在 250 步内将开发缺口 RMSE 压至 `0.06–0.21 px`（对比 `H0_HistTanh` 的 `2.61–4.62 px`），且 `H5_NativeLogCoord` 在加法与乘法比值迁移上**同时**达到 `0.11–0.17 px`（揭示 `H1` 因仿射截距导致的乘法比值失配）。
   - **独立架构计算预算校准（纠正 B1.7 Erratum E7）**：
     - CNN：`Quot_H1_DirectStruct` = `41.02 ms/step`，`Quot_H1_SC_Answer` = `63.22 ms/step`，实测步耗比 = `1.541×`。
     - ViT：`Quot_H1_DirectStruct` = `160.38 ms/step`，`Quot_H1_SC_Answer` = `169.22 ms/step`，实测步耗比 = `1.055×`（含 3-loss 探测约 `1.15×`）。
   - **正式锁定步数预算**：
     - 主训练步数：`main_steps = 320`（较 Pilot B2 提升 28%）；
     - 视觉复合泛化步数（`vis_unified`）：`vis_steps = 420`；
     - **架构独立校准的 Compute-Matched 步数**：**CNN `cnn_cm_steps = 495`（`1.547×`）**，**ViT `vit_cm_steps = 370`（`1.156×`）**；
     - 多维结构（L2/L3/L4/L5）步数：`md_steps = 450`；
     - 结构竞争选择（Direction E）：Round 1 = `300` 步，Top-3 淘汰后 Round 2 = `+300` 步（总 `600` 步）。
   - **正式锁定原生线性读出头**：`best_head = H1_RawAffine`（同时在 A3/C/F2/Dir B 中与零额外头 `H5_NativeLogCoord`、`H2_LogAffine` 和历史头 `H0_HistTanh` 完整对照）。
3. **Pilot C v3（`B18/results/pilot_coevo.csv`，渐进式全局×逐样本软门控交接验证）**：
   - 锁定统一无标签门控参数：`TAU_VAL = 0.0012`，`TEMP = 0.0003`，`MAX_SPLIT = 0.06`，`MIN_CURV = 1e-3`，`burn_in = total_steps // 4`；
   - 采用全局分布一致性门控 $\gamma_{\text{global}} = \sigma((\tau - \bar{E}_{\text{val}})/T)$ 与逐样本有效反演门控之积 $\gamma = \gamma_{\text{global}} \cdot \gamma_{\text{sample}}$ 及凸交接损失 $(1 - \bar{\gamma}) \mathcal{L}_{\text{struct,base}} + \bar{\gamma}(\mathcal{L}_{F,\text{SC}} + \mathcal{L}_{E,\text{SC}})$。
   - 在隔离开发集上，完全随机初态 `Random0` 与 `VeryWeak35` 成功解锁（`gamma_late = 0.69–0.83`，`dev_gap = 0.04–0.13 px`），而低残差错配规律 `WrongAdditive` 被稳定阻断（`gamma_late = 0.022–0.029`），`WrongRandom` 被 100% 阻断（`gamma_late = 0.000`）。

---

## 2. 随机种子与数据隔离规范

1. **种子划分**：
   - **Direction A1–A2（冻结 B1.7 编码器因果换头）**：使用 B1.7 全部 5 个独立历史种子 `42, 43, 44, 45, 46`（CNN 与 ViT 全覆盖）。
   - **Directions A3–A4、B、C、D、E、F（从零训练正式确认）**：核心确认组全部使用 **5 个从未参与先导筛选的全新独立种子 `101, 102, 103, 104, 105`**（CNN 与 ViT 双架构）；次级诊断/敏感性/负对照臂明确预注册为前 3 个全新种子 `101, 102, 103`。**严禁依据显著性结果临时追加种子。**
2. **数据与标签纪律**：
   - 原生半径训练支撑严格限定为 `[5, 12) ∪ (18, 24]`；新缺口验证机制 `newgap_8_12` 严格排除 `[8, 12)` 并在全新哈希隔离测试集 `B18/data/b18_newgap_test.npy`（384 图，0 碰撞）上评测。
   - 物理单位仿射校准严格仅在训练集独立子集执行，并强制按 **Tier 1（完全免标签原生关系指标：MRR、Spearman、尺度无关比值误差、非法预测率）** 与 **Tier 2（训练校准物理尺度指标：单图 RMSE、加法四端迁移 RMSE、乘法比值四端迁移 RMSE、多步组合 L=16 RMSE、局部鼓包曲率）** 分层报告。
   - 禁止将加法迁移与乘法比值迁移混用（Constraint #14）。
   - 所有使用真实标签的角色（A 直接监督、B 尺度锚点、C 规律验证、D 结构选择、E 纠错门控）均独立记录真实标签数量并计入总监督预算。

---

## 3. 正式科学假设 H1–H9 与预注册自动化判定规则

所有假设判定在 `B18/analysis.py` 中由原始 CSV/JSON 自动执行，严禁人工硬编码或事后下调门槛。每项比较同时报告：数值改善、跨种子胜出比、配对检验 p 值（paired t & Wilcoxon）、种子间 95% t-CI 与两层层级 bootstrap 95% CI（绝不平均单种子 CI）。

### H1：B1.7 历史纠偏与独立复算
- **PASS 条件**：完成 B1.7 全部统计项重算（`B18/audit/recomputed_statistics.csv`）、9 维计算预算审计（`compute_budget_audit.csv`）、6 条数学定理纠偏与数值反例验证（`math_corrections.md`）、10 条勘误表（`B17_errata.md`），且历史 B14–B17 只读完整性校验 100% 通过。

### H2：预测头瓶颈因果验证（Direction A1–A2，最高优先级）
- **主指标**：冻结 B1.7 `RSL-Quotient`（及 `Std RSL-Unified`）编码器，严格 0 训练标签下，最佳最小读出头（`H1_RawAffine` 或 `H2_LogAffine`）对比历史非线性头 `H0_HistTanh` 在严格未见测试集 `gap_right`（及 Quotient `mixed`）上的纯前向四端加法迁移 RMSE。
- **PASS 条件（须同时满足）**：
  1. CNN 与 ViT 两大架构上，相对误差改善均 **≥ 20%**；
  2. CNN 与 ViT 两大架构在冻结 `RSL-Quotient` 编码器上的严格未见 `gap_right` 四端迁移 RMSE 均值均达到 **≤ 0.30 px** 门槛（无训练标签！）；
  3. 跨种子稳定性：CNN 与 ViT 上分别达到 **≥ 4/5 种子胜出** `H0_HistTanh`；
  4. 零坍缩（`collapse == False`）且非法预测率 **< 1%**。
- **PARTIAL 条件**：跨架构相对误差改善 ≥ 20% 且 ≥ 4/5 种子胜出，但至少一个架构未达到 `≤ 0.30 px` 绝对门槛。
- **FAIL 条件**：相对改善 < 20% 或跨种子不稳定（< 4/5 胜出）。

### H3：从零端到端原生数学结构学习（Direction A3–A4）
- **PASS 条件（须同时满足）**：
  1. 从零训练的原生线性读出（`H1_RawAffine`）与无额外预测头模型（`H5_NativeLogCoord`）在 CNN 与 ViT 上于 `gap_right` 均显著优于同架构 `H0_HistTanh`（相对改善 ≥ 20% 且 ≥ 4/5 种子胜出，均值 ≤ 0.30 px）；
  2. 在 `A4` Quotient 架构匹配对照中，原生数学结构训练（`Quot_DirectStruct_L1` 或 `Quot_SC_Answer_L2`）在 `gap_right` 上于 CNN 与 ViT 均以 **≥ 4/5 种子胜出** `Quot_AutoEnc_InfoOnly`（排除纯信息保持/商空间架构假象），并在 `newgap_8_12` 新缺口上保持 `≤ 0.35 px` 且无坍缩。
- **PARTIAL 条件**：显著优于 `H0_HistTanh` 与 `Quot_AutoEnc_InfoOnly`，但未在全部架构或 `H5` 零额外头下同时满足 `≤ 0.30 px`。
- **FAIL 条件**：未能稳定优于 `H0_HistTanh` 或 `Quot_AutoEnc_InfoOnly`。

### H4：最小真实监督与数学结构协同优势（Direction B）
- **PASS 条件（须同时满足）**：
  1. 在严格相同训练图像集（`BaseOnly`）与相同标签预算（1% = 100 与 5% = 500 真实标签）下，`RSL-Hybrid_BaseOnly`（及半监督 `RSL-Hybrid`）在严格未见 `gap_right` 上于 CNN 与 ViT 均优于同架构 `Supervised+Quotient` 与 `CM-Supervised+Quotient`（至少在 1% 与 5% 两个低标签预算中，双架构均达 **≥ 4/5 种子胜出** 且均值改善 ≥ 15%）；
  2. 少量真实标签（5%）与错误规律联合（`WrongLaw-WrongAdd+Sup` / `WrongLaw-Random+Sup`）较 0% 无标签错误规律组误差下降 **≥ 50%**，且 Role C 验证仅需 ≤ 50 真实标签即可稳定区分正确规律与错误规律。
- **PARTIAL 条件**：仅在部分标签预算（如 1%）或仅在含未见池半监督条件下优于同预算监督学习，或在 10%–100% 预算下普通监督追平/反超（如实报告交叉点）。
- **FAIL 条件**：在所有低标签预算（1%, 5%, 10%）下均不优于同架构计算匹配普通监督学习。

### H5：寻找更简单、统一的最小数学结构训练机制（Direction C）
- **PASS 条件（须同时满足）**：
  1. 仅含单一核心结构/内化目标的最小机制（`L1_DirectStruct_Native`、`L2_SC_Answer_Native` 或 `L5_NativeCoord_SharedLaw`）在损失项数量（1 项 vs B1.7 的 3+ 项）、辅助模块数（0 vs `lin_rel + corr_head`）与计算成本上严格更简；
  2. 在严格未见 `gap_right` 上，该最小机制于 CNN 与 ViT 均以 **≥ 4/5 种子胜出** `B17_RSL_Unified_3Loss_H0` 且均值更优（非单一最佳种子挑选）；
  3. C1 路径无关等价坐标（`Area r^2`、`Inverse 1/r`、`Log q`）在可逆变换后均非退化（Spearman > 0.98，`gap_right` ≤ 0.35 px）。
- **PARTIAL 条件**：在复杂度和主要泛化指标上严格占优，但个别等价坐标或视觉条件存在次优退化。
- **FAIL 条件**：简化机制未能达到 B1.7 `RSL-Unified` 水平。

### H6：结构不变性与完整视觉信息共存（Direction C3 & F2）
- **PASS 条件（须同时满足）**：
  1. 在 `vis_unified` 套件上，原生 Quotient 模型（`Vis_Quot_Native_L1` 或 `Vis_Quot_Native_H5`）在未见视觉条件 `foreground`、`contrast`、`gradient`、`mixed` 上平均迁移误差较 `Vis_Std_Native` 下降 **≥ 50%** 且优于 `Vis_Quot_H0`（≥ 4/5 种子）；
  2. 完整表征 `z = [z_struct, z_app]` 在 `mixed_retention` 独立属性探针上保持完整视觉信息：`x, y, fg, bg` 四项非半径属性平均 $R^2 \ge 0.85$，且 `z_struct` 对 `fg/bg` 具备显著低敏感性，同时表征零坍缩（`z_rank > 5`）。
- **PARTIAL 条件**：不变性达标但部分非半径属性保留 $R^2 < 0.85$，或仅单个架构达标。
- **FAIL 条件**：不变性未显著改善，或为获得不变性严重丢失外观/位置信息（平均 $R^2 < 0.60$）。

### H7：渐进式双向协同演化（Direction D，严格 A–E 分类）
按任务书严格区分五类证据：
- **A**：数学规律自身较 `Init_r0` 改善；
- **B**：数学规律（独立反演 `law_ei_gap_rmse` 与留出奇数残差 `law_odd_holdout_resid`）在 **≥ 4/5 种子** 上严格优于计算匹配独立训练 `Indep-ComputeMatched`；
- **C**：视觉编码器（纯前向 `pf_gap_right_rmse` 与独立探针 `enc_probe_gap_right`）较 `Init_r0` 改善；
- **D**：视觉编码器在 **≥ 4/5 种子** 上严格优于 `Indep-ComputeMatched`；
- **E**：A–D 在同一 regime 上同时成立的真正双向协同演化。
- **PASS 条件（完整双向协同，须同时满足）**：
  1. **消除冷启动死锁**：在 `Random` 与 `VeryWeak35` 初态下，`Progressive-SoftGated` 后期门控 `gate_late > 0.40` 且显著优于硬门控 `Alt-HardGated`；
  2. **抑制错误规律回声室**：在 `WrongLaw-Random-ProgGated` 与 `WrongLaw-Additive64-ProgGated` 下，`gate_late < 0.10`（无标签阻断率 > 90%）；
  3. **双向超越独立训练（E 类）**：在至少一个预注册核心 regime（`VeryWeak35` / `Medium100` / `sparse_nonsat`）中，CNN 与 ViT 均同时满足 **A、B、C、D（即 E 类成立）**，且 D5 严格 2×2 因果干预矩阵中 `Improved_Enc -> Law` 稳定优于 `Weak_Init_Enc -> Law`（≥ 4/5 种子）。
- **PARTIAL 条件**：成功消除冷启动死锁且成功阻断错误规律回声室，视觉编码器达标（C/D 成立），但数学规律 `F_phi` 未能超越计算匹配独立训练（B 类不成立 -> 如实判定为单向促进/部分支持）。
- **FAIL 条件**：未能解除冷启动死锁、未能阻断错误规律，或视觉编码器未优于独立训练。

### H8：多维视觉关系迁移（Direction F3）
- **PASS 条件（须同时满足）**：
  1. **L2 极端长宽比轴对齐椭圆**：原生线性头 `Ell2_H2Lin_DirectStruct` / `Ell2_H1Lin_SC` / `Ell2_Quot_H2Lin` 在 CNN 与 ViT 均以 **≥ 4/5 种子胜出** `Ell2_H0_DirectStruct` 且相对 2D RMSE 改善 ≥ 20%；
  2. **L3 旋转椭圆未见角度 `[60°, 120°)` & L4 复合变化**：原生 SPD 线性头优于 `H0` 且在适用域内明确对比强解析基线 `ImageMoments_2nd`；
  3. **L5 旋转实心矩形未见角度 `[45°, 90°)`**：基于命题 7 的精确可分离结构 `Rect_Exact_RectSep_H2Lin` 在曲线残差与几何误差上显著优于错配椭圆模板 `Rect_Mismatch_SPD`（3/3 种子），并与精确解析基线 `RectMoments_Exact_3Cov` 诚实对照。
- **PARTIAL 条件**：在 L2 与 L5（或部分架构/维度）稳定优于历史基线，但在 L3/L4 强 OOD 角度或位置复合变化下存在明确适用域限制。
- **FAIL 条件**：原生最小机制在 L2 椭圆和 L5 矩形上均无优势。

### H9：数学结构竞争、淘汰与选择（Direction E，探索性假设，非 Stage B2 否决门槛）
- **PASS 条件**：在 4 个独立几何域（Circles、AxisEllipses、RotEllipses、Rectangles × 5 个全新种子 = 20 次独立锦标赛）中，无魔数准则 `CV_1SE` 或 `Norm_BIC` 的正确最小结构选择率达到 **≥ 75%（≥ 15/20）**，严格高于 B1.7 旧 `Old_B17_MDL` 与随机对照 `Random`，且在下游 OOD 泛化上优于固定 1D 结构对照。
- **PARTIAL 条件**：显著改善 B1.7 旧 MDL 偏置（例如准确率 50%–74%），或在特定域（如旋转椭圆/矩形）存在结构混淆。
- **FAIL 条件**：正确选择率 < 50% 或不优于固定/随机对照。

---

## 4. 进入 Stage B2 的正式决策闸门（Pre-Registered Decision Gate）

- **RECOMMEND_STAGE_B2**：核心假设 **H1、H2、H3、H5、H6** 全部 `PASS`，且 **H4、H7、H8** 至少 `PARTIAL`（无任何核心假设 `FAIL`），同时完成全部 15 个核心科学问题（Q1–Q15）的完整正反证据审查。
- **CONDITIONAL_B2_WITH_BOUNDARIES**：`H1`、`H2`、`H3`、`H5` 全部 `PASS`，其余核心假设存在明确界定的失败或适用域边界（如纯前向多维 OOD 或双向协同 B 类尚未完全突破）。
- **HOLD_STAGE_B1_FURTHER_WORK**：`H2` 或 `H3` 或 `H5` 为 `FAIL`，说明原生结构读出或最小机制假设被证伪。
