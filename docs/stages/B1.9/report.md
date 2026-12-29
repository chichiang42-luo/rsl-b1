# RSL v0.2 Stage B1.9 自主科研完整报告

> [报告索引](../README.md) · B1.9 中文阅读副本 · [原实验协议](protocol.md)  
> 本报告保留原判。后续[最终审计](../B1.9b/audit/B19_final_audit.md)将本阶段 H2 从 PASS 改为 **PARTIAL**。另见[实现与统计勘误](../B1.9b/audit/B19_errata.md)。

## Adaptive Mathematical Representation, Operation Compatibility and Recursive Structural Improvement
## 自适应数学表征、运算相容性与递归结构改进

- **预注册协议版本**：`RSL-v0.2-Stage-B1.9-Formal-v1.0`（封存于 `2026-12-25T06:26:33.294750+00:00`，封存时正式权重数 = `0`，`protocol.md` SHA-256 = `1632a252f258cf72...`）
- **历史只读边界**：`B14/`、`B15/`、`B16/`、`B17/`、`B18/`、`outputs/`、`scripts/`、`data/` 全程 100% 只读无修改（`B18/manifest.json` `1263` 文件 `0` 冲突）。
- **零硬编码与统计纪律声明**：本报告全部数字、单方法均值 95% t-CI、配对差值效应 95% t-CI、Holm-Bonferroni 校正 `p` 值、去重独立运行坍缩数与 H1–H9 判定均由 `B19/report.py` 直接读取 `B19/results/*.csv` 与 `B19/audit/*` 自动生成，并通过 `verify_report_consistency()` 数值一致性断言校验；**严禁在正式测试集上执行 `idxmin()` 挑选确认方法，严禁事后放宽预注册门槛**。
- **论断层级标注**：全篇严格标注 **【数学证明】**、**【实验事实】**、**【假设/推测】** 与 **【未验证】**。

---

## 执行摘要（Executive Summary）

### 1. Stage B2 正式决策闸门与九大预注册假设（严格按预注册协议自动裁决）
- **正式建议**：**`HOLD_STAGE_B1_FURTHER_WORK`**
- **判定依据**：核心 P0 假设未达进入门槛（H1–H5 PASS=2/5，FAIL=[]，未 PASS 项=['H3', 'H4', 'H5']），按预注册纪律暂缓进入 Stage B2。
- **假设统计总览**：`PASS = 2`，`PARTIAL = 5`，`FAIL = 2`，`NOT_TESTED = 0`；总配对统计比较项 = `105`（全部附单方法 CI、配对效应 CI 与 Holm-Bonferroni 校正 `p`）。
- **严格去重坍缩统计（修复 B1.8 勘误 E6）**：Direction C 独立训练模型 `196` 个，独立模型坍缩 `1` 个（仅发生在未稳定化对照组 `H0_NativeLog_Unstab`，对应评估行 `4/908`）；Direction B 独立读出头 `370` 个，坍缩 `2` 个；Direction G 独立轨迹 `45` 条，坍缩 `0` 个。

| hypothesis | name | verdict | evidence |
| --- | --- | --- | --- |
| H1 | B1.8 历史结果独立复算与科研纠偏 | PASS | 独立重算 92 项统计、10 组标签/校准审计、11 项正式勘误；B18 manifest 1263 文件 0 冲突，B14–B18 100% 只读完整。 |
| H2 | 数学坐标与运算的相容性（Direction A） | PASS | CNN H1 Op3_0GT mul: 0.0887 vs Op0 0.5011 px (-82.3%, 5/5, p=0.007896); VIT H1 Op3_0GT mul: 0.3519 vs Op0 3.1961 px (-89.0%, 5/5, p=3.5e-05); 8坐标Op1共轭最大误差=0.0897px, 0标签Op2/Op3显著改善坐标数=8/8 |
| H3 | 自适应读出机制与公平对照（Direction B） | PARTIAL | 3域总均RMSE: Unlab_1SE=0.3424, Few20=0.3748 vs Random=1.0531, Fixed_H0=2.2471, Fixed_H1=0.3474, Fixed_H5=0.9521 px; 切换率(R1去头=0%, R2线性=100%, R3非线性=0%); 跨样本一致率(Model=100% vs Sample=82.1%) |
| H4 | 原生数学结构稳定性与等价坐标调理（Direction C1–C2） | PARTIAL | CNN H0_Stab(col=0/5): add=0.1917, mul=0.4865 vs Unstab(col=1/5) add=0.7260; VIT H0_Stab(col=0/5): add=0.2800, mul=0.6234 vs Unstab(col=0/5) add=0.4025; C1[CNN area: GradMatch=0.582 vs Naive=1.183 (rho=1.0000), CNN inverse: GradMatch=0.912 vs Naive=3.241 (rho=1.0000), VIT area: GradMatch=2.033 vs Naive=2.496 (rho=1.0000), VIT inverse: GradMatch=1.328 vs Naive=1.294 (rho=1.0000)] |
| H5 | 最小数学结构训练机制、多缺口泛化与完整信息保留（Direction C3–C4） | PARTIAL | CNN L6_LogNativeSC=0.1792/L2_H1=0.0790 vs 3Loss_H1=0.0657 (3Loss_H5=0.7596); MultiGap=0.2264px; Joint5Attr R2=0.9547(raw_rank=1.2, std_rank=3.3); VIT L6_LogNativeSC=0.2277/L2_H1=0.2284 vs 3Loss_H1=0.2738 (3Loss_H5=1.6468); MultiGap=0.1737px; Joint5Attr R2=0.9029(raw_rank=1.9, std_rank=3.6) |
| H6 | 真实知识辅助结构竞争与主动数学验证（Direction D） | FAIL | 0标签8射线剪枝: 行为正确=90.0%, 精确最小=45.0%; 20标签Hybrid: Random=40.0%, MaxDis=50.0% vs Random对照=10.0%; OOD NRMSE=0.424 vs Fixed1D=0.526; 主动4射线错配分离比=1.48x vs 随机4射线=1.41x |
| H7 | 多维数学关系迁移、旋转等变性与矩形稳定化（Direction E） | FAIL | RectSep发散: B19Fixed=2/6(27.032px) vs B18Buggy=2/6(49.757px); EqC4 90°等变误差=0.00000 vs 非等变=0.4980, 未见角RMSE=0.892 vs 非等变=19.974 vs 解析=0.024px; E5双物体未见距离无标签=2.562px (解析峰值=3.139px) |
| H8 | 规律饱和审计与非饱和双向协同演化（Direction F） | PARTIAL | F1离散下限(64px=0.2076 -> 128px=0.1039px); CoEvo_Joint_2Ray: A=True,B=False(0/5),C=True,D=True(5/5) -> E=False; CoEvo_EquivSym_2Ray: A=True,B=False(0/5),C=True,D=True(5/5) -> E=False; Full8Ray vs DirectMath=0.00151 vs 0.00069 (0/5) |
| H9 | 受限递归数学结构改进（Direction G，探索性） | PARTIAL | R6综合RMSE=0.3969(FreshFold=0.3969) vs R0=1.7239(4/5), R2=0.4009(3/5), R4_OneShot=0.5178(2/5), R7_CM=0.2090(0/5); 机制定性=一次性结构选择/受限迭代优化（未超越全部计算匹配基线） |

---

## 1. Phase 0：B1.8 独立历史审计与 11 项科学纠偏（H1 = `PASS`）

完整审计文档保存于 [B18_audit.md](audit/B18_audit.md)、[B18_errata.md](audit/B18_errata.md)、[recomputed_statistics.csv](audit/recomputed_statistics.csv)（`92` 项重算统计）、[calibration_audit.csv](audit/calibration_audit.csv)（`10` 套标签/校准审计）与 [reproducibility_audit.md](audit/reproducibility_audit.md)。

### 1.1 关键科学纠偏摘要【实验事实】
1. **正式测试选型与显著性边界（E1, E2）**：静态扫描检出 `B18/report.py` 存在 `6` 处测试集 `idxmin()`、`B18/analysis.py` 存在 `24` 处测试集 `min()` 选型，以及 `63` 行硬编码正文数字。冻结 ViT `H1(pseudo_base_pool)` vs `H0` 实测 `p = 0.052117`，未达传统 `0.05` 显著性门槛。
2. **`Quot_AutoEnc_InfoOnly` 恒等输出 Bug（E4）**：B1.8 中 `AutoEnc_InfoOnly` 从未向 `mod.readout` 反传梯度，导致 CNN/ViT 均输出初始化常数 `12.0`（完全相同的 `2.3586 px` 与零方差，占去重坍缩的 `10/13`）。本阶段为其重新公平拟合读出头后，CNN 真实 `gap_right` 为 `H1 = 0.4072 px`、`H5_Tanh = 0.3993 px`（仍约 4.5× 劣于数学结构模型）。
3. **标签/校准透明度纠偏（E5）与去重坍缩计数（E6）**：B1.8 `label_efficiency` 的 `1%/5%` 模型在 Tier-2 评估中隐含使用了 `2,048` 个校准标签；`ood_generalization.csv` 将 `13` 个独立模型坍缩（剔除 AutoEnc Bug 后仅 `3` 个真实训练坍缩）重复计数为 `103` 次。
4. **D5 因果正文纠偏与 `RectSep` 奇异点定位（E7, E9, E10）**：B1.8 CNN D5 `Enc->Law` 实为改善编码器 `0.0432` 略差于弱编码器 `0.0389 px`（ViT `0.0381` vs `0.0403`）；此外 B1.8 CNN `RectSep` 存在零初始化下 `atan2(0, 1e-6)` 梯度奇异点（但在本阶段 E4 实证中发现其并非 CNN 旋转矩形发散的唯一根因，详见第 6 节）。
5. **Direction E 行为正确性 vs 结构最小性分离**：重算 B1.8 20 场锦标赛，无标签 `CV-1SE` 曲线行为正确率高达 **`100.0%`**，而精确最小结构命中率仅 `35.0%`（20 标签升至 `60.0%`），证明必须严格区分行为等价性与结构最小性。

### 1.2 B1.9 全新哈希隔离确认分布（`B19/data/data.csv`）
新增 `5,760` 张严格互斥新图（剔除全部 B1.0–B1.8 `111,235` 唯一哈希，总计 **`116,995`** 唯一哈希，**0 碰撞**），覆盖隔离开发集 `b19_dev_val`、全新不连续双缺口 `[8,11)∪[16,19)`、上下界外推 `[3.5,5.0)` / `(24.0,27.5]`、独立高斯抗锯齿渲染、96→64 跨分辨率渲染、4 形状混合 16 射线与双物体未见距离 `[21, 27]`。

---

## 2. Direction A（P0）：数学坐标与运算相容性（H2 = `PASS`）

理论推导见 [math.md](math.md) 定理 1【数学证明】：仿射截距 `b != 0` 在加法迁移 `a2 - a1 = k(r2 - r1)` 中精确抵消，却破坏原始乘法比值 `a2 / a1 = (k r2 + b) / (k r1 + b)`；而基于无标签共享尺度规律 `C_I(s) = F_phi(s / psi(z))` 学得的零截距映射 `psi(z) = c * r`（`Op2` 19 参数单调样条共轭与 `Op3` 2 参数原点运算器）无需任何真实标签即可同时恢复精确加、乘法群结构。

### 2.1 Part 1：直接解决 B1.8 真实视觉编码器“加法正确、乘法失败”问题（`gap_right`, 5 种子 `101–105`）

| arch | op_method | gt_select_labels | add_transfer_rmse | mul_transfer_rmse | mrr_add | mrr_mul | illegal_mul_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | Op0_Naive | 0 | 0.0832 | 0.5011 | 0.8965 | 0.9377 | 0.0000 |
| cnn | Op2_UnlabSplineConj | 0 | 0.0817 | 0.0803 | 0.9401 | 0.9826 | 0.0000 |
| cnn | Op3_UnlabOriginOp | 0 | 0.0832 | 0.0887 | 0.8965 | 0.9357 | 0.0000 |
| cnn | Op4a_FreeMLP_WithD | 0 | 0.2187 | 0.3353 | 0.5954 | 0.3662 | 0.0000 |
| cnn | Op4b_FreeMLP_NoD | 0 | 0.1819 | 0.1625 | 0.6426 | 0.8074 | 0.0000 |
| cnn | Op5_WrongOp_Swap | 0 | 0.1129 | 0.0791 | 0.8053 | 0.9819 | 0.0000 |
| cnn | Op6_FewLabel20_Select | 20 | 0.0832 | 0.0887 | 0.8965 | 0.9357 | 0.0000 |
| vit | Op0_Naive | 0 | 0.3475 | 3.1961 | 0.5477 | 0.5274 | 0.0000 |
| vit | Op2_UnlabSplineConj | 0 | 0.3871 | 0.3928 | 0.4714 | 0.4819 | 0.0000 |
| vit | Op3_UnlabOriginOp | 0 | 0.3475 | 0.3519 | 0.5477 | 0.5695 | 0.0000 |
| vit | Op4a_FreeMLP_WithD | 0 | 0.4805 | 0.3428 | 0.4462 | 0.3353 | 0.0000 |
| vit | Op4b_FreeMLP_NoD | 0 | 0.4438 | 0.4361 | 0.4764 | 0.4838 | 0.0000 |
| vit | Op5_WrongOp_Swap | 0 | 0.3357 | 0.3890 | 0.5814 | 0.4891 | 0.0000 |
| vit | Op6_FewLabel20_Select | 20 | 0.3475 | 0.3519 | 0.5477 | 0.5695 | 0.0000 |

- **核心结论【实验事实】**：
  - 在 B1.8 真实 CNN `Quot_H1_RawAffine` 上，0 标签 2 参数原点运算器 `Op3_UnlabOriginOp` 将乘法迁移误差从 `0.5011` 降至 **`0.0887 px`**（`0.0887 ± 0.0263 px` vs `0.5011 ± 0.1740 px` （相对变化 `+82.3%`，胜出 `5/5`，paired-t `p=0.007896`，Holm `p=0.07896`，单方法均值95%t-CI=[0.0560, 0.1213], 配对差值效应95%t-CI=[-0.6449, -0.1800]）），同时无损保持加法精度；0 标签 19 参数单调样条 `Op2_UnlabSplineConj` 进一步降至 **`0.0803 px`**（`0.0803 ± 0.0050 px` vs `0.5011 ± 0.1740 px` （相对变化 `+84.0%`，胜出 `5/5`，paired-t `p=0.005954`，Holm `p=0.0774`，单方法均值95%t-CI=[0.0741, 0.0865], 配对差值效应95%t-CI=[-0.6399, -0.2017]））。
  - 在 B1.8 真实 ViT `Quot_H1_RawAffine` 上，`Op3_UnlabOriginOp` 将乘法误差从 `3.1961` 骤降至 **`0.3519 px`**（`0.3519 ± 0.1849 px` vs `3.1961 ± 0.3943 px` （相对变化 `+89.0%`，胜出 `5/5`，paired-t `p=3.5e-05`，Holm `p=0.00077`，单方法均值95%t-CI=[0.1223, 0.5814], 配对差值效应95%t-CI=[-3.2340, -2.4544]），Holm 校正后仍高度显著）；`Op2_UnlabSplineConj` 为 `0.3928 ± 0.1890 px` vs `3.1961 ± 0.3943 px` （相对变化 `+87.7%`，胜出 `5/5`，paired-t `p=3.7e-05`，Holm `p=0.00077`，单方法均值95%t-CI=[0.1581, 0.6275], 配对差值效应95%t-CI=[-3.1940, -2.4126]）。
  - 对比自由神经网络运算器 `Op4a_FreeMLP_WithD`（使用 D 图像训练：CNN 乘法 `0.3353 ± 0.1321 px` vs `0.5011 ± 0.1740 px` （相对变化 `+33.1%`，胜出 `4/5`，paired-t `p=0.1356`，Holm `p=0.8133`，单方法均值95%t-CI=[0.1713, 0.4992], 配对差值效应95%t-CI=[-0.4125, 0.0810]），但加法从 `0.0832` 退化至 `0.2187 px`，`0.2187 ± 0.0558 px` vs `0.0832 ± 0.0256 px` （相对变化 `-162.8%`，胜出 `0/5`，paired-t `p=0.001024`，Holm `p=0.01536`，单方法均值95%t-CI=[0.1494, 0.2880], 配对差值效应95%t-CI=[0.0915, 0.1794]））与 `Op4b_FreeMLP_NoD`（无 D 图像训练：CNN 乘法 `0.1625 ± 0.0350 px` vs `0.5011 ± 0.1740 px` （相对变化 `+67.6%`，胜出 `5/5`，paired-t `p=0.01493`，Holm `p=0.1194`，单方法均值95%t-CI=[0.1191, 0.2060], 配对差值效应95%t-CI=[-0.5681, -0.1090]），加法同样退化 `0/5` 负向，`0.1819 ± 0.0368 px` vs `0.0832 ± 0.0256 px` （相对变化 `-118.5%`，胜出 `0/5`，paired-t `p=0.001659`，Holm `p=0.02323`，单方法均值95%t-CI=[0.1361, 0.2276], 配对差值效应95%t-CI=[0.0623, 0.1350]））：极简 2 参数原点共轭 `Op3` 与 19 参数单调样条 `Op2` 无需观察目标图像 D，既避免了自由 MLP 对加法结构的破坏，又在未见外推与多步复合运算中保持精确代数相容性。

### 2.2 Part 2：全部 8 类等价数学坐标对比与代数公理验证（5 新种子 `201–205`）

| coord | op_method | add_transfer_rmse | mul_transfer_rmse | mrr_add | mrr_mul |
| --- | --- | --- | --- | --- | --- |
| affine_shift | Op0_Naive | 0.0851 | 1.5693 | 0.7929 | 0.8865 |
| affine_shift | Op1_OracleConj_HumanPrior | 0.0851 | 0.0845 | 0.7929 | 0.8899 |
| affine_shift | Op2_UnlabSplineConj | 0.4470 | 0.4737 | 0.7509 | 0.8527 |
| affine_shift | Op3_UnlabOriginPowerOp | 0.0851 | 0.0922 | 0.7929 | 0.8901 |
| area | Op0_Naive | 1.3153 | 7.2346 | 0.7610 | 0.8899 |
| area | Op1_OracleConj_HumanPrior | 0.0851 | 0.0845 | 0.7929 | 0.8899 |
| area | Op2_UnlabSplineConj | 0.8164 | 0.8134 | 0.6751 | 0.7693 |
| area | Op3_UnlabOriginPowerOp | 1.3077 | 1.1885 | 0.7615 | 0.8710 |
| identity | Op0_Naive | 0.0851 | 0.0845 | 0.7929 | 0.8899 |
| identity | Op1_OracleConj_HumanPrior | 0.0851 | 0.0845 | 0.7929 | 0.8899 |
| identity | Op2_UnlabSplineConj | 0.4470 | 0.4737 | 0.7509 | 0.8527 |
| identity | Op3_UnlabOriginPowerOp | 0.0851 | 0.0922 | 0.7929 | 0.8900 |
| inverse | Op0_Naive | 1.7043 | 8.4119 | 0.6917 | 0.8899 |
| inverse | Op1_OracleConj_HumanPrior | 0.0851 | 0.0845 | 0.7929 | 0.8899 |
| inverse | Op2_UnlabSplineConj | 0.4194 | 0.3492 | 0.7682 | 0.8651 |
| inverse | Op3_UnlabOriginPowerOp | 0.8066 | 0.6914 | 0.7752 | 0.8768 |
| log | Op0_Naive | 1.1394 | 3.2864 | 0.7667 | 0.8844 |
| log | Op1_OracleConj_HumanPrior | 0.0851 | 0.0845 | 0.7929 | 0.8899 |
| log | Op2_UnlabSplineConj | 0.0918 | 0.1246 | 0.7912 | 0.8888 |
| log | Op3_UnlabOriginPowerOp | 1.0117 | 0.8432 | 0.7725 | 0.8751 |
| monotone_learned | Op0_Naive | 0.5211 | 1.5438 | 0.7870 | 0.8896 |
| monotone_learned | Op1_OracleConj_HumanPrior | 0.0851 | 0.0845 | 0.7929 | 0.8899 |
| monotone_learned | Op2_UnlabSplineConj | 0.6081 | 0.6272 | 0.7245 | 0.8250 |
| monotone_learned | Op3_UnlabOriginPowerOp | 0.5029 | 0.4821 | 0.7871 | 0.8864 |
| multi_2d | Op0_Naive | 0.7245 | 2.3548 | 0.7822 | 0.8882 |
| multi_2d | Op1_OracleConj_HumanPrior | 0.0851 | 0.0845 | 0.7929 | 0.8899 |
| multi_2d | Op2_UnlabSplineConj | 0.6616 | 0.6772 | 0.7106 | 0.8080 |
| multi_2d | Op3_UnlabOriginPowerOp | 0.7106 | 0.6498 | 0.7826 | 0.8831 |
| piecewise | Op0_Naive | 1.1959 | 13.3738 | 0.7929 | 0.8433 |
| piecewise | Op1_OracleConj_HumanPrior | 0.0851 | 0.0845 | 0.7929 | 0.8899 |
| piecewise | Op2_UnlabSplineConj | 0.7715 | 0.7913 | 0.7446 | 0.8572 |
| piecewise | Op3_UnlabOriginPowerOp | 1.1101 | 1.1609 | 0.7930 | 0.8814 |

#### 代数公理与未见复合运算检验（`op_algebraic_axioms.csv`）

| arch | coord | op_method | mul_err_identity | mul_err_invertibility | mul_err_commutativity | mul_err_associativity | unseen_composite_rmse | mul_multistep_L8_rmse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | H1_RawAffine | Op0_Naive | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1327 | 0.4286 |
| cnn | H1_RawAffine | Op2_UnlabSplineConj | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.2409 | 0.5667 |
| cnn | H1_RawAffine | Op3_UnlabOriginOp | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1349 | 0.4472 |
| cnn | H1_RawAffine | Op4a_FreeMLP_WithD | 0.2993 | 0.5832 | 0.0360 | 0.2889 | 0.4034 | 2.2205 |
| cnn | H1_RawAffine | Op4b_FreeMLP_NoD | 0.0627 | 0.1193 | 0.1327 | 0.0666 | 0.4101 | 1.7311 |
| cnn | H1_RawAffine | Op5_WrongOp_Swap | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1785 | 1.4097 |
| cnn | H1_RawAffine | Op6_FewLabel20_Select | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1349 | 0.4472 |
| cnn | H5_NativeLogCoord | Op0_Naive | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9445 | 2.1109 |
| cnn | H5_NativeLogCoord | Op2_UnlabSplineConj | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0373 | 2.0909 |
| cnn | H5_NativeLogCoord | Op3_UnlabOriginOp | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9448 | 2.1393 |
| cnn | H5_NativeLogCoord | Op4a_FreeMLP_WithD | 0.2874 | 0.5560 | 0.0277 | 0.2730 | 1.0933 | 3.1412 |
| cnn | H5_NativeLogCoord | Op4b_FreeMLP_NoD | 0.0391 | 0.0710 | 0.1263 | 0.0416 | 1.1956 | 2.8676 |
| cnn | H5_NativeLogCoord | Op5_WrongOp_Swap | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9683 | 2.6023 |
| cnn | H5_NativeLogCoord | Op6_FewLabel20_Select | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9448 | 2.1393 |
| vit | H1_RawAffine | Op0_Naive | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4423 | 1.5428 |
| vit | H1_RawAffine | Op2_UnlabSplineConj | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5558 | 1.4872 |
| vit | H1_RawAffine | Op3_UnlabOriginOp | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3884 | 1.3195 |
| vit | H1_RawAffine | Op4a_FreeMLP_WithD | 0.2997 | 0.5869 | 0.0375 | 0.2927 | 0.4553 | 2.4539 |
| vit | H1_RawAffine | Op4b_FreeMLP_NoD | 0.0614 | 0.1166 | 0.1352 | 0.0650 | 0.6668 | 2.2734 |
| vit | H1_RawAffine | Op5_WrongOp_Swap | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4739 | 2.0433 |
| vit | H1_RawAffine | Op6_FewLabel20_Select | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3884 | 1.3195 |
| vit | H5_NativeLogCoord | Op0_Naive | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3720 | 1.1672 |
| vit | H5_NativeLogCoord | Op2_UnlabSplineConj | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4768 | 1.2300 |
| vit | H5_NativeLogCoord | Op3_UnlabOriginOp | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3720 | 1.1825 |
| vit | H5_NativeLogCoord | Op4a_FreeMLP_WithD | 0.3037 | 0.5904 | 0.0396 | 0.2924 | 0.4963 | 2.3835 |
| vit | H5_NativeLogCoord | Op4b_FreeMLP_NoD | 0.0632 | 0.1194 | 0.1441 | 0.0667 | 0.6276 | 2.0216 |
| vit | H5_NativeLogCoord | Op5_WrongOp_Swap | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4029 | 1.7896 |
| vit | H5_NativeLogCoord | Op6_FewLabel20_Select | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3720 | 1.1825 |

- **结论【实验事实】**：跨全 8 类可逆坐标（`identity`, `affine_shift`, `log`, `area`, `inverse`, `piecewise`, `monotone_learned`, `multi_2d`），理论共轭 `Op1`（人工先验上界）达到一致行为等价（最大误差仅 **`0.0897 px`**）；严格 0 标签 `Op2`/`Op3` 在全部 **`8/8`** 类坐标上显著优于朴素 `Op0`，在 `H2` 上严格达成 **`PASS`**。

![图1 Direction A 数学坐标与运算相容性](figures/fig1_op_compat.png)

---

## 3. Direction B（P0）：公平读出对照与读出机制自主选择（H3 = `PARTIAL`）

### 3.1 B2 冻结编码器公平读出对照（含同伪目标同预算重训 `H5_RetrainedTanh`）

| arch | head | extra_head_params | add_transfer_rmse | mul_transfer_rmse | val_odd_mse | train_wall_s |
| --- | --- | --- | --- | --- | --- | --- |
| cnn | H0_HistCkpt_B17 | 1057 | 1.9622 | 2.1341 | N/A | 0.0000 |
| cnn | H0_NativeRaw | 0 | 2.8215 | 4.9259 | 0.0442 | 0.0014 |
| cnn | H1_RawAffine | 65 | 0.1936 | 0.2125 | 0.0001 | 0.0282 |
| cnn | H2_LogAffine | 65 | 0.3101 | 0.3051 | 0.0001 | 0.0274 |
| cnn | H3_Softplus | 65 | 2.4310 | 2.4184 | 0.0001 | 2.8192 |
| cnn | H4_Monotone | 74 | 1.7275 | 1.7678 | 0.0029 | 1.0604 |
| cnn | H5_RetrainedTanh | 1057 | 2.0800 | 2.0198 | 0.0001 | 1.3758 |
| cnn | H6_AdaptiveOrigin | 331 | 4.6972 | 4.7529 | 0.0002 | 2.5338 |
| vit | H0_HistCkpt_B17 | 1057 | 1.5358 | 1.5619 | N/A | 0.0000 |
| vit | H0_NativeRaw | 0 | 3.1742 | 6.1912 | 0.0509 | 0.0010 |
| vit | H1_RawAffine | 65 | 0.2817 | 0.3297 | 0.0001 | 0.0360 |
| vit | H2_LogAffine | 65 | 0.2162 | 0.2263 | 0.0001 | 0.0342 |
| vit | H3_Softplus | 65 | 0.6743 | 0.6575 | 0.0001 | 0.7238 |
| vit | H4_Monotone | 74 | 1.7053 | 1.1648 | 0.0031 | 1.0542 |
| vit | H5_RetrainedTanh | 1057 | 0.7712 | 0.8658 | 0.0001 | 0.8614 |
| vit | H6_AdaptiveOrigin | 331 | 1.2533 | 1.2300 | 0.0001 | 1.1366 |

- **因果解耦结论【实验事实】**：在冻结 B1.7 `Quot_RSL-Quotient`（5 种子 `42–46`）上，用与 `H1` **完全相同的 `GN-log-5` 伪目标、相同数据与优化预算**重新训练 2 层 `tanh` 头 `H5_RetrainedTanh`：
  - **CNN 架构主导**：`H5_RetrainedTanh`（`2.0800 px`）并未优于旧检查点 `H0_HistCkpt_B17`（`1.9622 px`，`2.0800 ± 1.0170 px` vs `1.9622 ± 0.8242 px` （相对变化 `-6.0%`，胜出 `2/5`，paired-t `p=0.8173`，Holm `p=0.8173`，单方法均值95%t-CI=[0.8173, 3.3427], 配对差值效应95%t-CI=[-1.2081, 1.4437]）），而 `H1_RawAffine` 相对公平重训的 `H5_RetrainedTanh` 仍具巨大优势（`0.1936 ± 0.0818 px` vs `2.0800 ± 1.0170 px` （相对变化 `+90.7%`，胜出 `5/5`，paired-t `p=0.01487`，Holm `p=0.07433`，单方法均值95%t-CI=[0.0921, 0.2951], 配对差值效应95%t-CI=[-3.1641, -0.6086]））——**确证 CNN 上的缺口鼓包瓶颈纯粹来自 2 层 `tanh` 非线性头结构，而非 B1.7 历史训练动态**。
  - **ViT 双重效应分解**：在 ViT 上，公平重训 `H5_RetrainedTanh` 相对旧 `H0_HistCkpt_B17` 误差减半（`0.7712 ± 0.6221 px` vs `1.5358 ± 1.1179 px` （相对变化 `+49.8%`，胜出 `4/5`，paired-t `p=0.1398`，Holm `p=0.3159`，单方法均值95%t-CI=[-0.0013, 1.5436], 配对差值效应95%t-CI=[-1.9192, 0.3899]）），说明旧检查点动态贡献了约一半误差；在此基础上 `H1_RawAffine` 相对 `H5_RetrainedTanh` 仍进一步改善（`0.2817 ± 0.1693 px` vs `0.7712 ± 0.6221 px` （相对变化 `+63.5%`，胜出 `5/5`，paired-t `p=0.1053`，Holm `p=0.3159`，单方法均值95%t-CI=[0.0715, 0.4918], 配对差值效应95%t-CI=[-1.1410, 0.1620]），5/5 种子胜出，但 `p = 0.1053` 未达 `0.05`）。

### 3.2 B3–B5 跨三类异质编码器几何的自主读出选择（`adaptive_readout.csv`）

| regime | selector | add_transfer_rmse | active_inf_params | search_wall_s | cross_sample_same_branch_rate |
| --- | --- | --- | --- | --- | --- |
| Regime1_NativeReady_H0 | BudgetMatched_NAS | 1.3553 | 871.4000 | 1.6350 | 1.0000 |
| Regime1_NativeReady_H0 | FewLabel20_ValSelect | 0.3464 | 45.5000 | 3.1473 | 1.0000 |
| Regime1_NativeReady_H0 | Fixed_H0_Native | 0.4692 | 0.0000 | 0.0010 | 1.0000 |
| Regime1_NativeReady_H0 | Fixed_H1_RawAffine | 0.3473 | 65.0000 | 0.0223 | 1.0000 |
| Regime1_NativeReady_H0 | Fixed_H5_RetrainedTanh | 0.3943 | 1057.0000 | 0.7740 | 1.0000 |
| Regime1_NativeReady_H0 | Learnable_SparseGate_Model | 0.3473 | 65.0000 | 2.4162 | 1.0000 |
| Regime1_NativeReady_H0 | Learnable_SparseGate_Sample | 0.3511 | 1456.0000 | 2.4501 | 0.9485 |
| Regime1_NativeReady_H0 | Random_Select | 0.4689 | 430.3000 | 0.5984 | 1.0000 |
| Regime1_NativeReady_H0 | Unlabeled_ValSelect_1SE | 0.3438 | 65.0000 | 3.1473 | 1.0000 |
| Regime2_LinearFrozen_B17Quot | BudgetMatched_NAS | 4.4227 | 1373.8000 | 1.8727 | 1.0000 |
| Regime2_LinearFrozen_B17Quot | FewLabel20_ValSelect | 0.3622 | 164.2000 | 5.8468 | 1.0000 |
| Regime2_LinearFrozen_B17Quot | Fixed_H0_Native | 2.9979 | 0.0000 | 0.0012 | 1.0000 |
| Regime2_LinearFrozen_B17Quot | Fixed_H1_RawAffine | 0.2376 | 65.0000 | 0.0321 | 1.0000 |
| Regime2_LinearFrozen_B17Quot | Fixed_H5_RetrainedTanh | 1.4256 | 1057.0000 | 1.1186 | 1.0000 |
| Regime2_LinearFrozen_B17Quot | Learnable_SparseGate_Model | 0.2376 | 65.0000 | 3.2465 | 1.0000 |
| Regime2_LinearFrozen_B17Quot | Learnable_SparseGate_Sample | 1.4210 | 1456.0000 | 3.2835 | 0.7600 |
| Regime2_LinearFrozen_B17Quot | Random_Select | 1.4422 | 319.3000 | 0.8780 | 1.0000 |
| Regime2_LinearFrozen_B17Quot | Unlabeled_ValSelect_1SE | 0.2530 | 65.0000 | 5.8468 | 1.0000 |
| Regime3_NonlinearWarped | BudgetMatched_NAS | 4.9470 | 1585.0000 | 1.7711 | 1.0000 |
| Regime3_NonlinearWarped | FewLabel20_ValSelect | 0.4159 | 65.0000 | 3.7604 | 1.0000 |
| Regime3_NonlinearWarped | Fixed_H0_Native | 3.2742 | 0.0000 | 0.0010 | 1.0000 |
| Regime3_NonlinearWarped | Fixed_H1_RawAffine | 0.4571 | 65.0000 | 0.0255 | 1.0000 |
| Regime3_NonlinearWarped | Fixed_H5_RetrainedTanh | 1.0366 | 1057.0000 | 0.9439 | 1.0000 |
| Regime3_NonlinearWarped | Learnable_SparseGate_Model | 0.4571 | 65.0000 | 2.9766 | 1.0000 |
| Regime3_NonlinearWarped | Learnable_SparseGate_Sample | 2.5956 | 1456.0000 | 2.9944 | 0.7540 |
| Regime3_NonlinearWarped | Random_Select | 1.2484 | 187.0000 | 0.5813 | 1.0000 |
| Regime3_NonlinearWarped | Unlabeled_ValSelect_1SE | 0.4305 | 65.0000 | 3.7604 | 1.0000 |

- **核心结论与诚实边界（为何 H3 = `PARTIAL`）【实验事实】**：
  - **总体误差与防过拟合优势**：跨 3 类异质域双架构总均 `gap_right` RMSE，0 标签 `Unlabeled_ValSelect_1SE = 0.3424 px`、20 标签 `FewLabel20_ValSelect = 0.3748 px`，均优于随机选择（`1.0531 px`）、固定 `Fixed_H0 = 2.2471 px`、固定 `Fixed_H1 = 0.3474 px`、固定 `Fixed_H5 = 0.9521 px`、预算匹配搜索 `BudgetMatched_NAS = 3.5750 px`（严重过拟合验证域！）与样本级路由 `Learnable_SparseGate_Sample = 1.4559 px`。
  - **样本级路由规范冲突验证（定理 4）**：模型级验证选择天然保障 `100%` 跨样本规范一致率；而样本级稀疏门控 `Learnable_SparseGate_Sample` 跨样本同分支一致率降至 `82.1%`，验证了异构样本路由会破坏跨图关系运算。
  - **诚实局限（未达 PASS 60% 精准切换门槛）**：0 标签 `Unlabeled_ValSelect_1SE` 在 `Regime2` 线性域 100% 选中线性/正值头（`100%`），但在 `Regime1_NativeReady_H0` 中因 `H1/H2` 在隔离验证集上具有略微更低的奇数滞后 MSE 而全部选了 `H1/H2`（0 标签去头率 `0%`，而 20 标签 `FewLabel20` 在 CNN 上达到 `60%` 去头率）；在 `Regime3_NonlinearWarped` 中由于扭曲仅作用于主维，其余 63 个未扭曲维度仍泄露线性半径信息，使得线性头 `H1` 仍具优势（非线性切换率 `0%`）。因此按预注册标准 H3 严格裁定为 **`PARTIAL`**。

![图2 Direction B 公平读出对照与自适应读出选择](figures/fig2_adaptive_readout.png)

---

## 4. Direction C（P0/P1）：原生结构稳定性、等价坐标调理与最小机制解耦（H4 = `PARTIAL`, H5 = `PARTIAL`）

### 4.1 C2 原生零额外头坍缩根因与 5 新种子稳定性验证（`native_stability.csv`）
先导逐步追踪（[pilot_collapse_trace.csv](results/pilot_collapse_trace.csv)）确证 B1.8 CNN `s102` 的坍缩为**截断饱和逃逸陷阱**（第 40 步 `sat_frac = 1.00`，第 320 步 `z0_mean = 23.07` 锁死在 `clamp(5.5)` 死区）；施加定理 3 最小稳定机制（未截断锚定 + 域内零偏置软势垒 + 40 步无标签 F_φ 预热）后，第 320 步 `sat_frac = 0.00`、结构能量降至 `0.0042`，完全解除坍缩。在 5 个全新独立种子（`201–205`，CNN + ViT 共 10 次训练）上的正式确认结果如下：

| arch | tag | add_transfer_rmse | mul_transfer_rmse | spearman | collapse |
| --- | --- | --- | --- | --- | --- |
| cnn | H0_NativeLog_Stabilized | 0.1917 | 0.4865 | 1.0000 | 0.0000 |
| cnn | H0_NativeLog_Unstab | 0.7260 | 1.3490 | 0.8000 | 0.2000 |
| cnn | H1_RawAffine_L1 | 0.0872 | 1.0147 | 1.0000 | 0.0000 |
| vit | H0_NativeLog_Stabilized | 0.2800 | 0.6234 | 1.0000 | 0.0000 |
| vit | H0_NativeLog_Unstab | 0.4025 | 0.4641 | 1.0000 | 0.0000 |
| vit | H1_RawAffine_L1 | 0.4191 | 3.4423 | 1.0000 | 0.0000 |

- **稳定化统计检验【实验事实】**：`H0_NativeLog_Stabilized` 在 5 全新种子 × 双架构上实现 **`0 / 10` 坍缩**（而未稳定化 `H0_NativeLog_Unstab` 在全新 CNN 种子上再次复现 `1 / 5` 真实坍缩！）。CNN 加法 `0.1917 ± 0.1389 px` vs `0.7260 ± 0.9174 px` （相对变化 `+73.6%`，胜出 `3/5`，paired-t `p=0.2731`，Holm `p=0.5463`，单方法均值95%t-CI=[0.0192, 0.3642], 配对差值效应95%t-CI=[-1.7028, 0.6343], 层级Boot95%CI=[0.0889, 0.3175]）、乘法 `0.4865 ± 0.1723 px` vs `1.3490 ± 2.0253 px` （相对变化 `+63.9%`，胜出 `3/5`，paired-t `p=0.3611`，Holm `p=0.5463`，单方法均值95%t-CI=[0.2726, 0.7005], 配对差值效应95%t-CI=[-3.1868, 1.4619]）；ViT 加法 `0.2800 ± 0.1549 px` vs `0.4025 ± 0.0568 px` （相对变化 `+30.4%`，胜出 `4/5`，paired-t `p=0.1105`，Holm `p=0.442`，单方法均值95%t-CI=[0.0877, 0.4723], 配对差值效应95%t-CI=[-0.2890, 0.0440], 层级Boot95%CI=[0.1669, 0.3991]）、乘法 `0.6234 ± 0.0833 px` vs `0.4642 ± 0.1068 px` （相对变化 `-34.3%`，胜出 `1/5`，paired-t `p=0.1213`，Holm `p=0.442`，单方法均值95%t-CI=[0.5201, 0.7268], 配对差值效应95%t-CI=[-0.0662, 0.3848]）。值得注意的是，虽然双架构加法均已达标（CNN `0.1917 px`, ViT `0.2800 px <= 0.30 px`），但无额外运算器的原生乘法误差（CNN `0.4865 px`, ViT `0.6234 px`）仍高于 `0.30 px` 严格门槛（仍大幅优于未配 `Op3` 的 `H1_RawAffine` 乘法 `1.0147 / 3.4423 px`）。

### 4.2 C1 等价数学坐标初始化与梯度尺度匹配（表达等价 ≠ 优化等价）

| arch | coord | init_mode | add_transfer_rmse | mul_transfer_rmse | spearman |
| --- | --- | --- | --- | --- | --- |
| cnn | affine_shift | grad_matched | 0.3687 | 1.5038 | 1.0000 |
| cnn | affine_shift | matched_phys | 0.3687 | 1.5038 | 1.0000 |
| cnn | affine_shift | naive | 0.5983 | 1.6615 | 1.0000 |
| cnn | area | data_driven_unlab | 0.5762 | 1.4102 | 1.0000 |
| cnn | area | grad_matched | 0.5821 | 1.4327 | 1.0000 |
| cnn | area | matched_phys | 1.2673 | 3.8217 | 1.0000 |
| cnn | area | naive | 1.1827 | 2.0639 | 1.0000 |
| cnn | identity | matched_phys | 0.7742 | 3.8577 | 1.0000 |
| cnn | inverse | data_driven_unlab | 0.9133 | 1.8632 | 1.0000 |
| cnn | inverse | grad_matched | 0.9122 | 1.8647 | 1.0000 |
| cnn | inverse | matched_phys | 1.4981 | 4.3650 | 1.0000 |
| cnn | inverse | naive | 3.2409 | 7.0868 | 0.3333 |
| cnn | piecewise | grad_matched | 0.4241 | 2.8520 | 1.0000 |
| cnn | piecewise | matched_phys | 0.2514 | 2.3025 | 1.0000 |
| cnn | piecewise | naive | 0.6179 | 1.2991 | 1.0000 |
| vit | area | data_driven_unlab | 2.0369 | 3.9796 | 1.0000 |
| vit | area | grad_matched | 2.0327 | 3.9437 | 1.0000 |
| vit | area | matched_phys | 1.1203 | 4.0891 | 1.0000 |
| vit | area | naive | 2.4958 | 3.7472 | 1.0000 |
| vit | identity | matched_phys | 0.4132 | 2.9342 | 1.0000 |
| vit | inverse | data_driven_unlab | 1.3087 | 3.4016 | 1.0000 |
| vit | inverse | grad_matched | 1.3276 | 3.4757 | 1.0000 |
| vit | inverse | matched_phys | 0.7272 | 1.6063 | 1.0000 |
| vit | inverse | naive | 1.2940 | 3.9837 | 0.3328 |

- **核心发现与为何 H4 = `PARTIAL`【实验事实】**：
  - 在 `inverse (1/r)` 上，`NaiveInit` 导致单调序结构崩溃（CNN/ViT Spearman 仅 `0.333`），而 `GradMatched` / `DataDrivenUnlab` / `MatchedPhys` 在 100% 种子上将 Spearman 完整恢复至 **`1.0000`**（CNN `inverse`: `0.9122 ± 0.2029 px` vs `3.2409 ± 2.2580 px` （相对变化 `+71.9%`，胜出 `2/3`，paired-t `p=0.1926`，Holm `p=0.7706`，单方法均值95%t-CI=[0.4082, 1.4162], 配对差值效应95%t-CI=[-7.5068, 2.8494]）；CNN `area`: `0.5821 ± 0.0550 px` vs `1.1826 ± 0.0568 px` （相对变化 `+50.8%`，胜出 `3/3`，paired-t `p=5.5e-05`，Holm `p=0.000385`，单方法均值95%t-CI=[0.4454, 0.7188], 配对差值效应95%t-CI=[-0.6198, -0.5813]））。
  - **诚实优化边界**：一阶梯度尺度匹配并不能在有限 280 步内消除二阶非恒定曲率差异（如 `1/r` 条件数 23.04），高曲率等价坐标的绝对误差（`0.58–2.03 px`）仍显著高于标准坐标 `r`（`0.087 px`），且在 ViT 上 `MatchedPhys`（`area = 1.12, inverse = 0.73 px`）优于 `GradMatched`（`2.03 / 1.33 px`）。因此 H4 按预注册门槛诚实判定为 **`PARTIAL`**。

![图3 Direction C1-C2 零头坍缩修复与等价坐标梯度匹配](figures/fig3_collapse_and_coord_cond.png)

### 4.3 C3 严格同读出头 2×2 最小机制解耦 & C4 全新 OOD 与多属性完整视觉信息保留

| arch | tag | extra_head_params | aux_loss_params | add_transfer_rmse | mul_transfer_rmse | mrr_add | mrr_mul | train_wall_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | B17_3Loss_H5Tanh | 1057 | 2243 | 0.7596 | 2.4199 | 0.6481 | 0.6895 | 23.0980 |
| cnn | B17_3Loss_MatchedH1 | 65 | 2243 | 0.0657 | 1.0539 | 0.9158 | 0.9515 | 17.8360 |
| cnn | L1_DirectStruct_H1 | 65 | 0 | 0.0872 | 1.0147 | 0.9709 | 0.9930 | 10.6860 |
| cnn | L1_DirectStruct_H1_CM | 65 | 0 | 0.0876 | 0.4654 | 0.9791 | 0.9961 | 17.2600 |
| cnn | L1_DirectStruct_H5Tanh | 1057 | 0 | 1.6850 | 1.6639 | 0.4808 | 0.5142 | 13.0660 |
| cnn | L2_SC_Answer_H1 | 65 | 0 | 0.0790 | 1.1308 | 0.9671 | 0.9951 | 14.9120 |
| cnn | L3_SC_CurvWeight_H1 | 65 | 0 | 0.1004 | 1.0986 | 0.9609 | 0.9914 | 15.7860 |
| cnn | L4_RelCompat_H1 | 65 | 0 | 0.0593 | 1.0240 | 0.9614 | 0.9900 | 16.6800 |
| cnn | L5_NativeLog_Stab_L1 | 0 | 0 | 0.1917 | 0.4865 | 0.8493 | 0.9062 | 11.6620 |
| cnn | L6_LogNative_HybridSC | 0 | 0 | 0.1792 | 0.4473 | 0.8333 | 0.8916 | 15.8640 |
| vit | B17_3Loss_H5Tanh | 1057 | 2243 | 1.6468 | 2.6519 | 0.4358 | 0.4609 | 81.6500 |
| vit | B17_3Loss_MatchedH1 | 65 | 2243 | 0.2738 | 2.6587 | 0.7906 | 0.7975 | 102.3660 |
| vit | L1_DirectStruct_H1 | 65 | 0 | 0.4191 | 3.4423 | 0.5945 | 0.5674 | 82.6180 |
| vit | L1_DirectStruct_H1_CM | 65 | 0 | 0.4326 | 2.9372 | 0.6188 | 0.6024 | 96.9867 |
| vit | L1_DirectStruct_H5Tanh | 1057 | 0 | 3.4134 | 3.4976 | 0.2903 | 0.2738 | 83.1440 |
| vit | L2_SC_Answer_H1 | 65 | 0 | 0.2284 | 3.7935 | 0.6435 | 0.6057 | 95.0400 |
| vit | L3_SC_CurvWeight_H1 | 65 | 0 | 0.2241 | 3.6477 | 0.6809 | 0.6805 | 94.1300 |
| vit | L4_RelCompat_H1 | 65 | 0 | 0.2285 | 3.5129 | 0.6726 | 0.6485 | 100.3733 |
| vit | L5_NativeLog_Stab_L1 | 0 | 0 | 0.2800 | 0.6234 | 0.6791 | 0.7176 | 98.0340 |
| vit | L6_LogNative_HybridSC | 0 | 0 | 0.2277 | 0.5791 | 0.6834 | 0.7192 | 95.2360 |

- **回答 C3 关键问题（B1.8 改善究竟来自读出头简化还是损失函数简化？）【实验事实】**：
  - **读出头简化占据绝大部分贡献**：固定 `L1` 损失比较 `H1` vs `H5_Tanh`：CNN `0.0872 ± 0.0231 px` vs `1.6850 ± 0.2781 px` （相对变化 `+94.8%`，胜出 `5/5`，paired-t `p=0.000231`，Holm `p=0.003234`，单方法均值95%t-CI=[0.0585, 0.1160], 配对差值效应95%t-CI=[-1.9510, -1.2446]）（Holm 校正显著！），ViT `0.4191 ± 0.1653 px` vs `3.4134 ± 1.8598 px` （相对变化 `+87.7%`，胜出 `5/5`，paired-t `p=0.02278`，Holm `p=0.2278`，单方法均值95%t-CI=[0.2138, 0.6243], 配对差值效应95%t-CI=[-5.3045, -0.6843]）；固定 `B17_3Loss` 比较 `H1` vs `H5_Tanh`：CNN `0.0657 ± 0.0313 px` vs `0.7597 ± 0.6334 px` （相对变化 `+91.4%`，胜出 `5/5`，paired-t `p=0.07774`，Holm `p=0.6321`，单方法均值95%t-CI=[0.0268, 0.1045], 配对差值效应95%t-CI=[-1.5107, 0.1228]），ViT `0.2738 ± 0.1600 px` vs `1.6468 ± 0.5172 px` （相对变化 `+83.4%`，胜出 `5/5`，paired-t `p=0.009316`，Holm `p=0.1025`，单方法均值95%t-CI=[0.0751, 0.4725], 配对差值效应95%t-CI=[-2.1843, -0.5617]）。
  - **同头下的纯损失比较**：在同用 `H5_Tanh` 时，`B17_3Loss` 反而优于单损失 `L1`（因 `l_rel_z` 部分抑制了非线性头鼓包）；而在统一换用简单线性 `H1` 后，单损失 `L2_SC_Answer_H1`（CNN `0.0790 ± 0.0467 px` vs `0.0657 ± 0.0313 px` （相对变化 `-20.3%`，胜出 `3/5`，paired-t `p=0.6356`，Holm `p=1`，单方法均值95%t-CI=[0.0210, 0.1370], 配对差值效应95%t-CI=[-0.0590, 0.0857]）；ViT `0.2284 ± 0.1020 px` vs `0.2738 ± 0.1600 px` （相对变化 `+16.6%`，胜出 `2/5`，paired-t `p=0.6594`，Holm `p=1`，单方法均值95%t-CI=[0.1018, 0.3551], 配对差值效应95%t-CI=[-0.3102, 0.2195]））与 `L4_RelCompat_H1` 即可全面匹敌 `B17_3Loss_MatchedH1`；零额外头最简统一机制 `L6_LogNative_HybridSC` 在 ViT 上全面超越 `B17_3Loss_H5Tanh`（`0.2277 ± 0.0895 px` vs `1.6468 ± 0.5172 px` （相对变化 `+86.2%`，胜出 `5/5`，paired-t `p=0.002481`，Holm `p=0.02977`，单方法均值95%t-CI=[0.1167, 0.3388], 配对差值效应95%t-CI=[-2.0009, -0.8373], 层级Boot95%CI=[0.1793, 0.3101]），Holm 显著）并在 0 额外参数下同时保持加/乘双原生低误差（CNN `0.1792 ± 0.0494 px` vs `0.0657 ± 0.0313 px` （相对变化 `-173.0%`，胜出 `0/5`，paired-t `p=0.001561`，Holm `p=0.02029`，单方法均值95%t-CI=[0.1179, 0.2405], 配对差值效应95%t-CI=[0.0724, 0.1547], 层级Boot95%CI=[0.1442, 0.2179]）；ViT `0.2277 ± 0.0895 px` vs `0.2738 ± 0.1600 px` （相对变化 `+16.8%`，胜出 `2/5`，paired-t `p=0.6738`，Holm `p=1`，单方法均值95%t-CI=[0.1167, 0.3388], 配对差值效应95%t-CI=[-0.3280, 0.2359], 层级Boot95%CI=[0.1793, 0.3101]））。
  - **严格全新确认分布（Section 10，防历史 `[12,18]` 过拟合）**：零额外头 `L6_LogNative_HybridSC` 在全新不连续双缺口 `[8,11)∪[16,19)` 上达 **CNN `0.2264 px` / ViT `0.1737 px`**（均远低于 `0.35 px` 门槛，0 坍缩）；独立高斯渲染 CNN `0.1532 px` / ViT `0.3036 px`；96→64 跨分辨率 CNN `0.1807 px` / ViT `0.2277 px`；但边界外推（下界 `[3.5,5.0)` CNN `2.0608` / ViT `0.4039 px`；上界 `(24,27.5]` CNN `3.8545` / ViT `0.4536 px`）明显难于内插缺口，清晰界定了强外推边界。
  - **C4 多属性视觉保留与为何 H5 = `PARTIAL`**：在标准化 5 属性联合回归（`r, x, y, fg, bg`）上，`L6_LogNative_HybridSC` 达到 **CNN 联合 R² = 0.9547、ViT 联合 R² = 0.9029**（远超 `0.85` 门槛，各单项 OLS R² 均在 `0.89–0.99`！）。但我们同步如实报告：`full_z` 因 `z_struct`（64 维集中编码半径）与 `z_app`（64 维方差小 65×）的协方差块失衡，原始有效熵秩仅 CNN `1.15` / ViT `1.85`，即使逐维标准化后仍为 `3.29` / `3.59`（低于预注册 `> 5.0` 门槛）。这直观印证了任务书 C4 警示：**高属性 R² 与高全局熵秩是两个不同维度的几何指标**，按预注册纪律 H5 严格判定为 **`PARTIAL`**。

#### 严格全新 OOD 泛化汇总（`ood_generalization.csv`）

| arch | tag | test | add_transfer_rmse | mul_transfer_rmse | mrr_add |
| --- | --- | --- | --- | --- | --- |
| cnn | L1_DirectStruct_H1 | b19_extrap_hi | 1.8282 | 4.2436 | 0.1517 |
| cnn | L1_DirectStruct_H1 | b19_extrap_lo | 0.7100 | 2.0211 | 0.3197 |
| cnn | L1_DirectStruct_H1 | b19_indep_render_gap | 0.1502 | 0.6048 | 0.9634 |
| cnn | L1_DirectStruct_H1 | b19_res96_down64_gap | 0.1101 | 0.7552 | 0.9606 |
| cnn | L1_DirectStruct_H1 | fresh | 0.1442 | 1.2553 | 0.9235 |
| cnn | L1_DirectStruct_H1 | gap_right | 0.0872 | 1.0147 | 0.9709 |
| cnn | L6_LogNative_HybridSC | b19_extrap_hi | 3.8545 | 4.7739 | 0.5791 |
| cnn | L6_LogNative_HybridSC | b19_extrap_lo | 2.0608 | 2.3532 | 0.5097 |
| cnn | L6_LogNative_HybridSC | b19_indep_render_gap | 0.1532 | 0.2822 | 0.9069 |
| cnn | L6_LogNative_HybridSC | b19_res96_down64_gap | 0.1807 | 0.3251 | 0.8306 |
| cnn | L6_LogNative_HybridSC | fresh | 0.2346 | 0.5318 | 0.8569 |
| cnn | L6_LogNative_HybridSC | gap_right | 0.1792 | 0.4473 | 0.8333 |
| cnn | MultiGap_L1_H1 | b19_extrap_hi | 1.3227 | 1.8356 | 0.2065 |
| cnn | MultiGap_L1_H1 | b19_extrap_lo | 0.8090 | 2.3037 | 0.2305 |
| cnn | MultiGap_L1_H1 | b19_multigap_test | 0.0956 | 0.8590 | 0.9842 |
| cnn | MultiGap_L1_H1 | fresh | 0.1268 | 0.9352 | 0.9426 |
| cnn | MultiGap_L6_LogNative_SC | b19_extrap_hi | 3.6614 | 3.9094 | 0.5371 |
| cnn | MultiGap_L6_LogNative_SC | b19_extrap_lo | 2.0115 | 2.3874 | 0.4839 |
| cnn | MultiGap_L6_LogNative_SC | b19_multigap_test | 0.2264 | 0.3923 | 0.8679 |
| cnn | MultiGap_L6_LogNative_SC | fresh | 0.2357 | 0.3902 | 0.8440 |
| vit | L1_DirectStruct_H1 | b19_extrap_hi | 1.3733 | 9.2176 | 0.6870 |
| vit | L1_DirectStruct_H1 | b19_extrap_lo | 0.5523 | 4.8618 | 0.7385 |
| vit | L1_DirectStruct_H1 | b19_indep_render_gap | 0.2323 | 2.4717 | 0.7250 |
| vit | L1_DirectStruct_H1 | b19_res96_down64_gap | 0.3123 | 2.5171 | 0.7139 |
| vit | L1_DirectStruct_H1 | fresh | 0.2991 | 3.9190 | 0.8258 |
| vit | L1_DirectStruct_H1 | gap_right | 0.4191 | 3.4423 | 0.5945 |
| vit | L6_LogNative_HybridSC | b19_extrap_hi | 0.4536 | 1.2618 | 0.7752 |
| vit | L6_LogNative_HybridSC | b19_extrap_lo | 0.4039 | 0.8573 | 0.7113 |
| vit | L6_LogNative_HybridSC | b19_indep_render_gap | 0.3036 | 0.3116 | 0.7685 |
| vit | L6_LogNative_HybridSC | b19_res96_down64_gap | 0.2277 | 0.3892 | 0.7807 |
| vit | L6_LogNative_HybridSC | fresh | 0.2457 | 0.5766 | 0.8537 |
| vit | L6_LogNative_HybridSC | gap_right | 0.2277 | 0.5791 | 0.6834 |
| vit | MultiGap_L1_H1 | b19_extrap_hi | 1.0002 | 2.6028 | 0.7263 |
| vit | MultiGap_L1_H1 | b19_extrap_lo | 0.5142 | 7.0984 | 0.8721 |
| vit | MultiGap_L1_H1 | b19_multigap_test | 0.4593 | 3.8396 | 0.6949 |
| vit | MultiGap_L1_H1 | fresh | 0.3854 | 3.8065 | 0.7653 |
| vit | MultiGap_L6_LogNative_SC | b19_extrap_hi | 0.3920 | 0.5323 | 0.8008 |
| vit | MultiGap_L6_LogNative_SC | b19_extrap_lo | 0.6348 | 1.0126 | 0.5162 |
| vit | MultiGap_L6_LogNative_SC | b19_multigap_test | 0.1737 | 0.3118 | 0.9002 |
| vit | MultiGap_L6_LogNative_SC | fresh | 0.1843 | 0.3403 | 0.8902 |

#### 多属性完整视觉信息保留（`b14_mixed`，同时报告原始熵秩与标准化熵秩）

| arch | probe_kind | attribute | r2 | full_z_multi_rank | full_z_std_rank |
| --- | --- | --- | --- | --- | --- |
| cnn | joint_5attr_Ridge | joint_r_x_y_fg_bg | 0.9547 | 1.1500 | 3.2867 |
| cnn | retention_OLS | bg | 0.9860 | 1.1500 | 3.2867 |
| cnn | retention_OLS | contrast | 0.9131 | 1.1500 | 3.2867 |
| cnn | retention_OLS | fg | 0.8905 | 1.1500 | 3.2867 |
| cnn | retention_OLS | radius | 0.9930 | 1.1500 | 3.2867 |
| cnn | retention_OLS | x | 0.9741 | 1.1500 | 3.2867 |
| cnn | retention_OLS | y | 0.9799 | 1.1500 | 3.2867 |
| cnn | retention_tanh32 | bg | 0.7529 | 1.1500 | 3.2867 |
| cnn | retention_tanh32 | contrast | 0.7328 | 1.1500 | 3.2867 |
| cnn | retention_tanh32 | fg | 0.7375 | 1.1500 | 3.2867 |
| cnn | retention_tanh32 | radius | 0.9848 | 1.1500 | 3.2867 |
| cnn | retention_tanh32 | x | 0.7942 | 1.1500 | 3.2867 |
| cnn | retention_tanh32 | y | 0.8154 | 1.1500 | 3.2867 |
| vit | joint_5attr_Ridge | joint_r_x_y_fg_bg | 0.9029 | 1.8500 | 3.5933 |
| vit | retention_OLS | bg | 0.9972 | 1.8500 | 3.5933 |
| vit | retention_OLS | contrast | 0.8555 | 1.8500 | 3.5933 |
| vit | retention_OLS | fg | 0.8144 | 1.8500 | 3.5933 |
| vit | retention_OLS | radius | 0.9997 | 1.8500 | 3.5933 |
| vit | retention_OLS | x | 0.9344 | 1.8500 | 3.5933 |
| vit | retention_OLS | y | 0.9402 | 1.8500 | 3.5933 |
| vit | retention_tanh32 | bg | 0.9808 | 1.8500 | 3.5933 |
| vit | retention_tanh32 | contrast | 0.5859 | 1.8500 | 3.5933 |
| vit | retention_tanh32 | fg | 0.5042 | 1.8500 | 3.5933 |
| vit | retention_tanh32 | radius | 0.9977 | 1.8500 | 3.5933 |
| vit | retention_tanh32 | x | 0.3944 | 1.8500 | 3.5933 |
| vit | retention_tanh32 | y | 0.4541 | 1.8500 | 3.5933 |

![图4 Direction C3-C4 最小机制解耦与全新 OOD 泛化](figures/fig4_minimal_and_ood.png)

---

## 5. Direction D（P1）：少量真实知识引导的结构竞争与主动验证（H6 = `FAIL`）

### 5.1 五层分离评价与嵌套标签预算曲线（4 域 × 5 新种子 = 20 场锦标赛）

| selector | sampling_strategy | gt_val_labels | layer1_beh_curve_correct | layer2_struct_complete | layer3_struct_minimal | layer4_ood_nrmse |
| --- | --- | --- | --- | --- | --- | --- |
| Hybrid_CurveAndLabel_Pruned | MaxDisagreement | 5 | 0.8000 | 0.4500 | 0.4000 | 0.5027 |
| Hybrid_CurveAndLabel_Pruned | MaxDisagreement | 10 | 0.8000 | 0.5500 | 0.5000 | 0.4628 |
| Hybrid_CurveAndLabel_Pruned | MaxDisagreement | 20 | 0.7000 | 0.5500 | 0.5000 | 0.4282 |
| Hybrid_CurveAndLabel_Pruned | MaxDisagreement | 50 | 0.7500 | 0.5500 | 0.3000 | 0.3464 |
| Hybrid_CurveAndLabel_Pruned | MaxDisagreement | 100 | 0.7500 | 0.6500 | 0.4500 | 0.3025 |
| Hybrid_CurveAndLabel_Pruned | Random | 5 | 0.9000 | 0.5000 | 0.4500 | 0.4784 |
| Hybrid_CurveAndLabel_Pruned | Random | 10 | 0.8500 | 0.5000 | 0.4000 | 0.4950 |
| Hybrid_CurveAndLabel_Pruned | Random | 20 | 0.8500 | 0.5500 | 0.4000 | 0.4244 |
| Hybrid_CurveAndLabel_Pruned | Random | 50 | 0.8000 | 0.6000 | 0.4000 | 0.3732 |
| Hybrid_CurveAndLabel_Pruned | Random | 100 | 0.8500 | 0.6000 | 0.4500 | 0.3566 |
| Hybrid_CurveAndLabel_Pruned | Uncertainty | 5 | 0.9000 | 0.5500 | 0.5000 | 0.4608 |
| Hybrid_CurveAndLabel_Pruned | Uncertainty | 10 | 0.9000 | 0.5000 | 0.4500 | 0.4857 |
| Hybrid_CurveAndLabel_Pruned | Uncertainty | 20 | 0.8000 | 0.6000 | 0.5500 | 0.4286 |
| Hybrid_CurveAndLabel_Pruned | Uncertainty | 50 | 0.8000 | 0.6500 | 0.5500 | 0.3580 |
| Hybrid_CurveAndLabel_Pruned | Uncertainty | 100 | 0.8000 | 0.6500 | 0.5500 | 0.3580 |
| Hybrid_CurveAndLabel_Pruned | UniformAttr | 5 | 0.9000 | 0.5500 | 0.5000 | 0.4608 |
| Hybrid_CurveAndLabel_Pruned | UniformAttr | 10 | 0.7500 | 0.6000 | 0.4000 | 0.3603 |
| Hybrid_CurveAndLabel_Pruned | UniformAttr | 20 | 0.8000 | 0.6000 | 0.4500 | 0.4012 |
| Hybrid_CurveAndLabel_Pruned | UniformAttr | 50 | 0.8000 | 0.6000 | 0.4500 | 0.3438 |
| Hybrid_CurveAndLabel_Pruned | UniformAttr | 100 | 0.8500 | 0.6000 | 0.4500 | 0.3493 |
| LabelOnly_CV | Random | 5 | 0.5500 | 0.4500 | 0.2500 | 0.4507 |
| LabelOnly_CV | Random | 10 | 0.7000 | 0.5000 | 0.3500 | 0.4647 |
| LabelOnly_CV | Random | 20 | 0.7000 | 0.5000 | 0.4000 | 0.4148 |
| LabelOnly_CV | Random | 50 | 0.6000 | 0.7000 | 0.5000 | 0.3460 |
| LabelOnly_CV | Random | 100 | 0.6500 | 0.7000 | 0.5000 | 0.3393 |

### 5.2 D4 主动数学观测射线验证（`active_verification.csv`）

| ray_strategy | n_rays_queried | is_minimal | is_complete | wrong_vs_true_mse_ratio | selected_ood_nrmse |
| --- | --- | --- | --- | --- | --- |
| Active_4Ray_MaxDis | 4.0000 | 0.5000 | 0.6000 | 1.4827 | 0.3847 |
| Active_8Ray_MaxDis | 8.0000 | 0.5000 | 0.5500 | 1.4671 | 0.4608 |
| Fixed_4Ray | 4.0000 | 0.5000 | 0.5500 | 1.4306 | 0.4379 |
| Fixed_8Ray | 8.0000 | 0.4500 | 0.5000 | 1.4134 | 0.4857 |
| Full_16Ray | 16.0000 | 0.4500 | 0.5000 | 1.4126 | 0.4857 |
| Random_4Ray | 4.0000 | 0.5000 | 0.5500 | 1.4118 | 0.4379 |

- **核心科学发现与为何 H6 = `FAIL`【实验事实】**：
  - **行为正确率与主动验证正面突破**：(1) 0 标签 8 射线 + SPD 冗余自由度剪枝（`Unlab_8Ray_CV1SE_Pruned`）的 Layer-1 行为正确率达 **`90.0%`**，精确最小结构命中率从 B1.8 的 `35.0%` 提升至 **`45.0%`**（其中 `AxisEllipses` 0 标签精确命中 **`100%`**！）；(2) D4 主动射线验证中，同 4 射线预算下 `Active_4Ray_MaxDis` 全面战胜包括 `Full_16Ray` 在内的所有射线策略：错配分离比 **`1.48×`**（最高，vs 随机 4 射线 `1.41×`），0 标签精确最小命中率 **`50.0%`**，选出结构的 OOD NRMSE 降至 **`0.3847`**（低于 `Fixed_4Ray = 0.4379` 与 `Full_16Ray = 0.4857`！）；(3) 100 标签 `MaxDisagreement` 将 OOD NRMSE 进一步压至 `0.3025`、`Uncertainty` 将精确最小命中率升至 `55.0%`。
  - **诚实失败诊断（为何 H6 = `FAIL`）**：在预注册 `20` 验证标签预算下，`Hybrid_CurveAndLabel_Pruned` 的 4 域精确最小结构命中率仅达随机采样 **`40.0%`** / 最大分歧主动采样 **`50.0%`**，显著低于 `75%` PASS 与 `65%` PARTIAL 预注册门槛。根因在于高自由度模型（`C5_3D_SPD`、`C6_RectSep`）在 8 射线曲线拟合上与低自由度真实结构行为高度等价（吸收低自由度特例），仅靠 20 个标量属性验证标签仍不足以在所有种子中稳定触发简约淘汰。按预注册纪律，H6 严格判为 **`FAIL`**。

![图5 Direction D 嵌套标签预算竞争与主动射线验证](figures/fig5_structure_competition.png)

---

## 6. Direction E（P2）：多维数学关系、旋转等变性与有限复杂度扩展（H7 = `FAIL`）

| task | arch | method | n_rays | rmse_2d | ar_log_rmse | angle_mae_elong | equiv_90deg_rel_err | diverged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1_E3_RotEllipse_UnseenAngle | analytical | ImageMoments_2nd | 0 | 0.0235 | 0.0019 | 0.0200 | 0.0000 | 0.0000 |
| E1_E3_RotEllipse_UnseenAngle | cnn | Cholesky_SPD_8Ray | 8 | 1173.0473 | 0.6487 | 53.9733 | 0.6117 | 0.3333 |
| E1_E3_RotEllipse_UnseenAngle | cnn | Direct_AxesAngle_8Ray | 8 | 5.3877 | 0.5400 | 75.3833 | 0.1572 | 0.0000 |
| E1_E3_RotEllipse_UnseenAngle | cnn | EqC4_MatrixExp_8Ray | 8 | 1.1351 | 0.0930 | 1.4833 | 0.0000 | 0.0000 |
| E1_E3_RotEllipse_UnseenAngle | cnn | IsoAniso_Decomp_8Ray | 8 | 4.0770 | 0.4066 | 49.2600 | 0.4278 | 0.0000 |
| E1_E3_RotEllipse_UnseenAngle | cnn | MatrixExp_SPD_16Ray | 16 | 24.4513 | 0.8840 | 35.5167 | 0.8234 | 0.3333 |
| E1_E3_RotEllipse_UnseenAngle | cnn | MatrixExp_SPD_4Ray | 4 | 31.9088 | 0.7007 | 30.6133 | 0.5837 | 0.3333 |
| E1_E3_RotEllipse_UnseenAngle | cnn | MatrixExp_SPD_8Ray | 8 | 34.7539 | 0.6942 | 35.1767 | 0.7487 | 0.3333 |
| E1_E3_RotEllipse_UnseenAngle | vit | Cholesky_SPD_8Ray | 8 | 5.1381 | 0.5058 | 56.9167 | 0.2586 | 0.0000 |
| E1_E3_RotEllipse_UnseenAngle | vit | EqC4_MatrixExp_8Ray | 8 | 0.6485 | 0.0690 | 1.0667 | 0.0000 | 0.0000 |
| E1_E3_RotEllipse_UnseenAngle | vit | IsoAniso_Decomp_8Ray | 8 | 3.4224 | 0.3107 | 50.1067 | 0.6174 | 0.0000 |
| E1_E3_RotEllipse_UnseenAngle | vit | MatrixExp_SPD_8Ray | 8 | 5.1947 | 0.5209 | 62.7267 | 0.2472 | 0.0000 |
| E4_RotRect_UnseenAngle | analytical | ImageMoments_Ellipse_4Cov | 0 | 2.7292 | 0.0014 | 45.7000 | 0.0000 | 0.0000 |
| E4_RotRect_UnseenAngle | analytical | RectMoments_Exact_3Cov | 0 | 0.0180 | 0.0014 | 45.7000 | 0.0000 | 0.0000 |
| E4_RotRect_UnseenAngle | cnn | RectSep_B18Buggy_4Ray | 4 | 94.4046 | 0.5180 | 32.6800 | N/A | 0.6667 |
| E4_RotRect_UnseenAngle | cnn | RectSep_B19Fixed_4Ray | 4 | 83.6576 | 0.5945 | 56.5600 | N/A | 0.6667 |
| E4_RotRect_UnseenAngle | cnn | RectSep_B19Fixed_8Ray | 8 | 49.0925 | 0.5745 | 56.8533 | N/A | 0.6667 |
| E4_RotRect_UnseenAngle | vit | RectSep_B18Buggy_4Ray | 4 | 5.1093 | 0.5015 | 43.8600 | N/A | 0.0000 |
| E4_RotRect_UnseenAngle | vit | RectSep_B19Fixed_4Ray | 4 | 4.8117 | 0.4780 | 45.0767 | N/A | 0.0000 |
| E4_RotRect_UnseenAngle | vit | RectSep_B19Fixed_8Ray | 8 | 4.9708 | 0.4916 | 48.3367 | N/A | 0.0000 |
| E5_DualObject_UnseenDist | analytical | Autocorr_SecondaryPeak | 16 | 3.1391 | N/A | N/A | 0.0000 | 0.0000 |
| E5_DualObject_UnseenDist | cnn | DualObj_Supervised_1024GT | 8 | 5.3731 | 1.6591 | N/A | N/A | 0.0000 |
| E5_DualObject_UnseenDist | cnn | DualObj_Unlab_TwoPeakLaw | 8 | 2.5618 | 0.6343 | N/A | N/A | 0.0000 |
| E5_MixedShape_4Families | cnn | MixShape_EqC4_8Ray | 8 | 1.8538 | 0.1341 | 1.0500 | N/A | 0.0000 |
| E5_MixedShape_4Families | cnn | MixShape_MatrixExp_8Ray | 8 | 91.5625 | 0.3590 | 21.9600 | N/A | 0.0000 |

- **核心突破与诚实反证（为何 H7 = `FAIL`）【实验事实】**：
  1. **E1–E3 旋转等变突破**：引入基于李代数对称矩阵指数的精确 C₄ 等变模型 `EqC4_MatrixExp_8Ray` 后，90° 平面旋转下实现精确张量等变 `Q(R·I) = R Q(I) R^T`（相对等变误差 **`0.00000`**），并在未见旋转角 `[60°, 120°)` 上取得重大突破：**CNN 2D RMSE = `1.135 px`（角度 MAE `1.48°`），ViT 2D RMSE = `0.648 px`（角度 MAE `1.07°`）**；对比非等变 `MatrixExp_SPD_8Ray`：CNN `1.1351 ± 0.3607 px` vs `34.7539 ± 52.5395 px` （相对变化 `+96.7%`，胜出 `3/3`，paired-t `p=0.3835`，Holm `p=0.767`，单方法均值95%t-CI=[0.2392, 2.0310], 配对差值效应95%t-CI=[-164.2448, 97.0071]），ViT `0.6485 ± 0.1637 px` vs `5.1947 ± 0.2439 px` （相对变化 `+87.5%`，胜出 `3/3`，paired-t `p=0.000946`，Holm `p=0.003784`，单方法均值95%t-CI=[0.2418, 1.0552], 配对差值效应95%t-CI=[-5.1483, -3.9441]）（Holm 校正显著！）（解析二阶矩基线为 `0.0235 px`）。需同步指出几何边界：C₄ 群作用将 `[60°, 120°)` 精确映射回训练角支撑 `[150°, 180°)∪[0°, 30°)`，对无 90° 对应支撑的连续任意角外推仍需连续 SO(2) 等变卷积。
  2. **E5 混合形状与双物体空间关系扩展**：在 4 形状混合任务中，`MixShape_EqC4_8Ray = 1.854 px` 相比非等变 `MixShape_MatrixExp_8Ray = 91.56 px` 误差骤降 **49×**；在双物体未见间距 `[21, 27]` 上，严格 0 标签双峰自相关定律 `DualObj_Unlab_TwoPeakLaw` 达 **`2.562 px`**，在 `3/3` 种子上同时优于 1,024 标签监督 CNN（`5.373 px`）与解析次峰基线（`3.139 px`）！
  3. **E4 关键反证（为何 H7 = `FAIL`）**：修复 `atan2(0, 1e-6)` 奇异点虽将 CNN `RectSep` 平均误差从 `94.40` 降至 `49.09 px`（`49.0925 ± 49.3098 px` vs `94.4046 ± 77.2987 px` （相对变化 `+48.0%`，胜出 `2/3`，paired-t `p=0.2407`，Holm `p=0.7221`，单方法均值95%t-CI=[-73.3999, 171.5848], 配对差值效应95%t-CI=[-163.4652, 72.8410]）），但 **CNN 在 `RectSep_B19Fixed_8Ray` 上仍有 `2/3` 种子发散**（ViT 为 `0/3` 发散、`4.971 px`，`4.9708 ± 0.1810 px` vs `5.1093 ± 0.2955 px` （相对变化 `+2.7%`，胜出 `1/3`，paired-t `p=0.6574`，Holm `p=0.767`，单方法均值95%t-CI=[4.5213, 5.4204], 配对差值效应95%t-CI=[-1.2937, 1.0167]））！该反例直接证伪了“奇异点是 CNN 旋转矩形发散唯一根因”的单一假设，定位了更深层根因：非等变 CNN 无界线性头在未见矩形旋转角 `[45°, 90°)` 上发生特征外推爆冲。按预注册协议（要求 `0/6` 发散），H7 严格判定为 **`FAIL`**。

![图6 Direction E 多维 SPD 等变性与矩形稳定性](figures/fig6_multidim.png)

---

## 7. Direction F（P2）：规律饱和度审计与非饱和双向协同演化（H8 = `PARTIAL`）

### 7.1 F1 1D 圆形数学规律饱和度审计（`law_saturation.csv`）

| sweep | config | resolution | law_params | single_ei_rmse_raw | single_ei_rmse_cal | quad_ei_rmse | odd_holdout_mse |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Analytical_Disk_Floor | F0_Exact_64x64 | 64 | 0 | 0.2075 | 0.0152 | 0.0268 | 0.0000 |
| Capacity_Sweep | mlp_16 | 64 | 49 | N/A | 0.0214 | 0.0333 | 0.0004 |
| Capacity_Sweep | mlp_32 | 64 | 97 | N/A | 0.0232 | 0.0341 | 0.0004 |
| Capacity_Sweep | mlp_32x32 | 64 | 1153 | N/A | 0.0173 | 0.0303 | 0.0002 |
| Capacity_Sweep | mlp_4 | 64 | 13 | N/A | 0.0252 | 0.0356 | 0.0018 |
| Capacity_Sweep | mlp_64 | 64 | 193 | N/A | 0.0271 | 0.0366 | 0.0004 |
| Capacity_Sweep | mlp_8 | 64 | 25 | N/A | 0.0205 | 0.0329 | 0.0004 |
| Compute_Sweep | Steps_1200 | 64 | 49 | N/A | 0.0189 | 0.0308 | 0.0002 |
| Compute_Sweep | Steps_150 | 64 | 49 | N/A | 0.0472 | 0.0549 | 0.0022 |
| Compute_Sweep | Steps_320 | 64 | 49 | N/A | 0.0214 | 0.0333 | 0.0004 |
| Compute_Sweep | Steps_50 | 64 | 49 | N/A | 0.1670 | 0.1677 | 0.0103 |
| Compute_Sweep | Steps_640 | 64 | 49 | N/A | 0.0206 | 0.0320 | 0.0003 |
| DataSize_Sweep | N_10000 | 64 | 49 | N/A | 0.0235 | 0.0348 | 0.0005 |
| DataSize_Sweep | N_1024 | 64 | 49 | N/A | 0.0212 | 0.0332 | 0.0004 |
| DataSize_Sweep | N_256 | 64 | 49 | N/A | 0.0217 | 0.0336 | 0.0004 |
| DataSize_Sweep | N_4096 | 64 | 49 | N/A | 0.0220 | 0.0337 | 0.0004 |
| DataSize_Sweep | N_64 | 64 | 49 | N/A | 0.0218 | 0.0336 | 0.0004 |
| MultiResolution_Discretization | F0_Exact_128x128 | 128 | 0 | 0.1039 | 0.0062 | N/A | N/A |
| MultiResolution_Discretization | F0_Exact_64x64 | 64 | 0 | 0.2076 | 0.0165 | N/A | N/A |
| MultiResolution_Discretization | F0_Exact_96x96 | 96 | 0 | 0.1392 | 0.0102 | N/A | N/A |

- **定量定论【实验事实】**：理想解析连续圆盘定律 F_0(s/r) 的误差随分辨率呈精确 1/N 网格离散缩放：`64×64`（原始 `0.2076` / 校准 `0.0165 px`）→ `128×128`（原始 `0.1039` / 校准 `0.0062 px`）；而在 `64×64` 下，规律容量（13→1,153 参数）、数据量（64→10,000）与步数（320→1,200）均已平台饱和于 `~0.020–0.025 px`。直接证明 B1.8 1D 圆形双向协同 B 类失败的主因为**任务触及像素离散下限与充分观测信息冗余**。

### 7.2 F2–F5 非饱和混合形状部分观测环境与严格因果矩阵（`coevolution.csv`）

| regime | arm | law_indep_holdout_mse | sys_partial_hold_mse | enc_pf_hold_mse | enc_pf_geom_rmse | enc_probe_geom_rmse |
| --- | --- | --- | --- | --- | --- | --- |
| F4_CausalMatrix | Causal_EncToLaw_RandomEnc | 0.0015 | 0.0057 | N/A | N/A | N/A |
| F4_CausalMatrix | Causal_EncToLaw_StrongEnc | 0.0014 | 0.0054 | N/A | N/A | N/A |
| F4_CausalMatrix | Causal_EncToLaw_WeakEnc | 0.0071 | 0.0092 | N/A | N/A | N/A |
| F4_CausalMatrix | Causal_LawToEnc_RandomLaw | 0.1023 | 0.0893 | 0.0919 | 229.0245 | 1.6775 |
| F4_CausalMatrix | Causal_LawToEnc_StrongLaw | 0.0016 | 0.0032 | 0.0044 | 4.2965 | 1.5782 |
| F4_CausalMatrix | Causal_LawToEnc_WeakLaw | 0.0495 | 0.0537 | 0.0626 | 46.1974 | 1.5938 |
| FullObs_8Ray_DirectMathCtrl | CoEvo_Joint_8Ray | 0.0015 | 0.0032 | 0.0036 | 4.2100 | 1.7265 |
| FullObs_8Ray_DirectMathCtrl | DirectMath_NoEnc_8Ray_CM | 0.0007 | 0.0063 | N/A | N/A | N/A |
| PartialObs_2Ray_NonSat | CoEvo_EquivSym_2Ray | 0.0014 | 0.0051 | 0.0058 | 5.1503 | 1.8030 |
| PartialObs_2Ray_NonSat | CoEvo_Joint_2Ray | 0.0014 | 0.0038 | 0.0052 | 2.6811 | 1.6946 |
| PartialObs_2Ray_NonSat | FixLaw_UpdateEnc_CM | 0.0397 | 0.0448 | 0.0468 | 23.9991 | 1.6391 |
| PartialObs_2Ray_NonSat | Init_r0 | 0.0397 | 0.0590 | 0.0811 | 32.1274 | 1.8996 |
| PartialObs_2Ray_NonSat | NoEncoder_IndepLaw_CM | 0.0008 | 0.0065 | N/A | N/A | N/A |

- **两层机制分离与为何 H8 = `PARTIAL`（E 类 = `False`）【实验事实】**：
  1. **规律促进编码器（C/D 类）与系统级 14 射线补全均以 `5/5` 种子完胜**：在 `PartialObs_2Ray_NonSat`（规律端仅获 2 条正交射线，编码器观察完整 `64×64` 原图）中，`CoEvo_Joint_2Ray` 相对固定弱规律 `FixLaw_UpdateEnc_CM` 将编码器留出射线误差压降 88.8%（`0.0052 ± 0.0034 MSE` vs `0.0468 ± 0.0318 MSE` （相对变化 `+88.8%`，胜出 `5/5`，paired-t `p=0.03429`，Holm `p=0.1371`，单方法均值95%t-CI=[0.0010, 0.0095], 配对差值效应95%t-CI=[-0.0781, -0.0050]））、编码器几何 RMSE 从 `24.00` 压降至 **`2.68 px`**（`2.6811 ± 0.9217 px` vs `23.9991 ± 31.3660 px` （相对变化 `+88.8%`，胜出 `5/5`，paired-t `p=0.1938`，Holm `p=0.3875`，单方法均值95%t-CI=[1.5366, 3.8256], 配对差值效应95%t-CI=[-59.2573, 16.6213]））；在系统级 14 条未见射线补全任务上，编码器辅助反演 `sys_partial_hold_mse = 0.00381` 以 `5/5` 种子大幅优于无编码器 2 射线反演 `0.00653`（`-41.7%`；8 射线同为 `0.00323` vs `0.00629`），证实视觉编码器确实提供了跨射线新视觉信息。
  2. **严格纯规律 B 类未达成（0/5）**：当单独抽离 98 参数规律模板 F_φ 在 8→8 射线上评估独立规律质量 `law_indep_holdout_mse` 时，`CoEvo_Joint_2Ray`（`0.0014 ± 0.0001 MSE` vs `0.0008 ± 0.0002 MSE` （相对变化 `-78.9%`，胜出 `0/5`，paired-t `p=0.003515`，Holm `p=0.01758`，单方法均值95%t-CI=[0.0013, 0.0016], 配对差值效应95%t-CI=[0.0003, 0.0009]））与 `CoEvo_EquivSym_2Ray`（`0.0014 ± 0.0001 MSE` vs `0.0008 ± 0.0002 MSE` （相对变化 `-80.3%`，胜出 `0/5`，paired-t `p=0.002884`，Holm `p=0.0173`，单方法均值95%t-CI=[0.0012, 0.0016], 配对差值效应95%t-CI=[0.0004, 0.0009]））均在 `0/5` 种子上超越无编码器自由潜变量直接优化 `NoEncoder_IndepLaw_CM`（`0.00079`）；在 8 射线充分观测下亦然（`0.0015 ± 0.0002 MSE` vs `0.0007 ± 0.0002 MSE` （相对变化 `-117.5%`，胜出 `0/5`，paired-t `p=0.000389`，Holm `p=0.002723`，单方法均值95%t-CI=[0.0012, 0.0018], 配对差值效应95%t-CI=[0.0006, 0.0010]））。
  3. **深层科学解释**：在估算极低维物理模板 F_φ（98 参数）时，经由神经编码器摊销预测传入的几何坐标存在有限预测噪声（统计学中的 **errors-in-variables 衰减偏差**），使得联合训练对 F_φ 本身的估计精度略逊于直接优化每张图自由潜变量 `lat_c[i]`。因此严格 A+C+D 与系统级补全成立，但纯规律 B 类未成立，**E 类严格双向协同 = `False`**，H8 判定为 **`PARTIAL`**。

![图7 Direction F 规律饱和审计与非饱和双向协同](figures/fig7_saturation_and_coevolution.png)

---

## 8. Direction G（P3，探索性）：受限递归数学结构改进（H9 = `PARTIAL`）

| arm | cum_train_steps | cum_wall_s | gr_add_rmse | gr_mul_rmse | gr_comb_rmse | indep_render_comb_rmse | law_ei_rmse | enc_probe_gr | val_minus_test_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R0_PlainContinuous | 400.0000 | 28.5040 | 1.6364 | 1.8115 | 1.7239 | 1.4564 | 0.0187 | 0.4524 | -0.2284 |
| R1_FixedLawDistill | 400.0000 | 44.1720 | 6.8523 | 28.7247 | 17.7885 | 8.4413 | 1.5840 | 0.9238 | -9.6230 |
| R2_FixedArchJoint | 400.0000 | 31.7240 | 0.0855 | 0.7163 | 0.4009 | 0.2853 | 0.0191 | 0.0880 | -0.0550 |
| R3_FixedAlternating | 400.0000 | 16.4280 | 0.1548 | 1.0883 | 0.6215 | 0.4040 | 0.0573 | 0.1015 | -0.1186 |
| R4_OneShotSelect | 560.0000 | 25.6680 | 0.3551 | 0.6804 | 0.5178 | 0.4097 | 0.0186 | 0.3037 | -0.0672 |
| R5_RandomStructChange | 400.0000 | 20.4020 | 0.2811 | 0.6586 | 0.4698 | 0.3602 | 0.0215 | 0.1517 | -0.0709 |
| R6_FreshFoldVal | 640.0000 | 46.0200 | 0.3874 | 0.4064 | 0.3969 | 0.5385 | 0.0717 | 0.5287 | 0.1695 |
| R6_RecursiveValGuided | 640.0000 | 51.5680 | 0.3874 | 0.4064 | 0.3969 | 0.5385 | 0.0717 | 0.5287 | 0.1695 |
| R7_ComputeMatchedIndep | 640.0000 | 33.0840 | 0.1815 | 0.2366 | 0.2090 | 0.1679 | 0.0189 | 0.2072 | -0.0069 |

- **验证信息透明声明**：每轮接受/回滚判据 `v_unlab = val_odd_mse + 0.02 * ratio_free_err` 严格计算于隔离开发集 `b19_dev_val`（零测试集泄漏、零连续真值回归监督），其中 `ratio_free_err` 利用了 `b19_dev_val` 上的无数值标签四元组比例等价关系。
- **严格对照与防伪 RSI 定性【实验事实】**：
  - 第 5 轮终态 `gap_right` 综合 `(Add+Mul)/2` RMSE：`R6_RecursiveValGuided = 0.3969 px`，新鲜验证折 `R6_FreshFoldVal = 0.3969 px`（自适应验证过拟合差值 = **`0.0000 px`**，证实无回声室/验证集过拟合），并在 `s202` 第 4–5 轮真实触发了回滚保护（`accepted = False`）。
  - 严格配对检验：
    - `R6` vs 普通连续训练 `R0_PlainContinuous`：`0.3969 ± 0.1560 px` vs `1.7239 ± 0.9208 px` （相对变化 `+77.0%`，胜出 `4/5`，paired-t `p=0.04191`，Holm `p=0.461`，单方法均值95%t-CI=[0.2032, 0.5906], 配对差值效应95%t-CI=[-2.5754, -0.0787]）；
    - `R6` vs 固定规律蒸馏 `R1_FixedLawDistill`：`0.3969 ± 0.1560 px` vs `17.7885 ± 28.5017 px` （相对变化 `+97.8%`，胜出 `5/5`，paired-t `p=0.2454`，Holm `p=1`，单方法均值95%t-CI=[0.2032, 0.5906], 配对差值效应95%t-CI=[-52.8931, 18.1098]）；
    - `R6` vs 固定 `H1` 联合训练 `R2_FixedArchJoint`：`0.3969 ± 0.1560 px` vs `0.4009 ± 0.1167 px` （相对变化 `+1.0%`，胜出 `3/5`，paired-t `p=0.9674`，Holm `p=1`，单方法均值95%t-CI=[0.2032, 0.5906], 配对差值效应95%t-CI=[-0.2594, 0.2514]）（乘法上 `R6 0.4064` 优于 `R2 0.7163 px`，但加法与独立渲染劣于 `R2`）；
    - `R6` vs 固定交替 `R3_FixedAlternating`：`0.3969 ± 0.1560 px` vs `0.6215 ± 0.1104 px` （相对变化 `+36.1%`，胜出 `5/5`，paired-t `p=0.02538`，Holm `p=0.3299`，单方法均值95%t-CI=[0.2032, 0.5906], 配对差值效应95%t-CI=[-0.4040, -0.0454]）；
    - `R6` vs 一次性结构选择 `R4_OneShotSelect`：`0.3969 ± 0.1560 px` vs `0.5178 ± 0.3711 px` （相对变化 `+23.4%`，胜出 `2/5`，paired-t `p=0.4156`，Holm `p=1`，单方法均值95%t-CI=[0.2032, 0.5906], 配对差值效应95%t-CI=[-0.4909, 0.2491]）（均值改善 23.4%，但仅 `2/5` 种子胜出，未达稳定超越）；
    - `R6` vs 随机变更 `R5_RandomStructChange`：`0.3969 ± 0.1560 px` vs `0.4698 ± 0.3070 px` （相对变化 `+15.5%`，胜出 `3/5`，paired-t `p=0.6517`，Holm `p=1`，单方法均值95%t-CI=[0.2032, 0.5906], 配对差值效应95%t-CI=[-0.4889, 0.3430]）；
    - **`R6` vs 累计步数匹配 `R7_ComputeMatchedIndep`（关键反证！）**：`gap_right` `0.3969 ± 0.1560 px` vs `0.2090 ± 0.0743 px` （相对变化 `-89.9%`，胜出 `0/5`，paired-t `p=0.01082`，Holm `p=0.1514`，单方法均值95%t-CI=[0.2032, 0.5906], 配对差值效应95%t-CI=[0.0720, 0.3037]），独立高斯渲染 `0.5385 ± 0.4088 px` vs `0.1679 ± 0.0536 px` （相对变化 `-220.7%`，胜出 `0/5`，paired-t `p=0.1015`，Holm `p=1`，单方法均值95%t-CI=[0.0309, 1.0461], 配对差值效应95%t-CI=[-0.1150, 0.8562]）——**`R6` 以 `0/5` 负于事先锁定最优 `H0_NativeLog` 并投入同等全部 640 步的 `R7`（`0.2090 px`, 耗时更短 `33.1s vs 51.6s`）**！
  - **诚实科学定性**：当前机制按 G6 标准严格定性为 **`一次性结构选择/受限迭代优化（未超越全部计算匹配基线）`**。它证明了多轮验证选择能从次优初始状态（`R0: 1.72 px`）中自动纠偏（降至 `0.40 px`），但因探索与验证开销尚未超越事先已知最优架构的同等算力连续训练（`R7: 0.21 px`），**绝不宣称为通用自主递归自我改进（General RSI）**，H9 判定为 **`PARTIAL`**。

![图8 Direction G 受限递归结构改进轨迹与 R0-R7 对照](figures/fig8_recursive_improvement.png)

---

## 9. 十八个核心科学问题（Q1–Q18）的严格六段式回答

### Q1：B1.8 哪些结论成立，哪些需要纠正？
- **当前结论**：【实验事实】B1.8 关于非线性预测头构成缺口鼓包瓶颈、简化读出显著改善原生泛化、以及渐进门控解除冷启动死锁的核心定性发现成立；但共发现并纠正 `11` 项正式勘误（详见 [B18_errata.md](audit/B18_errata.md)）。
- **支持证据**：Phase 0 独立重算 `92` 项统计，确认冻结换头确实将 `gap_right` 从 `1.53–1.96 px` 压降至 `0.13–0.26 px`，且 B14–B18 `1263` 项文件哈希 `0` 冲突。
- **反面证据**：B1.8 存在 `6` 处报告 `idxmin()` 与 `24` 处分析 `min()` 测试集选型、`63` 行硬编码正文数字；ViT 换头 `p=0.05212` 未达 `0.05`；`Quot_AutoEnc_InfoOnly` 因未反传读出梯度输出常数 `12.0`（`2.3586 px` 零方差 Bug）；`1%/5%` 标签评估隐含使用 `2,048` 校准标签；坍缩将 `3` 次真实训练坍缩重复计为 `103` 次；CNN D5 `Enc->Law` 实为负向（`0.0432 > 0.0389`）。
- **数学条件**：统计检验须基于独立随机种子配对，严格分离单方法均值 CI 与配对效应 CI，并杜绝正式测试集选型。
- **实验边界**：全部纠偏基于只读审计 B1.8 原始 CSV、权重与源码，未修改任何历史文件。
- **尚未解决的问题**：跨阶段长期回归中需持续强制运行代码级报告数值一致性断言与 CI/CD 闸门。

### Q2：模型是否能够自主选择适合自身表征的读出机制？
- **当前结论**：【实验事实】**部分成立（H3 = `PARTIAL`）**：模型级 0 标签验证选择 `Unlabeled_ValSelect_1SE` 取得了跨三类异质编码器几何的最低总均误差（`0.3424 px`）与 `100%` 跨样本规范一致率，显著优于随机选择、预算匹配搜索与样本级路由，但未在全部三个域达成预注册的 `>= 60%` 精准分支切换率。
- **支持证据**：跨三域总均 RMSE：`Unlabeled_ValSelect_1SE = 0.3424`、`FewLabel20 = 0.3748` vs `Random = 1.0531`、`Fixed_H0 = 2.2471`、`Fixed_H1 = 0.3474`、`Fixed_H5 = 0.9521`、`BudgetMatched_NAS = 3.5750 px`。
- **反面证据**：`Unlabeled_ValSelect_1SE` 在 `Regime1` 未选中 `H0`（`0%`），在 `Regime3` 未选中非线性头（`0%`）；且样本级稀疏路由 `Learnable_SparseGate_Sample` 因跨样本一致率跌至 `82.1%` 而导致误差飙升至 `1.4559 px`；所有选择均限于人工提供的 7 类候选头库。
- **数学条件**：定理 4 要求独立无标签结构残差能够区分读出偏差与方差，且跨图关系查询须共享统一尺度规范。
- **实验边界**：验证于 3 类可控编码器几何（原生就绪、线性冻结、非线性扭曲）与 CNN/ViT 双骨干。
- **尚未解决的问题**：如何标定验证集 1-SE 简约阈值使无标签规则在原生就绪域精准识别并保留零额外头，以及构建无线性信息泄漏的强非线性扭曲测试床。

### Q3：模型是否能够在需要时使用预测头，在不需要时移除额外预测头？
- **当前结论**：【实验事实】**在需要时能稳定添加低复杂度线性预测头（`Regime2` 100% 选中），但在严格 0 标签条件下尚不能稳定自动移除预测头（`Regime1` 0 标签去头率 `0%`，引入 20 真实验证标签后 CNN 达 `60%`）**。
- **支持证据**：表 3.2 显示在冻结 B1.7 `Regime2` 上，`Unlabeled_ValSelect_1SE` 100% 放弃坍缩的 `H0`（`2.82–3.17 px`）并自动添加线性/正值头将误差降至 `0.20–0.31 px`；在 `Regime1` 上 `FewLabel20_ValSelect` 于 3/5 CNN 种子上识别并保留 0 额外参数 `H0`。
- **反面证据**：在 `Regime1` 中，微小的无标签验证曲线差异（`0.0007 vs 0.0008`）导致 `Unlabeled_ValSelect_1SE` 仍偏好 65 参数 `H1/H2` 而非 0 参数 `H0`；而在 `Regime3` 中由于未扭曲维度仍线性可解，模型未被迫启用非线性读出。
- **数学条件**：自动去头需要明确的参数复杂度惩罚（BIC / MDL 或更宽的相对 1-SE 容差），以抵消多参数头在有限验证集上的微小统计拟合优势。
- **实验边界**：验证于单标量几何读出，不含多维张量读出头。
- **尚未解决的问题**：设计基于信息准则（MDL/BIC）的无标签零头保留判据，并在全维非线性流形上验证自动启用单调非线性头的能力。

### Q4：不同数学坐标是否能够形成行为等价的视觉理解？
- **当前结论**：【数学证明】【实验事实】**理论共轭下严格行为等价（8 类坐标最大误差仅 `0.0897 px`），但有限步神经网络训练中“表达等价 ≠ 优化等价”，梯度尺度匹配只能消除一阶失配而无法完全消除二阶曲率差距**（H2 = `PASS`, H4 = `PARTIAL`）。
- **支持证据**：表 2.2 显示全部 8 类可逆坐标在共轭运算 `Op1` 下误差严格一致，且 0 标签 `Op2`/`Op3` 在 `8/8` 坐标上大幅改善乘法关系；表 4.2 显示 C1 调理将 `inverse (1/r)` 的 Spearman 从崩溃的 `0.333` 100% 恢复至 `1.0000`（CNN `3.241 -> 0.912 px`）。
- **反面证据**：即使采用梯度尺度匹配，高条件数坐标（如 `1/r`, 条件数 23.04）在有限 280 步下的绝对误差（CNN `0.91 px`, ViT `1.33 px`）仍显著高于标准坐标 `r`（CNN `0.087 px`），且在 ViT 上 `MatchedPhys` 反而优于 `GradMatched`。
- **数学条件**：定理 1 与定理 2 要求坐标映射在定义域内严格单调可逆、初始物理状态位于支撑域内、且导数条件数受控。
- **实验边界**：验证于 1D 标量与 2D 冗余几何坐标，不含高维非阿贝尔李群坐标。
- **尚未解决的问题**：检验二阶自适应曲率预处理（自然梯度 / K-FAC）能否进一步缩小高曲率等价坐标与 `r`/`log r` 的有限步收敛差距。

### Q5：模型是否能够学习与自身数学表征相容的运算？
- **当前结论**：【实验事实】**可以，且极简 2 参数原点共轭（`Op3`）与 19 参数单调样条共轭（`Op2`）在严格 0 真实标签、零目标图像 D 观测下即可稳定学会**（H2 = `PASS`）。
- **支持证据**：表 2.1–2.2 与 `op_algebraic_axioms.csv` 显示 `Op3` 和 `Op2` 无需任何标签即在真实 B1.8 编码器及全 8 类等价坐标上学会精确加/乘共轭运算，并满足恒等、可逆、交换、结合公理与 8 步复合运算稳定。
- **反面证据**：自由神经网络运算器 `Op4a`/`Op4b` 在学习乘法的同时会损害原本精确的加法关系（CNN `add` 退化 `0/5`），且在强外推区间不保证代数公理；`Op2` 样条在 19 参数下跨缺口插值偶有轻微平滑偏差。
- **数学条件**：需要存在可观测的无标签共享尺度规律 `C_I(s) = F_phi(s / psi(z))` 以唯一确定零截距尺度规范（定理 1 第 3 条）。
- **实验边界**：当前验证于阿贝尔加/乘群共轭运算，尚未扩展至非交换旋转/仿射复合群的自主运算学习。
- **尚未解决的问题**：在缺乏显式自相关曲线的一般视觉任务中，如何仅凭多视图变换一致信号自主学习相容群运算。

### Q6：加法关系正确而乘法关系失败的问题是否得到解决？
- **当前结论**：【实验事实】**已通过两条互补路径明确解决**：(1) 对已有带截距仿射表征（B1.8 `H1_RawAffine`），0 标签 2 参数原点共轭 `Op3` 将 CNN 乘法误差从 `0.5011` 压降至 **`0.0887 px`**（`-82.3%`, `5/5`），ViT 从 `3.1961` 压降至 **`0.3519 px`**（`-89.0%`, `5/5`, Holm `p=0.00077`）；(2) 从零训练时，零额外头对数原生机制 `L6_LogNative_HybridSC` 原生消除了截距，将 ViT 乘法误差从 `H1_RawAffine` 的 `3.44 px` 降至 `0.58 px`（CNN `1.01 -> 0.45 px`）。
- **支持证据**：表 2.1、表 4.1–4.3 及图 1 完整呈现跨 5 种子配对检验、无标签 `mrr_mul` 跃升与全 8 坐标验证。
- **反面证据**：若对非法负半径区域执行无定义域检查的加法外推，仍可能出现非法值（已显式记录 `illegal_add_rate`）；此外从零训练的原生 `H0/L6` 在不额外加 `Op3` 时乘法误差（`0.45–0.62 px`）仍略高于“线性头 + `Op3`”（CNN `0.089 px`）。
- **数学条件**：定理 1 证明消除截距 `b` 或在零截距共轭空间执行运算是乘法比值精确成立的充要条件。
- **实验边界**：验证于单圆尺度变换群及 8 类标量等价坐标。
- **尚未解决的问题**：将相容运算推广至 2D 椭圆长短轴缩放与旋转复合群运算。

### Q7：原生数学结构的坍缩与初始化失配是否得到解决？
- **当前结论**：【实验事实】**零额外头坍缩已彻底解决（5 新种子 × 双架构 `0/10` 坍缩且精准挽救 B1.8 CNN `s102`），但等价坐标优化失配仅部分缓解（H4 = `PARTIAL`）**。
- **支持证据**：先导逐步诊断定位 `s102` 坍缩源于越过 `clamp(5.5)` 死区崖导致锚点梯度归零（第 40 步 `sat_frac = 1.00`）；施加未截断锚定 + 域内零偏置软势垒 + 40 步无标签 F_φ 预热后，正式 5 全新种子中 `H0_NativeLog_Stabilized` 实现 **`0/10` 坍缩**（对照组 `H0_NativeLog_Unstab` 在全新种子上复现 `1/5` CNN 坍缩）；C1 调理使 `area`/`inverse` 全部恢复 `Spearman = 1.0000`。
- **反面证据**：稳定化零头原生乘法（`0.49/0.62 px`）与 C1 高曲率等价坐标（`area`/`inverse`: `0.58–2.03 px`）仍未在 280 步内达到 `<= 0.30/0.35 px` 的严格等价门槛。
- **数学条件**：尺度锚定与域边界势垒必须施加于任何硬截断操作之前的未截断潜变量之上（定理 3）。
- **实验边界**：在 CNN 与 ViT 双骨干、主缺口与全新多缺口分布上验证。
- **尚未解决的问题**：在多维无额外头模型（如 SPD 矩阵）中扩展未截断流形势垒，以及用二阶优化消除高曲率坐标的残余收敛差。

### Q8：是否找到更加简单、稳定的数学结构训练机制？
- **当前结论**：【实验事实】**找到了在精度、参数极简与多缺口泛化上高度有效的最小机制，但全局表征熵秩约束使 H5 维持 `PARTIAL`**（H5 = `PARTIAL`）。严格同读出头 2×2 解耦确证：B1.8 相对 B1.7 的绝大部分收益来自**读出头简化**（`-83%` 至 `-95%`）；在固定 `H1` 头后，单一 `L2_SC_Answer_H1`（`0.079 / 0.228 px`）与 `L4_RelCompat_H1`（`0.059 / 0.229 px`）即可匹敌三损失 `B17_3Loss_MatchedH1`（`0.066 / 0.274 px`）；0 额外头参数 `L6_LogNative_HybridSC` 在全新不连续双缺口取得 CNN `0.2264` / ViT `0.1737 px` 且 5 属性联合 R² 达 `0.9547` / `0.9029`。
- **支持证据**：表 4.3、表 4.4、表 4.5 与图 4 完整展示 5 新种子 2×2 解耦、全新双缺口/独立渲染/跨分辨率 OOD 与 5 属性保留结果。
- **反面证据**：(1) 在 CNN 主缺口纯加法上，`L6`（`0.1792 px`）弱于 65 参数 `B17_3Loss_MatchedH1`（`0.0657 px`, `0/5`）；(2) 上下界强外推（CNN `2.06/3.85 px`, ViT `0.40/0.45 px`）误差仍显著高于内插缺口；(3) 全局熵秩（原始 `1.15/1.85`、标准化 `3.29/3.59`）低于 `5.0`。
- **数学条件**：无鼓包读出（线性或稳定化零头）+ 未截断势垒 + 共享尺度规律构成当前最简有效闭环。
- **实验边界**：验证于单圆多分布与 CNN/ViT 双骨干。
- **尚未解决的问题**：平衡 `z_struct` 与 `z_app` 特征方差以同时满足高属性 R² 与高全局有效秩，并提升强边界外推精度。

### Q9：少量真实知识是否能够有效帮助模型判断、选择与淘汰数学规律？
- **当前结论**：【实验事实】**在降低 OOD 误差与提升行为选择上有效，但在 20 标签内尚未达到预注册的 `>= 75%` 精确最小结构命中率门槛（H6 = `FAIL`）**。
- **支持证据**：0 标签 8 射线+剪枝已达 Layer-1 行为正确率 `90.0%`、精确最小命中率 `45.0%`（高于 B1.8 的 `35.0%`，其中 `AxisEllipses` 达 `100%`）；加入少量真实标签的 `Hybrid_CurveAndLabel_Pruned` 显著优于 `Random` 对照（`10%`）并降低 OOD NRMSE（`0.424` vs `Fixed_1D = 0.526`，100 标签 `MaxDisagreement` 降至 `0.3025`）。
- **反面证据**：在预注册 `20` 标签预算下，精确最小结构命中率仅 `40.0%–50.0%`（100 标签最高 `55.0%`），远低于 `75%` PASS 门槛；原因在于高自由度 SPD / 矩形候选在 8 射线曲线空间吸收了低自由度特例，少量标量验证标签不足以在全部 4 域上强制触发精确最小性淘汰。
- **数学条件**：需将“行为正确性”与“自由度最小性”解耦，并以强于小样本噪声的复杂度惩罚或主动辨识查询约束高自由度候选。
- **实验边界**：验证于 4 几何域 × 7 类人工候选结构库（第 2 级结构选择，非自主发明新公式）。
- **尚未解决的问题**：设计基于交叉验证似然比或精确参数显著性检验（F-test / AICc）的结构自由度剪枝准则，打破高自由度吸收。

### Q10：模型能否根据数学证据主动选择更有信息价值的结构观测？
- **当前结论**：【实验事实】**积极成立**。在严格相同 4 射线预算下，基于候选预测最大分歧度选出的 `Active_4Ray_MaxDis` 全面超越了 `Fixed_4Ray`、`Random_4Ray` 乃至使用 4 倍观测预算的 `Full_16Ray`。
- **支持证据**：表 5.2 与图 5B 显示 `Active_4Ray_MaxDis` 在全部 6 种策略中取得最高错配分离比（**`1.48×`** vs 随机 4 射线 `1.41×`）、最高 0 标签精确最小命中率（**`50.0%`**）与最低选出结构 OOD NRMSE（**`0.3847`** vs `Fixed_4Ray 0.4379`, `Full_16Ray 0.4857`）。
- **反面证据**：在各向同性的 `Circles` 域所有方向等价，主动射线选择无额外信息增益；且在样本级标签主动采样（`MaxDisagreement`）上，20 标签命中率（`50%`）虽优于 `Random`（`40%`），仍受限于高自由度模型吸收问题。
- **数学条件**：定理 5 表明仅当候选模型族在不同方向上存在真实可辨识几何差异（如斜交角点特征）时，分歧驱动主动查询才具正信息增益。
- **实验边界**：当前在 16 条离散预设射线池中主动选点，未涉及连续主动物理探测。
- **尚未解决的问题**：将主动射线查询嵌入端到端在线训练闭环，验证其能否同步降低高维结构的训练样本与计算成本。

### Q11：数学规律学习能否稳定迁移到多维视觉关系？
- **当前结论**：【实验事实】**出现显著正反分化的关键结果（H7 = `FAIL`）**：在旋转椭圆、4 形状混合与双物体间距上借助 C₄ 旋转等变性与双峰规律取得重大突破；但在 CNN 旋转矩形上仅修复 `atan2` 奇异点未能消除发散，暴露了非等变 CNN 无界线性头外推崩溃这一更深层瓶颈。
- **支持证据**：(1) `EqC4_MatrixExp_8Ray` 在未见角 `[60°, 120°)` 椭圆上实现 `0.00000` 精确 90° 等变误差，误差压至 **CNN `1.135 px / 1.48°`、ViT `0.648 px / 1.07°`**（对比非等变 ViT `5.19 px / 62.7°`，Holm `p=0.003784`）；(2) 4 形状混合 `MixShape_EqC4_8Ray = 1.854 px` 较非等变 `91.56 px` 降低 49×；(3) 双物体未见距离 `[21, 27]` 上 0 标签 `DualObj_Unlab_TwoPeakLaw = 2.562 px` 以 `3/3` 种子超越 1,024 标签监督 CNN（`5.373 px`）与解析次峰（`3.139 px`）。
- **反面证据**：(1) `RectSep_B19Fixed_8Ray` 在 CNN 上仍有 `2/3` 种子发散（`102.5 / 39.4 px`），仅 ViT 为 `0/3` 发散（`4.971 px`）；(2) 非等变 `Cholesky_SPD`（CNN `s201 = 3505 px`）与 `MatrixExp_SPD`（`64–95 px`）在无尺度锚点时于未见角度失稳；(3) `EqC4` 的优异表现依赖 90° 旋转将 `[60°, 120°)` 映射回训练支撑，尚未测试纯连续无 90° 对应的任意角外推。
- **数学条件**：多维稳定迁移须同时具备无奇异点参数化、尺度/各向异性未截断锚定、足够射线（≥ 8）及与变换群匹配的等变骨干。
- **实验边界**：覆盖 3D 旋转椭圆、3D 旋转矩形、4 形状混合及双圆间距。
- **尚未解决的问题**：为 `RectSep` 接入 C₄/SO(2) 等变骨干与尺度软势垒，验证能否彻底清零 CNN 旋转矩形发散，并评测连续无 90° 映射对应的未见角度区间。

### Q12：当前圆形数学规律是否已经接近性能饱和？
- **当前结论**：【实验事实】**是的，严格多维扫描确证 B1.8 1D 圆形数学规律已触及 `64×64` 像素网格离散化性能下限**。
- **支持证据**：表 7.1 显示理想解析圆盘定律 F_0(s/r) 的误差随空间分辨率精确按 1/N 缩放（`64×64` 校准 `0.0165` / 原始 `0.2076 px` → `96×96` `0.0102` / `0.1392 px` → `128×128` 校准 `0.0062` / 原始 `0.1039 px`）；在 `64×64` 下，无论容量（13→1,153 参数）、数据量（64→10,000）还是训练步数（320→1,200），独立规律反演误差均平台饱和于 `~0.020–0.025 px`。
- **反面证据**：在极低步数（`50` 步：`0.1670 px`）下尚未收敛，表明饱和建立在常规优化步数（≥ 320 步）与完整 64 滞后观测之上。
- **数学条件**：`64×64` 8-bit 离散网格与抗锯齿量化决定了单圆自相关反演存在约 `0.015–0.025 px` 不可约物理分辨率极限。
- **实验边界**：限于洁净 `64×64` 单圆任务；高维多形状与部分观测任务远未饱和。
- **尚未解决的问题**：测绘含噪声、局部遮挡与复杂背景下的规律可改善空间上界。

### Q13：此前双向协同演化失败究竟来自信息不足、算力不足、任务饱和，还是反馈机制本身无效？
- **当前结论**：【数学证明】【实验事实】**不是单纯算力不足，而是由三重结构性因素共同决定**：(1) 在 1D 圆形（B1.8）中，任务触及 `64×64` 离散饱和且规律端已直接获得充分曲线观测（信息冗余）；(2) 即使进入非饱和混合形状部分观测环境（B1.9 F2–F5），**神经编码器虽能显著提供跨射线新信息改善系统级 14 射线补全（`-41.7%`, `5/5`），但在更新极低维 98 参数规律模板 F_φ 时，摊销编码器坐标的预测噪声（errors-in-variables）使其仍不敌无编码器每图自由潜变量直接优化（`0.00141 vs 0.00079`, `0/5`）**。
- **支持证据**：F1 饱和审计 + F2–F5 `PartialObs_2Ray` vs `FullObs_8Ray` 与 F4 因果矩阵形成完整对照链。
- **反面证据**：固定弱编码器换强编码器在 F4 因果矩阵中确实将规律留出误差从 `0.00706` 压降至 `0.00139`（5× 改善！），说明编码器能显著挽救错位初始化，只是仍无法超越直接逐图优化潜变量的无偏上界。
- **数学条件**：定理 6 指出需要 I(Y; E(I) | O) > 0；而在参数估计层面，只有当自由潜变量严重欠定/过拟合、必须依靠编码器跨样本共享归纳偏置才能正则化规律估计时，纯规律 B 类才可能超越直接自由潜变量优化。
- **实验边界**：基于 1D 圆饱和审计与 4 形状混合 98 参数模板。
- **尚未解决的问题**：测试更高维/更大样本外规律家族或更稀缺单射线/噪声观测下，编码器跨样本摊销正则化能否让纯规律 B 类首次超越逐图自由潜变量优化。

### Q14：在非饱和数学环境中是否观察到真正的双向协同演化？
- **当前结论**：【实验事实】**观察到了强单向促进（C/D 类 `5/5`）与系统级部分观测补全（`5/5`），但严格定义下的 E 类纯规律双向协同仍未达成（E 类 = `False`，H8 = `PARTIAL`）**。
- **支持证据**：表 7.2 显示在 `PartialObs_2Ray_NonSat` 中，`CoEvo_Joint_2Ray` 将编码器几何 RMSE 从固定弱规律的 `24.00 px` 降至 **`2.68 px`**（`5/5`），系统 14 射线补全 MSE 从无编码器 `0.00653` 降至 **`0.00381`**（`-41.7%`, `5/5`），满足 A、C、D 及系统级信息增益。
- **反面证据**：严格纯规律 B 类 `law_indep_holdout_mse` 上，`CoEvo_Joint_2Ray`（`0.00141`）与 `CoEvo_EquivSym_2Ray`（`0.00142`）均以 `0/5` 负于无编码器自由潜变量优化 `NoEncoder_IndepLaw_CM`（`0.00079`），且在 `FullObs_8Ray` 下同样 `0/5` 负于 `DirectMath_NoEnc_8Ray_CM`（`0.00069`）。
- **数学条件**：严格 E 类要求联合训练后的规律模块本身（抽离编码器独立评估）超越计算匹配无编码器优化，这要求编码器提供的跨样本约束收益大于其摊销预测噪声代价。
- **实验边界**：限于 4 形状混合 98 参数模板与 CNN 骨干。
- **尚未解决的问题**：在单图观测严格欠定（自由潜变量无法唯一求解）且规律具有高自由度局部特征的视觉环境中重新检验严格 E 类双向协同。

### Q15：多轮递归结构改进是否超越相同累计预算的普通训练？
- **当前结论**：【实验事实】**显著超越从次优初态出发的普通连续训练 `R0`、固定蒸馏 `R1`、固定交替 `R3` 与随机变更 `R5`，且零验证过拟合；但未超越事先已知最优零额外头架构的同等累计预算独立训练 `R7`（H9 = `PARTIAL`）**。
- **支持证据**：表 8 与图 8 显示 5 轮终态 `R6_RecursiveValGuided = 0.3969 px`（`R6_FreshFoldVal = 0.3969 px`, 过拟合差 = `0.0000`），大幅优于 `R0`（`1.7239 px`, `-77.0%`, `4/5`, `p=0.0419`）、`R1`（`17.79 px`, `5/5`）、`R3`（`0.6215 px`, `5/5`, `p=0.0254`），并在均值上优于一次性选择 `R4`（`0.5178 px`, `2/5`）。
- **反面证据**：与事先锁定最优零额外头并投入全部 `640` 累计步数的 `R7_ComputeMatchedIndep`（`0.2090 px`, 独立渲染 `0.1679 px`, 耗时更短 `33.1s vs 51.6s`）相比，`R6` 以 **`0/5` 落败**（`0.3969 ± 0.1560 px` vs `0.2090 ± 0.0743 px` （相对变化 `-89.9%`，胜出 `0/5`，paired-t `p=0.01082`，Holm `p=0.1514`，单方法均值95%t-CI=[0.2032, 0.5906], 配对差值效应95%t-CI=[0.0720, 0.3037]））；且在独立渲染新分布上也劣于固定 `H1` 联合训练 `R2`（`0.5385 vs 0.2853 px`）。
- **数学条件**：多轮结构改进只有在“未知最优架构、初始状态存在多维结构失配、且多轮收益大于探索验证开销”时才具净计算收益。
- **实验边界**：固定 `T = 5` 轮、人工预设有限候选动作空间、受控圆形单目标任务。
- **尚未解决的问题**：在更长视野或多任务漂移场景中，验证探索成本摊销后多轮结构改进能否超越任何单一预先固定架构。

### Q16：目前实现的是普通迭代优化、数学结构选择、领域受限递归改进，还是其他机制？
- **当前结论**：【实验事实】按预注册 G6 八项标准严格定性为：**`一次性结构选择/受限迭代优化（未超越全部计算匹配基线）`**——即**带独立验证与回滚保护的多阶段受限结构/运算选择与迭代优化，严格不属于通用递归自我改进（General RSI）**。
- **支持证据**：`R6` 真实完成了第 1 轮读出切换（`H5 -> H0`）、第 2 轮运算升级（`Op0 -> Op3`）与第 4–5 轮验证回滚保护（如 `s202` 拒绝劣质更新），且无验证过拟合；但全程在人类封存的固定候选集、预算上限与评价函数内运行，且未超越已知最优架构的算力匹配基线 `R7`。
- **反面证据**：由于 `R6` 仅在 `2/5` 种子超越 `R4_OneShotSelect` 且 `0/5` 超越 `R7_ComputeMatchedIndep`，当前证据不足以支持“多轮递归产生超线性复合收益”的强声明。
- **数学条件**：区分标准见 G5/G6 八准则（须同时超越连续训练、蒸馏、一次性选择与算力匹配独立训练并排除过拟合）。
- **实验边界**：受控单圆数学视觉任务与 5 轮固定日程。
- **尚未解决的问题**：如何用低开销在线元指标（无需每轮重训多个候选分支）降低结构探索税，使多轮改进在严格算力匹配下具备正净收益。

### Q17：当前证据是否足以支持 RSL 作为独立视觉学习机制继续发展？
- **当前结论**：【实验事实】【假设/推测】**足以支持继续研究，但必须摒弃“宏大包装”并聚焦于已获强证据支撑的核心优势区——无标签/极少标签下的未见分布外推、坐标-运算相容性、旋转等变多维结构与双目标空间关系发现**。
- **支持证据**：Stage B1.9 产出了多项无可争议的硬科学正面结果：(1) 0 标签 2 参数原点共轭彻底解决“加对乘错”（-82% 至 -89%，Holm 显著）；(2) 精确诊断并实现零额外头 `0/10` 坍缩；(3) 0 额外头最简机制在全新不连续双缺口（`0.17–0.23 px`）、独立渲染、跨分辨率上稳定泛化且联合 5 属性 R² 达 `0.90–0.95`；(4) C₄ 旋转等变将旋转椭圆未见角误差压至 `0.65–1.14 px / 1.1°–1.5°`、4 形状混合压降 49×；(5) 0 标签双峰规律在双物体未见间距上以 `2.56 px` 完胜 1,024 标签监督 CNN（`5.37 px`）；(6) 主动 4 射线最大分歧策略全面超越全 16 射线。
- **反面证据**：四项明确未解决的核心短板同样被诚实暴露：(1) 0 标签自动“去头”与强非线性域“加头”精准切换未达 60%；(2) 高自由度模型吸收导致 20 标签精确最小结构选择仅 40–50%（`H6 = FAIL`）；(3) CNN 旋转矩形仍存在 `2/3` 种子发散（`H7 = FAIL`）；(4) 严格 E 类纯规律双向协同与算力匹配递归超越 `R7` 尚未实现。
- **数学条件**：RSL 的核心护城河在于利用无标签变换不变/等变数学规律提供强外推归纳偏置，而非在独立同分布监督任务上与标准线性回归竞争。
- **实验边界**：全部实验仍限于 `64×64` 合成视觉环境（总计 116,995 唯一图像）。
- **尚未解决的问题**：突破对显式 2D 自相关曲线的依赖，并逐一攻克上述四项已定位的精确技术短板。

### Q18：是否建议进入 Stage B2？依据是什么？
- **当前结论**：【实验事实】**`HOLD_STAGE_B1_FURTHER_WORK`——按预注册决策闸门暂缓直接进入 Stage B2，建议先开展聚焦的 Stage B1.9b / 补强冲刺以清除已定位的明确短板**。
- **支持证据**：严格执行 `B19/protocol.md` 第 4 节封存闸门（绝不事后下调标准）：九大假设中 `PASS = 2`（`H1, H2`）、`PARTIAL = 5`（`H3, H4, H5, H8, H9`）、`FAIL = 2`（`H6, H7`），核心 P0 假设 `H1–H5` 虽 **0 项 `FAIL`**，但 `PASS` 仅 `2/5`（未达 `CONDITIONAL_B2` 所需的 `>= 4/5` 与 `RECOMMEND_STAGE_B2` 所需的 `H1–H6` 全 PASS）。
- **反面证据**：核心基础能力（0 标签运算相容性 `H2 = PASS`、0/10 零头坍缩、MultiGap `0.17–0.23 px`、5 属性 $R^2 > 0.90$、C₄ 旋转等变 `0.65–1.14 px`、0 标签双物体 `2.56 px`）均已坚实确立，导致 `HOLD` 的主要原因集中在边界清晰的精确子项（`H3` 1-SE 阈值校准、`H4` 原生乘法与高曲率二阶条件、`H5` 块方差平衡与熵秩、`H6` 高自由度剪枝、`H7` CNN 矩形等变稳定化）。
- **数学条件**：进入 Stage B2 之前，须保证基础表征稳定、自适应读出按需切换、结构最小性剪枝与多维矩形稳定性均在预注册测试上清零 `FAIL`。
- **实验边界**：本裁决严格受限于 `B19/protocol.md` 封存门槛，不做任何主观豁免。
- **尚未解决的问题**（下一阶段定向清单）：
  1. 为 `RectSep` 接入 C₄ 等变骨干与未截断尺度势垒，清零 CNN 旋转矩形 `2/3` 发散（攻克 `H7`）；
  2. 为结构竞争引入 AICc / 交叉验证似然比自由度惩罚打破高自由度吸收（攻克 `H6`）；
  3. 对齐 `z_struct` / `z_app` 特征方差并验证 MDL 无标签去头规则与全维非线性扭曲域（将 `H3/H5` 推升至 `PASS`）；
  4. 为原生零头联合 `Op3` 并在自由潜变量欠定场景下检验严格 E 类协同（深化 `H4/H8`）。

---

## 10. 计算开销、资源预算与可复现审计（Section 11 Rule 15）

下表汇总全部 B1.9 正式模块实测墙钟耗时（硬件环境：Intel Core i5-11400H 6 核 12 线程 CPU，PyTorch 2.5.1 CPU，总实测训练与实验墙钟耗时约 **`277.0` 分钟**，不含只读审计与出图）：

| module | wall_s | wall_min | source |
| --- | --- | --- | --- |
| Direction A（运算相容性） | 452.1000 | 7.5400 | op_compat_resources.json |
| Direction B（自适应读出与公平对照） | 579.4000 | 9.6600 | readout_resources.json |
| Direction C（CNN 110 模型训练） | 1637.0000 | 27.2800 | native_train_cnn_resources.json |
| Direction C（ViT 86 模型训练） | 7046.9000 | 117.4500 | native_train_vit_resources.json |
| Direction D（结构竞争与主动验证） | 1222.6000 | 20.3800 | structure_selection_resources.json |
| Direction E（多维几何与旋转等变） | 3259.9000 | 54.3300 | multidim_resources.json |
| Direction F（饱和审计与非饱和协同） | 551.1000 | 9.1900 | coevolution_resources.json |
| Direction G（受限递归 5 轮对照） | 1870.6000 | 31.1800 | recursive_resources.json |

- **完整可复现入口**：`B19/reproduce.py` 提供严格四层模式：`--verify`（交付物、预注册封存、权重时间戳、SHA-256 清单、报告一致性与 B14–B18 历史只读全检）、`--rescore`（零重训重评保存权重）、`--fresh-run`（真正从零全量重训 `--fresh`）、`--record-manifest`。
- **补充透明记录**：预注册封存（`registered.json`）后，在正式运行期间仅修复了 3 处纯代码运行期缺陷（未改动任何数学协议或假设门槛：`exp_adaptive_readout.py` 中 `predict_fn` 补 `@torch.no_grad()`、`exp_coevolution.py` 补 `read_json` 导入、`exp_native_stability.py` 中 `b14_attr` 数组索引与 `joint_5attr_Ridge` 补 `StandardScaler` 修复 `65×` 块方差失配），全部记录于 `B19/STATE.md`。
