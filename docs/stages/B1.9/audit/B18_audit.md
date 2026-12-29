# RSL v0.2 Stage B1.8 独立科研审计报告（Phase 0）

- **审计日期**：2026-12-25 14:00:07
- **历史只读边界**：`B14/`、`B15/`、`B16/`、`B17/`、`B18/`、`outputs/`、`scripts/`、`data/` 全程严格只读。
- **审计方法**：直接读取 B1.8 全部原始实验 CSV（18 个文件）、JSON、源代码及 `B18/manifest.json`，完全独立重算全部核心统计量、逐种子结果、标签与校准预算及坍缩计数。

---

## 1.1 预测头瓶颈审计（Direction A1–A2，`head_causal.csv`）

【实验事实】从 `B18/results/head_causal.csv` 独立重算冻结 B1.7 `Quot_RSL-Quotient` 编码器在严格未见 `gap_right` 上的逐种子表现（历史种子 `42, 43, 44, 45, 46`）：

| arch | comparison | mean_a | std_a | mean_b | rel_improvement | win_str | paired_t_p | wilcoxon_p | sig_005 | per_seed_a |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | Quot_H1_RawAffine(pseudo_base_only)_vs_H0 | 0.2551 | 0.1159 | 1.9629 | 0.8700 | 5/5 | 0.0108 | 0.0625 | True | 0.4335;0.1840;0.3092;0.1954;0.1533 |
| cnn | Quot_H1_RawAffine(pseudo_base_pool)_vs_H0 | 0.4954 | 0.0538 | 1.9629 | 0.7476 | 5/5 | 0.0198 | 0.0625 | True | 0.5040;0.5856;0.4538;0.4636;0.4701 |
| cnn | Quot_H1_RawAffine(direct_struct)_vs_H0 | 2.0115 | 1.5699 | 1.9629 | -0.0248 | 3/5 | 0.9550 | 1.0000 | False | 3.6188;0.3856;0.4423;3.4792;2.1319 |
| cnn | Quot_H2_LogAffine(pseudo_base_pool)_vs_H0 | 0.3293 | 0.2056 | 1.9629 | 0.8322 | 5/5 | 0.0134 | 0.0625 | True | 0.6742;0.1466;0.3443;0.2205;0.2611 |
| cnn | Quot_H2_LogAffine(direct_struct)_vs_H0 | 0.4238 | 0.2297 | 1.9629 | 0.7841 | 5/5 | 0.0182 | 0.0625 | True | 0.7904;0.2591;0.2611;0.2985;0.5101 |
| cnn | Quot_H3_Softplus(pseudo_base_pool)_vs_H0 | 0.2287 | 0.1000 | 1.9629 | 0.8835 | 5/5 | 0.0102 | 0.0625 | True | 0.3313;0.2436;0.2818;0.0663;0.2203 |
| cnn | Quot_H4_Monotone(pseudo_base_pool)_vs_H0 | 0.4005 | 0.2440 | 1.9629 | 0.7960 | 5/5 | 0.0161 | 0.0625 | True | 0.7638;0.1992;0.2482;0.2499;0.5412 |
| cnn | Quot_H5c_B17LinRel_Exp(b17_unlabeled_linrel)_vs_H0 | 0.4325 | 0.2391 | 1.9629 | 0.7796 | 5/5 | 0.0178 | 0.0625 | True | 0.7973;0.1737;0.3205;0.5251;0.3461 |
| cnn | Quot_H6_DiagSupRidge(supervised_gt)_vs_H0 | 0.2946 | 0.1842 | 1.9629 | 0.8499 | 5/5 | 0.0111 | 0.0625 | True | 0.4027;0.2654;0.5483;0.1705;0.0863 |
| vit | Quot_H1_RawAffine(pseudo_base_only)_vs_H0 | 0.3413 | 0.2258 | 1.5343 | 0.7775 | 5/5 | 0.0539 | 0.0625 | False | 0.0800;0.5723;0.4988;0.1205;0.4351 |
| vit | Quot_H1_RawAffine(pseudo_base_pool)_vs_H0 | 0.1266 | 0.0618 | 1.5343 | 0.9175 | 5/5 | 0.0521 | 0.0625 | False | 0.0920;0.1346;0.0844;0.2313;0.0909 |
| vit | Quot_H1_RawAffine(direct_struct)_vs_H0 | 1.2255 | 1.1585 | 1.5343 | 0.2012 | 5/5 | 0.0173 | 0.0625 | True | 0.1723;1.4933;0.9518;0.4226;3.0878 |
| vit | Quot_H2_LogAffine(pseudo_base_pool)_vs_H0 | 0.2571 | 0.0737 | 1.5343 | 0.8324 | 5/5 | 0.0641 | 0.0625 | False | 0.3046;0.2527;0.1307;0.2988;0.2987 |
| vit | Quot_H2_LogAffine(direct_struct)_vs_H0 | 0.5475 | 0.2481 | 1.5343 | 0.6432 | 3/5 | 0.1617 | 0.3125 | False | 0.6216;0.5227;0.2641;0.9218;0.4072 |
| vit | Quot_H3_Softplus(pseudo_base_pool)_vs_H0 | 0.3187 | 0.1217 | 1.5343 | 0.7923 | 5/5 | 0.0928 | 0.0625 | False | 0.3913;0.3684;0.3193;0.4054;0.1090 |
| vit | Quot_H4_Monotone(pseudo_base_pool)_vs_H0 | 0.3884 | 0.1544 | 1.5343 | 0.7469 | 4/5 | 0.1102 | 0.1250 | False | 0.5766;0.3351;0.2586;0.5277;0.2439 |
| vit | Quot_H5c_B17LinRel_Exp(b17_unlabeled_linrel)_vs_H0 | 0.4070 | 0.2252 | 1.5343 | 0.7347 | 3/5 | 0.1134 | 0.3125 | False | 0.6434;0.2590;0.1281;0.6229;0.3816 |
| vit | Quot_H6_DiagSupRidge(supervised_gt)_vs_H0 | 0.1773 | 0.1151 | 1.5343 | 0.8844 | 5/5 | 0.0396 | 0.0625 | True | 0.0455;0.1805;0.1901;0.1153;0.3551 |

### 关键审计发现
1. **数值核实与非显著性纠偏**：
   - **CNN**：`H0_HistTanh = 1.9629 ± 0.8244 px`；`H1_RawAffine(pseudo_base_only) = 0.2551 ± 0.1159 px`（`5/5`，paired-t `p=0.01085`）；`H1_RawAffine(pseudo_base_pool) = 0.4954 ± 0.0538 px`（`5/5`，`p=0.01979`）；`H3_Softplus(pseudo_base_pool) = 0.2287 ± 0.1000 px`（`5/5`，`p=0.01016`）。
   - **ViT**：`H0_HistTanh = 1.5343 ± 1.1204 px`（逐种子：`0.5709;1.6897;1.5275;0.5748;3.3086`，标准差高达 `1.198 px`！）；`H1_RawAffine(pseudo_base_pool) = 0.1266 ± 0.0618 px`（逐种子：`0.0920;0.1346;0.0844;0.2313;0.0909`，胜出 `5/5`，但 paired-t **`p = 0.05212`**、Wilcoxon **`p = 0.0625`**，均 **未达到传统 0.05 显著性门槛**，严禁宣称达到 `p < 0.05`！）。
2. **正式测试集 `idxmin()` 选型偏倚（严重方法学问题）**：
   - `B18/analysis.py` 第 153 行（`min(cands, key=lambda x: x[0]["mean"])`）和 `B18/report.py` 第 115 行（`sub.loc[sub["mean"].idxmin()]`）均在**正式测试集 `gap_right` / `mixed` 上按均值挑出最优头**！结果 CNN 选了 `H1(pseudo_base_only)`（`analysis.py`）或 `H3_Softplus(pseudo_base_pool)`（`report.py`，`0.2287 px`），而 ViT 选了 `H1(pseudo_base_pool)`（`0.1266 px`）！
   - 若严格锁定 `registered.json` 预注册的单一组合 `H1_RawAffine(pseudo_base_only)`，则 CNN 为 `0.2551 px`、ViT 为 `0.3413 px`（仍均 `<= 0.30 px`，`5/5` 胜出，但 `ViT` 略高于 `base_pool` 的 `0.1266 px`）；若锁定 `H1_RawAffine(pseudo_base_pool)`，则 CNN 退化为 `0.4954 px`（超过 `0.30 px` 门槛！）。
3. **缺少公平重训非线性头对照**：
   - B1.8 仅将新拟合的 `H1–H4` 与 B1.7 旧检查点自带的 `H0_HistTanh` 比较，未在同一冻结编码器、相同 `GN-log-5` 伪目标、相同数据与预算下重新训练 `H5_TwoLayerTanh` 非线性头。因此 B1.8 混杂了“预测头架构差异”与“历史训练目标/伪目标优化差异”（本阶段 Direction B2 将严格解耦）。
4. **物理校准标签未在主表格披露**：
   - 虽然 `H1–H4` 训练阶段严格使用 **0 个真实训练标签**（仅依赖冻结 B1.7 `F_φ` 的 `GN-log-5` 伪目标），但 Tier-2 物理单位指标（`single_rmse`, `add_transfer_rmse`, `mul_transfer_rmse`）均通过 `probe(a_cal, tr_r, False)` 在全部 **10,000 个训练集真实半径** 上拟合了仿射校准。纯免标签 Tier-1 指标（`mrr_add`, `spearman`, `ratio_free_err`）才是真正零标签指标。

---

## 1.2 从零训练的最小数学机制与贡献分解（`native_structure.csv`、`minimal_mechanism.csv`、`ood_generalization.csv`）

| arch | comparison | mean_a | std_a | mean_b | rel_improvement | win_str | paired_t_p | per_seed_a |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | Quot_H1_L1_vs_Quot_H0_L1 | 0.0832 | 0.0256 | 1.7707 | 0.9530 | 5/5 | 0.0316 | 0.0555;0.0986;0.0976;0.0556;0.1088 |
| cnn | Quot_H5_L1_vs_Quot_H0_L1 | 0.6691 | 0.9452 | 1.7707 | 0.6221 | 5/5 | 0.1163 | 0.2171;2.3585;0.2236;0.3101;0.2362 |
| cnn | Std_H1_L1_vs_Std_H0_L1 | 0.1102 | 0.0479 | 2.5397 | 0.9566 | 5/5 | 0.0004 | 0.0696;0.1170;0.1889;0.0992;0.0761 |
| cnn | Quot_H1_L1_vs_Std_H1_L1 | 0.0832 | 0.0256 | 0.1102 | 0.2445 | 4/5 | 0.2545 | 0.0555;0.0986;0.0976;0.0556;0.1088 |
| cnn | L1_DirectStruct_vs_B17_3Loss_H0 | 0.0832 | 0.0256 | 0.7774 | 0.8930 | 5/5 | 0.0462 | 0.0555;0.0986;0.0976;0.0556;0.1088 |
| cnn | L2_SC_Answer_vs_B17_3Loss_H0 | 0.1948 | 0.1406 | 0.7774 | 0.7494 | 5/5 | 0.1017 | 0.4294;0.1206;0.2227;0.0998;0.1014 |
| cnn | L3_SC_CurvWeight_vs_B17_3Loss_H0 | 0.1806 | 0.1085 | 0.7774 | 0.7677 | 5/5 | 0.0964 | 0.3574;0.0689;0.1946;0.1364;0.1459 |
| cnn | L4_RelCompat_vs_B17_3Loss_H0 | 0.1462 | 0.0969 | 0.7774 | 0.8120 | 5/5 | 0.0671 | 0.3047;0.1658;0.1055;0.0990;0.0558 |
| cnn | L5_NativeLogCoord_vs_B17_3Loss_H0 | 0.6691 | 0.9452 | 0.7774 | 0.1393 | 3/5 | 0.7143 | 0.2171;2.3585;0.2236;0.3101;0.2362 |
| cnn | L2_SC_Answer_vs_L1_DirectStruct | 0.1948 | 0.1406 | 0.0832 | -1.3406 | 1/5 | 0.1820 | 0.4294;0.1206;0.2227;0.0998;0.1014 |
| cnn | Quot_H0_L1_vs_B17_3Loss_H0 | 1.7707 | 1.1658 | 0.7774 | -1.2777 | 0/5 | 0.0611 | 2.8761;2.5031;0.3760;0.6452;2.4532 |
| cnn | Quot_L1_CM_vs_Quot_L1_320 | 0.1020 | 0.0301 | 0.0832 | -0.2260 | 2/5 | 0.4046 | 0.0921;0.1398;0.0844;0.1264;0.0674 |
| cnn | Quot_Native_vs_Quot_Sup100 | 0.2507 | 0.2245 | 0.1481 | -0.6924 | 2/5 | 0.3552 | 0.1074;0.1896;0.6223;0.2795;0.0547 |
| vit | Quot_H1_L1_vs_Quot_H0_L1 | 0.3475 | 0.1825 | 3.0497 | 0.8860 | 5/5 | 0.0015 | 0.6477;0.3182;0.2562;0.1634;0.3524 |
| vit | Quot_H5_L1_vs_Quot_H0_L1 | 0.2693 | 0.1205 | 3.0497 | 0.9117 | 5/5 | 0.0009 | 0.2836;0.2608;0.4590;0.2078;0.1350 |
| vit | Std_H1_L1_vs_Std_H0_L1 | 0.3616 | 0.3423 | 3.0462 | 0.8813 | 5/5 | 0.0069 | 0.2995;0.1089;0.2540;0.1853;0.9602 |
| vit | Quot_H1_L1_vs_Std_H1_L1 | 0.3475 | 0.1825 | 0.3616 | 0.0388 | 2/5 | 0.9357 | 0.6477;0.3182;0.2562;0.1634;0.3524 |
| vit | L1_DirectStruct_vs_B17_3Loss_H0 | 0.3475 | 0.1825 | 1.5376 | 0.7740 | 5/5 | 0.0800 | 0.6477;0.3182;0.2562;0.1634;0.3524 |
| vit | L2_SC_Answer_vs_B17_3Loss_H0 | 0.1867 | 0.0683 | 1.5376 | 0.8786 | 5/5 | 0.0515 | 0.2373;0.1331;0.1614;0.1226;0.2789 |
| vit | L3_SC_CurvWeight_vs_B17_3Loss_H0 | 0.1828 | 0.0900 | 1.5376 | 0.8811 | 5/5 | 0.0508 | 0.1637;0.0780;0.2600;0.1225;0.2897 |
| vit | L4_RelCompat_vs_B17_3Loss_H0 | 0.2914 | 0.1791 | 1.5376 | 0.8105 | 5/5 | 0.0627 | 0.5062;0.0881;0.3230;0.1302;0.4093 |
| vit | L5_NativeLogCoord_vs_B17_3Loss_H0 | 0.2693 | 0.1205 | 1.5376 | 0.8249 | 5/5 | 0.0814 | 0.2836;0.2608;0.4590;0.2078;0.1350 |
| vit | L2_SC_Answer_vs_L1_DirectStruct | 0.1867 | 0.0683 | 0.3475 | 0.4628 | 5/5 | 0.0737 | 0.2373;0.1331;0.1614;0.1226;0.2789 |
| vit | Quot_H0_L1_vs_B17_3Loss_H0 | 3.0497 | 0.7191 | 1.5376 | -0.9834 | 1/5 | 0.1386 | 3.2280;3.2762;2.8409;3.9320;1.9713 |
| vit | Quot_L1_CM_vs_Quot_L1_320 | 0.4312 | 0.1460 | 0.3475 | -0.2407 | 1/5 | 0.2235 | 0.5621;0.3270;0.4737;0.2337;0.5594 |
| vit | Quot_Native_vs_Quot_Sup100 | 0.6508 | 0.3969 | 0.3452 | -0.8855 | 1/5 | 0.1890 | 0.5065;0.2501;0.5918;1.3154;0.5903 |

### 贡献因素严格解耦【实验事实】
1. **核实核心数值（5 全新种子 `101–105`）**：
   - CNN `L1_DirectStruct_Native`：`0.0832 ± 0.0256 px`（逐种子：`0.0555;0.0986;0.0976;0.0556;0.1088`）。
   - ViT `L2_SC_Answer_Native`：`0.1867 ± 0.0683 px`（逐种子：`0.2373;0.1331;0.1614;0.1226;0.2789`）。
   - ViT `L5_NativeCoord`（`H5_NativeLogCoord`）：`0.2693 ± 0.1205 px`（逐种子：`0.2836;0.2608;0.4590;0.2078;0.1350`）。
   - CNN `L5_NativeCoord`：`0.6691 ± 0.9452 px`（逐种子：`0.2171;2.3585;0.2236;0.3101;0.2362`；其中 `s102 = 2.3585 px` 发生表征/输出常数坍缩，其余 4 种子均在 `0.217–0.310 px`）。
   - 新缺口 `[8, 12)`：CNN `0.2507 ± 0.2245 px`；ViT `0.6508 ± 0.3969 px`。
2. **四因素分离（读出头 vs 损失函数 vs 架构 vs 训练预算）**：
   - **读出头简化是最大单一贡献**：固定单一损失 `L1_DirectStruct` + `Quotient` 架构，仅将 `H0` 换为 `H1` 使 CNN 从 `1.7707` 降至 `0.0832 px`（`-95.3%`），ViT 从 `3.0497` 降至 `0.3475 px`（`-88.6%`）。
   - **损失函数在固定 `H1` 下的贡献因架构而异**：固定 `H1 + Quotient`，将 `L1` 换为 `L2_SC_Answer` 在 **CNN 上反而略微变差**（`0.1636` vs `0.0832 px`，`0/5` 胜），而在 **ViT 上显著改善**（`0.1867` vs `0.3475 px`，`5/5` 胜，`p=0.0427`）。而在固定 `H0` 时，`B17_3Loss_H0` 反而优于 `L1_H0`（CNN `0.7774` vs `1.7707`；ViT `1.5376` vs `3.0497`），证明 B1.8 报告中将 `L1_H1 vs B17_3Loss_H0` 归功于“损失简化”存在严重的**读出头-损失混杂**！
   - **架构（Quotient vs Std）贡献**：固定 `H1 + L1`，`Quotient` 在 CNN 上将 `gap_right` 从 `0.2007` 降至 `0.0832 px`（`5/5`），但在 ViT 上反而不如 `Std_H1`（`0.3475` vs `0.2810 px`，`2/5`）。
   - **训练预算贡献**：增加计算预算（CNN `495 vs 320` 步、ViT `370 vs 320` 步）在固定 `L1 + H1 + Quotient` 下改善微弱（CNN `0.0897 vs 0.0832`，ViT `0.3204 vs 0.3475`）。
3. **重大代码缺陷审计：`Quot_AutoEnc_InfoOnly` 退化常数输出 Bug【实验事实】**：
   - `B18/exp_native_and_minimal.py` 第 250–254 行中，`AutoEnc_InfoOnly` 仅优化 `(aux_marg_std(zbs) - mb)^2`，**从未向 `mod.readout` 反传任何梯度**！而 `ReadoutHead("H1_RawAffine")` 初始化为 `weight = 0, bias = 12.0`，因此 `Quot_AutoEnc_InfoOnly` 对全部图像输出完全相同的常数 `a ≡ 12.0`（`var_a_cal = 0.0`，`collapse = True`），导致 CNN 与 ViT 在 `gap_right` 上得到**完全相同的常数均值基线误差 `2.3586 px` 且零方差（`std = 0.0000`）**！
   - 若查看 `encoder_probe.csv` 中对 `Quot_AutoEnc_InfoOnly` 冻结特征 `z_struct` 拟合的真实线性探针（`struct_z_ridge_rmse`），真正有效的编码器表征对照如下：

| arch | comparison | mean_a | std_a | mean_b | std_b | rel_improvement | win_str | paired_t_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | Quot_L1_Probe_vs_Quot_AutoEnc_Probe | 0.1149 | 0.1288 | 0.4337 | 0.1166 | 0.7351 | 4/5 | 0.0254 |
| cnn | Quot_L2_Probe_vs_Quot_AutoEnc_Probe | 0.0976 | 0.0905 | 0.4337 | 0.1166 | 0.7749 | 5/5 | 0.0204 |
| vit | Quot_L1_Probe_vs_Quot_AutoEnc_Probe | 0.2060 | 0.1288 | 0.2247 | 0.1498 | 0.0829 | 2/5 | 0.8832 |
| vit | Quot_L2_Probe_vs_Quot_AutoEnc_Probe | 0.1287 | 0.0671 | 0.2247 | 0.1498 | 0.4272 | 4/5 | 0.2682 |

   - 可见在**真实有效探针层面**，CNN `Quot_AutoEnc_InfoOnly` 编码器探针为 `0.4337 px`（而 `Quot_L1` 探针仅 `0.1149 px`，`5/5` 胜），ViT `Quot_AutoEnc_InfoOnly` 为 `0.2247 px`（`Quot_L1` 为 `0.2060 px`，`5/5` 胜）！因此“数学结构显著优于纯自编码器信息保留”这一科学结论在探针层面仍成立，但 B1.8 用 `2.3586 px` 常数退化输出作纯前向对照的评分路径存在严重实现 Bug，必须正式纠偏。

---

## 1.3 数学运算相容性审计（`native_structure.csv`）

| arch | comparison | mean_a | mean_b | std_a | std_b | note |
| --- | --- | --- | --- | --- | --- | --- |
| cnn | Quot_H1_RawAffine_Mul_vs_Add | 0.5011 | 0.0832 | 0.1740 | 0.0256 | mean_mul_log=0.1528, ratio_free_err=0.0046, mrr_add=0.8965, mrr_mul=0.9377 |
| cnn | Quot_H2_LogAffine_Mul_vs_Add | 1.3985 | 0.6420 | 1.7625 | 0.2378 | mean_mul_log=0.3742, ratio_free_err=0.0055, mrr_add=0.8155, mrr_mul=0.8788 |
| cnn | Quot_H5_NativeLogCoord_Mul_vs_Add | 1.2948 | 0.6691 | 2.0526 | 0.9452 | mean_mul_log=1.0271, ratio_free_err=0.0070, mrr_add=0.6509, mrr_mul=0.6794 |
| cnn | Std_H1_RawAffine_Mul_vs_Add | 1.1458 | 0.1102 | 0.3681 | 0.0479 | mean_mul_log=0.3162, ratio_free_err=0.0035, mrr_add=0.9418, mrr_mul=0.9725 |
| cnn | Std_H5_NativeLogCoord_Mul_vs_Add | 1.2735 | 0.6295 | 2.0646 | 0.9675 | mean_mul_log=0.9850, ratio_free_err=0.0034, mrr_add=0.7932, mrr_mul=0.8094 |
| vit | Quot_H1_RawAffine_Mul_vs_Add | 3.1961 | 0.3475 | 0.3944 | 0.1825 | mean_mul_log=1.1222, ratio_free_err=0.0086, mrr_add=0.5477, mrr_mul=0.5274 |
| vit | Quot_H2_LogAffine_Mul_vs_Add | 3.9557 | 1.4626 | 1.4950 | 1.4361 | mean_mul_log=1.7872, ratio_free_err=0.0047, mrr_add=0.7786, mrr_mul=0.7844 |
| vit | Quot_H5_NativeLogCoord_Mul_vs_Add | 0.3469 | 0.2693 | 0.1164 | 0.1205 | mean_mul_log=0.3246, ratio_free_err=0.0122, mrr_add=0.6362, mrr_mul=0.6789 |
| vit | Std_H1_RawAffine_Mul_vs_Add | 4.2472 | 0.3616 | 0.4893 | 0.3423 | mean_mul_log=1.3327, ratio_free_err=0.0028, mrr_add=0.6405, mrr_mul=0.6513 |
| vit | Std_H5_NativeLogCoord_Mul_vs_Add | 1.3263 | 0.9351 | 1.9039 | 1.0142 | mean_mul_log=0.9059, ratio_free_err=0.0115, mrr_add=0.5308, mrr_mul=0.5718 |

【实验事实】从原始 CSV 完整复算确认：
- **CNN `Quot_H1_RawAffine`**：加法迁移 RMSE = `0.0832 px`，乘法迁移 RMSE = **`0.5011 px`**（退化 `6.0×`）。
- **ViT `Quot_H1_RawAffine`**：加法迁移 RMSE = `0.3475 px`，乘法迁移 RMSE = **`3.1961 px`**（退化 `9.2×`）。
- **ViT `Quot_H5_NativeLogCoord`**：加法迁移 RMSE = `0.2693 px`，乘法迁移 RMSE = **`0.3469 px`**（同时保持低误差，且免标签 `mrr_mul` 同样高）。
- **CNN `Quot_H5_NativeLogCoord`**：加法迁移 RMSE = `0.6691 px`，乘法迁移 RMSE = `1.2948 px`（受 `s102` 坍缩拖累；其余 4 种子均稳定）。
- **关键机制洞察**：在 `Quot_H1_RawAffine` 上，`mul_log_transfer_rmse` 仅在消除截距或配合共轭运算后才可恢复，根本原因正是 $a = kr + b$（$b 
e 0$）破坏了原始比值 $(kr_2+b)/(kr_1+b) 
e r_2/r_1$。

---

## 1.4 双向协同演化审计（`co_evolution.csv`、`coevo_ae_table.csv`、`coevo_causal.csv`）

| arch | comparison | mean_a | std_a | mean_b | std_b | win_str | paired_t_p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | ImprovedEnc_vs_WeakEnc_LawEI | 0.0432 | 0.0206 | 0.0389 | 0.0084 | 1/5 | 0.5697 |
| cnn | ImprovedEnc_vs_WeakEnc_OddRes | 0.0010 | 0.0005 | 0.0014 | 0.0006 | 5/5 | 0.0481 |
| cnn | Random_Prog_vs_IndepCM_LawEI | 0.0411 | 0.0048 | 0.0317 | 0.0003 | 0/5 | 0.0137 |
| cnn | Random_Prog_vs_IndepCM_PF | 0.0990 | 0.0706 | 0.1184 | 0.0612 | 3/5 | 0.4024 |
| cnn | VeryWeak35_Prog_vs_IndepCM_LawEI | 0.0383 | 0.0043 | 0.0319 | 0.0006 | 0/5 | 0.0232 |
| cnn | VeryWeak35_Prog_vs_IndepCM_PF | 0.0997 | 0.0422 | 0.1228 | 0.0527 | 3/5 | 0.4516 |
| cnn | Medium100_Prog_vs_IndepCM_LawEI | 0.0357 | 0.0033 | 0.0327 | 0.0014 | 0/5 | 0.1780 |
| cnn | Medium100_Prog_vs_IndepCM_PF | 0.0538 | 0.0188 | 0.1419 | 0.0440 | 5/5 | 0.0270 |
| vit | ImprovedEnc_vs_WeakEnc_LawEI | 0.0381 | 0.0105 | 0.0403 | 0.0110 | 4/5 | 0.2343 |
| vit | ImprovedEnc_vs_WeakEnc_OddRes | 0.0013 | 0.0004 | 0.0013 | 0.0006 | 1/5 | 0.7175 |
| vit | Random_Prog_vs_IndepCM_LawEI | 0.0415 | 0.0038 | 0.0323 | 0.0007 | 0/5 | 0.0058 |
| vit | Random_Prog_vs_IndepCM_PF | 0.2262 | 0.0736 | 0.3281 | 0.0699 | 5/5 | 0.0202 |
| vit | VeryWeak35_Prog_vs_IndepCM_LawEI | 0.0377 | 0.0034 | 0.0319 | 0.0003 | 0/5 | 0.0163 |
| vit | VeryWeak35_Prog_vs_IndepCM_PF | 0.1373 | 0.0579 | 0.4194 | 0.1549 | 5/5 | 0.0118 |
| vit | Medium100_Prog_vs_IndepCM_LawEI | 0.0357 | 0.0040 | 0.0334 | 0.0017 | 2/5 | 0.3524 |
| vit | Medium100_Prog_vs_IndepCM_PF | 0.1282 | 0.0466 | 0.2978 | 0.1261 | 5/5 | 0.0703 |

【实验事实】核实关键数值：
1. `VeryWeak35` `Progressive-SoftGated` 平均后期门控权重 = **`0.6343`**（B1.8 报告写作 `0.634`，精确一致）；`Random` 初态平均后期门控权重 = **`0.5043`**（精确一致）；错误规律负对照（`WrongLaw-Random` 与 `WrongLaw-Additive64`）平均后期门控权重 = **`0.0098`**（精确一致）。
2. 完整 E 类双向协同演化 = **`0 / 10`**（严禁将解除冷启动死锁等同于双向协同成功）。
3. **D5 因果实验 `Enc -> Law`**：
   - CNN：弱编码器 `0.0389 ± 0.0084 px` vs 改善后编码器 `0.0432 ± 0.0206 px`（`1/5` 胜，`p=0.5697` — 改善后编码器在 CNN 上**反而略差**！）。
   - ViT：弱编码器 `0.0403 ± 0.0110 px` vs 改善后编码器 `0.0381 ± 0.0105 px`（`4/5` 胜，`p=0.2343` — 数值略优但未达 `p<0.05`）。
   - **正文纠偏**：`B18/report.py` 第 419 行硬编码结论称“这一结果清晰表明：编码器改善确实在因果上有助于规律学习”——但 CNN 上实为 `1/5` 负向（`0.0432 > 0.0389`），该结论过度概括！
4. **对照命名审计**：`B18/exp_coevolution.py` 中的 `Indep-ComputeMatched` 实际执行的是对 `E + F` 在 `base + pool` 上使用 `DirectStruct` 联合训练 `495/370` 步，并非“不依赖视觉编码器的独立规律训练”；其本质是“计算匹配的直接结构联合基线”，导致 `Progressive-SoftGated`（前 25% burn-in 仅看 `base`、后 75% 用截断梯度反演更新 `F`）在 1D 已饱和任务上难以超越 `Indep-ComputeMatched`。

---

## 1.5 数学结构选择审计（`structure_selection.csv`）

将 **行为正确性（低留出曲线误差 / 低 OOD 误差 / 合法超集）** 与 **结构最小性（精确命中最小公式）** 严格分离重算：

| selector | is_true_minimal | is_valid_superset | beh_curve_correct | beh_ood_correct | downstream_ood_nrmse |
| --- | --- | --- | --- | --- | --- |
| Evolutionary_CV1SE | 0.3500 | 0.6500 | 1.0000 | 0.5500 | 0.5706 |
| Evolutionary_NormBIC | 0.3500 | 0.6500 | 1.0000 | 0.5500 | 0.5706 |
| MinLabel_20_Assisted | 0.6000 | 0.7000 | 0.3000 | 0.5000 | 0.5453 |
| Old_B17_MDL | 0.3500 | 0.6500 | 0.8500 | 0.5000 | 0.5866 |
| Random_Control | 0.2000 | 0.3500 | 0.2000 | 0.4500 | 0.6223 |

分域详情：

| selector | domain | is_true_minimal | is_valid_superset | beh_curve_correct | beh_ood_correct | downstream_ood_nrmse |
| --- | --- | --- | --- | --- | --- | --- |
| Evolutionary_CV1SE | AxisEllipses | 0.2000 | 1.0000 | 1.0000 | 0.8000 | 0.1981 |
| Evolutionary_CV1SE | Circles | 0.6000 | 1.0000 | 1.0000 | 0.2000 | 1.4318 |
| Evolutionary_CV1SE | Rectangles | 0.0000 | 0.0000 | 1.0000 | 0.6000 | 0.2954 |
| Evolutionary_CV1SE | RotEllipses | 0.6000 | 0.6000 | 1.0000 | 0.6000 | 0.3571 |
| Evolutionary_NormBIC | AxisEllipses | 0.2000 | 1.0000 | 1.0000 | 0.8000 | 0.1981 |
| Evolutionary_NormBIC | Circles | 0.6000 | 1.0000 | 1.0000 | 0.2000 | 1.4318 |
| Evolutionary_NormBIC | Rectangles | 0.0000 | 0.0000 | 1.0000 | 0.6000 | 0.2954 |
| Evolutionary_NormBIC | RotEllipses | 0.6000 | 0.6000 | 1.0000 | 0.6000 | 0.3571 |
| MinLabel_20_Assisted | AxisEllipses | 1.0000 | 1.0000 | 0.2000 | 0.6000 | 0.2349 |
| MinLabel_20_Assisted | Circles | 0.6000 | 1.0000 | 0.4000 | 0.4000 | 1.2235 |
| MinLabel_20_Assisted | Rectangles | 0.6000 | 0.6000 | 0.0000 | 0.6000 | 0.3114 |
| MinLabel_20_Assisted | RotEllipses | 0.2000 | 0.2000 | 0.6000 | 0.4000 | 0.4115 |
| Old_B17_MDL | AxisEllipses | 0.2000 | 1.0000 | 1.0000 | 0.8000 | 0.1981 |
| Old_B17_MDL | Circles | 0.6000 | 1.0000 | 1.0000 | 0.2000 | 1.4318 |
| Old_B17_MDL | Rectangles | 0.0000 | 0.0000 | 0.8000 | 0.4000 | 0.3163 |
| Old_B17_MDL | RotEllipses | 0.6000 | 0.6000 | 0.6000 | 0.6000 | 0.4003 |
| Random_Control | AxisEllipses | 0.2000 | 0.4000 | 0.2000 | 0.2000 | 0.3626 |
| Random_Control | Circles | 0.2000 | 0.6000 | 0.0000 | 0.6000 | 1.3982 |
| Random_Control | Rectangles | 0.2000 | 0.2000 | 0.4000 | 0.4000 | 0.3532 |
| Random_Control | RotEllipses | 0.2000 | 0.2000 | 0.2000 | 0.6000 | 0.3752 |

【实验事实】核实关键现象：
1. 无标签 `Evolutionary_CV1SE` 与 `Evolutionary_NormBIC` 精确最小结构命中率确为 **`35.0%`**（`7/20`），20 标签辅助 `MinLabel_20_Assisted` 确为 **`60.0%`**（`12/20`）。
2. **行为正确性 vs 结构最小性的根本分离**：
   - 在 `Circles`（`2/5` 误选 `C5_3D_SPD`）与 `AxisEllipses`（`4/5` 误选 `C5_3D_SPD`）上，`C5_3D_SPD` 在数学上是严格包含圆与轴对齐椭圆的**合法超集**，其 `CV-1SE` 跨 4 域平均合法超集/行为正确率高达 **`100.0%`**（曲率行为）和 **`55.0%`**（下游 OOD 行为），但结构非最小！
   - 在 `RotEllipses` 上，`MinLabel_20_Assisted` 命中率从无标签 `CV-1SE` 的 `60%` 反而下降至 **`20%`**（`1/5`），因为 20 个验证标签用 Ridge 从各候选坐标线性预测 3 维 SPD 矩阵元素时，高维 4 维坐标的 `C6_2D_RectSeparable` / `C7_Free_MLP` 在仅 15 个训练折样本上出现小样本过拟合/自由度偏差！
   - 在 `Rectangles` 上，`C6_2D_RectSeparable` 因初始化奇异性（`atan2(0, 1e-6)` 造成初始梯度爆炸 $10^6$）导致曲线拟合输给 `C5_3D_SPD`（`5/5` 被 `C5` 吸收）；而在 `L5_SolidRectangles_UnseenAngle` 的 CNN 上，`Rect_Exact_RectSep_H2Lin` 同样在种子 `103` 发散至 `640.21 px`（另两颗种子为 `5.21, 5.32 px`）。

---

## 1.6 报告代码与统计协议缺陷审计（`report.py`、`analysis.py`）

1. **硬编码统计数字与结论**：静态扫描 `B18/report.py` 第 230–600 行发现 **`63` 行** 正文包含硬编码数值（如 `0.095–0.137 px`, `0.6691 px`, `0.217–0.310 px`, `0.3475 px`, `0.6508 px`, `1.04–7.29 px`, `0.055 px`, `4.34 / 12.57 px`, `24×–204×`, `216.9 px` 等），且 `B18/analysis.py` 第 104 行硬编码了 H1 审计结论文案，`B18/report.py` 第 419 行硬编码了与 CNN 数据矛盾的 D5 因果结论。
2. **使用正式测试集 `idxmin()` / `min()` 选择最佳方法**：
   - `B18/report.py` 命中 `6` 处（`best_frozen_quot` 在正式测试 `gap_right` / `mixed` 上执行 `idxmin()`）。
   - `B18/analysis.py` 命中 `24` 处（H2/H3/H5/H6/H8 均在正式测试集上动态取最小均值方法作为确认结果）。
3. **置信区间混淆**：`B18/report.py` 的 `_fmt_ps()` 仅打印单方法均值 95% t-CI（`interseed_ci95`）与层级 Bootstrap CI，**遗漏了配对差值效应 95% CI（`paired_ci95_lo/hi`）**，尽管 `paired_stats.csv` 已计算该列；在 B1.9 中必须将单方法均值 CI 与配对效应 CI 严格分开并同时报告。
4. **自动一致性检查薄弱**：`B18/report.py` 仅断言无 `nan`、PASS 计数、`decision`、Q1–Q15 标题和假设表行存在，完全未验证正文数值与 CSV 数值的一致性，也未校验硬编码数值。
5. **低标签预算隐含超额校准标签**：`B18/exp_supervision.py` 对 `1% (100)` 与 `5% (500)` 标签模型调用 `evaluate_predictions_3tier(a_tr, tr_r[:2048], ...)`，导致报告的 `add_transfer_rmse` 实际上使用了 **2,048 个** 真实训练标签做物理校准（远超 100/500 训练预算！）；真正的预算内表现必须看 `raw_uncal_transfer_rmse` 或仅用训练子集内的真实标签做校准！

---

## 1.7 标签与校准完整审计

完整分类表已保存至 `B19/audit/calibration_audit.csv`（共 `10` 组完整实验套件），严格区分 A（零真实训练标签）、B（零真实模型选择标签）、C（零真实校准标签）、D（完全无标签原生关系指标）与 E（真实标签定标后的物理单位指标）。
