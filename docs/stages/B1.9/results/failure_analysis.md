# RSL v0.2 Stage B1.9 — 失败案例、反面证据、反例与适用边界自动分析

本文档 100% 由 `B19/analysis.py` 从原始 CSV/JSON 自动生成，严禁删减失败种子或掩饰反面证据。

## 1. 预注册假设总览与非 PASS 项追踪

- **H1（B1.8 历史结果独立复算与科研纠偏）**：`PASS` — 独立重算 92 项统计、10 组标签/校准审计、11 项正式勘误；B18 manifest 1263 文件 0 冲突，B14–B18 100% 只读完整。
- **H2（数学坐标与运算的相容性（Direction A））**：`PASS` — CNN H1 Op3_0GT mul: 0.0887 vs Op0 0.5011 px (-82.3%, 5/5, p=0.007896); VIT H1 Op3_0GT mul: 0.3519 vs Op0 3.1961 px (-89.0%, 5/5, p=3.5e-05); 8坐标Op1共轭最大误差=0.0897px, 0标签Op2/Op3显著改善坐标数=8/8
- **H3（自适应读出机制与公平对照（Direction B））**：`PARTIAL` — 3域总均RMSE: Unlab_1SE=0.3424, Few20=0.3748 vs Random=1.0531, Fixed_H0=2.2471, Fixed_H1=0.3474, Fixed_H5=0.9521 px; 切换率(R1去头=0%, R2线性=100%, R3非线性=0%); 跨样本一致率(Model=100% vs Sample=82.1%)
- **H4（原生数学结构稳定性与等价坐标调理（Direction C1–C2））**：`PARTIAL` — CNN H0_Stab(col=0/5): add=0.1917, mul=0.4865 vs Unstab(col=1/5) add=0.7260; VIT H0_Stab(col=0/5): add=0.2800, mul=0.6234 vs Unstab(col=0/5) add=0.4025; C1[CNN area: GradMatch=0.582 vs Naive=1.183 (rho=1.0000), CNN inverse: GradMatch=0.912 vs Naive=3.241 (rho=1.0000), VIT area: GradMatch=2.033 vs Naive=2.496 (rho=1.0000), VIT inverse: GradMatch=1.328 vs Naive=1.294 (rho=1.0000)]
- **H5（最小数学结构训练机制、多缺口泛化与完整信息保留（Direction C3–C4））**：`PARTIAL` — CNN L6_LogNativeSC=0.1792/L2_H1=0.0790 vs 3Loss_H1=0.0657 (3Loss_H5=0.7596); MultiGap=0.2264px; Joint5Attr R2=0.9547(raw_rank=1.2, std_rank=3.3); VIT L6_LogNativeSC=0.2277/L2_H1=0.2284 vs 3Loss_H1=0.2738 (3Loss_H5=1.6468); MultiGap=0.1737px; Joint5Attr R2=0.9029(raw_rank=1.9, std_rank=3.6)
- **H6（真实知识辅助结构竞争与主动数学验证（Direction D））**：`FAIL` — 0标签8射线剪枝: 行为正确=90.0%, 精确最小=45.0%; 20标签Hybrid: Random=40.0%, MaxDis=50.0% vs Random对照=10.0%; OOD NRMSE=0.424 vs Fixed1D=0.526; 主动4射线错配分离比=1.48x vs 随机4射线=1.41x
- **H7（多维数学关系迁移、旋转等变性与矩形稳定化（Direction E））**：`FAIL` — RectSep发散: B19Fixed=2/6(27.032px) vs B18Buggy=2/6(49.757px); EqC4 90°等变误差=0.00000 vs 非等变=0.4980, 未见角RMSE=0.892 vs 非等变=19.974 vs 解析=0.024px; E5双物体未见距离无标签=2.562px (解析峰值=3.139px)
- **H8（规律饱和审计与非饱和双向协同演化（Direction F））**：`PARTIAL` — F1离散下限(64px=0.2076 -> 128px=0.1039px); CoEvo_Joint_2Ray: A=True,B=False(0/5),C=True,D=True(5/5) -> E=False; CoEvo_EquivSym_2Ray: A=True,B=False(0/5),C=True,D=True(5/5) -> E=False; Full8Ray vs DirectMath=0.00151 vs 0.00069 (0/5)
- **H9（受限递归数学结构改进（Direction G，探索性））**：`PARTIAL` — R6综合RMSE=0.3969(FreshFold=0.3969) vs R0=1.7239(4/5), R2=0.4009(3/5), R4_OneShot=0.5178(2/5), R7_CM=0.2090(0/5); 机制定性=一次性结构选择/受限迭代优化（未超越全部计算匹配基线）

## 2. Direction A：运算相容性反例与负对照边界

- `CNN H1_RawAffine | Op0_Naive`：`add=0.0832 px`，`mul=0.5011 px`，`illegal_mul=0.0000`。
- `CNN H1_RawAffine | Op4b_FreeMLP_NoD`：`add=0.1819 px`，`mul=0.1625 px`，`illegal_mul=0.0000`。
- `CNN H1_RawAffine | Op5_WrongOp_Swap`：`add=0.1129 px`，`mul=0.0791 px`，`illegal_mul=0.0000`。
- `CNN H5_NativeLogCoord | Op0_Naive`：`add=0.6691 px`，`mul=1.2948 px`，`illegal_mul=0.0000`。
- `CNN H5_NativeLogCoord | Op2_UnlabSplineConj`：`add=0.6598 px`，`mul=0.6651 px`，`illegal_mul=0.0000`。
- `CNN H5_NativeLogCoord | Op3_UnlabOriginOp`：`add=0.6691 px`，`mul=0.6814 px`，`illegal_mul=0.0000`。
- `CNN H5_NativeLogCoord | Op4a_FreeMLP_WithD`：`add=0.7737 px`，`mul=0.6859 px`，`illegal_mul=0.0000`。
- `CNN H5_NativeLogCoord | Op4b_FreeMLP_NoD`：`add=0.7587 px`，`mul=0.7226 px`，`illegal_mul=0.0000`。
- `CNN H5_NativeLogCoord | Op5_WrongOp_Swap`：`add=0.6887 px`，`mul=0.6657 px`，`illegal_mul=0.0000`。
- `CNN H5_NativeLogCoord | Op6_FewLabel20_Select`：`add=0.6691 px`，`mul=0.6814 px`，`illegal_mul=0.0000`。
- `VIT H1_RawAffine | Op0_Naive`：`add=0.3475 px`，`mul=3.1961 px`，`illegal_mul=0.0000`。
- `VIT H1_RawAffine | Op4b_FreeMLP_NoD`：`add=0.4438 px`，`mul=0.4361 px`，`illegal_mul=0.0000`。
- `VIT H1_RawAffine | Op5_WrongOp_Swap`：`add=0.3357 px`，`mul=0.3890 px`，`illegal_mul=0.0000`。
- `VIT H5_NativeLogCoord | Op4b_FreeMLP_NoD`：`add=0.3712 px`，`mul=0.3269 px`，`illegal_mul=0.0000`。
- `VIT H5_NativeLogCoord | Op5_WrongOp_Swap`：`add=0.2818 px`，`mul=0.2772 px`，`illegal_mul=0.0000`。
- 8坐标高难边界 `affine_shift | Op2_UnlabSplineConj`：`add=0.4470 px`，`mul=0.4737 px`。
- 8坐标高难边界 `area | Op2_UnlabSplineConj`：`add=0.8164 px`，`mul=0.8134 px`。
- 8坐标高难边界 `area | Op3_UnlabOriginPowerOp`：`add=1.3077 px`，`mul=1.1885 px`。
- 8坐标高难边界 `identity | Op2_UnlabSplineConj`：`add=0.4470 px`，`mul=0.4737 px`。
- 8坐标高难边界 `inverse | Op2_UnlabSplineConj`：`add=0.4194 px`，`mul=0.3492 px`。
- 8坐标高难边界 `inverse | Op3_UnlabOriginPowerOp`：`add=0.8066 px`，`mul=0.6914 px`。
- 8坐标高难边界 `log | Op3_UnlabOriginPowerOp`：`add=1.0117 px`，`mul=0.8432 px`。
- 8坐标高难边界 `monotone_learned | Op2_UnlabSplineConj`：`add=0.6081 px`，`mul=0.6272 px`。
- 8坐标高难边界 `monotone_learned | Op3_UnlabOriginPowerOp`：`add=0.5029 px`，`mul=0.4821 px`。
- 8坐标高难边界 `multi_2d | Op2_UnlabSplineConj`：`add=0.6616 px`，`mul=0.6772 px`。
- 8坐标高难边界 `multi_2d | Op3_UnlabOriginPowerOp`：`add=0.7106 px`，`mul=0.6498 px`。
- 8坐标高难边界 `piecewise | Op2_UnlabSplineConj`：`add=0.7715 px`，`mul=0.7913 px`。
- 8坐标高难边界 `piecewise | Op3_UnlabOriginPowerOp`：`add=1.1101 px`，`mul=1.1609 px`。

## 3. Direction B：自适应读出与样本级路由规范冲突追踪

- 样本级路由 `Learnable_SparseGate_Sample` 跨样本同分支一致率均值 = `66.5%`，平均 `add_rmse = 2.2972 px`（印证定理 4：不同分支使用不相容规范会损害跨图关系运算）。
- `Regime2_LinearFrozen_B17Quot`：`Unlabeled_ValSelect_1SE` 选中分布 = `{'H2_LogAffine': 5, 'H1_RawAffine': 5}`，`add_rmse = 0.2530 px`。
- `Regime2_LinearFrozen_B17Std`：`Unlabeled_ValSelect_1SE` 选中分布 = `{'H1_RawAffine': 7, 'H2_LogAffine': 3}`，`add_rmse = 0.5116 px`。
- `Regime3_NonlinearWarped`：`Unlabeled_ValSelect_1SE` 选中分布 = `{'H2_LogAffine': 5, 'H1_RawAffine': 5}`，`add_rmse = 0.4305 px`。
- `Regime1_NativeReady_H0`：`Unlabeled_ValSelect_1SE` 选中分布 = `{'H2_LogAffine': 8, 'H1_RawAffine': 2}`，`add_rmse = 0.3438 px`。
- `Regime3_RealFrozen_AutoEnc`：`Unlabeled_ValSelect_1SE` 选中分布 = `{'H2_LogAffine': 6, 'H1_RawAffine': 4}`，`add_rmse = 0.4251 px`。

## 4. Direction C：原生坍缩与高条件数坐标优化边界

- 真实坍缩记录：`c2_native_stab | cnn | H0_NativeLog_Unstab | seed=202` (`add=2.3585, spearman=0.0000`)。

## 5. Direction E：多维未见旋转角外推相对解析基线的真实差距

- **E1_E3_RotEllipse_UnseenAngle**：解析基线（ImageMoments_2nd=0.0235px）；神经网络最佳 = `('vit', 'EqC4_MatrixExp_8Ray') = 0.6485 px`，最差 = `('cnn', 'Cholesky_SPD_8Ray') = 1173.0473 px`。
- **E4_RotRect_UnseenAngle**：解析基线（RectMoments_Exact_3Cov=0.0180px, ImageMoments_Ellipse_4Cov=2.7292px）；神经网络最佳 = `('vit', 'RectSep_B19Fixed_4Ray') = 4.8117 px`，最差 = `('cnn', 'RectSep_B18Buggy_4Ray') = 94.4046 px`。
- **E5_MixedShape_4Families**：解析基线（无）；神经网络最佳 = `('cnn', 'MixShape_EqC4_8Ray') = 1.8538 px`，最差 = `('cnn', 'MixShape_MatrixExp_8Ray') = 91.5625 px`。
- **E5_DualObject_UnseenDist**：解析基线（Autocorr_SecondaryPeak=3.1391px）；神经网络最佳 = `('cnn', 'DualObj_Unlab_TwoPeakLaw') = 2.5618 px`，最差 = `('cnn', 'DualObj_Supervised_1024GT') = 5.3731 px`。

## 6. Direction F：双向协同演化信息边界（部分观测 vs 完整 8 射线对照）

- `F4_CausalMatrix | Causal_EncToLaw_RandomEnc`：`law_holdout_mse = 0.001469`，`enc_pf_hold_mse = nan`，`enc_pf_geom_rmse = nan`。
- `F4_CausalMatrix | Causal_EncToLaw_StrongEnc`：`law_holdout_mse = 0.001388`，`enc_pf_hold_mse = nan`，`enc_pf_geom_rmse = nan`。
- `F4_CausalMatrix | Causal_EncToLaw_WeakEnc`：`law_holdout_mse = 0.007062`，`enc_pf_hold_mse = nan`，`enc_pf_geom_rmse = nan`。
- `F4_CausalMatrix | Causal_LawToEnc_RandomLaw`：`law_holdout_mse = 0.102339`，`enc_pf_hold_mse = 0.091869`，`enc_pf_geom_rmse = 229.0245`。
- `F4_CausalMatrix | Causal_LawToEnc_StrongLaw`：`law_holdout_mse = 0.001573`，`enc_pf_hold_mse = 0.004354`，`enc_pf_geom_rmse = 4.2965`。
- `F4_CausalMatrix | Causal_LawToEnc_WeakLaw`：`law_holdout_mse = 0.049468`，`enc_pf_hold_mse = 0.062573`，`enc_pf_geom_rmse = 46.1974`。
- `FullObs_8Ray_DirectMathCtrl | CoEvo_Joint_8Ray`：`law_holdout_mse = 0.001507`，`enc_pf_hold_mse = 0.003565`，`enc_pf_geom_rmse = 4.2100`。
- `FullObs_8Ray_DirectMathCtrl | DirectMath_NoEnc_8Ray_CM`：`law_holdout_mse = 0.000693`，`enc_pf_hold_mse = nan`，`enc_pf_geom_rmse = nan`。
- `PartialObs_2Ray_NonSat | CoEvo_EquivSym_2Ray`：`law_holdout_mse = 0.001424`，`enc_pf_hold_mse = 0.005811`，`enc_pf_geom_rmse = 5.1503`。
- `PartialObs_2Ray_NonSat | CoEvo_Joint_2Ray`：`law_holdout_mse = 0.001413`，`enc_pf_hold_mse = 0.005240`，`enc_pf_geom_rmse = 2.6811`。
- `PartialObs_2Ray_NonSat | FixLaw_UpdateEnc_CM`：`law_holdout_mse = 0.039686`，`enc_pf_hold_mse = 0.046798`，`enc_pf_geom_rmse = 23.9991`。
- `PartialObs_2Ray_NonSat | Init_r0`：`law_holdout_mse = 0.039686`，`enc_pf_hold_mse = 0.081051`，`enc_pf_geom_rmse = 32.1274`。
- `PartialObs_2Ray_NonSat | NoEncoder_IndepLaw_CM`：`law_holdout_mse = 0.000790`，`enc_pf_hold_mse = nan`，`enc_pf_geom_rmse = nan`。

## 7. Direction G：受限递归改进的反面核查与防伪 RSI 边界

- `R0_PlainContinuous`（累计步数 `400`，墙钟 `28.5s`）：`gap_right comb=1.7239 px`，`indep_render comb=1.4564 px`，`val-test gap=-0.2284 px`。
- `R1_FixedLawDistill`（累计步数 `400`，墙钟 `44.2s`）：`gap_right comb=17.7885 px`，`indep_render comb=8.4413 px`，`val-test gap=-9.6230 px`。
- `R2_FixedArchJoint`（累计步数 `400`，墙钟 `31.7s`）：`gap_right comb=0.4009 px`，`indep_render comb=0.2853 px`，`val-test gap=-0.0550 px`。
- `R3_FixedAlternating`（累计步数 `400`，墙钟 `16.4s`）：`gap_right comb=0.6215 px`，`indep_render comb=0.4040 px`，`val-test gap=-0.1186 px`。
- `R4_OneShotSelect`（累计步数 `560`，墙钟 `25.7s`）：`gap_right comb=0.5178 px`，`indep_render comb=0.4097 px`，`val-test gap=-0.0672 px`。
- `R5_RandomStructChange`（累计步数 `400`，墙钟 `20.4s`）：`gap_right comb=0.4698 px`，`indep_render comb=0.3602 px`，`val-test gap=-0.0709 px`。
- `R6_FreshFoldVal`（累计步数 `640`，墙钟 `46.0s`）：`gap_right comb=0.3969 px`，`indep_render comb=0.5385 px`，`val-test gap=+0.1695 px`。
- `R6_RecursiveValGuided`（累计步数 `640`，墙钟 `51.6s`）：`gap_right comb=0.3969 px`，`indep_render comb=0.5385 px`，`val-test gap=+0.1695 px`。
- `R7_ComputeMatchedIndep`（累计步数 `640`，墙钟 `33.1s`）：`gap_right comb=0.2090 px`，`indep_render comb=0.1679 px`，`val-test gap=-0.0069 px`。
