# RSL v0.2 Stage B1.8 — 失败案例、反面证据与适用边界自动分析

本文档完全由 `B18/analysis.py` 从原始实验 CSV 自动生成，遵循科研约束 #8、#10–#18，如实记录全部反面证据、非理想案例与适用域边界。

## 1. 预注册假设总览与非 PASS 项追踪

- **H1（B1.7 历史纠偏与独立复算）**：`PASS` — 完成 76 项配对统计重算、32 行 9 维计算预算审计、6 条数学定理纠偏与 10 条勘误表，历史 B14–B17 只读完整性通过。
- **H2（预测头瓶颈因果验证（冻结编码器 0 标签））**：`PASS` — CNN Quot_H1_RawAffine(pseudo_base_only): 0.2551 vs H0 1.9629 px (-87.0%, wins=5/5, p=0.01085); VIT Quot_H1_RawAffine(pseudo_base_pool): 0.1266 vs H0 1.5343 px (-91.8%, wins=5/5, p=0.05212)
- **H3（从零端到端原生数学结构学习与架构归因）**：`PARTIAL` — CNN H1=0.0832/H5=0.6691 vs H0=1.7707 px; vs Quot_AutoEnc=2.3586 (5/5); NewGap[8,12)=0.2507 px; VIT H1=0.3476/H5=0.2692 vs H0=3.0497 px; vs Quot_AutoEnc=2.3586 (5/5); NewGap[8,12)=0.6508 px
- **H4（最小真实监督与数学结构协同优势）**：`FAIL` — CNN 1%: Hybrid_BaseOnly=0.1214 vs CM-Sup+Quot=0.2311 (3/5, +47.4%); CNN 5%: Hybrid_BaseOnly=0.1218 vs CM-Sup+Quot=0.0943 (2/5, -29.1%); VIT 1%: Hybrid_BaseOnly=0.2994 vs CM-Sup+Quot=0.2792 (2/5, -7.2%); VIT 5%: Hybrid_BaseOnly=0.2554 vs CM-Sup+Quot=0.2981 (3/5, +14.3%)
- **H5（最小统一数学结构训练机制与路径等价性）**：`PARTIAL` — CNN L1_DirectStruct_Native=0.0832 vs B17-3Loss=0.7774 px (5/5); C1[Area_r2=3.950px(rho=1.0000), Inv_1overr=5.589px(rho=0.9998), Log_q=1.045px(rho=0.3721)]; VIT L2_SC_Answer_Native=0.1867 vs B17-3Loss=1.5376 px (5/5); C1[Area_r2=5.177px(rho=0.9083), Inv_1overr=7.286px(rho=0.9916), Log_q=1.331px(rho=0.7751)]
- **H6（结构不变性与完整视觉信息共存）**：`PARTIAL` — CNN Vis_Quot_Native_L1: vis4=0.3241 vs Std=5.2766 (-93.9%), vs H0=1.4824 (5/5); full-z R2=0.9862, rank=1.0; VIT Vis_Quot_Native_L1: vis4=0.2221 vs Std=5.7015 (-96.1%), vs H0=1.7594 (5/5); full-z R2=0.9608, rank=1.2
- **H7（渐进式双向协同演化（严格 A–E 分级））**：`PARTIAL` — 冷启动解锁=True; 错误规律阻断=True(mean gate=0.0098); E类双向成立组数=0/10; CNN D5 Enc->Law EI: 0.0432 vs 0.0389 (1/5); VIT D5 Enc->Law EI: 0.0381 vs 0.0403 (4/5);
- **H8（多维视觉关系迁移（椭圆与旋转矩形））**：`PARTIAL` — CNN L2: 0.568 vs H0 2.708 (5/5); L5 RectSep: 216.913 vs SPD 5.286 (1/3); VIT L2: 1.153 vs H0 2.235 (5/5); L5 RectSep: 4.222 vs SPD 278.067 (2/3)
- **H9（数学结构竞争、淘汰与无偏选择（探索性））**：`FAIL` — CV-1SE=35.0%, Norm-BIC=35.0%, MinLabel20=60.0% vs Old_B17_MDL=35.0%, Random=20.0%; OOD NRMSE=0.571 vs Fixed1D=0.921

## 2. Direction A：非法预测率、直接结构 SGD 病态性与乘法比值失配

- **无约束固定坐标（H5a / H5b）非法预测率**：对冻结 B1.7 编码器直接取未校准坐标 `H5a_Coord0` 或无标签 `H5b_UnlabeledPCA1` 时，因输出均值为 0 产生大量 $a \le 0$ 非法尺度预测（非零非法率均值列表如下），不可直接充当尺度读出；而在从零训练中使用 `H5_NativeLogCoord`（指数正值映射）则彻底杜绝非法预测（非法率 `0.0000`）。
  - `('cnn', 'Quot_RSL-Quotient', 'H5a_Coord0', 'none')`：非法率 `0.5622`
  - `('cnn', 'Quot_RSL-Quotient', 'H5b_UnlabeledPCA1', 'unlabeled_pca')`：非法率 `0.5413`
  - `('cnn', 'Std_Base', 'H5a_Coord0', 'none')`：非法率 `0.6415`
  - `('cnn', 'Std_Base', 'H5b_UnlabeledPCA1', 'unlabeled_pca')`：非法率 `0.7162`
  - `('cnn', 'Std_ContStruct', 'H5a_Coord0', 'none')`：非法率 `0.6385`
  - `('cnn', 'Std_ContStruct', 'H5b_UnlabeledPCA1', 'unlabeled_pca')`：非法率 `0.7514`
  - `('cnn', 'Std_RSL-Unified', 'H5a_Coord0', 'none')`：非法率 `0.6204`
  - `('cnn', 'Std_RSL-Unified', 'H5b_UnlabeledPCA1', 'unlabeled_pca')`：非法率 `0.7095`
- **CNN 非平移不变性对 `sc_vis_bp` 拟合的影响**：冻结 CNN `Quot_RSL-Quotient` 上，`H1_RawAffine(pseudo_base_only)` 达 `0.2551 px`，而混入含大平移样本的 `pseudo_base_pool` 退化至 `0.4954 px`（印证 Phase 0 命题 4 中 CNN 存在 `9.36%` 平移漂移，而 ViT 仅 `0.89%`）。

## 3. 原生结构学习的尺度-运算失配（Constraint #14）与最差单一种子剖析

- `CNN Quot_H1_RawAffine`：`add_transfer = 0.0832 px`，`mul_transfer = 0.5011 px`，最差种子 `s105 = 0.1088 px`，非法率 `0.0000`。
- `CNN Quot_H5_NativeLogCoord`：`add_transfer = 0.6691 px`，`mul_transfer = 1.2948 px`，最差种子 `s102 = 2.3585 px`，非法率 `0.0000`。
- `VIT Quot_H1_RawAffine`：`add_transfer = 0.3475 px`，`mul_transfer = 3.1961 px`，最差种子 `s101 = 0.6477 px`，非法率 `0.0000`。
- `VIT Quot_H5_NativeLogCoord`：`add_transfer = 0.2693 px`，`mul_transfer = 0.3469 px`，最差种子 `s103 = 0.4590 px`，非法率 `0.0000`。
- **机理说明**：`H1_RawAffine` 允许非零仿射截距 $a \approx k r + c_0$，在加法迁移 $a_c + a_b - a_a$ 中 $c_0$ 精确抵消，但在原始乘法比值迁移 $a_c a_b / a_a$ 中 $c_0 \ne 0$ 造成系统偏差；相反，`H5_NativeLogCoord`（$a = \exp(0.5 z_0 + \log 12)$）强迫 $c_0 = 0$，从而在加法与乘法迁移上同时保持高精度。

## 4. Direction B：高标签预算下普通监督追平/反超边界与错误规律边界

- `CNN 1% 标签`：`Sup+Quot = 0.1823`，`RSL-Hybrid_BaseOnly = 0.1214`，`RSL-Hybrid(SemiSup) = 0.1733` px。
- `CNN 5% 标签`：`Sup+Quot = 0.1137`，`RSL-Hybrid_BaseOnly = 0.1218`，`RSL-Hybrid(SemiSup) = 0.1869` px。
- `CNN 10% 标签`：`Sup+Quot = 0.1241`，`RSL-Hybrid_BaseOnly = 0.1153`，`RSL-Hybrid(SemiSup) = 0.1827` px。
- `CNN 100% 标签`：`Sup+Quot = 0.1168`，`RSL-Hybrid_BaseOnly = 0.1240`，`RSL-Hybrid(SemiSup) = 0.1861` px。
- `VIT 1% 标签`：`Sup+Quot = 0.2310`，`RSL-Hybrid_BaseOnly = 0.2994`，`RSL-Hybrid(SemiSup) = 0.3384` px。
- `VIT 5% 标签`：`Sup+Quot = 0.3050`，`RSL-Hybrid_BaseOnly = 0.2554`，`RSL-Hybrid(SemiSup) = 0.3518` px。
- `VIT 10% 标签`：`Sup+Quot = 0.2526`，`RSL-Hybrid_BaseOnly = 0.3329`，`RSL-Hybrid(SemiSup) = 0.5539` px。
- `VIT 100% 标签`：`Sup+Quot = 0.3062`，`RSL-Hybrid_BaseOnly = 0.3512`，`RSL-Hybrid(SemiSup) = 0.5334` px。

## 5. Direction D：双向协同演化 B 类（规律超越独立训练）边界审查

- `sparse_nonsat | VeryWeak35 | CNN`：A=True, B=False, C=True, D=False, **E=False** (Law EI: Prog `0.03589` vs IndepCM `0.03189`, wins=`0/3`; PF: `0.1303` vs `0.2258`, wins=`3/3`)。
- `sparse_nonsat | VeryWeak35 | VIT`：A=True, B=False, C=True, D=True, **E=False** (Law EI: Prog `0.03533` vs IndepCM `0.03203`, wins=`0/3`; PF: `0.2984` vs `0.6286`, wins=`3/3`)。
- `standard | HighQuality | CNN`：A=False, B=False, C=True, D=True, **E=False** (Law EI: Prog `0.03393` vs IndepCM `0.03174`, wins=`0/3`; PF: `0.0447` vs `0.1287`, wins=`3/3`)。
- `standard | HighQuality | VIT`：A=False, B=False, C=True, D=False, **E=False** (Law EI: Prog `0.0363` vs IndepCM `0.03173`, wins=`1/3`; PF: `0.129` vs `0.2279`, wins=`3/3`)。
- `standard | Medium100 | CNN`：A=True, B=False, C=True, D=True, **E=False** (Law EI: Prog `0.03574` vs IndepCM `0.03273`, wins=`0/5`; PF: `0.0538` vs `0.1419`, wins=`5/5`)。
- `standard | Medium100 | VIT`：A=True, B=False, C=True, D=False, **E=False** (Law EI: Prog `0.03573` vs IndepCM `0.03341`, wins=`2/5`; PF: `0.1282` vs `0.2978`, wins=`5/5`)。
- `standard | Random | CNN`：A=True, B=False, C=True, D=False, **E=False** (Law EI: Prog `0.04106` vs IndepCM `0.03168`, wins=`0/5`; PF: `0.099` vs `0.1184`, wins=`3/5`)。
- `standard | Random | VIT`：A=True, B=False, C=True, D=False, **E=False** (Law EI: Prog `0.04146` vs IndepCM `0.03232`, wins=`0/5`; PF: `0.2262` vs `0.3281`, wins=`5/5`)。
- `standard | VeryWeak35 | CNN`：A=True, B=False, C=True, D=False, **E=False** (Law EI: Prog `0.03828` vs IndepCM `0.03188`, wins=`0/5`; PF: `0.0997` vs `0.1228`, wins=`3/5`)。
- `standard | VeryWeak35 | VIT`：A=True, B=False, C=True, D=False, **E=False** (Law EI: Prog `0.03767` vs IndepCM `0.03189`, wins=`0/5`; PF: `0.1373` vs `0.4194`, wins=`5/5`)。

## 6. Direction F3：多维纯前向神经网络 vs 强解析数学基线差距

- **L2_AxisEllipse_ExtremeOOD**：解析基线（ImageMoments_2nd=0.202px）；纯前向神经网络最佳：`('cnn', 'Ell2_H1Lin_SC') = 0.568 px`。
- **L3_RotEllipse_UnseenAngle**：解析基线（ImageMoments_2nd=0.024px）；纯前向神经网络最佳：`('vit', 'Ell3_H0_DirectStruct') = 4.375 px`。
- **L4_Composite_PosRotIllum**：解析基线（ImageMoments_2nd=0.023px）；纯前向神经网络最佳：`('cnn', 'Ell3_Quot_H2Lin') = 4.829 px`。
- **L5_SolidRectangles_UnseenAngle**：解析基线（ImageMoments_Ellipse_4Cov=2.729px, RectMoments_Exact_3Cov=0.018px）；纯前向神经网络最佳：`('vit', 'Rect_Exact_RectSep_H2Lin') = 4.222 px`。

## 7. Direction E：结构选择错误案例追踪

- `CV-1SE` 误选：`Circles seed=101` 选了 `C5_3D_SPD`（真实最小结构：`C2_1D_ScaleRatio|C3_1D_LogScale`，`val_odd_mse=0.000351`）。
- `CV-1SE` 误选：`Circles seed=104` 选了 `C5_3D_SPD`（真实最小结构：`C2_1D_ScaleRatio|C3_1D_LogScale`，`val_odd_mse=0.000284`）。
- `CV-1SE` 误选：`AxisEllipses seed=101` 选了 `C5_3D_SPD`（真实最小结构：`C4_2D_AxialRatio`，`val_odd_mse=0.000454`）。
- `CV-1SE` 误选：`AxisEllipses seed=102` 选了 `C5_3D_SPD`（真实最小结构：`C4_2D_AxialRatio`，`val_odd_mse=0.000633`）。
- `CV-1SE` 误选：`AxisEllipses seed=103` 选了 `C5_3D_SPD`（真实最小结构：`C4_2D_AxialRatio`，`val_odd_mse=0.000465`）。
- `CV-1SE` 误选：`AxisEllipses seed=104` 选了 `C5_3D_SPD`（真实最小结构：`C4_2D_AxialRatio`，`val_odd_mse=0.00035`）。
- `CV-1SE` 误选：`RotEllipses seed=103` 选了 `C6_2D_RectSeparable`（真实最小结构：`C5_3D_SPD`，`val_odd_mse=0.001584`）。
- `CV-1SE` 误选：`RotEllipses seed=105` 选了 `C6_2D_RectSeparable`（真实最小结构：`C5_3D_SPD`，`val_odd_mse=0.001548`）。
- `CV-1SE` 误选：`Rectangles seed=101` 选了 `C5_3D_SPD`（真实最小结构：`C6_2D_RectSeparable`，`val_odd_mse=0.000802`）。
- `CV-1SE` 误选：`Rectangles seed=102` 选了 `C5_3D_SPD`（真实最小结构：`C6_2D_RectSeparable`，`val_odd_mse=0.00099`）。
- `CV-1SE` 误选：`Rectangles seed=103` 选了 `C5_3D_SPD`（真实最小结构：`C6_2D_RectSeparable`，`val_odd_mse=0.00091`）。
- `CV-1SE` 误选：`Rectangles seed=104` 选了 `C5_3D_SPD`（真实最小结构：`C6_2D_RectSeparable`，`val_odd_mse=0.000597`）。
- `CV-1SE` 误选：`Rectangles seed=105` 选了 `C5_3D_SPD`（真实最小结构：`C6_2D_RectSeparable`，`val_odd_mse=0.000754`）。
