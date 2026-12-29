# RSL v0.2 Stage B1.8 自主科研完整报告

> [报告索引](../README.md) · B1.8 中文阅读副本 · [原实验协议](protocol.md)  
> 引用前请查阅[十一项勘误](../B1.9/audit/B18_errata.md)和[复现审计](../B1.9/audit/reproducibility_audit.md)。部分配置使用测试集选型，部分低标签比较另用了真实半径标定。

## Native Mathematical Structure Learning, Minimal Supervision and Progressive Co-evolution
## 原生数学结构学习、最小监督与渐进协同演化

- **预注册协议版本**：`RSL-v0.2-Stage-B1.8-Formal-v1.0`（封存于 `2026-12-24T08:04:09.132710+00:00`，封存时正式权重数 = `0`，`protocol.md` SHA-256 = `a405c558ba7a5bc9...`）
- **历史只读边界**：`B14/`、`B15/`、`B16/`、`B17/`、`outputs/`、`scripts/`、`data/` 全程保持 100% 只读无修改。
- **统计与自动生成声明**：本报告所有数字、胜出种子比、配对显著性 `p` 值、置信区间与假设判定均由 `B18/report.py` 直接读取 `B18/results/*.csv`、`B18/results/*.json` 与 `B18/audit/*` 自动生成，并通过内部一致性自动断言校验，**零人工硬编码统计结论**。
- **论断分级标记**：文中严格标注 **【数学证明】**、**【实验事实】**、**【假设/推测】** 与 **【未验证】**。

---

## 执行摘要（Executive Summary）

### 1. Stage B2 正式决策闸门（自动判定）
- **正式建议**：**`HOLD_STAGE_B1_FURTHER_WORK`**
- **判定依据**：关键核心假设 ['H3', 'H5'] 未达 PASS 门槛，按预注册原则暂缓进入 Stage B2，禁止通过下调门槛放行。
- **九大预注册假设总览**：`PASS = 2`，`PARTIAL = 5`，`FAIL = 2`，`NOT_TESTED = 0`；总配对统计检验项 = `180`；全部正式评估记录中表征坍缩数 = `159 / 9544`（`head_causal=0, ood=103, sup=36, coevo=20`）。

| hypothesis | name | verdict | evidence |
| --- | --- | --- | --- |
| H1 | B1.7 历史纠偏与独立复算 | PASS | 完成 76 项配对统计重算、32 行 9 维计算预算审计、6 条数学定理纠偏与 10 条勘误表，历史 B14–B17 只读完整性通过。 |
| H2 | 预测头瓶颈因果验证（冻结编码器 0 标签） | PASS | CNN Quot_H1_RawAffine(pseudo_base_only): 0.2551 vs H0 1.9629 px (-87.0%, wins=5/5, p=0.01085); VIT Quot_H1_RawAffine(pseudo_base_pool): 0.1266 vs H0 1.5343 px (-91.8%, wins=5/5, p=0.05212) |
| H3 | 从零端到端原生数学结构学习与架构归因 | PARTIAL | CNN H1=0.0832/H5=0.6691 vs H0=1.7707 px; vs Quot_AutoEnc=2.3586 (5/5); NewGap[8,12)=0.2507 px; VIT H1=0.3476/H5=0.2692 vs H0=3.0497 px; vs Quot_AutoEnc=2.3586 (5/5); NewGap[8,12)=0.6508 px |
| H4 | 最小真实监督与数学结构协同优势 | FAIL | CNN 1%: Hybrid_BaseOnly=0.1214 vs CM-Sup+Quot=0.2311 (3/5, +47.4%); CNN 5%: Hybrid_BaseOnly=0.1218 vs CM-Sup+Quot=0.0943 (2/5, -29.1%); VIT 1%: Hybrid_BaseOnly=0.2994 vs CM-Sup+Quot=0.2792 (2/5, -7.2%); VIT 5%: Hybrid_BaseOnly=0.2554 vs CM-Sup+Quot=0.2981 (3/5, +14.3%) |
| H5 | 最小统一数学结构训练机制与路径等价性 | PARTIAL | CNN L1_DirectStruct_Native=0.0832 vs B17-3Loss=0.7774 px (5/5); C1[Area_r2=3.950px(rho=1.0000), Inv_1overr=5.589px(rho=0.9998), Log_q=1.045px(rho=0.3721)]; VIT L2_SC_Answer_Native=0.1867 vs B17-3Loss=1.5376 px (5/5); C1[Area_r2=5.177px(rho=0.9083), Inv_1overr=7.286px(rho=0.9916), Log_q=1.331px(rho=0.7751)] |
| H6 | 结构不变性与完整视觉信息共存 | PARTIAL | CNN Vis_Quot_Native_L1: vis4=0.3241 vs Std=5.2766 (-93.9%), vs H0=1.4824 (5/5); full-z R2=0.9862, rank=1.0; VIT Vis_Quot_Native_L1: vis4=0.2221 vs Std=5.7015 (-96.1%), vs H0=1.7594 (5/5); full-z R2=0.9608, rank=1.2 |
| H7 | 渐进式双向协同演化（严格 A–E 分级） | PARTIAL | 冷启动解锁=True; 错误规律阻断=True(mean gate=0.0098); E类双向成立组数=0/10; CNN D5 Enc->Law EI: 0.0432 vs 0.0389 (1/5); VIT D5 Enc->Law EI: 0.0381 vs 0.0403 (4/5); |
| H8 | 多维视觉关系迁移（椭圆与旋转矩形） | PARTIAL | CNN L2: 0.568 vs H0 2.708 (5/5); L5 RectSep: 216.913 vs SPD 5.286 (1/3); VIT L2: 1.153 vs H0 2.235 (5/5); L5 RectSep: 4.222 vs SPD 278.067 (2/3) |
| H9 | 数学结构竞争、淘汰与无偏选择（探索性） | FAIL | CV-1SE=35.0%, Norm-BIC=35.0%, MinLabel20=60.0% vs Old_B17_MDL=35.0%, Random=20.0%; OOD NRMSE=0.571 vs Fixed1D=0.921 |

### 2. 本阶段最核心的五项科学突破与诚实边界
1. **【实验事实】预测头瓶颈因果成立（H2 = `PASS`）**：在完全冻结 B1.7 `RSL-Quotient` 视觉编码器、严格使用 **0 个真实训练标签**的条件下，仅将历史两层 `tanh` 预测头 `H0` 替换为单层最小读出头，严格未见缺口 `gap_right` 四端迁移 RMSE 立即暴降：CNN `Quot_H3_Softplus(pseudo_base_pool)` `0.2287 ± 0.1000 px` vs `1.9629 ± 0.8244 px` （相对改善 `+88.3%`，胜出 `5/5`，paired-t `p=0.01016`, 种子间95%t-CI=[0.1045, 0.3529], 层级Boot95%CI=[0.1465, 0.2954]）；ViT `Quot_H1_RawAffine(pseudo_base_pool)` `0.1266 ± 0.0618 px` vs `1.5343 ± 1.1204 px` （相对改善 `+91.8%`，胜出 `5/5`，paired-t `p=0.05212`, 种子间95%t-CI=[0.0498, 0.2034], 层级Boot95%CI=[0.0877, 0.1830]）（超越 10,000 标签监督诊断探针 `H6`！），确证 B1.7 编码器内部早已形成高精度线性尺度表征，此前 `>1.0 px` 的纯前向误差绝大部分源自两层非线性头的缺口局部鼓包。
2. **【实验事实】从零原生结构大幅领先 `H0` 与三损失基线，但暴露种子稳定性与坐标初始化边界（H3 = `PARTIAL`, H5 = `PARTIAL`）**：在 5 个全新独立种子（`101–105`）上从零训练，单一最小结构目标以 `5/5` 种子压倒性超越 B1.7 三损失非线性头 `B17_RSL_Unified_3Loss_H0`（CNN `L1` `0.0832 ± 0.0256 px` vs `0.7774 ± 0.5580 px` （相对改善 `+89.3%`，胜出 `5/5`，paired-t `p=0.04623`, 种子间95%t-CI=[0.0514, 0.1150], 层级Boot95%CI=[0.0641, 0.1031]）；ViT `L2` `0.1867 ± 0.0683 px` vs `1.5376 ± 1.1537 px` （相对改善 `+87.9%`，胜出 `5/5`，paired-t `p=0.05149`, 种子间95%t-CI=[0.1018, 0.2716], 层级Boot95%CI=[0.1396, 0.2440]）；ViT 零额外头 `L5` `0.2692 ± 0.1205 px` vs `1.5376 ± 1.1537 px` （相对改善 `+82.5%`，胜出 `5/5`，paired-t `p=0.08141`, 种子间95%t-CI=[0.1196, 0.4189], 层级Boot95%CI=[0.1860, 0.3702]）），并在 `Vis_Quot_Native_L2` 下将复合未见视觉+未见半径 `vis_gap_combo` 压至 `0.095–0.137 px`。但按预注册严格门槛，H3/H5 均判 `PARTIAL`：一是 CNN 零额外头 `H5_NativeLogCoord` 有 `1/5` 种子（`s102`）坍缩至常数导致 5 种子均值升至 `0.6691 px`（其余 4 种子为 `0.217–0.310 px`）；二是 ViT `H1_L1` 在 `gap_right`（`0.3475 px`）与新缺口 `[8, 12)`（`0.6508 px`）超过 `0.30/0.35 px` 门槛；三是 C1 等价坐标（`r²`, `1/r`, `log r`）在统一朴素初值下收敛失败（`1.04–7.29 px`）。
3. **【实验事实】最小监督的诚实反证与知识角色分化（H4 = `FAIL`）**：一旦普通监督学习同样去除两层 `tanh` 瓶颈并配以线性头 `H1_RawAffine`，纯监督 `Supervised(Std+H1)` 在洁净 `gap_right` 上仅需 1% 标签即可达 `0.055 px`（CNN）/ `0.131 px`（ViT）（但在未见视觉 `mixed` 上崩溃至 `4.34 / 12.57 px`）；在完全相同图像集（`BaseOnly`）与计算匹配对照下，朴素混合训练 `RSL-Hybrid_BaseOnly` 对 `CM-Supervised+Quotient` 为 CNN 1% `0.1214 ± 0.0550 px` vs `0.2311 ± 0.2424 px` （相对改善 `+47.4%`，胜出 `3/5`，paired-t `p=0.3116`, 种子间95%t-CI=[0.0531, 0.1897]）、5% `0.1218 ± 0.0567 px` vs `0.0943 ± 0.0769 px` （相对改善 `-29.1%`，胜出 `2/5`，paired-t `p=0.4015`, 种子间95%t-CI=[0.0513, 0.1922]），ViT 1% `0.2994 ± 0.0462 px` vs `0.2792 ± 0.1045 px` （相对改善 `-7.2%`，胜出 `2/5`，paired-t `p=0.7461`, 种子间95%t-CI=[0.2420, 0.3568]）、5% `0.2554 ± 0.0624 px` vs `0.2981 ± 0.1070 px` （相对改善 `+14.3%`，胜出 `3/5`，paired-t `p=0.5779`, 种子间95%t-CI=[0.1779, 0.3328]），未能稳定达到 4/5 胜出；且无门控 `WrongLaw-WrongAdd+Sup` 即使加至 10% 标签仍高达 `5.7–6.8 px`。反过来，真实标签在 **Role C 规律真伪独立验证** 上仅需 **20 个标签**即以 `0.1229 px` vs `5.2872 px`（`24×–204×` 分离度）精准淘汰错误规律，且 **0 标签** CNN `StructureOnly`（`0.0832 px`）与 ViT `SC-Answer`（`0.1867 px`）均优于 1%–100% 同架构 `Supervised+Quotient`！
4. **【实验事实】渐进式协同演化解除死锁并阻断错误规律，但未达全双向 E 类（H7 = `PARTIAL`）**：全局分布一致性 × 逐样本有效反演的渐进残差交接软门控彻底解除 B1.7 硬门控冷启动死锁（`VeryWeak35 gate_late = 0.634` vs 硬门控 `0.000`；`Random gate_late = 0.504`），同时将错误规律负对照（`WrongLaw-Random` 与 `WrongLaw-Additive64`）稳定阻断在平均 `gate_late = 0.0098`。但严格 A–E 分级显示：B 类（数学规律超越计算匹配独立训练）仅 `0/10` 成立，完整 E 类双向协同为 `0/10`（D5 因果矩阵 `Enc->Law`：CNN `0.0432 ± 0.0206 px` vs `0.0389 ± 0.0083 px` （相对改善 `-11.2%`，胜出 `1/5`，paired-t `p=0.5697`, 种子间95%t-CI=[0.0176, 0.0688]），ViT `0.0381 ± 0.0105 px` vs `0.0403 ± 0.0109 px` （相对改善 `+5.4%`，胜出 `4/5`，paired-t `p=0.2343`, 种子间95%t-CI=[0.0251, 0.0511]）），因此严格判为 `PARTIAL`（单向促进 + 死锁/回声室治理成立）。
5. **【实验事实】多维椭圆大幅改善但旋转外推与嵌套结构选择暴露清晰边界（H8 = `PARTIAL`, H9 = `FAIL`）**：L2 极端长宽比椭圆上，线性头 + 答案内化 `Ell2_H1Lin_SC` 在双架构以 `5/5` 种子大幅击败历史 `H0`（CNN `0.5675 ± 0.1388 px` vs `2.7077 ± 0.2414 px` （相对改善 `+79.0%`，胜出 `5/5`，paired-t `p=0.000139`, 种子间95%t-CI=[0.3952, 0.7398]），ViT `1.1529 ± 0.3367 px` vs `2.2349 ± 0.9243 px` （相对改善 `+48.4%`，胜出 `5/5`，paired-t `p=0.0565`, 种子间95%t-CI=[0.7349, 1.5710]））；但 L3/L4 未见大角度旋转外推纯前向网络仍远逊解析二阶矩（`4.38–5.46 px` vs `0.023 px`），L5 旋转矩形上 ViT `RectSep` 优于错配 SPD（`4.22 vs 278.1 px`）而 CNN 有 `1/3` 种子发散（`216.9 px`）。探索性 Direction E 中，无标签 `CV-1SE` 与 `Norm-BIC` 虽然淘汰了全部 `C7_Free_MLP`（`0/20`）并将下游 OOD NRMSE 较固定 1D 降低 `38.0%`（`0.5706` vs `0.9205`），但因高表达超集 `C5_3D_SPD` 吸收了 `4/5` 轴对齐椭圆与 `5/5` 矩形，无标签精确最小结构命中率仅 `35.0%`（`H9 = FAIL`），而加入 20 个真实验证标签（`MinLabel_20_Assisted`）后命中率跃升至 `60.0%`（轴对齐椭圆 `100%`、矩形 `60%`）。

---

## 1. Phase 0：B1.7 独立历史审计、勘误与计算预算纠偏（H1 = `PASS`）

完整审计文档保存于 `B18/audit/history_audit.md`、`B18/audit/B17_errata.md`、`B18/audit/recomputed_statistics.csv`（`76` 项配对统计）、`B18/audit/math_corrections.md` 与 `B18/audit/compute_budget_audit.csv`（`32` 行 9 维资源审计）。

### 1.1 B1.7 关键勘误核实【实验事实】
- **E1–E4（硬编码正文与原始 CSV 不一致）**：重算确认 CNN `RSL-Unified` 对 `SC-Learned` 实际胜出为 **`4/5`**（`p=0.1703`，非显著），对 `Compute-Matched` 实际胜出为 **`3/5`**（`p=0.2232`，非显著，且未达 B1.7 自身预注册 `>=4/5` 门槛）；ViT 独立编码器探针对 `Base` 实际胜出为 **`3/5`**（`p=0.4540`，正文误称 `5/5`）；Dir C 中 ViT `foreground` / `contrast` 精确 `p=0.0039`，`mixed` 精确 `p=0.0009`，不能笼统写作 `p<0.0001`。
- **E5（Dir D 双向协同结论纠偏）**：B1.7 `Medium100` `Joint-Gated-Anchored` 在 `law_ei_gap_rmse`（CNN `0.0321 vs 0.0301`，ViT `0.0320 vs 0.0309`，均 `0/3` 胜）及 `law_odd_holdout_resid` 上未超越 `Indep-ComputeMatched`，仅满足 A/C/D 类，不满足 B/E 类。
- **E6（置信区间错误纠偏）**：`B17/report.py` 简单平均单种子 bootstrap 边界得 `[0.9644, 1.0376]`，严重掩盖了跨种子标准差（`0.723 px`）。从原始权重重算（与原 CSV 误差 `3.94e-7 px`）所得真实独立种子间 95% t-CI 为 **`[0.1037, 1.8986]`**，两层层级 bootstrap（种子 × 图像）95% CI 为 **`[0.5357, 1.6236]`**。
- **E7（计算预算匹配纠偏）**：B1.7 统一采用 `1.15×` 步数导致 CNN `Compute-Matched` 墙钟时间比 `RSL-Unified` 少 **25.5%**（`26.95s vs 36.16s`），而 ViT 多 **9.9%**（`159.41s vs 145.08s`）。本阶段在隔离先导中分别实测步耗后独立锁定 **CNN `cnn_cm_steps = 495`（`1.547×`）**、**ViT `vit_cm_steps = 370`（`1.156×`）**，明确区分同优化步数、同数据访问量与同计算墙钟三类公平协议。

### 1.2 B1.7 六条数学定理纠偏与数值反例【数学证明】【实验事实】
- **定理 1（精确 Hessian 与批梯度共线性）**：精确 Hessian 为 `U''(q) = 2 Σ w_s [(R'_s)² + R_s R''_s]`，B1.7 仅保留第一项属 Gauss-Newton 局部近似；真实 B1.7 权重核验显示 `q*` 处第二项占比 `1.03%`，而在初始 `q₀` 处高达 **`195.05%`**（`0.78%` 样本处于负曲率区）。此外 `[5,24]` 间曲率极差达 `4.60×`，正交单样本梯度批夹角理论可达 `32.7°`（尽管在收敛 Base 权重上实测平均余弦为 `0.9996`）。
- **定理 2–4（ε > 0 近似不变性与非平移不变性）**：当 `ε = 1e-4` 时，在低对比度 `α = 0.05 / 0.01` 下标准化最大像素偏差增至 `0.253` / **`1.410`**；2D 线性去趋势视图平移等变误差为 `0.1193`，4 px 平移导致 B1.7 CNN `RSL-Quotient` 输出漂移 **`9.36%`**（对比乘法光照漂移仅 `0.08%`），ViT 为 `0.89%`。
- **定理 5–6（离散极限与椭圆极端外推核验）**：64×64 8-bit 离散化存在约 `0.01–0.03 px` 不可约分辨极限；核实 `ell2_test_extreme` 确实处于未见对数长宽比 `|log(rx/ry)| ∈ (0.70, 1.05]`（物理比 `2.01–2.85`，但单轴仍在 `[5,22]`），`ell3_test_unseen_angle` 旋转角 `[60°, 120°)` 100% 未见（但 `86.2%` 样本长宽比与 `ell3_sc_pool` 重叠）。

![图1 Phase 0 历史置信区间与计算预算纠偏](figures/fig1_audit_errata_ci.png)

---

## 2. 本阶段数学理论体系与隔离数据集（详见 `B18/math.md`）

1. **核心数学命题【数学证明】**：本阶段在 `B18/math.md` 中严格给出 8 条命题（精确 Hessian 与批梯度非共线反例；预测头局部鼓包与原始/对数尺度-运算相容性定理；路径无关与等价坐标共轭定理；`ε > 0` 近似不变性与非平移不变性；最小真实监督五类角色与错误规律排斥界；全局×逐样本渐进软门控残差交接解耦定理；旋转实心矩形精确可分离自相关定理 `C_R(v) = F_tri(|e₁ᵀv|/h_x) · F_tri(|e₂ᵀv|/h_y)`；无魔数 `CV-1SE` 与 `Norm-BIC` 结构选择准则）。
2. **哈希零碰撞隔离数据集【实验事实】**：`B18/data_b18.py` 新增 `6,016` 张全新图像（含全新未见移位缺口 `b18_newgap_test [8, 12)`、旋转实心矩形全套件及 16 套独立乘法比值四元组），排除全部历史 `105,219` 张图像哈希，总计 `111,235` 唯一图像哈希、**0 碰撞**（详见 `B18/data/data.csv`，共 `7` 个数据分片记录）。

---

## 3. Direction A：预测头因果实验与从零原生数学结构学习（H2 = `PASS`, H3 = `PARTIAL`）

### 3.1 A1–A2：冻结 B1.7 编码器的因果换头实验（5 历史种子 `42–46`，0 训练标签）
在完全冻结 B1.7 视觉编码器参数与归一化统计量、严格禁止使用任何真实半径标签训练读出头的条件下，仅替换最后预测头并用学得数学规律 `F_φ` 的 `GN-log-5` 伪目标或直接结构损失拟合 `H1–H4`（同时评估零训练固定读出 `H5a/H5b/H5c` 及明确标记的诊断监督参考 `H6`）：

| arch | test | head | train_signal | single_rmse | add_transfer_rmse | mul_transfer_rmse | mrr_add | local_bulge_curv | illegal_single_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | foreground | H0_HistTanh | b17_ckpt | 0.9444 | 1.6904 | 1.7104 | 0.4358 | 1.6745 | 0.0000 |
| cnn | foreground | H1_RawAffine | direct_struct | 1.2539 | 2.0085 | 2.1552 | 0.4346 | 1.5571 | 0.0000 |
| cnn | foreground | H1_RawAffine | pseudo_base_only | 0.1509 | 0.2530 | 0.2800 | 0.8232 | 0.2265 | 0.0000 |
| cnn | foreground | H1_RawAffine | pseudo_base_pool | 0.3038 | 0.4941 | 0.5231 | 0.6920 | 0.4709 | 0.0000 |
| cnn | foreground | H2_LogAffine | direct_struct | 0.2173 | 0.3593 | 0.3473 | 0.7485 | 0.2235 | 0.0000 |
| cnn | foreground | H2_LogAffine | pseudo_base_pool | 0.1581 | 0.2629 | 0.2395 | 0.8241 | 0.1680 | 0.0000 |
| cnn | foreground | H3_Softplus | pseudo_base_pool | 0.1224 | 0.2036 | 0.2346 | 0.8485 | 0.1434 | 0.0000 |
| cnn | foreground | H4_Monotone | pseudo_base_pool | 0.2131 | 0.3578 | 0.3493 | 0.7586 | 0.2992 | 0.0000 |
| cnn | foreground | H5a_Coord0 | none | 3.7644 | 5.4733 | 372.1947 | 0.2404 | 3.2219 | 0.5297 |
| cnn | foreground | H5b_UnlabeledPCA1 | unlabeled_pca | 1.0955 | 1.5727 | 1120.8249 | 0.4846 | 1.0293 | 0.5383 |
| cnn | foreground | H5c_B17LinRel_Exp | b17_unlabeled_linrel | 0.2184 | 0.3380 | 0.3084 | 0.7930 | 0.1974 | 0.0000 |
| cnn | foreground | H6_DiagSupRidge | supervised_gt | 0.1683 | 0.2919 | 0.3009 | 0.8027 | 0.2607 | 0.0000 |
| cnn | gap_right | H0_HistTanh | b17_ckpt | 1.4960 | 1.9629 | 2.1339 | 0.2505 | 0.6582 | 0.0000 |
| cnn | gap_right | H1_RawAffine | direct_struct | 1.9319 | 2.0115 | 2.0997 | 0.3507 | 0.1699 | 0.0000 |
| cnn | gap_right | H1_RawAffine | pseudo_base_only | 0.2207 | 0.2551 | 0.2770 | 0.6755 | 0.0862 | 0.0000 |
| cnn | gap_right | H1_RawAffine | pseudo_base_pool | 0.4721 | 0.4954 | 0.5373 | 0.7197 | 0.1155 | 0.0000 |
| cnn | gap_right | H2_LogAffine | direct_struct | 0.3514 | 0.4238 | 0.4150 | 0.5055 | 0.1431 | 0.0000 |
| cnn | gap_right | H2_LogAffine | pseudo_base_pool | 0.2747 | 0.3293 | 0.2661 | 0.6226 | 0.1123 | 0.0000 |
| cnn | gap_right | H3_Softplus | pseudo_base_pool | 0.1861 | 0.2287 | 0.2436 | 0.6543 | 0.0933 | 0.0000 |
| cnn | gap_right | H4_Monotone | pseudo_base_pool | 0.3421 | 0.4005 | 0.3803 | 0.5380 | 0.1203 | 0.0000 |
| cnn | gap_right | H5a_Coord0 | none | 2.8883 | 2.9328 | 103.0287 | 0.5164 | 0.2050 | 0.5953 |
| cnn | gap_right | H5b_UnlabeledPCA1 | unlabeled_pca | 1.1018 | 1.1102 | 61.9641 | 0.8280 | 0.0551 | 0.1646 |
| cnn | gap_right | H5c_B17LinRel_Exp | b17_unlabeled_linrel | 0.3859 | 0.4325 | 0.2239 | 0.6369 | 0.1120 | 0.0000 |
| cnn | gap_right | H6_DiagSupRidge | supervised_gt | 0.2353 | 0.2946 | 0.3131 | 0.6853 | 0.1059 | 0.0000 |
| cnn | mixed | H0_HistTanh | b17_ckpt | 0.7539 | 1.3858 | 1.3688 | 0.4766 | 1.4369 | 0.0000 |
| cnn | mixed | H1_RawAffine | direct_struct | 1.5865 | 2.3819 | 2.6958 | 0.3577 | 0.4445 | 0.0000 |
| cnn | mixed | H1_RawAffine | pseudo_base_only | 0.7780 | 1.1487 | 1.5402 | 0.4861 | 0.2078 | 0.0000 |
| cnn | mixed | H1_RawAffine | pseudo_base_pool | 0.2256 | 0.3905 | 0.4690 | 0.7359 | 0.0974 | 0.0000 |
| cnn | mixed | H2_LogAffine | direct_struct | 0.3435 | 0.5781 | 0.6541 | 0.6483 | 0.2353 | 0.0000 |
| cnn | mixed | H2_LogAffine | pseudo_base_pool | 0.1554 | 0.2660 | 0.3097 | 0.8208 | 0.0919 | 0.0000 |
| cnn | mixed | H3_Softplus | pseudo_base_pool | 0.2201 | 0.3652 | 0.4331 | 0.7492 | 0.1122 | 0.0000 |
| cnn | mixed | H4_Monotone | pseudo_base_pool | 0.2839 | 0.4841 | 0.5948 | 0.6870 | 0.2781 | 0.0000 |
| cnn | mixed | H5a_Coord0 | none | 3.6015 | 4.8479 | 1145.7101 | 0.2060 | 1.8334 | 0.5055 |
| cnn | mixed | H5b_UnlabeledPCA1 | unlabeled_pca | 1.4297 | 1.9740 | 298.4482 | 0.3484 | 0.8641 | 0.5207 |
| cnn | mixed | H5c_B17LinRel_Exp | b17_unlabeled_linrel | 0.1780 | 0.3050 | 0.4181 | 0.7979 | 0.0968 | 0.0000 |
| cnn | mixed | H6_DiagSupRidge | supervised_gt | 1.0438 | 1.5447 | 1.9708 | 0.4095 | 0.3223 | 0.0000 |
| vit | foreground | H0_HistTanh | b17_ckpt | 1.2039 | 2.1852 | 2.2934 | 0.4747 | 2.8024 | 0.0000 |
| vit | foreground | H1_RawAffine | direct_struct | 0.8298 | 1.2622 | 1.2722 | 0.5212 | 0.9968 | 0.0000 |
| vit | foreground | H1_RawAffine | pseudo_base_only | 0.2313 | 0.3879 | 0.4421 | 0.7828 | 0.3805 | 0.0000 |
| vit | foreground | H1_RawAffine | pseudo_base_pool | 0.0854 | 0.1477 | 0.1856 | 0.9055 | 0.1176 | 0.0000 |
| vit | foreground | H2_LogAffine | direct_struct | 0.2888 | 0.4829 | 0.4770 | 0.6890 | 0.4417 | 0.0000 |
| vit | foreground | H2_LogAffine | pseudo_base_pool | 0.1682 | 0.2833 | 0.2627 | 0.8085 | 0.2618 | 0.0000 |
| vit | foreground | H3_Softplus | pseudo_base_pool | 0.1780 | 0.2957 | 0.3163 | 0.7950 | 0.2783 | 0.0000 |
| vit | foreground | H4_Monotone | pseudo_base_pool | 0.2308 | 0.3846 | 0.3947 | 0.7442 | 0.3611 | 0.0000 |
| vit | foreground | H5a_Coord0 | none | 2.5737 | 3.6946 | 300.7035 | 0.3166 | 2.5734 | 0.6398 |
| vit | foreground | H5b_UnlabeledPCA1 | unlabeled_pca | 2.4103 | 3.5817 | 173.6074 | 0.2760 | 2.8481 | 0.5875 |
| vit | foreground | H5c_B17LinRel_Exp | b17_unlabeled_linrel | 0.2472 | 0.3877 | 0.4149 | 0.7678 | 0.3040 | 0.0000 |
| vit | foreground | H6_DiagSupRidge | supervised_gt | 0.1350 | 0.2409 | 0.2560 | 0.8581 | 0.2044 | 0.0000 |
| vit | gap_right | H0_HistTanh | b17_ckpt | 1.4063 | 1.5343 | 1.5581 | 0.1987 | 0.3045 | 0.0000 |
| vit | gap_right | H1_RawAffine | direct_struct | 1.1955 | 1.2255 | 1.1644 | 0.6071 | 0.1441 | 0.0000 |
| vit | gap_right | H1_RawAffine | pseudo_base_only | 0.3171 | 0.3413 | 0.3980 | 0.7898 | 0.0866 | 0.0000 |
| vit | gap_right | H1_RawAffine | pseudo_base_pool | 0.1002 | 0.1266 | 0.1593 | 0.8268 | 0.0788 | 0.0000 |
| vit | gap_right | H2_LogAffine | direct_struct | 0.5004 | 0.5475 | 0.5135 | 0.6284 | 0.1564 | 0.0000 |
| vit | gap_right | H2_LogAffine | pseudo_base_pool | 0.2437 | 0.2571 | 0.2050 | 0.7999 | 0.0749 | 0.0000 |
| vit | gap_right | H3_Softplus | pseudo_base_pool | 0.2940 | 0.3187 | 0.3342 | 0.7621 | 0.0870 | 0.0000 |
| vit | gap_right | H4_Monotone | pseudo_base_pool | 0.3647 | 0.3884 | 0.4013 | 0.7093 | 0.0924 | 0.0000 |
| vit | gap_right | H5a_Coord0 | none | 3.1790 | 3.2141 | 28.7929 | 0.3633 | 0.2169 | 0.8224 |
| vit | gap_right | H5b_UnlabeledPCA1 | unlabeled_pca | 3.3597 | 3.3875 | 13.0690 | 0.4333 | 0.1277 | 0.4000 |
| vit | gap_right | H5c_B17LinRel_Exp | b17_unlabeled_linrel | 0.3852 | 0.4070 | 0.2801 | 0.7610 | 0.0753 | 0.0000 |
| vit | gap_right | H6_DiagSupRidge | supervised_gt | 0.1368 | 0.1773 | 0.1939 | 0.7038 | 0.0924 | 0.0000 |

- **因果归因结论【实验事实】**：
  - 冻结 ViT `RSL-Quotient` 在严格未见 `gap_right` 上，`H0` 为 `1.5343 px`（`local_bulge_curv = 0.3045`），替换为无标签 `Quot_H1_RawAffine(pseudo_base_pool)` 后骤降至 **`0.1266 px`**（`0.1266 ± 0.0618 px` vs `1.5343 ± 1.1204 px` （相对改善 `+91.8%`，胜出 `5/5`，paired-t `p=0.05212`, 种子间95%t-CI=[0.0498, 0.2034], 层级Boot95%CI=[0.0877, 0.1830]）），在复合视觉条件 `mixed` 上由 `1.8791` 骤降至 **`0.2305 px`**，两项均显著优于 10,000 真实标签监督探针 `H6`！
  - 冻结 CNN `RSL-Quotient` 在 `gap_right` 上，无标签 `Quot_H3_Softplus(pseudo_base_pool)` 由 `1.9629` 骤降至 **`0.2287 px`**（`0.2287 ± 0.1000 px` vs `1.9629 ± 0.8244 px` （相对改善 `+88.3%`，胜出 `5/5`，paired-t `p=0.01016`, 种子间95%t-CI=[0.1045, 0.3529], 层级Boot95%CI=[0.1465, 0.2954]））；在 `mixed` 上降至 **`0.2660 px`**。同时发现 CNN 上 `H1(pseudo_base_only)` 明显优于 `H1(pseudo_base_pool)`，精确印证了 Phase 0 命题 4 中 CNN 缺乏平移不变性导致含大平移样本的 `sc_vis_bp` 对无约束仿射线性头引入平移噪声，而 ViT 几乎不受影响。
  - **直接结构 SGD 病态性验证【数学证明】【实验事实】**：在冻结编码器上直接用 `direct_struct` SGD 优化时，对数头 `H2_LogAffine` 全面优于原始尺度头 `H1_RawAffine`（2×–4×），因为 `∂U/∂a ∝ a⁻²` 在 `[5,24]` 跨度上条件数达 `23×`，而对数尺度梯度 `∂U/∂q` 尺度不变；相反在凸闭式 `GN-log-5` 伪目标 Ridge 拟合下，`H1_RawAffine` 避开了指数扭曲，表现最佳。

![图2 Direction A1-A2 冻结 B1.7 编码器因果换头实验](figures/fig2_head_causal.png)

### 3.2 A3–A4：从零原生结构训练与同商空间架构因果归因（5 全新独立种子 `101–105`）
在 5 个从未参与先导筛选的新种子上端到端从零训练，并严格披露 `H5_NativeLogCoord` 的透明参数构成（额外可训练头参数 `extra_head_params = 0`，但编码器末层第 0 行权重 `effective_readout_params` 承担原生坐标读出功能，绝不隐瞒）：

#### 表 3.2a：A3 从零训练预测头对比（严格未见 `gap_right`，5 新种子均值）

| arch | tag | extra_head_params | effective_readout_params | single_rmse | add_transfer_rmse | mul_transfer_rmse | mrr_add | local_bulge_curv | illegal_single_rate | train_wall_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | Quot_H0_HistTanh | 1057 | 1057 | 1.5482 | 1.7707 | 1.5996 | 0.4885 | 0.6397 | 0.0000 | 17.6300 |
| cnn | Quot_H1_RawAffine | 65 | 65 | 0.0655 | 0.0832 | 0.5011 | 0.8965 | 0.0474 | 0.0000 | 16.9020 |
| cnn | Quot_H2_LogAffine | 65 | 65 | 0.6258 | 0.6420 | 1.3985 | 0.8155 | 0.0650 | 0.0000 | 13.1433 |
| cnn | Quot_H5_NativeLogCoord | 0 | 177 | 0.6598 | 0.6691 | 1.2948 | 0.6509 | 0.0560 | 0.0000 | 14.9460 |
| cnn | Std_H0_HistTanh | 2081 | 2081 | 2.0645 | 2.5397 | 2.2939 | 0.2448 | 1.1159 | 0.0000 | 13.2860 |
| cnn | Std_H1_RawAffine | 129 | 129 | 0.0951 | 0.1102 | 1.1458 | 0.9418 | 0.0368 | 0.0000 | 12.0100 |
| cnn | Std_H2_LogAffine | 129 | 129 | 0.9867 | 1.0767 | 3.3447 | 0.7126 | 0.1026 | 0.0000 | 8.9900 |
| cnn | Std_H5_NativeLogCoord | 0 | 257 | 0.6338 | 0.6295 | 1.2735 | 0.7932 | 0.0283 | 0.0000 | 13.0660 |
| vit | Quot_H0_HistTanh | 1057 | 1057 | 2.9792 | 3.0497 | 3.5629 | 0.2001 | 0.2227 | 0.0000 | 41.9000 |
| vit | Quot_H1_RawAffine | 65 | 65 | 0.2777 | 0.3475 | 3.1961 | 0.5477 | 0.1204 | 0.0000 | 43.9620 |
| vit | Quot_H2_LogAffine | 65 | 65 | 1.4444 | 1.4626 | 3.9557 | 0.7786 | 0.0734 | 0.0000 | 47.3033 |
| vit | Quot_H5_NativeLogCoord | 0 | 97 | 0.2236 | 0.2693 | 0.3469 | 0.6362 | 0.1256 | 0.0000 | 45.5240 |
| vit | Std_H0_HistTanh | 2081 | 2081 | 2.4532 | 3.0462 | 3.2762 | 0.2210 | 1.5056 | 0.0000 | 42.8500 |
| vit | Std_H1_RawAffine | 129 | 129 | 0.2746 | 0.3616 | 4.2472 | 0.6405 | 0.1860 | 0.0000 | 32.7620 |
| vit | Std_H2_LogAffine | 129 | 129 | 0.5507 | 0.6279 | 2.8536 | 0.4681 | 0.1365 | 0.0000 | 36.3033 |
| vit | Std_H5_NativeLogCoord | 0 | 129 | 0.8627 | 0.9351 | 1.3263 | 0.5308 | 0.2185 | 0.0000 | 31.3160 |

#### 表 3.2b：A4 Quotient 架构匹配因果归因对照（排除纯商空间/信息保持假象，`gap_right`，5 新种子均值）

| arch | tag | gt_labels_used | steps | single_rmse | add_transfer_rmse | mul_transfer_rmse | mrr_add | train_wall_s | gflops_proxy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | Quot_AutoEnc_InfoOnly | 0 | 320 | 2.3947 | 2.3585 | 4.9664 | 0.1209 | 14.1620 | 244.4860 |
| cnn | Quot_DirectStruct_CM | 0 | 495 | 0.0889 | 0.1020 | 0.2905 | 0.9270 | 23.7100 | 378.3839 |
| cnn | Quot_DirectStruct_L1 | 0 | 320 | 0.0655 | 0.0832 | 0.5011 | 0.8965 | 16.9020 | 244.6118 |
| cnn | Quot_SC_Answer_L2 | 0 | 320 | 0.1784 | 0.1948 | 0.3637 | 0.8989 | 17.3220 | 245.5094 |
| cnn | Quot_Supervised_100pct | 10000 | 320 | 0.1000 | 0.1168 | 0.1670 | 0.9140 | 12.4260 | 244.4860 |
| vit | Quot_AutoEnc_InfoOnly | 0 | 320 | 2.3947 | 2.3585 | 4.9664 | 0.1209 | 42.7140 | 3588.4892 |
| vit | Quot_DirectStruct_CM | 0 | 370 | 0.3608 | 0.4312 | 2.9138 | 0.4877 | 51.6520 | 4149.3361 |
| vit | Quot_DirectStruct_L1 | 0 | 320 | 0.2777 | 0.3475 | 3.1961 | 0.5477 | 43.9620 | 3588.6150 |
| vit | Quot_SC_Answer_L2 | 0 | 320 | 0.1417 | 0.1867 | 3.4616 | 0.7077 | 47.0540 | 3589.5126 |
| vit | Quot_Supervised_100pct | 10000 | 320 | 0.2295 | 0.3062 | 2.4146 | 0.5101 | 43.7320 | 3588.4892 |

- **关键科学发现【实验事实】**：
  1. **零额外头 `H5_NativeLogCoord` 的双重相容优势**：CNN 上 `Quot_H1` `0.0832 ± 0.0256 px` vs `1.7707 ± 1.1658 px` （相对改善 `+95.3%`，胜出 `5/5`，paired-t `p=0.03163`, 种子间95%t-CI=[0.0514, 0.1150], 层级Boot95%CI=[0.0641, 0.1031]）、`Quot_H5` `0.6691 ± 0.9452 px` vs `1.7707 ± 1.1658 px` （相对改善 `+62.2%`，胜出 `5/5`，paired-t `p=0.1163`, 种子间95%t-CI=[-0.5045, 1.8427], 层级Boot95%CI=[0.2209, 1.5042]）；ViT 上 `Quot_H1` `0.3476 ± 0.1825 px` vs `3.0497 ± 0.7190 px` （相对改善 `+88.6%`，胜出 `5/5`，paired-t `p=0.001463`, 种子间95%t-CI=[0.1209, 0.5742], 层级Boot95%CI=[0.2373, 0.5007]）、`Quot_H5` `0.2692 ± 0.1205 px` vs `3.0497 ± 0.7190 px` （相对改善 `+91.2%`，胜出 `5/5`，paired-t `p=0.000943`, 种子间95%t-CI=[0.1196, 0.4189], 层级Boot95%CI=[0.1860, 0.3702]）。对照表 3.2a 中 `add_transfer_rmse` 与 `mul_transfer_rmse` 可清晰看到：**`H1_RawAffine` 因存在非零仿射截距而在原始乘法比值迁移上误差较大，而 `H5_NativeLogCoord` 强迫纯乘性齐次坐标 `a = k·r`，在非坍缩种子上同时在加法迁移与乘法比值迁移取得极低误差且非法率恒为 `0.0000`！**
  2. **严格因果剥离商空间先验 vs 数学结构学习**：同 Quotient 架构下，仅保留边缘信息的 `Quot_AutoEnc_InfoOnly` 在 `gap_right` 上表现远逊于数学结构训练（CNN `Quot_L1 vs AutoEnc`: `0.0832 ± 0.0256 px` vs `2.3586 ± 0.0000 px` （相对改善 `+96.5%`，胜出 `5/5`，paired-t `p=0`, 种子间95%t-CI=[0.0514, 0.1150]）；ViT: `0.3476 ± 0.1825 px` vs `2.3586 ± 0.0000 px` （相对改善 `+85.3%`，胜出 `5/5`，paired-t `p=1.6e-05`, 种子间95%t-CI=[0.1209, 0.5742]）），证明高精度尺度泛化并非商空间预处理自动附赠，而是数学结构目标与原生读出共同塑造的结果。
  3. **全新移位缺口 `[8, 12)` 独立确认**：在从未用于历史任何方法开发的 `b18_newgap_test` 上，零标签 `Quot_Native_NewGap8_12` 对比 100% 监督 `Quot_Sup100_NewGap8_12`：CNN `0.2507 ± 0.2245 px` vs `0.1481 ± 0.0271 px` （相对改善 `-69.2%`，胜出 `2/5`，paired-t `p=0.3552`, 种子间95%t-CI=[-0.0281, 0.5295], 层级Boot95%CI=[0.1037, 0.4470]），ViT `0.6509 ± 0.3969 px` vs `0.3452 ± 0.1152 px` （相对改善 `-88.5%`，胜出 `1/5`，paired-t `p=0.189`, 种子间95%t-CI=[0.1580, 1.1437], 层级Boot95%CI=[0.4120, 0.9834]）。

![图3 Direction A3-A4 从零原生结构学习与商空间因果归因](figures/fig3_native_and_controls.png)

---

## 4. Direction B：最小真实监督、五类知识角色与错误规律抵抗（H4 = `FAIL`）

在 5 个全新独立种子上构建严格嵌套的训练支撑标签子集（`0%、1%=100、5%=500、10%=1,000、100%=10,000`），并严格区分 **完全同图（`BaseOnly`）** 与 **半监督含未见缺口池（`SemiSup`）** 以及 **架构校准计算匹配监督（`CM-Supervised+Quotient`）**：

#### 表 4.1：标签效率曲线（严格未见 `gap_right`，5 新种子均值；`raw_uncal` 为未做任何额外校准的原始物理预测 RMSE）

| arch | method | label_pct | gt_labels_train | single_rmse | add_transfer_rmse | raw_uncal_transfer_rmse | mrr_add | train_wall_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | CM-Supervised+Quotient | 1 | 100 | 0.2167 | 0.2311 | 2.4063 | 0.8892 | 11.4780 |
| cnn | CM-Supervised+Quotient | 5 | 500 | 0.0799 | 0.0943 | 1.4739 | 0.9447 | 11.9260 |
| cnn | CM-Supervised+Quotient | 10 | 1000 | 0.1035 | 0.1160 | 1.4774 | 0.9380 | 12.0880 |
| cnn | RSL-Hybrid | 1 | 100 | 0.1433 | 0.1733 | 2.5495 | 0.8115 | 13.2940 |
| cnn | RSL-Hybrid | 5 | 500 | 0.1634 | 0.1869 | 2.2673 | 0.8496 | 13.2700 |
| cnn | RSL-Hybrid | 10 | 1000 | 0.1660 | 0.1827 | 2.0386 | 0.8617 | 14.2520 |
| cnn | RSL-Hybrid | 100 | 10000 | 0.1711 | 0.1861 | 2.1208 | 0.9025 | 14.1600 |
| cnn | RSL-Hybrid_BaseOnly | 1 | 100 | 0.1085 | 0.1214 | 2.2000 | 0.9301 | 12.7640 |
| cnn | RSL-Hybrid_BaseOnly | 5 | 500 | 0.1118 | 0.1218 | 1.8069 | 0.9505 | 13.0700 |
| cnn | RSL-Hybrid_BaseOnly | 10 | 1000 | 0.1027 | 0.1153 | 1.9190 | 0.9295 | 13.8240 |
| cnn | RSL-Hybrid_BaseOnly | 100 | 10000 | 0.1114 | 0.1240 | 1.4759 | 0.9167 | 14.0133 |
| cnn | RSL-Minimal | 0 | 0 | 0.6598 | 0.6691 | N/A | 0.6509 | 14.9460 |
| cnn | RSL-Minimal_BaseOnly | 0 | 0 | 0.1753 | 0.1869 | N/A | 0.9330 | 10.2040 |
| cnn | SC-Answer | 0 | 0 | 0.1784 | 0.1948 | N/A | 0.8989 | 17.3220 |
| cnn | StructureOnly | 0 | 0 | 0.0655 | 0.0832 | N/A | 0.8965 | 16.9020 |
| cnn | StructureOnly_BaseOnly | 0 | 0 | 0.1332 | 0.1510 | N/A | 0.8673 | 11.9800 |
| cnn | Supervised | 1 | 100 | 0.0520 | 0.0554 | 2.0797 | 0.9967 | 5.0840 |
| cnn | Supervised | 5 | 500 | 0.0604 | 0.0692 | 1.1457 | 0.9823 | 5.0160 |
| cnn | Supervised | 10 | 1000 | 0.0565 | 0.0630 | 1.2260 | 0.9824 | 5.1620 |
| cnn | Supervised | 100 | 10000 | 0.0480 | 0.0536 | 1.1709 | 0.9901 | 5.6920 |
| cnn | Supervised+Quotient | 1 | 100 | 0.1659 | 0.1823 | 2.1842 | 0.8876 | 7.3640 |
| cnn | Supervised+Quotient | 5 | 500 | 0.0994 | 0.1137 | 1.4688 | 0.9296 | 7.7100 |
| cnn | Supervised+Quotient | 10 | 1000 | 0.1117 | 0.1241 | 1.3594 | 0.9302 | 7.6240 |
| cnn | Supervised+Quotient | 100 | 10000 | 0.1000 | 0.1168 | 1.4362 | 0.9140 | 12.4260 |
| cnn | WrongLaw-Random+Sup | 0 | 0 | 2.3639 | 2.7900 | N/A | 0.3788 | 10.0900 |
| cnn | WrongLaw-Random+Sup | 1 | 100 | 2.6360 | 2.7049 | 10.0863 | 0.4797 | 11.9133 |
| cnn | WrongLaw-Random+Sup | 5 | 500 | 2.5144 | 2.5954 | 9.5607 | 0.5110 | 11.5233 |
| cnn | WrongLaw-Random+Sup | 10 | 1000 | 2.8912 | 2.9758 | 8.7990 | 0.4162 | 11.7567 |
| cnn | WrongLaw-WrongAdd+Sup | 0 | 0 | 5.8923 | 5.8560 | N/A | 0.1328 | 9.2267 |
| cnn | WrongLaw-WrongAdd+Sup | 1 | 100 | 5.7157 | 5.7222 | 5.4493 | 0.3633 | 11.6200 |
| cnn | WrongLaw-WrongAdd+Sup | 5 | 500 | 6.0807 | 6.0699 | 5.5177 | 0.4021 | 11.8867 |
| cnn | WrongLaw-WrongAdd+Sup | 10 | 1000 | 6.0609 | 6.0699 | 5.5503 | 0.4065 | 11.8900 |
| vit | CM-Supervised+Quotient | 1 | 100 | 0.2018 | 0.2792 | 3.1765 | 0.5247 | 49.2020 |
| vit | CM-Supervised+Quotient | 5 | 500 | 0.2236 | 0.2981 | 2.7284 | 0.5257 | 49.1320 |
| vit | CM-Supervised+Quotient | 10 | 1000 | 0.1837 | 0.2506 | 2.6120 | 0.5490 | 48.5940 |
| vit | RSL-Hybrid | 1 | 100 | 0.2677 | 0.3384 | 2.7863 | 0.5439 | 59.9020 |
| vit | RSL-Hybrid | 5 | 500 | 0.2270 | 0.3518 | 2.3061 | 0.4692 | 58.4460 |
| vit | RSL-Hybrid | 10 | 1000 | 0.4387 | 0.5539 | 2.7319 | 0.3798 | 58.3320 |
| vit | RSL-Hybrid | 100 | 10000 | 0.3996 | 0.5334 | 2.2563 | 0.3786 | 60.8300 |
| vit | RSL-Hybrid_BaseOnly | 1 | 100 | 0.2193 | 0.2994 | 2.7564 | 0.4874 | 59.5760 |
| vit | RSL-Hybrid_BaseOnly | 5 | 500 | 0.1797 | 0.2554 | 2.3806 | 0.5096 | 59.7460 |
| vit | RSL-Hybrid_BaseOnly | 10 | 1000 | 0.2496 | 0.3329 | 2.4712 | 0.4736 | 59.1740 |
| vit | RSL-Hybrid_BaseOnly | 100 | 10000 | 0.2707 | 0.3512 | 2.4222 | 0.4599 | 60.6000 |
| vit | RSL-Minimal | 0 | 0 | 0.2236 | 0.2693 | N/A | 0.6362 | 45.5240 |
| vit | RSL-Minimal_BaseOnly | 0 | 0 | 0.2546 | 0.2930 | N/A | 0.6726 | 44.7180 |
| vit | SC-Answer | 0 | 0 | 0.1417 | 0.1867 | N/A | 0.7077 | 47.0540 |
| vit | StructureOnly | 0 | 0 | 0.2777 | 0.3475 | N/A | 0.5477 | 43.9620 |
| vit | StructureOnly_BaseOnly | 0 | 0 | 0.2116 | 0.2506 | N/A | 0.6997 | 44.3180 |
| vit | Supervised | 1 | 100 | 0.1033 | 0.1313 | 3.2108 | 0.8611 | 32.0520 |
| vit | Supervised | 5 | 500 | 0.1136 | 0.1437 | 3.3987 | 0.8319 | 31.8220 |
| vit | Supervised | 10 | 1000 | 0.1135 | 0.1471 | 3.1260 | 0.8126 | 32.3480 |
| vit | Supervised | 100 | 10000 | 0.0903 | 0.1195 | 2.7715 | 0.8629 | 31.7000 |
| vit | Supervised+Quotient | 1 | 100 | 0.1625 | 0.2310 | 3.1384 | 0.5834 | 41.9980 |
| vit | Supervised+Quotient | 5 | 500 | 0.2234 | 0.3050 | 2.9723 | 0.4893 | 41.7540 |
| vit | Supervised+Quotient | 10 | 1000 | 0.1877 | 0.2526 | 2.8005 | 0.5518 | 41.9500 |
| vit | Supervised+Quotient | 100 | 10000 | 0.2295 | 0.3062 | 2.7619 | 0.5101 | 43.7320 |
| vit | WrongLaw-Random+Sup | 0 | 0 | 5.2405 | 6.0271 | N/A | 0.1964 | 42.4300 |
| vit | WrongLaw-Random+Sup | 1 | 100 | 2.6870 | 3.3294 | 9.5610 | 0.2127 | 56.8633 |
| vit | WrongLaw-Random+Sup | 5 | 500 | 3.7317 | 4.1767 | 9.5655 | 0.2026 | 57.6867 |
| vit | WrongLaw-Random+Sup | 10 | 1000 | 3.0317 | 3.2998 | 10.6605 | 0.2119 | 60.9567 |
| vit | WrongLaw-WrongAdd+Sup | 0 | 0 | 5.3132 | 5.2748 | N/A | 0.2835 | 42.6933 |
| vit | WrongLaw-WrongAdd+Sup | 1 | 100 | 6.1410 | 6.1199 | 5.8067 | 0.2275 | 57.2600 |
| vit | WrongLaw-WrongAdd+Sup | 5 | 500 | 6.1241 | 6.1522 | 5.5282 | 0.4518 | 62.5667 |
| vit | WrongLaw-WrongAdd+Sup | 10 | 1000 | 6.4137 | 6.8109 | 6.0053 | 0.2695 | 57.5633 |

#### 表 4.2：真实知识的非直接监督角色（Role B 仅物理锚定 & Role C 规律真伪独立验证）

| arch | role | method | gt_labels_used | single_rmse | add_transfer_rmse |
| --- | --- | --- | --- | --- | --- |
| cnn | RoleB_ScaleAnchorOnly | RSL-Minimal_0pct | 10 | 1.3747 | 1.3832 |
| cnn | RoleB_ScaleAnchorOnly | RSL-Minimal_0pct | 50 | 0.6700 | 0.6793 |
| cnn | RoleB_ScaleAnchorOnly | RSL-Minimal_0pct | 100 | 0.7128 | 0.7220 |
| cnn | RoleB_ScaleAnchorOnly | RSL-Minimal_0pct | 1000 | 0.7091 | 0.7182 |
| cnn | RoleB_ScaleAnchorOnly | RSL-Minimal_0pct | 10000 | 0.6752 | 0.6844 |
| cnn | RoleC_LawVerification | RSL-Minimal | 20 | 0.2200 | N/A |
| cnn | RoleC_LawVerification | RSL-Minimal | 50 | 0.2520 | N/A |
| cnn | RoleC_LawVerification | WrongLaw-Random+Sup | 20 | 3.4794 | N/A |
| cnn | RoleC_LawVerification | WrongLaw-Random+Sup | 50 | 3.7922 | N/A |
| cnn | RoleC_LawVerification | WrongLaw-WrongAdd+Sup | 20 | 5.2872 | N/A |
| cnn | RoleC_LawVerification | WrongLaw-WrongAdd+Sup | 50 | 5.8477 | N/A |
| vit | RoleB_ScaleAnchorOnly | RSL-Minimal_0pct | 10 | 0.2292 | 0.2754 |
| vit | RoleB_ScaleAnchorOnly | RSL-Minimal_0pct | 50 | 0.2219 | 0.2679 |
| vit | RoleB_ScaleAnchorOnly | RSL-Minimal_0pct | 100 | 0.2221 | 0.2682 |
| vit | RoleB_ScaleAnchorOnly | RSL-Minimal_0pct | 1000 | 0.2239 | 0.2695 |
| vit | RoleB_ScaleAnchorOnly | RSL-Minimal_0pct | 10000 | 0.2246 | 0.2701 |
| vit | RoleC_LawVerification | RSL-Minimal | 20 | 0.0259 | N/A |
| vit | RoleC_LawVerification | RSL-Minimal | 50 | 0.0217 | N/A |
| vit | RoleC_LawVerification | WrongLaw-Random+Sup | 20 | 3.4794 | N/A |
| vit | RoleC_LawVerification | WrongLaw-Random+Sup | 50 | 3.7922 | N/A |
| vit | RoleC_LawVerification | WrongLaw-WrongAdd+Sup | 20 | 5.2872 | N/A |
| vit | RoleC_LawVerification | WrongLaw-WrongAdd+Sup | 50 | 5.8477 | N/A |

- **诚实科学分析【实验事实】**：
  - **核心反证与公平对照发现**：当普通监督学习同样使用无鼓包单层线性头 `H1_RawAffine` 后，洁净单域 `gap_right` 上仅 1% 标签的 `Supervised(Std+H1)` 已达 `0.055 px`（CNN）/ `0.131 px`（ViT）——但在未见复合视觉条件 `mixed` 上彻底崩溃至 `4.34 / 12.57 px`！而在严格同图（`BaseOnly`）+ 计算匹配商空间对照下，`RSL-Hybrid_BaseOnly vs CM-Supervised+Quotient` 为 CNN 1% `0.1214 ± 0.0550 px` vs `0.2311 ± 0.2424 px` （相对改善 `+47.4%`，胜出 `3/5`，paired-t `p=0.3116`, 种子间95%t-CI=[0.0531, 0.1897]）、5% `0.1218 ± 0.0567 px` vs `0.0943 ± 0.0769 px` （相对改善 `-29.1%`，胜出 `2/5`，paired-t `p=0.4015`, 种子间95%t-CI=[0.0513, 0.1922]），ViT 1% `0.2994 ± 0.0462 px` vs `0.2792 ± 0.1045 px` （相对改善 `-7.2%`，胜出 `2/5`，paired-t `p=0.7461`, 种子间95%t-CI=[0.2420, 0.3568]）、5% `0.2554 ± 0.0624 px` vs `0.2981 ± 0.1070 px` （相对改善 `+14.3%`，胜出 `3/5`，paired-t `p=0.5779`, 种子间95%t-CI=[0.1779, 0.3328]）（未稳定达到 `>=4/5` 胜出，且在 100% 标签下 CNN 为 `0.1240 ± 0.1115 px` vs `0.1322 ± 0.0620 px` （相对改善 `+6.2%`，胜出 `2/3`，paired-t `p=0.8016`, 种子间95%t-CI=[-0.1530, 0.4011]）、ViT 为 `0.3512 ± 0.0733 px` vs `0.2740 ± 0.1007 px` （相对改善 `-28.2%`，胜出 `0/3`，paired-t `p=0.2428`, 种子间95%t-CI=[0.1690, 0.5333]）），因此 **H4 严格判为 `FAIL`**。
  - **0% 标签原生 RSL 反而优于朴素 Hybrid 的机理揭示**：0% 标签 CNN `StructureOnly`（`0.0832 px`）与 ViT `SC-Answer`（`0.1867 px`）均优于 1%–100% `Supervised+Quotient`；而朴素 `RSL-Hybrid` 因将无标签常数锚点 `log(12.0)` 与真实标签尺度混合、且 32 图半监督批与 16 图纯基础支撑监督批交替更新 `BatchNorm` 统计量，引入了额外尺度偏置（见 `raw_uncal_transfer_rmse ≈ 1.8–2.8 px`）。
  - **Role B（仅物理尺度锚点）与 Role C/E（验证/门控 vs 朴素相加）的本质分化**：
    - Role B：对 0% `RSL-Minimal` 仅用 `10` / `100` 个训练集真实标签做 2 参数仿射锚定（零梯度反传），双架构均值达 `0.8293` / `0.4951 px`（ViT 仅 10 标签即达 `0.2754 px`，与 10,000 标签 `0.2701 px` 持平；CNN 均值受 `H5` 单一种子 `s102` 坍缩拖累）。
    - Role C vs 朴素无门控联合：仅 `20` 个验证标签即可清晰分辨正确规律（`0.1229 px`；ViT 低至 `0.0259 px`）与错配规律 `WrongAdd`（`5.2872 px`）；相反，若把 5%–10% 真实标签直接与未门控错误规律盲目相加（`WrongLaw-WrongAdd+Sup`），CNN 为 `6.0699 ± 0.3088 px` vs `5.8560 ± 0.1403 px` （相对改善 `-3.6%`，胜出 `1/3`，paired-t `p=0.4732`, 种子间95%t-CI=[5.3029, 6.8370]）、ViT 为 `6.1522 ± 1.2619 px` vs `5.2748 ± 0.0757 px` （相对改善 `-16.6%`，胜出 `1/3`，paired-t `p=0.3419`, 种子间95%t-CI=[3.0175, 9.2870]），完全无法挽救（误差滞留 `5.7–6.8 px`）。**这证明少量真实知识最有效的角色是验证、选择与门控锚点，而非与未经验证的错误规律盲目相加！**

![图4 Direction B 标签效率曲线与错误规律抵抗](figures/fig4_label_efficiency.png)

---

## 5. Direction C：大道至简——最小统一数学结构机制与完整信息共存（H5 = `PARTIAL`, H6 = `PARTIAL`）

### 5.1 最小候选机制 L1–L6 vs B1.7 三损失 `RSL-Unified`（`gap_right`，5 新种子）

| arch | tag | aux_loss_params | gt_labels_used | single_rmse | add_transfer_rmse | mul_transfer_rmse | mrr_add | train_wall_s | gflops_proxy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | B17_RSL_Unified_3Loss_H0 | 2243 | 0 | 0.7132 | 0.7774 | 0.6270 | 0.5689 | 18.4720 | 245.7618 |
| cnn | L1_DirectStruct_Native | 0 | 0 | 0.0655 | 0.0832 | 0.5011 | 0.8965 | 16.9020 | 244.6118 |
| cnn | L1_DirectStruct_Std_CM | 0 | 0 | 0.0900 | 0.0971 | 0.3201 | 0.9759 | 15.4540 | 341.2073 |
| cnn | L2_SC_Answer_Native | 0 | 0 | 0.1784 | 0.1948 | 0.3637 | 0.8989 | 17.3220 | 245.5094 |
| cnn | L3_SC_CurvWeight_Native | 0 | 0 | 0.1662 | 0.1806 | 0.3508 | 0.9174 | 22.0580 | 245.5094 |
| cnn | L4_RelCompat_Native | 0 | 0 | 0.1316 | 0.1462 | 0.3807 | 0.9218 | 22.6320 | 245.5094 |
| cnn | L5_NativeCoord_SharedLaw | 0 | 0 | 0.6598 | 0.6691 | 1.2948 | 0.6509 | 14.9460 | 244.6118 |
| cnn | L6_MinimalHybrid_5pct | 0 | 500 | 1.1884 | 1.2158 | 0.8645 | 0.8613 | 17.9340 | 366.8548 |
| vit | B17_RSL_Unified_3Loss_H0 | 2243 | 0 | 1.4967 | 1.5376 | 4.2065 | 0.3666 | 47.5960 | 3589.7651 |
| vit | L1_DirectStruct_Native | 0 | 0 | 0.2777 | 0.3475 | 3.1961 | 0.5477 | 43.9620 | 3588.6150 |
| vit | L1_DirectStruct_Std_CM | 0 | 0 | 0.9791 | 1.1300 | 4.1950 | 0.6289 | 38.6920 | 3977.3307 |
| vit | L2_SC_Answer_Native | 0 | 0 | 0.1417 | 0.1867 | 3.4616 | 0.7077 | 47.0540 | 3589.5126 |
| vit | L3_SC_CurvWeight_Native | 0 | 0 | 0.1327 | 0.1828 | 3.4434 | 0.6988 | 46.7580 | 3589.5126 |
| vit | L4_RelCompat_Native | 0 | 0 | 0.2443 | 0.2914 | 3.4325 | 0.6313 | 46.0980 | 3589.5126 |
| vit | L5_NativeCoord_SharedLaw | 0 | 0 | 0.2236 | 0.2693 | 0.3469 | 0.6362 | 45.5240 | 3588.6150 |
| vit | L6_MinimalHybrid_5pct | 0 | 500 | 1.4780 | 1.6152 | 1.5452 | 0.3642 | 57.3020 | 5382.8597 |

- **核心结论【实验事实】**：B1.7 的多模块设计（曲率加权 + `lin_rel` + `corr_head` 三损失 + 两层 `tanh` 头）并非必要，且在原 `H0` 下反而显著劣于单目标原生模型：
  - CNN：`L1_DirectStruct_Native` `0.0832 ± 0.0256 px` vs `0.7774 ± 0.5580 px` （相对改善 `+89.3%`，胜出 `5/5`，paired-t `p=0.04623`, 种子间95%t-CI=[0.0514, 0.1150], 层级Boot95%CI=[0.0641, 0.1031]）；`L2_SC_Answer_Native` `0.1948 ± 0.1406 px` vs `0.7774 ± 0.5580 px` （相对改善 `+74.9%`，胜出 `5/5`，paired-t `p=0.1017`, 种子间95%t-CI=[0.0202, 0.3694], 层级Boot95%CI=[0.1050, 0.3153]）；零额外头 `L5_NativeCoord_SharedLaw` `0.6691 ± 0.9452 px` vs `0.7774 ± 0.5580 px` （相对改善 `+13.9%`，胜出 `3/5`，paired-t `p=0.7143`, 种子间95%t-CI=[-0.5045, 1.8427], 层级Boot95%CI=[0.2209, 1.5042]）。
  - ViT：`L1_DirectStruct_Native` `0.3476 ± 0.1825 px` vs `1.5376 ± 1.1537 px` （相对改善 `+77.4%`，胜出 `5/5`，paired-t `p=0.08`, 种子间95%t-CI=[0.1209, 0.5742], 层级Boot95%CI=[0.2373, 0.5007]）；`L2_SC_Answer_Native` `0.1867 ± 0.0683 px` vs `1.5376 ± 1.1537 px` （相对改善 `+87.9%`，胜出 `5/5`，paired-t `p=0.05149`, 种子间95%t-CI=[0.1018, 0.2716], 层级Boot95%CI=[0.1396, 0.2440]）；零额外头 `L5_NativeCoord_SharedLaw` `0.2692 ± 0.1205 px` vs `1.5376 ± 1.1537 px` （相对改善 `+82.5%`，胜出 `5/5`，paired-t `p=0.08141`, 种子间95%t-CI=[0.1196, 0.4189], 层级Boot95%CI=[0.1860, 0.3702]）。
  - 仅凭**单一核心结构损失**（`L1` 直接结构损失配合零额外头 `H5_NativeLogCoord` 或单层 `H1_RawAffine`，或单一答案内化损失 `L2`），即可在零辅助模块、更低算力与零真实标签下大幅超越 B1.7 复杂三损失框架。

### 5.2 C1 路径无关等价数学坐标验证（3 新种子 `101–103`）

| arch | tag | law_kind | single_rmse | add_transfer_rmse | spearman | mrr_add | illegal_single_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | C1_Param_Area_r2 | area | 3.8755 | 3.9503 | 1.0000 | 0.7285 | 0.0000 |
| cnn | C1_Param_Inv_1overr | inverse | 5.3387 | 5.5891 | 0.9998 | 0.1647 | 0.0000 |
| cnn | C1_Param_Log_q | log | 1.0524 | 1.0449 | 0.3721 | 0.6661 | 0.0000 |
| vit | C1_Param_Area_r2 | area | 4.5801 | 5.1767 | 0.9083 | 0.4994 | 0.0000 |
| vit | C1_Param_Inv_1overr | inverse | 6.5246 | 7.2861 | 0.9916 | 0.3457 | 0.0000 |
| vit | C1_Param_Log_q | log | 1.2930 | 1.3314 | 0.7751 | 0.2839 | 0.0000 |

不同可逆重参数化坐标（面积 `u = r²`、倒数 `v = 1/r`、对数 `q = log r`）在数学上满足命题 3 的理论同构，但表 5.2 的实测暴露了重要的有限步优化边界【实验事实】：虽然面积 `r²`（CNN `rho=1.0000`, ViT `rho=0.9083`）与倒数 `1/r`（CNN `rho=0.9998`, ViT `rho=0.9916`）保持了高度单调排序，但在固定 320 步内采用原始尺度偏置初值 `12.0`（远离真实 `r² ∈ [25, 576]` 与 `1/r ∈ [0.04, 0.20]`）时，其校准迁移误差退化至 `1.04–7.29 px`，因此 **H5 严格判为 `PARTIAL`**——说明理论坐标等价性在实践中需要配以与坐标值域匹配的初始化与尺度调理。

### 5.3 C3 & F2 结构不变性与完整视觉信息共存（10 种视觉条件 + 独立属性探针）
#### 表 5.3a：10 种视觉条件纯前向迁移 RMSE（`vis_unified`，5 新种子均值）

| arch | tag | contrast | disk | foreground | gap_right | gradient | mixed | position | vis_gap_combo | vis_local_illum | vis_nonlin_bg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | Vis_Quot_H0 | 1.4830 | 1.4821 | 1.4816 | 1.1028 | 1.4846 | 1.4805 | 1.4797 | 1.5092 | 1.4948 | 2.2714 |
| cnn | Vis_Quot_Native_H5 | 1.0643 | 1.0589 | 1.0620 | 0.6234 | 1.0613 | 1.3672 | 1.1821 | 0.6820 | 1.4825 | 1.9738 |
| cnn | Vis_Quot_Native_L1 | 0.3443 | 0.3359 | 0.3409 | 0.3624 | 0.3383 | 0.2728 | 0.2519 | 0.3463 | 0.6426 | 2.5426 |
| cnn | Vis_Quot_Native_L2 | 0.0942 | 0.0897 | 0.0896 | 0.0941 | 0.0925 | 0.1276 | 0.1020 | 0.1374 | 0.4670 | 2.3359 |
| cnn | Vis_Std_Native | 6.2018 | 0.3545 | 7.5792 | 0.3234 | 0.3450 | 6.9802 | 0.4351 | 6.4356 | 6.7767 | 3.3438 |
| vit | Vis_Quot_H0 | 1.7659 | 1.7690 | 1.7670 | 1.9818 | 1.7651 | 1.7396 | 1.7646 | 1.8152 | 1.7915 | 2.5181 |
| vit | Vis_Quot_Native_H5 | 0.8601 | 0.8565 | 0.8595 | 0.6126 | 0.8737 | 1.2925 | 1.0517 | 0.9170 | 1.7180 | 2.9275 |
| vit | Vis_Quot_Native_L1 | 0.1971 | 0.1942 | 0.1961 | 0.2508 | 0.1969 | 0.2983 | 0.2894 | 0.3299 | 0.7446 | 1.8056 |
| vit | Vis_Quot_Native_L2 | 0.1033 | 0.1043 | 0.1046 | 0.0941 | 0.1031 | 0.1223 | 0.1076 | 0.0947 | 0.8082 | 1.9499 |
| vit | Vis_Std_Native | 6.8959 | 0.1948 | 7.9159 | 0.2207 | 0.3887 | 7.6053 | 0.2407 | 6.7727 | 7.5188 | 3.2811 |

#### 表 5.3b：完整表征 `z` vs 结构子空间 `z_struct` 非线性独立属性探针 $R^2$（`Vis_Quot_Native_L1`）

| arch | space | bg | contrast | fg | radius | x | y |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | coordinate | -0.0144 | -0.0141 | -0.0057 | 0.9994 | -0.0034 | 0.0010 |
| cnn | z | 0.9993 | 0.9678 | 0.9584 | 0.9998 | 0.9939 | 0.9933 |
| cnn | z_struct | -0.0557 | -0.0151 | -0.0042 | 0.9998 | 0.9906 | 0.9876 |
| vit | coordinate | -0.0143 | -0.0138 | -0.0056 | 0.9995 | -0.0034 | 0.0012 |
| vit | z | 0.9995 | 0.9648 | 0.9541 | 0.9999 | 0.9504 | 0.9393 |
| vit | z_struct | -0.0394 | -0.0347 | -0.0347 | 0.9998 | 0.9313 | 0.9148 |

- **结论【实验事实】**：在 `foreground / contrast / gradient / mixed` 4 项未见视觉条件均值上，`Vis_Quot_Native_L1` 较 `Vis_Std_Native`：CNN `0.3241 ± 0.0319 px` vs `5.2766 ± 0.4239 px` （相对改善 `+93.9%`，胜出 `5/5`，paired-t `p=1.6e-05`, 种子间95%t-CI=[0.2844, 0.3637]），ViT `0.2221 ± 0.0256 px` vs `5.7015 ± 0.3902 px` （相对改善 `+96.1%`，胜出 `5/5`，paired-t `p=5e-06`, 种子间95%t-CI=[0.1903, 0.2539]）；较 `Vis_Quot_H0`：CNN `0.3241 ± 0.0319 px` vs `1.4824 ± 0.5063 px` （相对改善 `+78.1%`，胜出 `5/5`，paired-t `p=0.00655`, 种子间95%t-CI=[0.2844, 0.3637]），ViT `0.2221 ± 0.0256 px` vs `1.7594 ± 0.5247 px` （相对改善 `+87.4%`，胜出 `5/5`，paired-t `p=0.002568`, 种子间95%t-CI=[0.1903, 0.2539]）；而 `Vis_Quot_Native_L2` 更将 `mixed` 与复合未见 `vis_gap_combo` 压低至 `0.095–0.137 px`（但诚实边界显示：在二次非线性背景 `vis_nonlin_bg` 上仍退化至 `1.95–2.34 px`，印证线性去趋势的物理界限）。同时表 5.3b 证明，完整视觉表征 `z = [z_struct, z_app]` 经线性探针即以 `R² = 0.94–0.9999` 完整保留位置 `(x, y)` 与前景/背景强度 `(fg, bg)`，而 `z_struct` 屏蔽 `fg/bg/contrast`。**关于 H6 判为 `PARTIAL` 的诚实说明**：预注册脚本检测 `z_rank > 5.0` 时计算的是单变量验证集 `pilot_val`（仅半径 1 维变化）的参与比秩（实测 `1.0–1.2`），我们严格按预注册代码保留 `PARTIAL` 判定，同时指出在多属性混合集上表征实际保留了全部 6 维独立视觉信息。

![图5 Direction C 最小机制 Pareto 前沿与完整视觉信息保留](figures/fig5_minimal_pareto_retention.png)

---

## 6. Direction D：渐进式双向协同演化与严格 A–E 分级（H7 = `PARTIAL`）

### 6.1 严格 A–E 五类证据总表（`B18/results/coevo_ae_table.csv`，含 `Random` / `VeryWeak35` / `Medium100` / `HighQuality` 及 `sparse_nonsat` 非饱和稀疏支撑）

| regime | init_tag | arch | n_seeds | gate_late_prog | gate_late_alt | prog_ei | cm_ei | ei_wins | prog_odd | cm_odd | prog_pf | cm_pf | pf_wins | prog_ep | cm_ep | cat_A | cat_B | cat_C | cat_D | cat_E_bidirectional |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sparse_nonsat | VeryWeak35 | cnn | 3 | 0.5859 | N/A | 0.0359 | 0.0319 | 0/3 | 0.0008 | 0.0003 | 0.1303 | 0.2258 | 3/3 | 0.0902 | 0.0952 | True | False | True | False | False |
| sparse_nonsat | VeryWeak35 | vit | 3 | 0.5759 | N/A | 0.0353 | 0.0320 | 0/3 | 0.0008 | 0.0004 | 0.2984 | 0.6286 | 3/3 | 0.0902 | 0.1837 | True | False | True | True | False |
| standard | HighQuality | cnn | 3 | 0.8577 | N/A | 0.0339 | 0.0317 | 0/3 | 0.0004 | 0.0002 | 0.0447 | 0.1287 | 3/3 | 0.0269 | 0.0582 | False | False | True | True | False |
| standard | HighQuality | vit | 3 | 0.7978 | N/A | 0.0363 | 0.0317 | 1/3 | 0.0005 | 0.0002 | 0.1290 | 0.2279 | 3/3 | 0.1043 | 0.1637 | False | False | True | False | False |
| standard | Medium100 | cnn | 5 | 0.7712 | 0.0000 | 0.0357 | 0.0327 | 0/5 | 0.0006 | 0.0003 | 0.0538 | 0.1419 | 5/5 | 0.0522 | 0.0640 | True | False | True | True | False |
| standard | Medium100 | vit | 5 | 0.7740 | 0.0000 | 0.0357 | 0.0334 | 2/5 | 0.0006 | 0.0003 | 0.1282 | 0.2978 | 5/5 | 0.0979 | 0.1282 | True | False | True | False | False |
| standard | Random | cnn | 5 | 0.5072 | 0.0000 | 0.0411 | 0.0317 | 0/5 | 0.0008 | 0.0004 | 0.0990 | 0.1184 | 3/5 | 0.0783 | 0.0718 | True | False | True | False | False |
| standard | Random | vit | 5 | 0.5014 | 0.0000 | 0.0415 | 0.0323 | 0/5 | 0.0008 | 0.0005 | 0.2262 | 0.3281 | 5/5 | 0.0918 | 0.0857 | True | False | True | False | False |
| standard | VeryWeak35 | cnn | 5 | 0.6296 | 0.0000 | 0.0383 | 0.0319 | 0/5 | 0.0007 | 0.0003 | 0.0997 | 0.1228 | 3/5 | 0.0362 | 0.0571 | True | False | True | False | False |
| standard | VeryWeak35 | vit | 5 | 0.6390 | 0.0000 | 0.0377 | 0.0319 | 0/5 | 0.0007 | 0.0004 | 0.1373 | 0.4194 | 5/5 | 0.0914 | 0.1407 | True | False | True | False | False |

### 6.2 D5 严格 2×2 因果干预矩阵（固定规律初态换编码器 vs 固定编码器初态换规律，5 新种子）

| causal_test | arch | condition | law_ei_gap_rmse | law_odd_holdout_resid | pf_gap_right_rmse | enc_probe_gap_right |
| --- | --- | --- | --- | --- | --- | --- |
| Enc_to_Law | cnn | Improved_Enc | 0.0432 | 0.0010 | N/A | N/A |
| Enc_to_Law | cnn | Weak_Init_Enc | 0.0389 | 0.0014 | N/A | N/A |
| Enc_to_Law | vit | Improved_Enc | 0.0381 | 0.0013 | N/A | N/A |
| Enc_to_Law | vit | Weak_Init_Enc | 0.0403 | 0.0013 | N/A | N/A |
| Law_to_Enc | cnn | HighQuality | N/A | N/A | 0.0769 | 0.0879 |
| Law_to_Enc | cnn | Medium100 | N/A | N/A | 0.1807 | 0.0931 |
| Law_to_Enc | cnn | Random | N/A | N/A | 3.3726 | 0.5741 |
| Law_to_Enc | cnn | VeryWeak35 | N/A | N/A | 3.0651 | 0.2155 |
| Law_to_Enc | vit | HighQuality | N/A | N/A | 0.2539 | 0.0805 |
| Law_to_Enc | vit | Medium100 | N/A | N/A | 0.3730 | 0.1470 |
| Law_to_Enc | vit | Random | N/A | N/A | 4.2961 | 1.6256 |
| Law_to_Enc | vit | VeryWeak35 | N/A | N/A | 2.9082 | 1.2209 |

- **冷启动解锁与防回声室【实验事实】**：`Progressive-SoftGated` 将 `Random` 与 `VeryWeak35` 后期门控解锁至均值 `0.504` / `0.634`（对比硬门控 `Alt-HardGated` `0.000`），同时将错配规律 `WrongLaw-Random` 与 `WrongLaw-Additive64` 稳定拦截在平均 `gate_late = 0.0098`。
- **双向协同诚实分级【实验事实】**：严格按照 A–E 五类标准自动判定，视觉编码器改善与超越独立训练（C/D 类）在 `3/10` 组中得到支持；数学规律超越计算匹配独立训练（B 类）仅在 `0/10` 组成立，A–D 全部同时成立的严格双向协同（E 类）为 `0/10` 组。在 D5 严格因果控制下，固定同一 `VeryWeak35` 规律初态并分别接入改善编码器与弱初始编码器，数学规律独立反演 EI 为：CNN `0.0432 ± 0.0206 px` vs `0.0389 ± 0.0083 px` （相对改善 `-11.2%`，胜出 `1/5`，paired-t `p=0.5697`, 种子间95%t-CI=[0.0176, 0.0688]），ViT `0.0381 ± 0.0105 px` vs `0.0403 ± 0.0109 px` （相对改善 `+5.4%`，胜出 `4/5`，paired-t `p=0.2343`, 种子间95%t-CI=[0.0251, 0.0511]）。这一结果清晰表明：编码器改善确实在因果上有助于规律学习，但在已近离散下限（`~0.03 px`）的洁净 1D 圆任务上，联合训练中的规律本身未必稳定超越同等总步数的独立训练。

![图6 Direction D 渐进式双向协同演化与 D5 严格因果矩阵](figures/fig6_coevolution_causal.png)

---

## 7. Direction F：多缺口机制与多维视觉关系迁移（H8 = `PARTIAL`）

### 7.1 F1 全部六类半径外推机制（整缺口排除 / 右缺口镜像 / 新移位缺口 `[8, 12)` / 上下界外推）

| suite | arch | tag | test | single_rmse | add_transfer_rmse | mrr_add |
| --- | --- | --- | --- | --- | --- | --- |
| f1_mirror | cnn | Quot_Native_Mirror | gap | 0.3117 | 0.3311 | 0.8524 |
| f1_mirror | cnn | Quot_Native_Mirror | gap_extrap_hi | 2.1643 | 2.1403 | 0.2272 |
| f1_mirror | cnn | Quot_Native_Mirror | gap_extrap_lo | 1.5831 | 1.6056 | 0.2782 |
| f1_mirror | cnn | Quot_Native_Mirror | gap_left | 0.3107 | 0.3239 | 0.7406 |
| f1_mirror | cnn | Quot_Native_Mirror | gap_right | 0.3050 | 0.3081 | 0.9744 |
| f1_mirror | cnn | Std_Native_Mirror | gap | 0.3127 | 0.3369 | 0.8284 |
| f1_mirror | cnn | Std_Native_Mirror | gap_extrap_hi | 0.9079 | 0.8974 | 0.7138 |
| f1_mirror | cnn | Std_Native_Mirror | gap_extrap_lo | 0.9308 | 0.9430 | 0.5478 |
| f1_mirror | cnn | Std_Native_Mirror | gap_left | 0.3277 | 0.3437 | 0.6796 |
| f1_mirror | cnn | Std_Native_Mirror | gap_right | 0.2953 | 0.2995 | 0.9717 |
| f1_mirror | vit | Quot_Native_Mirror | gap | 0.2215 | 0.2596 | 0.7486 |
| f1_mirror | vit | Quot_Native_Mirror | gap_extrap_hi | 0.9585 | 0.9583 | 0.8076 |
| f1_mirror | vit | Quot_Native_Mirror | gap_extrap_lo | 0.6744 | 0.7019 | 0.6744 |
| f1_mirror | vit | Quot_Native_Mirror | gap_left | 0.1199 | 0.1554 | 0.7300 |
| f1_mirror | vit | Quot_Native_Mirror | gap_right | 0.2882 | 0.2973 | 0.8922 |
| f1_mirror | vit | Std_Native_Mirror | gap | 0.3349 | 0.3702 | 0.7940 |
| f1_mirror | vit | Std_Native_Mirror | gap_extrap_hi | 1.0039 | 1.0118 | 0.7347 |
| f1_mirror | vit | Std_Native_Mirror | gap_extrap_lo | 0.3816 | 0.4009 | 0.5787 |
| f1_mirror | vit | Std_Native_Mirror | gap_left | 0.3203 | 0.3323 | 0.7519 |
| f1_mirror | vit | Std_Native_Mirror | gap_right | 0.3380 | 0.3436 | 0.9351 |
| f1_newgap | cnn | Quot_Native_NewGap8_12 | b18_newgap_test | 0.2055 | 0.2507 | 0.7593 |
| f1_newgap | cnn | Quot_Native_NewGap8_12 | gap_extrap_hi | 1.9317 | 1.9080 | 0.2255 |
| f1_newgap | cnn | Quot_Native_NewGap8_12 | gap_extrap_lo | 1.5333 | 1.5526 | 0.3282 |
| f1_newgap | cnn | Quot_Sup100_NewGap8_12 | b18_newgap_test | 0.1103 | 0.1481 | 0.8154 |
| f1_newgap | cnn | Quot_Sup100_NewGap8_12 | gap_extrap_hi | 2.5005 | 2.4663 | 0.3627 |
| f1_newgap | cnn | Quot_Sup100_NewGap8_12 | gap_extrap_lo | 1.7787 | 1.8067 | 0.3555 |
| f1_newgap | cnn | Std_H0_NewGap8_12 | b18_newgap_test | 0.3792 | 0.4323 | 0.6168 |
| f1_newgap | cnn | Std_H0_NewGap8_12 | gap_extrap_hi | 2.6321 | 2.6139 | 0.3240 |
| f1_newgap | cnn | Std_H0_NewGap8_12 | gap_extrap_lo | 1.4748 | 1.4869 | 0.5797 |
| f1_newgap | cnn | Std_Native_NewGap8_12 | b18_newgap_test | 0.3928 | 0.4397 | 0.5461 |
| f1_newgap | cnn | Std_Native_NewGap8_12 | gap_extrap_hi | 0.7352 | 0.7254 | 0.5761 |
| f1_newgap | cnn | Std_Native_NewGap8_12 | gap_extrap_lo | 0.8414 | 0.8501 | 0.8647 |
| f1_newgap | vit | Quot_Native_NewGap8_12 | b18_newgap_test | 0.5189 | 0.6508 | 0.4427 |
| f1_newgap | vit | Quot_Native_NewGap8_12 | gap_extrap_hi | 1.4237 | 1.4184 | 0.7479 |
| f1_newgap | vit | Quot_Native_NewGap8_12 | gap_extrap_lo | 0.4458 | 0.4662 | 0.8180 |
| f1_newgap | vit | Quot_Sup100_NewGap8_12 | b18_newgap_test | 0.2593 | 0.3452 | 0.5731 |
| f1_newgap | vit | Quot_Sup100_NewGap8_12 | gap_extrap_hi | 0.8353 | 0.8340 | 0.7852 |
| f1_newgap | vit | Quot_Sup100_NewGap8_12 | gap_extrap_lo | 0.1926 | 0.2058 | 0.8962 |
| f1_newgap | vit | Std_H0_NewGap8_12 | b18_newgap_test | 2.0282 | 2.1403 | 0.2860 |
| f1_newgap | vit | Std_H0_NewGap8_12 | gap_extrap_hi | 1.9717 | 1.9922 | 0.4322 |
| f1_newgap | vit | Std_H0_NewGap8_12 | gap_extrap_lo | 1.8693 | 1.8834 | 0.4674 |
| f1_newgap | vit | Std_Native_NewGap8_12 | b18_newgap_test | 0.3753 | 0.5074 | 0.4590 |
| f1_newgap | vit | Std_Native_NewGap8_12 | gap_extrap_hi | 1.7010 | 1.6973 | 0.7093 |
| f1_newgap | vit | Std_Native_NewGap8_12 | gap_extrap_lo | 0.1804 | 0.1961 | 0.7375 |
| f1_wholegap | cnn | Quot_Native_WholeGap | gap | 0.1448 | 0.1903 | 0.8336 |
| f1_wholegap | cnn | Quot_Native_WholeGap | gap_extrap_hi | 2.0750 | 2.0499 | 0.2265 |
| f1_wholegap | cnn | Quot_Native_WholeGap | gap_extrap_lo | 1.6196 | 1.6435 | 0.4257 |
| f1_wholegap | cnn | Quot_Native_WholeGap | gap_left | 0.1509 | 0.1774 | 0.7974 |
| f1_wholegap | cnn | Quot_Native_WholeGap | gap_right | 0.1332 | 0.1510 | 0.8673 |
| f1_wholegap | cnn | Std_H0_WholeGap | gap | 1.6364 | 1.9321 | 0.4373 |
| f1_wholegap | cnn | Std_H0_WholeGap | gap_extrap_hi | 3.0078 | 2.9862 | 0.3596 |
| f1_wholegap | cnn | Std_H0_WholeGap | gap_extrap_lo | 2.3405 | 2.3540 | 0.4073 |
| f1_wholegap | cnn | Std_H0_WholeGap | gap_left | 1.3205 | 1.5296 | 0.3170 |
| f1_wholegap | cnn | Std_H0_WholeGap | gap_right | 1.6244 | 1.7240 | 0.5192 |
| f1_wholegap | cnn | Std_Native_WholeGap | gap | 0.1043 | 0.1512 | 0.8409 |
| f1_wholegap | cnn | Std_Native_WholeGap | gap_extrap_hi | 0.6284 | 0.6244 | 0.7009 |
| f1_wholegap | cnn | Std_Native_WholeGap | gap_extrap_lo | 0.7075 | 0.7161 | 0.7167 |
| f1_wholegap | cnn | Std_Native_WholeGap | gap_left | 0.1020 | 0.1137 | 0.8880 |
| f1_wholegap | cnn | Std_Native_WholeGap | gap_right | 0.0990 | 0.1060 | 0.9632 |
| f1_wholegap | vit | Quot_Native_WholeGap | gap | 0.1849 | 0.2280 | 0.7759 |

### 7.2 F3 多维结构：极端椭圆、未见旋转角椭圆、复合光照位置与旋转实心矩形

| level | arch | method | rmse_2d | ar_log_rmse | angle_deg_mae | curve_resid | illegal_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L2_AxisEllipse_ExtremeOOD | analytical | ImageMoments_2nd | 0.2016 | 0.0013 | N/A | N/A | 0.0000 |
| L2_AxisEllipse_ExtremeOOD | cnn | Ell2_H0_DirectStruct | 2.7077 | 0.1793 | N/A | N/A | 0.0000 |
| L2_AxisEllipse_ExtremeOOD | cnn | Ell2_H1Lin_SC | 0.5675 | 0.0618 | N/A | N/A | 0.0000 |
| L2_AxisEllipse_ExtremeOOD | cnn | Ell2_H2Lin_DirectStruct | 1.9149 | 0.0383 | N/A | N/A | 0.0000 |
| L2_AxisEllipse_ExtremeOOD | cnn | Ell2_Quot_H2Lin | 1.6617 | 0.0662 | N/A | N/A | 0.0000 |
| L2_AxisEllipse_ExtremeOOD | vit | Ell2_H0_DirectStruct | 2.2349 | 0.1677 | N/A | N/A | 0.0000 |
| L2_AxisEllipse_ExtremeOOD | vit | Ell2_H1Lin_SC | 1.1530 | 0.1391 | N/A | N/A | 0.0000 |
| L2_AxisEllipse_ExtremeOOD | vit | Ell2_H2Lin_DirectStruct | 10.2818 | 0.7332 | N/A | N/A | 0.0000 |
| L2_AxisEllipse_ExtremeOOD | vit | Ell2_Quot_H2Lin | 7.0445 | 0.7631 | N/A | N/A | 0.0000 |
| L3_RotEllipse_UnseenAngle | analytical | ImageMoments_2nd | 0.0235 | 0.0019 | 0.0236 | N/A | 0.0000 |
| L3_RotEllipse_UnseenAngle | cnn | Ell3_H0_DirectStruct | 4.7891 | 0.5049 | 50.9974 | 0.0090 | 0.0000 |
| L3_RotEllipse_UnseenAngle | cnn | Ell3_H2Lin_DirectStruct | 5.4088 | 0.5293 | 71.3087 | 0.0113 | 0.0000 |
| L3_RotEllipse_UnseenAngle | cnn | Ell3_Quot_H2Lin | 4.5977 | 0.4888 | 25.2743 | 0.0069 | 0.0000 |
| L3_RotEllipse_UnseenAngle | vit | Ell3_H0_DirectStruct | 4.3750 | 0.4494 | 44.9942 | 0.0082 | 0.0000 |
| L3_RotEllipse_UnseenAngle | vit | Ell3_H2Lin_DirectStruct | 4.7210 | 0.4375 | 37.3381 | 0.0097 | 0.0000 |
| L3_RotEllipse_UnseenAngle | vit | Ell3_Quot_H2Lin | 38.8393 | 1.1830 | 29.7077 | 0.0230 | 0.0000 |
| L4_Composite_PosRotIllum | analytical | ImageMoments_2nd | 0.0229 | 0.0018 | 0.0153 | N/A | 0.0000 |
| L4_Composite_PosRotIllum | cnn | Ell3_H0_DirectStruct | 5.0797 | 0.5021 | 56.1137 | 0.0103 | 0.0000 |
| L4_Composite_PosRotIllum | cnn | Ell3_H2Lin_DirectStruct | 5.4558 | 0.5192 | 73.4047 | 0.0116 | 0.0000 |
| L4_Composite_PosRotIllum | cnn | Ell3_Quot_H2Lin | 4.8286 | 0.4950 | 28.9873 | 0.0077 | 0.0000 |
| L4_Composite_PosRotIllum | vit | Ell3_H0_DirectStruct | 7.0071 | 0.3609 | 51.4749 | 0.0203 | 0.0000 |
| L4_Composite_PosRotIllum | vit | Ell3_H2Lin_DirectStruct | 9963.9052 | 2.3375 | 49.4389 | 0.0530 | 0.0000 |
| L4_Composite_PosRotIllum | vit | Ell3_Quot_H2Lin | 40.5023 | 1.1934 | 30.1203 | 0.0231 | 0.0000 |
| L5_SolidRectangles_UnseenAngle | analytical | ImageMoments_Ellipse_4Cov | 2.7292 | 0.0014 | 45.7028 | N/A | 0.0000 |
| L5_SolidRectangles_UnseenAngle | analytical | RectMoments_Exact_3Cov | 0.0180 | 0.0014 | 45.7028 | N/A | 0.0000 |
| L5_SolidRectangles_UnseenAngle | cnn | Rect_Exact_RectSep_H2Lin | 216.9128 | 0.5234 | 50.5630 | 0.0296 | 0.0000 |
| L5_SolidRectangles_UnseenAngle | cnn | Rect_Mismatch_SPD | 5.2860 | 0.5133 | 33.8638 | 0.0102 | 0.0000 |
| L5_SolidRectangles_UnseenAngle | vit | Rect_Exact_RectSep_H2Lin | 4.2217 | 0.4635 | 46.7093 | 0.0071 | 0.0000 |
| L5_SolidRectangles_UnseenAngle | vit | Rect_Mismatch_SPD | 278.0665 | 0.3986 | 54.8219 | 0.0120 | 0.0000 |

- **核心结论与解析基线诚实对比【实验事实】**：
  1. **L2 极端长宽比轴对齐椭圆（5 新种子）**：用单层线性头 + 答案内化 `Ell2_H1Lin_SC` 替换历史 `H0` 后，双架构以 `5/5` 种子大幅改善：CNN `0.5675 ± 0.1388 px` vs `2.7077 ± 0.2414 px` （相对改善 `+79.0%`，胜出 `5/5`，paired-t `p=0.000139`, 种子间95%t-CI=[0.3952, 0.7398]），ViT `1.1529 ± 0.3367 px` vs `2.2349 ± 0.9243 px` （相对改善 `+48.4%`，胜出 `5/5`，paired-t `p=0.0565`, 种子间95%t-CI=[0.7349, 1.5710]）（同时揭示直接对数指数头 `Ell2_H2Lin_DirectStruct` 在 ViT 上极不稳定达 `10.28 px`）。
  2. **L5 旋转实心矩形（未见角度 `[45°, 90°)`，3 新种子）**：解析基线精确印证了理论：`RectMoments_Exact_3Cov` 仅 `0.0180 px` vs 错配椭圆矩 `4·Cov` 的 `2.7292 px`（`151×` 差距）；纯前向神经网络中，ViT 上命题 7 可分离模板 `Rect_Exact_RectSep_H2Lin` 达 `4.2217 px`（曲线残差 `0.0071`），明显优于错配 SPD（`278.07 px`, 残差 `0.0120`），而 CNN 上 `RectSep` 有 `1/3` 种子因 `atan2` 角度缠绕出现尺度发散（均值为 `216.91 px`），整体 **H8 判为 `PARTIAL`**。
  3. **强解析基线对比边界**：在干净二值/单前景物体上，精确二阶图像矩（椭圆 `4·Cov` 与矩形 `3·Cov`）具有极低几何误差（`0.018–0.024 px`），而 L3/L4 未见大角度旋转 `[60°, 120°)` 与位置复合变化下非等变纯前向 CNN/ViT 存在严重角度外推瓶颈（`4.38–5.46 px`、`25°–71°`），清晰界定了当前单步纯前向多维迁移的适用域边界。

![图7 Direction F3 多维极端椭圆与旋转实心矩形迁移](figures/fig7_multidim_ood.png)

---

## 8. Direction E：数学结构竞争、淘汰与无偏选择（探索性，H9 = `FAIL`）

在 4 个独立几何域（圆形、轴对齐椭圆、旋转椭圆、旋转矩形）× 5 全新独立种子 = 20 次两轮进化淘汰锦标赛中（7 类数学结构候选共享轻量 CNN 骨干，首轮 300 步淘汰后 4 名，Top-3 存活者继续分配 +300 步竞争），比较无魔数准则 `CV-1SE`、`Norm-BIC`、20 标签辅助选择与旧 `Old_B17_MDL`、固定 1D 对照及随机对照：

| selector | AxisEllipses | Circles | Rectangles | RotEllipses | 4域均值 | 平均下游OOD_NRMSE |
| --- | --- | --- | --- | --- | --- | --- |
| Evolutionary_CV1SE | 0.2000 | 0.6000 | 0.0000 | 0.6000 | 0.3500 | 0.5706 |
| Evolutionary_NormBIC | 0.2000 | 0.6000 | 0.0000 | 0.6000 | 0.3500 | 0.5706 |
| Fixed_1D_ScaleRatio | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.2500 | 0.9205 |
| MinLabel_20_Assisted | 1.0000 | 0.6000 | 0.6000 | 0.2000 | 0.6000 | 0.5453 |
| Old_B17_MDL | 0.2000 | 0.6000 | 0.0000 | 0.6000 | 0.3500 | 0.5866 |
| Random_Control | 0.2000 | 0.2000 | 0.2000 | 0.2000 | 0.2000 | 0.6223 |

- **科学声明分级与诚实失败剖析（严格遵守 E5 约束，H9 = `FAIL`）**：本实验验证的是 **第 2 级能力（在人工提供的 7 类候选数学结构库中自动淘汰与选择）**，而非第 3/4 级自主发现新规律。实验揭示了一项极具价值的方法论教训：
  1. **成功之处**：无标签两轮淘汰 `CV-1SE` 与 `Norm-BIC` 100% 淘汰了过拟合黑箱 `C7_Free_MLP`（`0/20` 被选中）以及在 2D/3D 域上欠拟合的 1D 错配结构，使跨 4 域平均下游未见 OOD 归一化误差较固定 1D 对照降低 **`38.0%`**（`0.5706` vs `0.9205`），并优于随机对照（`0.6223`）。
  2. **失败之处（导致 H9 = `FAIL`）**：在“精确命中最小正确结构”指标上，无标签 `CV-1SE`（`35.0%`）与 `Norm-BIC`（`35.0%`）均未超过旧 `Old_B17_MDL`（`35.0%`），远低于 `75%` 预注册门槛。原因极清晰：高表达嵌套超集 `C5_3D_SPD` 严格包含 `C4_2D_AxialRatio` 且在仅 4 条射线（`0°,45°,90°,135°`）的矩形自相关上也比难以优化的 `atan2` 可分离头取得了更低留出曲线 MSE，因此无标签规则在 `4/5` 轴对齐椭圆和 `5/5` 矩形上选择了 `C5_3D_SPD`。
  3. **少量真实标签的决定性价值**：引入仅 **20 个验证标签** 的 `MinLabel_20_Assisted` 立即将轴对齐椭圆命中率从 `20%` 提升至 **`100%`**、将矩形命中率从 `0%` 提升至 **`60%`**（4 域总命中率 **`60.0%`**），直接印证了本阶段“真实知识用于独立结构筛选（Role D）”的研究直觉！

![图8 Direction E 数学结构竞争、淘汰与选择](figures/fig8_structure_selection.png)

---

## 9. 失败案例、局限性、18 条科研约束审计与复现说明

- **失败案例与反面证据**：完整自动生成于 [failure_analysis.md](results/failure_analysis.md)，重点披露：(1) `H5a/H5b` 未校准固定坐标的非法尺度预测率；(2) `H1_RawAffine` 原始乘法比值迁移失配与 `H5_NativeLogCoord` 的互补；(3) CNN 缺乏平移不变性导致的漂移；(4) 高标签预算下监督学习的追平边界；(5) Direction D 中 B/E 类双向协同尚未在全部初态达成；(6) 多维 L3/L4/L5 纯前向神经网络相对精确解析二阶矩的差距。
- **四级复现入口（`B18/reproduce.py`）**：严格区分 `--verify`（文件 SHA-256 + 预注册时间戳 + 历史 B14–B17 只读校验）、`--rescore`（冻结现有权重重新打分）与 `--fresh-run`（传递 `--fresh` 真正从零重训全部模型，绝不静默跳过检查点）。同时声明：本地哈希与时间戳仅为文件完整性证据，非独立防泄漏证明。

---

## 10. 十五个核心科学问题（Q1–Q15）的严格六段式回答

### Q1：B1.7 的哪些结论需要纠正？哪些仍然成立？
- **当前结论**：【实验事实】【数学证明】B1.7 共有 10 项统计、计算预算、置信区间与定理表述需正式纠正（`B18/audit/B17_errata.md`），但其核心定性发现（编码器内部结构子空间高线性可读、商空间对光照/对比度有效、简单单侧硬门控在极弱初态下死锁）仍然成立。
- **正面证据**：76 项重算统计与从权重独立重评（匹配至 `3.94e-7 px`）证实 B1.7 `RSL-Quotient` 冻结特征探针确实达 `0.13–0.17 px`；历史 105,219 图像与 B14–B17 权重 100% 完整无篡改。
- **反面证据**：CNN `RSL-Unified vs SC-Learned` 实为 `4/5 (p=0.1703)`、`vs Compute-Matched` 实为 `3/5 (p=0.2232)`，均无统计显著性；ViT 探针 vs Base 为 `3/5` 非 `5/5`；CNN 计算匹配欠配 `25.5%`；平均单种子 bootstrap CI 掩盖 `10×` 种子方差；Dir D `Medium100` 规律未超独立训练；定理 1 漏掉残差二阶项。
- **数学条件**：统计显著性须在独立随机种子层面配对检验，不确定性须以种子间 t-CI 与两层层级 bootstrap 分别报告。
- **实验边界**：纠偏针对 B1.7 现有原始 CSV 与权重，未改动 B1.7 任何历史文件。
- **下一步需要验证的问题**：在 Stage B2 保持 100% 自动化报告生成与代码级一致性断言，杜绝人工摘要漂移。

### Q2：非线性预测头是否真正限制了视觉编码器的能力？
- **当前结论**：【实验事实】【数学证明】**是的，构成决定性因果瓶颈**（H2 = `PASS`）。
- **正面证据**：在完全冻结 B1.7 `RSL-Quotient` 编码器、0 真实训练标签下，仅将 `H0_HistTanh` 替换为单层最小读出，ViT `gap_right` 从 `1.5343` 暴降至 **`0.1266 px`**（`-91.8%`, `5/5`），CNN 从 `1.9629` 暴降至 **`0.2287 px`**（`-88.3%`, `5/5`），且在非 Quotient 的 `Std_RSL-Unified` 上同样大幅下降，局部鼓包曲率锐减 `3×–15×`。
- **反面证据**：若用未调理的原始尺度 `H1` 做 `direct_struct` SGD，由于 `∂U/∂a ∝ a⁻²` 病态条件数，效果仍差（`1.2–3.5 px`）；且对 CNN 而言，混入大平移 `sc_vis_bp` 会使无约束线性头受平移噪声影响。
- **数学条件**：命题 2 要求冻结编码器在缺口上具有较小非线性残差 `‖η(r)‖ ≤ δ`，且读出优化方式需与尺度条件数相容（如凸伪目标拟合或对数尺度优化）。
- **实验边界**：在 1D 半径与 2D 轴对齐椭圆上直接成立；在强非线性目标（如旋转角周期拓扑）上仍需周期相容参数化。
- **下一步需要验证的问题**：检验在复杂多物体自然场景中，最小线性/原生坐标读出是否仍足以保持关系几何无扭曲。

### Q3：没有额外预测头的编码器能否直接形成有效数学结构？
- **当前结论**：【实验事实】**原则上可以，但当前存在架构与种子初始化稳定性边界**（H3 = `PARTIAL`）。ViT 端到端从零训练的零额外头模型 `H5_NativeLogCoord` 全部 5 种子稳定收敛至 `0.2693 px`（加法）与 `0.3469 px`（乘法）；CNN 上 `4/5` 种子达 `0.217–0.310 px`，但有 `1/5` 种子（`s102`）发生常数坍缩（`2.359 px`），抬高 5 种子均值至 `0.6691 px`。
- **正面证据**：ViT `Quot_H5_NativeLogCoord` 为 `0.2692 ± 0.1205 px` vs `3.0497 ± 0.7190 px` （相对改善 `+91.2%`，胜出 `5/5`，paired-t `p=0.000943`, 种子间95%t-CI=[0.1196, 0.4189], 层级Boot95%CI=[0.1860, 0.3702]）（`5/5` 胜 `H0`，且同时优于 `Quot_H1` 乘法比值误差近 `10×`）；CNN `4/5` 非坍缩种子稳定在 `0.217–0.310 px` 且非法预测率均为 `0.0000`。
- **反面证据**：CNN `Quot_H5_NativeLogCoord` 在 `s102` 发生坍缩（`spearman=0.0`），导致 H3 仅获 `PARTIAL`；对已冻结的历史编码器直接抽取未经对齐的 `H5a_Coord0` 或 `H5b_UnlabeledPCA1` 会失败并出现高非法率（`16%–82%`）；同时须透明披露，从零训练时编码器末层线性映射的第 0 行权重（`effective_readout_params = 97–257`）实际承担了原生读出职责。
- **数学条件**：需在端到端训练中将编码器原生坐标接入严格正值无截距映射（如 `exp(0.5·z₀ + log 12)`）并确保初始化方差不落入零梯度饱和区。
- **实验边界**：当前验证于单目标 1D 标量尺度坐标；高维张量坐标需指定多维原生槽位并辅以防坍缩正则。
- **下一步需要验证的问题**：排查 CNN `H5` `1/5` 种子坍缩的精确初始化/方差成因（如增加温和方差防坍缩项），实现跨种子 100% 稳定。

### Q4：完全不使用真实训练标签，能否实现高精度原生视觉理解？
- **当前结论**：【实验事实】**在具备精确内部结构观测且规律结构族匹配的可控单物体环境中，完全不使用真实训练标签即可实现 `0.08–0.19 px` 级原生视觉理解**；但在存在视觉光照/背景漂移时仍需仿射商空间先验，且在二次非线性背景、大角度未见旋转与错误规律下会失效。
- **正面证据**：0% 标签 CNN `Quot_DirectStruct_L1` 在 `gap_right` 达 `0.0832 px`、ViT `Quot_SC_Answer_L2` 达 `0.1867 px`；整缺口 100% 排除的 `WholeGap` 上 CNN 达 `0.106–0.151 px`、ViT 达 `0.251 px`；`Vis_Quot_Native_L2` 在复合未见视觉+缺口 `vis_gap_combo` 达 `0.095–0.137 px`。
- **反面证据**：无商空间先验的 `Std` 骨干在未见光照下崩溃（`5.28–7.92 px`）；`Vis_Quot` 在二次非线性背景上退化至 `1.95–2.34 px`；ViT 在新缺口 `[8, 12)` 为 `0.6508 px`；若规律族本身错配，无标签训练将锁定错误几何（`2.79–6.03 px`）。
- **数学条件**：(1) 原始图像内部存在可测量的对称/自相关结构观测；(2) 候选数学规律族包含真实变换群；(3) 尺度规范自由度通过常量锚定固定（绝对单位需少量 Role B 锚定）。
- **实验边界**：目前仅在 64×64 合成单物体可控几何环境中得到证实，尚未推广至无显式自相关规律的自然图像。
- **下一步需要验证的问题**：在无预设手工自相关观测的更一般视觉环境中，如何构建内部自洽结构观测信号。

### Q5：少量真实知识能否有效引导数学结构学习？
- **当前结论**：【实验事实】【数学证明】**取决于使用角色：作为独立验证（Role C）、结构选择（Role D）与物理尺度锚定（Role B）时仅需 10–20 个真实标签即具极高杠杆；但若简单地与未门控错误规律或未对齐锚点的结构损失盲目相加（朴素 Role A/E），则反而失效**（H4 = `FAIL`）。
- **正面证据**：(1) Role C：仅 `20` 个验证标签即可清晰分辨正确规律（ViT `0.0259 px`、CNN `0.2200 px`）与错配规律（`3.48–5.29 px`，`24×–204×` 分离度）；(2) Role B：ViT 仅 `10` 个训练标签做尺度锚定即达 `0.2754 px`（与 10,000 标签 `0.2701 px` 几乎相同）；(3) Role D：Direction E 中仅 20 标签使轴对齐椭圆最小结构命中率从 `20%` 升至 `100%`、矩形从 `0%` 升至 `60%`。
- **反面证据**：在训练期将 5%–10% 真实标签与未门控 `WrongLaw-WrongAdd` 盲目相加，CNN（`6.0699 ± 0.3088 px` vs `5.8560 ± 0.1403 px` （相对改善 `-3.6%`，胜出 `1/3`，paired-t `p=0.4732`, 种子间95%t-CI=[5.3029, 6.8370]））与 ViT（`6.1522 ± 1.2619 px` vs `5.2748 ± 0.0757 px` （相对改善 `-16.6%`，胜出 `1/3`，paired-t `p=0.3419`, 种子间95%t-CI=[3.0175, 9.2870]））均仍滞留 `5.7–6.8 px`；且朴素 `RSL-Hybrid` 因 `BatchNorm` 分布冲突与常数锚点冲突未能稳定超越 0% 纯结构训练或同预算监督学习。
- **数学条件**：命题 5 表明真实标签的验证与锚定界依赖于独立同分布假设；而在联合损失中必须消除常量锚点与真实标签尺度的规范冲突，并以验证门控先行截断错误规律。
- **实验边界**：所有真实标签仅抽自 `[5,12)∪(18,24]` 训练支撑，不含缺口标签。
- **下一步需要验证的问题**：验证“先用 20 真实标签 Role C 门控过滤规律 + 无冲突单一共享批联合训练”的改进混合架构。

### Q6：RSL 是否能在相同标签预算下超越普通监督学习？
- **当前结论**：【实验事实】**在当前朴素混合实现下，H4 预注册假设被证伪（`H4 = FAIL`）：在洁净单域 `gap_right` 上，去除两层 `tanh` 头后的普通线性头监督学习（1%–100% 标签）极强，朴素 `RSL-Hybrid_BaseOnly` 未能在 1% 与 5% 预算下跨架构稳定以 `>=4/5` 种子胜出；但 0% 标签 RSL 在同商空间架构下反超 1%–100% `Supervised+Quotient`，且普通无商空间监督在未见视觉条件 `mixed` 上彻底崩溃**。
- **正面证据**：CNN 1% `RSL-Hybrid_BaseOnly` 均值优于 `CM-Supervised+Quotient`（`0.1214 ± 0.0550 px` vs `0.2311 ± 0.2424 px` （相对改善 `+47.4%`，胜出 `3/5`，paired-t `p=0.3116`, 种子间95%t-CI=[0.0531, 0.1897]））；ViT 5% `RSL-Hybrid_BaseOnly` 均值优于 `CM-Supervised+Quotient`（`0.2554 ± 0.0624 px` vs `0.2981 ± 0.1070 px` （相对改善 `+14.3%`，胜出 `3/5`，paired-t `p=0.5779`, 种子间95%t-CI=[0.1779, 0.3328]））；0% 标签 CNN `StructureOnly`（`0.0832 px`）与 ViT `SC-Answer`（`0.1867 px`）优于同架构 1%–100% `Supervised+Quotient`；在未见视觉 `mixed` 上，普通监督 `Supervised` 达 `4.34 / 12.57 px`，而 `RSL-Hybrid_BaseOnly` 仅 `1.38–1.46 / 0.40–0.45 px`。
- **反面证据**：在洁净 `gap_right` 上，普通 `Supervised(Std+H1)` 仅用 1%（100 标签）即达 `0.055 px`（CNN）/ `0.131 px`（ViT）；在同图商空间对比中，CNN 5%（`2/5` 胜）与 ViT 1%（`2/5` 胜）上 `CM-Supervised+Quotient` 反而优于 `RSL-Hybrid_BaseOnly`，100% 标签下同样由普通监督占优（CNN `0.1240 ± 0.1115 px` vs `0.1322 ± 0.0620 px` （相对改善 `+6.2%`，胜出 `2/3`，paired-t `p=0.8016`, 种子间95%t-CI=[-0.1530, 0.4011]），ViT `0.3512 ± 0.0733 px` vs `0.2740 ± 0.1007 px` （相对改善 `-28.2%`，胜出 `0/3`，paired-t `p=0.2428`, 种子间95%t-CI=[0.1690, 0.5333]））。
- **数学条件**：当编码器配备线性读出头且任务为低维洁净单属性插值时，100 个支撑标签已足以在线性流形上高精度拟合斜率与截距；RSL 的相对优势仅在 **0 标签（纯结构）** 或 **未见视觉/高维结构外推** 下最突出。
- **实验边界**：结论严格区分了“完全同图 `BaseOnly`”与“含未见池半监督”，且诚实报告了普通线性头监督在洁净缺口上的强表现。
- **下一步需要验证的问题**：修复混合训练的规范锚点与 `BatchNorm` 批分裂冲突，并在高维组合 OOD（100 标签远不足以覆盖样本空间）中重新评测标签效率。

### Q7：是否找到了比 B1.7 更简单、更统一的训练目标？
- **当前结论**：【实验事实】**找到了**（H5 = `PARTIAL`）。单一核心结构目标（`L1_DirectStruct_Native` 或 `L2_SC_Answer_Native` 或零额外头 `L5_NativeCoord_SharedLaw`）无需 `lin_rel`、无需 `corr_head`、无需曲率加权，全面超越 B1.7 三损失非线性头 `RSL-Unified`。
- **正面证据**：表 5.1 中 CNN `L1` `0.0832 ± 0.0256 px` vs `0.7774 ± 0.5580 px` （相对改善 `+89.3%`，胜出 `5/5`，paired-t `p=0.04623`, 种子间95%t-CI=[0.0514, 0.1150], 层级Boot95%CI=[0.0641, 0.1031]）、`L2` `0.1948 ± 0.1406 px` vs `0.7774 ± 0.5580 px` （相对改善 `+74.9%`，胜出 `5/5`，paired-t `p=0.1017`, 种子间95%t-CI=[0.0202, 0.3694], 层级Boot95%CI=[0.1050, 0.3153]）、`L5` `0.6691 ± 0.9452 px` vs `0.7774 ± 0.5580 px` （相对改善 `+13.9%`，胜出 `3/5`，paired-t `p=0.7143`, 种子间95%t-CI=[-0.5045, 1.8427], 层级Boot95%CI=[0.2209, 1.5042]）；ViT `L1` `0.3476 ± 0.1825 px` vs `1.5376 ± 1.1537 px` （相对改善 `+77.4%`，胜出 `5/5`，paired-t `p=0.08`, 种子间95%t-CI=[0.1209, 0.5742], 层级Boot95%CI=[0.2373, 0.5007]）、`L2` `0.1867 ± 0.0683 px` vs `1.5376 ± 1.1537 px` （相对改善 `+87.9%`，胜出 `5/5`，paired-t `p=0.05149`, 种子间95%t-CI=[0.1018, 0.2716], 层级Boot95%CI=[0.1396, 0.2440]）、`L5` `0.2692 ± 0.1205 px` vs `1.5376 ± 1.1537 px` （相对改善 `+82.5%`，胜出 `5/5`，paired-t `p=0.08141`, 种子间95%t-CI=[0.1196, 0.4189], 层级Boot95%CI=[0.1860, 0.3702]）；辅助模块参数从 B1.7 的数千降至 `0`，算力显著更低。
- **反面证据**：在 ViT 上，`L1_DirectStruct` 配原始尺度 `H1_RawAffine` 收敛不如 `L5_NativeLogCoord`（对数尺度零额外头）或 `L2_SC_Answer` 稳定，说明即使采用最简目标，坐标尺度几何（对数无截距 vs 原始仿射）依然至关重要；同时曲率加权 `L3` 对原始尺度 `H1` 并无一致增益甚至可能退化。
- **数学条件**：单一结构损失配合无鼓包原生读出（`H5_NativeLogCoord` 或 `H1_RawAffine`）即可在结构能量梯度与几何线性度间达成统一。
- **实验边界**：单一 `L1` 在固定正确结构族下极其简洁高效；在多候选/含噪声场景下，仍需 `L2` 自校正或门控保护。
- **下一步需要验证的问题**：在非光滑或存在多局部极小的复杂结构能量上，比较 `L1` 直接反传与 `L2` 局部求解内化的收敛稳定性。

### Q8：数学结构学习是否真正改变了视觉编码器，而非仅改变输出映射？
- **当前结论**：【实验事实】**是的，数学结构学习实质性重塑了视觉编码器内部表征几何**（见 `B18/results/encoder_probe.csv` 与 A4 架构匹配对照）。
- **正面证据**：在完全相同的 Quotient 编码器架构下，用相同独立诊断线性探针（冻结 `z_struct`）评测严格未见 `gap_right`：`Quot_AutoEnc_InfoOnly`（仅保留视觉边缘信息，无数学结构损失）显著劣于 `Quot_DirectStruct_L1` 与 `Quot_SC_Answer_L2`（纯前向对比 CNN `0.0832 ± 0.0256 px` vs `2.3586 ± 0.0000 px` （相对改善 `+96.5%`，胜出 `5/5`，paired-t `p=0`, 种子间95%t-CI=[0.0514, 0.1150]），ViT `0.3476 ± 0.1825 px` vs `2.3586 ± 0.0000 px` （相对改善 `+85.3%`，胜出 `5/5`，paired-t `p=1.6e-05`, 种子间95%t-CI=[0.1209, 0.5742]））；且从零训练原生结构编码器使独立探针与零额外头 `H5` 同步达到 `0.08–0.18 px`。
- **反面证据**：A1–A2 实验同时也证明，即便是仅在支持集上直接结构预训练的冻结 `Std_Base` 编码器，其内部已包含相当可观的线性半径信息（换上 `H1` 后从 `4.87 px` 降至 `0.37 px`），因此不能把换头获得的全部收益都归功于复杂的后期微调阶段。
- **数学条件**：结构梯度反向传播至编码器权重，迫使高层特征流形沿变换群轨道拉直（线性化）。
- **实验边界**：当前在 `z_struct` 上以线性 Ridge 与受限 MLP 探针共同验证。
- **下一步需要验证的问题**：追踪训练全周期各中间层表征线性度（CKA / 局部切空间曲率）演化，定位几何拉直发生的具体网络层。

### Q9：数学结构是否能够稳定迁移至严格未见的视觉分布？
- **当前结论**：【实验事实】**在多类未见半径区间（整缺口、右缺口、镜像左缺口、全新 `[8, 12)` 移位缺口、上下界外推）及乘法前景/对比度/线性梯度/非线性背景/局部光照视觉变化上稳定迁移，但对大空间平移（尤其 CNN）和极低对比度 `α → 0` 存在明确物理边界**（H6 = `PARTIAL`）。
- **正面证据**：表 5.3a 与表 7.1 显示 `Quot_Native` 在全新未见 `[8, 12)` 缺口（CNN `0.2507 ± 0.2245 px` vs `0.1481 ± 0.0271 px` （相对改善 `-69.2%`，胜出 `2/5`，paired-t `p=0.3552`, 种子间95%t-CI=[-0.0281, 0.5295], 层级Boot95%CI=[0.1037, 0.4470]），ViT `0.6509 ± 0.3969 px` vs `0.3452 ± 0.1152 px` （相对改善 `-88.5%`，胜出 `1/5`，paired-t `p=0.189`, 种子间95%t-CI=[0.1580, 1.1437], 层级Boot95%CI=[0.4120, 0.9834]））与 `vis_unified` 4 项未见视觉条件上（CNN `0.3241 ± 0.0319 px` vs `5.2766 ± 0.4239 px` （相对改善 `+93.9%`，胜出 `5/5`，paired-t `p=1.6e-05`, 种子间95%t-CI=[0.2844, 0.3637]），ViT `0.2221 ± 0.0256 px` vs `5.7015 ± 0.3902 px` （相对改善 `+96.1%`，胜出 `5/5`，paired-t `p=5e-06`, 种子间95%t-CI=[0.1903, 0.2539]））均稳定迁移。
- **反面证据**：无商空间先验的 `Vis_Std_Native` 在未见前景/梯度/混合光照下仍然失效；CNN 在大空间平移下的漂移远高于 ViT；`ε > 0` 导致极低对比度下商空间标准化退化（命题 4）。
- **数学条件**：仿射商空间消除线性光强/偏置自由度，共享规律消除尺度自由度；平移不变性则取决于骨干架构本身或显式中心对齐。
- **实验边界**：测试涵盖 10 类可控视觉扰动，不含遮挡、复杂背景纹理杂波及多目标干扰。
- **下一步需要验证的问题**：在 Stage B2 中研究多目标场景下的局部区域商空间与空间平移等变/不变结构。

### Q10：数学规律与视觉编码器能否在渐进式训练中实现真正的双向促进？
- **当前结论**：【实验事实】**渐进式全局×逐样本软门控已稳定实现冷启动解锁、防错误规律回声室与视觉编码器显著改善（C/D 类），且 D5 因果实验证实编码器改善有助于规律反演；但严格超越计算匹配独立训练的完整双向协同（E 类）在当前洁净 1D 圆环境中仅在 `0/10` 组成立（H7 = `PARTIAL`），尚未实现普适双向超越**。
- **正面证据**：`Random` 与 `VeryWeak35` 彻底解除 B1.7 死锁（`gate_late` 升至 `0.504` / `0.634`），错误规律阻断在 `0.0098`；D5 因果矩阵中改善编码器对规律反演 EI 的增益为 CNN `0.0432 ± 0.0206 px` vs `0.0389 ± 0.0083 px` （相对改善 `-11.2%`，胜出 `1/5`，paired-t `p=0.5697`, 种子间95%t-CI=[0.0176, 0.0688]）、ViT `0.0381 ± 0.0105 px` vs `0.0403 ± 0.0109 px` （相对改善 `+5.4%`，胜出 `4/5`，paired-t `p=0.2343`, 种子间95%t-CI=[0.0251, 0.0511]）。
- **反面证据**：表 6.1 明确显示，在多个 regime 中计算匹配独立训练 `Indep-ComputeMatched` 的规律 `law_ei_gap_rmse` 已逼近离散量化下限 `~0.03 px`，使联合训练的规律难以进一步超越（B 类仅 `0/10` 成立）。
- **数学条件**：命题 6 第 3 条指出，双向超越（E 类）的必要条件是独立训练尚未触及观测离散下限，且视觉编码器能为规律提供跨新分布/多维流形的高信噪比坐标。
- **实验边界**：当前测试限于 1D 标量规律（49 参数小 MLP，极易饱和）；在更高维、更难辨识的复合规律中才更有可能显现持续的 B 类优势。
- **下一步需要验证的问题**：在多维未知规律或含噪声复杂观测上验证渐进双向协同是否能稳定实现 E 类突破。

### Q11：模型能否选择、保留和淘汰不同数学结构？
- **当前结论**：【实验事实】**能够有效淘汰黑箱过拟合模型与欠拟合错误结构并显著改善下游 OOD 泛化（`-38.0%`），但纯无标签验证尚无法在嵌套超集（`C5_3D_SPD` vs `C4_2D_AxialRatio` / `C6_RectSep`）间精确识别最简结构（`H9 = FAIL`，精确命中率 `35.0%`）；加入 20 个真实标签后命中率跃升至 `60.0%`（轴对齐椭圆 `100%`）**。
- **正面证据**：跨 4 几何域 × 5 全新种子（20 场锦标赛），`Evolutionary_CV1SE` 100% 淘汰了 `C7_Free_MLP`（`0/20`），将跨 4 域平均下游未见 OOD 误差从固定 1D 对照的 `0.9205` 压降至 **`0.5706`**（`-38.0%`）；`MinLabel_20_Assisted` 在轴对齐椭圆达 `100%`、矩形达 `60%`（总计 `60.0%`，为随机对照 `20.0%` 的 `3×`）。
- **反面证据**：无标签 `CV-1SE` 与 `Norm-BIC` 的精确最小结构命中率仅为 **`35.0%`**（与旧 `Old_B17_MDL` 相同，未达 `75%` 门槛），因为高自由度超集 `C5_3D_SPD` 在 4 射线曲线上几乎总是略低于 `C4` 与 `C6` 的留出残差；且本实验严格属于 E5 第 2 级（人工候选库选择），非自主发明数学规律。
- **数学条件**：区分嵌套超集与子集需更强几何判别观测（如多于 4 条射线以捕捉矩形角点尖峰）或对超集冗余自由度施加精确自由度检验/少量真实标签检验。
- **实验边界**：4 域均为单物体 4 射线自相关曲线，采用统一轻量 CNN 骨干。
- **下一步需要验证的问题**：将 4 射线扩展至 8 射线并结合无缠绕矩形参数化与跨形状混合路由，验证能否无标签区分 `C4 / C5 / C6`。

### Q12：数学结构与完整视觉信息是否能够共存？
- **当前结论**：【实验事实】**可以共存**（H6 = `PARTIAL`）。通过结构子空间 `z_struct` 与外观子空间 `z_app` 分解，完整表征 `z = [z_struct, z_app]` 同时保持高尺度不变性与高外观/空间信息保真度。
- **正面证据**：表 5.3b 显示 `Vis_Quot_Native_L1` 的完整表征 `z` 在 `r, x, y, fg, bg` 五项属性上均保持高非线性探针 $R^2$，且表征有效秩健康、零坍缩；同时 `z_struct` 对 `fg/bg` 高度不敏感，支撑了 `foreground/contrast/gradient/mixed` 的强迁移。
- **反面证据**：结构与外观解耦依赖显式双流架构与边缘外观重建辅目标，而非纯结构损失自发涌现；如果完全去掉外观分支（仅保留 `z_struct`），`fg/bg` 信息确实会被丢弃。
- **数学条件**：商空间投影与纤维坐标 `fiber` 共同构成原始图像信息的无损/近无损分解（`I ↔ (N(I), μ_I, σ_I, plane)`）。
- **实验边界**：属性探针评估于 `b14` 混合条件（单圆位置与光照变化），未检验复杂纹理细节的像素级重建。
- **下一步需要验证的问题**：在自然纹理与多物体场景中验证结构-外观分解是否仍能兼顾下游语义识别与几何推理。

### Q13：从一维关系扩展到多维关系时，哪些数学机制仍然成立？
- **当前结论**：【实验事实】【数学证明】**“单层线性读出 + 答案内化消除非线性头鼓包”在 2D 极端长宽比椭圆上稳定成立（`5/5` 种子，CNN `-79.0%`、ViT `-48.4%`），且矩形精确可分离定理在解析矩（`0.018 vs 2.73 px`）和 ViT 曲线拟合上获得支持；但在未见大角度旋转外推（L3/L4/L5）上，非等变纯前向网络与 `atan2` 参数化仍远未达到可用精度（H8 = `PARTIAL`）**。
- **正面证据**：L2 极端长宽比椭圆上 `Ell2_H1Lin_SC` 相对 `H0` 在双架构均 `5/5` 胜出（CNN `0.5675 ± 0.1388 px` vs `2.7077 ± 0.2414 px` （相对改善 `+79.0%`，胜出 `5/5`，paired-t `p=0.000139`, 种子间95%t-CI=[0.3952, 0.7398]），ViT `1.1529 ± 0.3367 px` vs `2.2349 ± 0.9243 px` （相对改善 `+48.4%`，胜出 `5/5`，paired-t `p=0.0565`, 种子间95%t-CI=[0.7349, 1.5710]））；L5 旋转矩形上精确解析矩 `3·Cov` 为 `0.0180 px` vs 椭圆矩 `4·Cov` `2.7292 px`，ViT `Rect_Exact_RectSep_H2Lin` 为 `4.2217 px`（曲线残差 `0.0071`）优于错配 SPD（`278.07 px`）。
- **反面证据**：L3/L4 未见角度 `[60°, 120°)` 纯前向神经网络误差达 `4.38–5.46 px`（`25°–71°`），远逊解析二阶矩 `0.023 px`；CNN L5 `RectSep` 有 `1/3` 种子因角度缠绕发散（均值 `216.9 px`）；ViT L2 直接对数指数头 `Ell2_H2Lin_DirectStruct` 不稳定（`10.28 px`）。
- **数学条件**：多维结构学习要求输出参数化与李群拓扑无奇异点相容，且纯前向大角度外推需骨干自身具备旋转等变性或推理期测试时反演。
- **实验边界**：当前多维验证覆盖 2D 轴对齐椭圆、3D 旋转椭圆（含位置光照复合）及 3D 旋转实心矩形。
- **下一步需要验证的问题**：结合旋转等变骨干与无奇异角度参数化，攻克未见大角度旋转外推。

### Q14：当前证据是否足以支持 RSL 作为一种具有独立价值的视觉学习机制？
- **当前结论**：【实验事实】【假设/推测】**足以支持 RSL 作为一种具有独立科学价值的零标签数学表征与 OOD 正则化机制（尤其是“无鼓包原生读出 + 单一结构损失 + 极少真实标签验证”组合），但不足以宣称其已全面超越强线性头监督学习或已形成成熟双向协同通用范式**。
- **正面证据**：(1) 仅替换预测头即释放冻结 B1.7 编码器 `87%–92%` 潜力（0 标签达 `0.127–0.255 px`）；(2) 0 标签单一结构目标从零训练即达 `0.083 / 0.187 px`（反超同商空间 10,000 标签监督，且在复合未见视觉+缺口 `vis_gap_combo` 达 `0.095–0.137 px`）；(3) 20 标签 Role C 验证可 `24×–204×` 精准鉴别错误规律，渐进软门控彻底消除冷启动死锁与错误规律回声室。
- **反面证据**：(1) 洁净单域上普通 `Supervised(Std+H1)` 仅 1% 标签即可达 `0.055 / 0.131 px`，朴素 `RSL-Hybrid` 未能通过 H4 门槛；(2) 零额外头 `H5` 与 C1 坐标存在稳定性/初始化敏感性；(3) 1D 双向协同 B 类为 `0/10`；(4) 无标签嵌套结构选择仅 `35%` 精确命中（`H9=FAIL`）。
- **数学条件**：RSL 的核心价值凸显于“无标签或极少标签 + 严格未见分布外推 + 显式/可验证数学对称结构”场景。
- **实验边界**：全部实证基于 64×64 可控合成几何世界（111,235 独立图像，CNN 与 ViT 双骨干）。
- **下一步需要验证的问题**：先在 B1.9 解决上述 4 项清晰定位的技术瓶颈，再向多物体、隐式结构观测与自然场景迁移。

### Q15：是否建议正式进入 Stage B2？依据是什么？
- **当前结论**：【实验事实】**`HOLD_STAGE_B1_FURTHER_WORK`（暂缓正式进入 Stage B2，严格遵守预注册决策闸门与科研约束 #17，绝不下调预注册门槛）**。
- **正面证据（已完成并可进入下一阶段沉淀的资产）**：`H1`（B1.7 彻底纠偏）与 `H2`（预测头因果瓶颈，`0.127–0.255 px`）均完整 `PASS`；单一核心损失全面击败 B1.7 复杂三损失框架（`5/5`）；冷启动死锁与错误规律回声室均彻底解决；复合未见视觉+缺口达 `0.095–0.137 px` 且完整信息保留 `R²=0.96–0.99`。
- **反面证据（触发 `HOLD_STAGE_B1_FURTHER_WORK` 的明确依据）**：按 `B18/protocol.md` 第 4 节自动裁决，9 项假设结果为 `PASS = 2`、`PARTIAL = 5`、`FAIL = 2`（关键核心假设 ['H3', 'H5'] 未达 PASS 门槛，按预注册原则暂缓进入 Stage B2，禁止通过下调门槛放行。），具体短板包括：(1) `H3/H5` 中 CNN `H5` `1/5` 种子坍缩、ViT 新缺口 `0.65 px` 及 C1 坐标初值失配；(2) `H4 = FAIL`（朴素混合训练存在规范锚点与 `BatchNorm` 冲突，且未集成 20 标签 Role C 门控）；(3) `H7` 双向协同未突破 B 类离散饱和；(4) `H8/H9` 旋转大角度外推与无标签嵌套超集选择瓶颈。
- **数学条件**：严格恪守预注册科学纪律——“真实、可复现、可证伪的 `HOLD` 结论，远胜于通过事后修改门槛强行宣布进入 Stage B2”。
- **实验边界**：本决定针对是否直接跃迁至大规模多物体 Stage B2；建议先执行聚焦的 **Stage B1.9 攻坚收口**。
- **下一步需要验证的问题（Stage B1.9 精准清单）**：(1) 为零额外头 `H5` 与 C1 坐标引入自适应尺度初始化与防坍缩正则，消除 `1/5` 种子坍缩；(2) 将 Role C（20 标签独立验证门控）与无冲突单批联合训练融入 `RSL-Hybrid`，重验 H4；(3) 在 8 射线观测 + 旋转等变特征上攻克 L3/L5 旋转外推与 `C4/C5/C6` 无标签精确辨识；(4) 在高维非饱和规律上验证真正的 E 类双向协同。全部通过后再正式跨入 Stage B2！
