# RSL v0.2 Stage B1.7 独立审计勘误表（B17 Errata）

本勘误表由 `B18/audit/run_b17_audit.py` 在保持 `B14/`、`B15/`、`B16/`、`B17/`、`outputs/`、`scripts/`、`data/` 严格只读的前提下，直接重算全部原始 CSV、校验权重检查点并逐行审计 `B17/report.py`、`B17/analysis.py`、`B17/math.md`、`B17/reproduce.py` 与 `B17/data_b17.py` 后自动生成。

---

## 一、统计结论与逐种子表不一致清单（全部已核实）

| 编号 | B1.7 报告位置与原宣称 | 原始 CSV 独立重算真相 | 差异性质与纠正 |
| :---: | --- | --- | --- |
| **E1** | `B17/report.md` 执行摘要（`report.py:298`）：CNN `RSL-Unified` 对 `SC-Learned` 与 `Compute-Matched` **"5/5 胜出"** | CNN `RSL-Unified` vs `SC-Learned`：**4/5**（seed 45: `1.098 > 0.933`），`p = 0.1703`，95% CI `[-1.000, +0.249]` | **硬编码错误**：实际仅 4/5 胜且**无统计显著性**（仅属数值改善） |
| **E2** | `B17/report.md` 执行摘要称 **"5/5 胜出"**，第 8 节正文（`report.py:372`）称 **"4/5 胜"**（紧挨着的表格却写 `3/5`） | CNN `RSL-Unified` vs `Compute-Matched`：**3/5**（seed 45: `1.098 > 0.961`，seed 46: `0.579 > 0.575`），`p = 0.2232`，95% CI `[-1.127, +0.357]` | **硬编码错误 + 协议门槛漏检**：`analysis.py:165` 未检查预注册 `>= 4/5` 胜率要求；实际仅 3/5 胜且 `p = 0.2232` 不显著 |
| **E3** | `B17/report.md` 第 9 节（`report.py:385`）与 Q4（`report.py:678`）：ViT 冻结编码器线性岭探针对 `Base` **"5/5 种子全胜"** | ViT `RSL-Unified` vs `Base` 线性岭探针：**3/5**（Base 在 seed 42 `0.152 < 0.486`、seed 43 `0.412 < 0.796` 胜出！），`p = 0.4540` | **硬编码错误**：正文与同页表格自相矛盾；且 CNN 上 `ContStruct (0.419)`、`Compute-Matched (0.420)` 与 `SC-Learned (0.438)` 线性岭探针均值均低于 `RSL-Unified (0.584)`（`p = 0.6216`） |
| **E4** | `B17/report.md` 执行摘要（`report.py:299`）与第 11 节（`report.py:424`）：`RSL-Quotient` vs `Vis-SC-Learned` **"全部 5/5 种子 `p < 0.0001`"** | CNN `fg/ct/mixed/local_illum` 确 `< 0.0001`，但 ViT `foreground` **`p = 0.0039`**、ViT `contrast` **`p = 0.0039`**、ViT `mixed` **`p = 0.0009`**、CNN `nonlin_bg` `p = 0.0046` | **以偏概全**：ViT 乘法条件为 `p = 0.0039`（`< 0.005`），不能统称 `p < 0.0001` |
| **E5** | `B17/report.md` 执行摘要（`report.py:300`）与第 12 节（`report.py:462`）：`Medium100` `Joint-Gated-Anchored` 在规律与编码器上"全面击败 `Indep-ComputeMatched`" | 规律 EI：CNN `Joint 0.0321` vs `Indep 0.0301` (**0/3** 胜，`p = 0.0939`)；ViT `Joint 0.0320` vs `Indep 0.0309` (**0/3** 胜，`p = 0.1122`)；留出奇数残差 `0.0003` vs `0.0001/0.0002`（均 0/3 胜） | **过度宣称**：`Joint-Gated-Anchored` 仅使规律优于 `Init_r0`（A 类），**并未使规律超越独立训练（B 类失败）**，且池内 `pf_gap_left` 亦逊于 `Indep-ComputeMatched`。仅在未见 `pf_gap_right` 占优（CNN `1.294` vs `3.720`，`p=0.1232`；ViT `1.717` vs `2.517`，`p=0.2727`）。**不构成双向协同演化（E 类失败）** |
| **E6** | `B17/report.py:139-140` 置信区间构造：`ci_l = sub["ci95_cluster_lo"].mean()`、`ci_h = sub["ci95_cluster_hi"].mean()` | CNN `RSL-Unified` `gap_right` 权重重算（与 CSV 最大差 `3.94e-07`）：B1.7 错误均值化 CI 为 **`[0.9644, 1.0376]`**；真实种子间 95% t-CI 为 **`[0.1037, 1.8986]`**；双层层级 bootstrap（种子+图像）95% CI 为 **`[0.5357, 1.6236]`** | **统计方法错误**：简单平均逐种子 bootstrap 上下界完全抹除了种子间方差（`SD = 0.723`），造成严重虚窄置信区间 |
| **E7** | `B17/report.md` 声称 `Compute-Matched`（920 步）确保计算与墙钟预算 ≥ `RSL-Unified`（800 步） | CNN：`RSL-Unified` **`36.16s`** vs `Compute-Matched` **`26.95s`**（`Compute-Matched` 墙钟反少 **25.5%**，因 `adaptive_multi_signal_gate` 每样本每步执行 `2,240` 次 `F_φ` 查询 + `probe_local_math` `576` 次查询，使轻量 CNN 单步耗时达 `ContStruct` 的 `1.56×`）；ViT：`RSL-Unified` `145.08s` vs `Compute-Matched` `159.41s`（`1.10×`） | **预算校准偏差**：沿用 ViT 的 `1.15×` 系数套用于 CNN 导致 CNN 组算力严重不匹配 |
| **E8** | `B17/report.md` 将 `RSL-Quotient` 冻结 `z_struct` 的 `0.132–0.167 px` 独立岭探针直接作为"纯前向离 0.30 px 仅差非线性头"的决定性证据 | 该数值（`vis_encoder_probes.csv`）是**使用 10,000 个训练真实半径 + 1,000 个验证真实半径**拟合的**单图 RMSE**，而非无标签原生预测，也非四端关系迁移 RMSE（后者误差通常放大约 `√3` 倍且需考虑跨视觉偏移）；此外 `full_z` 探针在 `fg` 仍达 `2.90–3.88 px`，`position` 上 `z_struct` 探针仍达 `0.981 px` (CNN) / `0.320 px` (ViT) | **指标与监督混淆**：仅证明 `z_struct` 在居中条件下具备强线性可读性，必须经 B1.8 因果干预实验检验无标签原生读出与四端迁移性能 |
| **E9** | `B17/reproduce.py --recompute-all` 宣称"Execute full B1.7 pipeline from scratch" | 所有训练模块均含 `if dest.exists(): return skipped=True`，默认跳过已有权重，并非真正的从零复现；本地 `mtime >= registered_at` 与 SHA-256 仅证文件完整性与保存顺序，不能自动证明无方法选择泄漏 | **复现界定不清**：B1.8 必须区分四层复现并提供真正的 `--fresh` 从零入口 |
| **E10** | `B17/report.md` 第 13 节将椭圆长宽比区间 `(0.70, 1.05]` 与 `[0.40, 0.85]` 直接称为"长宽比"，未持续标明其为对数长宽比 `\|log(r_x/r_y)\|`；且 L3 `ell3_test_unseen_angle` 仅角度 `[60°, 120°)` 严格未见 | 物理长宽比 `max(r_x/r_y, r_y/r_x)`：`ell_train` 为 `[1.00, 1.42]`，`ell2_sc_mid` 为 `[1.49, 2.01]`，`ell2_test_extreme` 确为严格分离的 `[2.01, 2.85]`（但单轴 `r_x, r_y` 仍在 `[5, 22]` 内）；L3 `ell3_test_unseen_angle` 中 `86.2%` 样本的长宽比重叠于 `ell3_sc_pool` `[0.40, 0.75]`，仅旋转角 `[60°, 120°)` 100% 未见 | **参数与外推范围表述不够精确**：已在 `math_corrections.md` 精确界定 |

---

## 二、哪些 B1.7 结论仍然成立？（独立核实后保留的坚实事实）

1. **【实验事实】B1.6 16 项历史复算与 105,219 图像零哈希碰撞**：全部成立；历史 `tanh` 解码器在空缺内造成虚假插值鼓包的发现完全成立。
2. **【实验事实】无标签数学规律自校正 `GN-log-5` 的高精度跨分布反演**：在 `gap_right` (`0.031 px`)、界外外推 (`0.024–0.056 px`)、独立渲染器 (`0.038 px`) 与 L3 未见旋转角 (`0.104 px / 0.07°`) 均真实可靠。
3. **【实验事实】`RSL-Quotient` 在未见乘法前景、对比度与混合视觉条件下相对无归一 `Vis-SC-Learned` 取得 5/5 稳定且显著的大幅下降**（CNN `p < 0.0001`，ViT `p = 0.0009–0.0039`），且 `2D 线性去趋势` 对梯度斜坡不可或缺、尺度输出 `a` 对视觉干扰属性近乎零泄漏（`< 0.025 R²`）。但须诚实归因于编码器前端的仿射商归一化先验。
4. **【实验事实】独立奇/偶留出位移多信号门控以 0.0% FAR 同时拦截 `RandomF` 与低残差错配 `Additive64`**，且在极弱初态 `VeryWeak35` 下暴露出严苛硬门控的冷启动死锁问题。
5. **【实验事实】`FreeRelNet` 崩盘、Level 5 实心矩形证伪边界、以及洁净实心椭圆上解析 `ImageMoments_2nd (0.015 px)` 领先纯前向网络**均完全成立。
6. **【实验事实】`RSL-Unified` 相对 `Base` 在 CNN (`p=0.0006`, 5/5) 与 ViT (`p=0.0145`, 5/5) 均取得显著改善；但在与 `SC-Learned` / `Compute-Matched` 的对比中，B1.7 尚未获得跨架构、跨种子的统计显著优势。**
