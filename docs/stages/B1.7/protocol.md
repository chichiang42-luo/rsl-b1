# RSL v0.2 Stage B1.7 正式预注册实验协议（Pre-Registered Protocol）

- **研究名称**：RSL v0.2 Stage B1.7 — Mathematical Structure Internalization, Generalization and Co-evolution（数学结构内化、未知分布泛化与协同演化）
- **独立产物目录**：`B17/`（严格保持 `B14/`、`B15/`、`B16/`、`outputs/`、`scripts/`、`data/` 只读不修改）
- **硬件与计算环境**：Intel Core i5-11400H（12 逻辑核），25.48 GiB RAM，PyTorch 2.5.1 CPU-only（CUDA 不可用）；零新安装依赖。

---

## 1. 先导实验（Phase 2）机制筛选依据（严格隔离于全部正式测试集）

在封存本协议前，我们仅使用先导种子（`42, 43`）并在与全部正式测试集零重叠的孤立验证集（`B14/pilot_val`、`B17/data/pilot_val_gap`、`B17/data/pilot_val_vis`）上完成了三项先导验证：

1. **Direction A 最小统一结构内化机制选型（`pilot_dir_a.csv`）**：
   - 在孤立未见 `[15, 18]` 区间 `pilot_val_gap` 上，`RSL-Unified-v1`（曲率加权自校正 + 编码器纯线性关系读出 `lin_rel(zb)` + 潜在坐标 `q_0 ± 0.15` 两点局部高斯-牛顿步长/能量探测 `corr_head`，测试时移除所有辅助头）在 ViT 上将纯前向仿射 RMSE 从 `SC-Learned` 的 `2.2650 px` 与 `ContStruct` 的 `1.3133 px` 压降至 **`0.5867 px`**，并将丢弃原头后的冻结编码器独立线性岭探针压降至全场最低的 **`0.3257 px`**（vs `SC-Learned 0.9994`、`ContStruct 1.2516`）；在 CNN 上亦兼顾编码器探针（`0.3086` vs `ContStruct 0.3967`）。
   - **选定正式 `RSL-Unified` = `RSL-Unified-v1`**；同时完整保留 `RSL-Relation` 与 `RSL-Correction` 作为正式实验组参与 5 种子对照与消融。
   - **计算预算精确匹配系数**：先导实测 ViT 400 步 `RSL-Unified-v1` 耗时 `73.4 s` vs `ContStruct` `65.3 s`（比值 `1.125×`）。因此正式实验锁定主方法为 **`800` 步**，`Compute-Matched`（计算匹配直接结构训练）为 **`920` 步（`1.15×`）**，确保其计算与墙钟预算 ≥ `RSL-Unified`。
2. **Direction C 统一视觉不变性最小机制选型（`pilot_dir_c.csv`）**：
   - 仅使用加法背景+位置池 `sc_vis_bp` 训练、在孤立复合干扰（暗前景+渐变+对比度+平移）`pilot_val_vis` 上测试，`Quotient-Detrend`（与标准编码器参数量匹配的仿射商空间-外观纤维分解编码器：CNN `1.13M vs 1.105M`、ViT `834k vs 827k`）在仅 500 步下将纯前向 RMSE 较 `Standard-SC-Marg`（3,500 步）降低 **64%–84%**（CNN `6.76 → 2.45 px`、ViT `7.50 → 1.19 px`），且保留全局外观/位置属性。
   - **选定正式统一视觉机制 = `RSL-Quotient`（`Quotient-Detrend`）**，并在正式评估中严格区分“通用群商归纳偏置”与“无架构改动标准网络纯损失学习”。
3. **Direction D2 独立多信号自适应门控（`pilot_gate.csv`）**：
   - 偶/奇位移分离的留出残差 + 跨位移一致性 + 局部曲率门控（`tau_val=0.0008, max_split_diff=0.05, min_curv=1e-3`）在 `B14/pilot_val` 上实现正确规律 **`100.0%` 接受率**、随机错误规律 **`0.0%` 错误接受率**以及低残差错配规律 `WrongGroup_Additive64` **`0.0%` 错误接受率**（彻底修补 B1.6 固定阈值 `72.0%` 错误放行漏洞）。

---

## 2. 评价规范与防泄漏铁律

1. **双校准主/次指标**：鉴于 Phase 0 审计发现历史 `grade_any` 的 32 维随机 `tanh` 解码器在空缺 `[12, 18]` 内存在插值鼓包（如将 B1.6 ViT seed 42 的真实仿射误差 `0.2190 px` 虚高至 `0.7842 px`），本阶段对所有一维圆任务**同时报告**：
   - **第一物理主指标**：严格仿射校准四端迁移 RMSE（`rmse_lin`，即 `probe(a_tr, r_tr, False)`，零非线性鼓包）与探针无关检索 `mrr`；
   - **历史可比主/次指标**：历史 `grade_any` 非线性探针 RMSE（`rmse_nl`）与单图误差 `single_lin`；
   - **内化鸿沟诊断**：`Internalization Gap = Error_pure_forward − Error_hybrid_correction`（同时报绝对误差、相对差距与混合修正自身误差）。
2. **严格独立编码器审计**：所有正式模型在测试时完全移除修正模块、原预测头 `H`、训练期 `lin_rel` / `corr_head` / `marg` 头，冻结编码器 `E_θ` 提取原始嵌入 `z`，仅在原始基础训练集（与验证集选正则）上独立重训：① **线性岭探针**（`Ridge`，alpha 仅在验证集选）；② **参数受限非线性探针**（`128 → 16 tanh → 1`，L2 正则 `1e-2`，验证集早停）。
3. **停止条件与模型选择**：严格采用预注册固定终态步数（无任何基于测试集的早停、选步或选种子）；所有 5 种子（`42, 43, 44, 45, 46`）全部报告原始值、均值、标准差、配对差值、95% t 置信区间、胜率、失败率与坍缩率，并附图像聚类 bootstrap 95% CI 以处理四端试次对单图的复用相关性。

---

## 3. 正式预注册科学假设（H1–H9）

| 假设 | 主指标 | 次指标 | 成功门槛（PASS） | 失败门槛（FAIL） | 数据范围 | 随机种子 | 统计方法 | 训练预算与停止条件 | 模型选择标准 |
|---|---|---|---|---|---|---|---|---|---|
| **H1：B1.6 复现** | 权重重算 `abs_diff` | 仿射 vs `tanh` 校准一致性 | 全部 16 项历史核心结论 `abs_diff < 0.001 px` 且零哈希碰撞/零坍缩 | 任一核心指标无法复现或存在数据泄漏 | B1.6 全部历史数据与权重 | `42, 43, 44` | 精确复算差值 | 只读复算 | 历史终态权重 |
| **H2：数学结构内化优势** | 严格未见缺口（主缺口 `gap_right` + 镜像 `gap_left`）纯前向 `rmse_lin` | `rmse_nl`, `mrr`, `Internalization Gap` | `RSL-Unified` 相对 `SC-Learned` 与 `Compute-Matched` 均取得 **≥ 20%** 相对 RMSE 改善，且 CNN 与 ViT **分别** ≥ 4/5 种子胜出（零坍缩） | 任一架构改善 < 20% 或未过配对稳定性（单架构通过记 PARTIAL） | 主池 `sc_gap_left → gap_right`；镜像 `sc_gap_right → gap_left` | **5 种子** (`42..46`) | 逐架构配对差值、95% CI、配对 t 检验、图像聚类 CI | 固定 **800 步**（`Compute-Matched` **920 步**），批 32 | 固定终态步数 |
| **H3：编码器真正改善** | 丢弃原头后冻结编码器独立线性岭 + 受限非线性探针在严格未见缺口上的 RMSE | 跨种子方差、基础属性保留 | 相对 `Base` 与 `SC-HeadOnly` 下降 **≥ 20%**（线性与受限非线性均值均改善），且信息保留退化 < 0.05 R² | 改善 < 20% 或仅单一架构改善（记 PARTIAL） | 严格未见 `gap_right`（及镜像 `gap_left`） | **5 种子** (`42..46`) | 逐架构配对差值与 95% CI | 同 H2 | 探针正则仅在 `pilot_val` 选择 |
| **H4：严格未知分布泛化** | 严格未见 `gap_right`、镜像 `gap_left`、上下外推 `gap_extrap_lo/hi`、`indep_render_fresh`、`vis_gap_combo` 纯前向 `rmse_lin` | 连续组合 `L=1..16` | **完全成功（PASS）**：严格未见主/镜像缺口纯前向 `rmse_lin ≤ 0.30 px` 且显著优于 B1.6；**部分支持（PARTIAL）**：相对 B1.6 降 ≥ 20% 但 > `0.30 px` | 未达相对 20% 改善且 > `0.30 px` | 全部 8 类泛化测试集 | **5 种子** (`42..46`) | 逐架构均值、SD、配对 CI | 同 H2 | 固定终态步数 |
| **H5：统一视觉不变性** | 未见加法（`gradient`）与未见乘法（`foreground`, `contrast`）及复杂光照（`vis_nonlin_bg`, `vis_local_illum`）纯前向 `rmse_lin` 与相对 `disk` 漂移 | `mrr`、未见 `gap` 迁移 | 相对 `Base` 与 `Vis-SC-Learned`，在**加法（`bg, grad`）与乘法（`fg, contrast`）**上**同时**下降 ≥ 50% 且核心 4 条件均 ≤ `0.50 px`（零以一换一退化）；分别评价标准网络与 `RSL-Quotient` | 任一变换族未同步改善或出现以一换一退化 | 仅用 `base + sc_vis_bp`（纯加法+位置池）训练，测全部 10 视觉条件 | **5 种子** (`42..46`) | 逐架构配对差值与 95% CI | 标准网络 1,000 步；`RSL-Quotient` 1,200 步（从零，总步数低于 Base+1000） | 固定终态步数 |
| **H6：完整视觉信息保留** | `B14 mixtrain → mixed` 上编码器 `z` 的 `r, x, y, fg, bg, contrast` 探针 R²（同时报线性与 `tanh32`） | `z_struct` 子空间属性泄漏、`z_rank`、坍缩率 | 完整编码器 `z` 在可辨识属性 `r, x, y, fg, bg` 上 `tanh32 R² ≥ 0.85`（同时单报 ≥ 0.90 线），且尺度输出 `a` 对 `bg, x, y, fg` 泄漏 < `0.05 R²` | 任一可辨识属性 < `0.85` 或发生显著属性泄漏 | `B14 mixtrain (2048) → mixed (512)` | **5 种子** (`42..46`) | 逐架构均值与 SD | 同 H5 | 固定终态步数 |
| **H7：双向协同演化** | ① 规律独立反演 EI RMSE（`gap`）与留出位移结构残差；② 纯前向 `gap_left` / `gap_right` RMSE；③ 冻结编码器探针 | 门控 FAR / FRR / 覆盖率、多轮稳定性 | 从非饱和 `Init-VeryWeak`（35 步）出发，`Alt-Gated-Anchored` 在**纯前向、独立编码器探针、独立留出观测残差与规律 EI** 四项均优于 `Indep-ComputeMatched` 且零坍缩，且门控对 `RandomF` 与 `Additive64` FAR ≤ `5%` | 任一方向未超越 `Indep-ComputeMatched` 或门控失守 | `base + sc_gap_left`，3 轮 × 300 步 = 900 步（另测 100 步 `Init-Medium` 3 种子） | **5 种子** (`42..46`) | 逐架构配对差值与 95% CI | 35 步弱初态 + 900 步协同（严格匹配 900 步独立训练） | 固定终态轮次 r3 |
| **H8：多维数学结构迁移** | Level 2 严格极端 OOD `(0.70, 1.05]` 2D RMSE；Level 3 严格未见旋转角 `[60°, 120°)` 2D 轴长与角度误差；Level 4 平移+旋转+光照误差 | 与 `ImageMoments_2nd`、`FreeRelNet`、`DirectStruct`、`SC-Learned` 对比；Level 5 矩形越界残差 | Level 2 与 Level 3 严格未见分布上，学得共享单模板 `RSL-Unified` 优于同预算 `DirectStruct` 与 `FreeRelNet`，并如实给出与 `ImageMoments_2nd` 解析基线及 Level 5 矩形适用域边界的定量差距 | 未优于同预算 `DirectStruct` 或在未见角度失效 | Level 2 (`ell2_test_extreme`)、Level 3 (`ell3_test_unseen_angle`)、Level 4 (`ell4_test_pos_rot`)、Level 5 (`shape5_rect_test`) | Level 2：**5 种子**；Level 3/4/5：3 种子 (`42..44`) | 配对均值、SD、CI | Level 2: 1,000+600 步；Level 3: 1,200+600 步 | 固定终态步数 |
| **H9：自主数学结构选择（探索性）** | 无标签留出验证 MDL 评分所选模型是否匹配真实最小充分几何结构 | 所选结构在下游 OOD 迁移中的排序相关性 | 在圆、轴对齐椭圆、旋转椭圆三域上独立报告命中率与失败案例（探索性，不作为主门槛） | 探索性独立报告 | `fresh`、`ell2_test_mid`、`ell3_test_id`、`shape5_rect_test` | 3 种子 (`42..44`) | 无标签验证 MDL 排名与下游相关性 | 固定 600 步/候选 | 仅用无标签验证集 MDL 选择 |

---

## 4. 阶段总判定与进入 Stage B2 决策规则

- **PASS**：H1、H2、H3、H4（含 ≤ 0.30 px 绝对线）、H5、H6 全部在 CNN 与 ViT 上通过且零坍缩；
- **PARTIAL**：H1 通过，且 H2–H8 中部分核心假设获得强实证支持、但尚有主门槛未完全达标；
- **FAIL**：核心结构内化、统一不变性与协同演化均未提供正向证据；
- **INCONCLUSIVE / NOT TESTED**：若因资源或方差无法得出有效判定则如实标示。
- **正式进入 Stage B2 必要条件**：同一架构在零坍缩前提下**同时**满足 H2（结构内化优势）、H3（编码器真正改善）、H4（严格未见缺口 ≤ 0.30 px）、H5（统一加/乘法视觉不变性）与 H6（完整视觉信息保留）。

---

## 5. 修订记录

（初始预注册封存版本，无任何事后修改。）
