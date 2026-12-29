# RSL v0.2 Stage B1.8 正式勘误表（B18 Errata）

基于 `B19/audit/run_b18_audit.py` 对 B1.8 源代码、原始 CSV 与报告的全面独立审计，共确认以下 **11 项正式勘误**，全部纳入 B1.9 实验协议与自动化审计纠偏：

| 编号 | 所在位置 | B1.8 原有错误或缺陷 | 独立重算事实与证据 | B1.9 纠偏措施 |
|---|---|---|---|---|
| **E1** | `B18/analysis.py:153`, `B18/report.py:115` | 在正式测试集 `gap_right`/`mixed` 上使用 `min()`/`idxmin()` 选出最优头并宣称 H2 预注册 PASS（CNN 选 `base_only`/`H3`，ViT 选 `base_pool`）。 | 若锁定单一预注册配置 `H1(base_pool)`，CNN 为 `0.4954 px`（超 `0.30 px`）；若锁定 `H1(base_only)`，CNN `0.2551`、ViT `0.3413 px`。 | 严禁使用正式测试集选择方法；所有确认选型必须在独立开发验证集封存，测试最优仅作事后描述标注。 |
| **E2** | `B18/report.py:242`, `hypotheses_summary.csv` | ViT 冻结编码器换头 `H1(pseudo_base_pool)` vs `H0` 报告 `p=0.05212`，但易被误读为达到传统显著性。 | 独立重算：paired-t `p = 0.05212`，Wilcoxon `p = 0.0625`，因 `H0` 跨种子方差高达 `1.198 px`，未达 `p < 0.05`。 | 严格区分均值改善、跨种子胜出比与 `p < 0.05` 显著性，不得越线宣称显著。 |
| **E3** | `B18/exp_head_causal.py` | 冻结编码器因果换头缺少“同伪目标、同数据、同预算重新训练的非线性头 `H5_RetrainedTanh`”对照，仅对比历史旧检查点 `H0`。 | 架构效应与历史训练信号/优化预算效应混杂。 | B1.9 Direction B2 增设公平重训 `H5_RetrainedTanh` 对照。 |
| **E4** | `B18/exp_native_and_minimal.py:250` | `Quot_AutoEnc_InfoOnly` 仅优化 `aux_marg_std`，从未训练 `mod.readout`（保持初始化常数 `12.0`），导致 CNN 与 ViT 纯前向误差均为完全相同的 `2.3586 px`（`std=0.0000`，`collapse=True`）。 | 查看 `encoder_probe.csv` 有效探针：CNN `AutoEnc` 探针为 `0.4337 px` vs `L1` `0.1149 px`；ViT 为 `0.2247` vs `0.2060 px`。 | B1.9 严禁评估未拟合读出头；所有编码器对照同时配公平读出头与独立线性探针。 |
| **E5** | `B18/exp_supervision.py:303` | `1% (100)` 与 `5% (500)` 标签监督/混合模型仍调用 `evaluate_predictions_3tier(a_tr, tr_r[:2048], ...)`，物理校准隐含使用了 **2,048 个** 真实标签（超出训练标签预算 `4×–20×`）。 | 未额外校准的 `raw_uncal_transfer_rmse` 才是真正不超预算的物理误差；校准标签未计入监督预算。 | B1.9 所有使用真实标签的校准严格记录 `cat_C_calib_gt_labels`，低预算模型仅允许使用自身已分配标签校准或报告无校准误差。 |
| **E6** | `B18/report.py:105-109` | 统计总坍缩次数时对评估行（多测试集）直接求和，将单次训练坍缩重复计数 `7–12` 次！ | 真实独立训练模型坍缩数远少于评估行坍缩数（`ood`: `13` 次独立训练模型坍缩 vs `103` 条评估行，详见 `reproducibility_audit.md`）。 | B1.9 严格区分“独立训练运行数/坍缩数”与“评估记录数”。 |
| **E7** | `B18/report.py:242-590` | 宣称“零硬编码”，但静态审计检出 **`63` 行** 正文含硬编码数字，且第 419 行硬编码结论称“D5 证实编码器改善有助于规律学习”（但 CNN D5 实为 `0.0432 > 0.0389`, `1/5` 负向！）。 | `B18/report.py` 的一致性断言未覆盖正文数字与假设结论。 | B1.9 报告 100% 由原始 CSV/JSON 动态拼装，并对全部关键指标增加自动数值一致性校验。 |
| **E8** | `B18/report.py:66-75` | `_fmt_ps()` 仅输出单方法均值 95% t-CI 与层级 Boot CI，未报告配对效应 95% CI（`paired_ci95`），易导致单方法 CI 与配对效应 CI 混淆。 | `paired_stats.csv` 已有 `paired_ci95_lo/hi` 但未在正文呈现。 | B1.9 全部配对检验并列输出“单方法均值 95% CI”与“配对差值效应 95% CI”。 |
| **E9** | `B18/exp_multidim.py:142-155` | `NativeRectSeparableModel` 将 `h` 权重与偏置全部零初始化并计算 `atan2(raw[:,3], raw[:,2] + 1e-6)`，导致步 1 处梯度奇异值达 $10^6$，引发 CNN L5 种子 `103` 发散至 `640.21 px` 及 Direction E 中矩形候选逊于 SPD。 | B1.8 报告归咎于 `atan2` 角度缠绕，未定位 $0/10^-6$ 初始化奇异点。 | B1.9 改用无奇异归一化单位向量/对称矩阵指数/非零偏置初始化并系统对比参数化。 |
| **E10** | `B18/exp_coevolution.py:251` | 将 `Indep-ComputeMatched` 描述为“独立训练”，但代码实际执行的是在 `base + pool` 上对 `E + F` 做 `495/370` 步联合 `DirectStruct` 训练。 | 对照组并非无编码器独立规律训练，造成 B 类判定口径混淆。 | B1.9 Direction F 严格区分“无编码器独立规律反演/优化”与“计算匹配联合基线”。 |
| **E11** | `B18/reproduce.py:153-160` | `--rescore` 调用 `exp_head_causal`（无 `--eval-only`，直接读取 `hc_seed_cache` 未重评权重）且遗漏 `exp_selection`；`--verify` 不检验报告数值一致性。 | 静态代码核实 `rescore_all()` 并未真正从 `.pt` 权重重算 `head_causal.csv`。 | B1.9 `reproduce.py` 实现真正严格解耦的 `--verify` / `--rescore` / `--fresh-run`。 |
