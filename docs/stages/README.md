# RSL B1 研究报告与勘误 · Research reports and corrections

[系列总报告 · Synthesis](B1.9b/final.md) · [最终确认实验 · Confirmation study](B1.9b/report.md) · [失败分析 · Failure analysis](B1.9b/results/failure_analysis.md) · [运行实验 · Run the benchmark](../../benchmark/README.md)

**一张图里能读出半径，换个起点还能用同样的变化吗？** 给定圆图 A、B、C，把 A 到 B 的变化施加给 C。例如半径从 6 变到 9，从 12 出发，加上相同增量应到 15，乘上相同比例应到 18。这个区别贯穿全系列。判断模型时要分开看单图读出、跨起点运算和对未见条件的泛化。

**Can a model apply a change in radius at a new starting point?** A change from 6 to 9 gives two predictions when applied to 12. The same increment gives 15. The same ratio gives 18. The studies test whether an image representation supports these operations across starting points and under distribution shifts.

## 怎么读 · Reading guide

1. **先看结论。** [B1.9b 总报告](B1.9b/final.md)按研究问题回顾全系列，末尾有十五问。新双缺口单步加、乘 RMSE 为 0.059 和 0.065 px，上侧外推增至 1.717 和 1.658 px。主候选使用人工规定的结构观测及运算，物理标定使用 256 张支持图的真实半径。
2. **再看三个反例。** [闭环一致性](B1/report.md)允许常量解。[同一网络的两种运算](B1.3/report.md)显示坐标和运算需相互匹配。[移除原头](B1.9b/report.md)后，错误教师组仍能读出几何信息。
3. **引用前读勘误。** 阶段编号下的 H1、H2 等只在该阶段内定义。原文保留历史判断，后续审计说明哪些结论需要收窄。

Start with the [synthesis](B1.9b/final.md) for the conclusions and the [confirmation study](B1.9b/report.md) for paired comparisons. On two held-out radius intervals the candidate reached 0.059 px additive and 0.065 px multiplicative RMSE. Above the training range the errors rose to 1.717 and 1.658 px. Researchers specified the observations and operations. Calibration used true radii from 256 support images. Hypothesis numbers are local to each study. Consult the corrections below before quoting historical claims.

## 十一个阶段 · Eleven studies

| 报告 · Report | 主要发现 · Finding | 设计与证据 · Design and evidence |
| --- | --- | --- |
| [B1](B1/report.md) | 闭环误差为零也可能没有学到变化。<br>Constant predictions can satisfy cycle consistency. | [Protocol](B1/experiment_protocol.json) · [Selection](B1/selection_rules.json) · [Criteria](B1/success_criteria.json) |
| [B1.1](B1.1/report.md) | 等变化分组有帮助，按秩变换依赖采样分布。<br>Equal-change groups help. Rank transforms depend on the sampling distribution. | [Protocol](B1.1/experiment_protocol.json) · [Selection](B1.1/selection_rules.json) · [Criteria](B1.1/success_criteria.json) |
| [B1.2](B1.2/report.md) | 自相关能提供尺度线索，预测曲线准确仍可迁移失败。<br>Predicting autocorrelation well does not guarantee transfer. | [Protocol](B1.2/experiment_protocol.json) · [Selection](B1.2/selection_rules.json) · [Criteria](B1.2/success_criteria.json) |
| [B1.3](B1.3/report.md) | 同一 CNN 在原始坐标和正尺度上相加，误差分别为 1.230、0.181 px。<br>For one CNN design, the coordinate used for addition changed transfer accuracy. | [Protocol](B1.3/experiment_protocol.json) · [Selection](B1.3/selection_rules.json) · [Criteria](B1.3/success_criteria.json) · [Identifiability](B1.3/structural_identifiability.md) |
| [B1.4](B1.4/report.md) | 增加测点改善常规测试，却在严格留出区间退步。<br>Denser measurements helped on standard tests and hurt inside a fully held-out interval. | [Protocol](B1.4/protocol.md) · [Record](B1.4/registered.json) · [Math](B1.4/math.md) |
| [B1.5](B1.5/report.md) | 固定规律模板，换成显式求解，缺口误差大幅下降。<br>Explicit inversion improved gap accuracy with the same learned template. | [Protocol](B1.5/protocol.md) · [Record](B1.5/registered.json) · [Earlier studies](B1.5/results/history_audit.md) · [Follow-up](B1.6/results/b15_audit.md) |
| [B1.6](B1.6/report.md) | 混合求解能修正读数。移除求解器后，严格留出仍有明显误差。<br>Hybrid correction helped. A gap remained after removing the solver. | [Protocol](B1.6/protocol.md) · [Record](B1.6/registered.json) · [Follow-up](B1.7/audit/history_audit.md) · [Editorial note](B1.6/editor_note.md) |
| [B1.7](B1.7/report.md) | 去趋势和对比度规范化缓解光照干扰，存在明确人工先验。<br>Prescribed normalization reduced sensitivity to lighting. | [Protocol](B1.7/protocol.md) · [Record](B1.7/registered.json) · [Math](B1.7/math.md) · [Failures](B1.7/results/failure_analysis.md) · [Corrections](B1.8/audit/B17_errata.md) |
| [B1.8](B1.8/report.md) | 冻结编码器后，读出头选择影响成绩。部分比较混入测试选型和额外标定。<br>Readout choices mattered. Test-set selection and calibration limit several comparisons. | [Protocol](B1.8/protocol.md) · [Record](B1.8/registered.json) · [Math](B1.8/math.md) · [Failures](B1.8/results/failure_analysis.md) · [Corrections](B1.9/audit/B18_errata.md) |
| [B1.9](B1.9/report.md) | 运算与坐标的相容性受标定口径影响。复核将 H2 下调至 PARTIAL。<br>Calibration affected operation comparisons. The audit revised H2 to PARTIAL. | [Protocol](B1.9/protocol.md) · [Record](B1.9/registered.json) · [Math](B1.9/math.md) · [Failures](B1.9/results/failure_analysis.md) · [Corrections](B1.9b/audit/B19_errata.md) |
| [B1.9b](B1.9b/report.md) | H1 FAIL，H2 与 H3 均为 PARTIAL。单步结果有用，正确规律的独立贡献和双向协同仍未证实。<br>One-step transfer worked in controlled settings. The study could not isolate the benefit of a correct teacher or confirm mutual improvement. | [Protocol](B1.9b/protocol.md) · [Record](B1.9b/registered.json) · [Math](B1.9b/math.md) · [Feedback](B1.9b/feedback_protocol.md) · [Two-object task](B1.9b/bridge_protocol.md) |

## 哪些结论需要更正 · Corrections that affect interpretation

- **B1.5–B1.6**　[求解器对照](B1.6/results/b15_audit.md)厘清误差降幅的含义。[B1.7 审计](B1.7/audit/history_audit.md)指出椭圆测试与无标签池范围重叠，且非线性探针会放大部分缺口误差。[整理说明](B1.6/editor_note.md)核对了交叉项和标定口径。The solver comparison, error decomposition, calibration, and ellipse split each need separate interpretation.
- **B1.7**　[历史复核](B1.8/audit/history_audit.md)、[统计勘误](B1.8/audit/B17_errata.md)与[数学修订](B1.8/audit/math_corrections.md)更正种子胜数、区间、计算预算及证明前提。Several win counts, intervals, compute comparisons, and mathematical assumptions changed.
- **B1.8**　[审计](B1.9/audit/B18_audit.md)、[勘误](B1.9/audit/B18_errata.md)与[复现检查](B1.9/audit/reproducibility_audit.md)记录选型、未训练读出和额外 2,048 个标定标签等问题。Some low-label results used 2,048 true radii for calibration. Some readouts were untrained or selected on test results.
- **B1.9**　[最终审计](B1.9b/audit/B19_final_audit.md)对照[历史协议](B1.9b/audit/original_B19_protocol.md)、[判定对照](B1.9b/audit/historical_verdicts.csv)、[主张核查](B1.9b/audit/historical_claims.csv)与[标签台账](B1.9b/audit/label_and_calibration_ledger.csv)。The revised H2 verdict accounts for multiple comparisons, calibration differences, and incomplete checks.
- **B1.9b**　[真值可行性](B1.9b/results/truth_feasibility.csv)显示，双缺口上每种起步方向 2,048 条四步路径中，分别有 280、215 条在真值下会经过非正半径。原判保留。[失败记录](B1.9b/results/failure_analysis.md)列出其他边界。Even exact ground truth breaches the four-step positivity limit. H1 remains FAIL under the original rule. This test alone cannot establish numerical instability.

## 副本与原始路径 · Archive scope

这些文件是中文**阅读副本**。报告正文保留原有数字、历史判定和语气。整理时新增了开头的导航与勘误提示，调整图表和相对链接，移除特定机器的目录信息。协议和登记表记录的是当时的实验，散列值对应原始文件。本地记录无法提供独立时间认证。这次整理没有重新训练模型。

文中 `outputs/rsl_v02/stage_b1*` 对应 B1 至 B1.3，`B14` 至 `B19b` 对应 B1.4 至 B1.9b。原文中的代码路径、命令和归档清单以当时的完整工作目录为准。仓库只选收了部分历史文件。**本仓库不提供模型权重。运行模型需自行训练。** 当前可运行范围和使用方式见[实验入口](../../benchmark/README.md)。

These **Chinese reading copies** preserve historical claims and numerical results. Editorial changes cover navigation, warnings, table formatting, image links, and local path removal. Registration hashes refer to original files. They document local records without independent timestamp certification. Preparing these copies involved no retraining.

Paths and commands in the reports refer to the original workspace. `outputs/rsl_v02/stage_b1*` covers B1 through B1.3, followed by `B14` through `B19b`. This repository includes selected historical material. **Model weights are excluded. Train the model locally before running inference.** Follow the [benchmark instructions](../../benchmark/README.md) for the runnable subset.
