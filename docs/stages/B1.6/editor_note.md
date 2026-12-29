# B1.6 整理勘误 · Editorial note

[报告索引](../README.md) · [B1.6 报告](report.md) · [B1.7 后续审计](../B1.7/audit/history_audit.md)

本页在整理公开阅读副本时新增。以下两项均依据已有文件核对，原文和原数据中的历史记载保留。没有新增训练或更改阶段判定。

## 1. 均方误差交叉项

[B1.6 报告](report.md)第 1.2 节与[对 B1.5 的审计](results/b15_audit.md)把交叉项写成了两倍协方差。设 $x$ 为前向估计减去显式反演估计，$y$ 为显式反演估计减去真值。用同组样本的算术平均记为 $E$，则

$$
E[(x+y)^2] = E[x^2] + E[y^2] + 2E[xy].
$$

在协方差分母取样本数时，$2E[xy] = 2\operatorname{Cov}(x,y) + 2E[x]E[y]$。[历史代码](../../../history/B16/audit.py)使用 `2.0 * np.mean(e_ext * e_law)`，正确计算了交叉项。[表中](results/audit_item1_decomp.csv)的 `single_2cov` 列应读作 $2E[xy]$。

例如，用原归档 `B15/results/ei_coords.npz` 中的 Dense64、CNN、种子 42、缺口测试的 384 条单图记录复算，$2E[xy]$ 约为 −0.013310，中心化后的两倍协方差约为 −0.004815。该例说明记号差异会影响对误差的解释。历史文件中的求解器替换降幅仍按两种预测的迁移均方误差之比计算。

## 2. B1.7 对五步自校正的复算备注

[B1.7 复算表](../B1.7/audit/b16_reproduction.csv)中 `GN-log-5` 一行的 `note` 称纯比例标定误差也约为 0.031 px。该行的两个数值列实际上采用不同读出。

| 历史列名 | 读出方式 | 六模型平均缺口迁移 RMSE |
| --- | --- | ---: |
| `recomputed` | 沿用历史 `grade_any` 探针 | 0.030509 px |
| `linear_ratio_rmse` | 仅用比例系数，无截距 | 0.213142 px |

[复算代码](../../../history/B17/audit/run_audit.py)分别调用 `grade_any` 与 `linear_ratio_transfer_rmse`。原有 0.0305 px 结果只对应第一种读出。其他实验中的带截距仿射标定又是单独一种设定。

## English summary

The historical code correctly computes the MSE cross term $2E[xy]$. The report labels it twice the covariance, which omits the product of the means. The B1.7 verification table also contains a misleading note. Its six-model GN-log-5 RMSE is 0.030509 px with the historical probe and 0.213142 px with scale-only calibration. These clarifications leave the archived results and decisions unchanged.
