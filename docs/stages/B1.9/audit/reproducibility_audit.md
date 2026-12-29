# RSL v0.2 Stage B1.8 复现性、完整性与独立运行数审计

## 1. B1.8 文件完整性与预注册封存核查【实验事实】
- **`B18/registered.json` 封存校验**：`protocol.md` SHA-256 匹配 = `True`，`math.md` SHA-256 匹配 = `True`，封存时正式权重数 = `0`。
- **正式权重时间戳校验**：共检查 `1140` 个 `B18/weights/*.pt` 文件，早于封存时间戳的权重数 = **`0`**（100% 严格晚于封存）。
- **`B18/manifest.json` SHA-256 校验**：共核验 `1263` 个文件，哈希不匹配数 = **`0`**（100% 完整无篡改）。

## 2. `B18/reproduce.py` 三种模式的真实行为审计【实验事实】

| 模式 | B1.8 声明行为 | 代码实测真实行为 | 缺陷评级 |
|---|---|---|---|
| `--verify` | 校验交付物、封存时间戳、manifest 哈希与 B14–B17 只读边界 | 完整执行上述 4 项检查，但未校验 `report.md` 正文数字与原始 CSV 的数值一致性。 | 轻微 |
| `--rescore` | 不重新训练，直接从已保存权重重新评估 | (1) 调用 `B18.exp_head_causal` **未传 `--eval-only`**（且脚本无此参数），实际直接读 `B18/logs/hc_seed_cache/*.json` 缓存而非从 `hc_*.pt` 重评；(2) `exp_native_and_minimal`/`exp_supervision`/`exp_coevolution` 传入 `--eval-only --fresh` 确实重建评估缓存并从权重重评；(3) `exp_multidim --eval-only` 正确从权重重评；(4) **遗漏 `B18.exp_selection`**（因未保存候选权重）。 | 中等（需在 B1.9 修复） |
| `--fresh-run` | 全部实验传 `--fresh` 从零重训 | 对 `data_b18`、`exp_head_causal`、`exp_native_and_minimal`、`exp_supervision`、`exp_coevolution`、`exp_multidim`、`exp_selection` 均显式传入 `--fresh`，可真正从零重训（但耗时长且未提供快速 smoke 验证入口）。 | 合格 |

## 3. 独立训练运行数 vs 评估记录数 vs 真实坍缩次数审计【实验事实】

B1.8 `report.py` 将所有 CSV 中的 `collapse` 布尔列直接求和，把**同一个坍缩模型在 7–12 个测试集上的评估记录重复计为多次坍缩**！下表给出严格去重后的真实统计：

| 实验套件（CSV） | 评估记录行数 | 独立模型数（去重） | 评估行坍缩数（B1.8 重复口径） | 独立模型坍缩数（真实去重口径） | 坍缩来源说明 |
|---|---:|---:|---:|---:|---|
| `head_causal.csv` | 4360 | 520（其中新拟合头 390） | 0 | 0 | 无训练头坍缩；需核查常数/退化投影 |
| `ood_generalization.csv`（含 `native_structure` + `minimal_mechanism`） | 2418 | 300（唯一规范权重） | 103 | 13 | 含 `Quot_AutoEnc_InfoOnly`（CNN 5 + ViT 5 = 10 个未训练读出头的 Bug 假坍缩！）以及真实训练坍缩（CNN `H5_NativeLogCoord` `s102` 等） |
| `label_efficiency.csv` | 2520 | 280（新增 230 + 复用 50） | 36 | 4（新增 3） | 复用自 `native_structure` 的 CNN `RSL-Minimal` `s102` 坍缩被再次计入 9 行！ |
| `co_evolution.csv` | 246 | 246 | 20 | 20 | 0 坍缩 |
| `multidimensional.csv`（神经网络） | 88 | 70（唯一权重） | N/A | 1 发散（CNN L5 `RectSep` `s103` = `640.2 px`） | 未纳入 B1.8 坍缩列统计 |
| `structure_selection.csv` | 140 | 140 | N/A | 0 | 4 域 × 5 种子 × 7 候选 |

### `ood_generalization.csv` 独立训练坍缩明细（严格区分 Bug 假坍缩 vs 真实训练坍缩）
| arch | head | mech | pool_mode | unique_runs |
| --- | --- | --- | --- | --- |
| cnn | H1_RawAffine | AutoEnc_InfoOnly | primary_left | 5 |
| cnn | H5_NativeLogCoord | L1_DirectStruct | primary_left | 2 |
| cnn | H5_NativeLogCoord | L1_DirectStruct | vis_bp | 1 |
| vit | H1_RawAffine | AutoEnc_InfoOnly | primary_left | 5 |

**审计结论**：剔除 `Quot_AutoEnc_InfoOnly` 因代码 Bug 未训练读出头造成的 10 个假坍缩后，B1.8 全部原生训练模型中的真实训练坍缩仅为 **`3` 个独立模型**（核心即 CNN `H5_NativeLogCoord` `s102` 零额外头坍缩），而 B1.8 报告中将评估行直接求和报告了 `159` 次坍缩，严重失真！
