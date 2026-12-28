# 逐图输入

[首页](../README.zh-CN.md)

## 图 1

同分比较与重测预测

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| 1a | 示意图 | [1 - Matched Score Timeline.png](../figures/artwork/1%20-%20Matched%20Score%20Timeline.png) | [Fig1.R](../src/state_profiles/visualization/by_figure/Fig1.R#L1) |
| 1b | 首列文件为面板导出表 · figure_panel = Fig1b · 6 行 · 1, 2, 3 | [Fig1b.csv](../data/panels/Fig1b.csv) · [exposure.csv](../data/panels/data/exposure.csv) | [Fig1.R](../src/state_profiles/visualization/by_figure/Fig1.R#L1) |
| 1c | 首列文件为面板导出表 · figure_panel = Fig1c · 4 行 · Exact match, Linear adjustment | [Fig1c.csv](../data/panels/Fig1c.csv) · [final.csv](../data/panels/data/final.csv) | [Fig1.R](../src/state_profiles/visualization/by_figure/Fig1.R#L1) |
| 1d | 首列文件为面板导出表 · figure_panel = Fig1d · 4 行 · Misses, False alarms | [Fig1d.csv](../data/panels/Fig1d.csv) · [final.csv](../data/panels/data/final.csv) | [Fig1.R](../src/state_profiles/visualization/by_figure/Fig1.R#L1) |
| 1e | 首列文件为面板导出表 · figure_panel = Fig1e · 3 行 · Span, Stability, Difference | [Fig1e.csv](../data/panels/Fig1e.csv) · [final.csv](../data/panels/data/final.csv) | [Fig1.R](../src/state_profiles/visualization/by_figure/Fig1.R#L1) |
| 1f | 首列文件为面板导出表 · figure_panel = Fig1f · 2 行 · Span, Stability | [Fig1f.csv](../data/panels/Fig1f.csv) · [final.csv](../data/panels/data/final.csv) | [Fig1.R](../src/state_profiles/visualization/by_figure/Fig1.R#L1) |
| 1g | 首列文件为面板导出表 · figure_panel = Fig1g · 3 行 · Span, Stability, Both | [Fig1g.csv](../data/panels/Fig1g.csv) · [final.csv](../data/panels/data/final.csv) | [Fig1.R](../src/state_profiles/visualization/by_figure/Fig1.R#L1) |

## 图 2

跨种子与任务的干预解码

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| 2a | 示意图 | [2 - Which Cue Reveals Intervention.png](../figures/artwork/2%20-%20Which%20Cue%20Reveals%20Intervention.png) | [Fig2.R](../src/state_profiles/visualization/by_figure/Fig2.R#L1) |
| 2b | 首列文件为面板导出表 · figure_panel = Fig2b · 6 行 · Fig1a a   Matched intervention pairs | [Fig2b.csv](../data/panels/Fig2b.csv) · [Fig1.csv](../data/panels/data/panels/Fig1.csv) | [Fig2.R](../src/state_profiles/visualization/by_figure/Fig2.R#L1) |
| 2c | 首列文件为面板导出表 · figure_panel = Fig2c · 5 行 · Fig1b b   Information in the fingerprint | [Fig2c.csv](../data/panels/Fig2c.csv) · [Fig1.csv](../data/panels/data/panels/Fig1.csv) | [Fig2.R](../src/state_profiles/visualization/by_figure/Fig2.R#L1) |
| 2d | 首列文件为面板导出表 · figure_panel = Fig2d · 5 行 · Fig2a a   Transfer across training conditions | [Fig2d.csv](../data/panels/Fig2d.csv) · [Fig2.csv](../data/panels/data/panels/Fig2.csv) | [Fig2.R](../src/state_profiles/visualization/by_figure/Fig2.R#L1) |
| 2e | 首列文件为面板导出表 · figure_panel = Fig2e · 12 行 · Fig3a a   n-back performance | [Fig2e.csv](../data/panels/Fig2e.csv) · [Fig3.csv](../data/panels/data/panels/Fig3.csv) | [Fig2.R](../src/state_profiles/visualization/by_figure/Fig2.R#L1) |
| 2f | 首列文件为面板导出表 · figure_panel = Fig2f · 18 行 · Fig4a a   Late performance | [Fig2f.csv](../data/panels/Fig2f.csv) · [Fig4.csv](../data/panels/data/panels/Fig4.csv) | [Fig2.R](../src/state_profiles/visualization/by_figure/Fig2.R#L1) |

## 图 3

噪声损伤与撤除后恢复

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| 3a | 首列文件为面板导出表 · figure_panel = Fig3a · 105 行 · Fig4d d   Recurrent noise stops after step 18 | [Fig3a.csv](../data/panels/Fig3a.csv) · [Fig4.csv](../data/panels/data/panels/Fig4.csv) | [Fig3.R](../src/state_profiles/visualization/by_figure/Fig3.R#L1) |
| 3b | 首列文件为面板导出表 · figure_panel = Fig3b · 12 行 · Fig4c c   Fraction recovered | [Fig3b.csv](../data/panels/Fig3b.csv) · [Fig4.csv](../data/panels/data/panels/Fig4.csv) | [Fig3.R](../src/state_profiles/visualization/by_figure/Fig3.R#L1) |
| 3c | 首列文件为面板导出表 · figure_panel = Fig3c · 18 行 · Fig4b b   Damage and withdrawal | [Fig3c.csv](../data/panels/Fig3c.csv) · [Fig4.csv](../data/panels/data/panels/Fig4.csv) | [Fig3.R](../src/state_profiles/visualization/by_figure/Fig3.R#L1) |
| 3d | 首列文件为面板导出表 · figure_panel = Fig3d · 18 行 · Fig5a a   Damage at equal dose | [Fig3d.csv](../data/panels/Fig3d.csv) · [Fig5.csv](../data/panels/data/panels/Fig5.csv) | [Fig3.R](../src/state_profiles/visualization/by_figure/Fig3.R#L1) |
| 3e | 首列文件为面板导出表 · figure_panel = Fig3e · 18 行 · Fig5b b   Withdrawal at equal dose | [Fig3e.csv](../data/panels/Fig3e.csv) · [Fig5.csv](../data/panels/data/panels/Fig5.csv) | [Fig3.R](../src/state_profiles/visualization/by_figure/Fig3.R#L1) |
| 3f | 首列文件为面板导出表 · figure_panel = Fig3f · 5 行 · Fig5c c   Load contrast in the benefit slope | [Fig3f.csv](../data/panels/Fig3f.csv) · [Fig5.csv](../data/panels/data/panels/Fig5.csv) | [Fig3.R](../src/state_profiles/visualization/by_figure/Fig3.R#L1) |
| 3g | 首列文件为面板导出表 · figure_panel = Fig3g · 15 行 · Fig5d d   Matched pairs per 30 candidates | [Fig3g.csv](../data/panels/Fig3g.csv) · [Fig5.csv](../data/panels/data/panels/Fig5.csv) | [Fig3.R](../src/state_profiles/visualization/by_figure/Fig3.R#L1) |
| 3h | 首列文件为面板导出表 · figure_panel = Fig3h · 2 行 · Matched, Regression | [Fig3h.csv](../data/panels/Fig3h.csv) · [tests.csv](../data/panels/data/tests.csv) · [adjusted.csv](../data/panels/data/adjusted.csv) | [Fig3.R](../src/state_profiles/visualization/by_figure/Fig3.R#L1) |

## 图 4

外部任务的同分比较与预测

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| 4a | 首列文件为面板导出表 · figure_panel = Fig4a · 12 行 · Brightness, Contrast, Dots | [Fig4a.csv](../data/panels/Fig4a.csv) · [task_order.csv](../data/panels/data/task_order.csv) · [external.csv](../data/aggregates/figures/human/external.csv) | [Fig4.R](../src/state_profiles/visualization/by_figure/Fig4.R#L1) |
| 4b | 首列文件为面板导出表 · figure_panel = Fig4b · 12 行 · Brightness, Contrast, Dots | [Fig4b.csv](../data/panels/Fig4b.csv) · [task_order.csv](../data/panels/data/task_order.csv) · [external.csv](../data/aggregates/figures/human/external.csv) | [Fig4.R](../src/state_profiles/visualization/by_figure/Fig4.R#L1) |
| 4c | 首列文件为面板导出表 · figure_panel = Fig4c · 16 行 · Brightness, Contrast, Dots | [Fig4c.csv](../data/panels/Fig4c.csv) · [task_order.csv](../data/panels/data/task_order.csv) · [external.csv](../data/aggregates/figures/human/external.csv) | [Fig4.R](../src/state_profiles/visualization/by_figure/Fig4.R#L1) |
| 4d | 首列文件为面板导出表 · figure_panel = Fig4d · 2 行 · Matched score, Hard minus easy | [Fig4d.csv](../data/panels/Fig4d.csv) · [task_order.csv](../data/panels/data/task_order.csv) · [external.csv](../data/aggregates/figures/human/external.csv) | [Fig4.R](../src/state_profiles/visualization/by_figure/Fig4.R#L1) |
| 4e | 首列文件为面板导出表 · figure_panel = Fig4e · 6 行 · State, Adjusted, Prior profile | [Fig4e.csv](../data/panels/Fig4e.csv) · [cog.csv](../data/aggregates/figures/human/cog.csv) | [Fig4.R](../src/state_profiles/visualization/by_figure/Fig4.R#L1) |

## 图 5

人类与模型行为比较

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| 5a | 示意图 | [3 - Model information pathways.png](../figures/artwork/3%20-%20Model%20information%20pathways.png) | [Fig5.R](../src/state_profiles/visualization/by_figure/Fig5.R#L1) |
| 5b | 首列文件为面板导出表 · figure_panel = Fig5b · 4 行 · history | [Fig5b.csv](../data/panels/Fig5b.csv) · [AI.csv](../data/panels/data/AI.csv) | [Fig5.R](../src/state_profiles/visualization/by_figure/Fig5.R#L1) |
| 5c | 首列文件为面板导出表 · figure_panel = Fig5c · 4 行 · parent | [Fig5c.csv](../data/panels/Fig5c.csv) · [AI.csv](../data/panels/data/AI.csv) | [Fig5.R](../src/state_profiles/visualization/by_figure/Fig5.R#L1) |
| 5d | 首列文件为面板导出表 · figure_panel = Fig5d · 2 行 · Minitaur, Centaur | [Fig5d.csv](../data/panels/Fig5d.csv) · [other.csv](../data/panels/data/other.csv) | [Fig5.R](../src/state_profiles/visualization/by_figure/Fig5.R#L1) |
| 5e | 首列文件为面板导出表 · figure_panel = Fig5e · 2 行 · Difficulty, Stability slope | [Fig5e.csv](../data/panels/Fig5e.csv) · [other.csv](../data/panels/data/other.csv) | [Fig5.R](../src/state_profiles/visualization/by_figure/Fig5.R#L1) |
| 5f | 首列文件为面板导出表 · figure_panel = Fig5f · 2 行 · Minitaur, Centaur | [Fig5f.csv](../data/panels/Fig5f.csv) · [other.csv](../data/panels/data/other.csv) | [Fig5.R](../src/state_profiles/visualization/by_figure/Fig5.R#L1) |

## 图 S1

训练动态与最终损失

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| S1a | 首列文件为面板导出表 · figure_panel = FigS1a · 16 行 · ED1a a   1-back | [FigS1a.csv](../data/panels/FigS1a.csv) · [ED1.csv](../data/panels/data/panels/ED1.csv) | [FigS1.R](../src/state_profiles/visualization/by_figure/FigS1.R#L1) |
| S1b | 首列文件为面板导出表 · figure_panel = FigS1b · 16 行 · ED1b b   2-back | [FigS1b.csv](../data/panels/FigS1b.csv) · [ED1.csv](../data/panels/data/panels/ED1.csv) | [FigS1.R](../src/state_profiles/visualization/by_figure/FigS1.R#L1) |
| S1c | 首列文件为面板导出表 · figure_panel = FigS1c · 16 行 · ED1c c   3-back | [FigS1c.csv](../data/panels/FigS1c.csv) · [ED1.csv](../data/panels/data/panels/ED1.csv) | [FigS1.R](../src/state_profiles/visualization/by_figure/FigS1.R#L1) |
| S1d | 首列文件为面板导出表 · figure_panel = FigS1d · 18 行 · ED1d d   Model size at fixed input dimension | [FigS1d.csv](../data/panels/FigS1d.csv) · [ED1.csv](../data/panels/data/panels/ED1.csv) | [FigS1.R](../src/state_profiles/visualization/by_figure/FigS1.R#L1) |
| S1e | 首列文件为面板导出表 · figure_panel = FigS1e · 40 行 · ED2c c   Two H256 training trajectories | [FigS1e.csv](../data/panels/FigS1e.csv) · [ED2.csv](../data/panels/data/panels/ED2.csv) | [FigS1.R](../src/state_profiles/visualization/by_figure/FigS1.R#L1) |
| S1f | 首列文件为面板导出表 · figure_panel = FigS1f · 30 行 · ED2a a   H128 by training seed | [FigS1f.csv](../data/panels/FigS1f.csv) · [ED2.csv](../data/panels/data/panels/ED2.csv) | [FigS1.R](../src/state_profiles/visualization/by_figure/FigS1.R#L1) |
| S1g | 首列文件为面板导出表 · figure_panel = FigS1g · 30 行 · ED2b b   H256 by training seed | [FigS1g.csv](../data/panels/FigS1g.csv) · [ED2.csv](../data/panels/data/panels/ED2.csv) | [FigS1.R](../src/state_profiles/visualization/by_figure/FigS1.R#L1) |

## 图 S2

噪声强度与网络宽度估计

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| S2a | 首列文件为面板导出表 · figure_panel = FigS2a · 6 行 · Fig1c c   Ranking state intensity | [FigS2a.csv](../data/panels/FigS2a.csv) · [Fig1.csv](../data/panels/data/panels/Fig1.csv) | [FigS2.R](../src/state_profiles/visualization/by_figure/FigS2.R#L1) |
| S2b | 首列文件为面板导出表 · figure_panel = FigS2b · 6 行 · Fig1d d   Ranking capacity | [FigS2b.csv](../data/panels/FigS2b.csv) · [Fig1.csv](../data/panels/data/panels/Fig1.csv) | [FigS2.R](../src/state_profiles/visualization/by_figure/FigS2.R#L1) |
| S2c | 首列文件为面板导出表 · figure_panel = FigS2c · 15 行 · Fig2a a   Transfer across training conditions | [FigS2c.csv](../data/panels/FigS2c.csv) · [Fig2.csv](../data/panels/data/panels/Fig2.csv) | [FigS2.R](../src/state_profiles/visualization/by_figure/FigS2.R#L1) |
| S2d | 首列文件为面板导出表 · figure_panel = FigS2d · 12 行 · Fig2b b   Dependence on feature choice | [FigS2d.csv](../data/panels/FigS2d.csv) · [Fig2.csv](../data/panels/data/panels/Fig2.csv) | [FigS2.R](../src/state_profiles/visualization/by_figure/FigS2.R#L1) |
| S2e | 首列文件为面板导出表 · figure_panel = FigS2e · 6 行 · Fig2c c   Noise estimation | [FigS2e.csv](../data/panels/FigS2e.csv) · [Fig2.csv](../data/panels/data/panels/Fig2.csv) | [FigS2.R](../src/state_profiles/visualization/by_figure/FigS2.R#L1) |
| S2f | 首列文件为面板导出表 · figure_panel = FigS2f · 6 行 · Fig2d d   Width estimation | [FigS2f.csv](../data/panels/FigS2f.csv) · [Fig2.csv](../data/panels/data/panels/Fig2.csv) | [FigS2.R](../src/state_profiles/visualization/by_figure/FigS2.R#L1) |

## 图 S3

收益随负荷的变化

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| S3a | 首列文件为面板导出表 · figure_panel = FigS3a · 12 行 · ED3a a   n-back withdrawal | [FigS3a.csv](../data/panels/FigS3a.csv) · [ED3.csv](../data/panels/data/panels/ED3.csv) | [FigS3.R](../src/state_profiles/visualization/by_figure/FigS3.R#L1) |
| S3b | 首列文件为面板导出表 · figure_panel = FigS3b · 12 行 · ED3b b   Go/no-go withdrawal | [FigS3b.csv](../data/panels/FigS3b.csv) · [ED3.csv](../data/panels/data/panels/ED3.csv) | [FigS3.R](../src/state_profiles/visualization/by_figure/FigS3.R#L1) |
| S3c | 首列文件为面板导出表 · figure_panel = FigS3c · 12 行 · ED3c c   XOR withdrawal | [FigS3c.csv](../data/panels/FigS3c.csv) · [ED3.csv](../data/panels/data/panels/ED3.csv) | [FigS3.R](../src/state_profiles/visualization/by_figure/FigS3.R#L1) |
| S3d | 首列文件为面板导出表 · figure_panel = FigS3d · 12 行 · ED3d d   Training design and withdrawal | [FigS3d.csv](../data/panels/FigS3d.csv) · [ED3.csv](../data/panels/data/panels/ED3.csv) | [FigS3.R](../src/state_profiles/visualization/by_figure/FigS3.R#L1) |
| S3e | 首列文件为面板导出表 · figure_panel = FigS3e · 12 行 · 8, 16, 32 | [FigS3e.csv](../data/panels/FigS3e.csv) · [recovery.csv](../data/panels/data/recovery.csv) | [FigS3.R](../src/state_profiles/visualization/by_figure/FigS3.R#L1) |
| S3f | 首列文件为面板导出表 · figure_panel = FigS3f · 3 行 · Clean loss, Damage, Benefit | [FigS3f.csv](../data/panels/FigS3f.csv) · [tests.csv](../data/panels/data/tests.csv) | [FigS3.R](../src/state_profiles/visualization/by_figure/FigS3.R#L1) |
| S3g | 首列文件为面板导出表 · figure_panel = FigS3g · 3 行 · Clean loss, Damage, Benefit | [FigS3g.csv](../data/panels/FigS3g.csv) · [tests.csv](../data/panels/data/tests.csv) | [FigS3.R](../src/state_profiles/visualization/by_figure/FigS3.R#L1) |

## 图 S4

生理关联与负荷敏感性

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| S4a | 首列文件为面板导出表 · figure_panel = FigS4a · 2 行 · Fig6a a   Human load contrasts | [FigS4a.csv](../data/panels/FigS4a.csv) · [Fig6.csv](../data/panels/data/panels/Fig6.csv) | [FigS4.R](../src/state_profiles/visualization/by_figure/FigS4.R#L1) |
| S4b | 首列文件为面板导出表 · figure_panel = FigS4b · 2 行 · Fig6b b   Sleep restriction | [FigS4b.csv](../data/panels/FigS4b.csv) · [Fig6.csv](../data/panels/data/panels/Fig6.csv) | [FigS4.R](../src/state_profiles/visualization/by_figure/FigS4.R#L1) |
| S4c | 首列文件为面板导出表 · figure_panel = FigS4c · 2 行 · ED4b b   Load by capacity in Berlin | [FigS4c.csv](../data/panels/FigS4c.csv) · [ED4.csv](../data/panels/data/panels/ED4.csv) | [FigS4.R](../src/state_profiles/visualization/by_figure/FigS4.R#L1) |
| S4d | 首列文件为面板导出表 · figure_panel = FigS4d · 6 行 · ED4a a   Association with capacity | [FigS4d.csv](../data/panels/FigS4d.csv) · [ED4.csv](../data/panels/data/panels/ED4.csv) | [FigS4.R](../src/state_profiles/visualization/by_figure/FigS4.R#L1) |
| S4e | 首列文件为面板导出表 · figure_panel = FigS4e · 10 行 · ED4c c   Split agreement | [FigS4e.csv](../data/panels/FigS4e.csv) · [ED4.csv](../data/panels/data/panels/ED4.csv) | [FigS4.R](../src/state_profiles/visualization/by_figure/FigS4.R#L1) |
| S4f | 首列文件为面板导出表 · figure_panel = FigS4f · 74 行 | [FigS4f.csv](../data/panels/FigS4f.csv) · [physiology.csv](../data/aggregates/figures/human/physiology.csv) | [FigS4.R](../src/state_profiles/visualization/by_figure/FigS4.R#L1) |
| S4g | 首列文件为面板导出表 · figure_panel = FigS4g · 7 行 · Fig6d d   Load cost across systems | [FigS4g.csv](../data/panels/FigS4g.csv) · [Fig6.csv](../data/panels/data/panels/Fig6.csv) | [FigS4.R](../src/state_profiles/visualization/by_figure/FigS4.R#L1) |

## 图 S5

干扰与序列调整

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| S5a | 首列文件为面板导出表 · figure_panel = FigS5a · 10 行 · 1, 2, 3 | [FigS5a.csv](../data/panels/FigS5a.csv) · [bands.csv](../data/panels/data/bands.csv) | [FigS5.R](../src/state_profiles/visualization/by_figure/FigS5.R#L1) |
| S5b | 首列文件为面板导出表 · figure_panel = FigS5b · 10 行 · 1, 2, 3 | [FigS5b.csv](../data/panels/FigS5b.csv) · [bands.csv](../data/panels/data/bands.csv) | [FigS5.R](../src/state_profiles/visualization/by_figure/FigS5.R#L1) |
| S5c | 首列文件为面板导出表 · figure_panel = FigS5c · 3 行 · Initial 2-back, 2-back − 1-back, 3-back − 1-back | [FigS5c.csv](../data/panels/FigS5c.csv) · [final.csv](../data/panels/data/final.csv) | [FigS5.R](../src/state_profiles/visualization/by_figure/FigS5.R#L1) |
| S5d | 首列文件为面板导出表 · figure_panel = FigS5d · 3 行 · Span, Stability, Both | [FigS5d.csv](../data/panels/FigS5d.csv) · [final.csv](../data/panels/data/final.csv) | [FigS5.R](../src/state_profiles/visualization/by_figure/FigS5.R#L1) |
| S5e | 首列文件为面板导出表 · figure_panel = FigS5e · 4 行 · Immediate, Sequence, No repeats | [FigS5e.csv](../data/panels/FigS5e.csv) · [final.csv](../data/panels/data/final.csv) | [FigS5.R](../src/state_profiles/visualization/by_figure/FigS5.R#L1) |
| S5f | 首列文件为面板导出表 · figure_panel = FigS5f · 4 行 · Immediate, Sequence, No repeats | [FigS5f.csv](../data/panels/FigS5f.csv) · [final.csv](../data/panels/data/final.csv) | [FigS5.R](../src/state_profiles/visualization/by_figure/FigS5.R#L1) |

## 图 S6

选择与正确率预测

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| S6a | 首列文件为面板导出表 · figure_panel = FigS6a · 3 行 · Immediate, Sequence, Adjusted | [FigS6a.csv](../data/panels/FigS6a.csv) · [external.csv](../data/aggregates/figures/human/external.csv) | [FigS6.R](../src/state_profiles/visualization/by_figure/FigS6.R#L1) |
| S6b | 首列文件为面板导出表 · figure_panel = FigS6b · 3 行 · Immediate, Sequence, Adjusted | [FigS6b.csv](../data/panels/FigS6b.csv) · [external.csv](../data/aggregates/figures/human/external.csv) | [FigS6.R](../src/state_profiles/visualization/by_figure/FigS6.R#L1) |
| S6c | 首列文件为面板导出表 · figure_panel = FigS6c · 5 行 · Stability, Demand, Sequence | [FigS6c.csv](../data/panels/FigS6c.csv) · [families.csv](../data/panels/data/families.csv) | [FigS6.R](../src/state_profiles/visualization/by_figure/FigS6.R#L1) |
| S6d | 首列文件为面板导出表 · figure_panel = FigS6d · 5 行 · Stability, Demand, Sequence | [FigS6d.csv](../data/panels/FigS6d.csv) · [families.csv](../data/panels/data/families.csv) | [FigS6.R](../src/state_profiles/visualization/by_figure/FigS6.R#L1) |
| S6e | 首列文件为面板导出表 · figure_panel = FigS6e · 4 行 · Choice, 8B, Choice, 70B, Accuracy, 8B | [FigS6e.csv](../data/panels/FigS6e.csv) · [AI.csv](../data/panels/data/AI.csv) | [FigS6.R](../src/state_profiles/visualization/by_figure/FigS6.R#L1) |
| S6f | 首列文件为面板导出表 · figure_panel = FigS6f · 4 行 · Choice, 8B, Choice, 70B, Accuracy, 8B | [FigS6f.csv](../data/panels/FigS6f.csv) · [AI.csv](../data/panels/data/AI.csv) | [FigS6.R](../src/state_profiles/visualization/by_figure/FigS6.R#L1) |
