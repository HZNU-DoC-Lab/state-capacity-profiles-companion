# Figures and analyses

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](methods.md) · **Figures and analyses** · [Reproduction guide](reproduction.md) · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

[Re-estimation and data requirements](analysis.md)

## Manuscript figures

[Five main and six supplementary figures](paper_figures/README.md) · [R code](../src/state_profiles/visualization/by_figure) · [Panel index](../data/panels/Panel_index.csv) · [Panel tables](../data/panels)

## Python examples

The five images below redraw selected comparisons from the manuscript. Each image uses the same figure number as the corresponding analysis. The layouts were designed for this repository. To redraw one image, replace N in `python -B plot.py --figure N --output outputs` with the number below.

| Figure | Tables | What to check |
| --- | --- | --- |
| [1 · Memory](../figures/analysis/Fig1.png) | [Primary estimates](../data/aggregates/figures/human/primary.csv) · [Prediction](../data/aggregates/figures/human/prediction.csv) | Left, E3 accuracy slope at the same starting score. Right, the increase in retest RMSE after adding both measures, shown as a reduction with the opposite sign in [Figure 1g](../data/panels/Fig1g.csv). |
| [2 · Decoding](../figures/analysis/Fig2.png) | [Decoding](../data/aggregates/figures/networks/decoding.csv) | Compare seed and task holdouts separately within each task. The vertical line marks 50% balanced accuracy. Intervals are across seeds. |
| [3 · Noise withdrawal](../figures/analysis/Fig3.png) | [Replay](../data/aggregates/figures/networks/replay.csv) · [Matching](../data/aggregates/figures/networks/matches.csv) · [Contrasts](../data/aggregates/figures/networks/contrasts.csv) | Compare loss differences across widths. The adjacent-width screen and the conditional contrast describe the much smaller matched subset. |
| [4 · Additional human experiments](../figures/analysis/Fig4.png) | [External tests](../data/aggregates/figures/human/external.csv) · [COG-BCI](../data/aggregates/figures/human/cog.csv) | The plot shows V1 and V5. Filled points use the correction over all 44 slots. The COG-BCI table describes separate forecasts across visits. |
| [5 · Human and model behaviour](../figures/analysis/Fig5.png) | [Forecast contrasts](../data/aggregates/figures/models/forecast.csv) · [Difficulty](../data/aggregates/figures/models/difficulty.csv) | The plot counts corrected differences between history and augmented forecasts. The second table describes difficulty responses in autonomous replay and in humans. |

[Physiological associations](../data/aggregates/figures/human/physiology.csv) accompany the human analyses. Running [verify.py](../scripts/verify.py) also checks the 74-test false discovery rate adjustment. Intervals in the plots are marginal 95% intervals. Their endpoints do not encode multiplicity decisions.

## 单位与方向

下文所述为 Python 选例。图 1 左侧表示数字广度每增加一个标准差，高负荷正确率相差多少个百分点。右侧表示加入两项测量后重测误差的变化，正值表示误差增大。图 4 右侧表示误差降幅，正值表示预测改善。图 5 按实验计数，分母是该预测目标可估计的实验数。论文图 1g 用误差降幅表示同一次比较，负值表示预测变差。
