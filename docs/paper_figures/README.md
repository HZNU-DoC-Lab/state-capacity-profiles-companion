[Original command paths / 原始命令路径](../runtime.md)

# Manuscript figures

[English](../../README.md) · [中文](../../README.zh-CN.md) · [Panel index](../../data/panels/Panel_index.csv) · [Panel tables](../../data/panels) · [Methods](../methods.md) · [Data sources](../data-availability.md)

The R scripts draw five main figures and six supplementary figures from aggregate estimates. The [panel index](../../data/panels/Panel_index.csv) links 68 numerical panels to their tables and three diagrams to their bitmap artwork. The [Python examples](../../scripts/plot.py) show selected comparisons in a separate layout.

## Draw the figures

Use the whole repository so that R can read the [shared human results](../../data/aggregates/figures/human). From the repository root, run

```bash
cd paper_figures
Rscript --vanilla -e 'install.packages("png", repos="https://cloud.r-project.org")'
Rscript --vanilla render.R
```

The first R command installs the only add-on package. Skip it if png is already available. Use an R build with Cairo support. The original layout uses Arial, with Liberation Sans as the Linux substitute. The reference PDFs were built with R 4.1.2, grid, png 0.1-7 and Liberation Sans. Different font and graphics libraries can change text spacing and raster output.

To draw individual figures, pass their identifiers to [render.R](../../src/state_profiles/visualization/render.R).

```bash
Rscript --vanilla render.R Fig4 FigS4 FigS6
```

The script writes PDFs, panel tables and a record of the R session under `outputs/`. It compares every regenerated numerical panel with the distributed CSV and stops on a mismatch. The original tables remain available for comparison. To export a 600 dpi PNG with Poppler, run `pdftoppm -png -r 600 -singlefile outputs/Figures/Fig4.pdf outputs/Figures/Fig4`.

## Figure guide

| Figure | Image | R script | Focus |
| --- | --- | --- | --- |
| [Figure 1](../../figures/main/Fig1.pdf) | [PNG](../../figures/main/Fig1.png) | [Fig1.R](../../src/state_profiles/visualization/by_figure/Fig1.R) | Auxiliary measures stratify matched performers without improving retest forecasts |
| [Figure 2](../../figures/main/Fig2.pdf) | [PNG](../../figures/main/Fig2.png) | [Fig2.R](../../src/state_profiles/visualization/by_figure/Fig2.R) | Intervention decoders use network size as a shortcut at matched accuracy |
| [Figure 3](../../figures/main/Fig3.pdf) | [PNG](../../figures/main/Fig3.png) | [Fig3.R](../../src/state_profiles/visualization/by_figure/Fig3.R) | The largest withdrawal gains coincide with the greatest damage |
| [Figure 4](../../figures/main/Fig4.pdf) | [PNG](../../figures/main/Fig4.png) | [Fig4.R](../../src/state_profiles/visualization/by_figure/Fig4.R) | Matched-score stratification varies by task without reliable forecast gains |
| [Figure 5](../../figures/main/Fig5.pdf) | [PNG](../../figures/main/Fig5.png) | [Fig5.R](../../src/state_profiles/visualization/by_figure/Fig5.R) | Behavioural foundation models improve next-choice prediction without reliable later-accuracy gains |
| [Supplementary Figure 1](../../figures/supplementary/FigS1.pdf) | [PNG](../../figures/supplementary/FigS1.png) | [FigS1.R](../../src/state_profiles/visualization/by_figure/FigS1.R) | Learning depends on width, load and training stability |
| [Supplementary Figure 2](../../figures/supplementary/FigS2.pdf) | [PNG](../../figures/supplementary/FigS2.png) | [FigS2.R](../../src/state_profiles/visualization/by_figure/FigS2.R) | Classifying an intervention and estimating its intensity are distinct tests |
| [Supplementary Figure 3](../../figures/supplementary/FigS3.pdf) | [PNG](../../figures/supplementary/FigS3.png) | [FigS3.R](../../src/state_profiles/visualization/by_figure/FigS3.R) | Perturbation site, training design and dose change the benefit of withdrawal |
| [Supplementary Figure 4](../../figures/supplementary/FigS4.pdf) | [PNG](../../figures/supplementary/FigS4.png) | [FigS4.R](../../src/state_profiles/visualization/by_figure/FigS4.R) | Human load effects and the dependence of profile estimates on measurement |
| [Supplementary Figure 5](../../figures/supplementary/FigS5.pdf) | [PNG](../../figures/supplementary/FigS5.png) | [FigS5.R](../../src/state_profiles/visualization/by_figure/FigS5.R) | Retest stability and sequential interference depend on the comparison |
| [Supplementary Figure 6](../../figures/supplementary/FigS6.pdf) | [PNG](../../figures/supplementary/FigS6.png) | [FigS6.R](../../src/state_profiles/visualization/by_figure/FigS6.R) | Conflict effects and prediction across human and model records |

## Reading the estimates

- **Figure 1c and g.** [Panel c](../../data/panels/Fig1c.csv) shows the accuracy difference per standard deviation of digit span or response stability. [Panel g](../../data/panels/Fig1g.csv) shows the reduction in retest error. For the joint forecast, the reduction of −0.314 percentage points corresponds to the increase of +0.314 in the [Python example](../../figures/analysis/Fig1.png).

- **Figure 4a–c.** Pink rows mark examples discussed in the text. Filled circles indicate Holm-adjusted *P* < 0.05 across the 44 external tests. Stroop in panel a passes this criterion. Category1 in panel c has an open circle. Dots has no exact match in panel a.
- **Figure 4d–e.** Panel d shows two estimates across five source series. Panel e compares forecasts in all windows and after dropping exact training-sequence matches from scoring. See the [COG-BCI estimates](../../data/aggregates/figures/human/cog.csv).
- **Supplementary Figure 4f.** The [74 associations](../../data/aggregates/figures/human/physiology.csv) use 10,000 whole-trajectory permutations each. The script checks the joint Benjamini–Hochberg adjustment and plots the ordered values.
- **Supplementary Figure 6a–b.** The sequential contrasts use the updated [external estimates](../../data/aggregates/figures/human/external.csv) with 100,000 bootstrap draws per contrast. The [descriptive immediate and adjusted contrasts](../../data/panels/data/other.csv) retain the original 2,000 draws.

The [input tables](../../data/panels/data) and [shared results](../../data/aggregates/figures) contain aggregate estimates. In the exported panel tables, `figure_panel` identifies the current panel. Source labels and row references describe the earlier analysis tables. The plotting scripts do not rerun participant-level analyses, resampling or model fitting. The [three schematics](../../figures/artwork) are supplied as raster images. Their placement is controlled by the R code.

## 中文说明

请下载整个仓库后进入 [paper_figures](README.md)，按上方命令运行。R 读取[绘图输入](../../data/panels/data)和[人类分析汇总表](../../data/aggregates/figures/human)，生成 5 张主图、6 张补充图和 68 张数值面板表，并逐表核对。另有 3 个示意面板使用原始位图。可按[面板索引](../../data/panels/Panel_index.csv)查找每个面板的数据或示意图。

图 4a–c 的粉色底纹标出正文讨论的例子，实心点表示通过 44 项联合 Holm 校正。图 4a 中的 Stroop 为实心，图 4c 中的 Category1 为空心。补充图 4f 使用每项 10,000 次整轨迹置换的结果。补充图 6a、b 的序列对比使用各 100,000 次重抽样的结果，描述性的即时和调整后对比沿用各 2,000 次的结果。上述命令只重绘和核对汇总结果。
