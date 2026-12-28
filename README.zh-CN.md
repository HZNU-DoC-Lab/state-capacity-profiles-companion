# State–Capacity Profiles｜状态与容量

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat)](#快速上手)
[![Release](https://img.shields.io/badge/release-v0.1.0-286090?style=flat)](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion/releases/tag/v0.1.0)
[![Code license](https://img.shields.io/badge/code-MIT-22863a?style=flat)](LICENSE)
[![Data license](https://img.shields.io/badge/data-CC%20BY%204.0-007C83?style=flat)](data/LICENSE.md)
[![Repository size](https://img.shields.io/github/repo-size/HZNU-DoC-Lab/state-capacity-profiles-companion?style=flat)](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion)
[![Stars](https://img.shields.io/github/stars/HZNU-DoC-Lab/state-capacity-profiles-companion?style=flat)](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion/stargazers)
[![Forks](https://img.shields.io/github/forks/HZNU-DoC-Lab/state-capacity-profiles-companion?style=flat)](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion/forks)

[English](README.md) · [主要发现](#主要发现) · [快速上手](#快速上手) · [图表与分析](#图表与分析) · [复现范围](#复现范围) · [数据获取](#数据获取)

**论文** · *Matching task scores dissociates cognitive stratification, mechanistic inference and forecasting*

## 研究概述

两个人做同一项记忆测验，起初答对的题数一样。任务变难后，谁会答得更好？能帮助我们区分两个人的指标，也能帮助我们预测几个月后的成绩吗？

我们把起始成绩相同的人放在一起比较。能记住更长数字串的人（数字广度较长）在高负荷下往往答得更好。到了重测时，我们已经知道每个人在首次访视中如何应对不同难度。在这段任务历史的基础上加入数字广度和反应稳定性，**预测误差反而增大了**。

在[状态与容量理论](https://doi.org/10.1016/j.treopn.2026.04.004)中，状态描述系统当下如何调用资源，容量约束系统能维持哪些运算。为了检验相同成绩背后可能有哪些机制，我们将受到暂时干扰的循环网络与正确率相近、未受干扰的网络配对。改变隐藏单元数既影响可用的计算资源，也会影响网络的学习过程。

## 主要发现

**怎样读图 1** · 图 a、b 展示任务流程和各负荷下的参与人数。图 c、d 比较起始同分者的 3-back 正确率和错误类型。图 e、f 展示两次访视间的稳定性和变化。图 g 检验两项测量能否改善重测预测。横轴表示误差降幅，因此 “Both” 的 −0.314 表示加入两项测量后，预测误差增加了 0.314 个百分点。

![图 1 的七个面板。起始同分者中，数字广度较长的人在高负荷下正确率较高。加入数字广度和反应稳定性后，重测预测误差增大。](figures/main/Fig1.png)

**源数据** · [图 1 全图 PDF](figures/main/Fig1.pdf) · [R 绘图代码](src/state_profiles/visualization/by_figure/Fig1.R) · [图 1c 同分比较](data/panels/Fig1c.csv) · [图 1g 重测预测](data/panels/Fig1g.csv) · [全部面板](data/panels/Panel_index.csv)

我们分析了自我调节本体研究（SRO）中 522 人的首次访视。每个人先完成 20 个计分的 2-back 试次，判断当前刺激与往前数两个位置的刺激是否相同。397 人进入了 3-back，其中 395 人能找到至少一位起始成绩完全相同的同伴。数字广度取自顺背和倒背数字任务。反应稳定性来自独立的 go/no-go 任务，衡量正确响应 go 刺激时反应时间的一致程度。

| 研究问题 | 比较方法 | 主要发现与适用范围 |
| --- | --- | --- |
| 起始成绩相同时，谁在高负荷下答得更好？ | 我们按起始成绩分成 15 个同分组，在组内比较数字广度相差一个标准差（SD）的人，同时调整反应稳定性。 | 在 395 名进入 3-back 且有同分同伴的人中，数字广度每高一个 SD，正确率平均高 1.74 个百分点（95% CI 0.83 至 2.63，Holm 校正后 *P* = 0.0025）。 |
| 加入这两项测量能改善重测预测吗？ | 我们用任务历史预测下次访视首个 2-back 区块的正确率，再加入数字广度和反应稳定性。两个模型对同一批 149 人采用相同的五折划分。 | 均方根误差（RMSE）从 13.49 升至 13.80 个百分点，增加 0.314 个百分点（95% CI 0.103 至 0.531，Holm 校正后 *P* = 0.022）。66 人的误差减小，83 人的误差增大。 |

[研究细节与补充结果](docs/analysis-guide.zh-CN.md)

## 快速上手

### 环境与命令

在仓库根目录使用独立的 Python 3.12 环境，先检查发布包，再复算公开统计。

~~~bash
python -m pip install -r configs/requirements-statistics.txt
python run.py verify
python run.py statistics
~~~

### 预期输出

命令核对文件清单并报告14 张汇总表和多重校正结果。每次运行都会打印在 `outputs/` 下创建的独立目录。

### 重绘论文图表

请安装支持 Cairo 的 R 和 R 包 `png`，并确保命令行可以运行 `Rscript`。

~~~bash
python run.py figures
~~~

在打印出的目录内打开 `paper_figures/outputs/`，可查看 5 幅主图和 6 幅补图。

如需一次运行以上三步，请使用 `python run.py reproduce`。原始流程见[命令指南](docs/runtime.md)。

## 图表与分析

| 图号 | 分析 | 源数据 | 代码 |
| --- | --- | --- | --- |
| [图 1](figures/main/Fig1.png) | 同分比较与重测预测 | [面板数据](docs/figure-inputs.zh-CN.md#图-1) | [绘图脚本](src/state_profiles/visualization/by_figure/Fig1.R) |
| [图 2](figures/main/Fig2.png) | 跨种子与任务的干预解码 | [面板数据](docs/figure-inputs.zh-CN.md#图-2) | [绘图脚本](src/state_profiles/visualization/by_figure/Fig2.R) |
| [图 3](figures/main/Fig3.png) | 噪声损伤与撤除后恢复 | [面板数据](docs/figure-inputs.zh-CN.md#图-3) | [绘图脚本](src/state_profiles/visualization/by_figure/Fig3.R) |
| [图 4](figures/main/Fig4.png) | 外部任务的同分比较与预测 | [面板数据](docs/figure-inputs.zh-CN.md#图-4) | [绘图脚本](src/state_profiles/visualization/by_figure/Fig4.R) |
| [图 5](figures/main/Fig5.png) | 人类与模型行为比较 | [面板数据](docs/figure-inputs.zh-CN.md#图-5) | [绘图脚本](src/state_profiles/visualization/by_figure/Fig5.R) |
| [图 S1](figures/supplementary/FigS1.png) | 训练动态与最终损失 | [面板数据](docs/figure-inputs.zh-CN.md#图-s1) | [绘图脚本](src/state_profiles/visualization/by_figure/FigS1.R) |
| [图 S2](figures/supplementary/FigS2.png) | 噪声强度与网络宽度估计 | [面板数据](docs/figure-inputs.zh-CN.md#图-s2) | [绘图脚本](src/state_profiles/visualization/by_figure/FigS2.R) |
| [图 S3](figures/supplementary/FigS3.png) | 收益随负荷的变化 | [面板数据](docs/figure-inputs.zh-CN.md#图-s3) | [绘图脚本](src/state_profiles/visualization/by_figure/FigS3.R) |
| [图 S4](figures/supplementary/FigS4.png) | 生理关联与负荷敏感性 | [面板数据](docs/figure-inputs.zh-CN.md#图-s4) | [绘图脚本](src/state_profiles/visualization/by_figure/FigS4.R) |
| [图 S5](figures/supplementary/FigS5.png) | 干扰与序列调整 | [面板数据](docs/figure-inputs.zh-CN.md#图-s5) | [绘图脚本](src/state_profiles/visualization/by_figure/FigS5.R) |
| [图 S6](figures/supplementary/FigS6.png) | 选择与正确率预测 | [面板数据](docs/figure-inputs.zh-CN.md#图-s6) | [绘图脚本](src/state_profiles/visualization/by_figure/FigS6.R) |

## 复现范围

| 复现任务 | 已提供材料 | 额外条件 |
| --- | --- | --- |
| L1 · 重绘图表 | [面板表](data/panels) · [绘图代码](src/state_profiles/visualization/render.R) | R 与 png 包 |
| L2 · 核对统计 | [人类行为、网络干预、生理关联与模型预测](docs/analysis-guide.zh-CN.md) | 从种子汇总和来源均值重新估计对比与 t 检验，从尾部计数恢复自助法 P 值，按原检验族核对 Holm 和 BH。重新抽样需要原始记录。 |
| L3 · 重跑实验 | [方法与输入要求](docs/data-availability.md) | 原始任务记录、生理测量和模型检查点 |

[详细方法、结果与局限](docs/analysis-guide.zh-CN.md)

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [run.py](run.py) | 运行入口 |
| [configs](configs) | 命令、依赖与原始路径 |
| [src/state_profiles](src/state_profiles) | 科研与绘图代码 |
| [scripts](scripts) | 流程工具 |
| [data/aggregates](data/aggregates) | 汇总输入 |
| [data/panels](data/panels) | 图源表与面板索引 |
| [figures/main](figures/main) | 主图 |
| [figures/supplementary](figures/supplementary) | 补图 |
| [figures/artwork](figures/artwork) | 原始示意图 |
| [figures/analysis](figures/analysis) | 其他分析图 |
| [examples](examples) | 运行示例 |
| [tests](tests) | 软件检查 |
| [docs](docs) | 方法与复现说明 |

## 数据获取

我们提供汇总估计。记忆研究的来源见 [SRO 任务记录](https://github.com/IanEisenberg/Self_Regulation_Ontology/tree/4e6e837fb5aaca87ed5914fd9be251156f43eec9/Data)与[重测分析](https://github.com/zenkavi/SRO_Retest_Analyses/tree/0ebeeb018a001e69adbaa895cac5c7a042fef2d3)。外部实验使用 [Psych-201 训练记录](https://huggingface.co/datasets/marcelbinz/Psych-201/tree/5cf12dfa730bff530e45ee92e2e1c9fb24690e98/data)。Psych-101 训练记录与该集合存在重叠，两个版本未计作两次独立重复。

[下载源数据](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion/releases/download/v0.1.0/SCP-Source-Data.zip) · [数据来源与条款](docs/data-availability.md) · [全部下载](DOWNLOADS.md)

## 引用

引用软件时，请按 [CITATION.cff](CITATION.cff) 引用 HZNU-DoC-Lab 发布的 [v0.1.0](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion/releases/tag/v0.1.0)。使用记忆数据时，请同时引用 [Enkavi 等（2019）](https://doi.org/10.1073/pnas.1818430116) 和对应的数据版本。

首次发布 · 2026-12-27 UTC

## 许可

作者编写的代码采用 [MIT 许可](LICENSE)。作者原创的汇总数据和图表采用 [CC BY 4.0 许可](data/LICENSE.md)。第三方数据、模型及其他材料沿用各自的许可条款。

## 联系与反馈

如有复现问题，请在 [Issue](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion/issues) 中注明软件版本、运行命令、相关图号或分析及实际输出。请勿附上个人数据或受限材料。
