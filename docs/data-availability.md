# Data availability

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](methods.md) · [Figures and analyses](results-map.md) · [Reproduction guide](reproduction.md) · **Data sources** · [Downloads](../DOWNLOADS.md)

The release distributes aggregate results for the [reported comparisons](results-map.md). The original providers set access and reuse conditions for their records and models.

| Material | Source and scope |
| --- | --- |
| Memory and retest | [Self-Regulation Ontology](https://github.com/IanEisenberg/Self_Regulation_Ontology/tree/4e6e837fb5aaca87ed5914fd9be251156f43eec9/Data) and [SRO retest](https://github.com/zenkavi/SRO_Retest_Analyses/tree/0ebeeb018a001e69adbaa895cac5c7a042fef2d3). Please cite [Enkavi et al.](https://doi.org/10.1073/pnas.1818430116) and the applicable source. |
| External experiments | [Psych-201 training data](https://huggingface.co/datasets/marcelbinz/Psych-201/tree/5cf12dfa730bff530e45ee92e2e1c9fb24690e98/data) and [conversion code](https://github.com/marcelbinz/Psych-201). Some records also occur in Psych-101. The two releases overlap. |
| Physiological measures | COG-BCI, [OpenNeuro ds007554](https://openneuro.org/datasets/ds007554) and the Berlin simultaneous EEG–NIRS dataset. Each output row represents a predictor–feature comparison. |
| Behavioural models | [Minitaur](https://huggingface.co/marcelbinz/Llama-3.1-Minitaur-8B-adapter) and [Centaur](https://huggingface.co/marcelbinz/Llama-3.1-Centaur-70B-adapter) with their matched base models. See the [adaptation code](https://github.com/marcelbinz/Llama-3.1-Centaur-70B/blob/main/finetune.py). |
| Network and intervention results | Summary estimates from the authors' recurrent-network experiments. Width, task, load and comparison identifiers are retained where applicable. |

Psych-101 training records contributed to model adaptation. Category, Rules, Weather and Keys include material from that corpus. The results across all 16 experiments therefore mix different levels of exposure. A gain conditional on human history does not demonstrate transfer to unseen experiments, or agreement in autonomous responses.

For the conceptual background, see the [state–capacity framework](https://doi.org/10.1016/j.treopn.2026.04.004). For this software, use [CITATION.cff](../CITATION.cff).

## 数据使用

本仓库提供分析代码、汇总表及绘图代码。[运行说明](analysis.md)列出各阶段所需的外部材料。原始行为记录、生理信号和模型权重需按相应来源的条件获取。Psych-101 和 Psych-201 有重复收录，部分任务也出现在模型适配语料中。解释跨任务结果时需要考虑来源重叠。

[CC BY 4.0](../data/LICENSE.md) covers the authors’ original aggregate data and figures. Third-party materials retain their original terms.

作者原创的汇总数据和图表采用 [CC BY 4.0 许可](../data/LICENSE.md)。第三方材料沿用原许可。
