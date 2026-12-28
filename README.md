# State–Capacity Profiles

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat)](#getting-started)
[![Release](https://img.shields.io/badge/release-v0.1.0-286090?style=flat)](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion/releases/tag/v0.1.0)
[![Code license](https://img.shields.io/badge/code-MIT-22863a?style=flat)](LICENSE)
[![Data license](https://img.shields.io/badge/data-CC%20BY%204.0-007C83?style=flat)](data/LICENSE.md)
[![Repository size](https://img.shields.io/github/repo-size/HZNU-DoC-Lab/state-capacity-profiles-companion?style=flat)](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion)
[![Stars](https://img.shields.io/github/stars/HZNU-DoC-Lab/state-capacity-profiles-companion?style=flat)](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion/stargazers)
[![Forks](https://img.shields.io/github/forks/HZNU-DoC-Lab/state-capacity-profiles-companion?style=flat)](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion/forks)

[中文](README.zh-CN.md) · [Main findings](#main-findings) · [Getting started](#getting-started) · [Figures and analyses](#figures-and-analyses) · [Reproduction scope](#reproduction-scope) · [Data availability](#data-availability)

**Manuscript** · *Matching task scores dissociates cognitive stratification, mechanistic inference and forecasting*

## Overview

Two people start a memory test with the same score. Who will do better when the task gets harder? Can a measure that distinguishes them today also help us forecast their scores months later?

We compared people who started with the same score. Those with longer digit spans tended to perform better at higher loads. By the time we predicted retest performance, we knew how each person had handled several levels of difficulty at the first visit. Adding digit span and response stability to that task history **increased prediction error**.

In the [state–capacity framework](https://doi.org/10.1016/j.treopn.2026.04.004), state describes how a system uses its resources at a given moment. Capacity constrains the computations it can sustain. To examine how different mechanisms can produce similar scores, we paired temporarily disrupted recurrent networks with unperturbed networks of similar accuracy. Changing the number of hidden units affects both the resources available and how the network learns.

## Main findings

**Reading Figure 1** · Panels a and b show the task and how many participants reached each load. Panels c and d compare 3-back accuracy and error types among people who started with the same score. Panels e and f show stability and change across visits. Panel g asks whether the two measures improve retest forecasts. Its axis shows the reduction in error, so −0.314 for “Both” means that adding both measures increased error by 0.314 percentage points.

![Figure 1, panels a–g. Longer digit span was associated with higher 3-back accuracy at matched starting scores. Adding span and response stability increased retest error.](figures/main/Fig1.png)

**Source data** · [Figure 1 PDF](figures/main/Fig1.pdf) · [R plotting code](src/state_profiles/visualization/by_figure/Fig1.R) · [Figure 1c matched scores](data/panels/Fig1c.csv) · [Figure 1g retest forecasts](data/panels/Fig1g.csv) · [All panels](data/panels/Panel_index.csv)

We analysed 522 first visits from the Self-Regulation Ontology study. All completed 20 scored trials in the first 2-back block, judging whether an item matched the one two places earlier. Of the 397 who reached 3-back, 395 shared their starting score with at least one other person. Digit span came from forward and backward recall. Response stability measured how consistently a person responded on correct go trials in a separate go/no-go task.

| Question | Comparison | Findings and scope |
| --- | --- | --- |
| Who performed better at higher loads given the same starting score? | Within 15 groups matched on starting score, we compared people who differed by one standard deviation (SD) in digit span, adjusting for response stability. | Among 395 people who reached 3-back and had a match, accuracy was 1.74 percentage points higher per SD of digit span (95% CI 0.83 to 2.63, Holm-adjusted *P* = 0.0025). |
| Did the two measures improve retest forecasts? | We predicted first-block 2-back accuracy at the next visit from task history, then added digit span and response stability. Both models used the same five folds for the same 149 people. | Root mean squared error (RMSE) rose from 13.49 to 13.80 percentage points, an increase of 0.314 points (95% CI 0.103 to 0.531, Holm-adjusted *P* = 0.022). Individual errors fell for 66 people and rose for 83. |

[Study details and supplementary results](docs/analysis-guide.md)

## Getting started

### Environment and commands

From the repository root, use a clean Python 3.12 environment. Run the archive check and recalculate the public statistics.

~~~bash
python -m pip install -r configs/requirements-statistics.txt
python run.py verify
python run.py statistics
~~~

### Expected output

The commands check the file manifest and report results for 14 aggregate tables and the corrected test families. Each run prints its directory under `outputs/`.

### Redraw the manuscript figures

Install R with Cairo support and the R package `png`. Make sure `Rscript` is on your path.

~~~bash
python run.py figures
~~~

Find the 5 main and 6 supplementary figures in `paper_figures/outputs/` inside the printed directory.

To run all three steps together, use `python run.py reproduce`. See the [command guide](docs/runtime.md) for the original workflows.

## Figures and analyses

| Figure | Analysis | Source data | Code |
| --- | --- | --- | --- |
| [Figure 1](figures/main/Fig1.png) | Matched scores and retest prediction | [Panel data](docs/figure-inputs.md#figure-1) | [Plot script](src/state_profiles/visualization/by_figure/Fig1.R) |
| [Figure 2](figures/main/Fig2.png) | Intervention decoding across seeds and tasks | [Panel data](docs/figure-inputs.md#figure-2) | [Plot script](src/state_profiles/visualization/by_figure/Fig2.R) |
| [Figure 3](figures/main/Fig3.png) | Damage and recovery after noise withdrawal | [Panel data](docs/figure-inputs.md#figure-3) | [Plot script](src/state_profiles/visualization/by_figure/Fig3.R) |
| [Figure 4](figures/main/Fig4.png) | Matched scores and external forecasts | [Panel data](docs/figure-inputs.md#figure-4) | [Plot script](src/state_profiles/visualization/by_figure/Fig4.R) |
| [Figure 5](figures/main/Fig5.png) | Human and model behaviour | [Panel data](docs/figure-inputs.md#figure-5) | [Plot script](src/state_profiles/visualization/by_figure/Fig5.R) |
| [Figure S1](figures/supplementary/FigS1.png) | Training dynamics and terminal loss | [Panel data](docs/figure-inputs.md#figure-s1) | [Plot script](src/state_profiles/visualization/by_figure/FigS1.R) |
| [Figure S2](figures/supplementary/FigS2.png) | Noise intensity and network width estimates | [Panel data](docs/figure-inputs.md#figure-s2) | [Plot script](src/state_profiles/visualization/by_figure/FigS2.R) |
| [Figure S3](figures/supplementary/FigS3.png) | Load-dependent changes in benefit | [Panel data](docs/figure-inputs.md#figure-s3) | [Plot script](src/state_profiles/visualization/by_figure/FigS3.R) |
| [Figure S4](figures/supplementary/FigS4.png) | Physiological associations and load sensitivity | [Panel data](docs/figure-inputs.md#figure-s4) | [Plot script](src/state_profiles/visualization/by_figure/FigS4.R) |
| [Figure S5](figures/supplementary/FigS5.png) | Interference and sequential adjustment | [Panel data](docs/figure-inputs.md#figure-s5) | [Plot script](src/state_profiles/visualization/by_figure/FigS5.R) |
| [Figure S6](figures/supplementary/FigS6.png) | Choice and accuracy forecasts | [Panel data](docs/figure-inputs.md#figure-s6) | [Plot script](src/state_profiles/visualization/by_figure/FigS6.R) |

## Reproduction scope

| Reproduction task | Included materials | Additional requirements |
| --- | --- | --- |
| L1 · Redraw figures | [Panel tables](data/panels) · [Plotting code](src/state_profiles/visualization/render.R) | R and png |
| L2 · Check statistics | [Human behaviour, network interventions, physiology and model forecasts](docs/analysis-guide.md) | Seed contrasts and source-level t tests are re-estimated. Bootstrap P values use saved tails. Holm and BH use the specified families. Raw records are needed for new resamples. |
| L3 · Rerun experiments | [Methods and input requirements](docs/data-availability.md) | Original task records, physiological measurements and model checkpoints |

[Detailed methods, results and limitations](docs/analysis-guide.md)

## Repository structure

| Path | Contents |
| --- | --- |
| [run.py](run.py) | Command line |
| [configs](configs) | Commands, dependencies and original paths |
| [src/state_profiles](src/state_profiles) | Research and plotting code |
| [scripts](scripts) | Workflow utilities |
| [data/aggregates](data/aggregates) | Aggregate inputs |
| [data/panels](data/panels) | Figure tables and panel index |
| [figures/main](figures/main) | Main figures |
| [figures/supplementary](figures/supplementary) | Supplementary figures |
| [figures/artwork](figures/artwork) | Original artwork |
| [figures/analysis](figures/analysis) | Additional plots |
| [examples](examples) | Worked examples |
| [tests](tests) | Software checks |
| [docs](docs) | Methods and reproduction guides |

## Data availability

We provide aggregate estimates. The [SRO task records](https://github.com/IanEisenberg/Self_Regulation_Ontology/tree/4e6e837fb5aaca87ed5914fd9be251156f43eec9/Data) and [retest analysis](https://github.com/zenkavi/SRO_Retest_Analyses/tree/0ebeeb018a001e69adbaa895cac5c7a042fef2d3) document the memory study. The external experiments used [Psych-201 training records](https://huggingface.co/datasets/marcelbinz/Psych-201/tree/5cf12dfa730bff530e45ee92e2e1c9fb24690e98/data). Psych-101 training records overlap this collection. We did not count the two releases as separate replications.

[Download Source Data](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion/releases/download/v0.1.0/SCP-Source-Data.zip) · [Data sources and terms](docs/data-availability.md) · [All downloads](DOWNLOADS.md)

## Citation

For the software, cite HZNU-DoC-Lab, [v0.1.0](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion/releases/tag/v0.1.0), using [CITATION.cff](CITATION.cff). When using the memory data, also cite [Enkavi et al. (2019)](https://doi.org/10.1073/pnas.1818430116) and the relevant data release.

First release · 2026-12-27 UTC

## License

The authors’ code is available under the [MIT License](LICENSE). Their original aggregate data and figures are available under [CC BY 4.0](data/LICENSE.md). Third-party data, models and other materials retain their original terms.

## Contact

For questions about reproduction, please open an [issue](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion/issues) with the software version, command, relevant figure or analysis and observed output. Please omit personal data and restricted materials.
