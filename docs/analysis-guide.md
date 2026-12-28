# Study details and original commands

[Home](../README.md) · [Runtime paths](runtime.md)

Run the original commands below in the directory created by `python run.py prepare --out outputs/native`. The links open the corresponding files in this release.

## Main findings

**Reading Figure 1** · Panels a and b show the task and how many participants reached each load. Panels c and d compare 3-back accuracy and error types among people who started with the same score. Panels e and f show stability and change across visits. Panel g asks whether the two measures improve retest forecasts. Its axis shows the reduction in error, so −0.314 for “Both” means that adding both measures increased error by 0.314 percentage points.

![Figure 1, panels a–g. Longer digit span was associated with higher 3-back accuracy at matched starting scores. Adding span and response stability increased retest error.](../figures/main/Fig1.png)

We analysed 522 first visits from the Self-Regulation Ontology study. All completed 20 scored trials in the first 2-back block, judging whether an item matched the one two places earlier. Of the 397 who reached 3-back, 395 shared their starting score with at least one other person. Digit span came from forward and backward recall. Response stability measured how consistently a person responded on correct go trials in a separate go/no-go task.

[Figure 1 PDF](../figures/main/Fig1.pdf) · [R plotting code](../src/state_profiles/visualization/by_figure/Fig1.R) · [Figure 1c matched scores](../data/panels/Fig1c.csv) · [Figure 1g retest forecasts](../data/panels/Fig1g.csv) · [All panels](../data/panels/Panel_index.csv)

| Question | Comparison | Findings and scope |
| --- | --- | --- |
| Who performed better at higher loads given the same starting score? | Within 15 groups matched on starting score, we compared people who differed by one standard deviation (SD) in digit span, adjusting for response stability. | Among 395 people who reached 3-back and had a match, accuracy was 1.74 percentage points higher per SD of digit span (95% CI 0.83 to 2.63, Holm-adjusted *P* = 0.0025). |
| Did the two measures improve retest forecasts? | We predicted first-block 2-back accuracy at the next visit from task history, then added digit span and response stability. Both models used the same five folds for the same 149 people. | Root mean squared error (RMSE) rose from 13.49 to 13.80 percentage points, an increase of 0.314 points (95% CI 0.103 to 0.531, Holm-adjusted *P* = 0.022). Individual errors fell for 66 people and rose for 83. |

## Getting started

### Environment and commands

Run the [Python 3.12 example](../examples/check_retest.py) from the repository root. It uses the standard library to check Figures 1c and 1g against the [primary estimates](../data/aggregates/figures/human/primary.csv) and [retest predictions](../data/aggregates/figures/human/prediction.csv) offline.

```bash
python -B examples/check_retest.py
```

### Expected output

```text
Fig. 1c | n=395 | digit span +1.74 pp/SD
Fig. 1g | n=149 | RMSE 13.49 -> 13.80 pp
Change in RMSE +0.314 pp | lower 66, higher 83, tied 0
```

Here pp means percentage points. The script reads the digit-span estimate and checks the retest result across the two tables. For the primary split (`target=later`, `seed=20261221`), B1 uses initial and final accuracy, final and mean load, and task order. B4 adds digit span and response stability. The script subtracts B1 error from B4 error before rounding. Figure 1g and its source table report *error reduction*, so their sign is reversed. A positive change above means a worse forecast.

### Redraw selected comparisons

Run these commands from the repository root. Use the files and checksum manifest from the same commit.

Run [verify.py](../scripts/verify.py) to check the 14 aggregate tables and recalculate multiplicity adjustments. To redraw selected comparisons from Figures 1–5, install the plotting dependencies and run [plot.py](../scripts/plot.py).

```bash
python -B verify.py
python -m pip install -r requirements.txt
python -B plot.py --output outputs
```
### Draw the manuscript figures

The [figure guide](paper_figures/README.md) links five main figures, six supplementary figures, 68 numerical tables and three schematic panels. Download the [full repository](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion/archive/refs/tags/v0.1.0.zip) and use R with Cairo and the png package.

```bash
cd paper_figures
Rscript --vanilla render.R
```

## Figures and analyses

[Manuscript figures and R scripts](paper_figures/README.md) · [Panel index](../data/panels/Panel_index.csv) · [Python examples](../scripts/plot.py) · [Statistical checks](../scripts/verify.py)

| Figure | Comparison | Findings and sources |
| --- | --- | --- |
| [Figure 1](../figures/main/Fig1.pdf) · Memory | Raise the load within a visit, then predict performance at a later visit. | Digit span distinguished people at matched scores. The additional measures did not improve forecasts over task history. |
| [Figure 2](../figures/main/Fig2.pdf) · Intervention decoding | Hold out training seeds, then hold out the entire n-back task. | In the single-task networks, balanced accuracy for identifying the intervention fell from 58.5% to 50.8%. Network size offered a shortcut. |
| [Figure 3](../figures/main/Fig3.pdf) · Recovery | Compare sustained and withdrawn noise on the same input. | Networks with 32 units gained more than those with 8 but suffered greater initial damage. Only 4 of 450 candidate pairs matched on both baseline loss and damage. The effect of width at equal impairment remains uncertain. |
| [Figure 4](../figures/main/Fig4.pdf) · Other human tasks | Test forecasts in 16 experiments and examine matched scores and difficulty where the design allows. | Only Stroop retained a matched-score association after Holm correction (+2.02 pp per SD of early stability, 113 records, adjusted *P* = 0.0198). None of the 16 forecast comparisons survived correction, including Category1 (adjusted *P* = 0.0563). |
| [Figure 5](../figures/main/Fig5.pdf) · Human and model behaviour | Add model probabilities to observed human histories, then let models generate their own choices in a separate test. | Adding model probabilities improved next-choice prediction over history alone. Gains survived correction in 11 of 13 experiments for Minitaur and 10 of 13 for Centaur. For later accuracy, no improvement over history survived correction in any of the 16 experiments. In autonomous replay, adaptation did not reliably improve agreement with human responses to increasing demand. |

## Reproduction scope

[Analysis commands and evidence](analysis.md) · [Scientific code](../src/state_profiles) · [Model revisions](../configs/models.json)

The scripts estimate network contrasts across seeds and test behavioural effects across independent sources. Scripts requiring individual records or checkpoints are documented separately.

| Goal | Available materials | Additional requirements |
| --- | --- | --- |
| Figure 1 | Read the reported association, compare the two errors and verify the participant counts. | Original task records, visit linkage and participant folds to refit the models and bootstrap the intervals. |
| Figures 2–3 | Compare decoding across splits, verify loss differences and count matched pairs. | Task streams, paired seeds, checkpoints and intervention settings. |
| Figure 4 and Supplementary Figure 4 | Recalculate Holm adjustments for the external tests and Benjamini–Hochberg adjustments for the physiological associations. | Ordered records and the matching and forecasting analyses. |
| Figure 5 | Recount forecast gains and check model and human difficulty contrasts separately. | Matched task schedules, model versions and paired inference outputs. |

For Figure 4, the 44-test Holm family included 41 bootstrap tests with 100,000 draws attempted per test, two tests across five source means and a slot for Dots, which had no exact matches. Contrast yielded 99,992 valid draws for the matched-score test.
[Methods](methods.md) · [Figures and analyses](results-map.md) · [Reproduction guide](reproduction.md) · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)
