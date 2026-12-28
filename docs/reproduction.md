[Original command paths / 原始命令路径](runtime.md)

# Reproduction guide

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](methods.md) · [Figures and analyses](results-map.md) · **Reproduction guide** · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

Run the Python commands from the repository root. Keep the code, aggregate tables and checksums from the same commit.

## Environment and commands

Use Python 3.12. The first three commands use only the standard library and work offline.

```bash
python -B examples/check_retest.py
python -B verify.py
python -B -m unittest discover -s tests -v
```

## Expected output

The first command checks the retest difference against two saved estimates. The second hashes the files listed in [MANIFEST.csv](../MANIFEST.csv), verifies the input inventory, checks rounded loss identities and recalculates the multiple-testing adjustments. Reserved tests remain in their families. It prints corrected counts by model, endpoint and comparison. The tests check the adjustment algorithms and selected cross-table identities.

## Redraw selected comparisons

```bash
python -m pip install -r requirements.txt
python -B plot.py --output outputs --formats png svg pdf
python -B plot.py --figure 4 --output outputs
```

[plot.py](../scripts/plot.py) writes Fig1 through Fig5 to the chosen directory. The default format is PNG. SVG keeps text editable. Fonts and rendering libraries may change the exact pixels. [The results map](results-map.md) identifies every plotted input. The [two-panel example](../figures/analysis/Fig1.png) reports the increase in error (+0.314 pp). [Manuscript Figure 1g](../data/panels/Fig1g.csv) reports the same comparison as an error reduction (−0.314 pp).

## Draw the manuscript figures

Use the [R scripts](paper_figures/README.md) in the [v0.1.0 source archive](https://github.com/HZNU-DoC-Lab/state-capacity-profiles-companion/archive/refs/tags/v0.1.0.zip) for all 11 manuscript figures. The [panel index](../data/panels/Panel_index.csv) links each panel to its table or schematic.

```bash
cd paper_figures
Rscript --vanilla render.R
```

## Reproduction scope

Run the [statistical checks and input-dependent stages](analysis.md) from the same checkout. For a local analysis use `python -B verify.py --statistics-only`. For the complete SHA-256 check, run `python -B verify.py`. The latter also checks documentation. R checks selected tables and artwork before comparison with the distributed panel CSVs. Run R with a UTF-8 locale.

The [aggregate checks](../scripts/verify.py) do not refit human models or regenerate physiological null distributions. The [network tests](../scripts/check_seeds.py) re-estimate intervals and exact tests from seed summaries. The [external checks](../scripts/check_sources.py) recompute two source tests and reconstruct bootstrap probabilities from recorded counts.
