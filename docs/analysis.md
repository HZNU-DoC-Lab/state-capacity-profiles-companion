[Original command paths / 原始命令路径](runtime.md)

# Analyses and inputs

[English](../README.md) · [中文](../README.zh-CN.md) · [Sources and terms](data-availability.md) · [Panel index](../data/panels/Panel_index.csv)

## Reproduce the published summaries

Run from the root in Python 3.12. Use separate environments for summary checks, the legacy training code and local inference.

```sh
python -m pip install -r requirements-statistics.txt
python -B verify.py --statistics-only
python -B scripts/check_seeds.py
python -B scripts/check_sources.py
python -B -m unittest discover -s tests -v
```

| Paper and supplementary tables | Inputs and procedure | What the command estimates |
| --- | --- | --- |
| Fig. 1, Table 2 | [Memory cohort](../scripts/sro/replay.py) and [retest check](../examples/check_retest.py) | The check subtracts B1 RMSE from B4. The R panel reports B1 minus B4. Conversion to percentage points multiplies by 100. |
| Figs. 2–3, Table 3 | [Seed estimates](../data/aggregates/figures/networks/seeds.csv), [network tests](../scripts/check_seeds.py) | Percentiles from 2,000 whole-seed resamples, seed 20260610. Enumerate paired signs, then apply Holm within nine primary and two conditional slots. Four contributing seeds for matched benefit. The missing matched load contrast keeps its place. The separate intercept uses ten seeds. Panel 3h reports 1,000 times NLL. Decoding and time courses are read from summaries. |
| Fig. 4, Tables 4, 5, 7 and 8 | [Tail counts](../data/aggregates/figures/human/tails.csv) and [source tests](../scripts/check_sources.py) | Reconstruct 41 probabilities from (tail + 1)/(valid + 1). Average streams within five sources before two two-sided t tests with four degrees of freedom. Dots has no match and occupies a slot at 1 for Holm across 44. |
| Fig. 4e and Fig. S4 | [Human profiles](../src/state_profiles/fold_models.py), [trajectory tests](../src/state_profiles/human/physiology.py) | Read COG estimates. Apply BH to 74 stored probabilities. Regenerating the null requires three source matrices. |
| Fig. 5, Table 6 | [Forecasts](../src/state_profiles/human/ha_prediction.py) and [precision](../src/state_profiles/human/ha_precision.py) | Check Holm families of 160 and 128 using saved P values. Forecast groups share a schedule. Later accuracy uses MAE. Next choice uses log loss. Autonomous actions enter a separate comparison. |
| Table 1 and [supplementary panels](../data/panels) | [Data access](data-availability.md) and [R scripts](../src/state_profiles/visualization/by_figure) | Source descriptions and sample flows are read back. Each source panel is checked when rendered. |

Use the following commands inside [paper_figures](paper_figures/README.md) with R, Cairo, png and a UTF-8 locale. Output goes to outputs/Figures and outputs/SourceData. The renderer verifies panel values at tolerance 1e-12. The three supplied schematics are artwork. [Python examples](../scripts/plot.py) show selected comparisons in a separate layout.

```sh
Rscript --vanilla render.R Fig1 Fig2 Fig3 Fig4 Fig5
Rscript --vanilla render.R FigS1 FigS2 FigS3 FigS4 FigS5 FigS6
```

## Re-estimate from authorised inputs

Use [research dependencies](../configs/requirements-research.txt) and local, access-controlled storage outside the checkout. Obtain the original records and model licences from the [providers](data-availability.md). These commands write private intermediate data. Do not publish them. Run with assertions enabled. A summary cannot recover a trial sequence, held-out predictions or an optimizer.

```sh
python -B scripts/sro/replay.py SRO_ROOT SRO_OUT
python -B scripts/external/replay.py TRAIN_DIR prompts_training.jsonl STUDIES EXT_OUT
python -B scripts/human_ai/prepare.py EXT_OUT STUDIES TAPES
python -B scripts/research.py physiology RUN.json DEST
```

- SRO_ROOT contains Complete_02-16-2019 and Retest_02-16-2019. Each supplies variables_exhaustive.csv and Individual_Measures with adaptive_n_back, digit_span, go_nogo and recent_probes CSV.gz files. [E1–E5](../src/state_profiles/human/transfer.py) retain visit linkage, matched initial scores, participant resampling and seed 20261221. Check pool/primary.csv against the five frozen estimates.
- The [input hashes](../scripts/external/sources.json) identify seven training shards, the original transcript inventory and two Switch tables. The reader excludes evaluation and test rows. It repairs three final feedback delimiters in a separate Contrast copy for external statistics. The causal tape reader uses original sequences and handles truncated feedback separately. [V1–V5](../src/state_profiles/human/external.py) retain matching strata, resample whole records with seed 20261221 and attempt 100,000 draws per estimable primary bootstrap comparison. Compare precision.csv with the external table. Historical inventory counts are outside this replay.
- For [stage commands](../scripts/research.py), RUN.json is an external JSON object. Include a sha256 map from trusted input file paths to SHA-256 strings, and the fields below. DEST must be new. Supply only trusted, independently verified checkpoint files. The local adapter handles a single stage and does not schedule jobs.
- For physiology, source points to a directory with cog_bci_coordinates.csv, ds007554_neurophys_features.csv and tu_berlin_eeg_nirs_features.csv. Include dataset and subject or participant_id, ordered task/session/load_level and the named [predictor and feature columns](../data/aggregates/figures/human/trajectory.csv). Subtract cell means and exchange whole trajectories within compatible patterns. Seed 20260611 plus the dataset character-code sum. Verify the first 200 draws, then compare 10,000-draw estimates in precision.csv. The original signal extraction and record linkage require the study inputs.
- For cog-fit supply ordered events, folds (JSON file), fold index and width from 1, 2, 3, 4, 6, 8. For cog-controls pass fold and inputs with ordered, timeline, windows, folds, matched, priorK and hK_W for fold K and width W. The report stage uses fold set to report and f0 through f4. See [ordered controls](../src/state_profiles/analysis/temporal_controls.py). The published numbers require the original visit order, split manifest and linked-sequence clusters.

## Network stages

Use `python -B scripts/research.py STAGE RUN.json DEST`. For each stage include cell, task, attempt and inputs. The [fixed design](../configs/paired-generalization.json) supplies ten seeds and four checkpoints. Training pairs share stimuli. Seed, architecture and task stay grouped in the corresponding [readout](../src/state_profiles/analysis/panel_readout.py).

1. For mixed seeds 11, 23 and 37, use baseline then extend with cell ARCH_seedN. Supply CELL_h8 and architecture_artificial_agent_fingerprints to baseline. Pass CELL_h8 and CELL_paired (h32_stream8.pt) to extend. Original H8 weights and fingerprints are required.
2. For the remaining 8/32 pairs use paired with cell STREAM:ARCH:SEED. Use width with :WIDTH appended for 16, 64, 128 or 256. STREAM is mixed, nback, go_nogo or context_xor. ARCH is vanilla_rnn, gru or lstm. Outputs include learning, validation, features, metrics and paired checkpoints at 50, 200, 500 and 1,000 updates.
3. Run `python -B scripts/index_networks.py REGISTRY.json INDEX.json`. Map each cell to width keys, each with path, task and files (filename to trusted SHA-256). Supply INDEX.json as inputs.index to readout with cell panel, then use inputs.panel for mixed, single and curves. Use withdraw with the index and each three-part cell for calibration, matched support and replay.
4. For statistics supply panel, mixed and single directories, 119 cell_ prefixed directories and pilot pointing to the remaining cell's JSON with path and hashes. [Seed statistics](../src/state_profiles/analysis/panel_statistics.py) write tests.csv, adjusted.csv and recovery summaries. The [intervention code](../src/state_profiles/analysis/injury.py) separates calibration and evaluation.

## Human and model comparisons

Use [local inference dependencies](../configs/requirements-inference.txt) with a matching CUDA build, one visible device and authorised [model snapshots](../configs/models.json). Keep the 16 [exposure assignments](../scripts/human_ai/exposure.json) fixed. For each stream and size (8 or 70), run ha-inference once with parent only and once with the corresponding adapter. Pass stream, size, tape (tape.gz), parent and optional adapter directories. Reuse the resulting event files whenever available.

Run ha-pair with stream, tape, features (features.csv) and dirs keyed by parent and adapted. Run ha-pool for each size with overlap (overlap.csv) and dirs keyed by stream. For ha-precision supply overlap, dirs keyed by 8 and 70 and jobs, a list of the pair inputs with size. The [joint analysis](../src/state_profiles/human/ha_joint.py) combines human rows once. HA2 and HA5 verify the first 2,000 draws before continuing to 500,000 with seed 20261221. Read effects.csv and gains.csv. No evaluation transcripts or model weights are bundled.

## 核对范围

正式图使用 R，Python 展示五个选例。图 1g 的降幅等于示例中误差变化的相反数。网络检验从真实种子汇总重新估计。外部检验中，两项来源检验从效应量重算，41 项用尾部计数复核概率。生理和模型预测的公开核对使用已有概率。完整重跑需要授权记录、历史划分和模型文件。请把个体级中间结果保存在受控目录。
