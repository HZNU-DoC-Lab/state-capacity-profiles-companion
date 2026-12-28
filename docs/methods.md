# Methods

[English](../README.md) · [中文](../README.zh-CN.md) · **Methods** · [Figures and analyses](results-map.md) · [Reproduction guide](reproduction.md) · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

Use the [results map](results-map.md) to locate each estimate and the [source guide](data-availability.md) to check the original data providers.

[Re-estimation and data requirements](analysis.md)

## Same-score comparisons and retest forecasts

The first 20 scored 2-back trials define the starting score. Reaching 3-back depends on performance. The E3 slope describes the 395 people who reached that load and shared an initial score. It adjusts for starting-score strata and response stability. It cannot describe those who never reached 3-back.

In [primary.csv](../data/aggregates/figures/human/primary.csv), E1 is the load contrast slope, E2 compares retest correlations, E3 is the matched-score slope, E4 is the reduction in retest RMSE and E5 concerns sequential interference. The five primary tests share a Holm correction. E3 and E4 are stored as proportions. Multiply by 100 for percentage points (pp). The plots use the estimates and interval bounds, independently of the source grading labels.

In [prediction.csv](../data/aggregates/figures/human/prediction.csv), select the later target, split seed 20261221 and models B1 and B4. Predictions for the same participants were held out in five folds. B1 uses first-visit starting and final accuracy, final and mean load, and task order. B4 also uses digit span and response stability. The table reports B1 minus model RMSE. The plot reports the increase, B4 minus B1, and reverses the confidence limits accordingly. Wins and losses count people with smaller and larger absolute errors.

## Network interventions

Each decoding row gives a mean balanced accuracy and bounds as fractions. Figure 2 uses indirect features in single-task networks. Seed holdout tests different trained networks. Task holdout transfers the intervention readout to another task. The large drop for n-back varies by task.

In replay, Clean, On and Off denote negative log likelihood (NLL) without noise, with sustained noise and after withdrawal. Damage D equals On minus Clean. Benefit B equals On minus Off. Residual loss R equals Off minus Clean. Pooled divides mean benefit by mean damage. Mean B/D averages the available individual ratios. The two ratios can differ. Damage and benefit share the On term.

The matching table counts adjacent-width pairs by load, using baseline loss and damage together. A positive joint_B value denotes a larger benefit for the wider network. Only four pairs qualified. Their exact two-sided test and resampled interval use different procedures. The two conditional tests retain a separate family from the nine primary tests.

## Human comparisons

The external table contains 16 experiments. V1 estimates hard-trial accuracy at matched scores, V2 estimates the hard-minus-easy slope, V3 compares sequential interference costs, V4 averages across five source series and V5 estimates the reduction in RMSE for later accuracy. V1 and V2 use pp per standard deviation of the early measure. V3 uses response-time differences in milliseconds. V4 retains the units of its component estimates. V5 uses pp. Proxy measures differ by task.

Each of the 41 bootstrap comparisons attempted 100,000 whole-record draws. The matched Contrast test retained 99,992 valid draws. Two comparisons use t inference across source means. Dots has no exact match in V1 and contributes a reserved P of 1. The family has 44 slots. Compare the raw P values with Holm-adjusted values, including the reserved slot. Stroop survives for V1. The Category1 V5 estimate points towards higher error and falls short of the adjusted threshold.

COG-BCI gains measure reductions in RMSE in pp. R:S adds recent state, E:ES adds it after adjustment and ES:EJ adds the earlier capacity-related profile. Under the all rule, 116 scoring windows from 29 labels form 20 sequence-linked groups for interval estimation. The no_cross analysis drops exact training-sequence matches from scoring. The profile includes earlier model-fit and behavioural summaries. A fitted network width does not measure memory span directly.

For physiology, the table gives Spearman correlations, numbers of paired observations and participant labels, and two-sided permutation P values. Complete predictor trajectories were exchanged within compatible observation patterns. The calculation includes ties and adds one to the tail count and denominator. The same layout can share permutations across comparisons. The Benjamini–Hochberg adjustment covers all 74 tests with 10,000 valid permutations each.

## Autonomous responses and conditional predictions

In [difficulty.csv](../data/aggregates/figures/models/difficulty.csv), gap is hard minus easy accuracy in pp. The loadSlope estimate relates that difference to early stability. Roles distinguish human, parent and adapted responses. Blank tests retain their place in a 160-slot Holm family.

In [forecast.csv](../data/aggregates/figures/models/forecast.csv), size is the model size in billions of parameters. Each effect is the loss of the first predictor minus the loss of the second. The history-augmented comparison adds model probabilities to observed history. The parent-adapted comparison contrasts each adapted model with its base. The endpoints are next-choice negative log likelihood and later-accuracy mean absolute error in pp. Cross-validation grouped identical task schedules. A schedule is the analysis unit and cannot establish unique participant identity across experiments.

The 116 estimates use 500,000 bootstrap draws each. Holm correction includes 128 positions across 16 experiments, two sizes, two endpoints and two predictor pairs. Three experiments lack a next-choice contrast for both sizes and both predictor pairs. The frequency of significant improvements is descriptive. Experiments can share a source and random model repeats do not represent independent people.
