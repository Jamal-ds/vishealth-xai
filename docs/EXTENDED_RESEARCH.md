# Extended research evaluation

## Research contribution

This extension investigates whether repeated feature profiles in row-level partitions affect model evaluation, and provides matched interactive visual encodings for examining model explanations. Contributions are the integration and evaluation of established techniques, not a claim of a novel machine learning or visualization algorithm.

## Exploratory data analysis

All 253,680 rows of the UCI CDC Diabetes Health Indicators CSV were retained. The downloaded SHA-256 matches the original study. The processed dataset has 227,908 unique feature patterns across 21 predictors. The new descriptive summaries cover all predictors, group sample sizes, observed positive-label fractions, Wilson row-based intervals and a Spearman rank-correlation matrix. Bins with fewer than 30 observations are suppressed. The intervals are descriptive and do not account for sampling weights or survey design. Associations are not causal.

The observed positive-label fraction was 6.04% among respondents reporting no high blood pressure and 24.45% among those reporting high blood pressure. General-health categories ranged from 2.52% (category 1) to 37.89% (category 5). These are unadjusted sample associations; they must not be interpreted as causal effects or prognostic probabilities.

![Age descriptive distributions](../outputs/eda_age.png)

![Spearman rank correlation](../outputs/eda_correlation.png)

## Computational reproduction

A separately implemented evaluation script re-fits logistic regression and histogram gradient boosting using the original fixed row partition, independently computes six quantities per model (ROC-AUC, average precision, Brier score, sensitivity, specificity and validation-selected threshold), and compares them with the original recorded results. All 12 values matched exactly in the execution environment. This is computational reproduction using the same dataset, seed and software environment; it is not independent replication by another investigator or external validation.

## Feature-pattern grouped sensitivity analysis

The original row split included 6,087 test rows whose feature pattern appeared in the training set (4,369 distinct shared patterns). Rows are survey responses, so identical patterns do not necessarily identify the same people. Grouping by all 21 input features, excluding the target, prevents identical patterns from crossing partitions. GroupShuffleSplit with seed 42 creates approximately 60/20/20 group partitions; actual row sizes are 152,125 / 50,815 / 50,740. Each model is refit and its threshold selected only on its new validation partition.

| Model | Original ROC-AUC | Grouped ROC-AUC | Original AP | Grouped AP |
|---|---:|---:|---:|---:|
| Logistic regression | 0.8192 | 0.8214 | 0.3942 | 0.4033 |
| Gradient boosting | 0.8267 | 0.8298 | 0.4229 | 0.4334 |

The grouped split had zero shared feature patterns between any partitions. Discrimination remained comparable. Because the test records and thresholds differ, these differences are descriptive; no paired significance or superiority claim is made. A single grouped split does not replace external validation or a repeated-seed sensitivity analysis.

## Visualization comparison

The comparison view displays a signed horizontal bar chart and a lollipop (stem-and-point) chart for the same fictional profile, same 12 features ranked by absolute contribution, same feature sequence, symmetric axis scale, baseline at zero, signed numerical labels and color mapping. Positive/negative directions remain understandable without color. Automated tests confirm equality of encoded values, ordering and axes. The encodings differ only in mark type (bar versus stem/point). The study has not yet established which representation is more effective for people.

## Reproducibility and files

Run `python -m src.extended_analysis`. Results: `outputs/extended_metrics.json`, `outputs/reproduction.csv`, `outputs/robustness.csv`, `outputs/eda_groups.csv`, `outputs/eda_spearman.csv`, `outputs/eda_summary.csv`. Launch the main dashboard with `streamlit run app.py`. The proposed participant-study workflow can be explored locally with `streamlit run study_app.py`; its demonstration data must not be reported as human-study evidence.

## Limitations

Repeated survey patterns may occur naturally; they are not confirmed duplicate participants. Grouped partitioning is not independent data acquisition. No external validation, survey-weighted inference, new visualization algorithm, or completed user study is claimed. The original and extended models classify concurrent self-reported outcomes, not future disease or diagnosis.
