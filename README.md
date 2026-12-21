# VisHealth-XAI
### Interactive visual analytics for diabetes health indicators

This research project explores interactive data visualization and explainable machine learning using CDC Diabetes Health Indicators data. The framework integrates model performance evaluation, calibration, feature attribution, demographic subgroup analysis, and individual-level explanations using hypothetical profiles.

> **Scope:** This is a cross-sectional classification study of a self-reported diabetes/prediabetes label, not a future diabetes risk predictor, diagnosis, or clinical decision support tool.

## Research questions

1. How do an interpretable logistic model and gradient boosting compare in discrimination, precision–recall and probability calibration?
2. Which survey characteristics contribute most to logistic predictions, and how can their signed contributions be communicated?
3. How do sensitivity and specificity differ by age, reported sex and income category under a common threshold?
4. How do linear SHAP and LIME convey local model behaviour, and where do their interpretations differ?

## Experimental results

The analysis used all 253,680 valid rows and 21 survey features from UCI dataset 891. The positive label fraction was 13.93%. A stratified 60/20/20 split produced 152,208 training, 50,736 validation and 50,736 test rows. The identifier was excluded.

| Model | ROC-AUC | Average precision | Brier score | Balanced accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| Prevalence baseline | .500 | .139 | .120 | .500 | .000 | 1.000 |
| Logistic regression | .819 | .394 | .100 | .745 | .824 | .666 |
| Gradient boosting | .827 | .423 | .097 | .751 | .789 | .714 |

Gradient boosting was selected by validation ROC-AUC. Its held-out ROC-AUC bootstrap interval was .821–.831 (200 row-resampled replicates). Logistic regression remains the transparent explanation model. Its exact linear SHAP contributions passed an additivity check (maximum error 2.7 × 10⁻¹⁵ log-odds).

![ROC, precision recall and calibration curves](outputs/model_curves.png)

The baseline accuracy is about 86%, which is misleading because it predicts every record negative. This is why the dashboard emphasises class-sensitive and threshold-independent metrics. The selected model's precision was only 30.9% at the validation-selected research threshold; it is not clinically validated.

## Visualization gallery

**Global attribution** (log-odds)

![Mean absolute logistic SHAP contributions](outputs/global_shap.png)

**Subgroup performance** (common threshold)

![Age subgroup sensitivity and specificity](outputs/age_subgroups.png)

## Extended evaluation (v2)

- Exploratory analysis: per-feature distributions, observed label fractions, row-based Wilson intervals and Spearman correlation.
- Computational reproduction: all 12 reimplemented evaluation quantities matched the original recorded values.
- Feature-pattern grouped split: 6,087 test rows originally shared a training pattern; the grouped split has zero overlap. Grouped ROC-AUC: logistic 0.8214, gradient boosting 0.8298.
- Matched interactive encodings: signed bars and lollipops using the same attribution values, order and scale.
- Proposed human-centred study: run `streamlit run study_app.py` to explore the anonymous local pilot workflow. No human evaluation results are claimed.

Read [extended research evaluation](docs/EXTENDED_RESEARCH.md) and [contribution log](docs/CONTRIBUTION_LOG.md).

## Quick start

Python 3.12 is recommended. Clone or download the repository, then run:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
python -m src.scenarios
python -m src.extended_analysis
python -m pytest -q
streamlit run app.py
```

The public dataset is downloaded automatically and the trained outputs are regenerated in `outputs/`. Recorded outputs are already included so the dashboard can be run immediately after installing dependencies. The raw CSV is intentionally excluded from Git; no real respondent-level data is shown in the dashboard. For reproducibility, download the exact source and compare the SHA-256 in metrics.json.

## Repository contents

```text
app.py                  Interactive Streamlit / Plotly dashboard
src/data.py              Dataset retrieval, schema validation, audit
src/train.py             Model fitting, evaluation and aggregate charts
src/explain.py           Exact independent-background linear SHAP
src/scenarios.py         Fictional profiles and LIME local surrogates
outputs/                Experimental results, visualizations and trained model
docs/RESEARCH_REPORT.md Methods, interpretation and limitations
docs/VISUAL_EVALUATION.md Planned visualization study protocol
data/README.md          Provenance and data access
tests/test_core.py      Validation, attribution and metric tests
.github/workflows/      GitHub Actions test configuration
```

## Methods in brief

- No oversampling: retain the observed class imbalance, use average precision and balanced accuracy.
- Split before fitting scaler or models; choose research thresholds on validation data by maximising sensitivity + specificity − 1.
- Use exact linear interventional SHAP with the training mean background; use LIME for fictional examples; use permutation importance for the selected model.
- Evaluate test-set probability curves, ROC-AUC bootstrap interval, confusion matrix and subgroup metrics.
- Publish aggregate explanations; suppress dependence groups below 30 and subgroup estimates below 50.

## Limitations and responsible use

This observational study has no longitudinal outcome, laboratory confirmation, survey weights, independent validation or clinician testing. There are 24,206 repeated feature-and-label patterns; these may represent different people, so they are retained, but identical patterns may span the row-level splits. A grouped-pattern sensitivity study is proposed. General health or existing diagnoses may reflect concurrent illness. SHAP and LIME are model descriptions, not causal estimates; correlated features complicate interpretation. Confidence intervals assume independent rows. No usability experiment has yet been conducted.

## Sources

- UCI, CDC Diabetes Health Indicators, dataset 891: https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
- Lundberg & Lee (2017), A Unified Approach to Interpreting Model Predictions: https://arxiv.org/abs/1705.07874
- Ribeiro, Singh & Guestrin (2016), “Why Should I Trust You?”: https://arxiv.org/abs/1602.04938

This project is an exploratory research implementation. It has not undergone peer review or clinical validation. See docs/CONTRIBUTION_LOG.md for the personal verification and contribution checklist.
