# VisHealth-XAI: research report

## Abstract
This study presents a visual analytics framework for comparing classification and explanation methods on the UCI CDC Diabetes Health Indicators dataset. The outcome is concurrent survey-reported diabetes or prediabetes. Logistic regression and histogram gradient boosting were compared with a prevalence-only baseline using stratified training, validation and test splits. Boosting achieved a test ROC-AUC of 0.827 and average precision of 0.423, compared with 0.819 and 0.394 for logistic regression. A dashboard integrates discrimination, calibration, threshold performance, global and local explanations, and subgroup auditing. Exact linear SHAP provides a transparent reference while LIME illustrates a local approximation. These results support exploration of machine learning behaviour but do not establish clinical utility or prospective risk prediction.

## Study design
The UCI source includes 253,680 observations, 21 features, an outcome and ID. Data preprocessing validates allowable integer values for each feature, excludes invalid records (none in this download) and ID, and retains repeated response patterns rather than assuming duplicate individuals. The recorded SHA-256 is in metrics.json. No survey weights are available in this processed file. The metadata links to the CDC 2014 BRFSS page; we identify the dataset by UCI ID and checksum rather than making a definitive year claim.

A fixed seed of 42 partitions observations into stratified 60% training, 20% validation and 20% test sets. Logistic regression uses training-only standardization; gradient boosting learns nonlinear splits. No hyperparameter search was done. Model selection uses validation ROC-AUC and threshold selection uses maximum Youden J on validation predictions. The prevalence baseline uses threshold 0.5. Bootstrap intervals use 200 resamples of the test rows, conditional on the fitted model; they are not intervals for population prevalence or deployment performance.

## Interpretation
The selected boosting model offers a modest improvement in discrimination over logistic regression. Its sensitivity is 0.789 and specificity 0.714 at the chosen threshold; the positive predictive value is only 0.309. A high baseline accuracy (0.861) masks complete failure to identify any positive label. Clinical utility cannot be established from these metrics. Calibration plots compare mean predicted probability and observed label fraction; no recalibration was performed.

For the logistic model, independent-background linear SHAP decomposes decision log-odds exactly:
phi_j = beta_j × (standardized feature j − its training background mean).
Baseline plus signed contributions equals the decision function. The leading mean absolute contributions are general health (0.479), high blood pressure (0.368), age category (0.313), BMI (0.302), and high cholesterol (0.288) in log-odds units. This does not identify causal risk factors. A distinct permutation analysis assesses the selected boosting model using a 10,000-row test subsample, five permutations per feature, and AUC decrease. Correlation can change both attribution rankings and permutation effects.

Two fictional profiles are supplied for local explanation. LIME fits a weighted local surrogate using training-background perturbations; local R² reports fidelity. LIME and SHAP have different output scales (probability surrogate versus log-odds) and cannot be compared by raw magnitude. Neither method demonstrates improved human decisions.

## Subgroups
Sensitivity, specificity, Brier score for probabilistic prediction performance and observed label fraction are provided by age, reported sex and income category. A common threshold is used for the selected model. These unweighted, descriptive metrics are not evidence of algorithmic fairness, representativeness, or clinical suitability. Use subgroup sample counts; confidence intervals and intersectional analyses are future work.

## Visualization contributions
The prototype coordinates a model-level evaluation view, global attribution and feature dependence view, subgroup view and fictional local explanation view. Each axis states the measurement and units; signed attributions are distinguished from absolute importance. This is a prototype combining established methods, not a claim of a new validated visualization algorithm.

## Limitations and next research steps
1. Cross-sectional self-reports cannot establish incident disease or causal associations.
2. Concurrent health characteristics and healthcare access may encode information acquired after diagnosis.
3. Survey weights, geographic variables, independent replication data and clinical outcomes are missing.
4. Identical feature patterns may cross partitions. A grouped-split sensitivity analysis and an independent survey year would test robustness.
5. Binary reported sex and ordinal age/income have limited granularity. Subgroup comparisons lack uncertainty intervals.
6. No causal or clinical recommendation is justified.
7. Human-centred visualization effectiveness is not yet measured; see proposed evaluation protocol.

## Reproducibility
Run the commands in README.md. Numerical figures are generated directly from the recorded outputs. Source provenance, hash, software versions, split sizes and evaluation results are in outputs/metrics.json.

## Extended study
See [Extended research evaluation](EXTENDED_RESEARCH.md) for the completed EDA, computational reproduction, grouped partition analysis and visualization comparison. Human evaluation remains proposed.
