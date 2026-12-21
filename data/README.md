# Dataset

Source: UCI Machine Learning Repository, CDC Diabetes Health Indicators (dataset 891).
Landing page: https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
Direct CSV: https://archive.ics.uci.edu/static/public/891/data.csv

The original CSV is downloaded automatically by the training script. It is not redistributed in this repository. Consult the source terms and attribution before redistributing. The metadata describes survey health indicators; the binary target is 0 = no diabetes and 1 = prediabetes or diabetes. The source landing page references the 2014 BRFSS annual data; other circulated versions identify 2015, so this project identifies the exact data by UCI ID and SHA-256 rather than asserting a survey year. Model outputs contain aggregate statistics and fictional profiles, not individual survey records.

Run `python -m src.train` to download and validate the original file. The expected hash for the analysis included here appears in outputs/metrics.json.
