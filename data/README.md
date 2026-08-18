# Dataset provenance

`data.csv` is a cleaned modelling extract derived from the CDC 2022 Behavioral Risk Factor Surveillance System (BRFSS) combined landline and cellular dataset. The official source and codebook are documented at:

- https://www.cdc.gov/brfss/annual_data/annual_2022.html
- https://www.cdc.gov/brfss/questionnaires/pdf-ques/2022-BRFSS-Questionnaire-508.pdf

The project builder reads the raw BRFSS ZIP when available, keeps valid `CHCCOPD3` responses, maps `1` to COPD and `2` to no COPD, and transforms the selected predictors. The raw ZIP is not redistributed in this repository. The cleaned CSV is therefore a real-data derivative, but users should retain the raw CDC download or its checksum alongside any formal submission for full provenance.

Dataset profile: 442,913 rows, 48 columns, 47 predictors plus binary target, 35,656 positive targets (8.05%), and 18 duplicate rows before duplicate handling. Missing values are retained for numeric imputation inside the training pipeline.
