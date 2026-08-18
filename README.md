# Respiratory Health Risk Screening

Student: Mohammed Khalaf Ibrahim  
Student ID: 222000072  
Course: CBIO313 - Data Mining & Machine Learning

This project applies supervised machine learning to a real 2022 Behavioral Risk Factor Surveillance System dataset. The notebook performs the complete workflow, including data checks, preprocessing, exploratory analysis, model comparison, evaluation, figure generation, artifact saving, and inference.

## Repository structure

```text
.
├── .gitattributes
├── .gitignore
├── LICENSE
├── README.md
├── app.py
├── data
│   └── data.csv
├── figures
│   ├── 01_target_distribution.png
│   ├── 02_age_distribution.png
│   ├── 03_bmi_boxplot.png
│   ├── 04_smoking_vs_copd.png
│   ├── 05_general_health_vs_copd.png
│   ├── 06_correlation_heatmap.png
│   ├── 07_model_comparison.png
│   ├── 08_confusion_matrix.png
│   ├── 09_roc_curve.png
│   ├── 10_threshold_tuning.png
│   ├── 11_missing_values.png
│   ├── 12_duplicate_summary.png
│   └── 13_precision_recall_curves.png
├── models
│   ├── copd_risk_features.pkl
│   ├── copd_risk_metadata.json
│   ├── copd_risk_model.pkl
│   ├── copd_risk_threshold.pkl
│   └── notebook_metadata.json
├── notebook.ipynb
├── presentation
│   └── Project_Presentation.pptx
├── report
│   └── Final_Report.pdf
├── requirements.txt
├── results
│   └── model_comparison.csv
└── templates
    └── index.html
```

## Dataset

The modelling file is `data/data.csv`, a cleaned derivative of the CDC 2022 BRFSS combined landline and cellular survey dataset.

Official source: [CDC 2022 BRFSS Survey Data and Documentation](https://www.cdc.gov/brfss/annual_data/annual_2022.html).

The dataset contains 442,913 rows, 48 columns, 47 predictors, and a binary target derived from the BRFSS `CHCCOPD3` field. The target positive rate is approximately 8.05%. The raw CDC download is not redistributed in this repository.

## Machine-learning workflow

The notebook is self-contained and does not import project Python modules. It includes:

- Data loading and schema validation
- Missing-value and duplicate checks
- Feature selection and exploratory analysis
- Stratified train/test splitting
- Median imputation and standardisation for numeric variables
- Most-frequent imputation and one-hot encoding for categorical variables
- Logistic Regression, Random Forest, and Gradient Boosting
- Cross-validated hyperparameter tuning
- Threshold selection using the positive-class F1 score
- Accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, and average precision
- Confusion matrix, ROC, precision-recall, threshold, and exploratory figures
- Saved model artifacts and an inference check

All preprocessing is fitted inside scikit-learn pipelines after the train/test split.

## Web application

The Flask application is defined in `app.py` and the interface is in `templates/index.html`.

Endpoints:

- `GET /` serves the web interface.
- `GET /health` returns application readiness.
- `POST /predict` accepts browser form data or JSON and returns a prediction.

The interface includes progressive disclosure, preset examples, validation, a loading state, an inline result state, probability display, responsive layout, and a medical disclaimer.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in a browser.

To run the notebook:

```bash
jupyter notebook notebook.ipynb
```

## Reproducibility

The workflow uses `RANDOM_STATE = 42`. Relative paths are used throughout the notebook and application. The large dataset is stored with Git LFS.

## Limitations

The data is self-reported and represents a survey response rather than a clinical measurement. The model is intended for coursework and educational screening research only. It is not a diagnostic system and has not undergone external clinical validation, calibration, or prospective evaluation.
