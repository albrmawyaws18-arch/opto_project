# Cybersecurity Vulnerability Severity Prediction

## Project Overview
This project aims to predict the severity of cybersecurity vulnerabilities using machine learning models and analyze how changes in data over time affect model performance.

## Dataset
The project uses the CVE CISA EPSS enriched dataset.

- File: `cve_cisa_epss_enriched_dataset.csv`
- Number of records: 388,610
- Number of columns: 17
- Target variable: `base_severity`
- Timestamp: `published_date`

## Project Structure

- `datasets/`: Dataset files.
- `notebooks/`: Jupyter notebooks for data exploration and experiments.
- `src/`: Python source code.
- `models/`: Trained machine learning models.
- `results/`: Evaluation results, figures, and reports.
- `README.md`: Project documentation.

## Main Tasks

1. Dataset selection and description.
2. Data preprocessing.
3. Studying different types of data distribution shifts.
4. Feature selection and hyperparameter optimization.
5. Explainable AI using SHAP and LIME.
6. Model evaluation and comparison.

## Target Classes
- LOW
- MEDIUM
- HIGH
- CRITICAL