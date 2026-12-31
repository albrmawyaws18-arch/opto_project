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
## Setup

```
pip install -r requirements.txt
```

## How to Run

Run all scripts from the project root, for example `python src/data_preparation.py`, in this order:

1. Data: `data_preparation`, `genetic_feature_selection`, `selected_dataset`
2. Models: `missing_values_comparison`, `analyze_validation_generalization`, `hyperparameter_optimization` (PSO), `ga_hyperparameter_optimization_v2` (GA)
3. Shift scenarios: `concept_drift`, `covariate_shift`, `label_shift`, `emerging_class`
4. Scenario evaluation: `create_task11_scenarios`, `validate_task11_scenarios`, `task11_evaluation`, `check_emerging_combinations`, `evaluate_emerging_combination`
5. Adaptation: `adaptation` (run `xai_adaptation` after step 8)
6. Optimizer studies: `task12_optimizer_comparison`, `task13_complete`, `task13_oversampling_weight_tuning`
7. Explainability: `task14_xai_analysis` (SHAP), `lime_analysis` (LIME)
8. XAI classifier: `task18_xai_classifier`, `task19_xai_optimization`, `task20_xai_evaluation`
## Results

Hyperparameter optimization (validation set):

| Method | Accuracy | Macro F1 |
|---|---|---|
| PSO | 99.93% | 0.999 |
| SA | 99.87% | 0.998 |
| GA | 99.83% | 0.998 |

PSO-optimized MLP under data shifts (test scenarios):

| Scenario | Accuracy | Macro F1 |
|---|---|---|
| Historical | 99.78% | 0.996 |
| Covariate shift | 99.78% | 0.996 |
| Label shift | 99.78% | 0.996 |
| Concept drift | 82.32% | 0.822 |
| Emerging class (LOW) | 91.42% | 0.722 |

Emerging class detection: the confidence threshold detected 0% of the unseen class. Combination-based rejection detected 100%, rejecting 3.3% of known records by mistake.

Concept drift adaptation (evaluated on 3,000 drifted records not used for training):

| New labelled records | Append | Replace outdated |
|---|---|---|
| 0 (no adaptation) | 82.6% | 82.6% |
| 600 | 82.8% | 95.2% |
| 1800 | 82.7% | 97.9% |
| 3000 | 84.1% | 98.4% |

SHAP and LIME both place the three impact features among the top five. They differ clearly on `attack_vector` and `attack_complexity`.

## XAI Classifier (Tasks 18-21)

A second MLP was trained on SHAP attribution values (every feature for every class) with the original labels, then optimized with PSO.

| XAI classifier (validation set) | Accuracy | Macro F1 |
|---|---|---|
| Before optimization | 99.92% | 0.998 |
| After PSO | 99.93% | 0.999 |

| Scenario | Original accuracy | XAI accuracy |
|---|---|---|
| Historical | 99.78% | 99.78% |
| Covariate shift | 99.78% | 99.78% |
| Label shift | 99.78% | 99.78% |
| Concept drift | 82.32% | 82.32% |
| Emerging class (LOW) | 91.42% | 88.05% |

No scenario improved with the XAI classifier. Details are in `task21_xai_discussion.md`.

XAI retraining under concept drift (`xai_adaptation`): with outdated records replaced, the XAI classifier reached 95.1%, 98.1% and 98.4% accuracy using 600, 1,800 and 3,000 new records, close to the original model (95.2%, 97.9%, 98.4%).


## Limitations

- Severity is defined by the CVSS rules from the eight features used, so the very high accuracy mostly reflects the model learning those rules.
- The concept drift is simulated, and the adaptation experiment uses a single random seed.
- The script that produced the SA results is not in `src/`.