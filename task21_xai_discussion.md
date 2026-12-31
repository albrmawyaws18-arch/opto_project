# Task 21: Which Scenarios Benefited from XAI, and What Are Its Limits?

## Comparison

| Scenario | Original classifier (accuracy / macro F1) | XAI classifier (accuracy / macro F1) | Effect |
|---|---|---|---|
| Historical | 99.78% / 0.996 | 99.78% / 0.996 | No change |
| Covariate shift | 99.78% / 0.996 | 99.78% / 0.996 | No change |
| Label shift | 99.78% / 0.996 | 99.78% / 0.996 | No change |
| Concept drift | 82.32% / 0.822 | 82.32% / 0.822 | No change |
| Emerging class | 91.42% / 0.722 | 88.05% / 0.665 | Worse |

## Which Scenarios Benefited?

None of the scenarios improved in predictive performance when the classifier was trained on SHAP attribution values.

- **Historical, covariate shift and label shift:** performance was already close to the maximum, and the XAI classifier matched it.
- **Concept drift:** the labels changed while the features did not. SHAP values are computed from the features and the old model, so they cannot reveal the new labelling rule. What did help was retraining with newly labelled records and removing outdated ones (about 82.6% to 98% with 1,800 records, measured on a held-out half of the drifted data).
- **Emerging class:** neither classifier detected any LOW record with the confidence threshold. The XAI classifier also rejected more known records by mistake (8.1% compared with 4.6%).

The value of XAI in this project is therefore in **explaining** the model's decisions, not in improving them.

## Limitations of XAI

1. **No new information.** The attribution values are derived from the same eight features and the original model, so the XAI classifier depends on that model and can inherit its mistakes.
2. **Extra cost.** Every new record must pass through the original model and SHAP before the XAI classifier can use it.
3. **Explanations depend on the method.** SHAP and LIME ranked `attack_vector` and `attack_complexity` very differently.
4. **Explanations are not causes.** They describe how the model behaves, not why a vulnerability is severe.
5. **Background data.** SHAP values depend on the sample used as background (100 training records here).

## Scope of These Results

The results come from one dataset, one random seed and simulated shifts. The target is defined by CVSS rules from the input features, which leaves very little room for improvement in the unshifted scenarios. The conclusion should not be generalized to other problems without further experiments.
