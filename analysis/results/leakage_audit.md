# MMSE / CDR target-leakage audit

Data: May-2025 multimodal table — n = 369 subjects (CN 234, MCI 110, AD 25)

Numeric features fed to the model: **36** — MMSE family 25, CDR family 8, other 3 (mri_acquired, subject_age, mri_field_str).
Share of MMSE+CDR features: **91.7%**

## 1. CDR global vs. diagnostic group

| cdglobal | CN | MCI | AD |
|---|---|---|---|
| 0.0 | 231 | 4 | 0 |
| 0.5 | 3 | 105 | 18 |
| 1.0 | 0 | 1 | 7 |

## 2. MMSE total score by group

| research_group | count | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|
| CN | 234.0 | 24.0 | 28.2 | 29.0 | 30.0 | 30.0 |
| MCI | 110.0 | 19.0 | 26.0 | 28.0 | 29.0 | 30.0 |
| AD | 25.0 | 18.0 | 21.0 | 23.0 | 24.0 | 28.0 |

## 3. No learning at all: a one-line rule
Rule: CDR=0 → CN, CDR=0.5 → MCI, CDR≥1 → AD

- Accuracy: **93.0%**, macro-F1: 0.766
- Confusion matrix (rows = true, columns = predicted):

| index | CN | MCI | AD |
|---|---|---|---|
| CN | 231 | 3 | 0 |
| MCI | 4 | 105 | 1 |
| AD | 0 | 18 | 7 |

## 4. Classification WITHOUT any MRI
Repeated stratified CV (5 folds x 10 repeats). Imputer and scaler are fit on the training fold only. Mean ± std.

| Feature set | Model | Accuracy | Macro-F1 | F1 CN | F1 MCI | F1 AD |
|---|---|---|---|---|---|---|
| Dummy (majority class) | — | 0.634 ± 0.002 | 0.259 ± 0.001 | 0.78 | 0.00 | 0.00 |
| CDR global only | LogReg | 0.930 ± 0.020 | 0.756 ± 0.092 | 0.99 | 0.89 | 0.39 |
| CDR global only | RandomForest | 0.930 ± 0.020 | 0.756 ± 0.092 | 0.99 | 0.89 | 0.39 |
| CDR-SB only | LogReg | 0.874 ± 0.032 | 0.799 ± 0.055 | 0.95 | 0.79 | 0.66 |
| CDR-SB only | RandomForest | 0.887 ± 0.030 | 0.816 ± 0.053 | 0.95 | 0.82 | 0.68 |
| MMSE total only | LogReg | 0.662 ± 0.052 | 0.598 ± 0.062 | 0.78 | 0.45 | 0.57 |
| MMSE total only | RandomForest | 0.675 ± 0.051 | 0.621 ± 0.067 | 0.78 | 0.48 | 0.60 |
| CDR global + MMSE total | LogReg | 0.912 ± 0.029 | 0.817 ± 0.059 | 0.99 | 0.84 | 0.63 |
| CDR global + MMSE total | RandomForest | 0.916 ± 0.022 | 0.803 ± 0.062 | 0.99 | 0.85 | 0.57 |
| CDR family (8) | LogReg | 0.924 ± 0.025 | 0.839 ± 0.050 | 0.99 | 0.86 | 0.67 |
| CDR family (8) | RandomForest | 0.935 ± 0.023 | 0.850 ± 0.054 | 0.98 | 0.89 | 0.68 |
| MMSE family (25) | LogReg | 0.645 ± 0.038 | 0.565 ± 0.053 | 0.77 | 0.41 | 0.51 |
| MMSE family (25) | RandomForest | 0.698 ± 0.044 | 0.579 ± 0.069 | 0.81 | 0.46 | 0.46 |
| MMSE+CDR items, totals removed | LogReg | 0.932 ± 0.028 | 0.851 ± 0.057 | 0.98 | 0.88 | 0.69 |
| MMSE+CDR items, totals removed | RandomForest | 0.936 ± 0.023 | 0.844 ± 0.063 | 0.98 | 0.90 | 0.66 |
| All 36 features (as in the model) | LogReg | 0.928 ± 0.027 | 0.849 ± 0.064 | 0.98 | 0.88 | 0.69 |
| All 36 features (as in the model) | RandomForest | 0.947 ± 0.020 | 0.863 ± 0.066 | 0.99 | 0.91 | 0.69 |
| Excluding MMSE/CDR (age, MRI_acquired, field strength) | LogReg | 0.447 ± 0.044 | 0.317 ± 0.037 | 0.66 | 0.14 | 0.14 |
| Excluding MMSE/CDR (age, MRI_acquired, field strength) | RandomForest | 0.516 ± 0.053 | 0.349 ± 0.048 | 0.65 | 0.34 | 0.05 |

For reference, the multimodal model (MRI + the same 36 features) reached 0.96 hold-out accuracy.

## 5. Can the totals be reconstructed from the item scores?
- `cdglobal` ← 6 items, linear regression CV R² = **0.840**
- `mmscore` ← 24 items, linear regression CV R² = **0.805**

High R² means dropping only the total columns is not enough: the model can rebuild them from the items.
