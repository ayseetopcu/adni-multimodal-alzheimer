# Multimodal Alzheimer's Disease Classification on ADNI (3D MRI + Clinical Data)

A PyTorch pipeline that classifies subjects as **cognitively normal (CN)**, **mild cognitive impairment (MCI)** or **Alzheimer's disease (AD)** by fusing 3D structural MRI volumes with clinical and cognitive assessments from the [Alzheimer's Disease Neuroimaging Initiative (ADNI)](https://adni.loni.usc.edu/).

The repository also contains a **leakage audit** of the pipeline. It shows that the headline accuracy is not yet a valid estimate of what the MRI branch contributes. See [Known limitations](#known-limitations) and [`analysis/`](analysis/).

> **Status:** research prototype from my undergraduate thesis (2025). The modelling code is kept exactly as it was used for the experiments; known issues are marked in the code with `KNOWN ISSUE` / `NOTE` and listed below.

## Architecture

```
3D MRI volume (1×64×64×64)                     Clinical features (36)
        │                                              │
  Patchify stem  Conv3d k4 s4 → BN → GELU         Linear 36→64 → ReLU
        │                                         Linear 64→64
  ConvNeXt-style block ×2                              │
  (7×7×7 depthwise conv → LayerNorm →                  │
   pointwise MLP ×4 → GELU)                            │
        │                                              │
  Global average pool → 32-d                       64-d
        └──────────────── concat (96-d) ───────────────┘
                              │
                  Linear 96→64 → ReLU → Linear 64→3
```

- **MRI branch:** a 3D adaptation of the ConvNeXt block (depthwise 7×7×7 convolution, LayerNorm, inverted-bottleneck MLP).
- **Clinical branch:** an MLP over standardized MMSE items, CDR ratings, age and scanner field strength.
- **Fusion:** feature-level concatenation, followed by a small classification head.
- **Class imbalance:** inverse-frequency class weights in the cross-entropy loss. Oversampling was not used, because synthetic MRI volumes would have no matching clinical records.

## Pipeline

| Step | Where |
|---|---|
| DICOM → NumPy volumes (pydicom, OpenCV), 128×128 in-plane, [0, 1] intensity normalization | run separately, not included |
| Clinical table assembly (MMSE, CDR, MRI metadata) | [`src/prepare_tabular.py`](src/prepare_tabular.py) |
| Dataset, resampling to 64³, feature standardization | [`src/data.py`](src/data.py) |
| Model | [`src/model.py`](src/model.py) |
| Stratified 80/20 hold-out training with early stopping | [`src/train.py`](src/train.py) |
| Stratified 5-fold cross-validation | [`src/cross_validate.py`](src/cross_validate.py) |
| Target-leakage audit | [`analysis/leakage_audit.py`](analysis/leakage_audit.py) |

## Data

ADNI data **cannot be redistributed** under the ADNI Data Use Agreement, so no images, tables, subject identifiers or trained weights are included in this repository. To reproduce:

1. Apply for access at <https://adni.loni.usc.edu/>.
2. Download the MRI scans and the clinical tables (MMSE, CDR, DXSUM, MRI metadata).
3. Place them under a data directory and set `ADNI_DATA_DIR` (see [`src/config.py`](src/config.py) for the expected file names).

## Usage

```bash
pip install -r requirements.txt
export ADNI_DATA_DIR=/path/to/adni          # Windows: set ADNI_DATA_DIR=...

python -m src.prepare_tabular may --cleaned-dir $ADNI_DATA_DIR/temizlenmis
python -m src.prepare_tabular sep
python -m src.train
python -m src.cross_validate
python analysis/leakage_audit.py $ADNI_DATA_DIR/multimodal_ready.csv
```

## Leakage audit

ADNI assigns the CN / MCI / AD groups largely by MMSE and CDR thresholds, and these same scores are inputs to the model. To measure how much this matters, I trained simple classifiers on the clinical table alone, **with no MRI at all**, on the 369-subject May-2025 dataset. Full report: [`analysis/results/leakage_audit.md`](analysis/results/leakage_audit.md).

| Input (no MRI) | Accuracy | Macro-F1 |
|---|---|---|
| Majority-class baseline | 0.634 | 0.259 |
| One-line rule on CDR global (no learning) | 0.930 | 0.766 |
| CDR family (8 features), random forest | 0.935 ± 0.023 | 0.850 ± 0.054 |
| All 36 clinical features, random forest | 0.947 ± 0.020 | 0.863 ± 0.066 |
| Age, scanner field strength only | 0.516 ± 0.053 | 0.349 ± 0.048 |

**Takeaway:** the clinical inputs alone reach ~93–95% accuracy. The multimodal model's ~96% hold-out accuracy therefore says little about what the MRI encoder learned. Dropping only the total scores does not fix this: the CDR global and MMSE totals can be rebuilt from their item scores (CV R² ≈ 0.84 and 0.81).

## Known limitations

These were found by auditing the code after the experiments. They are documented here rather than silently fixed, so the code matches the reported runs.

1. **Target leakage / diagnostic circularity.** MMSE and CDR, which define the ADNI diagnostic groups, are model inputs (33 of 36 clinical features). See the audit above.
2. **Clinical tables skipped in the September-2025 merge.** `prepare_tabular.py sep` merges only on columns containing `subject`, but the ADNI clinical tables are keyed by `PTID`. The added subjects therefore have no clinical values, which are then mean-imputed. This gives every one of them an identical "all-mean" feature vector that a model can use to recognise the cohort.
3. **Unverified cohort labels.** The whole September-2025 cohort is labelled AD without checking the visit-level diagnosis in `DXSUM`.
4. **Test set used for model selection.** Early stopping and learning-rate scheduling monitor the hold-out test set, which makes the test estimate optimistic.
5. **Best-weights restore.** `model.state_dict()` is stored by reference, so the restored "best" model is actually the last epoch.
6. **Preprocessing before the split.** Mean imputation and `StandardScaler` are fit on the full dataset before splitting.
7. **Visit alignment.** Clinical rows are de-duplicated per subject (first row kept), not matched to the MRI acquisition visit.
8. **Architecture naming.** The blocks are ConvNeXt-inspired and lack the residual connection, layer scale and stochastic depth of the original design.
9. **Inconsistent CV protocol.** Cross-validation uses no class weights and a fixed 10-epoch budget, unlike the hold-out run.

## Next steps

- Rebuild the merge on `PTID` + visit code and take labels from `DXSUM` at the MRI visit.
- Use a separate validation split (nested CV) and fit preprocessing inside each fold.
- Run ablations on identical splits: MRI-only, clinical-only, and MRI + clinical with the MMSE/CDR families removed.
- Add residual connections to the 3D ConvNeXt blocks and compare.

## Acknowledgements

Data used in this project were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database (adni.loni.usc.edu).
