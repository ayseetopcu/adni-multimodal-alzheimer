"""Paths and hyperparameters.

ADNI data cannot be redistributed, so nothing under DATA_DIR is part of this
repository. Point ADNI_DATA_DIR at your own copy (see README, "Data").
"""
import os

DATA_DIR = os.environ.get("ADNI_DATA_DIR", "data")

# Multimodal table produced by src/prepare_tabular.py
MULTIMODAL_CSV = os.path.join(DATA_DIR, "multimodal_ready_04Sep2025.csv")
# One preprocessed MRI volume per subject: ADNI_<subject_id>.npy
NPY_DIR = os.path.join(DATA_DIR, "converted_npy")

# Raw ADNI download locations used by src/prepare_tabular.py
TABLES_DIR = os.path.join(DATA_DIR, "Tables_04Sep2025")
OLD_MULTIMODAL_CSV = os.path.join(DATA_DIR, "multimodal_ready.csv")
SUBJECT_IDS_TXT = os.path.join(DATA_DIR, "subject_ids.txt")

CLASSES = ["CN", "MCI", "AD"]
LABEL_MAP = {"CN": 0, "MCI": 1, "AD": 2}

# Hyperparameters as used for the reported experiments
VOLUME_SHAPE = (64, 64, 64)
BATCH_SIZE = 8
LR = 5e-4
MAX_EPOCHS = 50
EARLY_STOP_PATIENCE = 5
LR_PATIENCE = 3
TEST_SIZE = 0.2
SEED = 42

CV_FOLDS = 5
CV_EPOCHS = 10
