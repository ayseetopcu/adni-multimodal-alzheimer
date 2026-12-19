"""Loading the multimodal table and MRI volumes."""
import os

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import zoom
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from . import config


def resize_volume(img, target_shape=config.VOLUME_SHAPE):
    factors = [t / s for s, t in zip(img.shape, target_shape)]
    return zoom(img, factors, order=1)


def load_tabular(csv_path=config.MULTIMODAL_CSV, npy_dir=config.NPY_DIR):
    """Returns (X_scaled, y, subject_npy_ids, feature_names).

    Every remaining numeric column is used as a clinical feature, as in the
    reported experiments. Missing values are mean-imputed and features are
    standardized on the full dataset before splitting (see README,
    "Known limitations").
    """
    df = pd.read_csv(csv_path)
    df["subject_id"] = df["subject_id"].astype(str).str.strip()
    df["subject_id_npy"] = "ADNI_" + df["subject_id"]

    # keep subjects that have a preprocessed MRI volume
    has_mri = df["subject_id_npy"].apply(lambda s: os.path.exists(os.path.join(npy_dir, f"{s}.npy")))
    df = df[has_mri].reset_index(drop=True)

    df["label"] = df["research_group"].replace({"EMCI": "MCI"}).map(config.LABEL_MAP)
    df = df.dropna(subset=["label"])

    X = df.drop(columns=["subject_id", "visit", "research_group", "label", "subject_id_npy"], errors="ignore")
    X = X.select_dtypes(include=[np.number])
    X = X.fillna(X.mean())
    X_scaled = StandardScaler().fit_transform(X)

    y = df["label"].astype(int).values
    return X_scaled, y, df["subject_id_npy"].tolist(), list(X.columns)


class MRITabularDataset(Dataset):
    def __init__(self, ids, tabular, labels, npy_dir=config.NPY_DIR):
        self.ids, self.tabular, self.labels, self.npy_dir = ids, tabular, labels, npy_dir

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        volume = np.load(os.path.join(self.npy_dir, f"{self.ids[idx]}.npy")).astype(np.float32)
        volume = np.ascontiguousarray(resize_volume(volume))
        return (
            torch.tensor(volume).unsqueeze(0),                         # [1, D, H, W]
            torch.tensor(self.tabular[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )
