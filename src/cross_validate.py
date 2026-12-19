"""Stratified 5-fold cross-validation.

Usage:  python -m src.cross_validate
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from . import config
from .data import MRITabularDataset, load_tabular
from .model import ConvNeXtFusionModel
from .train import evaluate


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y, ids, _ = load_tabular()
    kfold = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)

    reports = []
    for fold, (tr, te) in enumerate(kfold.split(X, y), start=1):
        print(f"\n===== Fold {fold} =====")
        train_loader = DataLoader(MRITabularDataset([ids[i] for i in tr], X[tr], y[tr]),
                                  batch_size=config.BATCH_SIZE, shuffle=True)
        test_loader = DataLoader(MRITabularDataset([ids[i] for i in te], X[te], y[te]),
                                 batch_size=config.BATCH_SIZE)

        model = ConvNeXtFusionModel(tabular_dim=X.shape[1]).to(device)
        # NOTE: no class weights and a fixed epoch budget here, unlike src/train.py
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)

        for epoch in range(config.CV_EPOCHS):
            model.train()
            total = 0.0
            for mri, tab, label in train_loader:
                mri, tab, label = mri.to(device), tab.to(device), label.to(device)
                optimizer.zero_grad()
                loss = criterion(model(mri, tab), label)
                loss.backward()
                optimizer.step()
                total += loss.item()
            print(f"Epoch {epoch + 1} | loss {total / len(train_loader):.4f}")

        y_true, y_pred = evaluate(model, test_loader, device)
        print(classification_report(y_true, y_pred, target_names=config.CLASSES, digits=4))
        reports.append(classification_report(y_true, y_pred, target_names=config.CLASSES,
                                             digits=4, output_dict=True))

    for k in ("precision", "recall", "f1-score"):
        print(f"Mean weighted {k}: {np.mean([r['weighted avg'][k] for r in reports]):.4f}")


if __name__ == "__main__":
    main()
