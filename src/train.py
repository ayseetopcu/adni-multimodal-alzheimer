"""Stratified 80/20 hold-out training and evaluation.

Usage:  python -m src.train
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

from . import config
from .data import MRITabularDataset, load_tabular
from .model import ConvNeXtFusionModel


def evaluate(model, loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for mri, tab, y in loader:
            out = model(mri.to(device), tab.to(device))
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(y.numpy())
    return np.array(labels), np.array(preds)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y, ids, feats = load_tabular()
    print(f"Subjects: {len(y)} | clinical features: {len(feats)}")

    tr_ids, te_ids, tr_X, te_X, y_tr, y_te = train_test_split(
        ids, X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED)
    train_loader = DataLoader(MRITabularDataset(tr_ids, tr_X, y_tr), batch_size=config.BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(MRITabularDataset(te_ids, te_X, y_te), batch_size=config.BATCH_SIZE)

    model = ConvNeXtFusionModel(tabular_dim=X.shape[1]).to(device)
    w = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    optimizer = optim.Adam(model.parameters(), lr=config.LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=config.LR_PATIENCE)

    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(config.MAX_EPOCHS):
        model.train()
        train_loss = 0.0
        for mri, tab, label in train_loader:
            mri, tab, label = mri.to(device), tab.to(device), label.to(device)
            optimizer.zero_grad()
            loss = criterion(model(mri, tab), label)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # NOTE: the held-out test set doubles as the validation set for LR
        # scheduling and early stopping, as in the reported experiments.
        # This makes the test estimate optimistic (README, "Known limitations").
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for mri, tab, label in test_loader:
                mri, tab, label = mri.to(device), tab.to(device), label.to(device)
                val_loss += criterion(model(mri, tab), label).item()
        val_loss /= len(test_loader)
        scheduler.step(val_loss)
        print(f"Epoch {epoch + 1:02d} | train {train_loss / len(train_loader):.4f} | val {val_loss:.4f}")

        if val_loss < best_loss:
            # NOTE: state_dict() returns live references, not a copy, so the
            # "best" weights restored below are in fact the last epoch's weights.
            # Kept to match the reported experiments; the fix is
            # copy.deepcopy(model.state_dict()).
            best_loss, best_state, bad_epochs = val_loss, model.state_dict(), 0
        else:
            bad_epochs += 1
            if bad_epochs >= config.EARLY_STOP_PATIENCE:
                print("Early stopping.")
                break

    model.load_state_dict(best_state)
    y_true, y_pred = evaluate(model, test_loader, device)
    print(classification_report(y_true, y_pred, target_names=config.CLASSES, digits=4))
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()
