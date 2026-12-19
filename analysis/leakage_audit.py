"""
Target-leakage audit: how much of the CN/MCI/AD signal is already in the
diagnosis-defining clinical scores (MMSE, CDR), without any MRI?

Reads the multimodal table read-only and writes an aggregate report
(no subject identifiers) to analysis/results/.
Usage:  python analysis/leakage_audit.py <path/to/multimodal_ready.csv>
"""
import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, KFold, cross_val_predict, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

SRC = sys.argv[1]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

def md(d, index=True):
    d = d.reset_index() if index else d
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(out)

lines = []
def say(s=""):
    print(s); lines.append(s)

df = pd.read_csv(SRC, low_memory=False)
df.columns = df.columns.str.lower().str.strip()
# same labelling as the training code: EMCI -> MCI
df["research_group"] = df["research_group"].replace({"EMCI": "MCI"})
df = df[df.research_group.isin(["CN", "MCI", "AD"])].reset_index(drop=True)
y = df.research_group.map({"CN": 0, "MCI": 1, "AD": 2}).values
NAMES = ["CN", "MCI", "AD"]

# same feature selection as the training code
X_all = df.drop(columns=["subject_id", "visit", "research_group", "label", "subject_id_npy"], errors="ignore")
X_all = X_all.select_dtypes(include=[np.number])
mmse = [c for c in X_all.columns if c.startswith(("mm", "word"))]
cdr = [c for c in X_all.columns if c.startswith("cd")]
other = [c for c in X_all.columns if c not in mmse + cdr]

say("# MMSE / CDR target-leakage audit")
say(f"\nData: May-2025 multimodal table — n = {len(df)} subjects "
    f"(CN {sum(y==0)}, MCI {sum(y==1)}, AD {sum(y==2)})")
say(f"\nNumeric features fed to the model: **{X_all.shape[1]}** — MMSE family {len(mmse)}, CDR family {len(cdr)}, "
    f"other {len(other)} ({', '.join(other)}).")
say(f"Share of MMSE+CDR features: **{(len(mmse)+len(cdr))/X_all.shape[1]:.1%}**")

# ---------- 1. Tani gruplari skorlarla nasil ayriliyor ----------
say("\n## 1. CDR global vs. diagnostic group")
ct = pd.crosstab(df.cdglobal, df.research_group)[NAMES]
say("\n" + md(ct))
say("\n## 2. MMSE total score by group")
say("\n" + md(df.groupby("research_group").mmscore.describe()[["count", "min", "25%", "50%", "75%", "max"]].loc[NAMES].round(1)))

# ---------- 3. No learning: a one-line CDR rule ----------
rule = np.select([df.cdglobal == 0, df.cdglobal == 0.5, df.cdglobal >= 1], [0, 1, 2], default=1)
say("\n## 3. No learning at all: a one-line rule")
say("Rule: CDR=0 → CN, CDR=0.5 → MCI, CDR≥1 → AD")
say(f"\n- Accuracy: **{accuracy_score(y, rule):.1%}**, macro-F1: {f1_score(y, rule, average='macro'):.3f}")
say("- Confusion matrix (rows = true, columns = predicted):")
say("\n" + md(pd.DataFrame(confusion_matrix(y, rule), index=NAMES, columns=NAMES)))

# ---------- 4. Feature sets x models, NO MRI ----------
sets = {
    "Dummy (majority class)": None,
    "CDR global only": ["cdglobal"],
    "CDR-SB only": ["cdrsb"],
    "MMSE total only": ["mmscore"],
    "CDR global + MMSE total": ["cdglobal", "mmscore"],
    "CDR family (8)": cdr,
    "MMSE family (25)": mmse,
    "MMSE+CDR items, totals removed": [c for c in mmse + cdr if c not in ("cdglobal", "cdrsb", "mmscore")],
    "All 36 features (as in the model)": list(X_all.columns),
    "Excluding MMSE/CDR (age, MRI_acquired, field strength)": other,
}
models = {
    "LogReg": lambda: LogisticRegression(max_iter=5000, class_weight="balanced"),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0, n_jobs=-1),
}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

say("\n## 4. Classification WITHOUT any MRI")
say("Repeated stratified CV (5 folds x 10 repeats). Imputer and scaler are fit on the training fold only. "
    "Mean ± std.\n")
rows = []
for sname, cols in sets.items():
    for mname, mk in models.items():
        if cols is None:
            if mname != "LogReg": continue
            est, X = DummyClassifier(strategy="most_frequent"), np.zeros((len(y), 1))
        else:
            est = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), mk())
            X = X_all[cols].values
        acc, mf1, f1c = [], [], []
        for tr, te in cv.split(X, y):
            est.fit(X[tr], y[tr]); p = est.predict(X[te])
            acc.append(accuracy_score(y[te], p)); mf1.append(f1_score(y[te], p, average="macro"))
            f1c.append(f1_score(y[te], p, average=None, labels=[0, 1, 2], zero_division=0))
        f1c = np.mean(f1c, axis=0)
        rows.append({"Feature set": sname, "Model": "—" if cols is None else mname,
                     "Accuracy": f"{np.mean(acc):.3f} ± {np.std(acc):.3f}",
                     "Macro-F1": f"{np.mean(mf1):.3f} ± {np.std(mf1):.3f}",
                     "F1 CN": f"{f1c[0]:.2f}", "F1 MCI": f"{f1c[1]:.2f}", "F1 AD": f"{f1c[2]:.2f}"})
        print(".", end="", flush=True)
print()
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "tabular_baselines.csv"), index=False, encoding="utf-8-sig")
say(md(res, index=False))
say("\nFor reference, the multimodal model (MRI + the same 36 features) reached 0.96 hold-out accuracy.")

# ---------- 5. Toplamlar cikarilsa da geri kurulabiliyor mu? ----------
say("\n## 5. Can the totals be reconstructed from the item scores?")
kf = KFold(5, shuffle=True, random_state=0)
for target, feats in [("cdglobal", [c for c in cdr if c not in ("cdglobal", "cdrsb")]),
                      ("mmscore", [c for c in mmse if c != "mmscore"])]:
    d = df[[target] + feats].dropna()
    r2 = cross_val_score(make_pipeline(StandardScaler(), LinearRegression()), d[feats], d[target], cv=kf, scoring="r2")
    say(f"- `{target}` ← {len(feats)} items, linear regression CV R² = **{r2.mean():.3f}**")
say("\nHigh R² means dropping only the total columns is not enough: the model can rebuild them from the items.")

with open(os.path.join(OUT, "leakage_audit.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\nReport:", os.path.join(OUT, "leakage_audit.md"))
