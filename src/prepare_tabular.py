"""Builds the multimodal clinical table from ADNI downloads.

Two stages, matching how the dataset was assembled:

  may   (May 2025)  MMSE + CDR + MRI field strength + subject table
                    -> multimodal_ready.csv
  sep   (Sep 2025)  adds an additional AD cohort from new ADNI downloads
                    -> multimodal_ready_04Sep2025.csv

Usage:
  python -m src.prepare_tabular may --cleaned-dir <dir with *_mrili.csv>
  python -m src.prepare_tabular sep

Known issues in the "sep" stage are marked with KNOWN ISSUE and summarised in
the README ("Known limitations"). They are kept so that the code matches the
reported experiments.
"""
import argparse
import os

import pandas as pd

from . import config

MMSE_COLS = ["subject_id", "mmscore", "word1", "word2", "word3", "mmdate", "mmyear", "mmmonth",
             "mmday", "mmseason", "mmstate", "mmfloor", "mmarea", "mmcity", "mmhospit",
             "mmwatch", "mmpencil", "mmhand", "mmfold", "mmrepeat", "mmread", "mmwrite",
             "mmdraw", "word1dl", "word2dl", "word3dl"]          # columns >= 98% complete
CDR_COLS = ["subject_id", "cdglobal", "cdrsb", "cdmemory", "cdorient",
            "cdjudge", "cdcommun", "cdhome", "cdcare"]          # columns >= 99% complete

SEP_TABLES = ["ADAS", "CDR", "DXSUM", "Key_MRI", "MMSE", "MOCA", "My_Table", "NEUROBAT"]


def build_may(cleaned_dir, out_path):
    main = pd.read_csv(os.path.join(cleaned_dir, "All_Subjects_My_Table_15Mar2025.csv"))
    mmse = pd.read_csv(os.path.join(cleaned_dir, "MMSE_mrili.csv"))
    cdr = pd.read_csv(os.path.join(cleaned_dir, "CDR_mrili.csv"))
    mri = pd.read_csv(os.path.join(cleaned_dir, "MRI_Images_mrili.csv"))
    for df in (main, mmse, cdr, mri):
        df["subject_id"] = df["subject_id"].astype(str)

    # one row per subject; the first row is kept, which is not necessarily
    # the visit at which the MRI was acquired
    merged = (main.drop_duplicates("subject_id")
              .merge(mmse[MMSE_COLS].drop_duplicates("subject_id"), on="subject_id", how="inner")
              .merge(cdr[CDR_COLS].drop_duplicates("subject_id"), on="subject_id", how="inner")
              .merge(mri[["subject_id", "mri_field_str"]].drop_duplicates("subject_id"),
                     on="subject_id", how="inner"))
    merged.to_csv(out_path, index=False)
    print("Saved", out_path, merged.shape)


def build_sep(tables_dir, old_csv, subject_ids_txt, out_path):
    with open(subject_ids_txt) as f:
        available = [line.strip() for line in f]

    merged = None
    for name in SEP_TABLES:
        df = pd.read_csv(os.path.join(tables_dir, f"All_Subjects_{name}_04Sep2025.csv"), low_memory=False)
        df.columns = df.columns.str.lower().str.strip()
        id_col = next((c for c in df.columns if "subject" in c or "ptid" in c or "rid" in c), None)
        df = df[df[id_col].isin(available)]

        # KNOWN ISSUE: only columns containing "subject" are used as merge keys.
        # The clinical tables (ADAS, CDR, DXSUM, MMSE, MOCA, NEUROBAT) use PTID,
        # so they are skipped and the new subjects get no clinical values.
        key = next((c for c in df.columns if "subject" in c), None)
        if key is None:
            continue
        merged = df if merged is None else pd.merge(merged, df, on=key, how="outer")

    # KNOWN ISSUE: every subject of the new cohort is labelled AD without
    # checking the visit-level diagnosis in DXSUM.
    merged["research_group"] = "AD"
    merged["subject_id"] = merged["subject_id"].astype(str).str.strip()

    old = pd.read_csv(old_csv, low_memory=False)
    old.columns = old.columns.str.lower().str.strip()
    new = merged[[c for c in old.columns if c in merged.columns]]

    final = pd.concat([old, new], ignore_index=True).drop_duplicates(subset=["subject_id"], keep="last")
    final["research_group"] = final["research_group"].replace({"EMCI": "MCI"})
    final.to_csv(out_path, index=False)
    print("Saved", out_path)
    print(final["research_group"].value_counts(dropna=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["may", "sep"])
    ap.add_argument("--cleaned-dir", default=os.path.join(config.DATA_DIR, "temizlenmis"))
    args = ap.parse_args()
    if args.stage == "may":
        build_may(args.cleaned_dir, config.OLD_MULTIMODAL_CSV)
    else:
        build_sep(config.TABLES_DIR, config.OLD_MULTIMODAL_CSV, config.SUBJECT_IDS_TXT, config.MULTIMODAL_CSV)


if __name__ == "__main__":
    main()
