"""Kısayol (shortcut) kontrolü: model eğitmeden önce çalıştırılır.

1) Yalnız uzunluk özelliğiyle karar ağacı -> sınıf tahmini (macro-F1).
   Handoff 8.4: < 0.50 hedef, > 0.55 ise uzunluk dengelenmeden eğitim DURUR.
2) Yüzey özellikleriyle (uzunluk, rakam/büyük harf/noktalama oranı, URL...)
   KAYNAK tahmini: çoğunluk sınıfından çok yüksekse kaynak stili öğrenilebilir.

Değerlendirme şablon gruplu (StratifiedGroupKFold), yani aynı şablon hem
eğitim hem test katmanında olmaz.

    python -m training.v4lite.shortcut_check            # data/v4lite/train.csv + val_id.csv
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from training.v4lite.common import DATA_DIR

STOP_THRESHOLD = 0.55


def surface(df: pd.DataFrame) -> pd.DataFrame:
    t = df["TEXT"].astype(str)
    n = t.str.len().clip(lower=1)
    return pd.DataFrame({
        "len": n, "words": t.str.split().str.len(),
        "digit_ratio": t.str.count(r"\d") / n,
        "upper_ratio": t.str.count(r"[A-ZÇĞİÖŞÜ]") / n,
        "punct_ratio": t.str.count(r"[^\w\s]") / n,
        "tr_char_ratio": t.str.count(r"[çğıöşüÇĞİÖŞÜ]") / n,
        "has_url": df["TEXT_NORM"].str.contains(re.escape("[URL]")).astype(int),
        "emoji": t.str.count(r"[\U0001F300-\U0001FAFF]"),
    })


def grouped_cv_macro_f1(X, y, groups, folds=5, seed=42, depth=4):
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.tree import DecisionTreeClassifier

    y = np.asarray(y)
    scores = []
    for tr, te in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, y, groups):
        clf = DecisionTreeClassifier(max_depth=depth, class_weight="balanced", random_state=seed)
        clf.fit(X.iloc[tr], y[tr])
        scores.append(f1_score(y[te], clf.predict(X.iloc[te]), average="macro"))
    return float(np.mean(scores)), float(np.std(scores))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", default=[str(DATA_DIR / "train.csv"), str(DATA_DIR / "val_id.csv")])
    ap.add_argument("--out", default=str(DATA_DIR / "shortcut_report.json"))
    args = ap.parse_args(argv)

    df = pd.concat([pd.read_csv(p, dtype={"TEXT": str}) for p in args.data], ignore_index=True)
    feats = surface(df)
    groups = df["TEMPLATE_GROUP"]

    length_f1 = grouped_cv_macro_f1(feats[["len"]], df["LABEL_STR"], groups)
    surface_label_f1 = grouped_cv_macro_f1(feats, df["LABEL_STR"], groups)
    report = {
        "n": int(len(df)),
        "length_only_label_macro_f1": length_f1,
        "surface_label_macro_f1": surface_label_f1,
        "stop_threshold": STOP_THRESHOLD,
        "length_verdict": "DUR - uzunluğu dengele" if length_f1[0] > STOP_THRESHOLD else "devam",
    }
    src = df["SOURCE_NAME"]
    if src.nunique() > 1 and src.value_counts().min() >= 5:
        keep = src.isin(src.value_counts()[lambda s: s >= 5].index)
        report["surface_source_macro_f1"] = grouped_cv_macro_f1(feats[keep], src[keep], groups[keep])
        report["source_chance_macro_f1"] = round(1 / src[keep].nunique(), 3)
    lens = df.groupby("LABEL_STR")["TEXT"].apply(lambda s: s.str.len().describe()[["25%", "50%", "75%"]].tolist())
    report["char_len_quartiles_by_label"] = lens.to_dict()

    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 2 if length_f1[0] > STOP_THRESHOLD else 0


if __name__ == "__main__":
    raise SystemExit(main())
