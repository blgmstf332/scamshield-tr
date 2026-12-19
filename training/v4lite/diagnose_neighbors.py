"""Bir modelin kaçırdığı mesajlara eğitim havuzunda en çok benzeyen kayıtları bulur.

Amaç: "kısa phishing neden spam'e kayıyor?" sorusunu veriyle göstermek. Kaçırılan
her mesaj için havuzdaki en yakın k kaydın etiketine ve kaynağına bakılır.

    python -m training.v4lite.diagnose_neighbors \
        --errors reports/v4lite_eval/v4l_warm_s42_diagnostic_cases.csv \
        --expected phishing --predicted spam

Çıktı: reports/v4lite_eval/neighbors_<ad>.csv (her hata için komşular) ve konsolda
komşu etiket/kaynak dağılımı.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from training.v4lite.common import DATA_DIR, ROOT, normalize_v4, template_key


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--errors", required=True, help="eval_external satır CSV'si")
    ap.add_argument("--expected", default="phishing")
    ap.add_argument("--predicted", default="spam")
    ap.add_argument("--pool", default=str(DATA_DIR / "train.csv"))
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args(argv)

    from sklearn.feature_extraction.text import TfidfVectorizer

    ev = pd.read_csv(args.errors, dtype=str, keep_default_na=False)
    err = ev[(ev["expected"] == args.expected) & (ev["predicted"] == args.predicted)].reset_index(drop=True)
    if err.empty:
        print("Bu türde hata yok.")
        return 0
    pool = pd.read_csv(args.pool, dtype=str, keep_default_na=False)
    pkeys = pool["TEXT_NORM"].where(pool["TEXT_NORM"] != "", pool["TEXT"].map(normalize_v4)).map(template_key)
    ekeys = err["text"].map(lambda t: template_key(normalize_v4(t)))

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, dtype=np.float32)
    P = vec.fit_transform(pkeys)
    E = vec.transform(ekeys)
    sims = (E @ P.T).toarray()

    rows, label_counts, source_counts, majority = [], Counter(), Counter(), Counter()
    for i in range(len(err)):
        top = np.argsort(-sims[i])[:args.k]
        labs = [pool.at[j, "LABEL_STR"] for j in top]
        majority[Counter(labs).most_common(1)[0][0]] += 1
        for rank, j in enumerate(top, 1):
            label_counts[pool.at[j, "LABEL_STR"]] += 1
            source_counts[(pool.at[j, "SOURCE_NAME"], pool.at[j, "LABEL_STR"])] += 1
            rows.append({"error_id": err.at[i, "id"], "error_text": err.at[i, "text"], "rank": rank,
                         "similarity": round(float(sims[i, j]), 3), "neighbor_label": pool.at[j, "LABEL_STR"],
                         "neighbor_source": pool.at[j, "SOURCE_NAME"],
                         "neighbor_verification": pool.at[j, "VERIFICATION_STATUS"],
                         "neighbor_text": pool.at[j, "TEXT"]})

    out = ROOT / "reports" / "v4lite_eval" / f"neighbors_{Path(args.errors).stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
    n = len(err)
    print(f"{n} hata ({args.expected} -> {args.predicted}), her biri için en yakın {args.k} eğitim kaydı:")
    print("  Komşu etiket dağılımı:", dict(label_counts))
    print("  Komşuların çoğunluk etiketi (hata başına):", dict(majority))
    print("  En sık kaynak x etiket:")
    for (src, lab), c in source_counts.most_common(8):
        print(f"    {src:28s} {lab:9s} {c}")
    print(f"Ayrıntı: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
