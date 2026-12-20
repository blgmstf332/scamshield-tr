"""V3 için ayrı phishing/dolandırıcılık değerlendirmesi (gerçek ve sentetik ayrı).

Bulwark real_sms'te net phishing yalnız 4 mesaj olduğu için phishing başarısını
ölçmek üzere, geliştirme kararlarında hiç kullanılmamış açık lisanslı (CC BY 4.0)
kaynaklardan katmanlar kurulur ve her biri AYRI raporlanır:

  P1  IMC25 Türkçe smishing, maskesiz       (gerçek, kullanıcı bildirimi)
  P2  IMC25 Türkçe smishing, 2+ maske        (gerçek; kritik sinyal kaybolmuş olabilir)
  P3  Bulwark real_sms + real_email fraud    (gerçek, bahis dışı)
  P4  Bulwark real_sms "ambiguous" fraud     (gerçek, çoğu yasa dışı bahis)
  P5  Bulwark hard_synthetic fraud           (sentetik, v2 insan kontrollü)
  N1  Bulwark real_sms legitimate (dev+test) (gerçek, yanlış alarm için)
  N2  Bulwark hard_synthetic legitimate      (sentetik zor negatifler)

Her mesaj için hem model etiketi (V3, kalibre) hem uygulamanın genel
değerlendirmesi (model + davranış sinyalleri, core.pipeline) kaydedilir.
Hiçbir eşik veya ayar bu sonuçlara göre seçilmez; yalnız raporlama içindir.

    python -m training.v4lite.eval_phishing --v3-pool "<v3_master_reviewed_pool.csv>"

Çıktı: reports/v4lite_eval/phishing_eval.csv (satır bazlı) ve phishing_eval.md (tablo).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modules.text_normalize_v4 import count_foreign_masks  # noqa: E402
from training.v4lite.common import DATA_DIR, RAW_DIR  # noqa: E402

OUT_DIR = ROOT / "reports" / "v4lite_eval"
DANGER = {"high_risk", "phishing"}
QUIET = {"normal", "promotion_likely"}

STRATA = {
    "P1": "IMC25 TR smishing, maskesiz (gerçek)",
    "P2": "IMC25 TR smishing, 2+ maske (gerçek)",
    "P3": "Bulwark gerçek fraud, bahis dışı",
    "P4": "Bulwark gerçek fraud, ambiguous (çoğu bahis)",
    "P5": "Bulwark hard_synthetic fraud (sentetik)",
    "N1": "Bulwark gerçek SMS, meşru",
    "N2": "Bulwark hard_synthetic, meşru (sentetik)",
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"UYARI: bulunamadı, atlanıyor: {path}", file=sys.stderr)
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def collect() -> pd.DataFrame:
    parts = []
    imc = _csv(RAW_DIR / "imc25" / "final_dataset_output.csv")
    if not imc.empty:
        imc = imc[(imc["language"] == "Turkish") & (imc["scam_type"] != "spam")]
        masks = imc["text"].map(count_foreign_masks)
        parts.append(pd.DataFrame({"text": imc["text"], "expected": "phishing",
                                   "stratum": ["P2" if m >= 2 else "P1" for m in masks]}))
    ev = DATA_DIR / "eval"
    for split in ("dev", "test"):
        df = _csv(ev / f"bulwark_real_sms_{split}.csv")
        if not df.empty:
            parts.append(pd.DataFrame({"text": df["text"], "expected": df["expected"],
                                       "stratum": df["expected"].map({"phishing": "P3", "normal": "N1"})}))
    amb = _csv(ev / "bulwark_real_sms_ambiguous.csv")
    if not amb.empty:
        amb = amb[amb["expected"] == "phishing"]
        parts.append(pd.DataFrame({"text": amb["text"], "expected": "phishing", "stratum": "P4"}))
    hard = _csv(ev / "bulwark_hard_sets.csv")
    if not hard.empty:
        syn = hard["subset"].str.startswith("hard_synthetic")
        real = hard["subset"].str.startswith("real_")
        st = pd.Series("", index=hard.index)
        st[syn & (hard["expected"] == "phishing")] = "P5"
        st[syn & (hard["expected"] == "normal")] = "N2"
        st[real & (hard["expected"] == "phishing")] = "P3"
        parts.append(pd.DataFrame({"text": hard["text"], "expected": hard["expected"], "stratum": st}))
    if not parts:
        raise SystemExit("Hiç veri bulunamadı. Önce fetch_open_data ve build_pool çalıştırın.")
    df = pd.concat(parts, ignore_index=True)
    df = df[df["stratum"].isin(STRATA) & (df["text"].str.strip() != "")]
    return df.drop_duplicates(subset=["text", "stratum"]).reset_index(drop=True)


def flag_v3_seen(df: pd.DataFrame, pool_path: Path, thr: float = 0.85) -> pd.Series:
    """V3 dönemi havuzunda çok benzeri (char TF-IDF kosinüs >= thr) olan mesajlar."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel
    from training.v4lite.build_pool import TEXT_COLS, _pick, _read_csv
    pool = _read_csv(pool_path)
    col = _pick(pool.columns, TEXT_COLS)
    if not col:
        raise SystemExit(f"{pool_path}: metin sütunu yok.")
    ptexts = pool[col].astype(str).str.lower().tolist()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(ptexts)
    P = vec.transform(ptexts)
    Q = vec.transform(df["text"].str.lower())
    best = []
    for i in range(0, Q.shape[0], 256):
        best += linear_kernel(Q[i:i + 256], P).max(axis=1).tolist()
    return pd.Series([b >= thr for b in best], index=df.index)


def predict(df: pd.DataFrame, fake: bool) -> pd.DataFrame:
    from core.pipeline import analyze_text
    if fake:
        from scripts.smoke_test import fake_predictor as predictor
    else:
        from modules import berturk_v3
        predictor = berturk_v3.predict_text
    labels, verdicts, tops = [], [], []
    for t in df["text"]:
        r = analyze_text(t, predictor)
        labels.append(r.get("label"))
        verdicts.append(r.get("final_verdict"))
        probs = r.get("class_probabilities") or {}
        tops.append(max(probs.values()) if probs else None)
    out = df.copy()
    out["model_label"], out["final_verdict"], out["top_prob"] = labels, verdicts, tops
    return out


def summarize(df: pd.DataFrame) -> list[dict]:
    rows = []
    groups = [(s, df[df["stratum"] == s]) for s in STRATA]
    if "v3_seen_like" in df:
        groups += [(f"{s} (V3 havuzunda benzeri yok)", df[(df["stratum"] == s) & ~df["v3_seen_like"]])
                   for s in ("P1", "P2")]
    for name, g in groups:
        n = len(g)
        if n == 0:
            continue
        m = {
            "model: phishing": (g["model_label"] == "phishing").sum(),
            "model: phishing/spam": (g["model_label"] != "normal").sum(),
            "uygulama: tehlikeli": g["final_verdict"].isin(DANGER).sum(),
            "uygulama: herhangi uyarı": (~g["final_verdict"].isin(QUIET)).sum(),
        }
        row = {"katman": name, "açıklama": STRATA[name[:2]], "n": n}
        for k, v in m.items():
            lo, hi = wilson(int(v), n)
            row[k] = f"{v/n:.2f} ({int(v)}/{n}) [{lo:.2f}–{hi:.2f}]"
        rows.append(row)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v3-pool", type=Path, help="V3 dönemi havuzu (sızıntı kontrolü için)")
    ap.add_argument("--fake", action="store_true", help="modelsiz deneme")
    args = ap.parse_args(argv)

    df = collect()
    if args.v3_pool:
        df["v3_seen_like"] = flag_v3_seen(df, args.v3_pool)
    print("Katman sayıları:", df["stratum"].value_counts().sort_index().to_dict(), file=sys.stderr)
    df = predict(df, args.fake)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "phishing_eval.csv", index=False, encoding="utf-8")
    rows = summarize(df)
    cols = list(rows[0])
    table = "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                      + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows])
    note = ("P katmanlarında oran = yakalama (recall); N katmanlarında oran = yanlış alarm. "
            "Köşeli parantez: %95 Wilson güven aralığı. 'uygulama' = model + davranış sinyalleri "
            "(final_verdict); 'herhangi uyarı' = normal/olası promosyon dışındaki her sonuç (Belirsiz dahil).")
    (OUT_DIR / "phishing_eval.md").write_text(table + "\n\n" + note + "\n", encoding="utf-8")
    print(table)
    print("\n" + note)
    print(f"\nÇıktı: {OUT_DIR / 'phishing_eval.csv'} ve .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
