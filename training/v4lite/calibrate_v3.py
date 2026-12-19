"""V3 modeli için sıcaklık ölçekleme (temperature scaling) ve "Belirsiz" eşik tablosu.

    python -m training.v4lite.calibrate_v3

Sıcaklık T, GELİŞTİRME setlerinde (Bulwark real_sms dev + tests/data/diagnostic_cases.csv)
NLL'yi en aza indiren değer olarak seçilir. Challenge seti yalnız kontrol için ölçülür.
Bulwark test seti KULLANILMAZ.

Çıktı: modules/calibration/berturk_v3.json (git'te tutulur; uygulama bunu okur).
T etiketi (argmax) değiştirmez; yalnız skorları ve dolayısıyla "Belirsiz" kararını etkiler.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

from training.v4lite.calibrate import fit_temperature, nll, softmax
from training.v4lite.common import CLASS_TO_ID, DATA_DIR, ROOT, file_sha256
from training.v4lite.eval_external import load_cases
from training.v4lite.metrics import ece

DEV_SETS = [DATA_DIR / "eval" / "bulwark_real_sms_dev.csv", ROOT / "tests" / "data" / "diagnostic_cases.csv"]


def v3_logits(texts: list[str]) -> np.ndarray:
    import torch

    from modules import berturk_v3

    berturk_v3.USE_PHISHING_MULTIPLIER = False
    berturk_v3.load_model.cache_clear()
    tok, model, _mult, max_len = berturk_v3.load_model()
    out = []
    with torch.inference_mode():
        for t in texts:
            inputs = tok(berturk_v3.preprocess_text(t), return_tensors="pt", truncation=True,
                         max_length=max_len).to(berturk_v3.DEVICE)
            out.append(model(**inputs).logits.float()[0].cpu().numpy())
    return np.array(out)


def uncertainty_table(probs, y, tops=(0.45, 0.5, 0.55, 0.6, 0.7, 0.8), margins=(0.1, 0.2, 0.3)):
    srt = np.sort(probs, 1)
    top, margin = srt[:, -1], srt[:, -1] - srt[:, -2]
    pred = probs.argmax(1)
    rows = []
    for t in tops:
        for m in margins:
            unc = (top < t) | (margin < m)
            cov = ~unc
            rows.append({
                "min_top": t, "min_margin": m, "coverage": float(cov.mean()),
                "error_covered": float((pred[cov] != y[cov]).mean()) if cov.any() else None,
                "error_abstained": float((pred[unc] != y[unc]).mean()) if unc.any() else None,
            })
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="append", default=[], help="yalnız ölçülecek ek set (ör. challenge)")
    ap.add_argument("--out", default=str(ROOT / "modules" / "calibration" / "berturk_v3.json"))
    args = ap.parse_args(argv)

    fit_texts, fit_y, per_set = [], [], {}
    for path in DEV_SETS:
        if not path.exists():
            raise SystemExit(f"{path} yok.")
        rows = load_cases(path)
        per_set[path.name] = (len(fit_texts), len(fit_texts) + len(rows))
        fit_texts += [r["text"] for r in rows]
        fit_y += [CLASS_TO_ID[r["expected"]] for r in rows]
    y = np.array(fit_y)
    logits = v3_logits(fit_texts)
    t = fit_temperature(logits, y)
    before, after = softmax(logits), softmax(logits / t)

    report = {
        "model": "BERTURK_V3_OPTIMIZED (çarpan kapalı)",
        "temperature": t,
        "created": date.today().isoformat(),
        "fitted_on": {Path(p).name: file_sha256(p) for p in DEV_SETS},
        "n": int(len(y)),
        "nll_before": nll(logits, y, 1.0), "nll_after": nll(logits, y, t),
        "ece_before": ece(before, y), "ece_after": ece(after, y),
        "per_set": {name: {"ece_before": ece(before[a:b], y[a:b]), "ece_after": ece(after[a:b], y[a:b])}
                    for name, (a, b) in per_set.items()},
        "note": "Geliştirme verisiyle ölçüldü (iyimser). Etiket değişmez. Bulwark testi kullanılmadı.",
    }
    for path in args.check:
        rows = load_cases(Path(path))
        cy = np.array([CLASS_TO_ID[r["expected"]] for r in rows])
        cl = v3_logits([r["text"] for r in rows])
        report.setdefault("check_sets", {})[Path(path).name] = {
            "ece_before": ece(softmax(cl), cy), "ece_after": ece(softmax(cl / t), cy)}

    table = uncertainty_table(after, y)
    report["uncertainty_table_dev"] = table

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"T = {t:.2f} | NLL {report['nll_before']:.3f} -> {report['nll_after']:.3f} | "
          f"ECE {report['ece_before']:.3f} -> {report['ece_after']:.3f} (n={len(y)}, geliştirme verisi)")
    for name, v in report["per_set"].items():
        print(f"  {name}: ECE {v['ece_before']:.3f} -> {v['ece_after']:.3f}")
    for name, v in report.get("check_sets", {}).items():
        print(f"  kontrol {name}: ECE {v['ece_before']:.3f} -> {v['ece_after']:.3f}")
    print("\nBelirsiz eşikleri (kalibre skorlar, geliştirme verisi):")
    w = csv.writer(sys.stdout, delimiter="\t")
    w.writerow(["min_top", "min_margin", "kapsam", "hata(karar verilen)", "hata(belirsiz)"])
    for r in table:
        w.writerow([r["min_top"], r["min_margin"], f"{r['coverage']:.2f}",
                    "" if r["error_covered"] is None else f"{r['error_covered']:.2f}",
                    "" if r["error_abstained"] is None else f"{r['error_abstained']:.2f}"])
    print(f"\nYazıldı: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
