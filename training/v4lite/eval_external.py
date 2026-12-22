"""Bir modeli bağımsız/teşhis setinde ölçer (yalnız model etiketi; sinyal katmanı yok).

Örnekler (proje kökünde):
    # Havuzun OOD doğrulama seti (build_pool çıktısı da okunur)
    python -m training.v4lite.eval_external --model v3 --cases data/v4lite/val_ood.csv
    # V3 baseline, Bulwark dev
    python -m training.v4lite.eval_external --model v3
    # V4-lite checkpoint, aynı set, V3 ile eşli karşılaştırma
    python -m training.v4lite.eval_external --model-dir models/berturk_v4lite_s42 \
        --compare reports/v4lite_eval/V3_bulwark_real_sms_dev.csv
    # Teşhis seti
    python -m training.v4lite.eval_external --model v3 --cases tests/data/diagnostic_cases.csv
    # FİNAL: Bulwark test. Mimari, eşik ve kalibrasyon dondurulduktan sonra BİR KEZ.
    python -m training.v4lite.eval_external --model-dir ... --split test --final

Çıktı: reports/v4lite_eval/<ad>_<set>.csv (satır bazlı) ve .json (metrikler).
"""

from __future__ import annotations

import argparse
import csv
import getpass
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from training.v4lite.common import CLASSES, DATA_DIR, ROOT, file_sha256
from training.v4lite.metrics import _ids, paired_bootstrap, summarize

EVAL_DIR = DATA_DIR / "eval"  # build_pool --out varsayılanı
OUT_DIR = ROOT / "reports" / "v4lite_eval"
TEST_LOG = EVAL_DIR / "test_runs.log"


def load_cases(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and {"ID", "TEXT", "LABEL_STR"} <= set(rows[0]):  # build_pool çıktısı (val_id/val_ood)
        rows = [{"id": r["ID"], "text": r["TEXT"], "expected": r["LABEL_STR"],
                 "source": r.get("SOURCE_NAME", "")} for r in rows]
    elif rows and not {"id", "text", "expected"} <= set(rows[0]):
        # Genel biçim (ör. FINAL_CHALLENGE_V1.csv): metin/etiket sütununu bul, etiketi eşle.
        from training.v4lite.build_pool import LABEL_COLS, TEXT_COLS, _pick
        from training.v4lite.common import map_label
        cols = list(rows[0])
        tcol, lcol = _pick(cols, TEXT_COLS), _pick(cols, ["expected"] + LABEL_COLS)
        icol = _pick(cols, ["id", "ID", "record_id", "message_id", "challenge_id"])
        if not tcol or not lcol:
            raise SystemExit(f"{path}: metin/etiket sütunu bulunamadı. Sütunlar: {cols}")
        rows = [{"id": r[icol] if icol else f"R{i:04d}", "text": r[tcol],
                 "expected": map_label(r[lcol]) or str(r[lcol]).strip().lower()}
                for i, r in enumerate(rows)]
    if not rows or not {"id", "text", "expected"} <= set(rows[0]):
        raise SystemExit(f"{path}: id,text,expected sütunları gerekli.")
    skipped = [r for r in rows if r["expected"] == "uncertain"]
    if skipped:
        print(f"Not: expected=uncertain olan {len(skipped)} satır metriklere girmez.", file=sys.stderr)
        rows = [r for r in rows if r["expected"] != "uncertain"]
    bad = {r["expected"] for r in rows} - set(CLASSES)
    if bad:
        raise SystemExit(f"{path}: tanınmayan etiket(ler): {bad}")
    return rows


def resolve_cases(args) -> Path:
    if args.cases:
        return Path(args.cases)
    path = EVAL_DIR / f"bulwark_real_sms_{args.split}.csv"
    if not path.exists():
        raise SystemExit(f"{path} yok. Önce fetch_open_data ve build_pool çalıştırın.")
    if args.split == "test":
        if not args.final:
            raise SystemExit("Test seti yalnızca --final ile ve kararlar dondurulduktan sonra bir kez açılır.")
        expected = path.with_suffix(".csv.sha256").read_text(encoding="utf-8").strip()
        if file_sha256(path) != expected:
            raise SystemExit("Test dosyasının SHA-256 değeri kilitle uyuşmuyor; dosya değişmiş.")
        if TEST_LOG.exists():
            print("UYARI: Test seti daha önce açılmış:\n" + TEST_LOG.read_text(encoding="utf-8"),
                  file=sys.stderr)
    return path


def get_predictor(args):
    if args.fake:
        def fake(text):
            low = text.lower()
            p = ([0.1, 0.1, 0.8] if any(w in low for w in ("kod", "şifre", "iban", "tıkla"))
                 else [0.2, 0.7, 0.1] if any(w in low for w in ("indirim", "kampanya", "%"))
                 else [0.8, 0.1, 0.1])
            return {"label": CLASSES[int(np.argmax(p))], "class_probabilities": dict(zip(CLASSES, p))}
        return fake, "FAKE"
    if args.model_dir:
        from training.v4lite.predictor import make_predictor
        return make_predictor(args.model_dir, args.temperature), Path(args.model_dir).name
    from modules import berturk_v3  # V3: çarpan kapalı (varsayılan)
    return berturk_v3.predict_text, "V3"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["v3"], default=None)
    ap.add_argument("--model-dir")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--fake", action="store_true", help="betiği modelsiz dene")
    ap.add_argument("--cases", help="id,text,expected içeren CSV (varsayılan: Bulwark real_sms)")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--compare", help="eşli bootstrap için başka bir modelin satır CSV'si")
    ap.add_argument("--name", help="çıktı adı (varsayılan: model adı)")
    args = ap.parse_args(argv)
    if not (args.model or args.model_dir or args.fake):
        ap.error("--model v3, --model-dir veya --fake verin")

    cases_path = resolve_cases(args)
    cases = load_cases(cases_path)
    predict, model_name = get_predictor(args)
    name = args.name or model_name

    rows = []
    for c in cases:
        res = predict(c["text"])
        pr = res["class_probabilities"]
        rows.append({"id": c["id"], "expected": c["expected"], "predicted": res["label"],
                     **{f"p_{k}": round(float(pr[k]), 6) for k in CLASSES},
                     "confidence": round(max(pr.values()), 6),
                     "correct": int(res["label"] == c["expected"]), "source": c.get("source", ""),
                     "text": c["text"]})

    probs = np.array([[r[f"p_{k}"] for k in CLASSES] for r in rows])
    metrics = summarize([r["expected"] for r in rows], [r["predicted"] for r in rows], probs)
    metrics.update({"model": name, "cases": str(cases_path), "cases_sha256": file_sha256(cases_path),
                    "run_at": datetime.now().isoformat(timespec="seconds")})

    if args.compare:
        with open(args.compare, encoding="utf-8") as f:
            other = {r["id"]: r for r in csv.DictReader(f)}
        common = [r for r in rows if r["id"] in other]
        if len(common) != len(rows):
            print(f"UYARI: karşılaştırmada {len(rows) - len(common)} satır eşleşmedi.", file=sys.stderr)
        y = _ids([r["expected"] for r in common])
        a = _ids([other[r["id"]]["predicted"] for r in common])
        b = _ids([r["predicted"] for r in common])
        metrics["paired_vs_compare"] = {"compare_file": args.compare, **paired_bootstrap(y, a, b)}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{name}_{cases_path.stem}"
    with (OUT_DIR / f"{stem}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT_DIR / f"{stem}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.split == "test" and not args.cases:
        with TEST_LOG.open("a", encoding="utf-8") as f:
            f.write(f"{metrics['run_at']}\t{getpass.getuser()}\t{name}\tmacro_f1={metrics['macro_f1']:.4f}\n")

    print(f"Model: {name} | Set: {cases_path.name} | n={metrics['n']} {metrics['support']}")
    lo, hi = metrics["macro_f1_ci95"]
    print(f"macro-F1: {metrics['macro_f1']:.3f} (95% GA {lo:.3f}-{hi:.3f}) | accuracy: {metrics['accuracy']:.3f}"
          f" | ECE: {metrics['ece']:.3f} (kalibre edilmemiş olabilir)")
    for c in CLASSES:
        pc = metrics["per_class"][c]
        print(f"  {c:9s} P={pc['precision']:.2f} R={pc['recall']:.2f} F1={pc['f1']:.2f}")
    print("Karışıklık matrisi (satır=gerçek, sütun=tahmin):", CLASSES)
    for c, line in zip(CLASSES, metrics["confusion_matrix"]["matrix"]):
        print(f"  {c:9s} {line}")
    if "paired_vs_compare" in metrics:
        pc = metrics["paired_vs_compare"]
        print(f"Fark (bu - karşılaştırma) macro-F1: {pc['diff']:+.3f} GA {pc['ci95'][0]:+.3f}..{pc['ci95'][1]:+.3f}"
              f" -> {'anlamlı' if pc['ci_excludes_zero'] else 'anlamlı DEĞİL'}")
    print(f"Çıktı: {OUT_DIR / stem}.csv/.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
