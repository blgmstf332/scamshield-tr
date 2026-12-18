"""ScamShield TR - gerçek modelle teşhis (diagnostic) testi.

Çalıştırma (proje kök klasöründe, sanal ortam aktifken):

    python scripts/smoke_test.py

Seçenekler:
    --cases PATH        Test dosyası (varsayılan: tests/data/diagnostic_cases.csv)
    --no-compare        1,25 çarpanlı eski kararla karşılaştırmayı atla
    --fake              Model yerine sahte tahminci (betiğin kendisini test eder)

Çıktılar:
    reports/smoke_test_results.csv  - her mesaj için tahmin, skor ve sinyaller
    Konsolda özet: karışıklık matrisi, sınıf bazlı metrikler, hata listesi

ÖNEMLİ: Bu örnekler çoğunlukla sentetik/elle yazılmış ve geliştirme sırasında
görülmüş teşhis örnekleridir. Buradaki sayılar bağımsız gerçek dünya başarısı
DEĞİLDİR; yalnızca bariz hataları ve davranış değişikliklerini bulmak içindir.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.pipeline import analyze_text  # noqa: E402

CLASSES = ("normal", "spam", "phishing")


def load_cases(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    required = {"id", "text", "expected"}
    if not rows or not required <= set(rows[0]):
        raise SystemExit(f"Geçersiz test dosyası: {path}")

    return rows


def fake_predictor(text: str) -> dict:
    """Betiği modelsiz denemek için basit sahte tahminci."""
    lowered = text.lower()
    if any(w in lowered for w in ("kod", "şifre", "ücret", "iban")):
        scores = {"normal": 0.1, "spam": 0.1, "phishing": 0.8}
    elif any(w in lowered for w in ("indirim", "kampanya", "%")):
        scores = {"normal": 0.2, "spam": 0.7, "phishing": 0.1}
    else:
        scores = {"normal": 0.8, "spam": 0.1, "phishing": 0.1}
    return {
        "label": max(scores, key=scores.get),
        "model_version": "FAKE",
        "class_probabilities": scores,
    }


def real_predictor(use_multiplier: bool):
    from modules import berturk_v3

    berturk_v3.USE_PHISHING_MULTIPLIER = use_multiplier
    berturk_v3.load_model.cache_clear()
    return berturk_v3.predict_text


def run(cases: list[dict], predictor) -> list[dict]:
    results = []
    for case in cases:
        result = analyze_text(case["text"], predictor)
        signals = result.get("signals") or {}
        scores = result.get("class_probabilities") or {}
        results.append({
            "id": case["id"],
            "group": case.get("group", ""),
            "origin": case.get("origin", ""),
            "expected": case["expected"],
            "predicted": result.get("label") or "ERROR",
            "status": result.get("status"),
            "message": result.get("message", ""),
            "p_normal": round(scores.get("normal", 0.0), 4),
            "p_spam": round(scores.get("spam", 0.0), 4),
            "p_phishing": round(scores.get("phishing", 0.0), 4),
            "is_uncertain": result.get("is_uncertain"),
            "model_signal_conflict": result.get("model_signal_conflict"),
            "final_verdict": result.get("final_verdict"),
            "signal_risk": signals.get("risk_level"),
            "signals": "|".join(s["code"] for s in signals.get("signals", [])),
            "text": case["text"],
        })
    return results


def summarize(results: list[dict], title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    errors = [r for r in results if r["status"] != "success"]
    if errors:
        print(f"!! {len(errors)} mesajda analiz hatası: {errors[0]['message']}")

    scored = [r for r in results if r["expected"] in CLASSES and r["status"] == "success"]
    if not scored:
        print("Değerlendirilecek sonuç yok.")
        return

    correct = sum(r["expected"] == r["predicted"] for r in scored)
    print(f"Mesaj: {len(scored)}  Doğru: {correct}  Doğruluk: %{100 * correct / len(scored):.1f}")

    # Karışıklık matrisi
    matrix = Counter((r["expected"], r["predicted"]) for r in scored)
    print("\nKarışıklık matrisi (satır = beklenen, sütun = tahmin)")
    print(f"{'':>10}" + "".join(f"{c:>10}" for c in CLASSES))
    for exp in CLASSES:
        print(f"{exp:>10}" + "".join(f"{matrix[(exp, pred)]:>10}" for pred in CLASSES))

    # Sınıf bazlı metrikler
    print("\nSınıf        Precision   Recall     F1    Destek")
    f1s = []
    for cls in CLASSES:
        tp = matrix[(cls, cls)]
        fp = sum(matrix[(o, cls)] for o in CLASSES if o != cls)
        fn = sum(matrix[(cls, o)] for o in CLASSES if o != cls)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        f1s.append(f1)
        print(f"{cls:<12} {p:>8.3f} {r:>8.3f} {f1:>8.3f} {tp + fn:>8}")
    print(f"Macro-F1: {sum(f1s) / len(f1s):.3f}")

    # Model + sinyal birlikte: phishing kaçırma
    missed = [r for r in scored if r["expected"] == "phishing" and r["predicted"] != "phishing"]
    rescued = [r for r in missed if r["signal_risk"] in ("high", "medium")]
    false_alarm = [
        r for r in scored
        if r["expected"] == "normal"
        and (r["predicted"] == "phishing" or r["signal_risk"] in ("high", "medium"))
    ]
    print(
        f"\nKaçırılan phishing (model): {len(missed)}  "
        f"-> sinyal katmanı uyarı verdi: {len(rescued)}"
    )
    print(f"Normal mesajda yanlış alarm (model veya orta/yüksek sinyal): {len(false_alarm)}")
    print(f"'Model kararsız' işaretlenen: {sum(bool(r['is_uncertain']) for r in scored)}")

    # Ekranda gösterilen genel değerlendirme dağılımı
    verdicts = Counter((r["expected"], r["final_verdict"]) for r in scored)
    print("\nGenel değerlendirme (ekrandaki kart) - beklenen sınıfa göre")
    for exp in CLASSES:
        parts = ", ".join(
            f"{v}={n}" for (e, v), n in sorted(verdicts.items()) if e == exp
        )
        print(f"  {exp:<9} {parts}")

    # Grup bazlı doğruluk
    groups = defaultdict(list)
    for r in scored:
        groups[r["group"]].append(r["expected"] == r["predicted"])
    print("\nGrup bazlı doğruluk")
    for group, hits in sorted(groups.items()):
        print(f"  {group or '-':<22} {sum(hits):>3}/{len(hits):<3}")

    wrong = [r for r in scored if r["expected"] != r["predicted"]]
    if wrong:
        print("\nYanlış sınıflandırılanlar")
        for r in wrong:
            warn = " [SİNYAL UYARDI]" if r["signal_risk"] in ("high", "medium") else ""
            print(
                f"  {r['id']:<6} beklenen={r['expected']:<9} tahmin={r['predicted']:<9} "
                f"(N {r['p_normal']:.2f} / S {r['p_spam']:.2f} / P {r['p_phishing']:.2f}){warn}"
            )
            print(f"         {r['text'][:110]}")

    other = [r for r in results if r["expected"] not in CLASSES]
    if other:
        print("\nEtiketi 'uncertain' olan örnekler (doğruluğa katılmadı)")
        for r in other:
            print(f"  {r['id']:<6} tahmin={r['predicted']:<9} sinyal={r['signal_risk']}  {r['text'][:80]}")


def write_csv(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def compare(new: list[dict], old: list[dict]) -> None:
    changed = [(n, o) for n, o in zip(new, old) if n["predicted"] != o["predicted"]]
    print("\n" + "=" * 70)
    print(f"Çarpan karşılaştırması: {len(changed)} mesajda karar değişti")
    print("=" * 70)
    for n, o in changed:
        fixed = n["predicted"] == n["expected"]
        broke = o["predicted"] == o["expected"]
        tag = "DÜZELDİ" if fixed and not broke else "BOZULDU" if broke and not fixed else "değişti"
        print(f"  {n['id']:<6} 1.25 ile={o['predicted']:<9} çarpansız={n['predicted']:<9} beklenen={n['expected']:<9} {tag}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cases", default=str(ROOT / "tests" / "data" / "diagnostic_cases.csv"))
    parser.add_argument("--no-compare", action="store_true")
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "reports" / "smoke_test_results.csv"))
    args = parser.parse_args()

    cases = load_cases(Path(args.cases))
    print(f"{len(cases)} test mesajı yüklendi: {args.cases}")
    print("Not: Sonuçlar teşhis amaçlıdır; bağımsız gerçek dünya başarısı değildir.")

    start = time.perf_counter()

    if args.fake:
        results = run(cases, fake_predictor)
        summarize(results, "SAHTE TAHMİNCİ (betik testi)")
    else:
        results = run(cases, real_predictor(use_multiplier=False))
        summarize(results, "BERTurk V3 - ÇARPANSIZ (uygulamadaki güncel karar)")

        if not args.no_compare:
            old = run(cases, real_predictor(use_multiplier=True))
            summarize(old, "BERTurk V3 - 1,25 ÇARPANLI (eski karar, karşılaştırma)")
            compare(results, old)
            real_predictor(use_multiplier=False)

    write_csv(results, Path(args.out))
    print(f"\nAyrıntılı sonuç: {args.out}")
    print(f"Süre: {time.perf_counter() - start:.1f} sn")


if __name__ == "__main__":
    main()
