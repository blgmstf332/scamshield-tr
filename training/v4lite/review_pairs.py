"""Karşıt-çiftleri terminalde tek tek gözden geçirme.

    python -m training.v4lite.review_pairs
    python -m training.v4lite.review_pairs --all      # daha önce karar verilenleri de göster

Her çift için iki mesaj ve önerilen etiketleri gösterilir. Tuşlar:
    Enter  ikisini de onayla
    1 / 2  sadece o mesajla ilgili karar ver (onay, ret, etiket değiştir)
    r      ikisini de reddet
    a      atla (sonra bakarım)
    q      kaydet ve çık

Her karardan sonra dosya hemen kaydedilir; yarıda bırakıp sonra devam edebilirsiniz.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import textwrap
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent / "targeted" / "minimal_pairs_v1.csv"
LABELS = {"n": "normal", "s": "spam", "p": "phishing"}
SHOW = {"normal": "NORMAL (meşru)", "spam": "SPAM (reklam/kampanya)", "phishing": "PHISHING (dolandırıcılık)"}


def load(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def save(path: Path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def show_row(n, row):
    print(f"\n  [{n}] Önerilen etiket: {SHOW.get(row['label'], row['label'])}"
          f"   (durum: {row['review_status']})")
    for line in textwrap.wrap(row["text"], 90):
        print("      " + line)


def decide_one(row, ask=input):
    ans = ask("      Bu mesaj: [o]nay  [r]et  etiketi değiştir [n]ormal/[s]pam/[p]hishing  (Enter=onay): ")
    ans = ans.strip().lower()
    if ans in ("", "o"):
        row["review_status"] = "approved"
    elif ans == "r":
        row["review_status"] = "rejected"
        row["reviewer_note"] = ask("      Kısa neden (boş geçebilirsin): ").strip()
    elif ans in LABELS:
        row["reviewer_note"] = f"etiket {row['label']} -> {LABELS[ans]}"
        row["label"] = LABELS[ans]
        row["review_status"] = "approved"
    else:
        print("      Anlaşılmadı, değişiklik yapılmadı.")


def main(argv=None, ask=input) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=str(DEFAULT))
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args(argv)
    path = Path(args.file)
    fields, rows = load(path)

    pairs: dict[str, list[dict]] = {}
    for r in rows:
        pairs.setdefault(r["pair_id"], []).append(r)
    todo = [pid for pid, rs in pairs.items()
            if args.all or any(r["review_status"] == "pending" for r in rs)]
    print(f"{len(todo)} çift incelenecek ({path.name}). Çıkmak için q.")

    for k, pid in enumerate(todo, 1):
        items = pairs[pid]
        print("\n" + "=" * 96)
        print(f"Çift {k}/{len(todo)}  {pid}  konu: {items[0]['category']}  kanal: {items[0]['channel']}")
        for n, row in enumerate(items, 1):
            show_row(n, row)
        ans = ask("\n  Enter=ikisini onayla | 1/2=tek mesaj | r=ikisini reddet | a=atla | q=çık: ").strip().lower()
        if ans == "q":
            break
        if ans == "a":
            continue
        if ans == "":
            for row in items:
                row["review_status"] = "approved"
        elif ans == "r":
            for row in items:
                row["review_status"] = "rejected"
        elif ans.isdigit() and 1 <= int(ans) <= len(items):
            decide_one(items[int(ans) - 1], ask)
            for n, row in enumerate(items, 1):
                if n != int(ans) and row["review_status"] == "pending":
                    show_row(n, row)
                    decide_one(row, ask)
        else:
            print("  Anlaşılmadı, çift atlandı.")
            continue
        save(path, fields, rows)

    save(path, fields, rows)
    counts = {}
    for r in rows:
        counts[r["review_status"]] = counts.get(r["review_status"], 0) + 1
    print(f"\nKaydedildi: {path}\nDurum: {counts}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
