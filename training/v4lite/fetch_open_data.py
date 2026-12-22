"""Açık lisanslı (izin gerektirmeyen) veri setlerini indirir.

Çalıştırma (proje kökünde):
    python -m training.v4lite.fetch_open_data            # hepsi
    python -m training.v4lite.fetch_open_data bulwark imc25

İndirilenler data/v4lite/raw/<kaynak>/ altına yazılır (git'e girmez) ve
data/v4lite/raw/manifest.json dosyasına URL, lisans, tarih ve SHA-256 kaydedilir.

Lisanslar 18.12.2026'da kaynak sayfalarından kontrol edildi. Hepsi CC BY 4.0:
atıf zorunlu. Lisansı belirsiz setler (TurkishSMS-Collection, akuysal,
anilguven) bilerek bu listede YOK.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

from training.v4lite.common import RAW_DIR, file_sha256

SOURCES = {
    "bulwark": {
        "kind": "hf_dataset",
        "repo_id": "SavienWalker/bulwark-bench-tr",
        "url": "https://huggingface.co/datasets/SavienWalker/bulwark-bench-tr",
        "license": "CC BY 4.0",
        "role": "DEĞERLENDİRME (eğitime girmez)",
    },
    "imc25": {
        "kind": "files",
        "files": {
            "final_dataset_output.csv": "https://raw.githubusercontent.com/reportsmishing/"
            "Smishing-Dataset-IMC25/main/dataset/final_dataset_output.csv",
        },
        "url": "https://github.com/reportsmishing/Smishing-Dataset-IMC25",
        "license": "CC BY 4.0",
        "role": "eğitim (yalnız Türkçe satırlar)",
    },
    "uci_trspam": {
        "kind": "zip",
        "files": {
            "turkish_spam_v01.zip": "https://archive.ics.uci.edu/static/public/530/turkish+spam+v01.zip",
        },
        "url": "https://archive.ics.uci.edu/dataset/530/turkish+spam+v01",
        "license": "CC BY 4.0",
        "role": "eğitim (e-posta)",
    },
    "olta_tr": {
        "kind": "files",
        "files": {
            "legitimate.csv": "https://zenodo.org/records/19472163/files/legitimate.csv?download=1",
            "phishing.csv": "https://zenodo.org/records/19472163/files/phishing.csv?download=1",
        },
        "url": "https://zenodo.org/records/19472163",
        "license": "CC BY 4.0",
        "role": "eğitim (SENTETİK, sınırlı pay)",
    },
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "scamshield-data-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    tmp.replace(dest)


def fetch_source(name: str, spec: dict) -> list[dict]:
    target = RAW_DIR / name
    target.mkdir(parents=True, exist_ok=True)
    records = []

    if spec["kind"] == "hf_dataset":
        try:
            from huggingface_hub import hf_hub_download, list_repo_files
        except ImportError as exc:  # transformers ile birlikte gelir
            raise SystemExit("huggingface_hub gerekli: pip install huggingface_hub") from exc
        files = [f for f in list_repo_files(spec["repo_id"], repo_type="dataset")
                 if f.endswith((".jsonl", ".json", ".parquet", ".csv")) and not f.startswith(".")]
        for f in files:
            local = Path(hf_hub_download(spec["repo_id"], f, repo_type="dataset",
                                         local_dir=str(target)))
            records.append({"file": str(local.relative_to(RAW_DIR)), "url": f"{spec['url']}/blob/main/{f}"})
    else:
        for fname, url in spec["files"].items():
            dest = target / fname
            if not dest.exists():
                print(f"  indiriliyor: {url}")
                _download(url, dest)
            records.append({"file": str(dest.relative_to(RAW_DIR)), "url": url})
            if spec["kind"] == "zip":
                with zipfile.ZipFile(dest) as zf:
                    for member in zf.namelist():
                        if member.endswith("/") or ".." in Path(member).parts:
                            continue
                        out = target / Path(member).name
                        out.write_bytes(zf.read(member))
                        records.append({"file": str(out.relative_to(RAW_DIR)), "url": url + "#" + member})

    for r in records:
        r["sha256"] = file_sha256(RAW_DIR / r["file"])
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="*",
                        help=f"indirilecek kaynaklar: {', '.join(SOURCES)} (boş = hepsi)")
    args = parser.parse_args(argv)
    unknown = set(args.sources) - set(SOURCES)
    if unknown:
        parser.error(f"bilinmeyen kaynak: {', '.join(sorted(unknown))}")
    names = args.sources or list(SOURCES)

    manifest_path = RAW_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    failed = []
    for name in names:
        spec = SOURCES[name]
        print(f"[{name}] {spec['url']} ({spec['license']}; {spec['role']})")
        try:
            files = fetch_source(name, spec)
        except Exception as exc:  # ağ/erişim hatası: diğer kaynaklarla devam et
            print(f"  HATA: {exc}", file=sys.stderr)
            failed.append(name)
            continue
        manifest[name] = {
            "source_url": spec["url"], "license": spec["license"], "role": spec["role"],
            "retrieved": date.today().isoformat(), "files": files,
        }
        print(f"  tamam: {len(files)} dosya")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Manifest: {manifest_path}")
    if failed:
        print(f"İndirilemeyen: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
