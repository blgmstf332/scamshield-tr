"""Temperature scaling + çekimser kalma (abstention) eşiği önerisi.

    python -m training.v4lite.calibrate --model-dir models/berturk_v4lite_s42

Sıcaklık T, Bulwark dev + val_ood (varsa) üzerinde NLL'yi en aza indiren değer
olarak ızgara aramasıyla seçilir ve v4lite_config.json'a yazılır. Test seti
kullanılmaz. Çekimser eşik yalnızca ÖNERİLİR (coverage-risk tablosu); ürün
kararı ayrıca verilir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from training.v4lite.common import CLASS_TO_ID, CLASSES, DATA_DIR, normalize_v4
from training.v4lite.metrics import coverage_risk, ece


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(logits, y, t):
    p = softmax(logits / t)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def fit_temperature(logits, y, grid=np.arange(0.5, 5.01, 0.05)):
    scores = [nll(logits, y, t) for t in grid]
    return float(grid[int(np.argmin(scores))])


def main(argv=None) -> int:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from training.v4lite.train import predict_logits

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    args = ap.parse_args(argv)
    model_dir, data_dir = Path(args.model_dir), Path(args.data_dir)

    frames = []
    bw = data_dir / "eval" / "bulwark_real_sms_dev.csv"
    if bw.exists():
        d = pd.read_csv(bw, dtype=str, keep_default_na=False)
        frames.append(pd.DataFrame({"text": d["text"], "label": d["expected"], "set": "bulwark_dev"}))
    ood = data_dir / "val_ood.csv"
    if ood.exists():
        d = pd.read_csv(ood, dtype=str, keep_default_na=False)
        if len(d):
            frames.append(pd.DataFrame({"text": d["TEXT"], "label": d["LABEL_STR"], "set": "val_ood"}))
    if not frames:
        raise SystemExit("Kalibrasyon verisi yok (bulwark dev / val_ood).")
    cal = pd.concat(frames, ignore_index=True)

    cfg_path = model_dir / "v4lite_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).to(device)
    logits = predict_logits(model, tok, cal["text"].map(normalize_v4).tolist(), int(cfg["max_length"]), device)
    y = cal["label"].map(CLASS_TO_ID).to_numpy()

    t = fit_temperature(logits, y)
    before, after = softmax(logits), softmax(logits / t)
    report = {
        "n": int(len(y)), "sets": cal["set"].value_counts().to_dict(),
        "temperature": t,
        "nll_before": nll(logits, y, 1.0), "nll_after": nll(logits, y, t),
        "ece_before": ece(before, y), "ece_after": ece(after, y),
        "coverage_risk_after": coverage_risk(after, y),
        "note": "ECE aynı veride ölçüldü (iyimser). Gerçek kalibrasyon başarısı test setinde bir kez ölçülür.",
    }
    cfg["temperature"] = t
    cfg["calibration"] = {k: report[k] for k in ("n", "sets", "nll_before", "nll_after", "ece_before", "ece_after")}
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (model_dir / "calibration_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
