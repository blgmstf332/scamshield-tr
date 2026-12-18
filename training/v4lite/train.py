"""V4-lite BERTurk eğitimi (Colab GPU veya yerel CUDA).

Colab:
    !git clone -b claude/project-thread-bpg32x https://github.com/blgmstf332/scamshield-tr.git
    %cd scamshield-tr
    !pip install -q "transformers>=4.40" scikit-learn pandas
    # data/v4lite/ klasörünü (train.csv, val_id.csv, val_ood.csv, eval/) Drive'dan kopyalayın
    !python -m training.v4lite.train --seed 42 --out models/berturk_v4lite_s42
    !python -m training.v4lite.train --seed 13 --out models/berturk_v4lite_s13
    !python -m training.v4lite.train --seed 7  --out models/berturk_v4lite_s7

Ayarlar handoff 4.4'teki aralıklardan başlangıç değerleridir, sonuç değildir:
lr 2e-5, 4 epoch, warmup %10, weight decay 0.01, label smoothing 0.05,
max_length 128 (uzun metinde baş + son), karekök ters frekans sınıf ağırlığı.

Sıcak başlangıç (V3 ağırlıklarından devam):
    --base-model /content/drive/MyDrive/berturk_v3_optimized --lr 1e-5 --epochs 1
V3 klasörü normal/spam/phishing sırasıyla 3 sınıflı olduğundan doğrudan yüklenir.

Model seçimi: her epoch sonunda val_ood (varsa) macro-F1; yoksa val_id.
Bulwark dev de raporlanır ama model SEÇİMİNDE kullanılmaz (kalibrasyonda kullanılır).
Bulwark test bu betikte hiç açılmaz.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from training.v4lite.common import CLASS_TO_ID, CLASSES, DATA_DIR, encode_head_tail, normalize_v4
from training.v4lite.metrics import summarize

BASE_MODEL = "dbmdz/bert-base-turkish-cased"


def set_seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batches(ids_list, labels, batch_size, pad_id, shuffle, rng=None):
    import torch
    order = np.arange(len(ids_list))
    if shuffle:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        seqs = [ids_list[i] for i in idx]
        width = max(map(len, seqs))
        input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), width), dtype=torch.long)
        for row, s in enumerate(seqs):
            input_ids[row, :len(s)] = torch.tensor(s)
            attn[row, :len(s)] = 1
        y = torch.tensor([labels[i] for i in idx], dtype=torch.long) if labels is not None else None
        yield input_ids, attn, y


def predict_logits(model, tok, texts, max_length, device, batch_size=64):
    import torch
    model.eval()
    ids = encode_head_tail(tok, texts, max_length)
    out = []
    with torch.inference_mode():
        for input_ids, attn, _ in batches(ids, None, batch_size, tok.pad_token_id, False):
            out.append(model(input_ids=input_ids.to(device), attention_mask=attn.to(device)).logits.float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, len(CLASSES)))


def evaluate(model, tok, df, max_length, device, text_col="TEXT_NORM", label_col="LABEL_STR"):
    logits = predict_logits(model, tok, df[text_col].tolist(), max_length, device)
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    pred = [CLASSES[i] for i in probs.argmax(1)]
    return summarize(df[label_col].tolist(), pred, probs, ci=False), logits


def load_split(path: Path, text_col="TEXT_NORM"):
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if df.empty:
        return None
    if text_col not in df or (df[text_col] == "").all():
        df[text_col] = df["TEXT"].map(normalize_v4)
    return df


def load_bulwark_dev(data_dir: Path):
    path = data_dir / "eval" / "bulwark_real_sms_dev.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df.assign(TEXT_NORM=df["text"].map(normalize_v4), LABEL_STR=df["expected"])


def main(argv=None) -> int:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--warmup", type=float, default=0.10)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--class-weight", choices=["sqrt_inv", "none"], default="sqrt_inv")
    ap.add_argument("--select-on", choices=["auto", "val_ood", "val_id"], default="auto",
                    help="auto: val_id ve val_ood macro-F1 ortalaması (val_ood'da spam yok)")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    data_dir, out = Path(args.data_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("UYARI: GPU yok; eğitim çok yavaş olur.")

    train = load_split(data_dir / "train.csv")
    if train is None:
        raise SystemExit(f"{data_dir / 'train.csv'} yok. Önce build_pool çalıştırın.")
    val_id, val_ood = load_split(data_dir / "val_id.csv"), load_split(data_dir / "val_ood.csv")
    bw_dev = load_bulwark_dev(data_dir)
    has_ood = val_ood is not None and val_ood["LABEL_STR"].nunique() >= 2
    select_name = (args.select_on if args.select_on != "auto"
                   else ("mean_val_id_val_ood" if has_ood and val_id is not None else "val_id"))
    needed = {"val_ood": [val_ood], "val_id": [val_id], "mean_val_id_val_ood": [val_id, val_ood]}[select_name]
    if any(d is None for d in needed):
        raise SystemExit(f"Model seçimi için {select_name} verisi yok.")
    print(f"train={len(train)} val_id={0 if val_id is None else len(val_id)} "
          f"val_ood={0 if val_ood is None else len(val_ood)} bulwark_dev={0 if bw_dev is None else len(bw_dev)} "
          f"| model seçimi: {select_name}")

    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=len(CLASSES),
        id2label=dict(enumerate(CLASSES)), label2id=CLASS_TO_ID).to(device)
    if Path(args.base_model).is_dir():
        base_labels = {int(k): str(v).lower() for k, v in
                       json.loads((Path(args.base_model) / "config.json").read_text(encoding="utf-8"))
                       .get("id2label", {}).items()}
        if base_labels and base_labels != dict(enumerate(CLASSES)):
            raise SystemExit(f"Başlangıç modelinin sınıf sırası farklı: {base_labels}")
        print(f"Sıcak başlangıç: {args.base_model}")

    y_train = train["LABEL_STR"].map(CLASS_TO_ID).tolist()
    counts = np.bincount(y_train, minlength=len(CLASSES)).astype(float)
    weights = (np.sqrt(counts.sum() / np.maximum(counts, 1)) if args.class_weight == "sqrt_inv"
               else np.ones(len(CLASSES)))
    weights = weights / weights.mean()
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float, device=device),
                                        label_smoothing=args.label_smoothing)

    train_ids = encode_head_tail(tok, train["TEXT_NORM"].tolist(), args.max_length)
    steps = math.ceil(len(train_ids) / args.batch_size) * args.epochs
    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(args.seed)

    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for step, (input_ids, attn, y) in enumerate(
                batches(train_ids, y_train, args.batch_size, tok.pad_token_id, True, rng), 1):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=input_ids.to(device), attention_mask=attn.to(device)).logits
            loss = loss_fn(logits.float(), y.to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        record = {"epoch": epoch, "train_loss": total / step, "seconds": round(time.time() - t0)}
        for name, df in (("val_id", val_id), ("val_ood", val_ood), ("bulwark_dev", bw_dev)):
            if df is not None:
                m, _ = evaluate(model, tok, df, args.max_length, device)
                record[name] = {"macro_f1": m["macro_f1"],
                                "recall": {c: m["per_class"][c]["recall"] for c in CLASSES}}
        history.append(record)
        score = (np.mean([record["val_id"]["macro_f1"], record["val_ood"]["macro_f1"]])
                 if select_name == "mean_val_id_val_ood" else record[select_name]["macro_f1"])
        record["selection_score"] = float(score)
        print(json.dumps(record, ensure_ascii=False))
        if score > best:
            best = score
            model.save_pretrained(out)
            tok.save_pretrained(out)
            print(f"  -> en iyi ({select_name} macro-F1={score:.4f}), kaydedildi: {out}")

    cfg = {"max_length": args.max_length, "temperature": 1.0, "normalizer": "normalize_v4",
           "truncation": "head_tail_0.67", "base_model": args.base_model, "seed": args.seed,
           "selected_on": select_name, "best_score": best,
           "hyperparams": {k: v for k, v in vars(args).items() if k not in {"out", "data_dir"}},
           "class_weights": dict(zip(CLASSES, map(float, weights))),
           "train_counts": dict(zip(CLASSES, map(int, counts)))}
    (out / "v4lite_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "train_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Bitti. En iyi {select_name} macro-F1={best:.4f}. Kalibrasyon için: "
          f"python -m training.v4lite.calibrate --model-dir {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
