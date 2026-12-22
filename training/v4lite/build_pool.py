"""V4-lite veri havuzunu kurar: birleştir -> temizle -> çakışma kontrolü ->
şablon grupları -> kaynak dengesi -> gruplu split.

Çalıştırma (proje kökünde, önce fetch_open_data çalışmış olmalı):

    python -m training.v4lite.build_pool \
        --local "C:/.../ScamShield-V4/v3_master_reviewed_pool.csv" \
        --local "C:/.../ScamShield-V4/v4_unique_candidates.csv" \
        --protect "C:/.../FINAL_CHALLENGE_V1.csv"

Çıktılar (data/v4lite/, git'e girmez):
    pool_all.csv          tekilleştirilmiş tüm kayıtlar (SPLIT sütunuyla)
    train.csv, val_id.csv, val_ood.csv
    review_queue.csv      eğitime alınmayan, insan incelemesi bekleyen kayıtlar
    excluded_overlap.csv  değerlendirme setleriyle çakıştığı için çıkarılanlar
    eval/bulwark_real_sms_dev.csv, eval/bulwark_real_sms_test.csv (+ .sha256)
    eval/bulwark_hard_sets.csv
    report.json, report.md

Kurallar (handoff 4.4, 6.4; proje talimatı 4-5):
- Bulwark, tests/data/diagnostic_cases.csv ve --protect ile verilen setler
  ASLA eğitime girmez; bunlarla aynı/çok benzer şablonlar havuzdan atılır.
- Aynı şablon grubu train ile validation arasında bölünmez.
- Sentetik kayıtlar validation'a girmez.
- Etiketi belirsiz/çelişkili ya da maskelemesi ağır kayıtlar inceleme kuyruğuna gider.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from training.v4lite.common import (
    CLASSES, CLASS_TO_ID, DATA_DIR, NEW_TAXONOMY, RAW_DIR, ROOT, SCHEMA,
    file_sha256, map_label, normalize_v4, sha, template_key, text_features,
)

ORIGIN_PRIORITY = {  # tekrar eden kayıtta hangisi tutulur (küçük = öncelikli)
    "REAL_ORIGINAL_TR": 0, "REPORTED_REAL_TR": 1, "OFFICIAL_TEMPLATE_TR": 2,
    "UNVERIFIED_TR": 3, "TRANSLATED_TR": 4, "SYNTHETIC_TR": 5,
}

TEXT_COLS = ["TEXT", "text", "message", "mesaj", "metin", "Message", "message_text", "text_masked", "sms", "content"]
LABEL_COLS = ["v4_label", "LABEL_NAME", "label_name", "LABEL", "label", "expected", "labels",
              "class", "Class", "category", "classification"]
SOURCE_COLS = ["SOURCE_NAME", "source_name", "source_dataset", "source", "SOURCE", "sources"]
TRUE_VALUES = {"1", "true", "yes", "evet", "y", "t"}
ORIGIN_COLS = ["DATA_ORIGIN", "data_origin", "origin", "ORIGIN"]
CHANNEL_COLS = ["MESSAGE_TYPE", "message_type", "channel", "CHANNEL"]


def _pick(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    return None


def _row(text, label, *, source, origin, license_, url="", date="", channel="",
         scam_type="", confidence="MEDIUM", status="source_label", notes=""):
    return {
        "TEXT": text, "LABEL_STR": label, "SOURCE_NAME": source, "DATA_ORIGIN": origin,
        "LICENSE": license_, "SOURCE_URL": url, "SOURCE_DATE": date, "MESSAGE_TYPE": channel,
        "SCAM_TYPE": scam_type, "LABEL_CONFIDENCE": confidence,
        "VERIFICATION_STATUS": status, "NOTES": notes,
    }


def _read_csv(path: Path, lenient: bool = False) -> pd.DataFrame:
    """CSV oku. lenient=True: bozuk satırları atla; kapanmamış tırnak varsa
    hatadan önceki satırlara kadar oku ve kaç satır okunduğunu yazdır."""
    for enc in ("utf-8-sig", "cp1254", "iso-8859-9"):
        try:
            return pd.read_csv(path, encoding=enc, dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
        except pd.errors.ParserError as exc:
            if not lenient:
                raise
            m = re.search(r"row (\d+)", str(exc))
            try:
                df = pd.read_csv(path, encoding=enc, dtype=str, keep_default_na=False,
                                 engine="python", on_bad_lines="skip")
            except pd.errors.ParserError:
                if not m:
                    raise
                df = pd.read_csv(path, encoding=enc, dtype=str, keep_default_na=False,
                                 nrows=max(0, int(m.group(1)) - 2))
            print(f"UYARI: {path.name} bozuk satır içeriyor ({exc}); {len(df)} satır okundu.",
                  file=sys.stderr)
            return df
    raise SystemExit(f"Dosya okunamadı (kodlama): {path}")


# --------------------------------------------------------------------------- loaders

def load_imc25() -> list[dict]:
    path = RAW_DIR / "imc25" / "final_dataset_output.csv"
    if not path.exists():
        return []
    df = _read_csv(path)
    df = df[df["language"] == "Turkish"]
    rows = []
    for _, r in df.iterrows():
        # IMC25 kullanıcıların smishing diye bildirdiği mesajlar. scam_type=spam
        # olanlar çoğu zaman gerçek kampanya (ör. MediaMarkt) -> PROMOTION adayı,
        # düşük güvenle, insan kontrolü önerilir.
        is_spam = r["scam_type"] == "spam"
        rows.append(_row(
            r["text"], "spam" if is_spam else "phishing", source="IMC25",
            origin="REPORTED_REAL_TR", license_="CC BY 4.0",
            url="https://github.com/reportsmishing/Smishing-Dataset-IMC25",
            date=r.get("time", ""), channel="SMS", scam_type=r["scam_type"],
            confidence="LOW" if is_spam else "MEDIUM",
            notes="imc25_scam_type_spam" if is_spam else "",
        ))
    return rows


def _parse_loose_csv(path: Path) -> list[tuple[str, str]]:
    """Tırnaklanmamış virgüllü/çok satırlı metin içeren 'metin,etiket' dosyası.

    UCI trspam.csv standart CSV değil (e-posta gövdesinde tırnaksız virgül ve
    satır sonu var). Satırlar, sonu bilinen bir etiketle biten satıra kadar
    birleştirilir; etiket son ayraçtan sonra okunur.
    """
    raw = None
    for enc in ("utf-8-sig", "cp1254", "iso-8859-9"):
        try:
            raw = path.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if raw is None:
        raise SystemExit(f"Dosya okunamadı (kodlama): {path}")
    end = re.compile(r'^(?P<body>.*)[,;\t]\s*"?(?P<label>[^,;\t"]{1,20})"?\s*$', re.S)
    lines = raw.splitlines()
    if lines and re.search(r"(?i)\b(text|classification|label)\b", lines[0]) and len(lines[0]) < 60:
        lines = lines[1:]
    records, buf = [], []
    for line in lines:
        buf.append(line)
        m = end.match(line)
        if m and map_label(m.group("label").strip()) is not None:
            body = "\n".join(buf[:-1] + [m.group("body")]).strip().strip('"').strip()
            records.append((body, m.group("label").strip()))
            buf = []
    if buf:
        print(f"UYARI: {path.name} sonunda etiketsiz {len(buf)} satır atlandı.", file=sys.stderr)
    return records


def load_uci() -> list[dict]:
    path = RAW_DIR / "uci_trspam" / "trspam.csv"
    if not path.exists():
        return []
    try:
        df = _read_csv(path)
        tcol = _pick(df.columns, TEXT_COLS) or df.columns[0]
        lcol = _pick(df.columns, LABEL_COLS) or df.columns[-1]
        pairs = list(zip(df[tcol], df[lcol]))
        if any(map_label(lab) is None for _, lab in pairs):
            raise ValueError("etiket sütunu tanınmadı")
    except (pd.errors.ParserError, ValueError):
        pairs = _parse_loose_csv(path)
    labels = Counter(lab for _, lab in pairs)
    print(f"UCI trspam: {len(pairs)} kayıt okundu, etiketler: {dict(labels)} (beklenen 826 = 330 spam + 496 normal)")
    return [_row(text, map_label(lab), source="UCI_TURKISH_SPAM_V01",
                 origin="REPORTED_REAL_TR", license_="CC BY 4.0",
                 url="https://archive.ics.uci.edu/dataset/530/turkish+spam+v01",
                 date="2019", channel="EMAIL")
            for text, lab in pairs]


def load_olta(limit: int, seed: int) -> list[dict]:
    base = RAW_DIR / "olta_tr"
    rows = []
    if limit <= 0:  # --olta-limit 0: OLTA-TR hiç kullanılmaz
        return rows
    for fname, label in (("legitimate.csv", "normal"), ("phishing.csv", "phishing")):
        path = base / fname
        if not path.exists():
            continue
        df = _read_csv(path, lenient=True)
        # Aynı e-postanın URL'li/URL'siz iki hâli var; birini seç (yoksa diğerini).
        text = df["email_with_url"].where(df["email_with_url"].str.strip() != "", df["email_without_url"])
        df = df.assign(_text=text)
        per_class = limit // 2
        if per_class and len(df) > per_class:
            # sektör x kategori dengeli örnekleme
            df = df.groupby(["sector", "category"], group_keys=False).sample(frac=1.0, random_state=seed)
            df = df.groupby(["sector", "category"], group_keys=False).head(max(1, per_class // 12))
            df = df.sample(min(len(df), per_class), random_state=seed)
        for _, r in df.iterrows():
            rows.append(_row(r["_text"], label, source="OLTA_TR", origin="SYNTHETIC_TR",
                             license_="CC BY 4.0", url="https://zenodo.org/records/19472163",
                             date="2026-06", channel="EMAIL", scam_type=r.get("category", ""),
                             confidence="MEDIUM", status="synthetic_llm"))
    return rows


def _truthy(value) -> bool:
    return str(value).strip().lower() in TRUE_VALUES


def load_local(path: Path, protect_out: list) -> list[dict]:
    """Yerel havuz dosyası.

    v4_unique_candidates.csv gibi V4 aday dosyaları için:
    - protected=true kayıtlar eğitime girmez ve koruma listesine eklenir;
    - v4_label boşsa legacy_labels yalnızca tek ve tanınır bir değerse kullanılır
      (LABEL_CONFIDENCE=LOW, VERIFICATION_STATUS=legacy_label_unverified);
    - exact/group_label_conflict=true kayıtlar inceleme kuyruğuna gider.
    """
    df = _read_csv(path)
    tcol, lcol = _pick(df.columns, TEXT_COLS), _pick(df.columns, LABEL_COLS)
    legacy = "legacy_labels" if "legacy_labels" in df.columns else None
    if not tcol or not (lcol or legacy):
        raise SystemExit(f"{path}: metin/etiket sütunu bulunamadı. Sütunlar: {list(df.columns)}")
    scol, ocol, ccol = (_pick(df.columns, SOURCE_COLS), _pick(df.columns, ORIGIN_COLS),
                        _pick(df.columns, CHANNEL_COLS))
    rows = []
    for _, r in df.iterrows():
        if "protected" in df.columns and _truthy(r["protected"]):
            protect_out.append((f"protected:{path.name}", r[tcol]))
            continue
        origin = (r[ocol].strip().upper() if ocol and r[ocol].strip() else "UNVERIFIED_TR")
        if origin not in ORIGIN_PRIORITY:
            origin = "UNVERIFIED_TR"
        raw_label = r[lcol].strip() if lcol else ""
        label, confidence, status, pre_review = map_label(raw_label), "MEDIUM", "source_label", ""
        if raw_label.upper() == "UNCERTAIN":
            label, pre_review = None, "v4_label_uncertain"
        elif not raw_label and legacy:
            parts = {p.strip() for p in re.split(r"[|;,/]", r[legacy]) if p.strip()}
            mapped = {map_label(p) for p in parts}
            if len(mapped) == 1 and None not in mapped:
                label, confidence, status = mapped.pop(), "LOW", "legacy_label_unverified"
            else:
                label, pre_review = None, "legacy_label_missing_or_conflicting"
        for flag in ("exact_label_conflict", "group_label_conflict"):
            if flag in df.columns and _truthy(r[flag]):
                pre_review = pre_review or flag
        source = (re.split(r"[|;,]", r[scol])[0].strip() if scol and r[scol] else path.stem)
        approved = ("approved_for_training" in df.columns and _truthy(r["approved_for_training"]))
        row = _row(
            r[tcol], label, source=source, origin=origin, license_="see_source_record",
            channel=(r[ccol] if ccol else ""), confidence=confidence, status=status,
            notes=f"local:{path.name};raw_label={raw_label or (r[legacy] if legacy else '')}"
                  + (";approved_for_training" if approved else ""),
        )
        if "template_group" in df.columns:
            row["NOTES"] += f";v4_template_group={r['template_group']}"
        row["PRE_REVIEW"] = pre_review
        rows.append(row)
    return rows


def load_targeted(path: Path) -> list[dict]:
    """Hedefli karşıt-çiftler (sentetik). Yalnız review_status=approved satırlar alınır."""
    df = _read_csv(path)
    approved = df[df["review_status"].str.strip().str.lower() == "approved"]
    print(f"Hedefli çiftler: {len(approved)}/{len(df)} satır onaylı ({path.name})")
    rows = []
    for _, r in approved.iterrows():
        row = _row(r["text"], map_label(r["label"]), source="TARGETED_PAIRS", origin="SYNTHETIC_TR",
                   license_="project_internal", channel=r.get("channel", ""), scam_type=r.get("tactic", ""),
                   confidence="HIGH", status="synthetic_human_approved",
                   notes=f"pair_id={r['pair_id']};category={r.get('category', '')}")
        row["PAIR_ID"] = r["pair_id"]
        row["IS_HARD_NEGATIVE"] = int(map_label(r["label"]) == "normal")
        rows.append(row)
    return rows


def load_bulwark() -> pd.DataFrame:
    base = RAW_DIR / "bulwark"
    frames = []
    for path in sorted(base.rglob("*.jsonl")):
        df = pd.read_json(path, lines=True, dtype=False)
        df["subset"] = path.stem
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["label_v3"] = df["label"].map({"legitimate": "normal", "spam": "spam", "fraud": "phishing"})
    return df


def load_protect_texts(paths: list[Path]) -> list[tuple[str, str]]:
    out = []
    for p in paths:
        df = _read_csv(p)
        tcol = _pick(df.columns, TEXT_COLS)
        if not tcol:
            raise SystemExit(f"{p}: metin sütunu bulunamadı. Sütunlar: {list(df.columns)}")
        out += [(p.name, t) for t in df[tcol]]
    return out


# --------------------------------------------------------------------------- near-dup

def _vectorize(keys: list[str], fit_on: list[str]):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True,
                          dtype=np.float32)
    vec.fit(fit_on)
    return vec, vec.transform(keys)


def near_dup_pairs(X, Y=None, threshold=0.85, chunk=512):
    """X satırları ile Y (yoksa X) satırları arasındaki kosinüs >= eşik çiftleri."""
    same = Y is None
    Y = X if same else Y
    YT = Y.T.tocsc()
    for start in range(0, X.shape[0], chunk):
        sims = (X[start:start + chunk] @ YT).toarray()
        ii, jj = np.nonzero(sims >= threshold)
        for i, j in zip(ii + start, jj):
            if not same or i < j:
                yield int(i), int(j)


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


# --------------------------------------------------------------------------- pipeline

def build(args) -> dict:
    out_dir = Path(args.out)
    (out_dir / "eval").mkdir(parents=True, exist_ok=True)
    report: dict = {"params": {k: str(v) for k, v in vars(args).items()}}

    # 1) Kaynakları yükle
    rows, load_errors = [], {}
    for name, loader in (("IMC25", load_imc25), ("UCI", load_uci),
                         ("OLTA_TR", lambda: load_olta(args.olta_limit, args.seed))):
        try:
            rows += loader()
        except Exception as exc:  # bir kaynak bozuksa diğerleriyle devam et, raporla
            load_errors[name] = f"{type(exc).__name__}: {exc}"
            print(f"UYARI: {name} yüklenemedi, atlanıyor: {load_errors[name]}", file=sys.stderr)
    report["load_errors"] = load_errors
    local_protect: list = []
    for p in args.local:
        rows += load_local(Path(p), local_protect)
    for p in args.targeted:
        rows += load_targeted(Path(p))
    if not rows:
        raise SystemExit("Hiç kayıt yok. Önce fetch_open_data çalıştırın veya --local verin.")
    df = pd.DataFrame(rows)
    report["loaded_by_source"] = df["SOURCE_NAME"].value_counts().to_dict()

    df["TEXT"] = df["TEXT"].astype(str).str.strip()
    df["TEXT_NORM"] = df["TEXT"].map(normalize_v4)
    df["_key"] = df["TEXT_NORM"].map(template_key)
    df["NORM_HASH"] = df["_key"].map(sha)
    feats = pd.DataFrame([text_features(r, n) for r, n in zip(df["TEXT"], df["TEXT_NORM"])])
    df = pd.concat([df.reset_index(drop=True), feats], axis=1)
    df["IS_MASKED"] = (df["MASK_COUNT"] > 0).astype(int)

    review = []

    def to_review(mask, reason):
        nonlocal df
        part = df[mask].copy()
        part["REVIEW_REASON"] = reason
        review.append(part)
        df = df[~mask].copy()

    if "PRE_REVIEW" in df:
        df["PRE_REVIEW"] = df["PRE_REVIEW"].fillna("")
        for reason in sorted(set(df["PRE_REVIEW"]) - {""}):
            to_review(df["PRE_REVIEW"] == reason, reason)
    to_review(df["_key"].str.len() < 8, "too_short_or_empty")
    to_review(df["LABEL_STR"].isna(), "label_unmapped_or_uncertain")
    to_review(df["MASK_COUNT"] >= args.max_masks, "masking_limits_decision")

    # 2) Değerlendirme setleriyle çakışma (exact + near-dup) -> çıkar
    bulwark = load_bulwark()
    protect = [("bulwark:" + s, t) for s, t in zip(bulwark.get("subset", []), bulwark.get("text", []))]
    protect += load_protect_texts([ROOT / "tests" / "data" / "diagnostic_cases.csv"]
                                  + [Path(p) for p in args.protect])
    protect += local_protect
    report["protected_texts"] = dict(Counter(s.split(":")[0] if s.startswith("bulwark") else s for s, _ in protect))
    excluded = pd.DataFrame()
    if protect:
        pkeys = [template_key(normalize_v4(t)) for _, t in protect]
        keys = df["_key"].tolist()
        vec, X = _vectorize(keys, keys + pkeys)
        P = vec.transform(pkeys)
        hit = {}
        pk_hash = {sha(k): i for i, k in enumerate(pkeys)}
        for idx, h in enumerate(df["NORM_HASH"]):
            if h in pk_hash:
                hit[idx] = pk_hash[h]
        for i, j in near_dup_pairs(X, P, threshold=args.near_dup):
            hit.setdefault(i, j)
        if hit:
            pos = sorted(hit)
            excluded = df.iloc[pos].copy()
            excluded["MATCHED_PROTECTED_SET"] = [protect[hit[i]][0] for i in pos]
            df = df.drop(df.index[pos]).copy()
    report["excluded_overlap"] = int(len(excluded))

    # 3) Tam tekrarlar: aynı anahtar, çelişkili etiket -> inceleme
    df["_prio"] = df["DATA_ORIGIN"].map(ORIGIN_PRIORITY).fillna(9)
    conflict_hashes = df.groupby("NORM_HASH")["LABEL_STR"].nunique()
    conflict_hashes = set(conflict_hashes[conflict_hashes > 1].index)
    to_review(df["NORM_HASH"].isin(conflict_hashes), "conflicting_labels_exact_duplicate")
    before = len(df)
    df = df.sort_values(["_prio"]).drop_duplicates("NORM_HASH", keep="first")
    report["exact_duplicates_removed"] = int(before - len(df))
    df = df.reset_index(drop=True)

    # 4) Yakın kopya / şablon grupları
    keys = df["_key"].tolist()
    _, X = _vectorize(keys, keys)
    uf = UnionFind(len(df))
    for i, j in near_dup_pairs(X, threshold=args.near_dup):
        uf.union(i, j)
    if "PAIR_ID" in df:  # bir çiftin iki yarısı hep aynı grupta (aynı split) kalır
        first = {}
        for i, pid in enumerate(df["PAIR_ID"]):
            if isinstance(pid, str) and pid:
                uf.union(first.setdefault(pid, i), i)
    roots = [uf.find(i) for i in range(len(df))]
    df["TEMPLATE_GROUP"] = [f"TG{r:06d}" for r in roots]
    grp_labels = df.groupby("TEMPLATE_GROUP")["LABEL_STR"].nunique()
    mixed = set(grp_labels[grp_labels > 1].index)
    df.loc[df["TEMPLATE_GROUP"].isin(mixed), "NOTES"] += ";mixed_label_template_group"
    report["template_groups"] = int(df["TEMPLATE_GROUP"].nunique())
    report["mixed_label_groups"] = len(mixed)

    pool_all = df.copy()

    # 5) Şablon başına en fazla K kayıt
    df = (df.sample(frac=1.0, random_state=args.seed)
            .groupby("TEMPLATE_GROUP", group_keys=False).head(args.max_per_template))
    report["after_template_cap"] = int(len(df))

    # 6) Kaynak payı sınırı (sınıf içinde) ve sentetik pay sınırı
    kept = []
    for label, part in df.groupby("LABEL_STR"):
        counts = part["SOURCE_NAME"].value_counts()
        if len(counts) > 1 and counts.iloc[0] / counts.sum() > args.max_source_share:
            top = counts.index[0]
            others = counts.sum() - counts.iloc[0]
            allowed = int(args.max_source_share * others / (1 - args.max_source_share))
            top_rows = part[part["SOURCE_NAME"] == top].sample(allowed, random_state=args.seed)
            part = pd.concat([part[part["SOURCE_NAME"] != top], top_rows])
        kept.append(part)
    df = pd.concat(kept)
    syn = df["DATA_ORIGIN"].isin(["SYNTHETIC_TR", "TRANSLATED_TR"])
    max_syn = int(args.max_synthetic_share * (~syn).sum() / (1 - args.max_synthetic_share))
    if syn.sum() > max_syn:
        drop = df[syn].sample(int(syn.sum() - max_syn), random_state=args.seed).index
        df = df.drop(drop)
    report["after_source_and_synthetic_caps"] = int(len(df))

    # 7) Split: OOD kaynaklar ayrı; geri kalan StratifiedGroupKFold ile
    from sklearn.model_selection import StratifiedGroupKFold
    df["SPLIT"] = "train"
    ood = df["SOURCE_NAME"].isin(args.ood_source)
    df.loc[ood, "SPLIT"] = "val_ood"
    rest = df[~ood]
    sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    try:
        _, val_idx = next(sgkf.split(rest, rest["LABEL_STR"], rest["TEMPLATE_GROUP"]))
    except ValueError as exc:
        raise SystemExit(f"Split kurulamadı (sınıf başına yeterli şablon grubu yok): {exc}\n"
                         f"Gruplar: {rest.groupby('LABEL_STR')['TEMPLATE_GROUP'].nunique().to_dict()}")
    df.loc[rest.index[val_idx], "SPLIT"] = "val_id"
    # hedefli çiftlerin bulunduğu şablon grupları bütünüyle train'e alınır
    targeted_groups = set(df.loc[df["SOURCE_NAME"] == "TARGETED_PAIRS", "TEMPLATE_GROUP"])
    df.loc[df["TEMPLATE_GROUP"].isin(targeted_groups) & (df["SPLIT"] == "val_id"), "SPLIT"] = "train"
    # sentetik/çeviri kayıtlar validation'a girmez (grubu bölmemek için atılır)
    syn_val = df["SPLIT"].str.startswith("val") & df["DATA_ORIGIN"].isin(["SYNTHETIC_TR", "TRANSLATED_TR"])
    report["synthetic_dropped_from_val"] = int(syn_val.sum())
    df = df[~syn_val]

    # 8) Şemaya getir ve yaz
    def finalize(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        frame["LABEL"] = frame["LABEL_STR"].map(CLASS_TO_ID)
        frame["LABEL_NAME"] = frame["LABEL_STR"].map(NEW_TAXONOMY)
        frame["IS_HARD_NEGATIVE"] = frame.get("IS_HARD_NEGATIVE", pd.Series(0, index=frame.index)).fillna(0).astype(int)
        frame["IS_SHORT_PHISHING"] = ((frame["LABEL_STR"] == "phishing")
                                      & (frame["CHAR_COUNT"] <= 100)).astype(int)
        frame["ID"] = ["V4L_" + h[:12] for h in frame["NORM_HASH"]]
        for col in SCHEMA:
            if col not in frame:
                frame[col] = ""
        return frame[SCHEMA + [c for c in frame.columns if c not in SCHEMA and not c.startswith("_")]]

    pool_all["SPLIT"] = pool_all["NORM_HASH"].map(dict(zip(df["NORM_HASH"], df["SPLIT"]))).fillna("unused")
    finalize(pool_all).to_csv(out_dir / "pool_all.csv", index=False, encoding="utf-8")
    for split in ("train", "val_id", "val_ood"):
        finalize(df[df["SPLIT"] == split]).to_csv(out_dir / f"{split}.csv", index=False, encoding="utf-8")
    review_df = pd.concat(review) if review else pd.DataFrame(columns=["TEXT"])
    review_df.drop(columns=[c for c in review_df.columns if c.startswith("_")]).to_csv(
        out_dir / "review_queue.csv", index=False, encoding="utf-8")
    excluded.drop(columns=[c for c in excluded.columns if c.startswith("_")], errors="ignore").to_csv(
        out_dir / "excluded_overlap.csv", index=False, encoding="utf-8")

    # Bulwark değerlendirme dosyaları
    if not bulwark.empty:
        real = bulwark[(bulwark["subset"] == "real_sms")]
        amb = real.get("ambiguous", pd.Series(False, index=real.index)).map(lambda v: v is True or str(v).lower() == "true")
        report["bulwark_ambiguous_excluded"] = int(amb.sum())
        report["bulwark_ambiguous_by_label"] = real[amb]["label_v3"].value_counts().to_dict()
        # Belirsiz işaretli satırlar (18.12: neredeyse tamamı bahis 'fraud') başlık metriğine
        # girmez; ayrı bir teşhis dosyası olarak raporlanır.
        amb_rows = real[amb].rename(columns={"label_v3": "expected"})
        amb_rows.reindex(columns=["text", "expected", "label", "category", "channel", "sender_type",
                                  "difficulty", "eval_split"]).assign(
            id=[f"BW_amb_{i:03d}" for i in range(len(amb_rows))]).to_csv(
            out_dir / "eval" / "bulwark_real_sms_ambiguous.csv", index=False, encoding="utf-8")
        real = real[~amb].copy()
        real["orig_split"] = real["eval_split"]
        report["bulwark_original_split"] = pd.crosstab(real["orig_split"], real["label_v3"]).to_dict(orient="index")
        if args.bulwark_split == "resplit":
            # Orijinal dev'de fraud çok az (18.12 ölçümü: 4). Göndericiye göre gruplu,
            # sınıf dengeli yeniden bölme: aynı gönderici iki tarafta olmaz.
            from sklearn.model_selection import StratifiedGroupKFold
            sender = real.get("sender", pd.Series("", index=real.index)).fillna("").astype(str)
            fallback = real.get("sender_type", pd.Series("", index=real.index)).fillna("").astype(str)
            groups = sender.where(sender.str.strip() != "", "type:" + fallback)
            sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=args.seed)
            _, test_idx = next(sgkf.split(real, real["label_v3"], groups))
            real["eval_split"] = "dev"
            real.iloc[test_idx, real.columns.get_loc("eval_split")] = "test"
            report["bulwark_resplit_groups_overlap"] = len(
                set(groups[real["eval_split"] == "dev"]) & set(groups[real["eval_split"] == "test"]))
        report["bulwark_split_mode"] = args.bulwark_split
        for split in ("dev", "test"):
            part = real[real["eval_split"] == split]
            path = out_dir / "eval" / f"bulwark_real_sms_{split}.csv"
            part.rename(columns={"label_v3": "expected"}).reindex(
                columns=["text", "expected", "label", "category", "channel", "sender_type", "difficulty",
                         "orig_split"]
            ).assign(id=[f"BW_{split}_{i:03d}" for i in range(len(part))]).to_csv(
                path, index=False, encoding="utf-8")
            path.with_suffix(".csv.sha256").write_text(file_sha256(path) + "\n", encoding="utf-8")
            report[f"bulwark_real_sms_{split}"] = part["label_v3"].value_counts().to_dict()
        hard = bulwark[bulwark["subset"] != "real_sms"].rename(columns={"label_v3": "expected"})
        hard.assign(id=[f"BW_hard_{i:03d}" for i in range(len(hard))])[
            ["id", "text", "expected", "subset", "pair"] if "pair" in hard else ["id", "text", "expected", "subset"]
        ].to_csv(out_dir / "eval" / "bulwark_hard_sets.csv", index=False, encoding="utf-8")

    # Rapor
    def crosstab(frame, col):
        return pd.crosstab(frame[col], frame["LABEL_STR"]).to_dict(orient="index")

    final = df
    report["final_by_split_label"] = pd.crosstab(final["SPLIT"], final["LABEL_STR"]).to_dict(orient="index")
    report["final_by_source_label"] = crosstab(final, "SOURCE_NAME")
    report["final_by_origin_label"] = crosstab(final, "DATA_ORIGIN")
    report["final_by_verification_label"] = crosstab(final, "VERIFICATION_STATUS")
    report["final_char_len_median_by_label"] = final.groupby("LABEL_STR")["CHAR_COUNT"].median().to_dict()
    report["review_queue_by_reason"] = (review_df["REVIEW_REASON"].value_counts().to_dict()
                                        if len(review_df) else {})
    report["short_phishing_le100"] = int(((final["LABEL_STR"] == "phishing") & (final["CHAR_COUNT"] <= 100)).sum())
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                                         encoding="utf-8")
    (out_dir / "report.md").write_text(render_md(report), encoding="utf-8")
    return report


def render_md(r: dict) -> str:
    lines = ["# V4-lite veri havuzu raporu", "",
             "Sayılar bu çalıştırmaya aittir; gerçek ve sentetik kayıtlar ayrı gösterilir.", ""]
    for key in ("load_errors", "loaded_by_source", "protected_texts", "excluded_overlap", "exact_duplicates_removed",
                "template_groups", "mixed_label_groups", "after_template_cap",
                "after_source_and_synthetic_caps", "synthetic_dropped_from_val", "short_phishing_le100",
                "review_queue_by_reason", "final_by_split_label", "final_by_origin_label", "final_by_verification_label",
                "final_by_source_label", "final_char_len_median_by_label",
                "bulwark_split_mode", "bulwark_original_split", "bulwark_resplit_groups_overlap",
                "bulwark_real_sms_dev", "bulwark_real_sms_test", "bulwark_ambiguous_excluded",
                "bulwark_ambiguous_by_label"):
        if key in r:
            lines += [f"## {key}", "", "```", json.dumps(r[key], ensure_ascii=False, indent=2, default=str),
                      "```", ""]
    return "\n".join(lines)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--local", action="append", default=[], help="yerel havuz CSV'si (tekrarlanabilir)")
    p.add_argument("--protect", action="append", default=[],
                   help="eğitime girmemesi gereken ek değerlendirme CSV'si (ör. FINAL_CHALLENGE_V1.csv)")
    p.add_argument("--targeted", action="append", default=[],
                   help="hedefli karşıt-çift CSV'si; yalnız review_status=approved satırlar alınır")
    p.add_argument("--ood-source", action="append", default=[],
                   help="tamamen OOD validation'a ayrılacak kaynak adı (SOURCE_NAME)")
    p.add_argument("--out", default=str(DATA_DIR))
    p.add_argument("--near-dup", type=float, default=0.85, help="yakın kopya kosinüs eşiği")
    p.add_argument("--max-per-template", type=int, default=5)
    p.add_argument("--max-source-share", type=float, default=0.40)
    p.add_argument("--max-synthetic-share", type=float, default=0.25)
    p.add_argument("--max-masks", type=int, default=2, help="bu kadar [MASK] varsa inceleme kuyruğuna")
    p.add_argument("--olta-limit", type=int, default=1500, help="0 = OLTA-TR kullanma")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--bulwark-split", choices=["resplit", "original"], default="resplit",
                   help="resplit: göndericiye göre gruplu, sınıf dengeli 50/50 dev/test (varsayılan)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> int:
    report = build(parse_args(argv))
    print(json.dumps({k: report[k] for k in ("final_by_split_label", "excluded_overlap",
                                             "review_queue_by_reason") if k in report},
                     ensure_ascii=False, indent=2, default=str))
    print(f"Ayrıntı: {Path(parse_args(argv).out) / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
