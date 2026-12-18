"""Değerlendirme metrikleri (yalnız numpy). Accuracy tek başına raporlanmaz."""

from __future__ import annotations

import numpy as np

from training.v4lite.common import CLASSES


def _ids(labels):
    index = {c: i for i, c in enumerate(CLASSES)}
    return np.array([index[x] for x in labels], dtype=int)


def confusion(y_true, y_pred, k=len(CLASSES)):
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class(cm):
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return prec, rec, f1


def macro_f1_ids(y_true, y_pred, present=None):
    cm = confusion(y_true, y_pred)
    _, _, f1 = per_class(cm)
    present = present if present is not None else np.unique(y_true)
    return float(f1[present].mean())


def ece(probs, y_true, bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y_true[m]).mean() - conf[m].mean())
    return float(total)


def brier(probs, y_true):
    onehot = np.eye(probs.shape[1])[y_true]
    return float(((probs - onehot) ** 2).sum(1).mean())


def bootstrap_macro_f1(y_true, y_pred, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        vals.append(macro_f1_ids(y_true[idx], y_pred[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_bootstrap(y_true, pred_a, pred_b, n=2000, seed=0):
    """macro-F1(b) - macro-F1(a) farkı ve %95 güven aralığı."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        present = np.unique(y_true[idx])
        diffs.append(macro_f1_ids(y_true[idx], pred_b[idx], present)
                     - macro_f1_ids(y_true[idx], pred_a[idx], present))
    point = macro_f1_ids(y_true, pred_b) - macro_f1_ids(y_true, pred_a)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "ci95": [float(lo), float(hi)], "ci_excludes_zero": bool(lo > 0 or hi < 0)}


def coverage_risk(probs, y_true, thresholds=(0.0, 0.5, 0.6, 0.7, 0.8, 0.9)):
    conf, pred = probs.max(1), probs.argmax(1)
    out = []
    for t in thresholds:
        keep = conf >= t
        out.append({
            "threshold": t,
            "coverage": float(keep.mean()),
            "error_rate_on_covered": float((pred[keep] != y_true[keep]).mean()) if keep.any() else None,
            "abstained": int((~keep).sum()),
        })
    return out


def summarize(expected, predicted, probs=None, ci=True):
    y, p = _ids(expected), _ids(predicted)
    cm = confusion(y, p)
    prec, rec, f1 = per_class(cm)
    present = np.unique(y)
    res = {
        "n": int(len(y)),
        "support": {c: int(cm[i].sum()) for i, c in enumerate(CLASSES)},
        "macro_f1": float(f1[present].mean()),
        "accuracy": float((y == p).mean()),
        "per_class": {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i])}
                      for i, c in enumerate(CLASSES)},
        "confusion_matrix": {"rows=expected, cols=predicted": list(CLASSES), "matrix": cm.tolist()},
    }
    if ci:
        res["macro_f1_ci95"] = bootstrap_macro_f1(y, p)
    if probs is not None:
        probs = np.asarray(probs, dtype=float)
        res["ece"] = ece(probs, y)
        res["brier"] = brier(probs, y)
        res["coverage_risk"] = coverage_risk(probs, y)
    return res
