"""Birden çok V4-lite checkpoint'ini (seed'ler) birkaç sette V3 ile karşılaştırır.

    python -m training.v4lite.compare_runs \\
        --model-dir models/v4l_base_s42 --model-dir models/v4l_base_s13 --model-dir models/v4l_base_s7 \\
        --cases data/v4lite/eval/bulwark_real_sms_dev.csv --cases tests/data/diagnostic_cases.csv

Her set için V3 satır dosyası reports/v4lite_eval/V3_<set adı>.csv olmalı
(önce: python -m training.v4lite.eval_external --model v3 --cases <set>).
Çıktı: her model × set için macro-F1, sınıf recall'ları, V3'e göre eşli bootstrap farkı;
ardından seed ortalaması ± std. Markdown tablo olarak reports/v4lite_eval/compare.md'ye yazılır.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from training.v4lite import eval_external
from training.v4lite.common import CLASSES


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", action="append", required=True)
    ap.add_argument("--cases", action="append", required=True)
    ap.add_argument("--baseline", default="V3")
    args = ap.parse_args(argv)
    out_dir = eval_external.OUT_DIR

    results = []
    for cases in args.cases:
        stem = Path(cases).stem
        base_csv = out_dir / f"{args.baseline}_{stem}.csv"
        if not base_csv.exists():
            raise SystemExit(f"{base_csv} yok. Önce: python -m training.v4lite.eval_external --model v3 --cases {cases}")
        base = json.loads(base_csv.with_suffix(".json").read_text(encoding="utf-8"))
        results.append({"set": stem, "model": args.baseline, "macro_f1": base["macro_f1"],
                        **{f"R_{c}": base["per_class"][c]["recall"] for c in CLASSES},
                        "diff": None, "ci": None, "sig": None, "support": base["support"]})
        for md in args.model_dir:
            name = Path(md).name
            eval_external.main(["--model-dir", md, "--cases", cases, "--compare", str(base_csv)])
            m = json.loads((out_dir / f"{name}_{stem}.json").read_text(encoding="utf-8"))
            pc = m["paired_vs_compare"]
            results.append({"set": stem, "model": name, "macro_f1": m["macro_f1"],
                            **{f"R_{c}": m["per_class"][c]["recall"] for c in CLASSES},
                            "diff": pc["diff"], "ci": pc["ci95"], "sig": pc["ci_excludes_zero"],
                            "support": m["support"]})

    lines = ["| set | model | macro-F1 | R normal | R spam | R phishing | fark vs V3 | %95 GA | anlamlı |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        ci = f"{r['ci'][0]:+.3f}..{r['ci'][1]:+.3f}" if r["ci"] else ""
        diff = f"{r['diff']:+.3f}" if r["diff"] is not None else ""
        sig = "" if r["sig"] is None else ("evet" if r["sig"] else "hayır")
        lines.append(f"| {r['set']} | {r['model']} | {r['macro_f1']:.3f} | {r['R_normal']:.2f} | {r['R_spam']:.2f} "
                     f"| {r['R_phishing']:.2f} | {diff} | {ci} | {sig} |")
    lines += ["", "Seed ortalaması ± std (V3 hariç):", ""]
    for stem in dict.fromkeys(r["set"] for r in results):
        rs = [r for r in results if r["set"] == stem and r["diff"] is not None]
        f1 = np.array([r["macro_f1"] for r in rs])
        d = np.array([r["diff"] for r in rs])
        sup = rs[0]["support"] if rs else {}
        lines.append(f"- {stem} (n={sup}): macro-F1 {f1.mean():.3f} ± {f1.std():.3f}; V3'e fark {d.mean():+.3f} ± "
                     f"{d.std():.3f}; anlamlı seed sayısı {sum(r['sig'] for r in rs)}/{len(rs)}")
    text = "\n".join(lines)
    (out_dir / "compare.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
