import csv
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from modules.text_normalize_v4 import count_foreign_masks, normalize_v4
from training.v4lite import build_pool
from training.v4lite.common import map_label, template_key
from training.v4lite.metrics import paired_bootstrap, summarize


class NormalizeV4Tests(unittest.TestCase):

    def test_sender_code_masked(self):
        self.assertIn("[GONDERICI_KODU]", normalize_v4("Hesabınıza 500 TL yatırıldı. B002"))
        self.assertNotIn("B002", normalize_v4("FAST ile 500 TL geldi B002"))

    def test_foreign_tags_unified(self):
        text = "Hesabınız <NAMED_ENTITY> bloke. <URL> tıklayın, <PHONE_NUMBER>"
        out = normalize_v4(text)
        self.assertEqual(out.count("[URL]"), 1)
        self.assertIn("[PHONE]", out)
        self.assertNotIn("NAMED_ENTITY", out)
        self.assertNotIn("[MASK]", out)
        self.assertEqual(count_foreign_masks(text), 1)

    def test_bulwark_placeholders(self):
        out = normalize_v4("Ad Soyad 0500 000 00 00 numarasından aradı, TR00 0000 0000 0000 0000 0000 00")
        self.assertIn("[PHONE]", out)
        self.assertIn("[IBAN]", out)

    def test_v3_rules_kept(self):
        out = normalize_v4("Giriş: https://example.com şifre: 1234")
        self.assertIn("[URL]", out)
        self.assertIn("[SECRET]", out)

    def test_template_key_merges_number_variants(self):
        a = template_key(normalize_v4("Kartınızla 250 TL işlem yapıldı."))
        b = template_key(normalize_v4("Kartinizla 1.999 TL islem yapildi"))
        self.assertEqual(a, b)

    def test_map_label(self):
        self.assertEqual(map_label("fraud"), "phishing")
        self.assertEqual(map_label(1), "spam")
        self.assertEqual(map_label("2.0"), "phishing")
        self.assertEqual(map_label("legitimate"), "normal")
        self.assertIsNone(map_label("UNCERTAIN"))
        self.assertIsNone(map_label(""))


class MetricsTests(unittest.TestCase):

    def test_perfect_and_confusion(self):
        y = ["normal", "spam", "phishing", "phishing"]
        res = summarize(y, y, np.eye(3)[[0, 1, 2, 2]])
        self.assertEqual(res["macro_f1"], 1.0)
        self.assertEqual(res["confusion_matrix"]["matrix"][2][2], 2)
        self.assertAlmostEqual(res["ece"], 0.0)

    def test_paired_bootstrap_detects_improvement(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 3, 300)
        a = np.where(rng.random(300) < 0.5, y, (y + 1) % 3)
        b = np.where(rng.random(300) < 0.95, y, (y + 1) % 3)
        res = paired_bootstrap(y, a, b, n=300)
        self.assertGreater(res["diff"], 0)
        self.assertTrue(res["ci_excludes_zero"])


class BuildPoolTests(unittest.TestCase):

    def test_loose_csv_with_unquoted_commas_and_newlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trspam.csv"
            path.write_text("text,classification\nMerhaba, yarın 10da.,normal\n"
                            "KAZANDINIZ, hemen\ntıklayın, son gün,spam\n", encoding="cp1254")
            rows = build_pool._parse_loose_csv(path)
        self.assertEqual(rows, [("Merhaba, yarın 10da.", "normal"),
                                ("KAZANDINIZ, hemen\ntıklayın, son gün", "spam")])

    def test_v4_candidates_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v4_unique_candidates.csv"
            with path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["candidate_id", "template_group", "text", "sources", "legacy_labels",
                            "exact_label_conflict", "group_label_conflict", "protected", "v4_label",
                            "approved_for_training"])
                w.writerow(["c1", "g1", "Kampanya başladı %20 indirim", "SrcA|SrcB", "1", "False", "False",
                            "False", "PROMOTION", "True"])
                w.writerow(["c2", "g2", "Kodunuzu bana iletin", "SrcA", "2", "False", "False", "False", "", ""])
                w.writerow(["c3", "g3", "Test seti mesajı", "SrcA", "0", "False", "False", "True", "NORMAL", ""])
                w.writerow(["c4", "g4", "Çelişkili mesaj", "SrcA", "0|2", "True", "False", "False", "", ""])
                w.writerow(["c5", "g5", "Ne olduğu belli değil", "SrcA", "0", "False", "False", "False",
                            "UNCERTAIN", ""])
            protect = []
            rows = build_pool.load_local(path, protect)
        by_text = {r["TEXT"]: r for r in rows}
        self.assertEqual(protect, [("protected:v4_unique_candidates.csv", "Test seti mesajı")])
        self.assertNotIn("Test seti mesajı", by_text)
        self.assertEqual(by_text["Kampanya başladı %20 indirim"]["LABEL_STR"], "spam")
        self.assertEqual(by_text["Kampanya başladı %20 indirim"]["SOURCE_NAME"], "SrcA")
        self.assertEqual(by_text["Kodunuzu bana iletin"]["LABEL_STR"], "phishing")
        self.assertEqual(by_text["Kodunuzu bana iletin"]["VERIFICATION_STATUS"], "legacy_label_unverified")
        self.assertTrue(by_text["Çelişkili mesaj"]["PRE_REVIEW"])
        self.assertEqual(by_text["Ne olduğu belli değil"]["PRE_REVIEW"], "v4_label_uncertain")

    def test_lenient_csv_unclosed_quote(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "phishing.csv"
            body = "a,b\n" + "".join(f"x{i},y{i}\n" for i in range(20)) + '"bozuk,satir\nz,w\n'
            path.write_text(body, encoding="utf-8")
            df = build_pool._read_csv(path, lenient=True)
        self.assertGreaterEqual(len(df), 19)

    def test_end_to_end_excludes_protected_and_keeps_groups_apart(self):
        random.seed(3)
        words = ("ev okul araba kitap çay kahve yarın akşam toplantı proje market tatil deniz film "
                 "maç kampanya fırsat indirim hediye puan kart hesap şifre kod link onay kargo fatura").split()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw = tmp / "raw"
            (raw / "bulwark" / "data").mkdir(parents=True)
            leak = "Kartınızla 250 TL işlem yapıldı. B002"
            with (raw / "bulwark" / "data" / "real_sms.jsonl").open("w", encoding="utf-8") as f:
                for i, split in enumerate(["dev", "test"] * 6):
                    f.write(json.dumps({"text": f"{leak} {i}", "label": ["legitimate", "fraud"][i % 4 < 2],
                                        "eval_split": split, "sender": f"S{i // 2}",
                                        "ambiguous": i == 0}, ensure_ascii=False) + "\n")
            local = tmp / "pool.csv"
            with local.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["text", "label", "source_dataset"])
                for i in range(600):
                    lab = ["normal", "spam", "phishing"][i % 3]
                    w.writerow([" ".join(random.choice(words) for _ in range(random.randint(5, 20))),
                                lab, random.choice(["A", "A", "B", "C"])])
                w.writerow(["Kartinizla 999 TL islem yapildi B002", "normal", "A"])  # Bulwark sızıntısı
                w.writerow(["ne olduğu belli olmayan bir mesaj", "UNCERTAIN", "A"])
            old = build_pool.RAW_DIR
            build_pool.RAW_DIR = raw
            try:
                report = build_pool.build(build_pool.parse_args(["--local", str(local), "--out", str(tmp / "out")]))
            finally:
                build_pool.RAW_DIR = old

            self.assertGreaterEqual(report["excluded_overlap"], 1)
            self.assertEqual(report["review_queue_by_reason"].get("v4_label_uncertain"), 1)
            import pandas as pd
            train = pd.read_csv(tmp / "out" / "train.csv")
            val = pd.read_csv(tmp / "out" / "val_id.csv")
            self.assertFalse(train["TEXT"].str.contains("B002").any())
            self.assertFalse(set(train["TEMPLATE_GROUP"]) & set(val["TEMPLATE_GROUP"]))
            dev = pd.read_csv(tmp / "out" / "eval" / "bulwark_real_sms_dev.csv")
            test = pd.read_csv(tmp / "out" / "eval" / "bulwark_real_sms_test.csv")
            self.assertEqual(len(dev) + len(test), 11)  # ambiguous=True satır çıkarıldı
            self.assertEqual(report["bulwark_resplit_groups_overlap"], 0)
            self.assertEqual(set(dev["expected"]), {"normal", "phishing"})
            self.assertTrue((tmp / "out" / "eval" / "bulwark_real_sms_test.csv.sha256").exists())


class ReviewPairsTests(unittest.TestCase):

    def test_review_writes_status(self):
        from training.v4lite import review_pairs
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mp.csv"
            fields, rows0 = review_pairs.load(review_pairs.DEFAULT)
            for r in rows0:
                r["review_status"] = "pending"
            review_pairs.save(path, fields, rows0)
            answers = iter(["", "2", "s", "r", "", "q"])
            review_pairs.main(["--file", str(path)], ask=lambda _p: next(answers))
            rows = list(csv.DictReader(path.open(encoding="utf-8")))
        self.assertEqual([r["review_status"] for r in rows[:4]], ["approved", "approved", "rejected", "approved"])
        self.assertEqual(rows[3]["label"], "spam")


if __name__ == "__main__":
    unittest.main()
