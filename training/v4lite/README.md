# V4-lite: veri hazırlığı ve değerlendirme (Gün 1)

Plan: [ScamShield TR model iyileştirme planı](https://claude.ai/artifact/T8kPNQyVNjcpqAFMYbuMxr).
Bu klasör yalnız veri ve değerlendirme içindir; uygulama (app.py) bundan etkilenmez.
V4-lite henüz EĞİTİLMEDİ; buradaki betikler eğitime hazırlıktır.

## Çalıştırma (Windows PowerShell, proje kökü, .venv aktif)

```powershell
# 1) Açık lisanslı setleri indir (CC BY 4.0: Bulwark, IMC25, UCI Turkish Spam, OLTA-TR)
python -m training.v4lite.fetch_open_data

# 2) Havuzu kur. Yerel V4 dosyalarını ve challenge setini ver:
python -m training.v4lite.build_pool `
  --local "<yerel-veri-klasoru>\v3_master_reviewed_pool.csv" `
  --local "<yerel-veri-klasoru>\v4_unique_candidates.csv" `
  --protect "C:\...\FINAL_CHALLENGE_V1.csv"

# 3) Kısayol kontrolü (çıkış kodu 2 = uzunluk kısayolu var, eğitim durur)
python -m training.v4lite.shortcut_check

# 4) V3 baseline: Bulwark gerçek SMS dev seti (model ağırlıkları models\berturk_v3_optimized altında)
python -m training.v4lite.eval_external --model v3
python -m training.v4lite.eval_external --model v3 --cases tests\data\diagnostic_cases.csv

# Testler
python -m pytest -q tests\test_v4lite.py
```

Hedefli karşıt-çiftler: `training/v4lite/targeted/minimal_pairs_v1.csv`. En kolay inceleme: `python -m training.v4lite.review_pairs` (çiftleri tek tek gösterir). Elle düzenlemek isterseniz doğru bulduğunuz satırda `review_status` değerini `approved` yapın (yanlışsa etiketi düzeltin ya da `rejected` yazın). build_pool'a `--targeted training\v4lite\targeted\minimal_pairs_v1.csv` ekleyin; yalnız onaylı satırlar eğitime girer, hep train tarafında kalır.

`--local` dosyalarında metin/etiket sütunu otomatik bulunur (`text`/`TEXT`,
`label`/`LABEL`/`LABEL_NAME` ...). Bulunamazsa betik sütun adlarını yazdırıp durur.

## Ne yapıyor

| Adım | Kural |
|---|---|
| Normalleştirme | `modules/text_normalize_v4.py`: V3 kuralları + B001/B002 gönderici kodları ve Mersis -> yer tutucu; diğer veri setlerinin `<URL>`, `<PHONE_NUMBER>` etiketleri ortak yer tutucuya; `<NAMED_ENTITY>` gibi içerik kaybı etiketleri silinir (kaynak kısayolu olmasın). |
| Koruma | Bulwark (tüm alt kümeler), `tests/data/diagnostic_cases.csv` ve `--protect` setleriyle aynı ya da çok benzer (karakter n-gram kosinüs >= 0.85) kayıtlar havuzdan atılır -> `excluded_overlap.csv`. |
| İnceleme kuyruğu | Etiketi UNCERTAIN/tanınmayan, aynı metinde çelişkili etiketli, 2+ içerik-kaybı maskeli kayıtlar eğitime girmez -> `review_queue.csv`. |
| Şablon grubu | Rakam varyantları ve yakın kopyalar aynı `TEMPLATE_GROUP`. Grup train/val arasında bölünmez. |
| Denge | Şablon başına en çok 5 kayıt; bir kaynak bir sınıfın en çok %40'ı; sentetik/çeviri en çok %25. Hepsi parametre. |
| Split | `StratifiedGroupKFold` ile `val_id`; `--ood-source` ile verilen kaynaklar tamamen `val_ood`. Sentetik kayıt validation'a girmez. |
| Bulwark | `eval/bulwark_real_sms_dev.csv` (kalibrasyon/eşik/model seçimi), `..._test.csv` (SHA-256 kilitli, yalnız `--final` ile bir kez). `ambiguous=true` satırlar çıkarılır. |

## Bilinen sınırlamalar

- IMC25'in 95 Türkçe satırının çoğunda `<NAMED_ENTITY>` maskesi kelimeleri silmiş;
  2+ maskeli olanlar inceleme kuyruğuna gider. Kullanılabilir gerçek kısa scam sayısı
  bu yüzden küçük kalır (yerel denemede ~22).
- IMC25 `scam_type=spam` satırları (ör. MediaMarkt kampanyası) PROMOTION adayıdır,
  `LABEL_CONFIDENCE=LOW`.
- Bulwark tek bir kişinin gelen kutusu; fraud'un büyük kısmı yasa dışı bahis.
  Raporda bu sınırlama yazılmalı.
- OLTA-TR LLM ile üretilmiş sentetik e-postadır; gerçek veri gibi raporlanmaz.
- Lisansı belirsiz setler (TurkishSMS-Collection, akuysal/turkishSMS-ds,
  anilguven/turkish_spam_email) bu betiklerde indirilmez.
