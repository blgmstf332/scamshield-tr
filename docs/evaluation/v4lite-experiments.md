# V4-lite yeniden eğitim deneyleri ve V3 kalibrasyonu

**Tarih:** 2026-12-18 / 2026-12-19
**Proje:** ScamShield TR
**Branch:** `claude/project-thread-bpg32x` (PR 10)
**Kapsam:** BERTurk'ü temizlenmiş açık veriyle yeniden eğitme denemeleri, V3 ile eşli karşılaştırma, V3 sıcaklık kalibrasyonu ve "Belirsiz" eşiği.

> Özet: Yeniden eğitilen modeller (V4-lite) önceden belirlenen kabul kuralını geçemedi. Uygulamada **V3 kalır**. V3'e sıcaklık kalibrasyonu (T = 4,40) ve kalibre skorlar üzerinde "Belirsiz" eşiği (0,60) eklendi. V4-lite'ın başarısızlığının ana nedeni olarak eğitim havuzundaki spam/phishing etiket semantiği gösterildi.

## 1. Soru ve karar kuralı

Soru: Mimari değişmeden, BERTurk'ü temizlenmiş ve kaynak/şablon gruplu bölünmüş veriyle yeniden eğitmek V3'ün gerçek mesajlardaki hatalarını azaltır mı?

Kabul kuralı (deneylerden önce belirlendi): Yeni model, iki modelin de görmediği setlerde V3'ü eşli bootstrap ile geçmeli, teşhis ve challenge setlerinde de V3'ten anlamlı ölçüde kötü olmamalı. Bu koşul sağlanmazsa V3 kalır.

Mimari değişikliği ve ayrı bir "uzman model" bilinçli olarak denenmedi. Gerekçe: Sorun veride (kaynak yanlılığı, etiket gürültüsü). Aynı veriyle eğitilen daha büyük ya da ayrı bir model aynı hatayı öğrenir.

## 2. Veri

### 2.1 Açık kaynaklar (lisans 18.12.2026'da kaynak sayfalarından kontrol edildi)

| Kaynak | Lisans | Köken | Rol |
|---|---|---|---|
| Bulwark Bench TR, real_sms (434) | CC BY 4.0 | gerçek | yalnız değerlendirme, eğitime girmez |
| Smishing-Dataset-IMC25 (95 TR) | CC BY 4.0 | gerçek | eğitim (73'ü maskeli olduğundan inceleme kuyruğunda) |
| UCI Turkish Spam V01 (825 okundu) | CC BY 4.0 | gerçek e-posta | eğitim |
| OLTA-TR | CC BY 4.0 | sentetik e-posta | eğitim, ≤ 600 ile sınırlı |

İzin gerektiren veri setleri kullanılmadı. Lisansı belirsiz olan kaynaklar (TurkishSMS-Collection, akuysal/turkishSMS-ds, anilguven/turkish_spam_email) açık lisanslı sayılmadı. Yerel V3/V4 havuzundaki eski kayıtlar "legacy_label_unverified" olarak işaretlendi.

### 2.2 Havuz kuralları

- V4 normalizasyonu: URL, telefon, IBAN, gönderici kodu (B0xx), Mersis yer tutucuları. Yabancı maske etiketleri kaldırıldı ve sayıldı.
- Bulwark, teşhis seti, challenge seti ve yerel korumalı kayıtlarla örtüşen 339 kayıt dışarıda bırakıldı.
- Tam kopyalar silindi, yakın kopyalar (char TF-IDF kosinüs ≥ 0,85) aynı gruba toplandı. Şablon başına en fazla 5 kayıt, tek kaynağın payı en fazla %40, sentetik payı en fazla %25.
- StratifiedGroupKFold ile şablon gruplu val_id bölmesi. Sentetik kayıtlar doğrulamadan çıkarıldı.
- 1|2 (spam mı phishing mi) etiket çelişkisi olan 511 kayıt dahil 3.330 kayıt inceleme kuyruğunda kaldı ve eğitime girmedi.
- Kısayol kontrolü: yalnız uzunlukla macro-F1 0,384, yüzey özellikleriyle 0,547 (durdurma eşiği 0,55).

### 2.3 Bulwark'ın yeniden bölünmesi

Orijinal dev bölmesinde net phishing yalnızca 4 kayıttı. Bahis dolandırıcılığı mesajlarının neredeyse tamamı "ambiguous" işaretli (125 kayıt). Bu kayıtlar ayrı bir teşhis dosyasına alındı. Dev ve test, gönderici grupları kesişmeyecek şekilde yeniden bölündü:

- dev: 96 normal / 56 spam / 3 phishing
- test: 97 normal / 56 spam / 1 phishing

Bu nedenle Bulwark **normal/spam ayrımını** ölçer, phishing başarısı için yetersizdir. Test seti yalnızca bir kez açıldı (bkz. §5).

## 3. Deneyler (Colab T4, dbmdz/bert-base-turkish-cased)

Ayarlar: max_length 128 (baş %67 + son), lr 2e-5, batch 32, sqrt ters frekans sınıf ağırlığı, label smoothing 0,05. Model seçimi val_id ve val_ood macro-F1 ortalamasına göre yapıldı.

| Deney | Sonuç |
|---|---|
| A. Sıfırdan, 4 epoch, seed 42 | val_id 0,90'dan 0,95'e çıkarken Bulwark dev ve OOD phishing 2. epoch'tan sonra düştü. Bu yüzden 2 epoch seçildi. |
| B. Sıfırdan, 2 epoch, 3 seed | Bulwark dev 0,556 ± 0,047 |
| C. B + 40 onaylı sentetik karşıt-çift | Bulwark dev 0,516 ± 0,017. **Fayda yok (negatif sonuç).** |
| D. V3'ten devam, lr 1e-5, 1 epoch, 3 seed (OOD kaynaklar eğitimde, OLTA yok) | Bulwark dev 0,560 ± 0,041 |

### 3.1 V3 ile eşli karşılaştırma (macro-F1, 3 seed ortalaması, fark = model − V3)

| Set | V3 | B (sıfırdan) | D (V3'ten devam) | Anlamlı seed |
|---|---|---|---|---|
| Bulwark real_sms dev (n=155) | 0,461 | +0,095 | +0,099 | 3/3 iyi |
| diagnostic_cases (n=126) | 0,692 | −0,302 | −0,293 | 3/3 kötü |
| FINAL_CHALLENGE_V1 (n=120, sentetik) | 0,579 | −0,084 | −0,081 | 1/3 kötü |
| Bulwark ambiguous, bahis (n=125) | 0,031 | −0,031 | −0,031 | 0/3 |

Yorum:

- Yeni modeller gerçek SMS'te yanlış alarmı azaltıyor. Bulwark dev'de normal recall V3'te 0,49, yeni modellerde yaklaşık 0,67–0,72.
- Phishing'i ise çok kaçırıyorlar. Teşhis setinde phishing recall V3'te 0,62, yeni modellerde yaklaşık 0,15. Kısa phishing mesajları çoğunlukla spam'e kayıyor.
- Bahis dolandırıcılığını iki model de neredeyse tamamen spam olarak sınıflandırıyor.
- **Karar: kabul edilmedi, V3 kalır.**

### 3.2 V3 OOD sonucu sızıntılı olabilir

Türk İçtihat (25 normal / 59 phishing) ve IMC25 (22 phishing) val_ood olarak ayrıldığında V3 0,924 macro-F1 aldı. Kaynak bazında V3 Türk İçtihat'ta %100, IMC25'te %45 doğru. Türk İçtihat kayıtları V3 dönemi havuzunda bulunuyor ve V3'ün bölme dosyaları kayıp. Bu yüzden bu skor bağımsız başarı olarak kullanılmadı.

## 4. Neden başarısız oldu: veri teşhisi

`training/v4lite/diagnose_neighbors.py`, model D (seed 42) tarafından spam denen 28 teşhis-seti phishing'i için havuzdaki en yakın 5 eğitim kaydına baktı:

- Komşu etiket dağılımı: spam 88, phishing 30, normal 22.
- Hata başına komşu çoğunluğu: 19 hatada spam, 5 hatada phishing, 4 hatada normal.
- En sık kaynak × etiket: "Turkish SMS Categories" spam (82 komşu).

Sonuç: Havuzda kısa scam'e benzeyen mesajlar büyük ölçüde "spam" olarak etiketli. Model bunu öğreniyor. V3 gibi phishing'i iyi tanıyan bir model bu havuzda tek epoch eğitilince bile phishing yeteneğini kaybediyor (deney D). Sorunun kaynağı mimari değil, kaynak etiket semantiği. Spam/phishing çelişkili 511 kayıt da aynı yönü gösteriyor.

Öneri (V4 veri çalışması için): Turkish SMS Categories'in spam sınıfı ve 1|2 çelişkili kayıtlar yeni taksonomiye (NORMAL/PROMOTION/SCAM/UNCERTAIN) göre örneklem bazında yeniden etiketlenmeden yeniden eğitim denenmemeli.

## 5. V3 kalibrasyonu ve "Belirsiz"

`training/v4lite/calibrate_v3.py`, V3 logit'leri üzerinde tek bir sıcaklık (T) değerini geliştirme verisinde (Bulwark dev + diagnostic_cases, n = 281) NLL'yi en aza indirecek şekilde seçti. Etiket (argmax) değişmez.

| | Önce | Sonra |
|---|---|---|
| T | 1 | 4,40 |
| NLL (geliştirme) | 1,834 | 0,723 |
| ECE (geliştirme) | 0,281 | 0,091 |
| ECE Bulwark dev | 0,323 | 0,168 |
| ECE diagnostic | 0,229 | 0,070 |
| ECE challenge (yalnız kontrol) | 0,394 | 0,144 |

V3 ciddi şekilde aşırı güvenliydi. Kalibrasyon, ayarda kullanılmayan challenge setinde de ECE'yi düşürdü.

"Belirsiz" eşiği, kalibre skorlar ve geliştirme verisi üzerinde seçildi: en yüksek olasılık < 0,60 ya da ilk iki olasılık farkı < 0,20 ise sonuç Belirsiz olur. Geliştirme verisinde kapsam 0,89; karar verilen mesajlarda hata 0,26, Belirsiz'e düşen mesajlarda hata 0,68. Eşik 0,70'te kapsam 0,78'e düşüyordu, bu uygulama için fazla bulundu. Eşikler aynı veride seçildiği için bu rakamlar iyimserdir.

Uygulama: `modules/calibration/berturk_v3.json` dosyası varsa `modules/berturk_v3.py` bunu okur. `SCAMSHIELD_DISABLE_CALIBRATION=1` ile kapatılabilir. Arayüz skorların kalibre olup olmadığını gösterir.

## 6. Bağımsız test: Bulwark real_sms test (tek seferlik, 19.12.2026)

V3 (kalibre, etiketler kalibrasyondan etkilenmez), n = 154 (97 normal / 56 spam / 1 phishing):

- macro-F1 0,587 (%95 GA 0,549–0,858). Tek phishing kaydı nedeniyle bu sayı anlamlı değildir. Normal ve spam F1 ortalaması 0,82.
- normal: P 1,00, R 0,66 (20 → spam, 13 → phishing)
- spam: P 0,73, R 0,98
- ECE 0,112 (kalibre)

Aynı karışıklık matrisinin farklı özetleri (yeni ölçüm değil; GA, matristen 5.000 bootstrap ile):

| Özet | Değer | %95 GA |
|---|---|---|
| Accuracy (3 sınıf) | 0,779 (120/154) | 0,708–0,844 |
| Macro-F1, normal + spam (tek phishing satırı hariç) | 0,817 | 0,753–0,874 |
| Macro-F1, normal vs zararlı/istenmeyen (spam+phishing birleşik) | 0,785 | 0,714–0,848 |
| Zararlı/istenmeyen yakalama (recall) | 1,00 (57/57) | — |
| Meşru mesajlarda yanlış alarm oranı | 0,34 (33/97) | 0,25–0,44 |

Tek phishing kaydı doğru tahmin edildi. 3 sınıflı macro-F1'i (0,587) düşüren şey, 14 mesajın yanlışlıkla phishing denmesi (phishing precision 0,07). Phishing sınıfı için bu test setinden sonuç çıkarılamaz.

Bulgu: Gerçek SMS'te V3'ün ana hatası, meşru mesajların üçte birini spam veya phishing olarak işaretlemesidir. Belirsiz eşiğinin bu yanlış alarmların ne kadarını yakaladığı test setinde ayrıca ölçülmedi.

## 6b. Ayrı phishing/dolandırıcılık değerlendirmesi (20.12.2026)

Bulwark gerçek SMS'te net phishing yalnızca 4 kayıt olduğu için, geliştirme kararlarında hiç kullanılmamış CC BY 4.0 kaynaklardan katmanlar kuruldu. Betik: `training/v4lite/eval_phishing.py`. Model: V3 (kalibre). "Uygulama", model ve davranış sinyallerinin birleşimini ifade eder (`final_verdict`). Hiçbir eşik bu sonuçlara göre seçilmedi. IMC25 mesajlarının hiçbirinin V3 havuzunda yakın benzeri yok (char TF-IDF kosinüs < 0,85).

P katmanlarındaki oran yakalama (recall), N katmanlarındaki oran yanlış alarmdır. Köşeli parantez içinde %95 Wilson güven aralığı verilmiştir.

| Katman | n | Model "phishing" | Model phishing veya spam | Uygulama "tehlikeli" | Uygulama herhangi bir uyarı |
|---|---|---|---|---|---|
| P1 IMC25 gerçek smishing, maskesiz | 22 | 0,45 [0,27–0,65] | 0,91 [0,72–0,97] | 0,45 [0,27–0,65] | 0,91 [0,72–0,97] |
| P2 IMC25 gerçek smishing, 2+ maske | 56 | 0,11 [0,05–0,21] | 0,82 [0,70–0,90] | 0,11 [0,05–0,21] | 0,84 [0,72–0,91] |
| P3 Bulwark gerçek fraud, bahis dışı | 7 | 0,29 [0,08–0,64] | 0,43 [0,16–0,75] | 0,43 [0,16–0,75] | 0,71 [0,36–0,92] |
| P4 Bulwark gerçek bahis fraud | 125 | 0,02 [0,00–0,06] | 1,00 [0,97–1,00] | 0,54 [0,45–0,62] | 1,00 [0,97–1,00] |
| P5 Bulwark sentetik zor fraud | 61 | 0,77 [0,65–0,86] | 0,84 [0,72–0,91] | 0,82 [0,71–0,90] | 0,87 [0,76–0,93] |
| N1 Bulwark gerçek meşru SMS | 193 | 0,12 [0,09–0,18] | 0,42 [0,36–0,50] | 0,14 [0,10–0,20] | 0,52 [0,45–0,59] |
| N2 Bulwark sentetik meşru | 37 | 0,14 [0,06–0,28] | 0,16 [0,08–0,31] | 0,14 [0,06–0,28] | 0,32 [0,20–0,49] |

Yorum:

- **Gerçek dolandırıcılık mesajlarının çoğunda kullanıcı uyarılıyor, ama tür çoğunlukla yanlış adlandırılıyor.** Maskesiz gerçek smishing'lerin %91'ine uyarı veriliyor, ancak yalnızca %45'i "phishing" olarak işaretleniyor; geri kalanı "spam" görünüyor. Bahis dolandırıcılığında uyarı oranı %100. Model bunların neredeyse tamamına spam diyor. Davranış sinyalleri yarısını "tehlikeli" seviyesine çıkarıyor.
- **Sentetik zor sette sonuç daha iyi** (model phishing 0,77). Bu, gerçek mesajlardaki performansın yerine geçmez.
- **Maskeleme kritik bilgiyi siliyor.** 2+ maskeli gerçek mesajlarda phishing etiketi 0,45'ten 0,11'e düşüyor. Proje kuralına uygun olarak bu katman ayrı raporlanmıştır.
- **Bedeli yanlış alarm.** Gerçek meşru SMS'lerin %52'si bir tür uyarı alıyor ("Belirsiz", "dikkat" ve "spam" dahil). "Tehlikeli" seviyesinde uyarı alanlar ise %14.
- Gerçek bahis dışı fraud örneği yalnızca 7 tane. Bu katmanın güven aralığı çok geniş.

## 7. Sınırlamalar

- Bulwark'ta net phishing çok az. Gerçek phishing için iki modelin de görmediği güvenilir bir test seti yok.
- diagnostic_cases ve challenge, geliştirme amaçlı setlerdir. Challenge tamamen sentetiktir (ai_reviewed_no_human).
- Kalibrasyon ve eşik aynı geliştirme verisinde seçildi.
- Karşıt-çiftler sentetiktir ve yalnızca 80 mesajdır. Etkisizlik sonucu bu ölçekle sınırlıdır.
- V3'ün eğitim bölmeleri kayıp olduğundan V3'ün hangi kayıtları gördüğü kesin bilinmiyor.

## 8. Yeniden üretim

Komutlar `training/v4lite/README.md` dosyasındadır. Veri çıktıları `data/v4lite/` altındadır (git'e girmez). Değerlendirme çıktıları `reports/v4lite_eval/` altındadır.
