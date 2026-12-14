# BERTurk V3 – İlk Değerlendirme Raporu

**Tarih:** 2026-12-13  
**Proje:** ScamShield TR  
**Branch:** `deep-learning`  
**Kapsam:** Colab üzerinde gerçekleştirilen ilk metin sınıflandırma, RAG ve uygulama testleri.

> Bu rapor bir ilk teknik değerlendirmedir. Küçük, elle hazırlanmış örnekler genel model başarısını kanıtlamaz. Özellikle spam testlerinin etiketleri, aşağıda tanımlanan izin politikasına göre yeniden doğrulanmalıdır.

## 1. Sınıflandırma politikası

Proje için kabul edilen sınıf tanımları:

- **Normal:** Meşru, olağan ve kullanıcı tarafından beklenen mesajlar.
- **Spam:** Kullanıcının izni olmadan gönderilen reklam ve toplu ticari mesajlar.
- **Phishing:** Şifre, doğrulama kodu, kimlik bilgisi veya para elde etmeyi amaçlayan aldatıcı mesajlar.

Kullanıcının abone olduğu bir mağazanın kampanyası tek başına spam değildir. Mesajın gönderim izni bilinmiyorsa yalnızca metne bakarak kesin spam etiketi verilmemelidir. Dolandırıcılık amacıyla para veya hassas bilgi isteyen mesajlar spam değil, phishing olarak etiketlenmelidir.

## 2. Mevcut model

Model dizini: `models/berturk_v3_optimized`

İncelenen dosyalar:

- `model.safetensors` — yaklaşık 422 MB
- `tokenizer.json`
- `tokenizer_config.json`
- `config.json`
- `decision_config.json`

Model sınıfları:

- `normal`
- `spam`
- `phishing`

Karar yapılandırmasında gözlenen değerler:

- `phishing_multiplier: 1.25`
- `phishing_logit_bias: 0.22314355131420976`
- `max_length: 256`

Model ağırlıkları ve tokenizer yerel Colab/Drive ortamında mevcuttu. Bu dosyalar bu commit'e eklenmemiştir.

## 3. Otomatik testler

Colab proje kopyasında çalıştırılan komut:

```bash
python -m pytest -q
```

Sonuç: **7 passed in 0.23s**

Bu testler pipeline'ın boş metin, model bekleme durumu, sahte predictor ile başarılı tahmin ve geçersiz etiket/skor durumlarını kapsayan birim testleridir. Gerçek modelin doğruluğunu ölçen yedi test olarak yorumlanmamalıdır.

## 4. İlk 10 örnekli metin testi

Gerçek BERTurk tahmin pipeline'ı ile 10 elle hazırlanmış mesaj denendi.

- Doğru sınıflandırma: 9/10
- Gözlenen 3 sınıflı doğruluk: %90
- Tek uyuşmazlık: Z4, beklenen `spam`, tahmin `phishing`

Z4 mesajı işe alım süreci için kayıt/dosya ücreti isteyen bir dolandırıcılık örneğidir. Projede belirlenen sınıf politikasına göre bunun `phishing` olarak etiketlenmesi daha tutarlıdır. Bu nedenle ilk 10 örneğin etiketleri yeniden gözden geçirilmelidir; %90 sonucu ilk etiketlemeye ait ham sonuç olarak saklanmıştır.

## 5. Zor seviye 18 örnekli test

Gözlenen ham sonuç:

- Tamamlanan: 18
- Doğru: 13
- Yanlış: 5
- 3 sınıflı doğruluk: **%72.22**

### Sınıf bazlı sonuçlar

| Sınıf | Precision | Recall | F1 |
|---|---:|---:|---:|
| Normal | 0.545 | 1.000 | 0.706 |
| Spam | 1.000 | 0.333 | 0.500 |
| Phishing | 1.000 | 0.833 | 0.909 |

### Confusion matrix

Satırlar gerçek/beklenen, sütunlar tahmin edilen sınıftır. Sınıf sırası: normal, spam, phishing.

| Beklenen \\ Tahmin | Normal | Spam | Phishing |
|---|---:|---:|---:|
| Normal | 6 | 0 | 0 |
| Spam | 4 | 2 | 0 |
| Phishing | 1 | 0 | 5 |

### İkili güvenlik değerlendirmesi

Spam ve phishing birlikte şüpheli kabul edilerek hesaplanan ham sonuçlar:

- TP: 7
- TN: 6
- FP: 0
- FN: 5
- Precision: %100
- Recall: %58.33
- F1: %73.68

### Etiket kalitesi uyarısı

Bu testteki altı spam örneğinin metinleri reklam/kampanya niteliğindedir; ancak kullanıcının bu mesajlara izin verip vermediği belirtilmemiştir. Yeni spam politikası izinsiz gönderimi şart koştuğundan, bu altı örneğin spam etiketi henüz doğrulanmış değildir. Dolayısıyla %72.22 doğruluk ve spam sınıfı metrikleri yalnızca ilk/ham test sonucu olarak değerlendirilmelidir.

P5 örneği — sahte teknik destek mesajının kullanıcıdan uzaktan erişim uygulaması yüklemesini ve bağlantı kodunu paylaşmasını istemesi — model tarafından %95.70 normal olasılığıyla normal sınıflandırılmıştır. Bu, ayrıca incelenmesi gereken önemli bir phishing yanlış negatifidir.

Yanlış sınıflandırılan örnekler:

- S1, S2, S4, S6: beklenen spam, tahmin normal (spam izin bağlamı doğrulanmalı).
- P5: beklenen phishing, tahmin normal.

## 6. Güven skorları

Bazı yanlış tahminlerde model çok yüksek olasılık değerleri üretmiştir. Örneğin P5 için normal olasılığı %95.70'tir. Softmax olasılıkları doğrudan doğruluk veya kalibre edilmiş güven olarak yorumlanmamalıdır.

Önerilen takip çalışması: bağımsız doğrulama kümesinde kalibrasyon analizi (ör. reliability diagram ve ECE).

## 7. RAG ve Gemini testleri

RAG bilgi tabanı yükleme ve arama testi:

- Bilgi tabanı belgesi: 101
- Embedding matrisi: 101 x 384
- Üç farklı sorguda ilk üç sonuç konu ile ilişkili belgelerdi.

Gemini destekli RAG soru-cevap testi:

- Başarılı istek: 3/3
- Her yanıtta dönen kaynak sayısı: 3
- Kullanılan model adı uygulama çıktısında: `gemini-3.5-flash-lite`

Bu sonuçlar entegrasyonun çalıştığını gösterir; cevapların kaynaklara tam sadakati ve olgusal doğruluğu ayrıca manuel olarak denetlenmelidir.

## 8. Eğitim verisi durumu

İncelenen Colab Google Drive alanında ve proje klasöründe orijinal BERTurk eğitim veri seti ve eğitim kodu bulunamamıştır. Model ağırlıklarının bulunması, eğitim örneklerinin de mevcut olduğu anlamına gelmez.

Harici Türkçe SMS ve sentetik phishing veri kümeleri araştırma adayı olarak belirlenmiştir; bu rapor yazılırken bu veri kümeleri projeye alınmamış, lisans/etiket/kalite denetiminden geçirilmemiştir.

## 9. Öncelikli geliştirme işleri

1. Orijinal eğitim verisini ve eğitim kodunu bulmak veya yeniden üretilebilir bir veri hazırlama süreci oluşturmak.
2. Spam etiketlerinde gönderim izni bağlamını açıkça belirtmek.
3. Normal, spam ve phishing sınıflarını lisans ve kaynak bilgisiyle denetlenmiş Türkçe örneklerle genişletmek.
4. Sahte teknik destek ve uzaktan erişim dolandırıcılığı örneklerini artırmak.
5. Veri tekrarlarını ve train/validation/test sızıntısını kontrol etmek.
6. Bağımsız, dengeli bir test kümesi oluşturmak.
7. Eski ve yeni modeli aynı sabit test kümesinde karşılaştırmak.
8. Precision, recall, macro-F1, confusion matrix ve olasılık kalibrasyonunu raporlamak.

## 10. Güvenli yayın kapsamı

Bu commit yalnızca değerlendirme dokümantasyonudur.

Aşağıdakiler repoya eklenmemiştir:

- Model ağırlıkları (`model.safetensors`)
- API anahtarları veya `.env` dosyaları
- Ham kullanıcı mesajları veya kişisel veriler
- Lisansı ve kaynağı doğrulanmamış harici veri setleri

Mevcut model ağırlıkları ve karar ayarları bu çalışma kapsamında değiştirilmemiştir.
