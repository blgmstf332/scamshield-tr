# ScamShield TR

**Türkçe yapay zekâ destekli dolandırıcılık ve phishing tespit sistemi**

ScamShield TR, SMS, WhatsApp ve e-posta mesajlarını incelemek, görsel ve ses kayıtlarından metin çıkarmak, şüpheli bağlantıları değerlendirmek ve dijital güvenlik konusunda kullanıcıları bilgilendirmek amacıyla geliştirilen bir akademik dönem projesidir.

Sistem; doğal dil işleme (NLP), derin öğrenme, optik karakter tanıma (OCR), otomatik konuşma tanıma (ASR), kural tabanlı URL analizi ve Retrieval-Augmented Generation (RAG) yöntemlerini tek bir Streamlit arayüzünde birleştirir.

**Proje durumu:** Yerel release sürümünde temel fonksiyonel testler tamamlanmıştır. Bağımsız sunucu kurulumu ve yayınlama hazırlıkları devam etmektedir.

## Temel özellikler

| Modül | Açıklama | Teknoloji |
| --- | --- | --- |
| Metin Analizi | Türkçe mesajları Normal, Spam veya Phishing olarak sınıflandırır. | BERTurk V3 Optimized |
| Görsel Analizi | Ekran görüntülerinden metin çıkarır; kullanıcı metni düzelttikten sonra analiz edebilir. | Tesseract OCR, Pillow |
| Ses Analizi | Mikrofon kaydını veya MP3, WAV, M4A dosyasını Türkçe metne dönüştürür; düzenlenebilir metni sınıflandırır. | Faster Whisper Medium |
| URL Kontrolü | Bağlantıyı ziyaret etmeden yapısal özelliklerini ve bilinen tehdit eşleşmelerini değerlendirir. | Python, Google Safe Browsing |
| AI Asistan | Dijital güvenlik sorularına bilgi tabanından yararlanarak yanıt verir ve yakın sohbet bağlamını kullanır. | Gemini API, RAG |

## Sistem mimarisi

```mermaid
flowchart TD
    U[Kullanıcı] --> UI[Streamlit arayüzü]
    UI --> T[Metin analizi]
    UI --> O[Görsel analizi]
    UI --> A[Ses analizi]
    O --> OCR[Tesseract OCR ve metin temizleme]
    A --> ASR[Faster Whisper Medium]
    OCR --> E[Düzenlenebilir metin]
    ASR --> E
    T --> B[BERTurk V3 Optimized]
    E --> B
    B --> C[Normal / Spam / Phishing]
    UI --> URL[URL kontrolü]
    URL --> S[Yapısal risk analizi]
    URL --> G[Google Safe Browsing]
    S --> R[Birleşik risk değerlendirmesi]
    G --> R
    UI --> Q[AI Asistan]
    Q --> P[Hassas veri maskeleme ve sohbet bağlamı]
    P --> H[Hibrit doküman arama]
    K[(RAG bilgi tabanı ve indeks)] --> H
    H --> L[Gemini API]
    L --> X[Dijital güvenlik yanıtı]
```

## Derin öğrenme modeli

BERTurk, Türkçe metinlerdeki bağlamsal özellikleri öğrenmek amacıyla üç sınıflı metin sınıflandırma görevine uyarlanmıştır.

| Etiket | Sınıf | Açıklama |
| --- | --- | --- |
| 0 | Normal | Meşru veya olağan iletişim |
| 1 | Spam | İstenmeyen tanıtım ve toplu mesajlar |
| 2 | Phishing / Scam | Dolandırıcılık veya oltalama niteliğindeki mesajlar |

V3 Optimized sürümünde metin ön işleme, Transformer tabanlı sınıflandırma ve sıcaklık ölçekleme ile kalibrasyon kullanılmaktadır. Phishing sınıfına yönelik 1,25 karar çarpanı güncel sürümde varsayılan olarak kapalıdır; aşağıdaki V3 Optimized satırı çarpanlı eski değerlendirmeye aittir. Güncel deneyler ve kalibrasyon sonuçları: [docs/evaluation/v4lite-experiments.md](docs/evaluation/v4lite-experiments.md). Arayüz, modelin tahmin ettiği sınıfı gösterir; sonuç kesin bir güvenlik kararı değildir.

### Model performansı

Proje geliştirme sürecinde kaydedilen sonuçlar aşağıdadır. Accuracy ve Macro F1 tüm sınıfları, phishing precision ve recall ise dolandırıcılık sınıfını değerlendirmektedir.

| Model | Accuracy | Macro F1 | Phishing Precision | Phishing Recall |
| --- | ---: | ---: | ---: | ---: |
| BERTurk V2 Base | %85,50 | %83,61 | %84,99 | %85,61 |
| BERTurk V2 Augmented | %86,07 | %85,76 | %78,41 | %95,24 |
| BERTurk V3 Base | %84,12 | %83,44 | %78,54 | %90,61 |
| BERTurk V3 Augmented | %89,50 | %87,07 | %94,32 | %85,12 |
| **BERTurk V3 Optimized** | **%89,54** | **%87,15** | **%94,09** | **%85,49** |

Bu değerler proje sırasında raporlanan legacy test sonuçlarıdır; bağımsız, gerçek dünya performans garantisi değildir. Test verileri geliştirme sürecinde incelenmiş olduğundan sonuçlar kör bir dış değerlendirme olarak yorumlanmamalıdır. Sentetik ve çevrilmiş veriler, kısa mesajlar ve örtük dolandırıcılık senaryoları ayrıca değerlendirilmelidir. Optimize sürümün tüm metriklerde önceki modelleri geçtiği iddia edilmemektedir.

## URL güvenlik analizi

URL modülü iki mekanizmayı birleştirir:

- **Yapısal analiz:** HTTP kullanımı, IP tabanlı adresler, Punycode, URL uzunluğu, kullanıcı bilgisi ve standart dışı port gibi risk işaretlerini kontrol eder.
- **Tehdit istihbaratı:** Google Safe Browsing üzerinden bilinen tehdit eşleşmelerini sorgular.

| Sonuç | Anlamı |
| --- | --- |
| Düşük risk | Belirgin yapısal risk işareti veya bilinen tehdit eşleşmesi bulunmadı. |
| Orta risk | Bir veya daha fazla yapısal risk işareti tespit edildi. |
| Yüksek risk | Bilinen tehdit eşleşmesi bulundu. |
| Belirsiz | Yapısal risk işareti bulunmadı ancak harici tehdit sorgusu tamamlanamadı. |

Düşük risk sonucu, bağlantının kesinlikle güvenli olduğunu göstermez. Sistem web sayfasının içeriğini ziyaret ederek incelemez.

## RAG tabanlı AI Asistan

AI Asistan, dijital güvenlik alanına yönelik bir bilgi tabanından ilgili dokümanları bulur ve bunları Gemini modeline bağlam olarak iletir.

- Embedding modeli: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Vektör boyutu: 384
- Hibrit arama: %65 semantik benzerlik + %35 karakter n-gram TF-IDF benzerliği
- En fazla üç ilgili dokümanın getirilmesi
- Türkçe sorgu genişletme ve yakın sohbet bağlamı
- API'ye gönderim öncesinde belirli hassas bilgi biçimlerinin maskelenmesi
- Konu dışı sorulara yönelik kapsam sınırlaması

Retriever V3, NumPy tabanlı vektör işlemleri kullanır; FAISS çalışma zamanı için gerekli değildir.

## Proje yapısı

```text
ScamShield-TR/
├── app.py
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
├── assets/
├── core/
│   ├── pipeline.py
│   ├── rag_pipeline.py
│   └── url_pipeline.py
├── modules/
│   ├── berturk_v3.py
│   ├── ocr.py
│   ├── ocr_cleaner.py
│   ├── speech.py
│   ├── url_analysis.py
│   ├── safe_browsing.py
│   ├── retriever.py
│   ├── retriever_v3.py
│   ├── query_expansion.py
│   ├── chat_memory.py
│   ├── privacy.py
│   └── prompts.py
├── ui/
│   ├── results.py
│   ├── glass_theme.css
│   └── developers.json
├── knowledge/
│   └── index_v2/
│       ├── embeddings.npy
│       └── metadata.json
└── models/
    └── berturk_v3_optimized/
```

Yukarıda çalışma zamanı için önemli dosyalar gösterilmektedir. Eğitim verileri, deney notebook'ları ve özel değerlendirme dosyaları release kapsamından ayrılmıştır. Model ağırlıkları Git tarafından takip edilmez. RAG indeksinin paylaşımı kaynak izinlerine bağlıdır.

## Kurulum ve çalıştırma

### 1. Sistem gereksinimleri

- Python 3.11 (yerel test ortamı: 3.11.9)
- Tesseract OCR ve Türkçe (`tur`) ile İngilizce (`eng`) dil paketleri
- CPU üzerinde model çalıştırmaya uygun bellek ve disk alanı
- Harici API sorguları ve ilk model indirmeleri için internet bağlantısı

Windows'ta Tesseract için varsayılan yol `C:\Program Files\Tesseract-OCR\tesseract.exe` olarak kontrol edilmektedir. Diğer ortamlarda Tesseract çalıştırılabilir dosyasının PATH üzerinde bulunması gerekir.

### 2. Python ortamı

Projenin ana dizininde Windows PowerShell üzerinden:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Requirements dosyasında yerel ortamda kullanılan sürümler sabitlenmiştir. CPU sunucusunda uygun PyTorch CPU paketi ayrıca temin edilmelidir. Bu kurulumun temiz bir Linux sunucusunda henüz doğrulanmadığını dikkate alın.

### 3. Model ve bilgi tabanı dosyaları

Projenin çalışması için aşağıdaki BERTurk model dosyalarının `models/berturk_v3_optimized/` dizininde bulunması gerekir:

```text
config.json
decision_config.json
model.safetensors
tokenizer.json
tokenizer_config.json
```

Model ağırlıkları yaklaşık 422 MiB boyutundadır. Modelin ve RAG indeksinin dağıtım yöntemi henüz kesinleşmemiştir; gerekli dosyalar yalnızca yetkili proje kopyasından temin edilmelidir.

AI Asistan için `knowledge/index_v2/embeddings.npy` ve `knowledge/index_v2/metadata.json` gereklidir. Embedding modeli yerel önbellekte hazır bulunmalıdır. İzin verilen bir ortamda, bağımlılıklar kurulduktan sonra ön indirme şu şekilde yapılabilir:

```powershell
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device='cpu')"
```

Faster Whisper Medium modeli CPU üzerinde INT8 hassasiyeti ve VAD filtresiyle çalışır. İlk kullanımda yaklaşık 1,53 GB model ağırlığı indirilir.

Otomatik indirmede sorun yaşanırsa model dosyaları [Hugging Face](https://huggingface.co/Systran/faster-whisper-medium/tree/main) üzerinden manuel olarak indirilebilir.

Gerekli dosyalar:

- `model.bin`
- `config.json`
- `tokenizer.json`
- `vocabulary.txt`

Dosyalar proje klasörünün yanındaki `whisper-medium-local` klasörüne yerleştirilebilir. Alternatif bir model konumu `SCAMSHIELD_WHISPER_MODEL_PATH` ortam değişkeniyle tanımlanabilir.

Model önceden hazırlandığında ses analizi internet bağlantısı olmadan çalışabilir.

### 4. API yapılandırması

| Ortam değişkeni | Kullanım |
| --- | --- |
| `GEMINI_API_KEY` | AI Asistan |
| `SAFE_BROWSING_API_KEY` | URL tehdit sorgulaması |

Anahtarları kaynak koduna veya Git deposuna eklemeyin. Yerel PowerShell oturumunda ekrana yazdırmadan tanımlamak için:

```powershell
foreach ($name in @('GEMINI_API_KEY', 'SAFE_BROWSING_API_KEY')) {
    $secret = Read-Host "$name" -AsSecureString
    $value = [System.Net.NetworkCredential]::new('', $secret).Password
    [Environment]::SetEnvironmentVariable($name, $value, 'Process')
    Remove-Variable secret, value
}
```

Bu örnekte anahtarlar yalnızca mevcut terminal oturumu için geçerlidir. Sunucuda platformun güvenli secret veya ortam değişkeni yönetimi kullanılmalıdır.

### 5. Uygulamayı başlatma

```powershell
python -m streamlit run app.py
```

Streamlit'in terminalde gösterdiği yerel adresi tarayıcıda açın.

## Testler ve doğrulama

Yerel geliştirme sürecinde metin sınıflandırma, OCR, mikrofon kaydı, ses dosyası işleme, URL kontrolü, sohbet bağlamı ve yeni sohbet işlevi için temel kontroller yapılmıştır. Boş metin, yazısız görsel, sessiz ses kaydı, geçersiz URL ve eski metnin yeni girişle temizlenmesi gibi durumlar da denenmiştir.

URL modülünde normal HTTPS adresleri, HTTP ve IP tabanlı adresler, Google'ın phishing test adresi, boş giriş ve geçersiz adres için yedi temel senaryo beklenen davranışı göstermiştir. Bu fonksiyonel kontrol, gerçek dünyadaki tespit doğruluğunun %100 olduğu anlamına gelmez.

Release klasörü mevcut Windows sanal ortamı ve model önbelleği kullanılarak test edilmiştir. Bağımsız sunucu ortamı, yük testleri ve kapsamlı dış veri değerlendirmeleri henüz doğrulanmamıştır.

## Güvenlik, gizlilik ve sınırlılıklar

- Model, yeni veya örtük dolandırıcılık yöntemlerini gözden kaçırabilir; meşru mesajları da yanlış sınıflandırabilir.
- OCR ve ses tanıma hataları analiz sonucunu etkileyebilir. Kullanıcı çıkarılan metni kontrol etmelidir.
- URL sorgusu sırasında bağlantı Google Safe Browsing servisine gönderilir. Hassas bilgi taşıyan URL'ler paylaşılmamalıdır.
- AI Asistan, soru ve yakın sohbet geçmişini Gemini API'ye iletir. Hassas veri maskeleme belirli biçimleri kapsar; eksiksiz anonimleştirme garantisi vermez.
- RAG yanıtları yanlış, eksik veya güncelliğini yitirmiş bilgi içerebilir.
- Veri setleri, model ağırlıkları ve bilgi tabanı kaynaklarının paylaşım izinleri tamamen doğrulanmadan kamuya açık dağıtım yapılmamalıdır. Harici servislerin kullanım koşulları ayrıca değerlendirilmelidir.

ScamShield TR bir akademik karar destek prototipidir. Kesin güvenlik garantisi vermez ve resmî kurum doğrulaması, profesyonel güvenlik hizmetleri veya olay müdahalesinin yerine geçmez.

## Geliştiriciler

| Geliştirici | Sorumluluk |
| --- | --- |
| [Mustafa Kılıç](https://github.com/blgmstf332) | Yazılım geliştirme, Streamlit arayüzü, OCR, ses analizi, URL kontrolü, RAG ve sistem entegrasyonu |
| [Halil İbrahim Şahin](https://github.com/halilsahintr) | Makine öğrenmesi, NLP, veri hazırlama ve BERTurk model geliştirme |

## Yapay zekâ desteği

Kodun, analiz betiklerinin ve belgelerin bir bölümü yapay zekâ tabanlı bir kodlama asistanı (Claude) desteğiyle yazılmıştır. Deney kararları, etiket onayları ve sonuçların yorumu proje ekibine aittir.

## Lisans ve yayın durumu

Proje akademik amaçla geliştirilmiştir. Kaynak kodu lisansı, veri ve model dağıtım izinleri ile üçüncü taraf servis koşulları kesinleştirilmeden açık kaynak veya serbest dağıtım iddiasında bulunulmamaktadır.
