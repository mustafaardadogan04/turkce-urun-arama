# Türkçe Ürün Arama

Türkçe e-ticaret için hibrit arama motoru. Kelime aramasını ve anlam aramasını birleştirir, sonuçları öğrenen bir modelle sıralar. Yaklaşık 29 bin Trendyol ürünü üzerinde çalışır.

**Ana sonuç:** 135 test sorgusunda nDCG@10 **0,829**. Öğrenen sıralama (LTR) olmadan aynı sistem 0,759'da kalıyor; fark +0,070, %95 güven aralığı [+0,045, +0,097].

nDCG@10, ilk 10 sonucun ne kadar iyi sıralandığını ölçer; 1 en iyi değerdir.

## Örnek aramalar

| Sorgu | Yalnız kelime araması (BM25) | Bu sistem |
|---|---|---|
| Elektirikli dış fırcası | Elektrikli süpürge, elektrikli bisiklet | Şarjlı ve pilli diş fırçaları |
| her sabah yüzümü temizleyecek bir köpük | Gümüş yüzük, masaj köpüğü | Yüz temizleme köpükleri |
| suyu içmeden önce temizlemek için cihaz | Kedi-köpek su pınarı, diş taşı temizleyici | Su arıtma cihazları |
| pencereye sinek girmesin diye | Sinek öldürücü, sinek kovucu losyon | Pencere sinekliği |
| kışın üstümü örtecek kalın bir şey | Alakasız ürünler | **Başarısız:** battaniye yerine yatak koruyucu |

Tablo ilk üç sonucu özetler. Örnekler farkı göstermek için seçildi, ortalama başarıyı temsil etmez; onun için [Sonuçlar](#sonuçlar) bölümüne bakın.

## Nasıl çalışıyor

```mermaid
flowchart TD
    S[Sorgu] --> A[Sorguyu anlama: fiyat, renk, cinsiyet]
    A --> Y[Yazım düzeltme]
    Y --> B[BM25 + Türkçe kök bulma]
    Y --> T[Trendyol embedding]
    Y --> E[YTÜ embedding]
    B --> R[RRF ile birleştirme, ilk 50 ürün]
    T --> R
    E --> R
    R --> C[YTÜ yeniden sıralayıcı, ilk 30 ürün]
    C --> L[LTR: öğrenen sıralama]
    L --> V[Renk kopyalarını gruplama]
    V --> O[Sonuçlar]
```

- **Kelime araması:** BM25. Türkçe ekler `zeyrek` ile köke indirilir.
- **Anlam araması:** iki embedding modeli ve FAISS. Aynı kelimeyi içermeyen ürünleri de bulur.
- **Birleştirme:** RRF, üç listeyi yalnızca sıralarına bakarak birleştirir.
- **Yeniden sıralama:** bir cross-encoder, sorguyu her adayla birlikte okuyup puanlar.
- **LTR:** LightGBM modeli, 25 özellikten son sıralamayı öğrenir: arama puanları ve sıraları, sıralayıcı puanı, renk/cinsiyet uyumu, başlık örtüşmesi, yorum sayısı, fiyat.

Filtreye uyan ürün azsa renk ve cinsiyet koşulu gevşetilir, bu ürünler "yakın" olarak işaretlenir. Bütün ayarlar [`ayarlar/tr.yaml`](ayarlar/tr.yaml) dosyasındadır.

## Sonuçlar

### Türkçe: 135 test sorgusu

| Sistem | Tümü | Kolay | Orta | Zor | Süre |
|---|---|---|---|---|---|
| Birleştirme (RRF) | 0,769 | 0,869 | 0,786 | 0,650 | – |
| + YTÜ sıralayıcı | 0,759 | 0,846 | 0,759 | 0,681 | 0,65 sn |
| + YTÜ ve BGE sıralayıcı | 0,777 | 0,845 | 0,786 | 0,701 | 8,5 sn |
| **+ YTÜ sıralayıcı ve LTR (şimdiki sistem)** | **0,829** | **0,920** | **0,832** | **0,742** | **0,69 sn** |

YTÜ sıralayıcı tek başına ortalamayı biraz düşürüyor: kolay ve orta sorgularda kaybettiriyor, zor sorgularda kazandırıyor. LTR bu puanı diğer sinyallerle birlikte kullandığı için kazanç ancak onunla ortaya çıkıyor. LTR'nin yalnız birleştirmeye (RRF) göre farkı +0,060 [+0,037, +0,084]. Test 33 kolay, 65 orta ve 37 zor sorgudan oluşuyor.

Süreler 8 GB bellekli, GPU kullanılmayan bir Mac'te sorgu başına ortanca değerlerdir. İlk arama, modeller yüklendiği için 11–14 saniye sürer.

### İngilizce: WANDS, 479 sorgu

[WANDS](https://github.com/wayfair/WANDS), Wayfair'in insanlar tarafından etiketlenmiş açık veri setidir. Yöntemin Türkçe veriye ve kendi etiketlerimize özgü olup olmadığını görmek için kullanıldı. Yalnız Türkçe olan YTÜ modellerinin yerini e5 ve BGE aldı, LTR bu veride çapraz doğrulamayla yeniden eğitildi. Yazım düzeltme, sorgu anlama (filtre) ve renk kopyası gruplama burada kapalıydı; yani bu kıyas yalnız arama ve sıralama katmanlarını sınıyor.

| Sistem | nDCG@10 |
|---|---|
| BM25, kök bulma yok | 0,655 |
| BM25, kök bulma var | 0,684 |
| BM25 + iki embedding (RRF) | 0,733 |
| + BGE sıralayıcı | 0,738 |
| **+ LTR** | **0,762** |

LTR'nin buradaki +0,025 kazancı iyimser olabilir, çünkü etiketsiz ürünler alakasız sayılıyor. Yalnız etiketli ürünlerle fark +0,007 [+0,001, +0,013].

### Filtreli aramalar: 40 sorgu

Fiyat, renk ve cinsiyet filtresi nDCG@10 değerini 0,931'den 0,946'ya çıkardı. Kazanç bebek/çocuk, unisex ve iki renkli sorgulardan oluşan 24 sorgudan geliyor (0,949 → 0,984); çoğu fiyat sınırı içeren diğer 16 sorguda filtre biraz geride (0,904 → 0,891).

## Nasıl ölçüldü

- 200 sorgu eğitim, 135 sorgu test için ayrıldı.
- Her ürüne 0 (alakasız), 1 (kısmen) veya 2 (tam uygun) verildi. Etiketleyen, hangi sistemin ürünü getirdiğini görmedi.
- Farklar, sorgu bazlı bootstrap ile %95 güven aralığı hesaplanarak karşılaştırıldı.

## Sınırlar

- **Türkçe etiketleri insan değil, bir dil modeli verdi.** Gerçek kullanıcı tıklaması yok.
- **Test tamamen yeni değil:** 135 sorgunun 118'i geliştirme sırasında daha önce ölçüldü. LTR'yi varsayılan yapma kararı da bu sorgulara bakılarak verildi. Model bu sorgularla eğitilmedi ve ayarları bunlara göre değiştirilmedi.
- **LTR her sette önde değil:** sistem seçimlerinin yapıldığı ilk 74 sorguluk sette (eğitim setinin parçası) çapraz doğrulamada, yalnız YTÜ sıralayıcı kullanan sistemin yaklaşık 0,013 gerisinde.
- **Katalog küçük:** bazı ürün türleri hiç yok.
- **Yazım düzeltme bazen doğru kelimeyi bozuyor:** "sound" kelimesi "round" oluyor.

## Kurulum

> Ürün verisi, etiketler ve eğitilmiş LTR modeli, veri lisansı nedeniyle depoda yok. Bu yüzden indiren biri sistemi LTR olmadan çalıştırabilir (kodda `profil="orta"`). LTR için kendi etiketlerinizle eğitim gerekir.

1. Ortamı kurun (Python 3.12 ile denendi):

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   python -m nltk.downloader punkt punkt_tab
   export OMP_NUM_THREADS=1
   ```

   macOS'ta `OMP_NUM_THREADS=1` zorunlu; yoksa FAISS ve torch birlikte çökebiliyor. Windows ve NVIDIA notları `requirements.txt` içinde.

2. Modelleri indirin (yaklaşık 4,5 GB). Kod modelleri çevrimdışı ve sabit sürümle yükler:

   ```bash
   hf download Trendyol/TY-ecomm-embed-multilingual-base-v1.2.0 --revision 00c030c9a56bff9403f95c1b45f4b82e669e243c
   hf download Alibaba-NLP/new-impl --revision 40ced75c3017eb27626c9d4ea981bde21a2662f4
   hf download ytu-ce-cosmos/modernbert-tr-embed --revision 855820e0079102805908d60d32cd9fd59c970b80
   hf download ytu-ce-cosmos/modernbert-tr-reranker --revision d6aabbe061f1bf6cb796e317ecb6d9b8f7b96c54
   ```

3. [Kaggle'daki Trendyol veri setini](https://www.kaggle.com/datasets/bilalelebi/trendyol-product-dataset) indirip `Veri/Ham/prepared_all_products.csv` olarak kaydedin.

4. Veriyi ve dizinleri hazırlayın. Vektör dizinleri GPU yoksa yavaş kurulur:

   ```bash
   python hazirla_veri.py
   python hazirlik.py
   python hazirlik_vektor.py trendyol ytu
   ```

## Kullanım

```python
from arama.hat import AramaHatti

hat = AramaHatti(profil="orta")
cevap = hat.ara("500 tl altı siyah kadın bot")

print(cevap["filtreler"])
print(hat.urunler.loc[cevap["sonuc"]["urun_id"].head(5), ["baslik", "marka", "fiyat"]])
```

Testler:

```bash
python -m pytest -q tests
```

Ürün verisi yoksa veri kalitesi testleri atlanır.

## Klasörler

| Yol | İçerik |
|---|---|
| `arama/` | Arama hattı |
| `ayarlar/` | Türkçe ve İngilizce ayarlar |
| `olcum/` | Test sorguları, ölçüm ve LTR eğitimi |
| `egitim/` | Embedding ince ayar denemesi |
| `tests/` | Birim testler |

## Veri

Ürün verisi ve modeller kendi lisanslarına tabidir ve bu depoda dağıtılmaz.
