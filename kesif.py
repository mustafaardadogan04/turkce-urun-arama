"""Hibrit arama projesi: ham urun verisi icin salt-okunur kesif scripti."""
import ast
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

VERI_YOLU = Path(__file__).parent / "Veri" / "Ham" / "prepared_all_products.csv"
KOLONLAR = [
    "product_id", "product_link", "title", "price", "categories",
    "average_rating", "rating_count", "comment_count", "Metadata",
]
CINSIYETLER = ["Kadın", "Erkek", "Çocuk", "Kız Çocuk", "Erkek Çocuk", "Bebek", "Unisex"]

pd.options.display.width = 160
pd.options.display.max_rows = 60
pd.options.display.max_columns = 20

hatalar = {"categories": 0, "Metadata": 0}


def baslik(metin):
    print(f"\n=== {metin} ===")


def bos_mu(x):
    return x is None or (isinstance(x, float) and pd.isna(x))


def kategori_ayristir(x):
    """Kategori metnini listeye cevirir; hata durumunda [] doner."""
    if bos_mu(x):
        hatalar["categories"] += 1
        return []
    try:
        v = ast.literal_eval(str(x))
        if isinstance(v, (list, tuple)):
            return [str(e).strip() for e in v]
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        pass
    hatalar["categories"] += 1
    return []


def metadata_ayristir(x):
    """Metadata JSON'unu tek sozluge cevirir; hata durumunda {} doner."""
    if bos_mu(x):
        hatalar["Metadata"] += 1
        return {}
    try:
        v = json.loads(str(x))
    except (ValueError, TypeError):
        hatalar["Metadata"] += 1
        return {}
    sonuc = {}
    if isinstance(v, list):
        for d in v:
            if isinstance(d, dict):
                for k, val in d.items():
                    sonuc.setdefault(str(k).strip(), str(val).strip())
    elif isinstance(v, dict):
        sonuc = {str(k).strip(): str(val).strip() for k, val in v.items()}
    else:
        hatalar["Metadata"] += 1
    return sonuc


def marka_slug(link):
    """Linkin ilk yol parcasini marka olarak doner; basarisizsa None."""
    if bos_mu(link):
        return None
    try:
        parca = [p for p in urlparse(str(link).strip()).path.split("/") if p]
    except ValueError:
        return None
    return parca[0].lower() if parca else None


def tr_kucuk(s):
    return str(s).replace("I", "ı").replace("İ", "i").lower()


def ilk_kelime(s):
    if bos_mu(s):
        return ""
    k = tr_kucuk(s).split()
    return k[0] if k else ""


def yaprak(lst):
    """Sondaki tekrar eden 2. seviye ogeyi atip son ogeyi doner."""
    if not lst:
        return None
    if len(lst) > 1 and lst[-1] == lst[1]:
        lst = lst[:-1]
    return lst[-1] if lst else None


def liste_ogesi(lst, i):
    return lst[i] if len(lst) > i else None


def dagilim(seri, n):
    vc = seri.value_counts().head(n)
    tablo = pd.DataFrame({"adet": vc, "yüzde": (vc / max(len(seri), 1) * 100).round(2)})
    print(tablo)


def main():
    if not VERI_YOLU.exists():
        print(f"HATA: Veri dosyası bulunamadı. Beklenen yol: {VERI_YOLU}")
        sys.exit(1)

    print(f"Okunuyor: {VERI_YOLU}")
    df = pd.read_csv(VERI_YOLU, usecols=KOLONLAR)
    n = len(df)

    df["kat"] = df["categories"].map(kategori_ayristir)
    df["meta"] = df["Metadata"].map(metadata_ayristir)
    df["marka"] = df["product_link"].map(marka_slug)

    # 1. Genel
    baslik("1. Genel")
    bos_baslik = df["title"].isna() | (df["title"].astype(str).str.strip() == "")
    dup = int(df["product_id"].duplicated().sum())
    print(f"Toplam satır           : {n}")
    print(f"Benzersiz product_id   : {df['product_id'].nunique()}")
    print(f"Tekrar eden product_id : {dup}")
    print(f"categories ayrıştırma hatası : {hatalar['categories']}")
    print(f"Metadata ayrıştırma hatası   : {hatalar['Metadata']}")
    print(f"Boş/NaN başlık         : {int(bos_baslik.sum())}")

    # 2. Baslik
    baslik("2. Başlık")
    basliklar = df.loc[~bos_baslik, "title"].astype(str)
    uzunluk = pd.DataFrame({
        "karakter": basliklar.str.len(),
        "kelime": basliklar.str.split().str.len(),
    })
    print(uzunluk.describe(percentiles=[0.25, 0.5, 0.75]).loc[["min", "25%", "50%", "75%", "max"]])
    print(f"3 kelimeden kısa başlık sayısı: {int((uzunluk['kelime'] < 3).sum())}")
    print("Rastgele 5 örnek başlık:")
    for t in basliklar.sample(min(5, len(basliklar)), random_state=42):
        print(f"  - {t}")

    # 3. Kategoriler
    baslik("3. Kategoriler")
    k0 = df["kat"].map(lambda l: liste_ogesi(l, 0)).dropna()
    k1 = df["kat"].map(lambda l: liste_ogesi(l, 1)).dropna()
    print("-- categories[0] (ilk 15) --")
    dagilim(k0, 15)
    print("\n-- categories[1] (ilk 15) --")
    dagilim(k1, 15)
    print("\n-- Kategori listesi uzunluğu --")
    dagilim(df["kat"].map(len), 20)

    df["yaprak"] = df["kat"].map(yaprak)
    print("\n-- Yaprak kategoriler (ilk 30) --")
    dagilim(df["yaprak"].dropna(), 30)

    yp = df[df["yaprak"].notna()]
    ypk = yp["yaprak"].map(ilk_kelime)
    marka_eslesme = (ypk == yp["marka"].fillna("")) & (ypk != "")
    baslik_eslesme = (ypk == yp["title"].map(ilk_kelime)) & (ypk != "")
    markali = marka_eslesme | baslik_eslesme
    print(f"\nMarkaya özgü görünen yaprak (ilk kelime marka/başlık ilk kelimesi): "
          f"{int(markali.sum())} / {len(yp)} (%{markali.mean() * 100:.2f})")
    print(f"  marka slug ile eşleşen : {int(marka_eslesme.sum())}")
    print(f"  başlık ilk kelimesi ile: {int(baslik_eslesme.sum())}")
    print("  Örnek markaya özgü yapraklar:")
    for v in yp.loc[markali, "yaprak"].drop_duplicates().head(10):
        print(f"    - {v}")

    # 4. Cinsiyet
    baslik("4. Cinsiyet")
    cins = k0[k0.isin(CINSIYETLER)]
    print(cins.value_counts())
    print(f"diğer: {n - len(cins)}")
    cins_oran = len(cins) / n * 100 if n else 0.0
    print(f"Cinsiyet içeren satır oranı: %{cins_oran:.2f}")

    # 5. Oznitelikler
    baslik("5. Öznitelikler (Metadata)")
    sayi = df["meta"].map(len)
    print("Ürün başına öznitelik sayısı:")
    print(sayi.describe())
    anahtar = pd.Series([k for d in df["meta"] for k in d]).value_counts().head(30)
    print("\nÖznitelik anahtarları (ilk 30):")
    print(pd.DataFrame({"ürün": anahtar, "yüzde": (anahtar / n * 100).round(2)}))
    for k in ["Renk", "Materyal", "Desen", "Kalıp"]:
        degerler = df["meta"].map(lambda d, k=k: d.get(k)).dropna()
        if degerler.empty:
            print(f"\n[{k}] bulunamadı.")
            continue
        print(f"\n[{k}] en sık 15 değer ({len(degerler)} üründe var):")
        print(degerler.value_counts().head(15))
    renk_oran = df["meta"].map(lambda d: "Renk" in d).mean() * 100 if n else 0.0

    # 6. Fiyat
    baslik("6. Fiyat")
    fiyat = pd.to_numeric(df["price"], errors="coerce")
    print(fiyat.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]))
    print(f"price <= 0 : {int((fiyat <= 0).sum())}")
    print(f"price NaN  : {int(fiyat.isna().sum())}")
    print(f"price > 50000 : {int((fiyat > 50000).sum())}")

    # 7. Puan
    baslik("7. Puan")
    puan = pd.to_numeric(df["average_rating"], errors="coerce")
    rc = pd.to_numeric(df["rating_count"], errors="coerce")
    print("average_rating:")
    print(puan.describe())
    print("\nrating_count:")
    print(rc.describe())
    print(f"rating_count == 0 veya NaN : {int((rc.fillna(0) == 0).sum())}")
    print(f"rating_count < 5 (NaN dahil): {int((rc.fillna(0) < 5).sum())}")

    # 8. Marka
    baslik("8. Marka")
    print(f"Benzersiz marka sayısı: {df['marka'].nunique()}")
    print("En sık 20 marka:")
    dagilim(df["marka"].dropna(), 20)
    print(f"Slug çıkarılamayan satır: {int(df['marka'].isna().sum())}")

    # Ozet
    baslik("Özet")
    print(f"Satır sayısı              : {n}")
    print(f"Tekrar eden product_id    : {dup}")
    print(f"Renk özniteliği olan      : %{renk_oran:.2f}")
    print(f"Cinsiyet (categories[0])  : %{cins_oran:.2f}")
    print(f"Benzersiz marka           : {df['marka'].nunique()}")
    print(f"Medyan fiyat              : {fiyat.median():.2f}")


if __name__ == "__main__":
    main()
