"""WANDS (Wayfair, MIT) ham verisini projenin ortak biçimine çevirir.

Girdi: Veri/Ham/wands/{product,query,label}.csv (TAB ayrılmış)
Çıktı: ayarlardaki wands_urunler.parquet, wands_sorgular.csv, wands_etiketler.csv
Kullanım: python hazirla_wands.py
"""
import sys

import pandas as pd

from arama.ayar import ayar_yukle, yol

ETIKET_PUANI = {"Exact": 2, "Partial": 1, "Irrelevant": 0}
KATEGORI_AYIRACI_HAM = " / "   # WANDS 'category hierarchy' ayırıcısı
KATEGORI_AYIRACI = " > "       # tr verisindeki kategori_yolu ayırıcısı


def _bos(x):
    return x is None or (isinstance(x, float) and pd.isna(x))


def bosluk_tekle(deger):
    """Boşlukları tekleştirir; boş/NaN değer None olur."""
    if _bos(deger):
        return None
    metin = " ".join(str(deger).split())
    return metin or None


def kategori_cevir(deger):
    """'A / B / C' -> 'A > B > C'; boş değer None."""
    metin = bosluk_tekle(deger)
    if metin is None:
        return None
    parcalar = [p.strip() for p in metin.split(KATEGORI_AYIRACI_HAM) if p.strip()]
    return KATEGORI_AYIRACI.join(parcalar) or None


def _sayi(ham, sutun):
    """Ham sütunu float'a çevirir; boş/sayı olmayan değer NaN (sütun yoksa hepsi NaN)."""
    if sutun not in ham.columns:
        return pd.Series(float("nan"), index=ham.index, dtype="float64")
    return pd.to_numeric(ham[sutun], errors="coerce").astype("float64")


def urun_tablosu(ham):
    """product.csv -> ortak biçimli ürün tablosu."""
    baslik = ham["product_name"].map(bosluk_tekle)
    return pd.DataFrame({
        "urun_id": ham["product_id"].astype("int64"),
        "baslik": baslik,
        "baslik_temiz": baslik,
        "urun_sinifi": ham["product_class"].map(bosluk_tekle),
        "kategori_yolu": ham["category hierarchy"].map(kategori_cevir),
        "marka": "",
        "cinsiyet": None,
        "renk": None,
        "fiyat": float("nan"),
        "aciklama": ham["product_description"].map(bosluk_tekle),  # aramada kullanılmaz
        # ürün istatistikleri (yalnız öğrenen sıralama özelliği; arama metnine girmez)
        "puan_sayisi": _sayi(ham, "rating_count"),
        "ortalama_puan": _sayi(ham, "average_rating"),
        "yorum_sayisi": _sayi(ham, "review_count"),
    })


def sorgu_kimligi(query_id):
    """query_id -> 'W' + en az 3 haneli sayı (W000)."""
    return f"W{int(query_id):03d}"


def sorgu_tablosu(ham):
    """query.csv -> sorgu_id, sorgu, sorgu_sinifi, query_id."""
    return pd.DataFrame({
        "sorgu_id": ham["query_id"].map(sorgu_kimligi),
        "sorgu": ham["query"].map(bosluk_tekle),
        "sorgu_sinifi": ham["query_class"].map(bosluk_tekle),
        "query_id": ham["query_id"].astype("int64"),
    })


def etiket_tablosu(ham):
    """label.csv -> (sorgu_id, urun_id, etiket) ve istatistik.

    Aynı (sorgu, ürün) çifti birden çok kez geçerse en yüksek etiket alınır.
    İstatistik: tekrar (fazla satır sayısı), celiski (farklı etiketli çift sayısı).
    """
    bilinmeyen = set(ham["label"].unique()) - set(ETIKET_PUANI)
    if bilinmeyen:
        raise ValueError(f"Bilinmeyen etiket değerleri: {sorted(bilinmeyen)}")
    df = pd.DataFrame({
        "sorgu_id": ham["query_id"].map(sorgu_kimligi),
        "urun_id": ham["product_id"].astype("int64"),
        "etiket": ham["label"].map(ETIKET_PUANI).astype("int64"),
    })
    grup = df.groupby(["sorgu_id", "urun_id"])["etiket"]
    boyut, farkli = grup.size(), grup.nunique()
    istatistik = {
        "ham_satir": len(df),
        "tekrar": int((boyut - 1).sum()),
        "tekrarli_cift": int((boyut > 1).sum()),
        "celiski": int((farkli > 1).sum()),
    }
    sonuc = grup.max().reset_index().sort_values(["sorgu_id", "urun_id"]).reset_index(drop=True)
    return sonuc, istatistik


def alakasiz_sorgu_sayisi(etiketler, sorgular):
    """Hiç alakalı (etiket >= 1) ürünü olmayan sorgu sayısı (etiketsiz sorgular dahil)."""
    alakali = set(etiketler.loc[etiketler["etiket"] >= 1, "sorgu_id"])
    return int((~sorgular["sorgu_id"].isin(alakali)).sum())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ayar = ayar_yukle("en")
    ham_klasor = yol(ayar, "wands_ham")
    dosyalar = {ad: ham_klasor / f"{ad}.csv" for ad in ("product", "query", "label")}
    eksik = [str(d) for d in dosyalar.values() if not d.exists()]
    if eksik:
        print("HATA: WANDS ham dosyaları bulunamadı:\n  " + "\n  ".join(eksik))
        sys.exit(1)

    urun_ham = pd.read_csv(dosyalar["product"], sep="\t", encoding="utf-8")
    sorgu_ham = pd.read_csv(dosyalar["query"], sep="\t", encoding="utf-8")
    etiket_ham = pd.read_csv(dosyalar["label"], sep="\t", encoding="utf-8")

    urunler = urun_tablosu(urun_ham)
    sorgular = sorgu_tablosu(sorgu_ham)
    etiketler, ist = etiket_tablosu(etiket_ham)

    urun_yolu = yol(ayar, "urunler")
    urun_yolu.parent.mkdir(parents=True, exist_ok=True)
    urunler.to_parquet(urun_yolu, index=False)
    sorgular.to_csv(yol(ayar, "wands_sorgular"), index=False, encoding="utf-8-sig")
    etiketler.to_csv(yol(ayar, "wands_etiketler"), index=False, encoding="utf-8-sig")

    print("=== WANDS hazır ===")
    print(f"Ürün: {len(urunler)} | sınıfı boş: {int(urunler['urun_sinifi'].isna().sum())} "
          f"| kategorisi boş: {int(urunler['kategori_yolu'].isna().sum())}")
    print(f"Sorgu: {len(sorgular)}")
    print(f"Etiket (çift): {len(etiketler)} (ham satır {ist['ham_satir']})")
    ters = {v: k for k, v in ETIKET_PUANI.items()}
    dagilim = etiketler["etiket"].value_counts().sort_index(ascending=False)
    print("Etiket dağılımı: " + ", ".join(f"{ters[e]}({e})={n}" for e, n in dagilim.items()))
    print(f"Tekrarlı çift: {ist['tekrarli_cift']} (fazla satır {ist['tekrar']}) | çelişkili çift: {ist['celiski']} "
          "-> en yüksek etiket alındı")
    print(f"Hiç alakalı etiketi olmayan sorgu: {alakasiz_sorgu_sayisi(etiketler, sorgular)}")
    print(f"Dosyalar: {urun_yolu}, {yol(ayar, 'wands_sorgular')}, {yol(ayar, 'wands_etiketler')}")


if __name__ == "__main__":
    main()
