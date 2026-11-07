"""Sıralı listeleri birleştirir: Reciprocal Rank Fusion (RRF)."""
import pandas as pd

PUAN_SUTUNLARI = ("bm25_puani", "vektor_puani")


def rrf(listeler, k=60):
    """Kaynak listelerini RRF ile birleştirir.

    Formül: rrf_puani = Σ 1 / (k + sira), toplam ürünün bulunduğu kaynaklar üzerinden alınır.
    Eşitlikte önce en iyi (en küçük) tekil sıraya, sonra urun_id'ye bakılır.

    Not: İleride bu fonksiyonun yerini LightGBM alacak. Aynı girdiyi kullanacağı için
    her kaynağın sırası ve puanı çıktıda korunur (öznitelik olarak kullanılacak).
    """
    adlar = list(listeler)
    sutunlar = ["sira", "urun_id", "rrf_puani"]
    for ad in adlar:
        sutunlar += [f"{ad}_sira", f"{ad}_puani"]

    parcalar = []
    for ad, df in listeler.items():
        if df is None or df.empty:
            continue
        puan_sutunu = next(c for c in df.columns if c in PUAN_SUTUNLARI)
        parca = df[["urun_id", "sira", puan_sutunu]].rename(
            columns={"sira": f"{ad}_sira", puan_sutunu: f"{ad}_puani"}
        )
        parca = parca.drop_duplicates("urun_id").set_index("urun_id")
        parca[f"_rrf_{ad}"] = 1.0 / (k + parca[f"{ad}_sira"])
        parcalar.append(parca)
    if not parcalar:
        return pd.DataFrame(columns=sutunlar)

    birlesik = pd.concat(parcalar, axis=1)
    rrf_sutunlari = [c for c in birlesik if c.startswith("_rrf_")]
    rrf_toplam = birlesik[rrf_sutunlari].fillna(0).sum(axis=1)
    birlesik = birlesik.drop(columns=rrf_sutunlari)
    for ad in adlar:  # girdi boş olan kaynakların sütunları da bulunsun
        for c in (f"{ad}_sira", f"{ad}_puani"):
            if c not in birlesik:
                birlesik[c] = float("nan")
    birlesik["rrf_puani"] = rrf_toplam.round(6)
    birlesik["en_iyi_sira"] = birlesik[[f"{ad}_sira" for ad in adlar]].min(axis=1)
    birlesik = birlesik.reset_index().sort_values(
        ["rrf_puani", "en_iyi_sira", "urun_id"], ascending=[False, True, True], kind="stable"
    ).reset_index(drop=True)
    birlesik["sira"] = range(1, len(birlesik) + 1)
    return birlesik[sutunlar]


def puan_ortalamasi(puanlar):
    """Aynı adaylar için model puanlarını ortalar: her model kendi içinde [0, 1] aralığına (min-max) çekilir.

    puanlar: {model: np.ndarray}, hepsi aynı uzunlukta ve aday sırasında. Tek aday ya da sabit puanda model 0 verir.
    olcum/topluluk.py ortalama_birlestir ile aynı yöntem.
    """
    import numpy as np

    norm = []
    for p in puanlar.values():
        p = np.asarray(p, dtype=float)
        aralik = (p.max() - p.min()) if len(p) else 0.0
        norm.append((p - p.min()) / (aralik or 1.0))
    return np.mean(norm, axis=0)
