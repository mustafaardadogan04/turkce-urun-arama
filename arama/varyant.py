"""Varyant gruplama: aynı ürünün renk/beden kopyalarını tek sonuç satırında toplar."""
import numpy as np
import pandas as pd


def _bos(x):
    return x is None or (isinstance(x, float) and np.isnan(x))


def _varyant_kaydi(urun_id, urunler):
    """Ürün tablosundan {urun_id, renk, fiyat, link} üretir."""
    if urun_id not in urunler.index:
        return {"urun_id": urun_id, "renk": None, "fiyat": None, "link": None}
    p = urunler.loc[urun_id]
    renk, fiyat, link = p.get("renk"), p.get("fiyat"), p.get("link")
    return {
        "urun_id": urun_id,
        "renk": None if _bos(renk) or pd.isna(renk) else renk,
        "fiyat": None if _bos(fiyat) or pd.isna(fiyat) else float(fiyat),
        "link": None if _bos(link) or pd.isna(link) else link,
    }


def varyantlari_grupla(sonuc_df, urunler, en_fazla_varyant=None):
    """Sıralı sonuç tablosunu varyant_grubu'na göre tekrarsızlaştırır.

    Her grubun en yüksek sıralı satırı temsilci kalır; diğer üyeler `varyantlar` listesine girer,
    `varyant_sayisi` temsilci dahil gruptaki sonuç ürünü sayısıdır. Gruplama filtre_durumu
    ("uyan"/"yakin") içinde ayrı yapılır; yalnız grubu "uyan" bölümünde zaten temsilci sahibi olan "yakin"
    satırı ayrı satır olmaz, o temsilcinin varyantlarına katılır. Mevcut sıra korunur ve sira 1..n yeniden numaralanır.
    `varyant_grubu` sütunu yoksa tablo gruplanmadan (varyant_sayisi=1) döner.
    """
    sonuc = sonuc_df.copy()
    if "urun_id" in urunler.columns:
        urunler = urunler.set_index("urun_id")

    def gruplanmadan():
        sonuc["varyant_sayisi"] = 1
        sonuc["varyantlar"] = [[] for _ in range(len(sonuc))]
        return sonuc

    if sonuc.empty or "varyant_grubu" not in urunler.columns:
        return gruplanmadan()
    grup = urunler["varyant_grubu"].reindex(sonuc["urun_id"].to_numpy()).to_numpy()
    if pd.isna(grup).all():
        return gruplanmadan()

    sonuc = sonuc.sort_values("sira", kind="stable").reset_index(drop=True)
    grup = urunler["varyant_grubu"].reindex(sonuc["urun_id"].to_numpy()).to_numpy()
    durum = sonuc["filtre_durumu"].to_numpy() if "filtre_durumu" in sonuc.columns else [None] * len(sonuc)

    temsilci = {}      # (durum, grup) -> temsilci satır konumu
    uyeler = {}        # temsilci konumu -> diğer üyelerin urun_id listesi
    tutulan = []
    for i, (g, d) in enumerate(zip(grup, durum)):
        if pd.isna(g):  # grubu bilinmeyen ürün kendi başına kalır
            tutulan.append(i)
            uyeler[i] = []
            continue
        t = temsilci.get((d, g))
        if t is None and d == "yakin":  # grubu uyan'da zaten gösterilen yakın satır tekrar etmez
            t = temsilci.get(("uyan", g))
        if t is None:
            temsilci[(d, g)] = i
            uyeler[i] = []
            tutulan.append(i)
        else:
            uyeler[t].append(sonuc["urun_id"].iat[i])

    cikti = sonuc.iloc[tutulan].copy()
    kayitlar = [[_varyant_kaydi(u, urunler) for u in uyeler[i]] for i in tutulan]
    cikti["varyant_sayisi"] = [1 + len(k) for k in kayitlar]
    if en_fazla_varyant is not None:
        kayitlar = [k[:en_fazla_varyant] for k in kayitlar]
    cikti["varyantlar"] = kayitlar
    cikti["sira"] = np.arange(1, len(cikti) + 1)
    return cikti.reset_index(drop=True)
