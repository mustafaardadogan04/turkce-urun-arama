"""Öğrenen sıralama (LightGBM) için ortak kod: özellik çıkarımı ve model çalıştırmadan ağaç değerlendirici.

Özellik hesabı hem ölçüm betiklerinde (olcum/ltr_ozellik.py) hem arama hattında aynıdır.
LtrModeli, LightGBM'in dump_model() ağaçlarını JSON'dan okuyup saf numpy/Python ile puanlar (lightgbm gerekmez).
"""
import json
import math

import numpy as np
import pandas as pd

from arama.metin import katla, normallestir, tr_kucuk
from arama.sorgu_anlama import renk_uyumu

KAYNAKLAR = ["bm25_zeyrek", "vektor_trendyol", "vektor_ytu"]
KISA = {"bm25_zeyrek": "bm25", "vektor_trendyol": "trendyol", "vektor_ytu": "ytu_vektor"}
RRF_K = 60
ONEK = 4  # başlık örtüşmesinde kelime başı eşleşme uzunluğu (kaba kök)
RENK_KODU = {"bilinmiyor": 0, "kismi": 1, "kesin": 2}


def cinsiyet_kodu(sorgu_cinsiyeti, urun_cinsiyeti):
    """0: sorguda cinsiyet yok; 1: ürün cinsiyeti eşleşir; 2: unisex; 3: ürün cinsiyeti boş; 4: çelişir."""
    if not sorgu_cinsiyeti:
        return 0
    if not isinstance(urun_cinsiyeti, str) or not urun_cinsiyeti:
        return 3
    if urun_cinsiyeti == sorgu_cinsiyeti:
        return 1
    if urun_cinsiyeti == "Unisex":
        return 2
    return 4


def kelime_kumesi(metin):
    return {katla(k)[:ONEK] for k in normallestir(metin).split() if len(k) > 1}


def sira_ve_puan(liste):
    """[[urun_id, sira, puan], ...] -> {urun_id: (sira, puan)}"""
    return {int(u): (s, p) for u, s, p in liste}


def minmax_serisi(v):
    v = np.asarray(v, dtype=float)
    aralik = v.max() - v.min()
    return (v - v.min()) / aralik if aralik > 0 else np.zeros_like(v)


def sorgu_ozellikleri(sid, sorgu, aday, kaynak, ytu, bge=None, etiket=None, urun=None, anlayici=None, aileler=None):
    """Tek sorgunun aday satırları (liste of dict).

    bge None ise bge_rr* sütunları, etiket None ise etiket/etiketli sütunları üretilmez.
    """
    anlam = anlayici.anla(sorgu)
    kaynak_sira = {a: sira_ve_puan(kaynak[a][sid]) for a in KAYNAKLAR}
    rrf_puan = {}
    for a in KAYNAKLAR:
        for u, (s, _) in kaynak_sira[a].items():
            rrf_puan[u] = rrf_puan.get(u, 0.0) + 1.0 / (RRF_K + s)
    ytu_p = np.array([ytu[u] for u in aday])
    ytu_n = minmax_serisi(ytu_p)
    ytu_sira = (-ytu_p).argsort(kind="stable").argsort() + 1
    if bge is not None:
        bge_p = np.array([bge[u] for u in aday])
        bge_n = minmax_serisi(bge_p)
        bge_sira = (-bge_p).argsort(kind="stable").argsort() + 1
    satir = urun.loc[aday]
    uyum = renk_uyumu(satir, anlam["renk"], anlayici.bilinen_renkler) if anlam["renk"] else None
    kategoriler = satir["kategori"].map(lambda k: aileler.get(tr_kucuk(k), tr_kucuk(k)) if isinstance(k, str) else "")
    tur_payi = kategoriler.map(kategoriler.value_counts(normalize=True)).to_numpy()
    fiyat = satir["fiyat"].to_numpy(dtype=float)
    medyan_fiyat = np.nanmedian(fiyat) if np.isfinite(fiyat).any() else np.nan
    sorgu_kelime = kelime_kumesi(sorgu)
    sorgu_kucuk = tr_kucuk(sorgu)

    satirlar = []
    for i, u in enumerate(aday):
        r = satir.iloc[i]
        metin_kelime = kelime_kumesi(" ".join(str(r[a]) for a in ("baslik_temiz", "kategori_yolu", "marka") if isinstance(r[a], str)))
        ozellik = {"sorgu_id": sid, "urun_id": u}
        if etiket is not None:
            ozellik["etiket"], ozellik["etiketli"] = etiket.get(u, 0), int(u in etiket)
        ozellik.update({
            "rrf_sira": i + 1, "rrf_puani": round(rrf_puan[u], 6),
            "kaynak_sayisi": sum(u in kaynak_sira[a] for a in KAYNAKLAR),
            "ytu_rr": ytu_p[i], "ytu_rr_sira": ytu_sira[i], "ytu_rr_norm": ytu_n[i], "ytu_rr_fark": ytu_p.max() - ytu_p[i],
        })
        if bge is not None:
            ozellik.update({"bge_rr": bge_p[i], "bge_rr_sira": bge_sira[i], "bge_rr_norm": bge_n[i], "bge_rr_fark": bge_p.max() - bge_p[i]})
        ozellik.update({
            "sorgu_kelime_sayisi": len(sorgu_kelime),
            "sorgu_cinsiyet_var": int(bool(anlam["cinsiyet"])),
            "cinsiyet_uyumu": cinsiyet_kodu(anlam["cinsiyet"], r["cinsiyet"]),
            "sorgu_renk_var": int(bool(anlam["renk"])),
            "renk_uyumu": RENK_KODU[uyum.iloc[i]] if uyum is not None else -1,
            "baslik_ortusme": len(sorgu_kelime & metin_kelime) / len(sorgu_kelime) if sorgu_kelime else 0.0,
            "marka_sorguda": int(isinstance(r["marka"], str) and len(r["marka"]) > 2 and tr_kucuk(r["marka"]) in sorgu_kucuk),
            "tur_payi": tur_payi[i],
            "log_yorum": math.log1p(r["yorum_sayisi"]) if pd.notna(r["yorum_sayisi"]) else np.nan,
            "guvenilir_puan": r["guvenilir_puan"],
            "log_fiyat": math.log(fiyat[i]) if fiyat[i] > 0 else np.nan,
            "goreli_fiyat": fiyat[i] / medyan_fiyat if medyan_fiyat and fiyat[i] > 0 else np.nan,
        })
        for a in KAYNAKLAR:
            s, p = kaynak_sira[a].get(u, (np.nan, np.nan))
            ozellik[f"{KISA[a]}_sira"], ozellik[f"{KISA[a]}_puan"] = s, p
        satirlar.append(ozellik)
    return satirlar


_SIFIR_ESIGI = 1e-35  # LightGBM kEpsilon: "Zero" eksik türünde sıfır sayılan aralık


def _agac_puanla(dugum, x):
    """Tek ağaç (tree_structure sözlüğü) için x (satır x özellik, float) matrisindeki satırların yaprak değerleri."""
    if "leaf_value" in dugum:
        return np.full(len(x), float(dugum["leaf_value"]))
    if dugum.get("decision_type", "<=") != "<=":
        raise ValueError(f"desteklenmeyen decision_type: {dugum.get('decision_type')!r}")
    deger = x[:, dugum["split_feature"]]
    nan = np.isnan(deger)
    tur = dugum.get("missing_type", "None")
    if tur == "NaN":
        sola = np.where(nan, bool(dugum["default_left"]), deger <= dugum["threshold"])
    elif tur == "Zero":
        varsayilan = nan | (np.abs(deger) <= _SIFIR_ESIGI)
        sola = np.where(varsayilan, bool(dugum["default_left"]), deger <= dugum["threshold"])
    elif tur == "None":
        sola = np.where(nan, 0.0, deger) <= dugum["threshold"]
    else:
        raise ValueError(f"bilinmeyen missing_type: {tur!r}")
    sonuc = np.empty(len(x))
    for yon, cocuk in ((sola, dugum["left_child"]), (~sola, dugum["right_child"])):
        if yon.any():
            sonuc[yon] = _agac_puanla(cocuk, x[yon])
    return sonuc


class LtrModeli:
    """LightGBM LGBMRanker tohum topluluğu; JSON'dan okunur, lightgbm olmadan puanlar."""

    def __init__(self, ozellikler, tohumlar, bilgi=None):
        self.ozellikler = list(ozellikler)
        self.tohumlar = tohumlar
        self.bilgi = bilgi or {}

    @classmethod
    def yukle(cls, dosya):
        with open(dosya, encoding="utf-8") as f:
            veri = json.load(f)
        return cls(veri["ozellikler"], veri["tohumlar"], veri.get("bilgi"))

    def puanla(self, df):
        """df'in satırlarını puanlar: tohumların ortalaması; her tohum ağaç yaprak değerlerinin toplamı."""
        x = df[self.ozellikler].to_numpy(dtype=float)
        toplam = np.zeros(len(x))
        for agaclar in self.tohumlar:
            for agac in agaclar:
                toplam += _agac_puanla(agac, x)
        return toplam / len(self.tohumlar)


# --- Arama hattı uyarlaması (model/dosya gerektirmez) ---

HAT_SORGU_ID = "hat"  # hat tek sorgu çalıştırır; özellik tablosundaki sorgu_id değeri


def ltr_profil_dogrula(profil_adi, vektor_modelleri, siralayicilar, kok_bulma):
    """LTR modeli bm25_zeyrek + vektor_trendyol + vektor_ytu ve tek YTÜ sıralayıcıyla eğitildi; hat da aynısını sunmalı."""
    eksik = [m for m in ("trendyol", "ytu") if m not in vektor_modelleri]
    if eksik:
        raise ValueError(f"Profil {profil_adi!r} ltr ister: vektör modellerinde {', '.join(eksik)} eksik")
    if list(siralayicilar) != ["ytu"]:
        raise ValueError(f"Profil {profil_adi!r} ltr ister: siralayicilar tam olarak [ytu] olmalı, bulunan {list(siralayicilar)}")
    if kok_bulma != "zeyrek":
        raise ValueError(f"Profil {profil_adi!r} ltr ister: kok_bulma zeyrek olmalı, bulunan {kok_bulma!r}")


def hat_kaynaklari(bm25, vektor):
    """Hat listelerinden (RRF'e verilenlerin aynısı) ölçümdeki `kaynak[a][sid]` biçimini kurar.

    bm25: sira/urun_id/bm25_puani tablosu; vektor: {"vektor_<model>": sira/urun_id/vektor_puani tablosu}.
    """
    listeler = {"bm25_zeyrek": (bm25, "bm25_puani"),
                "vektor_trendyol": (vektor["vektor_trendyol"], "vektor_puani"),
                "vektor_ytu": (vektor["vektor_ytu"], "vektor_puani")}
    kaynak = {}
    for a, (df, puan) in listeler.items():
        df = df.drop_duplicates("urun_id")
        kaynak[a] = {HAT_SORGU_ID: [[int(u), int(s), float(p)] for u, s, p in zip(df["urun_id"], df["sira"], df[puan])]}
    return kaynak


def hat_ozellik_tablosu(sorgu, ust, bm25, vektor, urun, anlayici, aileler):
    """Hatta YTÜ ile puanlanmış adaylar (ust: urun_id, onceki_sira, rerank_puani) için LTR özellik tablosu.

    Aday sırası RRF sırasıdır (onceki_sira); ytu puanı hattın rerank_puani sütunudur.
    """
    sirali = ust.sort_values("onceki_sira", kind="stable")
    aday = [int(u) for u in sirali["urun_id"]]
    ytu = {u: float(p) for u, p in zip(aday, sirali["rerank_puani"])}
    satirlar = sorgu_ozellikleri(HAT_SORGU_ID, sorgu, aday, hat_kaynaklari(bm25, vektor), ytu,
                                 urun=urun, anlayici=anlayici, aileler=aileler)
    return pd.DataFrame(satirlar)


def ltr_ile_sirala(ust, model, tablo):
    """ust'e ltr_puani ekler; ltr_puani azalan, eşitlikte onceki_sira artan (kararlı) sıralar; sira 1..n."""
    cikti = ust.copy().reset_index(drop=True)
    puan = dict(zip(tablo["urun_id"].astype(int), model.puanla(tablo)))
    cikti["ltr_puani"] = [puan[int(u)] for u in cikti["urun_id"]]
    cikti = cikti.sort_values(["ltr_puani", "onceki_sira"], ascending=[False, True], kind="stable").reset_index(drop=True)
    cikti["sira"] = np.arange(1, len(cikti) + 1)
    return cikti
