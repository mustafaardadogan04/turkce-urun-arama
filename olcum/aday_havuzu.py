"""Test seti için etiketleme havuzu (pooling): birden çok sistemin ilk sonuçlarının birleşimi.

Kullanım (proje kökünden):
    python olcum/aday_havuzu.py [--sinir N] [--sorgular CSV] [--ek SONEK]
Çıktılar: olcum/aday_havuzu{ek}.csv, olcum/sistem_sonuclari{ek}.json
--sorgular: sorgu CSV yolu (varsayılan olcum/test_sorgulari.csv; göreli yol proje köküne göre).
--ek: çıktı dosya adı soneki (örn. _yeni). --sinir ile çalışınca, --ek verilmediyse _deneme eklenir.
"""
import argparse
import copy
import json
import statistics
import sys
import time
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import pandas as pd  # noqa: E402

from arama.ayar import ayar_yukle, yol  # noqa: E402
from arama.birlestir import rrf  # noqa: E402
from arama.bm25 import BM25Arama  # noqa: E402
from arama.metin import GEREKSIZ_KELIMELER  # noqa: E402
from arama.vektor import VektorArama  # noqa: E402
from arama.yazim import YazimDuzeltici, model_sorgusu, sozluk_yukle  # noqa: E402
from arama.yeniden_sirala import YenidenSiralayici  # noqa: E402

OLCUM = KOK / "olcum"
HAVUZ_DERINLIK = 10      # havuza her sistemden alınan ilk N ürün (varyant_grubu varsa N benzersiz grup)
KAYIT_DERINLIK = 50      # JSON'a yazılan liste uzunluğu (bm25 / vektör / rrf)
VEKTOR_MODELLERI = ["e5", "ytu", "trendyol"]  # ince ayarlı ytu_ft ölçümde elendi (docs/DURUM.md)
SISTEM_SIRASI = [
    "bm25_yok", "bm25_zeyrek", "vektor_e5", "vektor_ytu", "vektor_trendyol",
    "rrf_ytu", "rerank_ytu", "rerank_bge", "rrf_trendyol", "rerank_ytu_trendyol",
    "rrf4", "rerank_ytu_rrf4", "rerank_bge_rrf4",
]
RRF4_KAYNAKLARI = ("bm25_zeyrek", "vektor_trendyol", "vektor_ytu", "vektor_e5")
CSV_SUTUNLARI = [
    "sorgu_id", "zorluk", "sorgu", "duzeltilmis", "beklenen", "urun_id", "baslik",
    "kategori_yolu", "marka", "renk", "cinsiyet", "fiyat", "kaynaklar", "kaynak_sayisi",
    "en_iyi_sira", "etiket", "etiket_notu",
]


def _liste(df, puan_sutunu):
    """Sonuç tablosunu [(urun_id, sira, puan)] listesine çevirir."""
    return [(int(u), int(s), float(p)) for u, s, p in zip(df["urun_id"], df["sira"], df[puan_sutunu])]


def _tablo(liste, puan_sutunu):
    """[(urun_id, sira, puan)] listesini rrf girdisi olan tabloya çevirir."""
    return pd.DataFrame(liste, columns=["urun_id", "sira", puan_sutunu])


def _bm25_ayari(ayar, kok):
    kopya = copy.deepcopy(ayar)
    kopya["metin"]["kok_bulma"] = kok
    return kopya


def main():
    ap = argparse.ArgumentParser(description="Etiketleme havuzunu üretir.")
    ap.add_argument("--sinir", type=int, default=None, help="yalnızca ilk N sorgu (deneme)")
    ap.add_argument("--sorgular", default="olcum/test_sorgulari.csv",
                    help="sorgu CSV yolu (göreli yol proje köküne göre)")
    ap.add_argument("--ek", default=None, help="çıktı dosya adı soneki (örn. _yeni)")
    args = ap.parse_args()
    ek = args.ek if args.ek is not None else ("_deneme" if args.sinir else "")

    sys.stdout.reconfigure(encoding="utf-8")
    ayar = ayar_yukle("tr")
    klasor = yol(ayar, "dizin_klasoru")
    h, ys = ayar["hibrit"], ayar["yeniden_siralama"]
    sorgular = pd.read_csv(KOK / args.sorgular, encoding="utf-8-sig", dtype=str).fillna("")
    if args.sinir:
        sorgular = sorgular.head(args.sinir)
    urunler = pd.read_parquet(yol(ayar, "urunler")).set_index("urun_id")
    sureler = {}
    sonuc = {}  # sistem -> sorgu_id -> [(urun_id, sira, puan)]
    t_basla = time.perf_counter()

    # 1) Yazım düzeltme (bir kez, zeyrek ile)
    t0 = time.perf_counter()
    kok = ayar["metin"]["kok_bulma"]
    duzeltici = YazimDuzeltici(
        sozluk_yukle(klasor / "sozluk.json"), ayar["yazim"], GEREKSIZ_KELIMELER, kok_yontemi=kok
    )
    duzeltilmis, model_metni = {}, {}
    for r in sorgular.itertuples():
        d = duzeltici.duzelt(r.sorgu)
        duzeltilmis[r.sorgu_id] = d["duzeltilmis"]  # BM25 için (normalleştirilmiş)
        model_metni[r.sorgu_id] = model_sorgusu(r.sorgu, d["duzeltmeler"])  # vektör ve yeniden sıralama için
    sureler["yazim"] = time.perf_counter() - t0

    # 2) BM25
    for ad, kok_yontemi in (("bm25_yok", "yok"), ("bm25_zeyrek", "zeyrek")):
        dosya = klasor / f"bm25_{kok_yontemi}.pkl"
        if not dosya.exists():
            warnings.warn(f"{dosya.name} yok; {ad} atlandı.")
            continue
        t0 = time.perf_counter()
        bm25 = BM25Arama.yukle(dosya, _bm25_ayari(ayar, kok_yontemi))
        sonuc[ad] = {
            sid: _liste(bm25.ara(duzeltilmis[sid], KAYIT_DERINLIK), "bm25_puani")
            for sid in sorgular["sorgu_id"]
        }
        sureler[ad] = time.perf_counter() - t0

    # 3) Vektör modelleri (tek tek yüklenir, bitince boşaltılır)
    for m in VEKTOR_MODELLERI:
        ad = f"vektor_{m}"
        k = klasor / ad
        if not (k / "faiss.index").exists():
            warnings.warn(f"{ad} dizini yok; atlandı.")
            continue
        t0 = time.perf_counter()
        vek = VektorArama.yukle(k, ayar, m)
        try:
            sonuc[ad] = {
                sid: _liste(vek.ara(model_metni[sid], KAYIT_DERINLIK), "vektor_puani")
                for sid in sorgular["sorgu_id"]
            }
        finally:
            vek.bosalt()
        sureler[ad] = time.perf_counter() - t0

    # 4) RRF (bm25_zeyrek + vektör modeli): YTÜ ve Trendyol varyantları
    for vm in ("ytu", "trendyol"):
        ad = f"rrf_{vm}"
        if "bm25_zeyrek" in sonuc and f"vektor_{vm}" in sonuc:
            t0 = time.perf_counter()
            sonuc[ad] = {}
            for sid in sorgular["sorgu_id"]:
                birlesik = rrf(
                    {"bm25": _tablo(sonuc["bm25_zeyrek"][sid], "bm25_puani"),
                     "vektor": _tablo(sonuc[f"vektor_{vm}"][sid], "vektor_puani")},
                    k=h["rrf_k"],
                ).head(KAYIT_DERINLIK)
                sonuc[ad][sid] = _liste(birlesik, "rrf_puani")
            sureler[ad] = time.perf_counter() - t0
        else:
            warnings.warn(f"{ad} için bm25_zeyrek ve vektor_{vm} gerekli; atlandı.")

    # 4b) Dört kaynaklı RRF: BM25 (zeyrek) + Trendyol + YTÜ + e5 vektörleri
    if all(a in sonuc for a in RRF4_KAYNAKLARI):
        t0 = time.perf_counter()
        sonuc["rrf4"] = {}
        for sid in sorgular["sorgu_id"]:
            kaynaklar = {
                a.replace("vektor_", "v_"): _tablo(sonuc[a][sid], "bm25_puani" if a.startswith("bm25") else "vektor_puani")
                for a in RRF4_KAYNAKLARI
            }
            sonuc["rrf4"][sid] = _liste(rrf(kaynaklar, k=h["rrf_k"]).head(KAYIT_DERINLIK), "rrf_puani")
        sureler["rrf4"] = time.perf_counter() - t0
    else:
        warnings.warn("rrf4 için dört kaynağın hepsi gerekli; atlandı.")

    # 5) Yeniden sıralayıcılar (RRF'nin ilk aday_sayisi ürünü)
    # (çıktı adı, sıralayıcı modeli, aday kaynağı); her sıralayıcı bir kez yüklenir
    rerank_isleri = [
        ("rerank_ytu", "ytu", "rrf_ytu"),
        ("rerank_ytu_trendyol", "ytu", "rrf_trendyol"),
        ("rerank_bge", "bge", "rrf_ytu"),
        ("rerank_ytu_rrf4", "ytu", "rrf4"),
        ("rerank_bge_rrf4", "bge", "rrf4"),
    ]
    for m in ("ytu", "bge"):
        isler = [(ad, kay) for ad, mm, kay in rerank_isleri if mm == m and kay in sonuc]
        if not isler:
            continue
        ysr = YenidenSiralayici(ayar, m)
        try:
            for ad, kay in isler:
                t0 = time.perf_counter()
                sonuc[ad] = {}
                for sid in sorgular["sorgu_id"]:
                    adaylar = pd.DataFrame(
                        {"urun_id": [u for u, _, _ in sonuc[kay][sid][: ys["aday_sayisi"]]]}
                    )
                    s = ysr.sirala(model_metni[sid], adaylar, urunler)
                    sonuc[ad][sid] = _liste(s, "rerank_puani")
                sureler[ad] = time.perf_counter() - t0
        finally:
            ysr.bosalt()

    # 6) Havuz: sistem başına ilk HAVUZ_DERINLIK ürünün birleşimi
    # varyant_grubu varsa liste grup-tekrarsızlaştırılır (ilk görülen temsilci kalır); yoksa ilk N ürün
    grup_of = urunler["varyant_grubu"].dropna().to_dict() if "varyant_grubu" in urunler.columns else None
    kaynak = defaultdict(lambda: defaultdict(dict))  # sorgu_id -> urun_id -> {sistem: sira}
    for ad in SISTEM_SIRASI:
        for sid, liste in sonuc.get(ad, {}).items():
            if grup_of is None:
                secilen = liste[:HAVUZ_DERINLIK]
            else:
                goruldu, secilen = set(), []
                for x in liste:
                    g = grup_of.get(x[0], ("_tek", x[0]))
                    if g in goruldu:
                        continue
                    goruldu.add(g)
                    secilen.append(x)
                    if len(secilen) == HAVUZ_DERINLIK:
                        break
            for u, s, _ in secilen:
                kaynak[sid][u][ad] = s
    satirlar = []
    for r in sorgular.itertuples():
        for u, sistemler in kaynak[r.sorgu_id].items():
            p = urunler.loc[u]
            satirlar.append({
                "sorgu_id": r.sorgu_id, "zorluk": r.zorluk, "sorgu": r.sorgu,
                "duzeltilmis": duzeltilmis[r.sorgu_id], "beklenen": r.beklenen,
                "urun_id": u, "baslik": p["baslik"], "kategori_yolu": p["kategori_yolu"],
                "marka": p["marka"], "renk": p["renk"], "cinsiyet": p["cinsiyet"], "fiyat": p["fiyat"],
                "kaynaklar": ";".join(f"{a}:{sistemler[a]}" for a in SISTEM_SIRASI if a in sistemler),
                "kaynak_sayisi": len(sistemler), "en_iyi_sira": min(sistemler.values()),
                "etiket": "", "etiket_notu": "",
            })
    havuz = pd.DataFrame(satirlar, columns=CSV_SUTUNLARI)
    # sorgu_id, sonra en iyi sıra (artan), sonra kaynak sayısı (azalan)
    havuz = havuz.sort_values(
        ["sorgu_id", "en_iyi_sira", "kaynak_sayisi"], ascending=[True, True, False], kind="stable"
    ).reset_index(drop=True)
    havuz.to_csv(OLCUM / f"aday_havuzu{ek}.csv", index=False, encoding="utf-8-sig")

    # 7) Ham sıralı listeler
    cikti = {
        "meta": {
            "zaman": datetime.now().isoformat(timespec="seconds"),
            "sorgu_sayisi": len(sorgular),
            # ince ayarlı (yerel) modelde surum anahtarı yok
            "vektor_surumleri": {m: ayar["vektor"]["modeller"][m].get("surum", "yerel") for m in VEKTOR_MODELLERI},
            "siralayici_surumleri": {m: ys["modeller"][m]["surum"] for m in ("ytu", "bge")},
            "rrf_k": h["rrf_k"], "aday_sayisi": ys["aday_sayisi"],
            "duzeltilmis": duzeltilmis,
            "model_metni": model_metni,
        },
        "sistemler": {a: {sid: [list(x) for x in l] for sid, l in d.items()} for a, d in sonuc.items()},
    }
    with open(OLCUM / f"sistem_sonuclari{ek}.json", "w", encoding="utf-8") as f:
        json.dump(cikti, f, ensure_ascii=False)

    # 8) Rapor
    print(f"\nToplam süre: {time.perf_counter() - t_basla:.1f} sn  ({len(sorgular)} sorgu)")
    print("Sistem süreleri (sn):")
    for ad, s in sureler.items():
        print(f"  {ad:16s} {s:7.1f}")
    boyut = havuz.groupby("sorgu_id").size()
    print(f"\nHavuz boyutu / sorgu: en az {boyut.min()}, ortanca {statistics.median(boyut):.0f}, en çok {boyut.max()}")
    print(f"Toplam (sorgu, ürün) çifti: {len(havuz)}")
    print("Zorluğa göre ortalama havuz boyutu:")
    zorluk = sorgular.set_index("sorgu_id")["zorluk"]
    for z, ort in boyut.groupby(zorluk.reindex(boyut.index)).mean().items():
        print(f"  {z:10s} {ort:6.1f}")
    print(f"\nYazıldı: olcum/aday_havuzu{ek}.csv, olcum/sistem_sonuclari{ek}.json")


if __name__ == "__main__":
    main()
