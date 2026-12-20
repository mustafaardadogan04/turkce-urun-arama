"""WANDS (İngilizce) üzerinde LightGBM öğrenen sıralama: RRF ve BGE yeniden sıralamaya göre kazanç var mı?

Kullanım (proje kökünden; macOS'ta libomp için torch'un kopyası):
    DYLD_FALLBACK_LIBRARY_PATH=.venv/lib/python3.12/site-packages/torch/lib python olcum/wands_ltr.py [--tekrar 5] [--sinir N]
Girdi: olcum/sistem_sonuclari_wands.json (wands_olcum.py), ürün parquet'i, WANDS sorgu ve etiket CSV'leri.
Model çalıştırmaz (torch/faiss yüklenmez). Çıktılar: olcum/wands_ltr_ozellikler.parquet,
olcum/wands_ltr_sorgu.csv, olcum/wands_ltr_ozet.csv (--sinir ile dosya adlarına _deneme eklenir).

Protokol (sabit, ayar taraması yok): adaylar rrf3 ilk 30; ltr_cv.PARAM; 5 katlı sorgu bazlı bölme x --tekrar;
sorgunun ölçümü tekrarlar üzerinden ortalanır; nDCG sorgunun BÜTÜN etiketlerine göre (etiketsiz = 0).
Kümeler: A = rrf + uyum + urun (BGE'siz), B = A + bge.
Karar kuralı (sonuçtan önce sabit): eşleştirilmiş bootstrap fark GA'sının alt sınırı > 0 ise "kazanç".
"""
import argparse
import json
import math
import sys
import warnings
from collections import defaultdict
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from arama.ayar import ayar_yukle, yol  # noqa: E402
from arama.metin import parcala  # noqa: E402
from olcum.degerlendir import K, bootstrap, sorgu_olcumleri  # noqa: E402

OLCUM = KOK / "olcum"
ADAY_SAYISI = 30
KAYNAK_DERINLIK = 50
KAYNAKLAR = ("bm25_snowball", "vektor_e5", "vektor_trendyol")
BGE_SISTEMI = "rerank_bge_rrf3"
DENETIM = {"rrf3": 0.7329, "bge": 0.7376}   # wands_olcum.py rakamları
DENETIM_TOLERANS = 1e-4

GRUPLAR = {
    "rrf": ["rrf_sira", "rrf_puani", "kaynak_sayisi", "bm25_sira", "bm25_puan", "e5_sira", "e5_puan",
            "trendyol_sira", "trendyol_puan"],
    "bge": ["bge_rr", "bge_rr_sira", "bge_rr_norm", "bge_rr_fark"],
    "uyum": ["sorgu_kelime_sayisi", "baslik_ortusme", "sinif_ortusme", "sinif_payi"],
    "urun": ["log_puan_sayisi", "ortalama_puan", "log_yorum_sayisi"],
}
KUME_A = GRUPLAR["rrf"] + GRUPLAR["uyum"] + GRUPLAR["urun"]
KUME_B = KUME_A + GRUPLAR["bge"]
METRIKLER = ["ndcg10", "mrr10", "p1"]


def _bos(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def _sayi(x):
    return float("nan") if _bos(x) else float(x)


def _log1p(x):
    return float("nan") if _bos(x) else math.log1p(float(x))


def _metin(x):
    return "" if _bos(x) else str(x)


def ortusme(sorgu_kokleri, metin_kokleri):
    """Sorgu köklerinin metin köklerinde geçenlerinin oranı (sorgu köksüzse 0)."""
    if not sorgu_kokleri:
        return 0.0
    kume = set(metin_kokleri)
    return sum(1 for k in sorgu_kokleri if k in kume) / len(sorgu_kokleri)


def _liste_haritasi(liste, derinlik=None):
    """[[urun_id, sira, puan], ...] -> {urun_id: (sira, puan)} (sıra 1 tabanlı, en iyi sıra korunur)."""
    harita = {}
    for u, sira, puan in sorted(liste, key=lambda x: x[1])[:derinlik]:
        harita.setdefault(int(u), (float(sira), float(puan)))
    return harita


def ozellikler_sorgu(sorgu_id, sorgu_metni, sonuc, urunler, etiket, ayar_metin, aday_sayisi=ADAY_SAYISI):
    """Tek sorgunun aday özellik tablosu (saf fonksiyon).

    sonuc: sistem -> sorgu_id -> [[urun_id, sira, puan], ...]; urunler: urun_id indeksli DataFrame
    (baslik, urun_sinifi, kategori_yolu, puan_sayisi, ortalama_puan, yorum_sayisi); etiket: {urun_id: 0/1/2}.
    """
    rrf_liste = sorted(sonuc["rrf3"][sorgu_id], key=lambda x: x[1])[:aday_sayisi]
    adaylar = [int(x[0]) for x in rrf_liste]
    rrf_puan = {int(x[0]): float(x[2]) for x in rrf_liste}
    kaynak = {ad: _liste_haritasi(sonuc[ad].get(sorgu_id, []), KAYNAK_DERINLIK) for ad in KAYNAKLAR}
    rerank = _liste_haritasi(sonuc[BGE_SISTEMI].get(sorgu_id, []))
    eksik = [u for u in adaylar if u not in rerank]
    if eksik:
        raise ValueError(f"{sorgu_id}: {BGE_SISTEMI} listesinde {len(eksik)} aday yok (ör. urun_id {eksik[0]})")
    bge = {u: rerank[u][1] for u in adaylar}
    bge_sirali = sorted(adaylar, key=lambda u: (rerank[u][0], adaylar.index(u)))
    bge_sira = {u: i + 1 for i, u in enumerate(bge_sirali)}
    ust, alt = max(bge.values()), min(bge.values())
    aralik = ust - alt

    sorgu_kokleri = parcala(sorgu_metni, ayar_metin)
    siniflar = [_metin(urunler["urun_sinifi"].get(u)) if u in urunler.index else "" for u in adaylar]
    sinif_sayac = defaultdict(int)
    for s in siniflar:
        sinif_sayac[s] += 1

    satirlar = []
    for i, u in enumerate(adaylar):
        var = u in urunler.index
        u_satir = urunler.loc[u] if var else None
        baslik = _metin(u_satir["baslik"]) if var else ""
        sinif = siniflar[i]
        kategori = _metin(u_satir["kategori_yolu"]) if var else ""
        b, e5, ty = kaynak["bm25_snowball"].get(u), kaynak["vektor_e5"].get(u), kaynak["vektor_trendyol"].get(u)
        satirlar.append({
            "sorgu_id": sorgu_id, "urun_id": u,
            "etiket": int(etiket.get(u, 0)), "etiketli": int(u in etiket),
            "rrf_sira": i + 1, "rrf_puani": rrf_puan[u],
            "kaynak_sayisi": sum(1 for h in kaynak.values() if u in h),
            "bm25_sira": b[0] if b else float("nan"), "bm25_puan": b[1] if b else float("nan"),
            "e5_sira": e5[0] if e5 else float("nan"), "e5_puan": e5[1] if e5 else float("nan"),
            "trendyol_sira": ty[0] if ty else float("nan"), "trendyol_puan": ty[1] if ty else float("nan"),
            "bge_rr": bge[u], "bge_rr_sira": bge_sira[u],
            "bge_rr_norm": (bge[u] - alt) / aralik if aralik > 0 else 0.0,
            "bge_rr_fark": ust - bge[u],
            "sorgu_kelime_sayisi": len(sorgu_metni.split()),
            "baslik_ortusme": ortusme(sorgu_kokleri, parcala(baslik, ayar_metin)),
            "sinif_ortusme": ortusme(sorgu_kokleri, parcala(f"{sinif} {kategori}", ayar_metin)),
            "sinif_payi": sinif_sayac[sinif] / len(adaylar) if sinif else 0.0,
            "log_puan_sayisi": _log1p(u_satir["puan_sayisi"]) if var else float("nan"),
            "ortalama_puan": _sayi(u_satir["ortalama_puan"]) if var else float("nan"),
            "log_yorum_sayisi": _log1p(u_satir["yorum_sayisi"]) if var else float("nan"),
        })
    return pd.DataFrame(satirlar)


def siralama_olcumu(g, puan, etiket):
    """Tek sorgunun adaylarını puana göre (yüksek = üst; eşitlikte rrf_sira) sıralayıp metrikleri verir."""
    sira = np.lexsort((g["rrf_sira"].to_numpy(), -np.asarray(puan, float)))
    ilk = g["urun_id"].to_numpy()[sira][:K].tolist()
    return sorgu_olcumleri(ilk, etiket)


def taban(df, etiketler, puan_sutunu, isaret=1.0):
    """Hazır bir puan sütununa göre sıralama -> {metrik: {sorgu_id: değer}}."""
    s = {m: {} for m in METRIKLER}
    for sid, g in df.groupby("sorgu_id"):
        o = siralama_olcumu(g, isaret * g[puan_sutunu].to_numpy(), etiketler[sid])
        for m in METRIKLER:
            s[m][sid] = o[m]
    return s


def capraz_dogrula(df, ozellikler, etiketler, tekrar):
    """Sorgu bazlı 5 katlı x tekrar CV (ltr_cv ile aynı mantık) -> {metrik: {sorgu_id: tekrar ortalaması}}."""
    import lightgbm as lgb  # geç yükleme: özellik testleri libomp istemez
    from olcum.ltr_cv import KATLAR, PARAM, TOHUM, katlari_bol
    sorgular = sorted(df["sorgu_id"].unique())
    zorluk = {s: "tek" for s in sorgular}   # WANDS'ta zorluk sınıfı yok; tek tabakada dönüşümlü dağıtılır
    birikim = {m: {s: [] for s in sorgular} for m in METRIKLER}
    for t in range(tekrar):
        rng = np.random.default_rng(TOHUM + t)
        kat = katlari_bol(sorgular, zorluk, rng)
        katsayi = df["sorgu_id"].map(kat)
        for k in range(KATLAR):
            egitim, sinama = df[katsayi != k], df[katsayi == k]
            grup = egitim.groupby("sorgu_id", sort=False).size().to_numpy()
            model = lgb.LGBMRanker(**PARAM, random_state=TOHUM + t * 10 + k)
            model.fit(egitim[ozellikler], egitim["etiket"], group=grup)
            sinama = sinama.assign(tahmin=model.predict(sinama[ozellikler]))
            for sid, g in sinama.groupby("sorgu_id"):
                o = siralama_olcumu(g, g["tahmin"].to_numpy(), etiketler[sid])
                for m in METRIKLER:
                    birikim[m][sid].append(o[m])
    return {m: {s: (float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan"))
                for s, v in d.items()} for m, d in birikim.items()}


def ortalama(d):
    v = [x for x in d.values() if not np.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def fark_satiri(ad_a, a, ad_b, b):
    """Eşleştirilmiş sorgu bazlı bootstrap farkı -> (metin, kazanç mı)."""
    fark = np.array([a[s] - b[s] for s in sorted(set(a) & set(b)) if not (np.isnan(a[s]) or np.isnan(b[s]))])
    ort, alt, ust = bootstrap(fark)
    isaret = "  KAZANÇ" if alt > 0 else ("  kayıp" if ust < 0 else "")
    return f"  {ad_a} − {ad_b}: {ort:+.4f} [{alt:+.4f}, {ust:+.4f}] (n={len(fark)}){isaret}"


def onem_tablosu(df, kume):
    import lightgbm as lgb
    from olcum.ltr_cv import PARAM, TOHUM
    grup = df.groupby("sorgu_id", sort=False).size().to_numpy()
    m = lgb.LGBMRanker(**PARAM, random_state=TOHUM, importance_type="gain").fit(df[kume], df["etiket"], group=grup)
    o = pd.Series(m.feature_importances_, index=kume)
    return (o / o.sum()).sort_values(ascending=False)


def etiketleri_oku(dosya):
    etk = pd.read_csv(dosya, encoding="utf-8-sig", dtype=str).fillna("")
    sozluk = defaultdict(dict)
    for r in etk.itertuples():
        sozluk[r.sorgu_id][int(r.urun_id)] = int(r.etiket)
    return sozluk


def main():
    ap = argparse.ArgumentParser(description="WANDS LightGBM öğrenen sıralama çapraz doğrulaması.")
    ap.add_argument("--tekrar", type=int, default=5, help="CV tekrar sayısı (varsayılan 5)")
    ap.add_argument("--sinir", type=int, default=None, help="yalnızca ilk N sorgu (deneme)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    ek = "_deneme" if args.sinir else ""

    ayar = ayar_yukle("en")
    sorgular = pd.read_csv(yol(ayar, "wands_sorgular"), encoding="utf-8-sig", dtype=str).fillna("")
    etiketler = etiketleri_oku(yol(ayar, "wands_etiketler"))
    urunler = pd.read_parquet(yol(ayar, "urunler")).drop_duplicates("urun_id").set_index("urun_id")
    with open(OLCUM / "sistem_sonuclari_wands.json", encoding="utf-8") as f:
        sonuc = json.load(f)["sistemler"]
    gerekli = ["rrf3", BGE_SISTEMI, *KAYNAKLAR]
    eksik = [s for s in gerekli if s not in sonuc]
    if eksik:
        print(f"HATA: sistem_sonuclari_wands.json'da eksik sistem: {eksik}")
        sys.exit(1)
    if args.sinir:
        sorgular = sorgular.head(args.sinir)

    parcalar = [ozellikler_sorgu(r.sorgu_id, r.sorgu, sonuc, urunler, etiketler[r.sorgu_id], ayar["metin"])
                for r in sorgular.itertuples()]
    df = pd.concat(parcalar, ignore_index=True)
    df.to_parquet(OLCUM / f"wands_ltr_ozellikler{ek}.parquet", index=False)
    print(f"Özellik tablosu: {df['sorgu_id'].nunique()} sorgu, {len(df)} satır, "
          f"etiketli oran {df['etiketli'].mean():.3f}")

    taban_rrf = taban(df, etiketler, "rrf_sira", -1.0)
    taban_bge = taban(df, etiketler, "bge_rr")
    gecerli = {s for s, v in taban_rrf["ndcg10"].items() if not np.isnan(v)}
    df = df[df["sorgu_id"].isin(gecerli)].sort_values(["sorgu_id", "rrf_sira"]).reset_index(drop=True)
    sec = lambda t: {m: {s: v for s, v in d.items() if s in gecerli} for m, d in t.items()}  # noqa: E731
    taban_rrf, taban_bge = sec(taban_rrf), sec(taban_bge)
    print(f"nDCG ölçülen sorgu: {len(gecerli)} (alakalı etiketi olmayanlar dışlandı)")

    if not args.sinir:
        for ad, t in (("rrf3", taban_rrf), ("bge", taban_bge)):
            o = ortalama(t["ndcg10"])
            if abs(o - DENETIM[ad]) > DENETIM_TOLERANS:
                print(f"UYARI: {ad} nDCG {o:.4f}, wands_olcum.py rakamı {DENETIM[ad]:.4f} ile 1e-4 içinde değil.")
            else:
                print(f"Denetim tamam: {ad} {o:.4f} ~ {DENETIM[ad]:.4f}")

    print(f"\nProtokol: 5 kat x {args.tekrar} tekrar, ltr_cv.PARAM, ayar taraması yok. "
          "Karar kuralı: fark GA alt sınırı > 0 ise kazanç.")
    sistemler = {"rrf3": taban_rrf, "bge": taban_bge,
                 "ltr_A": capraz_dogrula(df, KUME_A, etiketler, args.tekrar),
                 "ltr_B": capraz_dogrula(df, KUME_B, etiketler, args.tekrar)}

    print("\nGenel sonuçlar (sorgu ortalaması)")
    print(f"  {'sistem':<8}" + "".join(f"{m:>9}" for m in METRIKLER))
    for ad, t in sistemler.items():
        print(f"  {ad:<8}" + "".join(f"{ortalama(t[m]):>9.4f}" for m in METRIKLER))

    print("\nEşleştirilmiş bootstrap, nDCG@10 farkı (%95 GA)")
    for a, b in [("ltr_A", "rrf3"), ("ltr_A", "bge"), ("ltr_B", "bge"), ("ltr_B", "ltr_A"), ("bge", "rrf3")]:
        print(fark_satiri(a, sistemler[a]["ndcg10"], b, sistemler[b]["ndcg10"]))

    print("\nGrup çıkarma (nDCG@10; fark = çıkarılmış − tam küme)")
    for kume_ad, kume, tam in (("A", KUME_A, "ltr_A"), ("B", KUME_B, "ltr_B")):
        for g, sutunlar in GRUPLAR.items():
            if not set(sutunlar) & set(kume) or (kume_ad == "B" and g == "bge"):
                continue   # B'den bge çıkarmak A'dır (ltr_B − ltr_A satırı)
            kalan = [c for c in kume if c not in set(sutunlar)]
            r = capraz_dogrula(df, kalan, etiketler, args.tekrar)["ndcg10"]
            print(f"  {kume_ad} eksi {g:<5} nDCG {ortalama(r):.4f} |" + fark_satiri(f"{kume_ad}_eksi_{g}", r, tam,
                                                                                     sistemler[tam]["ndcg10"]))

    for ad, kume in (("A", KUME_A), ("B", KUME_B)):
        o = onem_tablosu(df, kume).head(10)
        print(f"\nÖzellik önemi (gain payı), küme {ad}: " + ", ".join(f"{k} {v:.2f}" for k, v in o.items()))

    sorgu_metni = dict(zip(sorgular["sorgu_id"], sorgular["sorgu"]))
    satirlar = [{"sorgu_id": s, "sorgu": sorgu_metni[s],
                 **{ad: round(t["ndcg10"][s], 4) for ad, t in sistemler.items()}} for s in sorted(gecerli)]
    pd.DataFrame(satirlar).to_csv(OLCUM / f"wands_ltr_sorgu{ek}.csv", index=False, encoding="utf-8-sig")
    ozet = pd.DataFrame({m: {ad: round(ortalama(t[m]), 4) for ad, t in sistemler.items()} for m in METRIKLER})
    ozet.index.name = "sistem"
    ozet.to_csv(OLCUM / f"wands_ltr_ozet{ek}.csv", encoding="utf-8-sig")
    print(f"\nYazıldı: wands_ltr_ozellikler{ek}.parquet, wands_ltr_sorgu{ek}.csv, wands_ltr_ozet{ek}.csv")


if __name__ == "__main__":
    main()
