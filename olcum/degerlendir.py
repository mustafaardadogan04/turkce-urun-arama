"""Sistemlerin sıralama kalitesini etiketlere göre ölçer (nDCG, recall, tam isabet, MRR, P@1).

Kullanım (proje kökünden):
    python olcum/degerlendir.py [--haric O06,K03]
Girdiler: olcum/test_sorgulari.csv, olcum/etiketler.csv, olcum/sistem_sonuclari.json
Çıktılar: olcum/sonuclar_ozet.csv, olcum/sonuclar_sorgu.csv, olcum/sonuclar_grup.csv
(grup bazlı bölüm için ürün tablosunda varyant_grubu sütunu gerekir)
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

from arama.ayar import ayar_yukle, yol  # noqa: E402

OLCUM = KOK / "olcum"
K = 10
SISTEMLER = [
    "bm25_yok", "bm25_zeyrek", "vektor_e5", "vektor_ytu", "vektor_trendyol",
    "rrf_ytu", "rerank_ytu", "rerank_bge", "rrf_trendyol", "rerank_ytu_trendyol",
    "vektor_ytu_ft", "rrf_ytu_ft", "rerank_ytu_ft",
    "top_ytu_bge_ort", "top_ytu_bge_rrf", "top_3rerank_rrf", "top_vektor3_rrf", "top_vektor4_rrf",
    "rrf4", "rerank_ytu_rrf4", "rerank_bge_rrf4", "top_rrf4_ytu_bge_rrf", "top_rrf4_ytu_bge_ort",
]
ZORLUKLAR = ["kolay", "orta", "zor"]
METRIKLER = ["ndcg10", "recall10", "tam10", "mrr10", "p1"]
BASLIKLAR = {"ndcg10": "nDCG@10", "recall10": "Recall@10", "tam10": "Tam@10", "mrr10": "MRR@10", "p1": "P@1"}
CIFTLER = [
    ("bm25_zeyrek", "bm25_yok"), ("vektor_ytu", "vektor_e5"), ("vektor_trendyol", "vektor_e5"),
    ("vektor_ytu", "vektor_trendyol"), ("rrf_ytu", "bm25_zeyrek"), ("rrf_ytu", "vektor_ytu"),
    ("rerank_ytu", "rrf_ytu"), ("rerank_bge", "rrf_ytu"), ("rerank_bge", "rerank_ytu"),
    ("rrf_trendyol", "rrf_ytu"), ("rrf_trendyol", "vektor_trendyol"),
    ("rerank_ytu_trendyol", "rerank_ytu"), ("rerank_ytu_trendyol", "rrf_trendyol"),
    ("rerank_ytu_trendyol", "rerank_bge"),
    ("vektor_ytu_ft", "vektor_ytu"), ("vektor_ytu_ft", "vektor_trendyol"),
    ("rrf_ytu_ft", "rrf_ytu"), ("rerank_ytu_ft", "rerank_ytu"),
    ("rerank_ytu_ft", "rerank_ytu_trendyol"), ("rerank_ytu_ft", "rerank_bge"),
    ("top_ytu_bge_ort", "rerank_ytu"), ("top_ytu_bge_ort", "rerank_bge"),
    ("top_ytu_bge_rrf", "rerank_ytu"), ("top_ytu_bge_rrf", "rerank_bge"),
    ("top_3rerank_rrf", "rerank_ytu"), ("top_3rerank_rrf", "rerank_bge"),
    ("top_vektor3_rrf", "rrf_trendyol"), ("top_vektor3_rrf", "vektor_trendyol"),
    ("top_vektor4_rrf", "rrf_trendyol"), ("top_vektor4_rrf", "vektor_trendyol"),
    ("rrf4", "rrf_trendyol"), ("rerank_ytu_rrf4", "rerank_ytu"), ("rerank_bge_rrf4", "rerank_bge"),
    ("top_rrf4_ytu_bge_rrf", "top_ytu_bge_rrf"), ("top_rrf4_ytu_bge_rrf", "rerank_bge"),
    ("top_rrf4_ytu_bge_ort", "top_ytu_bge_ort"),
]
INCE_AYAR = ["vektor_ytu_ft", "rrf_ytu_ft", "rerank_ytu_ft"]
ORNEK = 10_000
TOHUM = 42


def dcg(kazanclar):
    """Kazanç = 2^rel - 1, indirim = log2(sıra + 1)."""
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(kazanclar))


def sorgu_olcumleri(ilk, etiket):
    """Tek sorgu için metrikler; hesaplanamayanlar NaN (ortalamaya girmez)."""
    nan = float("nan")
    ilk_rel = [etiket.get(u, 0) for u in ilk[:K]]  # etiketsiz ürün = 0
    tum = sorted(etiket.values(), reverse=True)
    ideal = dcg(tum[:K])
    ndcg = dcg(ilk_rel) / ideal if ideal > 0 else nan
    alakali = sum(1 for r in tum if r >= 1)
    # Recall paydası min(alakalı sayısı, 10): sorguların çoğunda 30-45 alakalı ürün var,
    # düz recall'ın üst sınırı 10/40 gibi çok düşük kalır ve sistemleri ayırt etmez.
    recall = sum(1 for r in ilk_rel if r >= 1) / min(alakali, K) if alakali > 0 else nan
    tam = sum(1 for r in ilk_rel if r == 2) / K
    if any(r == 2 for r in tum):
        mrr = next((1 / (i + 1) for i, r in enumerate(ilk_rel) if r == 2), 0.0)
    else:
        mrr = nan
    p1 = float(ilk_rel[0] >= 1) if ilk_rel else 0.0
    return {"ndcg10": ndcg, "recall10": recall, "tam10": tam, "mrr10": mrr, "p1": p1}


def grup_haritasi(urunler):
    """urun_id -> varyant_grubu sözlüğü; sütun yoksa None. Grubu olmayan ürün haritada yer almaz."""
    if "varyant_grubu" not in urunler.columns:
        return None
    return urunler["varyant_grubu"].dropna().to_dict()


def grup_olcumleri(ilk, etiket, grup_of):
    """Grup bazlı nDCG@10, ortalama tekrar ve etiketsiz temsilci sayısı.

    İlk 10 grup anahtarına göre tekrarsızlaştırılır; grup etiketi ilk görülen temsilcinin etiketidir.
    İdeal DCG için etiketli ürünler grup başına en yüksek etikete indirgenir.
    """
    def anahtar(u):
        return grup_of.get(u, ("_tek", u))  # grubu bilinmeyen ürün kendi grubudur

    goruldu, temsilciler = set(), []
    for u in ilk[:K]:
        g = anahtar(u)
        if g not in goruldu:
            goruldu.add(g)
            temsilciler.append(u)
    etiketsiz_temsilci = sum(1 for u in temsilciler if u not in etiket)
    rel = [etiket.get(u, 0) for u in temsilciler]  # etiketsiz temsilci = 0

    en_iyi = {}
    for u, r in etiket.items():
        g = anahtar(u)
        en_iyi[g] = max(en_iyi.get(g, 0), r)
    ideal = dcg(sorted(en_iyi.values(), reverse=True)[:K])
    ndcg = dcg(rel) / ideal if ideal > 0 else float("nan")
    return {"ndcg10_grup": ndcg, "tekrar": len(ilk[:K]) - len(temsilciler),
            "etiketsiz_temsilci": etiketsiz_temsilci}


def grup_bolumu(sorgular, sistemler, sonuc, etiketler, urunler, genel):
    """Grup bazlı sonuç bölümünü basar ve olcum/sonuclar_grup.csv dosyasını yazar."""
    grup_of = grup_haritasi(urunler)
    if grup_of is None:
        print("\nUYARI: ürün tablosunda varyant_grubu yok; grup bazlı bölüm atlandı "
              "(önce python hazirla_veri.py çalıştırın).")
        return
    satirlar = []
    for r in sorgular.itertuples():
        etiket = etiketler.get(r.sorgu_id, {})
        for s in sistemler:
            liste = sorted(sonuc[s].get(r.sorgu_id, []), key=lambda x: x[1])
            ilk = [int(x[0]) for x in liste[:K]]
            satirlar.append({"sorgu_id": r.sorgu_id, "zorluk": r.zorluk, "sistem": s,
                             **grup_olcumleri(ilk, etiket, grup_of)})
    g = pd.DataFrame(satirlar)
    ort = g.groupby("sistem")[["ndcg10_grup", "tekrar"]].mean().reindex(sistemler)
    zor = g.pivot_table(index="sistem", columns="zorluk", values="ndcg10_grup", aggfunc="mean").reindex(sistemler)
    zor = zor.reindex(columns=[z for z in ZORLUKLAR if z in zor.columns])
    etiketsiz = g.groupby("sistem")["etiketsiz_temsilci"].sum().reindex(sistemler)

    print("\nGrup bazlı sonuçlar (ilk 10 varyant_grubu'na göre tekrarsızlaştırılmış)")
    print(f"{'Sistem':<17}{'nDCG@10 grup':>14}{'nDCG@10 ürün':>14}{'ort. tekrar':>13}{'etiketsiz tems.':>17}")
    for s in sistemler:
        print(f"{s:<17}{ort.loc[s, 'ndcg10_grup']:>14.3f}{genel.loc[s, 'ndcg10']:>14.3f}"
              f"{ort.loc[s, 'tekrar']:>13.2f}{int(etiketsiz[s]):>17}")
    print("\nGrup bazlı nDCG@10 — zorluğa göre")
    tablo_yaz([(s, list(zor.loc[s]) + [ort.loc[s, "ndcg10_grup"]]) for s in sistemler],
              list(zor.columns) + ["genel"])
    if int(etiketsiz.sum()):
        print("UYARI: etiketsiz temsilciler 0 sayıldı (yeni temsilciler için aday_havuzu.py yeniden çalıştırılıp etiketlenmeli).")

    cikti = ort.rename(columns={"tekrar": "ort_tekrar"}).copy()
    cikti["ndcg10_urun"] = genel["ndcg10"]
    for z in zor.columns:
        cikti[f"ndcg10_grup_{z}"] = zor[z]
    cikti["etiketsiz_temsilci"] = etiketsiz
    cikti.index.name = "sistem"
    cikti.round(4).to_csv(OLCUM / "sonuclar_grup.csv", encoding="utf-8-sig")
    print("Yazıldı: olcum/sonuclar_grup.csv")


def tablo_yaz(satirlar, sutunlar):
    """Sütun başına en iyi değeri * ile işaretleyip hizalı tablo basar."""
    en_iyi = [max(s[1][j] for s in satirlar) for j in range(len(sutunlar))]
    print(f"{'Sistem':<17}" + "".join(f"{b:>11}" for b in sutunlar))
    for ad, degerler in satirlar:
        hucre = ""
        for j, d in enumerate(degerler):
            isaret = "*" if abs(d - en_iyi[j]) < 1e-12 else " "
            hucre += f"{d:>10.3f}{isaret}"
        print(f"{ad:<17}{hucre}")


def bootstrap(fark):
    """Sorgular üzerinde yeniden örnekleme ile ortalama farkın %95 GA'sı."""
    rng = np.random.default_rng(TOHUM)
    n = len(fark)
    idx = rng.integers(0, n, size=(ORNEK, n))
    ort = fark[idx].mean(axis=1)
    return fark.mean(), np.percentile(ort, 2.5), np.percentile(ort, 97.5)


def ga_yaz(baslik, sorgu_df, alt_kume=None):
    print(baslik)
    nd = sorgu_df.pivot(index="sorgu_id", columns="sistem", values="ndcg10")
    if alt_kume is not None:
        nd = nd.loc[nd.index.isin(alt_kume)]
    for a, b in CIFTLER:
        if a not in nd or b not in nd:
            continue
        fark = (nd[a] - nd[b]).dropna().to_numpy()
        if len(fark) == 0:
            continue
        ort, alt, ust = bootstrap(fark)
        anlamli = "  anlamlı" if (alt > 0 or ust < 0) else ""
        print(f"  {a} − {b}: {ort:+.3f} [{alt:+.3f}, {ust:+.3f}]{anlamli}")


def main():
    ap = argparse.ArgumentParser(description="Sistemleri etiketlere göre değerlendirir.")
    ap.add_argument("--haric", default="", help="virgülle ayrılmış, dışlanacak sorgu_id'ler (örn. O06)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    haric = {s.strip() for s in args.haric.split(",") if s.strip()}
    sorgular = pd.read_csv(OLCUM / "test_sorgulari.csv", encoding="utf-8-sig", dtype=str).fillna("")
    etk = pd.read_csv(OLCUM / "etiketler.csv", encoding="utf-8-sig", dtype=str).fillna("")
    with open(OLCUM / "sistem_sonuclari.json", encoding="utf-8") as f:
        sonuc = json.load(f)["sistemler"]
    topluluk_dosyasi = OLCUM / "sistem_sonuclari_topluluk.json"  # topluluk.py çıktısı (varsa eklenir)
    if topluluk_dosyasi.exists():
        with open(topluluk_dosyasi, encoding="utf-8") as f:
            sonuc.update(json.load(f)["sistemler"])

    etiketler = {}  # sorgu_id -> {urun_id: etiket}
    for r in etk.itertuples():
        etiketler.setdefault(r.sorgu_id, {})[int(r.urun_id)] = int(r.etiket)

    sorgular = sorgular[~sorgular["sorgu_id"].isin(haric)]
    print(f"Dışlanan sorgular: {', '.join(sorted(haric)) if haric else 'yok'}")
    print(f"Değerlendirilen sorgu sayısı: {len(sorgular)}")
    sistemler = [s for s in SISTEMLER if s in sonuc]
    if any(s in sistemler for s in INCE_AYAR):
        print("UYARI: ytu_ft eğitiminde test sorgularının ilişkili kategorileri dışlandı "
              "(egitim/veri/dislanan_kategoriler.json)")

    satirlar, etiketsiz = [], 0
    for r in sorgular.itertuples():
        etiket = etiketler.get(r.sorgu_id, {})
        for s in sistemler:
            liste = sorted(sonuc[s].get(r.sorgu_id, []), key=lambda x: x[1])
            ilk = [int(x[0]) for x in liste[:K]]
            etiketsiz += sum(1 for u in ilk if u not in etiket)
            satirlar.append({"sorgu_id": r.sorgu_id, "zorluk": r.zorluk, "sorgu": r.sorgu, "sistem": s,
                             **sorgu_olcumleri(ilk, etiket)})
    df = pd.DataFrame(satirlar)
    print(f"UYARI kontrolü — ilk 10'da etiketsiz ürün sayısı: {etiketsiz} (beklenen 0)")
    if etiketsiz:
        print("UYARI: etiketsiz ürünler 0 sayıldı.")

    ilk_s = df[df["sistem"] == sistemler[0]]
    print(f"nDCG dışı bırakılan sorgu (ideal DCG = 0): {int(ilk_s['ndcg10'].isna().sum())}")
    print(f"MRR dışı bırakılan sorgu (hiç etiket 2 yok): {int(ilk_s['mrr10'].isna().sum())}")
    print(f"Recall dışı bırakılan sorgu (alakalı ürün yok): {int(ilk_s['recall10'].isna().sum())}")

    # Genel ortalamalar (NaN'lar atlanır)
    genel = df.groupby("sistem")[METRIKLER].mean().reindex(sistemler)
    zorluk_nd = df.pivot_table(index="sistem", columns="zorluk", values="ndcg10", aggfunc="mean").reindex(sistemler)
    zorluk_nd = zorluk_nd.reindex(columns=[z for z in ZORLUKLAR if z in zorluk_nd.columns])

    print("\nGenel sonuçlar (sorgu ortalaması, * = en iyi)")
    tablo_yaz([(s, list(genel.loc[s])) for s in sistemler], [BASLIKLAR[m] for m in METRIKLER])

    print("\nnDCG@10 — zorluğa göre")
    satir_z = [(s, list(zorluk_nd.loc[s]) + [genel.loc[s, "ndcg10"]]) for s in sistemler]
    tablo_yaz(satir_z, list(zorluk_nd.columns) + ["genel"])
    sayilar = sorgular["zorluk"].value_counts()
    print("Sorgu sayısı: " + ", ".join(f"{z}={sayilar.get(z, 0)}" for z in ZORLUKLAR))

    # Eşleştirilmiş bootstrap
    print(f"\nEşleştirilmiş bootstrap ({ORNEK} yeniden örnekleme, tohum {TOHUM}) — nDCG@10 ortalama farkı, %95 GA")
    ga_yaz("Tüm sorgular:", df)
    zor_ids = set(sorgular.loc[sorgular["zorluk"] == "zor", "sorgu_id"])
    ga_yaz(f"Yalnızca zor sorgular (n={len(zor_ids)}):", df, zor_ids)

    # Rerank_ytu'nun RRF'ye göre kazanç/kayıp sorguları
    if "rerank_ytu" in sistemler and "rrf_ytu" in sistemler:
        nd = df.pivot(index="sorgu_id", columns="sistem", values="ndcg10")
        fark = (nd["rerank_ytu"] - nd["rrf_ytu"]).dropna()
        metin = sorgular.set_index("sorgu_id")["sorgu"]
        zor = sorgular.set_index("sorgu_id")["zorluk"]
        for baslik, secim in (("rerank_ytu'nun rrf_ytu'ya göre en çok iyileştirdiği 5 sorgu", fark.nlargest(5)),
                              ("rerank_ytu'nun rrf_ytu'ya göre en çok kötüleştirdiği 5 sorgu", fark.nsmallest(5))):
            print(f"\n{baslik}")
            for sid, d in secim.items():
                print(f"  {sid:<4} ({zor[sid]:<5}) {d:+.3f}  rrf {nd.loc[sid, 'rrf_ytu']:.3f} -> "
                      f"rerank {nd.loc[sid, 'rerank_ytu']:.3f}  \"{metin[sid]}\"")

    # CSV çıktıları
    ozet = genel.copy()
    for z in zorluk_nd.columns:
        ozet[f"ndcg10_{z}"] = zorluk_nd[z]
    ozet.index.name = "sistem"
    ozet.round(4).to_csv(OLCUM / "sonuclar_ozet.csv", encoding="utf-8-sig")
    df[["sorgu_id", "zorluk", "sorgu", "sistem"] + METRIKLER].round(4).to_csv(
        OLCUM / "sonuclar_sorgu.csv", index=False, encoding="utf-8-sig")
    print("\nYazıldı: olcum/sonuclar_ozet.csv, olcum/sonuclar_sorgu.csv")

    # Grup bazlı (varyantları birleştirilmiş) sonuçlar
    urunler = pd.read_parquet(yol(ayar_yukle("tr"), "urunler")).set_index("urun_id")
    grup_bolumu(sorgular, sistemler, sonuc, etiketler, urunler, genel)


if __name__ == "__main__":
    main()
