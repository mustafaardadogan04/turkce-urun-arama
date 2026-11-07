"""Bütün kombinasyon taraması: aday kaynakları x RRF k x yeniden sıralayıcı x aday sayısı.

Model çalıştırmaz: BM25/vektör listeleri olcum/sistem_sonuclari.json'dan, yeniden sıralayıcı puanları
olcum/rerank_puanlari.json'dan (rerank_onbellek.py) okunur.

Kullanım (proje kökünden):
    python olcum/tarama.py [--haric O06]
Çıktılar: olcum/tarama_sonuclari.csv (her kombinasyon), olcum/tarama_etiketsiz.csv (etiketi olmayan ilk-10 çiftleri)
"""
import argparse
import itertools
import json
import math
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from arama.ayar import ayar_yukle, yol  # noqa: E402
from olcum.degerlendir import K, grup_haritasi, grup_olcumleri, sorgu_olcumleri  # noqa: E402

OLCUM = KOK / "olcum"
KAYNAKLAR = ["bm25_zeyrek", "vektor_trendyol", "vektor_ytu", "vektor_e5"]
KISA = {"bm25_zeyrek": "bm25", "vektor_trendyol": "trendyol", "vektor_ytu": "ytu", "vektor_e5": "e5"}
RRF_KLER = [10, 30, 60, 100]
ADAY_SAYILARI = [20, 30, 50]
SIRALAYICILAR = ["yok", "ytu", "bge", "ytu+bge_ort", "ytu+bge_rrf"]
BIRLESIK_RRF_K = 60  # iki sıralayıcının sıralarını birleştirirken (topluluk.py ile aynı)
BOOT = 2000
TOHUM = 42


def rrf_listesi(listeler, k):
    """RRF birleşimi (arama/birlestir.py ile aynı eşitlik kuralı); listeler: [(urun_id, sira, puan)]. -> [urun_id]."""
    puan, en_iyi = {}, {}
    for liste in listeler:
        for u, sira, _ in liste:
            puan[u] = puan.get(u, 0.0) + 1.0 / (k + sira)
            en_iyi[u] = min(en_iyi.get(u, sira), sira)
    return [u for u in sorted(puan, key=lambda u: (-round(puan[u], 6), en_iyi[u], u))][:50]


def sirala_puana_gore(adaylar, puan):
    """Puana göre azalan, eşitlikte önceki sıraya göre (arama/yeniden_sirala.py ile aynı)."""
    return sorted(adaylar, key=lambda u: (-puan[u], adaylar.index(u)))


def minmax(adaylar, p):
    degerler = [p[u] for u in adaylar]
    alt, ust = min(degerler), max(degerler)
    aralik = (ust - alt) or 1.0
    return {u: (p[u] - alt) / aralik for u in adaylar}


def yeniden_sirala(adaylar, ad, ytu, bge):
    """adaylar: RRF'nin ilk N ürünü. ytu/bge: urun_id -> puan sözlükleri."""
    if ad == "yok":
        return list(adaylar)
    if ad == "ytu":
        return sirala_puana_gore(adaylar, ytu)
    if ad == "bge":
        return sirala_puana_gore(adaylar, bge)
    if ad == "ytu+bge_ort":
        a, b = minmax(adaylar, ytu), minmax(adaylar, bge)
        return sirala_puana_gore(adaylar, {u: (a[u] + b[u]) / 2 for u in adaylar})
    if ad == "ytu+bge_rrf":
        # topluluk.py ile aynı: önce her sıralayıcının sırası, sonra RRF
        sira_y = {u: i for i, u in enumerate(sirala_puana_gore(adaylar, ytu), start=1)}
        sira_b = {u: i for i, u in enumerate(sirala_puana_gore(adaylar, bge), start=1)}
        p = {u: round(1 / (BIRLESIK_RRF_K + sira_y[u]) + 1 / (BIRLESIK_RRF_K + sira_b[u]), 6) for u in adaylar}
        return sirala_puana_gore(adaylar, p)
    raise ValueError(ad)


def main():
    ap = argparse.ArgumentParser(description="Bütün kombinasyonları tarar.")
    ap.add_argument("--haric", default="", help="virgülle ayrılmış, dışlanacak sorgu_id'ler")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    haric = {s.strip() for s in args.haric.split(",") if s.strip()}

    ayar = ayar_yukle("tr")
    urunler = pd.read_parquet(yol(ayar, "urunler"))
    grup_of = grup_haritasi(urunler.set_index("urun_id"))
    sorgular = pd.read_csv(OLCUM / "test_sorgulari.csv", encoding="utf-8-sig", dtype=str).fillna("")
    sorgular = sorgular[~sorgular["sorgu_id"].isin(haric)].reset_index(drop=True)
    etk = pd.read_csv(OLCUM / "etiketler.csv", encoding="utf-8-sig", dtype=str).fillna("")
    etiketler = {}
    for r in etk.itertuples():
        etiketler.setdefault(r.sorgu_id, {})[int(r.urun_id)] = int(r.etiket)
    with open(OLCUM / "sistem_sonuclari.json", encoding="utf-8") as f:
        kaynak = json.load(f)["sistemler"]
    with open(OLCUM / "rerank_puanlari.json", encoding="utf-8") as f:
        onbellek = json.load(f)["puanlar"]

    kume_listesi = [c for n in range(1, 5) for c in itertools.combinations(KAYNAKLAR, n)]
    kombinasyonlar = []  # (kume, k, siralayici, N)
    for kume, k in itertools.product(kume_listesi, RRF_KLER):
        kombinasyonlar.append((kume, k, "yok", 0))
        for s, n in itertools.product(SIRALAYICILAR[1:], ADAY_SAYILARI):
            kombinasyonlar.append((kume, k, s, n))
    print(f"{len(sorgular)} sorgu, {len(kombinasyonlar)} kombinasyon")

    satirlar = []  # kombinasyon x sorgu
    ilk10 = {}     # (kombinasyon_no, sorgu_id) -> ilk 10
    for sid in sorgular["sorgu_id"]:
        ytu = {int(u): p for u, p in onbellek["ytu"][sid].items()}
        bge = {int(u): p for u, p in onbellek["bge"][sid].items()}
        etiket = etiketler.get(sid, {})
        rrf_onbellek = {}
        for no, (kume, k, s, n) in enumerate(kombinasyonlar):
            if (kume, k) not in rrf_onbellek:
                rrf_onbellek[(kume, k)] = rrf_listesi([kaynak[a][sid] for a in kume], k)
            rrf_u = rrf_onbellek[(kume, k)]
            if s == "yok":
                sirali = rrf_u
            else:
                ust = rrf_u[:n]
                sirali = yeniden_sirala(ust, s, ytu, bge) + rrf_u[n:]
            ilk = sirali[:K]
            ilk10[(no, sid)] = ilk
            m = sorgu_olcumleri(ilk, etiket)
            g = grup_olcumleri(ilk, etiket, grup_of) if grup_of else {"ndcg10_grup": float("nan")}
            satirlar.append({"no": no, "sorgu_id": sid, "ndcg10": m["ndcg10"], "p1": m["p1"],
                             "ndcg10_grup": g["ndcg10_grup"],
                             "etiketsiz": sum(1 for u in ilk if u not in etiket)})
    df = pd.DataFrame(satirlar)

    # Hesaplanamayan (ideal DCG = 0) sorguları dışla
    gecersiz = set(df[df["ndcg10"].isna()]["sorgu_id"])
    if gecersiz:
        print(f"nDCG hesaplanamayan sorgular dışlandı: {sorted(gecersiz)}")
        df = df[~df["sorgu_id"].isin(gecersiz)]
    sorgu_idleri = [s for s in sorgular["sorgu_id"] if s not in gecersiz]
    zorluk = sorgular.set_index("sorgu_id")["zorluk"].to_dict()

    nd = df.pivot(index="no", columns="sorgu_id", values="ndcg10")[sorgu_idleri]
    mat = nd.to_numpy()
    zor_maske = np.array([zorluk[s] == "zor" for s in sorgu_idleri])

    # Bootstrap: her yeniden örneklemede kombinasyon ortalamaları; GA ve "birinci olma" sıklığı
    rng = np.random.default_rng(TOHUM)
    idx = rng.integers(0, mat.shape[1], size=(BOOT, mat.shape[1]))
    ort_boot = np.stack([mat[:, i].mean(axis=1) for i in idx], axis=1)  # kombinasyon x BOOT
    birinci = (ort_boot == ort_boot.max(axis=0, keepdims=True)).astype(float)
    birinci_orani = birinci.sum(axis=1) / BOOT

    sonuc = pd.DataFrame({
        "no": nd.index,
        "kaynaklar": ["+".join(KISA[a] for a in kombinasyonlar[i][0]) for i in nd.index],
        "n_vektor": [sum(1 for a in kombinasyonlar[i][0] if a.startswith("vektor_")) for i in nd.index],
        "rrf_k": [kombinasyonlar[i][1] for i in nd.index],
        "siralayici": [kombinasyonlar[i][2] for i in nd.index],
        "aday_n": [kombinasyonlar[i][3] for i in nd.index],
        "ndcg10": mat.mean(axis=1),
        "ndcg_alt": np.percentile(ort_boot, 2.5, axis=1),
        "ndcg_ust": np.percentile(ort_boot, 97.5, axis=1),
        "ndcg_zor": mat[:, zor_maske].mean(axis=1),
        "ndcg_grup": df.pivot(index="no", columns="sorgu_id", values="ndcg10_grup")[sorgu_idleri].mean(axis=1).to_numpy(),
        "p1": df.pivot(index="no", columns="sorgu_id", values="p1")[sorgu_idleri].mean(axis=1).to_numpy(),
        "etiketsiz_ilk10": df.groupby("no")["etiketsiz"].sum().reindex(nd.index).to_numpy(),
        "birinci_orani": birinci_orani,
    })

    # Bölünmüş doğrulama: zorluk içinde dönüşümlü iki yarı; birinde seç, diğerinde ölç
    yari = np.zeros(len(sorgu_idleri), dtype=bool)
    for z in ("kolay", "orta", "zor"):
        yer = [i for i, s in enumerate(sorgu_idleri) if zorluk[s] == z]
        for j, i in enumerate(yer):
            yari[i] = j % 2 == 0
    for ad, secim, olcum_k in (("A->B", yari, ~yari), ("B->A", ~yari, yari)):
        sec_ort = mat[:, secim].mean(axis=1)
        ol_ort = mat[:, olcum_k].mean(axis=1)
        en = int(np.argmax(sec_ort))
        sira = int((ol_ort > ol_ort[en]).sum()) + 1
        print(f"Bölünmüş doğrulama {ad}: seçilen {sonuc.loc[en, 'kaynaklar']}|k{sonuc.loc[en, 'rrf_k']}|"
              f"{sonuc.loc[en, 'siralayici']}|N{sonuc.loc[en, 'aday_n']}: seçim yarısı {sec_ort[en]:.3f} -> "
              f"ölçüm yarısı {ol_ort[en]:.3f} (ölçüm yarısında {sira}. sırada, en iyi {ol_ort.max():.3f})")
    sonuc["ndcg_yari_a"] = mat[:, yari].mean(axis=1)
    sonuc["ndcg_yari_b"] = mat[:, ~yari].mean(axis=1)

    sonuc = sonuc.sort_values("ndcg10", ascending=False).reset_index(drop=True)
    cikti = sonuc.drop(columns="no").round(4)
    cikti.to_csv(OLCUM / "tarama_sonuclari.csv", index=False, encoding="utf-8-sig")
    print("Yazıldı: olcum/tarama_sonuclari.csv")

    # Etiketsiz ilk-10 çiftleri
    eksik = {}
    for (no, sid), ilk in ilk10.items():
        if sid in gecersiz:
            continue
        for u in ilk:
            if u not in etiketler.get(sid, {}):
                eksik[(sid, u)] = eksik.get((sid, u), 0) + 1
    if eksik:
        u_idx = urunler.set_index("urun_id")
        satir = []
        sorgu_bilgi = sorgular.set_index("sorgu_id")
        for (sid, u), c in sorted(eksik.items()):
            r = u_idx.loc[u]
            satir.append({"sorgu_id": sid, "zorluk": sorgu_bilgi.loc[sid, "zorluk"], "sorgu": sorgu_bilgi.loc[sid, "sorgu"],
                          "beklenen": sorgu_bilgi.loc[sid, "beklenen"], "urun_id": u, "baslik": r["baslik"],
                          "kategori_yolu": r["kategori_yolu"], "renk": r["renk"], "cinsiyet": r["cinsiyet"],
                          "kombinasyon_sayisi": c})
        pd.DataFrame(satir).to_csv(OLCUM / "tarama_etiketsiz.csv", index=False, encoding="utf-8-sig")
    print(f"Etiketsiz (sorgu, ürün) çifti: {len(eksik)} -> olcum/tarama_etiketsiz.csv")

    # Özet
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    kolon = ["kaynaklar", "rrf_k", "siralayici", "aday_n", "ndcg10", "ndcg_alt", "ndcg_ust", "ndcg_zor",
             "birinci_orani", "etiketsiz_ilk10"]
    print("\nEn iyi 15 kombinasyon (nDCG@10):")
    print(cikti[kolon].head(15).to_string(index=False))
    print("\nHer (vektör sayısı, sıralayıcı) grubunda en iyi:")
    grup = cikti.sort_values("ndcg10", ascending=False).groupby(["n_vektor", "siralayici"], sort=True).head(1)
    print(grup.sort_values(["n_vektor", "siralayici"])[kolon + ["n_vektor"]].to_string(index=False))


if __name__ == "__main__":
    main()
