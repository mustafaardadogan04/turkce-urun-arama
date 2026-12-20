"""Harman (sıralayıcı puanı + RRF sırası) ve LightGBM'in birlikte analizi. Hatta dokunmaz, model çalıştırmaz.

Kullanım (proje kökünden):
    DYLD_FALLBACK_LIBRARY_PATH=.venv/lib/python3.12/site-packages/torch/lib python olcum/harman_ltr.py
Girdi: ltr_ozellikler_30.parquet + ltr_ozellikler_30_yeni.parquet (ltr_ozellik.py), etiketler.csv + etiketler_yeni.csv.
Protokol: ana + yeni birlikte, yakın sorgular aynı katta (ltr_cv.sorgu_gruplari), 5 kat x 5 tekrar.
Harman ağırlığı her katta YALNIZCA eğitim sorgularında seçilir (iç içe doğrulama); sınama sorguları ağırlığı görmez.
"""
import sys
import warnings
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from olcum import ltr_cv as L  # noqa: E402

AGIRLIKLAR = np.round(np.arange(0, 1.01, 0.1), 1)
TEKRAR = 5


def yukle():
    ana = pd.read_parquet(L.OLCUM / "ltr_ozellikler_30.parquet")
    ana = ana[ana["sorgu_id"] != "O06"]
    yeni = pd.read_parquet(L.OLCUM / "ltr_ozellikler_30_yeni.parquet")
    df = pd.concat([ana, yeni]).sort_values(["sorgu_id", "rrf_sira"]).reset_index(drop=True)
    etk = {**L.etiketleri_oku("etiketler.csv"), **L.etiketleri_oku("etiketler_yeni.csv")}
    taban = L.taban_cizgiler(df, etk)
    gecerli = {s for s, v in taban["rrf"].items() if not np.isnan(v)}
    df = df[df["sorgu_id"].isin(gecerli)].reset_index(drop=True)
    n = df.groupby("sorgu_id")["rrf_sira"].transform("size")
    df["rrf_norm"] = 1 - (df["rrf_sira"] - 1) / (n - 1)
    df["tam_norm"] = (df["ytu_rr_norm"] + df["bge_rr_norm"]) / 2
    df["harman_ytu"] = 0.5 * df["ytu_rr_norm"] + 0.5 * df["rrf_norm"]   # LightGBM'e ek özellik
    df["harman_tam"] = 0.5 * df["tam_norm"] + 0.5 * df["rrf_norm"]
    return df, etk


def tablo_olustur(df, etk, sutun):
    """{sorgu_id: [her ağırlık için nDCG]}; skor = w*sutun + (1-w)*rrf_norm."""
    sonuc = {}
    for s, g in df.groupby("sorgu_id"):
        sonuc[s] = np.array([L.ndcg(g, w * g[sutun].to_numpy() + (1 - w) * g["rrf_norm"].to_numpy(), etk[s])
                             for w in AGIRLIKLAR])
    return sonuc


def ic_ice_harman(tablo, sorgular, zorluk, grup):
    """Ağırlığı eğitim sorgularında seç, sınama sorgularında uygula -> ({sorgu: nDCG}, seçilen ağırlıklar)."""
    sonuc = {s: [] for s in sorgular}
    secilen = []
    for t in range(TEKRAR):
        kat = L.katlari_bol(sorgular, zorluk, np.random.default_rng(L.TOHUM + t), grup)
        for k in range(L.KATLAR):
            egitim = [s for s in sorgular if kat[s] != k]
            en_iyi = int(np.argmax(np.mean([tablo[s] for s in egitim], axis=0)))
            secilen.append(AGIRLIKLAR[en_iyi])
            for s in sorgular:
                if kat[s] == k:
                    sonuc[s].append(tablo[s][en_iyi])
    return {s: float(np.mean(v)) for s, v in sonuc.items()}, secilen


def oof_tahmin(df, ozellikler, sorgular, zorluk, grup):
    """Çapraz doğrulamada her satırın sınama tahmini (tekrarlar üzerinden ortalama)."""
    toplam = np.zeros(len(df))
    sayi = np.zeros(len(df))
    for t in range(TEKRAR):
        kat = L.katlari_bol(sorgular, zorluk, np.random.default_rng(L.TOHUM + t), grup)
        kat_serisi = df["sorgu_id"].map(kat)
        for k in range(L.KATLAR):
            egitim, sinama = df[kat_serisi != k], df[kat_serisi == k]
            m = lgb.LGBMRanker(**L.PARAM, random_state=L.TOHUM + t * 10 + k)
            m.fit(egitim[ozellikler], egitim["etiket"], group=egitim.groupby("sorgu_id", sort=False).size().to_numpy())
            toplam[sinama.index] += m.predict(sinama[ozellikler])
            sayi[sinama.index] += 1
    return toplam / sayi


def puanla(df, skor, etk):
    d = df.assign(_s=skor)
    return {s: L.ndcg(g, g["_s"].to_numpy(), etk[s]) for s, g in d.groupby("sorgu_id")}


def normla(df, skor):
    d = df.assign(_s=skor)
    return d.groupby("sorgu_id")["_s"].transform(lambda x: (x - x.min()) / ((x.max() - x.min()) or 1.0)).to_numpy()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    df, etk = yukle()
    sorgular = sorted(df["sorgu_id"].unique())
    zorluk = df.drop_duplicates("sorgu_id").set_index("sorgu_id")["zorluk"].to_dict()
    grup = L.sorgu_gruplari(df)
    ana = {s for s in sorgular if not s.startswith("Y")}
    yeni = set(sorgular) - ana
    print(f"{len(sorgular)} sorgu (ana {len(ana)}, yeni {len(yeni)}), {len(df)} aday satırı\n")

    sonuc = dict(L.taban_cizgiler(df, etk))
    sonuc = {"rrf": sonuc["rrf"], "orta_ytu": sonuc["orta_ytu"], "tam_ort": sonuc["tam_ort"]}

    # Harman (ağırlık iç içe seçilir)
    secimler = {}
    for ad, sutun in (("harman_ytu", "ytu_rr_norm"), ("harman_tam", "tam_norm")):
        tablo = tablo_olustur(df, etk, sutun)
        sonuc[ad], secimler[ad] = ic_ice_harman(tablo, sorgular, zorluk, grup)
        tum_en_iyi = AGIRLIKLAR[int(np.argmax(np.mean([tablo[s] for s in sorgular], axis=0)))]
        print(f"{ad}: kat içi seçilen ağırlık ort. {np.mean(secimler[ad]):.2f} (min {min(secimler[ad])}, maks {max(secimler[ad])}); "
              f"tüm veride en iyi {tum_en_iyi}")
        # aktarım: bir kümede seçilen ağırlık diğerinde
        w_ana = AGIRLIKLAR[int(np.argmax(np.mean([tablo[s] for s in ana], axis=0)))]
        w_yeni = AGIRLIKLAR[int(np.argmax(np.mean([tablo[s] for s in yeni], axis=0)))]
        i_a, i_y = int(np.where(AGIRLIKLAR == w_ana)[0][0]), int(np.where(AGIRLIKLAR == w_yeni)[0][0])
        print(f"   aktarım: ana'da seçilen w={w_ana} -> yeni'de {np.mean([tablo[s][i_a] for s in yeni]):.4f} "
              f"(yeni'nin kendi en iyisi w={w_yeni}: {np.mean([tablo[s][i_y] for s in yeni]):.4f}); "
              f"yeni'de seçilen -> ana'da {np.mean([tablo[s][i_y] for s in ana]):.4f} "
              f"(ana'nın kendi en iyisi w={w_ana}: {np.mean([tablo[s][i_a] for s in ana]):.4f})")

    # LightGBM ve birleşimleri
    a_oz, b_oz = L.KUME_A, L.KUME_B
    oof = {}
    oof["ltr_A"] = oof_tahmin(df, a_oz, sorgular, zorluk, grup)
    oof["ltr_B"] = oof_tahmin(df, b_oz, sorgular, zorluk, grup)
    oof["ltr_A+harman_ozellik"] = oof_tahmin(df, a_oz + ["harman_ytu"], sorgular, zorluk, grup)
    oof["ltr_B+harman_ozellik"] = oof_tahmin(df, b_oz + ["harman_tam"], sorgular, zorluk, grup)
    for ad, skor in oof.items():
        sonuc[ad] = puanla(df, skor, etk)
    # LTR çıktısını RRF sırasıyla %50 karıştırmak
    for ad in ("ltr_A", "ltr_B"):
        sonuc[f"{ad}*rrf"] = puanla(df, 0.5 * normla(df, oof[ad]) + 0.5 * df["rrf_norm"].to_numpy(), etk)

    # Rapor
    z = {s: zorluk[s] for s in sorgular}
    print("\nnDCG@10 (aynı 191 sorgu, aynı protokol)")
    print(f"{'sistem':<24}{'tümü':>8}{'ana74':>8}{'yeni':>8}{'kolay':>8}{'orta':>8}{'zor':>8}")
    for ad, d in sonuc.items():
        def ort(kume):
            return np.mean([d[s] for s in kume])
        print(f"{ad:<24}{ort(sorgular):>8.4f}{ort(ana):>8.4f}{ort(yeni):>8.4f}"
              + "".join(f"{ort([s for s in sorgular if z[s] == k]):>8.4f}" for k in ("kolay", "orta", "zor")))

    print("\nEşleştirilmiş fark, tüm 191 sorgu (bootstrap %95 GA)")
    for a, b in [("harman_ytu", "orta_ytu"), ("harman_tam", "tam_ort"), ("harman_ytu", "tam_ort"),
                 ("ltr_A", "orta_ytu"), ("ltr_B", "tam_ort"), ("ltr_A+harman_ozellik", "harman_ytu"),
                 ("ltr_B+harman_ozellik", "harman_tam"), ("ltr_A*rrf", "harman_ytu"), ("ltr_B*rrf", "harman_tam"),
                 ("ltr_A*rrf", "orta_ytu")]:
        print(L.karsilastir(a, sonuc[a], b, sonuc[b]))
    print("\nAna 74'te (eski set) ve yeni 117'de ayrı:")
    for a, b in [("harman_ytu", "orta_ytu"), ("harman_tam", "tam_ort"), ("ltr_A*rrf", "orta_ytu")]:
        for ad, kume in (("ana", ana), ("yeni", yeni)):
            print(f"  [{ad}]" + L.karsilastir(a, {s: sonuc[a][s] for s in kume}, b, {s: sonuc[b][s] for s in kume}))

    # Neden aktarılmıyor: kümeler arası fark
    print("\nKüme farkları")
    for ad, kume in (("ana", ana), ("yeni", yeni)):
        d = df[df["sorgu_id"].isin(kume)]
        p5 = lambda sutun, asc: np.mean([(g.sort_values(sutun, ascending=asc).head(5)["etiket"] == 2).mean() for _, g in d.groupby("sorgu_id")])
        print(f"  {ad}: etiket 2 payı {np.mean(d['etiket'] == 2):.2f}, etiket 0 payı {np.mean(d['etiket'] == 0):.2f}; "
              f"P@5(2) RRF {p5('rrf_sira', True):.3f}, YTÜ {p5('ytu_rr', False):.3f}, BGE {p5('bge_rr', False):.3f}")
    for ad, kume in (("ana", ana), ("yeni", yeni)):
        d = df[df["sorgu_id"].isin(kume)]
        m = lgb.LGBMRanker(**L.PARAM, random_state=L.TOHUM, importance_type="gain").fit(
            d[a_oz], d["etiket"], group=d.groupby("sorgu_id", sort=False).size().to_numpy())
        onem = pd.Series(m.feature_importances_, index=a_oz)
        onem = (onem / onem.sum()).sort_values(ascending=False).head(6)
        print(f"  {ad} üzerinde eğitilen LTR-A önemli özellikler: " + ", ".join(f"{k} {v:.2f}" for k, v in onem.items()))


if __name__ == "__main__":
    main()
