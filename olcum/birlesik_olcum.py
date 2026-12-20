"""Birleşik "eğitim 200 / test 135" setinde bütün sistemleri test 135'te ölçer (birlesik_set.py çıktılarını okur).

Kullanım (proje kökünden; lightgbm gerekir, torch/faiss yüklenmez; macOS'ta libomp için torch'un kopyası):
    DYLD_FALLBACK_LIBRARY_PATH=.venv/lib/python3.12/site-packages/torch/lib python olcum/birlesik_olcum.py
Girdi: ltr_ozellikler_30_birlesik.parquet, etiketler_birlesik.csv, sorgular_birlesik.csv. Çıktı: ekrana tablolar +
olcum/birlesik_sonuclar.csv (sorgu bazlı).
nDCG'si hesaplanamayan (alakalısı olmayan) test sorguları 0 sayılır.
"""
import sys
import warnings
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from arama.ltr import LtrModeli  # noqa: E402
from olcum import ltr_cv as L  # noqa: E402
from olcum.dogrulama_kume import nan_sifirla  # noqa: E402

MODEL_A = KOK / "Veri" / "Modeller" / "ltr_a" / "model_191.json"  # 2026-11-20'ye kadar hattaki model (191 sorgu)
SISTEMLER = ["rrf", "orta_ytu", "tam_ort", "ltr_A_191", "ltr_A_200", "ltr_B_200"]
FARKLAR = [("ltr_A_200", "orta_ytu"), ("ltr_A_200", "tam_ort"), ("ltr_A_200", "ltr_A_191"), ("ltr_A_191", "orta_ytu"),
           ("ltr_B_200", "tam_ort"), ("tam_ort", "orta_ytu"), ("orta_ytu", "rrf")]


def ortalama_tablo(sonuc, kume, zorluk_haritasi, baslik):
    """Bir sorgu kümesinde sistem x (tümü, kolay, orta, zor) ortalama nDCG@10 tablosunu yazdırır."""
    print(f"[{baslik}] n={len(kume)}")
    print(f"{'sistem':<12}{'tümü':>8}{'kolay':>8}{'orta':>8}{'zor':>8}")
    for ad in SISTEMLER:
        d = sonuc[ad]
        satir = f"{ad:<12}{np.mean([d[s] for s in kume]):>8.4f}"
        for z in ("kolay", "orta", "zor"):
            v = [d[s] for s in kume if zorluk_haritasi[s] == z]
            satir += f"{np.mean(v):>8.4f}" if v else f"{'-':>8}"
        print(satir)
    print()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    df = pd.read_parquet(L.OLCUM / "ltr_ozellikler_30_birlesik.parquet")
    sorgular = pd.read_csv(L.OLCUM / "sorgular_birlesik.csv", encoding="utf-8-sig", dtype=str).fillna("")
    sorgular = sorgular[sorgular["bolum"] != "disarida"]
    etk = L.etiketleri_oku("etiketler_birlesik.csv")
    df = df.sort_values(["sorgu_id", "rrf_sira"]).reset_index(drop=True)
    egitim200 = df[df["bolum"] == "egitim"].reset_index(drop=True)
    test = df[df["bolum"] == "test"].reset_index(drop=True)
    egitim191 = egitim200[egitim200["kaynak"] != "ek"].reset_index(drop=True)
    for s in test["sorgu_id"].unique():
        etk.setdefault(s, {})
    kaynak = sorgular.set_index("sorgu_id")["kaynak"].to_dict()
    zorluk = sorgular.set_index("sorgu_id")["zorluk"].to_dict()
    print(f"Eğitim 200: {egitim200['sorgu_id'].nunique()} sorgu | eğitim 191: {egitim191['sorgu_id'].nunique()} | "
          f"test: {test['sorgu_id'].nunique()} sorgu, {len(test)} satır")

    sonuc = {k: v for k, v in L.taban_cizgiler(test, etk).items() if k in SISTEMLER}
    model = LtrModeli.yukle(MODEL_A)
    sonuc["ltr_A_191"] = {s: L.ndcg(g, model.puanla(g), etk[s]) for s, g in test.groupby("sorgu_id")}
    sonuc["ltr_A_200"] = L.egit_ve_sinama(egitim200, test, L.KUME_A, etk)
    sonuc["ltr_B_200"] = L.egit_ve_sinama(egitim200, test, L.KUME_B, etk)
    yeniden = L.egit_ve_sinama(egitim191, test, L.KUME_A, etk)  # denetim: JSON modelle aynı olmalı
    sonuc = nan_sifirla(sonuc)
    yeniden = nan_sifirla({"y": yeniden})["y"]

    fark = {s: abs(sonuc["ltr_A_191"][s] - yeniden[s]) for s in yeniden}
    en_buyuk = max(fark, key=fark.get)
    print(f"Denetim ltr_A_191 (JSON model) - yeniden eğitim: en büyük mutlak fark {fark[en_buyuk]:.2e} ({en_buyuk}), "
          f"ortalama {np.mean(list(fark.values())):.2e}")
    if fark[en_buyuk] > 1e-9:
        farkli = sorted(fark, key=fark.get, reverse=True)[:5]
        print(f"UYARI: fark 1e-9 üstünde; en büyük 5: " + ", ".join(f"{s} {fark[s]:.2e}" for s in farkli))
    print()

    tum = set(test["sorgu_id"])
    zorluk_t = {s: zorluk[s] for s in tum}
    ortalama_tablo(sonuc, tum, zorluk_t, "test 135 tümü")
    for k in ("dog", "el", "ek"):
        ortalama_tablo(sonuc, {s for s in tum if kaynak[s] == k}, zorluk_t, f"kaynak {k}")
    print("Eşleştirilmiş fark (sorgu bazlı bootstrap %95 GA), test 135")
    for a, b in FARKLAR:
        print(L.karsilastir(a, sonuc[a], b, sonuc[b]))

    cikti = pd.DataFrame({"sorgu_id": sorted(tum)})
    cikti["kaynak"] = cikti["sorgu_id"].map(kaynak)
    cikti["zorluk"] = cikti["sorgu_id"].map(zorluk)
    for ad in SISTEMLER:
        cikti[ad] = cikti["sorgu_id"].map(sonuc[ad])
    cikti.to_csv(L.OLCUM / "birlesik_sonuclar.csv", index=False, encoding="utf-8-sig")
    print("\nYazıldı: birlesik_sonuclar.csv")


if __name__ == "__main__":
    main()
