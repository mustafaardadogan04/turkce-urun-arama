"""Üretim için LTR-A modelini eğitir ve lightgbm gerektirmeyen JSON olarak yazar (arama.ltr.LtrModeli okur).

Eğitim kümesi (--egitim):
  birlesik (varsayılan): birleşik setin eğitim bölümü, 200 sorgu (olcum/birlesik_set.py → ltr_ozellikler_30_birlesik.parquet);
  eski: ltr_dogrulama.egitim_kumesi, 191 sorgu (2026-11-20'ye kadarki hat modeli).
Özellik kümesi KUME_A, parametreler PARAM, 5 tohum (TOHUM + t) — ltr_cv.egit_ve_sinama ile aynı biçimde.
Yazdıktan sonra kendini denetler: LtrModeli puanı ile lightgbm tohum ortalaması arasındaki fark 1e-6'yı aşarsa hata verir.

Kullanım (proje kökünden):
    DYLD_FALLBACK_LIBRARY_PATH=.venv/lib/python3.12/site-packages/torch/lib python olcum/ltr_egit.py [--egitim birlesik|eski] [--cikti DOSYA]
Çıktı: Veri/Modeller/ltr_a/model.json (varsayılan).
"""
import argparse
import datetime
import json
import sys
import warnings
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from arama.ltr import LtrModeli  # noqa: E402
from olcum import ltr_cv as L  # noqa: E402
from olcum.ltr_dogrulama import egitim_kumesi  # noqa: E402

TOHUM_SAYISI = 5
SINAMA_EKLERI = ("_dog", "_el")
ESIK = 1e-6


def main():
    ap = argparse.ArgumentParser(description="LTR-A modelini eğitip JSON yazar.")
    ap.add_argument("--cikti", default="Veri/Modeller/ltr_a/model.json", help="çıktı JSON (göreli yol proje köküne göre)")
    ap.add_argument("--egitim", choices=["birlesik", "eski"], default="birlesik",
                    help="birlesik: birleşik setin 200 eğitim sorgusu; eski: 191 sorgu (egitim_kumesi)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")

    birlesik = None
    if args.egitim == "birlesik":
        birlesik = pd.read_parquet(L.OLCUM / "ltr_ozellikler_30_birlesik.parquet")
        birlesik = birlesik.sort_values(["sorgu_id", "rrf_sira"]).reset_index(drop=True)  # birlesik_olcum.py ile aynı sıra
        egitim = birlesik[birlesik["bolum"] == "egitim"].reset_index(drop=True)
    else:
        etk = {**L.etiketleri_oku("etiketler.csv"), **L.etiketleri_oku("etiketler_yeni.csv")}
        egitim = egitim_kumesi(etk)
    ozellikler = list(L.KUME_A)
    grup = egitim.groupby("sorgu_id", sort=False).size().to_numpy()
    modeller = [lgb.LGBMRanker(**L.PARAM, random_state=L.TOHUM + t).fit(egitim[ozellikler], egitim["etiket"], group=grup)
                for t in range(TOHUM_SAYISI)]

    bilgi = {
        "egitim_kumesi": args.egitim, "egitim_sorgu_sayisi": int(egitim["sorgu_id"].nunique()), "egitim_satir_sayisi": int(len(egitim)),
        "param": L.PARAM, "tohumlar": [L.TOHUM + t for t in range(TOHUM_SAYISI)],
        "tarih": datetime.date.today().isoformat(), "lightgbm_surumu": lgb.__version__,
    }
    veri = {"surum": 1, "ozellikler": ozellikler,
            "tohumlar": [[a["tree_structure"] for a in m.booster_.dump_model()["tree_info"]] for m in modeller],
            "bilgi": bilgi}
    cikti = KOK / args.cikti
    cikti.parent.mkdir(parents=True, exist_ok=True)
    with open(cikti, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False)
    print(f"Yazıldı: {cikti} ({cikti.stat().st_size / 1024:.0f} KB) | {bilgi['egitim_sorgu_sayisi']} sorgu, "
          f"{bilgi['egitim_satir_sayisi']} satır, {TOHUM_SAYISI} tohum")

    # Denetim: yazılan JSON'dan okunan model, lightgbm ile aynı puanı vermeli
    model = LtrModeli.yukle(cikti)
    tablolar = {"egitim": egitim}
    if birlesik is not None:
        tablolar["_birlesik"] = birlesik[birlesik["bolum"] == "test"].reset_index(drop=True)  # test 135
    else:
        for ek in SINAMA_EKLERI:
            dosya = L.OLCUM / f"ltr_ozellikler_30{ek}.parquet"
            if dosya.exists():
                tablolar[ek] = pd.read_parquet(dosya).sort_values(["sorgu_id", "rrf_sira"]).reset_index(drop=True)
    en_buyuk = 0.0
    for ad, df in tablolar.items():
        lgb_puan = sum(m.predict(df[ozellikler]) for m in modeller) / TOHUM_SAYISI
        fark = float(np.abs(model.puanla(df) - lgb_puan).max())
        en_buyuk = max(en_buyuk, fark)
        print(f"Denetim [{ad}]: en büyük mutlak fark {fark:.2e}")
    if en_buyuk > ESIK:
        sys.exit(f"HATA: LtrModeli ile lightgbm puanları uyuşmuyor ({en_buyuk:.2e} > {ESIK:.0e})")

    # Bilgi amaçlı: sınama setlerinde ortalama nDCG@10 (birleşik testte alakalısı olmayan sorgu 0 sayılır)
    for ek in tablolar:
        if ek == "egitim":
            continue
        df, e = tablolar[ek], L.etiketleri_oku(f"etiketler{ek}.csv")
        df = df.assign(tahmin=model.puanla(df))
        v = [L.ndcg(g, g["tahmin"].to_numpy(), e.get(s, {})) for s, g in df.groupby("sorgu_id")]
        v = [0.0 if np.isnan(x) else x for x in v] if ek == "_birlesik" else [x for x in v if not np.isnan(x)]
        print(f"nDCG@10 [{ek}]: {np.mean(v):.4f} ({len(v)} sorgu)")


if __name__ == "__main__":
    main()
