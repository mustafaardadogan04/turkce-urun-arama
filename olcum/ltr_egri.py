"""LTR-A öğrenme eğrisi: eğitim sorgusu sayısı arttıkça (dondurulmuş ayarlar) kör setlerde nDCG@10 hâlâ yükseliyor mu?

Kullanım (proje kökünden):
    DYLD_FALLBACK_LIBRARY_PATH=.venv/lib/python3.12/site-packages/torch/lib python olcum/ltr_egri.py
Seçenekler: --boyutlar (varsayılan 25,50,75,100,125,150,175,191; eğitim sorgu sayısı her zaman eklenir), --tekrar (20),
--tohum (42), --haric-el (E010,E019,E020,E059,E066), --cakisma (10; "asıl" küme eşiği, tam havuza göre).

Yöntem: eğitim havuzunun iç içe rastgele alt kümeleriyle LTR-A (PARAM aynen, 5 tohum) eğitilir; V (doğrulama) ve E
(el sorguları) sınama kümelerinde ölçülür. Tam boyut her tekrarda aynı olduğundan bir kez hesaplanır.
Sınama kümeleri ltr_dogrulama.py ile aynı kurallarla kurulur (V: NaN dışlanır; E: --haric-el çıkar, NaN = 0).
Karar kuralı (V+E_asil, tam − 150 eşleştirilmiş fark): fark >= 0.005 ve %95 GA sıfırı dışlıyorsa YÜKSELİYOR;
fark < 0.002 ise DÜZ; aksi BELİRSİZ.
Bağlı model değişmez; V ve E'nin yalnız toplam rakamlarına bakılır, bunlarla ayar yapılmaz.
Çıktı: ekrana tablo + olcum/ltr_egri.csv (boyut, kume, ortalama, std, tekrar; boyut 0 = taban çizgisi).
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from olcum import ltr_cv as L  # noqa: E402
from olcum.degerlendir import bootstrap  # noqa: E402
from olcum.dogrulama_kume import cakismayanlar, en_cok_ortak, ic_ice_alt_kumeler, nan_sifirla  # noqa: E402
from olcum.ltr_dogrulama import egitim_kumesi  # noqa: E402

BEKLENEN_V, BEKLENEN_E, DENETIM_TOL = 0.8484, 0.7975, 0.0005
KUMELER = ("V", "E_asil", "E_tumu", "V+E_asil")
FARKLAR = (150, 100, 50)


def ort(d, kume):
    return float(np.mean([d[s] for s in sorted(kume)]))


def main():
    ap = argparse.ArgumentParser(description="LTR-A öğrenme eğrisi.")
    ap.add_argument("--boyutlar", default="25,50,75,100,125,150,175,191")
    ap.add_argument("--tekrar", type=int, default=20)
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--haric-el", default="E010,E019,E020,E059,E066", help="E setinden çıkarılacak sorgu_id'ler")
    ap.add_argument("--cakisma", type=int, default=10, help="eğitim sorgusuyla ortak aday eşiği; ve üstü 'asıl' dışı")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    if args.tekrar < 1:
        sys.exit("--tekrar en az 1 olmalı")

    etk = {}
    for dosya in ("etiketler.csv", "etiketler_yeni.csv", "etiketler_dog.csv", "etiketler_el.csv"):
        etk.update(L.etiketleri_oku(dosya))
    egitim = egitim_kumesi(etk)
    egitim_ids = sorted(egitim["sorgu_id"].unique())
    tam = len(egitim_ids)
    istenen = sorted({int(x) for x in args.boyutlar.split(",") if x.strip()})
    if istenen and istenen[-1] > tam:
        sys.exit(f"--boyutlar içindeki en büyük değer ({istenen[-1]}) eğitim sorgu sayısını ({tam}) aşıyor")
    boyutlar = sorted(set(istenen) | {tam})
    kismi = [n for n in boyutlar if n < tam]

    # Sınama kümeleri (ltr_dogrulama.py kurallarıyla aynı)
    v_df = pd.read_parquet(L.OLCUM / "ltr_ozellikler_30_dog.parquet").sort_values(["sorgu_id", "rrf_sira"]).reset_index(drop=True)
    taban_v = L.taban_cizgiler(v_df, etk)
    v_gecerli = {s for s, x in taban_v["rrf"].items() if not np.isnan(x)}
    v_df = v_df[v_df["sorgu_id"].isin(v_gecerli)].reset_index(drop=True)
    haric = {x.strip() for x in args.haric_el.split(",") if x.strip()}
    e_df = pd.read_parquet(L.OLCUM / "ltr_ozellikler_30_el.parquet")
    e_df = e_df[~e_df["sorgu_id"].isin(haric)].sort_values(["sorgu_id", "rrf_sira"]).reset_index(drop=True)
    taban_e = nan_sifirla(L.taban_cizgiler(e_df, etk))
    taban_v = {k: {s: x for s, x in d.items() if s in v_gecerli} for k, d in taban_v.items()}
    v_ids, e_ids = set(v_df["sorgu_id"]), set(e_df["sorgu_id"])
    e_asil = cakismayanlar(en_cok_ortak(e_df, egitim), args.cakisma) & e_ids
    kume_ids = {"V": v_ids, "E_asil": e_asil, "E_tumu": e_ids, "V+E_asil": v_ids | e_asil}
    sinama = pd.concat([v_df, e_df], ignore_index=True)
    print(f"Eğitim havuzu {tam} sorgu | V {len(v_ids)}, E_tumu {len(e_ids)}, E_asil {len(e_asil)} sorgu | "
          f"boyutlar {boyutlar} | tekrar {args.tekrar}")

    def olc(alt_egitim):
        d = L.egit_ve_sinama(alt_egitim, sinama, L.KUME_A, etk)
        return {s: (0.0 if np.isnan(x) else x) for s, x in d.items()}

    t0 = time.time()
    tam_sonuc = olc(egitim)
    print(f"Tam boyut ({tam}) hesaplandı, {time.time() - t0:.0f} sn")
    sonuc = [{tam: tam_sonuc} for _ in range(args.tekrar)]  # tekrar -> boyut -> {sorgu: nDCG}
    alt_kumeler = ic_ice_alt_kumeler(egitim_ids, kismi, args.tekrar, args.tohum)
    for t, alt_t in enumerate(alt_kumeler):
        for n, alt in alt_t.items():
            sonuc[t][n] = olc(egitim[egitim["sorgu_id"].isin(alt)])
        print(f"tekrar {t + 1}/{args.tekrar}  {time.time() - t0:.0f} sn")

    # Tablo
    taban = {"orta_ytu": {**taban_v["orta_ytu"], **taban_e["orta_ytu"]}, "tam_ort": {**taban_v["tam_ort"], **taban_e["tam_ort"]}}
    satirlar, ozet = [], {}
    for n in boyutlar:
        for k in KUMELER:
            v = np.array([ort(sonuc[t][n], kume_ids[k]) for t in range(args.tekrar)])
            ozet[(n, k)] = (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0)
            satirlar.append({"boyut": n, "kume": k, "ortalama": round(v.mean(), 4), "std": round(ozet[(n, k)][1], 4), "tekrar": args.tekrar})
    print("\nnDCG@10 (tekrarlar arası ortalama ± std)")
    print(f"{'boyut':>8}" + "".join(f"{k:>18}" for k in KUMELER))
    for n in boyutlar:
        print(f"{n:>8}" + "".join(f"{ozet[(n, k)][0]:>10.4f} ±{ozet[(n, k)][1]:.4f}" for k in KUMELER))
    for ad, d in taban.items():
        degerler = [ort(d, kume_ids[k]) for k in KUMELER]
        print(f"{ad:>8}" + "".join(f"{x:>18.4f}" for x in degerler))
        for k, x in zip(KUMELER, degerler):
            satirlar.append({"boyut": 0, "kume": f"{k}:{ad}", "ortalama": round(x, 4), "std": 0.0, "tekrar": 1})

    v_tam, e_tam = ozet[(tam, "V")][0], ozet[(tam, "E_tumu")][0]
    print(f"\nDenetim (tam boyut): V {v_tam:.4f} (beklenen {BEKLENEN_V}), E_tumu {e_tam:.4f} (beklenen {BEKLENEN_E})")
    if abs(v_tam - BEKLENEN_V) > DENETIM_TOL or abs(e_tam - BEKLENEN_E) > DENETIM_TOL:
        print("UYARI: tam boyut ortalaması beklenen değerden ±0.0005'ten fazla sapıyor.")

    # Eşleştirilmiş farklar: sorgu başına tekrarlar üzerinden ortalama
    sorgu_ort = {n: {s: float(np.mean([sonuc[t][n][s] for t in range(args.tekrar)])) for s in v_ids | e_ids} for n in boyutlar}
    karar = None
    for k in ("V", "E_asil", "V+E_asil"):
        print(f"\nEşleştirilmiş fark [{k}] (bootstrap %95 GA, sorgular üzerinden)")
        ids = sorted(kume_ids[k])
        for b in FARKLAR:
            if b not in boyutlar or b >= tam:
                continue
            fark = np.array([sorgu_ort[tam][s] - sorgu_ort[b][s] for s in ids])
            o, alt, ust = bootstrap(fark)
            isaret = "  anlamlı" if (alt > 0 or ust < 0) else ""
            print(f"  tam({tam}) − {b}: {o:+.4f} [{alt:+.4f}, {ust:+.4f}]{isaret}")
            if k == "V+E_asil" and b == 150:
                karar = (o, alt, ust)
    if karar is not None:
        o, alt, ust = karar
        if o >= 0.005 and (alt > 0 or ust < 0):
            sonuc_yazi = "YÜKSELİYOR"
        elif o < 0.002:
            sonuc_yazi = "DÜZ"
        else:
            sonuc_yazi = "BELİRSİZ"
        print(f"\nKarar [V+E_asil, tam − 150]: fark {o:+.4f} [{alt:+.4f}, {ust:+.4f}] -> {sonuc_yazi}")
    else:
        print("\nKarar satırı atlandı: 150 boyutu listede yok.")

    pd.DataFrame(satirlar).to_csv(L.OLCUM / "ltr_egri.csv", index=False, encoding="utf-8-sig")
    print("Yazıldı: ltr_egri.csv")


if __name__ == "__main__":
    main()
