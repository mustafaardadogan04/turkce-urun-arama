"""Dondurulmuş modellerle kör doğrulama: ana 74 + yeni 117 sorguyla eğitilen LightGBM ve önceden seçilmiş harman
ağırlıkları, hiç görülmemiş bir sınama setinde (ltr_ozellikler_30{ek}.parquet) ölçülür. Bu sette ayar yapılmaz.

Kullanım (proje kökünden):
    DYLD_FALLBACK_LIBRARY_PATH=.venv/lib/python3.12/site-packages/torch/lib python olcum/ltr_dogrulama.py
    ... python olcum/ltr_dogrulama.py --ek _el --sorgular olcum/el_sorgulari.csv --sifir-say --haric E010,E019,E020,E059,E066
Seçenekler: --ek (sınama seti soneki, varsayılan _dog), --sorgular (bolum alt kümeleri için sorgu CSV'si),
--haric (ölçümden tamamen çıkarılacak sorgular), --cakisma (eğitim sorgusuyla ortak aday eşiği; bu sayı ve üstü
olanlar "asıl" kümeden çıkar), --sifir-say (nDCG'si hesaplanamayan sorguları atma, hepsinde 0 say).
Sorgu bazlı sonuçlar olcum/ltr_dogrulama{ek}.csv dosyasına yazılır.
Harman ağırlıkları harman_ltr.py çıktısından (191 sorguda en iyi): YTÜ+RRF için 0,5; (YTÜ+BGE)/2+RRF için 0,8.
"""
import argparse
import sys
import warnings
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from olcum import ltr_cv as L  # noqa: E402
from olcum.dogrulama_kume import alt_kumeler, cakismayanlar, en_cok_ortak, nan_sifirla  # noqa: E402

W_YTU, W_TAM = 0.5, 0.8


def harman(df, etk, sutun, w):
    sonuc = {}
    for s, g in df.groupby("sorgu_id"):
        rr = 1 - (g["rrf_sira"].to_numpy() - 1) / (len(g) - 1)
        skor = w * g[sutun].to_numpy() + (1 - w) * rr
        sonuc[s] = L.ndcg(g, skor, etk[s])
    return sonuc


def egitim_kumesi(etk):
    """Eğitim kümesi: ana 74 (O06 hariç) + yeni 117; nDCG'si hesaplanamayan sorgular dışlanır. etk: etiket sözlüğü."""
    ana = pd.read_parquet(L.OLCUM / "ltr_ozellikler_30.parquet")
    ana = ana[ana["sorgu_id"] != "O06"]
    yeni = pd.read_parquet(L.OLCUM / "ltr_ozellikler_30_yeni.parquet")
    egitim = pd.concat([ana, yeni]).sort_values(["sorgu_id", "rrf_sira"]).reset_index(drop=True)
    return egitim[egitim["sorgu_id"].map(lambda s: not np.isnan(L.ndcg(egitim[egitim.sorgu_id == s], -egitim[egitim.sorgu_id == s]["rrf_sira"].to_numpy(), etk[s])))]


def ort_zorluk(d, kume, z, zorluk=None):
    """Kümedeki (ve verilmişse zorluktaki) sorguların ortalama nDCG'si; sorgu yoksa '-'."""
    v = [d[s] for s in d if s in kume and (zorluk is None or z[s] == zorluk)]
    return f"{np.mean(v):>8.4f}" if v else f"{'-':>8}"


def main():
    ap = argparse.ArgumentParser(description="Dondurulmuş modellerle kör doğrulama.")
    ap.add_argument("--ek", default="_dog", help="sınama seti soneki (ltr_ozellikler_30{ek}.parquet, etiketler{ek}.csv)")
    ap.add_argument("--sorgular", default=None, help="sınama sorgu CSV'si (proje köküne göre); bolum alt kümeleri için")
    ap.add_argument("--haric", default="", help="virgülle ayrılmış, ölçümden çıkarılacak sorgu_id'ler")
    ap.add_argument("--cakisma", type=int, default=10, help="eğitim sorgusuyla ortak aday eşiği; ve üstü 'asıl' dışı")
    ap.add_argument("--sifir-say", action="store_true", help="nDCG'si hesaplanamayan sorguları atma, 0 say")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    haric = {x.strip() for x in args.haric.split(",") if x.strip()}
    dog = pd.read_parquet(L.OLCUM / f"ltr_ozellikler_30{args.ek}.parquet")
    etk = {**L.etiketleri_oku("etiketler.csv"), **L.etiketleri_oku("etiketler_yeni.csv"), **L.etiketleri_oku(f"etiketler{args.ek}.csv")}
    egitim = egitim_kumesi(etk)
    cikarilan = sorted(haric & set(dog["sorgu_id"]))
    dog = dog[~dog["sorgu_id"].isin(haric)]
    dog = dog.sort_values(["sorgu_id", "rrf_sira"]).reset_index(drop=True)
    taban = L.taban_cizgiler(dog, etk)
    hesaplanamayan = sorted(s for s, v in taban["rrf"].items() if np.isnan(v))
    gecerli = set(taban["rrf"]) if args.sifir_say else {s for s, v in taban["rrf"].items() if not np.isnan(v)}
    dog = dog[dog["sorgu_id"].isin(gecerli)].reset_index(drop=True)
    sonuc = {k: {s: v for s, v in d.items() if s in gecerli} for k, d in taban.items()}
    sonuc = {k: sonuc[k] for k in ("rrf", "orta_ytu", "tam_ort")}
    dog = dog.assign(tam_norm=(dog["ytu_rr_norm"] + dog["bge_rr_norm"]) / 2)
    sonuc["harman_ytu(0.5)"] = harman(dog, etk, "ytu_rr_norm", W_YTU)
    sonuc["harman_tam(0.8)"] = harman(dog, etk, "tam_norm", W_TAM)
    sonuc["ltr_A"] = L.egit_ve_sinama(egitim, dog, L.KUME_A, etk)
    sonuc["ltr_B"] = L.egit_ve_sinama(egitim, dog, L.KUME_B, etk)
    if args.sifir_say:
        sonuc = nan_sifirla(sonuc)

    ortak = en_cok_ortak(dog, egitim)
    asil = cakismayanlar(ortak, args.cakisma) & gecerli
    sorgular = pd.read_csv(KOK / args.sorgular, encoding="utf-8-sig", dtype=str) if args.sorgular else None
    kumeler = alt_kumeler(gecerli, asil, sorgular)

    notu = "nDCG hesaplanamayan 0 sayıldı" if args.sifir_say else "nDCG hesaplanamayan dışlandı"
    print(f"Eğitim {egitim['sorgu_id'].nunique()} sorgu | sınama ({args.ek}) {len(gecerli)} sorgu ({notu})")
    print(f"Çakışma (eşik {args.cakisma}): {len(gecerli) - len(asil)} sorgu >= eşik (asıl dışı), {len(asil)} sorgu < eşik (asıl)")
    if cikarilan:
        print(f"--haric ile çıkarılan ({len(cikarilan)}): {', '.join(cikarilan)}")
    if args.sifir_say and hesaplanamayan:
        print(f"--sifir-say ile 0 sayılan ({len(hesaplanamayan)}): {', '.join(hesaplanamayan)}")
    print()
    z = dog.drop_duplicates("sorgu_id").set_index("sorgu_id")["zorluk"].to_dict()
    for kume_ad, kume in kumeler.items():
        print(f"[{kume_ad}] n={len(kume)}")
        print(f"{'sistem':<18}{'tümü':>8}{'kolay':>8}{'orta':>8}{'zor':>8}")
        for ad, d in sonuc.items():
            print(f"{ad:<18}" + ort_zorluk(d, kume, z) + "".join(ort_zorluk(d, kume, z, k) for k in ("kolay", "orta", "zor")))
        print()
    cesitler = [("harman_ytu(0.5)", "orta_ytu"), ("harman_tam(0.8)", "tam_ort"), ("ltr_A", "orta_ytu"),
                ("ltr_A", "tam_ort"), ("ltr_B", "tam_ort"), ("tam_ort", "orta_ytu"), ("orta_ytu", "rrf")]
    for kume_ad in ("tümü", "asıl", "asıl / kilitli", "asıl / gelistirme"):
        if kume_ad not in kumeler:
            continue
        print(f"Eşleştirilmiş fark [{kume_ad}] (bootstrap %95 GA)")
        for a, b in cesitler:
            alt = lambda d: {s: v for s, v in d.items() if s in kumeler[kume_ad]}  # noqa: E731
            print(L.karsilastir(a, alt(sonuc[a]), b, alt(sonuc[b])))
        print()
    satirlar = pd.DataFrame({"sorgu_id": sorted(gecerli)})
    satirlar["zorluk"] = satirlar["sorgu_id"].map(z)
    satirlar["en_cok_ortak"] = satirlar["sorgu_id"].map(ortak)
    satirlar["asil"] = satirlar["sorgu_id"].isin(asil).astype(int)
    for ad, d in sonuc.items():
        satirlar[ad] = satirlar["sorgu_id"].map(d)
    satirlar.to_csv(L.OLCUM / f"ltr_dogrulama{args.ek}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
