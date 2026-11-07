"""Arama hattı eşdeğerlik kontrolü: hattın çıktısını kaydeder, önceki kayıtla karşılaştırır, nDCG@10 hesaplar.

Kullanım (proje kökünden):
    python olcum/hat_kontrol.py --kaydet olcum/hat_ref.json                  # mevcut hattın çıktısını kaydet
    python olcum/hat_kontrol.py --profil hafif --karsilastir olcum/hat_ref.json
    python olcum/hat_kontrol.py --profil tam                                  # yalnızca nDCG@10 yazdır
İki küme çalıştırılır: "ham" (74 test sorgusu, filtre ve varyant gruplama kapalı: tarama.py ile aynı koşul) ve
"filtreli" (filtreli_sorgular.csv, hattın varsayılan davranışı). Her sorgunun ilk 30 ürünü karşılaştırılır.
"""
import argparse
import json
import sys
import time
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import pandas as pd  # noqa: E402

from arama.hat import AramaHatti  # noqa: E402
from olcum.degerlendir import K, sorgu_olcumleri  # noqa: E402

OLCUM = KOK / "olcum"
DERINLIK = 30


def calistir(hat):
    sonuc = {"ham": {}, "filtreli": {}}
    ham = pd.read_csv(OLCUM / "test_sorgulari.csv", encoding="utf-8-sig", dtype=str).fillna("")
    flt = pd.read_csv(OLCUM / "filtreli_sorgular.csv", encoding="utf-8-sig", dtype=str).fillna("")
    hat.isinma()
    t0 = time.perf_counter()
    for r in ham.itertuples():
        s = hat.ara(r.sorgu, filtre=False, varyant_grupla=False)["sonuc"]
        sonuc["ham"][r.sorgu_id] = [int(u) for u in s["urun_id"].head(DERINLIK)]
    for r in flt.itertuples():
        s = hat.ara(r.sorgu)["sonuc"]
        durum = s["filtre_durumu"].tolist() if "filtre_durumu" in s else [""] * len(s)
        sonuc["filtreli"][r.sorgu_id] = [[int(u), d] for u, d in zip(s["urun_id"].head(DERINLIK), durum[:DERINLIK])]
    print(f"{len(ham) + len(flt)} sorgu, {time.perf_counter() - t0:.0f} sn")
    return sonuc


def ndcg(sonuc):
    etk = pd.read_csv(OLCUM / "etiketler.csv", encoding="utf-8-sig", dtype=str).fillna("")
    etiketler = {}
    for r in etk.itertuples():
        etiketler.setdefault(r.sorgu_id, {})[int(r.urun_id)] = int(r.etiket)
    nd = [sorgu_olcumleri(ilk[:K], etiketler.get(sid, {}))["ndcg10"] for sid, ilk in sonuc["ham"].items()]
    nd = [x for x in nd if x == x]
    return sum(nd) / len(nd), len(nd)


def karsilastir(yeni, ref):
    fark = 0
    for bolum in ("ham", "filtreli"):
        for sid, liste in ref[bolum].items():
            if yeni[bolum].get(sid) != liste:
                fark += 1
                a, b = liste, yeni[bolum].get(sid)
                ilk = next((i for i, (x, y) in enumerate(zip(a, b or [])) if x != y), min(len(a), len(b or [])))
                print(f"FARK {bolum} {sid}: ilk ayrım sırası {ilk + 1}")
    print("ÖZDEŞ" if not fark else f"{fark} sorguda fark var")
    return fark


def main():
    ap = argparse.ArgumentParser(description="Hat eşdeğerlik kontrolü.")
    ap.add_argument("--profil", default=None, help="hat profili (yoksa hattın varsayılanı)")
    ap.add_argument("--kaydet", default=None)
    ap.add_argument("--karsilastir", default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    hat = AramaHatti(**({"profil": args.profil} if args.profil else {}))
    sonuc = calistir(hat)
    n, adet = ndcg(sonuc)
    print(f"nDCG@10 (ham, {adet} sorgu): {n:.4f}")
    if args.kaydet:
        with open(args.kaydet, "w", encoding="utf-8") as f:
            json.dump(sonuc, f, ensure_ascii=False)
        print(f"Yazıldı: {args.kaydet}")
    if args.karsilastir:
        with open(args.karsilastir, encoding="utf-8") as f:
            sys.exit(1 if karsilastir(sonuc, json.load(f)) else 0)


if __name__ == "__main__":
    main()
