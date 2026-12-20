"""Yeniden sıralayıcı puan önbelleği: her (sorgu, ürün) çifti her modelle bir kez puanlanır.

Cross-encoder her çifti diğer adaylardan bağımsız puanladığı için, dört kaynağın (bm25_zeyrek, vektor_trendyol,
vektor_ytu, vektor_e5) ilk 50 listelerinin birleşimini puanlamak, olcum/tarama.py'nin denediği her kaynak
alt kümesi, RRF k değeri ve aday sayısı için yeterlidir (RRF ilk N'i bu birleşimin alt kümesidir).

Kullanım (proje kökünden):
    python olcum/rerank_onbellek.py [--model ytu|bge ...] [--sinir N] [--sorgular CSV] [--ek SONEK]
Girdi: olcum/sistem_sonuclari{ek}.json (sorgular: --sorgular, varsayılan olcum/test_sorgulari.csv)
Çıktı: olcum/rerank_puanlari{ek}.json  {"puanlar": {model: {sorgu_id: {urun_id: puan}}}, "sureler": {...}}
Mevcut dosyadaki puanlar korunur; yalnızca eksik çiftler puanlanır (kesilirse kaldığı yerden devam eder).
"""
import argparse
import json
import sys
import time
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from arama.ayar import ayar_yukle, yol  # noqa: E402
from arama.metin import GEREKSIZ_KELIMELER  # noqa: E402
from arama.vektor import urun_metni  # noqa: E402
from arama.yazim import YazimDuzeltici, model_sorgusu, sozluk_yukle  # noqa: E402
from arama.yeniden_sirala import YenidenSiralayici  # noqa: E402

OLCUM = KOK / "olcum"
KAYNAKLAR = ("bm25_zeyrek", "vektor_trendyol", "vektor_ytu", "vektor_e5")


def kaydet(veri, cikti):
    gecici = cikti.with_suffix(".json.tmp")
    with open(gecici, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False)
    gecici.replace(cikti)


def main():
    ap = argparse.ArgumentParser(description="Yeniden sıralayıcı puan önbelleğini üretir.")
    ap.add_argument("--model", nargs="+", default=["ytu", "bge"], choices=["ytu", "bge"])
    ap.add_argument("--sinir", type=int, default=None, help="yalnızca ilk N sorgu (deneme)")
    ap.add_argument("--sorgular", default="olcum/test_sorgulari.csv",
                    help="sorgu CSV yolu (göreli yol proje köküne göre)")
    ap.add_argument("--ek", default="", help="dosya adı soneki (örn. _yeni)")
    args = ap.parse_args()
    CIKTI = OLCUM / f"rerank_puanlari{args.ek}.json"
    sys.stdout.reconfigure(encoding="utf-8")

    ayar = ayar_yukle("tr")
    klasor = yol(ayar, "dizin_klasoru")
    sorgular = pd.read_csv(KOK / args.sorgular, encoding="utf-8-sig", dtype=str).fillna("")
    if args.sinir:
        sorgular = sorgular.head(args.sinir)
    urunler = pd.read_parquet(yol(ayar, "urunler")).set_index("urun_id")
    with open(OLCUM / f"sistem_sonuclari{args.ek}.json", encoding="utf-8") as f:
        sonuc = json.load(f)["sistemler"]

    duzeltici = YazimDuzeltici(sozluk_yukle(klasor / "sozluk.json"), ayar["yazim"], GEREKSIZ_KELIMELER,
                               kok_yontemi=ayar["metin"]["kok_bulma"])
    model_metni = {r.sorgu_id: model_sorgusu(r.sorgu, duzeltici.duzelt(r.sorgu)["duzeltmeler"])
                   for r in sorgular.itertuples()}

    aday = {sid: sorted({int(u) for k in KAYNAKLAR for u, _, _ in sonuc[k][sid]}) for sid in sorgular["sorgu_id"]}
    toplam_cift = sum(len(v) for v in aday.values())
    print(f"{len(aday)} sorgu, {toplam_cift} benzersiz (sorgu, ürün) çifti (sorgu başına ort. {toplam_cift / len(aday):.0f})")

    veri = {"puanlar": {}, "sureler": {}}
    if CIKTI.exists():
        with open(CIKTI, encoding="utf-8") as f:
            veri = json.load(f)
        veri.setdefault("sureler", {})

    for m in args.model:
        puanlar = veri["puanlar"].setdefault(m, {})
        eksik = {sid: [u for u in us if str(u) not in puanlar.get(sid, {})] for sid, us in aday.items()}
        n_eksik = sum(len(v) for v in eksik.values())
        print(f"[{m}] eksik çift: {n_eksik}")
        if not n_eksik:
            continue
        ysr = YenidenSiralayici(ayar, m)
        t_model = time.perf_counter()
        try:
            for i, (sid, us) in enumerate(eksik.items(), start=1):
                if not us:
                    continue
                t0 = time.perf_counter()
                metinler = [urun_metni(urunler.loc[u], ysr.alanlar) for u in us]
                p = np.round(ysr.puanla(model_metni[sid], metinler), 4)
                puanlar.setdefault(sid, {}).update({str(u): float(x) for u, x in zip(us, p)})
                print(f"[{m}] {i}/{len(eksik)} {sid}: {len(us)} çift, {time.perf_counter() - t0:.1f} sn", flush=True)
                if i % 5 == 0:
                    kaydet(veri, CIKTI)
        finally:
            ysr.bosalt()
        veri["sureler"][m] = {"cift": n_eksik, "sn": round(time.perf_counter() - t_model, 1),
                              "cift_basina_ms": round((time.perf_counter() - t_model) / n_eksik * 1000, 2)}
        kaydet(veri, CIKTI)
        print(f"[{m}] bitti: {veri['sureler'][m]}")
    print(f"Yazıldı: {CIKTI.relative_to(KOK)}")


if __name__ == "__main__":
    main()
