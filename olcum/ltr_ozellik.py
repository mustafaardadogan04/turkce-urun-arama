"""Öğrenen sıralama (LightGBM) için özellik çıkarımı. Model çalıştırmaz.

Kaynaklar: olcum/sistem_sonuclari.json (BM25/vektör listeleri), olcum/rerank_puanlari.json (YTÜ ve BGE puanları),
ürün tablosu ve olcum/etiketler.csv. Aday kümesi "orta" profilin RRF listesidir (bm25_zeyrek + trendyol + ytu, k=60).

Kullanım (proje kökünden; torch/faiss yüklenmez):
    python olcum/ltr_ozellik.py [--aday 30] [--sorgular CSV] [--ek SONEK]
Girdiler --ek ile sistem_sonuclari{ek}.json, rerank_puanlari{ek}.json, etiketler{ek}.csv olur.
Çıktı: olcum/ltr_ozellikler_<aday>{ek}.parquet (her satır bir sorgu-ürün adayı; etiket: 0/1/2, etiketsiz = 0).
"""
import argparse
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import pandas as pd  # noqa: E402

from arama.ayar import ayar_yukle, yol  # noqa: E402
from arama.ltr import KAYNAKLAR, RRF_K, sorgu_ozellikleri  # noqa: E402
from arama.sorgu_anlama import SorguAnlayici, aile_haritasi  # noqa: E402
from olcum.tarama import rrf_listesi  # noqa: E402

OLCUM = KOK / "olcum"


def main():
    ap = argparse.ArgumentParser(description="LTR özellik tablosu üretir.")
    ap.add_argument("--aday", type=int, default=30, help="RRF listesinin ilk kaç adayı (varsayılan 30 = hat)")
    ap.add_argument("--sorgular", default="olcum/test_sorgulari.csv",
                    help="sorgu CSV yolu (göreli yol proje köküne göre)")
    ap.add_argument("--ek", default="", help="dosya adı soneki (örn. _yeni)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    ayar = ayar_yukle("tr")
    urun = pd.read_parquet(yol(ayar, "urunler")).drop_duplicates("urun_id").set_index("urun_id")
    sorgular = pd.read_csv(KOK / args.sorgular, encoding="utf-8-sig", dtype=str).fillna("")
    etk = pd.read_csv(OLCUM / f"etiketler{args.ek}.csv", encoding="utf-8-sig", dtype=str).fillna("")
    etiketler = {}
    for r in etk.itertuples():
        etiketler.setdefault(r.sorgu_id, {})[int(r.urun_id)] = int(r.etiket)
    with open(OLCUM / f"sistem_sonuclari{args.ek}.json", encoding="utf-8") as f:
        kaynak = json.load(f)["sistemler"]
    with open(OLCUM / f"rerank_puanlari{args.ek}.json", encoding="utf-8") as f:
        onbellek = json.load(f)["puanlar"]

    anlayici = SorguAnlayici(ayar["sorgu_anlama"])
    aileler = aile_haritasi(ayar["sorgu_anlama"]["tur_koruma"]["kategori_aileleri"])

    satirlar = []
    for r in sorgular.itertuples():
        sid = r.sorgu_id
        aday = rrf_listesi([kaynak[a][sid] for a in KAYNAKLAR], RRF_K)[: args.aday]
        ytu = {int(u): p for u, p in onbellek["ytu"][sid].items()}
        bge = {int(u): p for u, p in onbellek["bge"][sid].items()}
        eksik = [u for u in aday if u not in ytu or u not in bge]
        if eksik:
            raise SystemExit(f"{sid}: {len(eksik)} adayın yeniden sıralayıcı puanı yok (rerank_onbellek.py gerekir)")
        satirlar += sorgu_ozellikleri(sid, r.sorgu, aday, kaynak, ytu, bge, etiketler.get(sid, {}), urun, anlayici, aileler)

    df = pd.DataFrame(satirlar)
    df["zorluk"] = df["sorgu_id"].map(sorgular.set_index("sorgu_id")["zorluk"])
    cikti = OLCUM / f"ltr_ozellikler_{args.aday}{args.ek}.parquet"
    df.to_parquet(cikti)
    print(f"{len(df)} satır, {df['sorgu_id'].nunique()} sorgu, etiketli oran {df['etiketli'].mean():.2f} -> {cikti.name}")
    print(df.groupby("sorgu_id")["etiket"].apply(lambda s: (s > 0).sum()).describe().round(1).to_string())


if __name__ == "__main__":
    main()
