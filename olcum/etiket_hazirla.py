"""Bir sorgu seti için kör etiketleme girdisi üretir. Model çalıştırmaz.

Aday kümesi ltr_ozellik.py ile aynıdır (bm25_zeyrek + vektor_trendyol + vektor_ytu, RRF k=60, ilk --aday).
Her sorgunun adayları sorgu bazlı tohumla karıştırılır; çıktıda sistem sırası, puan ve kaynak bilgisi yoktur.

Kullanım (proje kökünden; torch/faiss yüklenmez):
    python olcum/etiket_hazirla.py --cikti Veri/Etiketleme/dog [--sorgular CSV] [--ek SONEK]
                                   [--aday 30] [--parca 4] [--tohum 42]
Girdiler: --sorgular CSV (sorgu_id, sorgu, beklenen), olcum/sistem_sonuclari{ek}.json, ürün tablosu.
Çıktı: --cikti dizininde parca_01.csv, parca_02.csv, ... (her parça --parca sorgu; etiket ve not sütunları boş).
"""
import argparse
import json
import random
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import pandas as pd  # noqa: E402

from arama.ayar import ayar_yukle, yol  # noqa: E402
from olcum.ltr_ozellik import KAYNAKLAR, RRF_K  # noqa: E402
from olcum.tarama import rrf_listesi  # noqa: E402

OLCUM = KOK / "olcum"
URUN_ALANLARI = ["baslik", "kategori_yolu", "marka", "renk", "cinsiyet"]
SUTUNLAR = ["sorgu_id", "sorgu", "beklenen", "urun_id", *URUN_ALANLARI, "etiket", "not"]


def _metin(deger):
    """Eksik (NaN/None) değer boş string olur."""
    return "" if pd.isna(deger) else str(deger)


def adaylari_hazirla(sorgular, kaynak, urun, aday, tohum):
    """Sorgu başına RRF adaylarını karıştırılmış (kör) satırlara çevirir.

    sorgular: sorgu_id/sorgu/beklenen sütunlu DataFrame; kaynak: sistemler sözlüğü;
    urun: urun_id indeksli DataFrame.
    """
    satirlar = []
    for r in sorgular.itertuples():
        sid = r.sorgu_id
        adaylar = rrf_listesi([kaynak[a][sid] for a in KAYNAKLAR], RRF_K)[:aday]
        random.Random(f"{tohum}-{sid}").shuffle(adaylar)
        for u in adaylar:
            satir = {"sorgu_id": sid, "sorgu": r.sorgu, "beklenen": r.beklenen, "urun_id": u}
            for alan in URUN_ALANLARI:
                satir[alan] = _metin(urun.at[u, alan]) if u in urun.index and alan in urun.columns else ""
            satir["etiket"] = ""
            satir["not"] = ""
            satirlar.append(satir)
    return pd.DataFrame(satirlar, columns=SUTUNLAR)


def parcalara_bol(df, sorgu_basina):
    """Satırları sorgu sırasını koruyarak sorgu_basina sorguluk parçalara böler (sorgu bölünmez)."""
    sirali = list(dict.fromkeys(df["sorgu_id"]))
    parcalar = []
    for i in range(0, len(sirali), sorgu_basina):
        grup = sirali[i:i + sorgu_basina]
        parcalar.append(df[df["sorgu_id"].isin(grup)].reset_index(drop=True))
    return parcalar


def main():
    ap = argparse.ArgumentParser(description="Kör etiketleme parçaları üretir.")
    ap.add_argument("--sorgular", default="olcum/test_sorgulari.csv",
                    help="sorgu CSV yolu (göreli yol proje köküne göre)")
    ap.add_argument("--ek", default="", help="dosya adı soneki (örn. _dog)")
    ap.add_argument("--aday", type=int, default=30, help="RRF listesinin ilk kaç adayı")
    ap.add_argument("--parca", type=int, default=4, help="parça başına sorgu sayısı")
    ap.add_argument("--cikti", required=True, help="çıktı dizini (göreli yol proje köküne göre)")
    ap.add_argument("--tohum", type=int, default=42, help="karıştırma tohumu")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    ayar = ayar_yukle("tr")
    urun = pd.read_parquet(yol(ayar, "urunler")).drop_duplicates("urun_id").set_index("urun_id")
    sorgular = pd.read_csv(KOK / args.sorgular, encoding="utf-8-sig", dtype=str).fillna("")
    with open(OLCUM / f"sistem_sonuclari{args.ek}.json", encoding="utf-8") as f:
        kaynak = json.load(f)["sistemler"]

    df = adaylari_hazirla(sorgular, kaynak, urun, args.aday, args.tohum)
    parcalar = parcalara_bol(df, args.parca)

    cikti = KOK / args.cikti  # mutlak yol verilirse olduğu gibi kullanılır
    cikti.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(parcalar, 1):
        p.to_csv(cikti / f"parca_{i:02d}.csv", index=False, encoding="utf-8-sig")
    print(f"{sorgular['sorgu_id'].nunique()} sorgu, {len(df)} çift, {len(parcalar)} parça -> {cikti}")


if __name__ == "__main__":
    main()
