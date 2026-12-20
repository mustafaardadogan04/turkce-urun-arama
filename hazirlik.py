"""Hibrit arama projesi: arama dizinlerini kurup diske yazar."""
import argparse
import copy
import sys
import time

import pandas as pd

from arama.ayar import ayar_yukle, yol
from arama.bm25 import BM25Arama
from arama.yazim import sozluk_kaydet, sozluk_kur


HAZIRLAYICI = {"tr": "hazirla_veri.py", "en": "hazirla_wands.py"}


def main():
    ap = argparse.ArgumentParser(description="Yazım sözlüğü ve BM25 dizinlerini kurar.")
    ap.add_argument("--ayar", default="tr", help="ayarlar/<ad>.yaml (varsayılan tr)")
    args = ap.parse_args()
    ayar = ayar_yukle(args.ayar)
    urun_yolu = yol(ayar, "urunler")
    if not urun_yolu.exists():
        print(f"HATA: Ürün dosyası bulunamadı: {urun_yolu}\n"
              f"Önce {HAZIRLAYICI.get(args.ayar, 'veri hazırlama betiği')} çalıştırın.")
        sys.exit(1)

    urunler = pd.read_parquet(urun_yolu)
    klasor = yol(ayar, "dizin_klasoru")

    # Yazım düzeltme sözlüğü (bir kez kurulur)
    t0 = time.perf_counter()
    sozluk = sozluk_kur(urunler, ayar)
    sozluk_yolu = klasor / "sozluk.json"
    sozluk_kaydet(sozluk, sozluk_yolu)
    print("=== Yazım sözlüğü hazır ===")
    print(f"Kelime sayısı: {len(sozluk)} | Süre: {time.perf_counter() - t0:.1f} sn")
    print(f"Dosya: {sozluk_yolu}")

    # Her kök bulma seçeneği için ayrı BM25 dizini
    # (eski deneme_bm25.ipynb bm25.pkl kullanıyordu; artık bm25_yok.pkl)
    print(f"\nÜrün sayısı: {len(urunler)}")
    for yontem in ayar["kok_karsilastirma"]:
        ayar_y = copy.deepcopy(ayar)
        ayar_y["metin"]["kok_bulma"] = yontem
        if yontem == "zeyrek":
            print("\nNot: zeyrek ilk kullanımda her benzersiz kelimeyi çözümler; "
                  "birkaç dakika sürebilir.")
        t0 = time.perf_counter()
        bm25 = BM25Arama(ayar_y).kur(urunler)
        sure = time.perf_counter() - t0
        cikti = klasor / f"bm25_{yontem}.pkl"
        bm25.kaydet(cikti)
        mb = cikti.stat().st_size / 1024 / 1024
        print(f"=== BM25 [{yontem}] hazır ===")
        print(f"Kurulum süresi: {sure:.1f} sn")
        print(f"Kelime dağarcığı: {bm25.kelime_sayisi}")
        print(f"Dosya: {cikti} ({mb:.1f} MB)")

    # TODO: FAISS (anlamsal) dizini sonraki adımda buraya eklenecek


if __name__ == "__main__":
    main()
