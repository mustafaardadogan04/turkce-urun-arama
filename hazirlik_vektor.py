"""Hibrit arama projesi: anlam (embedding) dizinlerini kurup diske yazar.

Kullanım: python hazirlik_vektor.py [e5 trendyol ytu ytu_ft]
(boşsa e5, ytu, trendyol ve — eğitilmişse — ytu_ft)
"""
import sys
import traceback

import pandas as pd

from arama.ayar import ayar_yukle, yol
from arama.vektor import VektorArama, yerel_yol_coz

SIRA = ["e5", "ytu", "trendyol"]


def klasor_mb(klasor):
    return sum(f.stat().st_size for f in klasor.rglob("*") if f.is_file()) / 1024 / 1024


def main():
    ayar = ayar_yukle("tr")
    modeller = ayar["vektor"]["modeller"]
    yerel_eksik = [k for k, m in modeller.items() if yerel_yol_coz(m) is not None and not yerel_yol_coz(m).is_dir()]
    if sys.argv[1:]:
        istenen = sys.argv[1:]
    else:
        # Yerel (ince ayarlı) model henüz eğitilmediyse varsayılan listeden çıkar
        istenen = [k for k in SIRA if k in modeller] + [k for k in modeller if k not in SIRA]
        istenen = [k for k in istenen if k not in yerel_eksik]
        for k in yerel_eksik:
            print(f"Not: [{k}] atlandı, yerel model yok ({yerel_yol_coz(modeller[k])}).")
    bilinmeyen = [k for k in istenen if k not in modeller]
    if bilinmeyen:
        print(f"HATA: Bilinmeyen model: {', '.join(bilinmeyen)} (seçenekler: {', '.join(modeller)})")
        sys.exit(1)

    eksik = [k for k in istenen if k in yerel_eksik]
    if eksik:
        print(f"HATA: Yerel model bulunamadı: {', '.join(eksik)}. Önce egitim/egit.py çalıştırın.")
        sys.exit(1)

    urun_yolu = yol(ayar, "urunler")
    if not urun_yolu.exists():
        print(f"HATA: Ürün dosyası bulunamadı: {urun_yolu}\n"
              "Önce hazirla_veri.py'yi çalıştırın.")
        sys.exit(1)

    import torch
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("GPU yok; CPU kullanılacak (çok yavaş olabilir).")

    urunler = pd.read_parquet(urun_yolu)
    klasor = yol(ayar, "dizin_klasoru")
    print(f"Ürün sayısı: {len(urunler)}")

    basarisiz = []
    for anahtar in istenen:
        print(f"\n=== Vektör dizini [{anahtar}] kuruluyor ===")
        vektor = VektorArama(ayar, anahtar)
        try:
            vektor.kur(urunler)
            cikti = klasor / f"vektor_{anahtar}"
            vektor.kaydet(cikti)
            print(f"Cihaz: {vektor.cihaz}")
            print(f"Kurulum süresi: {vektor.son_sure:.1f} sn")
            print(f"Boyut: {vektor.boyut} | Ürün sayısı: {len(vektor.urun_idleri)}")
            print(f"Klasör: {cikti} ({klasor_mb(cikti):.1f} MB)")
        except Exception as e:
            basarisiz.append(anahtar)
            print(f"HATA [{anahtar}]: {e}")
            traceback.print_exc()
        finally:
            vektor.bosalt()

    if basarisiz:
        print(f"\nBaşarısız modeller: {', '.join(basarisiz)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
