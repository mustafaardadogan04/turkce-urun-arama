"""Mevcut sistem sonuçlarından topluluk (ensemble) sistemleri üretir; eğitim ve model gerektirmez.

Kullanım (proje kökünden):
    python olcum/topluluk.py
Girdi: olcum/sistem_sonuclari.json
Çıktı: olcum/sistem_sonuclari_topluluk.json (degerlendir.py bunu otomatik ekler)

Topluluklar:
  top_ytu_bge_ort     rerank_ytu + rerank_bge: sorgu içinde min-max normalize puanların ortalaması
  top_ytu_bge_rrf     aynı iki sıralamanın RRF birleşimi
  top_3rerank_rrf     rerank_ytu + rerank_bge + rerank_ytu_trendyol (RRF)
  top_vektor3_rrf     bm25_zeyrek + vektor_trendyol + vektor_ytu (RRF)
  top_vektor4_rrf     bm25_zeyrek + vektor_trendyol + vektor_ytu + vektor_e5 (RRF)
"""
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
OLCUM = KOK / "olcum"
RRF_K = 60
UZUNLUK = 50


def sirali(liste):
    """[(urun_id, sira, puan)] listesini sıraya göre döndürür."""
    return sorted(liste, key=lambda x: x[1])


def rrf_birlestir(listeler):
    """Sıralı listelerin RRF birleşimi; listede olmayan ürün o kaynaktan katkı almaz."""
    puan = {}
    for liste in listeler:
        for sira, (urun, _, _) in enumerate(sirali(liste), start=1):
            puan[urun] = puan.get(urun, 0.0) + 1.0 / (RRF_K + sira)
    return _cikti(puan)


def ortalama_birlestir(listeler):
    """Her listenin puanları kendi içinde [0,1] aralığına çekilir ve ortalaması alınır.

    Yalnızca tüm listelerde bulunan ürünler değerlendirilir (aynı aday kümesi beklenir).
    """
    norm = []
    for liste in listeler:
        puanlar = [p for _, _, p in liste]
        alt, ust = min(puanlar), max(puanlar)
        aralik = (ust - alt) or 1.0
        norm.append({u: (p - alt) / aralik for u, _, p in liste})
    ortak = set.intersection(*(set(n) for n in norm))
    puan = {u: sum(n[u] for n in norm) / len(norm) for u in ortak}
    return _cikti(puan)


def _cikti(puan):
    sirali_urunler = sorted(puan.items(), key=lambda x: -x[1])[:UZUNLUK]
    return [[int(u), i, round(float(p), 6)] for i, (u, p) in enumerate(sirali_urunler, start=1)]


TOPLULUKLAR = {
    "top_ytu_bge_ort": (ortalama_birlestir, ["rerank_ytu", "rerank_bge"]),
    "top_ytu_bge_rrf": (rrf_birlestir, ["rerank_ytu", "rerank_bge"]),
    "top_3rerank_rrf": (rrf_birlestir, ["rerank_ytu", "rerank_bge", "rerank_ytu_trendyol"]),
    "top_vektor3_rrf": (rrf_birlestir, ["bm25_zeyrek", "vektor_trendyol", "vektor_ytu"]),
    "top_vektor4_rrf": (rrf_birlestir, ["bm25_zeyrek", "vektor_trendyol", "vektor_ytu", "vektor_e5"]),
    # dört kaynaklı RRF adayları üzerinde iki yeniden sıralayıcının birleşimi
    "top_rrf4_ytu_bge_rrf": (rrf_birlestir, ["rerank_ytu_rrf4", "rerank_bge_rrf4"]),
    "top_rrf4_ytu_bge_ort": (ortalama_birlestir, ["rerank_ytu_rrf4", "rerank_bge_rrf4"]),
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(OLCUM / "sistem_sonuclari.json", encoding="utf-8") as f:
        sistemler = json.load(f)["sistemler"]
    sonuc = {}
    for ad, (islev, kaynaklar) in TOPLULUKLAR.items():
        if not all(k in sistemler for k in kaynaklar):
            print(f"Atlandı: {ad} (kaynak sistem yok: {kaynaklar})")
            continue
        sonuc[ad] = {
            sid: islev([sistemler[k][sid] for k in kaynaklar])
            for sid in sistemler[kaynaklar[0]]
        }
        print(f"Üretildi: {ad} <- {' + '.join(kaynaklar)}")
    with open(OLCUM / "sistem_sonuclari_topluluk.json", "w", encoding="utf-8") as f:
        json.dump({"sistemler": sonuc}, f, ensure_ascii=False)
    print("Yazıldı: olcum/sistem_sonuclari_topluluk.json")


if __name__ == "__main__":
    main()
