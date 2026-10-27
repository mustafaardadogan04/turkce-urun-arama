"""Arama hattı: yazım düzeltme -> BM25 + anlam araması -> RRF."""
import copy
import time

import numpy as np
import pandas as pd

from arama.ayar import ayar_yukle, yol
from arama.birlestir import rrf
from arama.bm25 import BM25Arama
from arama.metin import GEREKSIZ_KELIMELER
from arama.vektor import VektorArama
from arama.yazim import YazimDuzeltici, model_sorgusu, sozluk_yukle
from arama.yeniden_sirala import YenidenSiralayici


def _ms(t0):
    return round((time.perf_counter() - t0) * 1000, 1)


class AramaHatti:
    def __init__(self, ayar=None, vektor_modeli=None, siralayici_modeli=None):
        ayar = ayar or ayar_yukle("tr")
        self.ayar = ayar
        klasor = yol(ayar, "dizin_klasoru")
        kok = ayar["metin"]["kok_bulma"]
        self.vektor_modeli = vektor_modeli or ayar["hibrit"]["vektor_modeli"]

        bm25_dosya = klasor / f"bm25_{kok}.pkl"
        sozluk_dosya = klasor / "sozluk.json"
        vektor_klasor = klasor / f"vektor_{self.vektor_modeli}"
        if not bm25_dosya.exists():
            raise FileNotFoundError(f"BM25 dizini yok: {bm25_dosya.name}. Önce `python hazirlik.py` çalıştırın.")
        if not sozluk_dosya.exists():
            raise FileNotFoundError(f"Sözlük yok: {sozluk_dosya.name}. Önce `python hazirlik.py` çalıştırın.")
        if not (vektor_klasor / "faiss.index").exists():
            raise FileNotFoundError(
                f"Vektör dizini yok: {vektor_klasor.name}. "
                f"Önce `python hazirlik_vektor.py {self.vektor_modeli}` çalıştırın."
            )

        # BM25 dizini bu kök bulma yöntemiyle kurulduğu için ayar kopyası ona göre ayarlanır
        ayar_bm25 = copy.deepcopy(ayar)
        ayar_bm25["metin"]["kok_bulma"] = kok
        self.bm25 = BM25Arama.yukle(bm25_dosya, ayar_bm25)
        self.duzeltici = YazimDuzeltici(
            sozluk_yukle(sozluk_dosya), ayar["yazim"], GEREKSIZ_KELIMELER, kok_yontemi=kok
        )
        self.vektor = VektorArama.yukle(vektor_klasor, ayar, self.vektor_modeli)

        # Yeniden sıralama: ürün metinleri için ürün tablosu bir kez yüklenir
        self.siralayici = None
        self.urunler = None
        if ayar["yeniden_siralama"]["acik"]:
            self.siralayici = YenidenSiralayici(ayar, siralayici_modeli)
            self.urunler = pd.read_parquet(yol(ayar, "urunler")).set_index("urun_id")

    def isinma(self):
        """Vektör modelini, yeniden sıralayıcıyı ve zeyrek'i yükleyen sahte bir sorgu çalıştırır; sonraki süreler gerçekçi olur."""
        t0 = time.perf_counter()
        self.ara("deneme ayakkabılar")
        return _ms(t0)

    def ara(self, sorgu, yeniden_sirala=True):
        h = self.ayar["hibrit"]
        ys = self.ayar["yeniden_siralama"]
        sureler = {}
        t_toplam = time.perf_counter()

        t0 = time.perf_counter()
        d = self.duzeltici.duzelt(sorgu)
        duzeltilmis = d["duzeltilmis"]
        oneriler = []
        for z in d["duzeltmeler"]:
            if z["tur"] != "oneri":
                continue
            onerilen = " ".join(z["oneri"] if w == z["kelime"] else w for w in duzeltilmis.split())
            oneriler.append({**z, "sorgu": onerilen})
        # BM25 normalleştirilmiş metni, sinir ağı modelleri kullanıcının metnini (+ otomatik düzeltmeler) alır
        model_metni = model_sorgusu(sorgu, d["duzeltmeler"])
        sureler["yazim"] = _ms(t0)

        t0 = time.perf_counter()
        bm25 = self.bm25.ara(duzeltilmis)
        sureler["bm25"] = _ms(t0)

        t0 = time.perf_counter()
        vektor = self.vektor.ara(model_metni)
        sureler["vektor"] = _ms(t0)

        t0 = time.perf_counter()
        sonuc = rrf({"bm25": bm25, "vektor": vektor}, k=h["rrf_k"]).head(h["sonuc_sayisi"])
        sureler["rrf"] = _ms(t0)

        rrf_sonuc = sonuc
        if yeniden_sirala and self.siralayici is not None and not rrf_sonuc.empty:
            t0 = time.perf_counter()
            sonuc = self._yeniden_sirala(model_metni, rrf_sonuc, ys["aday_sayisi"])
            sureler["yeniden_siralama"] = _ms(t0)

        sureler["toplam"] = _ms(t_toplam)
        return {
            "orijinal": sorgu, "duzeltilmis": duzeltilmis, "model_metni": model_metni, "duzeltmeler": d["duzeltmeler"],
            "oneriler": oneriler, "bm25": bm25, "vektor": vektor, "rrf": rrf_sonuc, "sonuc": sonuc, "sureler": sureler,
        }

    def _yeniden_sirala(self, sorgu, rrf_sonuc, aday_sayisi):
        """RRF listesinin ilk aday_sayisi ürününü yeniden sıralar; kalanlar sırasıyla arkaya eklenir."""
        ust = self.siralayici.sirala(sorgu, rrf_sonuc.head(aday_sayisi), self.urunler)
        kalan = rrf_sonuc.iloc[aday_sayisi:].copy()
        kalan["onceki_sira"] = np.arange(aday_sayisi + 1, aday_sayisi + 1 + len(kalan))
        kalan["rerank_puani"] = np.nan
        sonuc = pd.concat([ust, kalan], ignore_index=True)
        sonuc["sira"] = np.arange(1, len(sonuc) + 1)
        return sonuc
