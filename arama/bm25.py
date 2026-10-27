"""BM25 ile sözcük tabanlı arama."""
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from arama.metin import parcala

SUTUNLAR = ["sira", "urun_id", "bm25_puani", "eslesen"]


def _bos(x):
    return x is None or (isinstance(x, float) and pd.isna(x))


class BM25Arama:
    def __init__(self, ayar):
        self.ayar_metin = ayar["metin"]
        self.ayar_bm25 = ayar["bm25"]
        self.urun_idleri = []
        self.belgeler = []
        self.model = None
        self.kelime_sayisi = 0
        self.ortalama_belge_uzunlugu = 0.0
        self.son_sorgu_kelimeleri = []

    def _belge_kelimeleri(self, satir):
        """Alan ağırlığı kadar tekrarlanmış kelimeleri birleştirir."""
        kelimeler = []
        for alan, agirlik in self.ayar_bm25["alan_agirliklari"].items():
            deger = satir[alan]
            parca = parcala("" if _bos(deger) else str(deger), self.ayar_metin)
            kelimeler.extend(parca * agirlik)
        return kelimeler

    def kur(self, urunler):
        """Ürün tablosundan BM25 modelini kurar."""
        alanlar = list(self.ayar_bm25["alan_agirliklari"])
        self.urun_idleri = urunler["urun_id"].tolist()
        self.belgeler = [
            self._belge_kelimeleri(dict(zip(alanlar, degerler)))
            for degerler in zip(*(urunler[a] for a in alanlar))
        ]
        self.model = BM25Okapi(self.belgeler, k1=self.ayar_bm25["k1"], b=self.ayar_bm25["b"])
        self.kelime_sayisi = len(self.model.idf)
        self.ortalama_belge_uzunlugu = float(self.model.avgdl)
        return self

    def ara(self, sorgu, k=None):
        """Sorguya en yakın k ürünü BM25 puanıyla döndürür."""
        k = k or self.ayar_bm25["aday_sayisi"]
        kelimeler = parcala(sorgu, self.ayar_metin)
        self.son_sorgu_kelimeleri = kelimeler
        if not kelimeler:
            return pd.DataFrame(columns=SUTUNLAR)
        puanlar = np.asarray(self.model.get_scores(kelimeler))
        k = min(k, len(puanlar))
        if k < len(puanlar):
            idx = np.argpartition(-puanlar, k - 1)[:k]
        else:
            idx = np.arange(len(puanlar))
        idx = idx[np.argsort(-puanlar[idx], kind="stable")]
        idx = idx[puanlar[idx] > 0]
        sorgu_kume = set(kelimeler)
        eslesen = [", ".join(sorted(sorgu_kume & set(self.belgeler[i]))) for i in idx]
        return pd.DataFrame({
            "sira": range(1, len(idx) + 1),
            "urun_id": [self.urun_idleri[i] for i in idx],
            "bm25_puani": puanlar[idx].round(4),
            "eslesen": eslesen,
        })

    def kaydet(self, yol):
        yol = Path(yol)
        yol.parent.mkdir(parents=True, exist_ok=True)
        with open(yol, "wb") as f:
            pickle.dump({
                "surum": 1,
                "ayar_metin": self.ayar_metin,
                "ayar_bm25": self.ayar_bm25,
                "urun_idleri": self.urun_idleri,
                "belgeler": self.belgeler,
                "model": self.model,
            }, f)

    @classmethod
    def yukle(cls, yol, ayar=None):
        # pickle yalnızca bu projenin kendi ürettiği dosyalar için kullanılmalı
        with open(yol, "rb") as f:
            veri = pickle.load(f)
        if ayar is not None and (ayar["metin"] != veri["ayar_metin"] or ayar["bm25"] != veri["ayar_bm25"]):
            warnings.warn(
                "Dizin farklı ayarlarla kurulmuş; hazirlik.py'yi yeniden çalıştırın.",
                stacklevel=2,
            )
        nesne = cls({"metin": veri["ayar_metin"], "bm25": veri["ayar_bm25"]})
        nesne.urun_idleri = veri["urun_idleri"]
        nesne.belgeler = veri["belgeler"]
        nesne.model = veri["model"]
        nesne.kelime_sayisi = len(nesne.model.idf)
        nesne.ortalama_belge_uzunlugu = float(nesne.model.avgdl)
        return nesne
