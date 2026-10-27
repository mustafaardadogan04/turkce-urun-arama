"""Yeniden sıralama: cross-encoder ile (sorgu, ürün metni) çiftlerini puanlar."""
import os

import numpy as np
import pandas as pd

from arama.vektor import urun_metni

SIRA_SUTUNLARI = ["onceki_sira", "rerank_puani", "sira"]


class YenidenSiralayici:
    def __init__(self, ayar, model_anahtari=None):
        self.ayar_ys = ayar["yeniden_siralama"]
        self.alanlar = ayar["vektor"]["urun_alanlari"]
        self.model_anahtari = model_anahtari or self.ayar_ys["model"]
        self.model_ayari = self.ayar_ys["modeller"][self.model_anahtari]
        self._model = None
        self.cihaz = None

    @property
    def model(self):
        if self._model is None:
            self._model = self._model_yukle()
        return self._model

    def _model_yukle(self):
        # Sürümü sabitlenmiş, önbellekteki model; uzak kod yok (trust_remote_code kapalı)
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from sentence_transformers import CrossEncoder

        self.cihaz = "cuda" if torch.cuda.is_available() else "cpu"
        model_kwargs = {}
        if self.cihaz == "cuda" and self.ayar_ys["yarim_hassasiyet"]:
            model_kwargs["dtype"] = torch.float16  # sentence-transformers 6 / transformers 5 adı
        m = self.model_ayari
        return CrossEncoder(
            m["ad"], revision=m["surum"], device=self.cihaz, max_length=self.ayar_ys["en_uzun"],
            trust_remote_code=False, model_kwargs=model_kwargs,
        )

    def puanla(self, sorgu, metinler):
        """Her (sorgu, metin) çifti için [0, 1] aralığında alaka puanı döndürür.

        Modeller tek etiketli (num_labels=1) ham skor (logit) üretir; sigmoid burada
        açıkça uygulanır, böylece iki model de aynı ölçekte olur.
        """
        metinler = list(metinler)
        if not metinler:
            return np.zeros(0, dtype=np.float32)
        import torch

        puan = self.model.predict(
            [(sorgu, t) for t in metinler], batch_size=self.ayar_ys["toplu_boyut"],
            activation_fn=torch.nn.Sigmoid(), show_progress_bar=False, convert_to_numpy=True,
        )
        return np.asarray(puan, dtype=np.float32).reshape(-1)

    def sirala(self, sorgu, adaylar, urunler):
        """Adayları yeniden sıralar.

        adaylar: urun_id sütunlu tablo (sıra girdideki konumdur); urunler: urun_id indeksli ürün tablosu.
        Çıktı: adayların kopyası + onceki_sira, rerank_puani; rerank_puani azalan, sira 1..n.
        """
        cikti = adaylar.copy()
        if cikti.empty:
            cikti["onceki_sira"] = pd.Series(dtype="int64")
            cikti["rerank_puani"] = pd.Series(dtype="float64")
            cikti["sira"] = pd.Series(dtype="int64")
            return cikti
        cikti = cikti.reset_index(drop=True)
        cikti["onceki_sira"] = np.arange(1, len(cikti) + 1)
        metinler = [urun_metni(urunler.loc[u], self.alanlar) for u in cikti["urun_id"]]
        cikti["rerank_puani"] = np.round(self.puanla(sorgu, metinler), 4)
        cikti = cikti.sort_values(
            ["rerank_puani", "onceki_sira"], ascending=[False, True], kind="stable"
        ).reset_index(drop=True)
        cikti["sira"] = np.arange(1, len(cikti) + 1)
        return cikti

    def bosalt(self):
        """Modeli bellekten atar ve GPU önbelleğini boşaltır."""
        import gc

        self._model = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
