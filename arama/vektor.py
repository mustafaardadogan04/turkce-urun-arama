"""Anlam (embedding) araması: sentence-transformers + FAISS."""
import hashlib
import json
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from arama.ayar import PROJE_KOKU

SUTUNLAR = ["sira", "urun_id", "vektor_puani"]


def _bos(x):
    return x is None or (isinstance(x, float) and pd.isna(x))


def urun_metni(satir, alanlar):
    """Ürün alanlarından boş olmayanları ' | ' ile birleştirir (vektör dizini ve yeniden sıralama ortak kullanır)."""
    parcalar = []
    for alan in alanlar:
        deger = satir[alan]
        if not _bos(deger) and isinstance(deger, str) and deger.strip():
            parcalar.append(deger.strip())
    return " | ".join(parcalar)


def _sha256(yol):
    ozet = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            ozet.update(parca)
    return ozet.hexdigest()


def uzak_kod_dogrula(model_ayari):
    """Önbellekteki uzak kod dosyalarının SHA256 özetini ayardaki ile karşılaştırır.

    Dosya yoksa ya da özet uyuşmuyorsa RuntimeError fırlatır (model yüklenmez).
    """
    from huggingface_hub import try_to_load_from_cache

    kaynak = model_ayari["uzak_kod_kaynagi"]
    surum = model_ayari["uzak_kod_surumu"]
    ozetler = model_ayari.get("uzak_kod_ozetleri") or {}
    if not ozetler:
        raise RuntimeError(f"{kaynak} için ayarda uzak kod özeti tanımlı değil; model yüklenmedi.")
    for dosya, beklenen in ozetler.items():
        yol = try_to_load_from_cache(kaynak, dosya, revision=surum)
        if not isinstance(yol, (str, os.PathLike)):
            raise RuntimeError(
                f"Uzak kod dosyası önbellekte yok: {kaynak}/{dosya} @ {surum[:8]}. "
                "Model yüklenmedi."
            )
        gercek = _sha256(yol)
        if gercek != beklenen:
            raise RuntimeError(
                f"Uzak kod özeti uyuşmuyor: {kaynak}/{dosya}\n"
                f"  beklenen: {beklenen}\n  bulunan : {gercek}\n"
                "Model güvenlik nedeniyle yüklenmedi."
            )


def _uzak_kod_uyumu_onar(model):
    """Uzak kodlu modelin kalıcı olmayan tamponlarını yeniden üretir.

    transformers 5, bu tür tamponları (position_ids, RoPE inv_freq/cos/sin) başlatılmamış
    bellekle bırakıyor; sonuç çöp indeks ve bozuk gömmeler. Değerler modelin kendi
    formülüyle yeniden hesaplanır. Ayrıca transformers 5'te kaldırılan
    get_extended_attention_mask yöntemi (uzak kod çağırıyor) eksikse eklenir.
    """
    import types

    import torch

    if not hasattr(model, "get_extended_attention_mask"):
        def get_extended_attention_mask(self, attention_mask, input_shape, device=None, dtype=None):
            dtype = dtype or self.dtype
            genis = attention_mask[:, None, :, :] if attention_mask.dim() == 3 else attention_mask[:, None, None, :]
            return (1.0 - genis.to(dtype=dtype)) * torch.finfo(dtype).min

        model.get_extended_attention_mask = types.MethodType(get_extended_attention_mask, model)

    for modul in model.modules():
        tamponlar = dict(modul.named_buffers(recurse=False))
        if "position_ids" in tamponlar:
            eski = tamponlar["position_ids"]
            modul.register_buffer(
                "position_ids", torch.arange(eski.numel(), device=eski.device), persistent=False
            )
        if "inv_freq" in tamponlar and hasattr(modul, "_set_cos_sin_cache"):
            eski = tamponlar["inv_freq"]
            inv_freq = 1.0 / (modul.base ** (torch.arange(0, modul.dim, 2).float().to(eski.device) / modul.dim))
            modul.register_buffer("inv_freq", inv_freq, persistent=False)
            modul._set_cos_sin_cache(modul.max_seq_len_cached, eski.device, torch.float32)
            if inv_freq.dtype != eski.dtype:
                modul.inv_freq = modul.inv_freq.to(eski.dtype)


class _SabitSurumKwargs(dict):
    """sentence-transformers, modül sınıfını çözerken model_kwargs'tan 'code_revision'
    anahtarını siler; model yüklenirken sürüm kaybolur ve transformers 'main'e düşer
    (çevrimdışı çözülemez). Bu sınıf anahtarın silinmesini engeller."""

    def pop(self, anahtar, *varsayilan):
        if anahtar == "code_revision":
            return self.get(anahtar, *varsayilan)
        return super().pop(anahtar, *varsayilan)


def yerel_yol_coz(model_ayari):
    """Ayarda `yerel_yol` varsa proje köküne göre mutlak yolu döndürür, yoksa None."""
    yerel = model_ayari.get("yerel_yol")
    if not yerel:
        return None
    yerel = Path(yerel)
    return yerel if yerel.is_absolute() else PROJE_KOKU / yerel


def _yerel_iz(model_ayari):
    """Yerel (ince ayarlı) modelin eğitim tarihi; model yeniden eğitildiyse dizin bayatlar."""
    yerel = yerel_yol_coz(model_ayari)
    if yerel is None:
        return None
    try:
        with open(yerel / "egitim_meta.json", encoding="utf-8") as f:
            return json.load(f).get("tarih")
    except (OSError, ValueError):
        return None


def model_yukle(model_ayari, ayar_vektor, yarim_hassasiyet=None):
    """SentenceTransformer'ı çevrimdışı ve sabit sürümle (ya da yerel yoldan) yükler.

    yarim_hassasiyet: None ise ayardaki değer; eğitim için False verilir (fp32 ağırlık).
    (model, cihaz) döndürür.
    """
    # Modeller önceden indirilip sürümü sabitlendi; çevrimdışı mod,
    # doğrulanmamış kodun/ağırlığın ağdan çekilmesini engeller.
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import transformers
    from sentence_transformers import SentenceTransformer

    m = model_ayari
    yerel = yerel_yol_coz(m)
    uzak_kod = bool(m.get("uzak_kod", False)) and yerel is None
    if uzak_kod:
        uzak_kod_dogrula(m)

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    yarim = ayar_vektor["yarim_hassasiyet"] if yarim_hassasiyet is None else yarim_hassasiyet
    model_kwargs, config_kwargs, processor_kwargs = {}, {}, {}
    if cihaz == "cuda" and yarim:
        # transformers 5'te torch_dtype yerine dtype kullanılır
        dtype_adi = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        model_kwargs[dtype_adi] = torch.float16
    if uzak_kod:
        # Uzak kod kaynağı (Alibaba-NLP/new-impl) sabit sürümden çözülür
        model_kwargs = _SabitSurumKwargs(model_kwargs)
        model_kwargs["code_revision"] = m["uzak_kod_surumu"]
        config_kwargs["code_revision"] = m["uzak_kod_surumu"]
        processor_kwargs["code_revision"] = m["uzak_kod_surumu"]  # tokenizer/işlemci de config'i yeniden çözer

    if yerel is not None:
        # Yerel ince ayarlı model: revizyon ve uzak kod yok
        if not yerel.is_dir():
            raise RuntimeError(f"Yerel model bulunamadı: {yerel}. Önce egitim/egit.py çalıştırılmalı.")
        model = SentenceTransformer(
            str(yerel), trust_remote_code=False, device=cihaz, model_kwargs=model_kwargs,
        )
    else:
        model = SentenceTransformer(
            m["ad"], revision=m["surum"], trust_remote_code=uzak_kod, device=cihaz,
            model_kwargs=model_kwargs, config_kwargs=config_kwargs,
            processor_kwargs=processor_kwargs,
        )
    if uzak_kod:
        _uzak_kod_uyumu_onar(model[0].auto_model)
    model.max_seq_length = min(ayar_vektor["en_uzun"], model.max_seq_length or 10**9)
    return model, cihaz


class VektorArama:
    def __init__(self, ayar, model_anahtari):
        self.ayar_vektor = ayar["vektor"]
        self.model_anahtari = model_anahtari
        self.model_ayari = self.ayar_vektor["modeller"][model_anahtari]
        self._model = None
        self.index = None
        self.urun_idleri = []
        self.boyut = 0
        self.cihaz = None
        self.son_sure = 0.0

    @property
    def model(self):
        if self._model is None:
            self._model, self.cihaz = model_yukle(self.model_ayari, self.ayar_vektor)
        return self._model

    def urun_metni(self, satir):
        """Ürün alanlarından boş olmayanları ' | ' ile birleştirir."""
        return urun_metni(satir, self.ayar_vektor["urun_alanlari"])

    def _kodla(self, metinler, onek=None, prompt_adi=None, ilerleme=False):
        if onek:
            metinler = [onek + t for t in metinler]
        kwargs = {"prompt_name": prompt_adi} if prompt_adi else {}
        vek = self.model.encode(
            metinler, batch_size=self.ayar_vektor["toplu_boyut"], normalize_embeddings=True,
            show_progress_bar=ilerleme, convert_to_numpy=True, **kwargs,
        )
        return np.ascontiguousarray(vek, dtype=np.float32)

    def kur(self, urunler):
        """Ürün tablosunu kodlayıp FAISS (iç çarpım) dizinini kurar."""
        import faiss

        t0 = time.perf_counter()
        metinler = [self.urun_metni(s) for _, s in urunler.iterrows()]
        vek = self._kodla(metinler, onek=self.model_ayari.get("belge_oneki"), ilerleme=True)
        self.boyut = vek.shape[1]
        self.index = faiss.IndexFlatIP(self.boyut)
        self.index.add(vek)
        self.urun_idleri = urunler["urun_id"].tolist()
        self.son_sure = time.perf_counter() - t0
        return self

    def sorgu_vektoru(self, sorgu):
        """Normalize edilmiş (1, boyut) float32 sorgu vektörü."""
        return self._kodla(
            [sorgu], onek=self.model_ayari.get("sorgu_oneki"),
            prompt_adi=self.model_ayari.get("sorgu_prompt_adi"),
        )

    def ara(self, sorgu, k=None):
        """Sorguya en yakın k ürünü kosinüs benzerliğiyle döndürür."""
        if not sorgu or not str(sorgu).strip():
            return pd.DataFrame(columns=SUTUNLAR)
        k = min(k or self.ayar_vektor["aday_sayisi"], len(self.urun_idleri))
        puanlar, idx = self.index.search(self.sorgu_vektoru(str(sorgu).strip()), k)
        puanlar, idx = puanlar[0], idx[0]
        gecerli = idx >= 0
        puanlar, idx = puanlar[gecerli], idx[gecerli]
        return pd.DataFrame({
            "sira": range(1, len(idx) + 1),
            "urun_id": [self.urun_idleri[i] for i in idx],
            "vektor_puani": np.round(puanlar, 4),
        })

    def kaydet(self, klasor):
        import faiss

        klasor = Path(klasor)
        klasor.mkdir(parents=True, exist_ok=True)
        # faiss Windows'ta ASCII olmayan yollarda hata verebilir; proje yolu ASCII
        faiss.write_index(self.index, str(klasor / "faiss.index"))
        np.save(klasor / "urun_idleri.npy", np.asarray(self.urun_idleri))
        meta = {
            "model_anahtari": self.model_anahtari,
            "ad": self.model_ayari.get("ad") or self.model_ayari.get("yerel_yol"),
            "surum": self.model_ayari.get("surum"),
            "yerel_iz": _yerel_iz(self.model_ayari),
            "alanlar": self.ayar_vektor["urun_alanlari"],
            "boyut": self.boyut,
            "urun_sayisi": len(self.urun_idleri),
            "olusturma": datetime.now().isoformat(timespec="seconds"),
        }
        with open(klasor / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    @classmethod
    def yukle(cls, klasor, ayar, model_anahtari):
        """Kayıtlı dizini yükler; model ilk sorguda tembelce yüklenir."""
        import faiss

        klasor = Path(klasor)
        nesne = cls(ayar, model_anahtari)
        nesne.index = faiss.read_index(str(klasor / "faiss.index"))
        nesne.urun_idleri = np.load(klasor / "urun_idleri.npy", allow_pickle=False).tolist()
        with open(klasor / "meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        nesne.boyut = meta["boyut"]
        m = nesne.model_ayari
        if (meta["ad"] != (m.get("ad") or m.get("yerel_yol")) or meta.get("surum") != m.get("surum")
                or meta.get("yerel_iz") != _yerel_iz(m)
                or meta["alanlar"] != nesne.ayar_vektor["urun_alanlari"]):
            warnings.warn(
                f"Vektör dizini [{model_anahtari}] farklı ayarlarla kurulmuş; "
                "hazirlik_vektor.py'yi yeniden çalıştırın.",
                stacklevel=2,
            )
        return nesne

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
