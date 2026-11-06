"""Arama hattı: yazım düzeltme -> BM25 + anlam araması -> RRF."""
import copy
import time

import numpy as np
import pandas as pd

from arama.ayar import ayar_yukle, yol
from arama.birlestir import rrf
from arama.bm25 import BM25Arama
from arama.metin import GEREKSIZ_KELIMELER
from arama.sorgu_anlama import (
    RENK_KADEMELERI, SorguAnlayici, fiyat_cikar, gruplara_ayir, kademeye_gore_sirala, renk_uyumu,
)
from arama.varyant import varyantlari_grupla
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

        # Ürün tablosu filtreler ve yeniden sıralama için bir kez yüklenir
        self.urunler = pd.read_parquet(yol(ayar, "urunler")).set_index("urun_id")
        self.siralayici = None
        if ayar["yeniden_siralama"]["acik"]:
            self.siralayici = YenidenSiralayici(ayar, siralayici_modeli)

        # Sorgu anlama (fiyat/renk/cinsiyet filtreleri)
        self.sorgu_anlama = ayar.get("sorgu_anlama") or {}
        self.anlayici = SorguAnlayici(self.sorgu_anlama) if self.sorgu_anlama.get("acik") else None

    def isinma(self):
        """Vektör modelini, yeniden sıralayıcıyı ve zeyrek'i yükleyen sahte bir sorgu çalıştırır; sonraki süreler gerçekçi olur."""
        t0 = time.perf_counter()
        self.ara("deneme ayakkabılar")
        return _ms(t0)

    def ara(self, sorgu, yeniden_sirala=True, filtre=True, varyant_grupla=None, renk_kademesi=None):
        h = self.ayar["hibrit"]
        ys = self.ayar["yeniden_siralama"]
        sureler = {}
        t_toplam = time.perf_counter()

        t0 = time.perf_counter()
        # Fiyat ifadesi aramadan önce çıkarılır; renk ve cinsiyet kelimeleri sorguda kalır
        fmin = fmax = None
        arama_sorgusu = sorgu
        if filtre and self.anlayici is not None:
            temiz, fmin, fmax = fiyat_cikar(sorgu)
            if temiz.strip():  # yalnızca fiyat yazıldıysa özgün sorgu aranır
                arama_sorgusu = temiz
        if renk_kademesi is None:
            renk_kademesi = self.anlayici.renk_kademesi if self.anlayici is not None else "kapali"
        if renk_kademesi not in RENK_KADEMELERI:
            raise ValueError(
                f"Geçersiz renk_kademesi: {renk_kademesi!r}; geçerli değerler: {', '.join(RENK_KADEMELERI)}")
        d = self.duzeltici.duzelt(arama_sorgusu)
        duzeltilmis = d["duzeltilmis"]
        oneriler = []
        for z in d["duzeltmeler"]:
            if z["tur"] != "oneri":
                continue
            onerilen = " ".join(z["oneri"] if w == z["kelime"] else w for w in duzeltilmis.split())
            oneriler.append({**z, "sorgu": onerilen})
        # BM25 normalleştirilmiş metni, sinir ağı modelleri kullanıcının metnini (+ otomatik düzeltmeler) alır
        model_metni = model_sorgusu(arama_sorgusu, d["duzeltmeler"])
        filtreler = None
        if filtre and self.anlayici is not None:
            kesin, yumusak, cinsiyet, bulunanlar = self.anlayici.nitelik_bul(model_metni)
            if fmin is not None or fmax is not None:
                etiket = (f"{fmin:g}-{fmax:g} TL" if fmin is not None and fmax is not None
                          else f"≥ {fmin:g} TL" if fmin is not None else f"≤ {fmax:g} TL")
                bulunanlar = [{"tur": "fiyat", "metin": etiket}] + bulunanlar
            filtreler = self.anlayici.filtreler(fmin, fmax, kesin, yumusak, cinsiyet, bulunanlar, arama_sorgusu)
        sureler["yazim"] = _ms(t0)

        # Filtre varken geniş aday havuzu filtresiz çekilir; sonra süzülür ve normal aday sayısına kırpılır
        suz = filtreler is not None and filtreler["var"]
        havuz = self.sorgu_anlama.get("aday_havuzu") if suz else None
        tk = self.sorgu_anlama.get("tur_koruma") or {}
        tur_acik = suz and bool(tk.get("acik"))
        bm25_aday, vektor_aday = self.ayar["bm25"]["aday_sayisi"], self.ayar["vektor"]["aday_sayisi"]

        t0 = time.perf_counter()
        bm25_ham = self.bm25.ara(duzeltilmis, k=havuz)
        bm25 = bm25_ham
        sureler["bm25"] = _ms(t0)

        t0 = time.perf_counter()
        vektor_ham = self.vektor.ara(model_metni, k=havuz)
        vektor = vektor_ham
        sureler["vektor"] = _ms(t0)

        kategoriler = None
        tur_sorgusu = None
        yakin_listeler, gevsetildi = [], False
        if suz:
            # Tür koruması: filtresiz birleşik listenin baskın kategorileri (ek model çağrısı yok)
            t0 = time.perf_counter()
            if tur_acik:
                birlesik_ham = rrf({"bm25": bm25_ham, "vektor": vektor_ham}, k=h["rrf_k"])
                # Renk/cinsiyet çıkarılmış sorgu farklıysa tür için ayrı, hafif arama yapılır (yeniden sıralama yok)
                if tk.get("tur_sorgusu_kullan"):
                    aday = self.anlayici.tur_sorgusu(model_metni)
                    if aday and aday != model_metni:
                        tur_sorgusu = aday
                        n = int(tk.get("bakilan_havuz", 100))
                        birlesik_ham = rrf(
                            {"bm25": self.bm25.ara(self.duzeltici.duzelt(aday)["duzeltilmis"], k=n),
                             "vektor": self.vektor.ara(aday, k=n)},
                            k=h["rrf_k"],
                        )
                kategoriler = self.anlayici.tur_kategorileri(birlesik_ham, self.urunler)
            sureler["tur_koruma"] = _ms(t0)

            t0 = time.perf_counter()
            bm25 = self._suz(bm25_ham, filtreler, bm25_aday, kategoriler)
            sureler["bm25"] += _ms(t0)
            t0 = time.perf_counter()
            vektor = self._suz(vektor_ham, filtreler, vektor_aday, kategoriler)
            sureler["vektor"] += _ms(t0)

            # Tam filtre yetersizse renk/cinsiyet gevşetilir; fazladan gelenler "yakın" grup olur
            if tur_acik and (filtreler["renk"] or filtreler["cinsiyet"]):
                t0 = time.perf_counter()
                gevsetildi, yakin_listeler = gruplara_ayir(
                    [bm25, vektor],
                    lambda: [self._suz(bm25_ham, filtreler, bm25_aday, kategoriler, gevset=True),
                             self._suz(vektor_ham, filtreler, vektor_aday, kategoriler, gevset=True)],
                    int(tk.get("en_az_sonuc", 10)),
                )
                sureler["tur_koruma"] += _ms(t0)

        t0 = time.perf_counter()
        sonuc = rrf({"bm25": bm25, "vektor": vektor}, k=h["rrf_k"]).head(h["sonuc_sayisi"])
        sureler["rrf"] = _ms(t0)

        rrf_sonuc = sonuc
        siralanacak = yeniden_sirala and self.siralayici is not None
        if siralanacak and not rrf_sonuc.empty:
            t0 = time.perf_counter()
            sonuc = self._yeniden_sirala(model_metni, rrf_sonuc, ys["aday_sayisi"])
            sureler["yeniden_siralama"] = _ms(t0)

        yakin_sayisi = 0
        kademe_sayilari = None
        renk_istendi = suz and bool(filtreler["renk"])
        if suz:
            sonuc = sonuc.copy()
            sonuc["filtre_durumu"] = "uyan"
            if renk_istendi and not sonuc.empty:
                # Renk uyumu her zaman yazılır (şeffaflık, ileride LightGBM özelliği); sıralama yalnızca ayar açıksa değişir
                sonuc["renk_uyumu"] = self._renk_uyumu(sonuc, filtreler).to_numpy()
                sonuc = kademeye_gore_sirala(sonuc, sonuc["renk_uyumu"], renk_kademesi)
                kademe_sayilari = {k: int((sonuc["renk_uyumu"] == k).sum()) for k in ("kesin", "kismi", "bilinmiyor")}
            uyan_sayisi = len(sonuc)
            if yakin_listeler:
                yakin = rrf({"bm25": yakin_listeler[0], "vektor": yakin_listeler[1]}, k=h["rrf_k"]).head(h["sonuc_sayisi"])
                if siralanacak and not yakin.empty:
                    t0 = time.perf_counter()
                    yakin = self._yeniden_sirala(model_metni, yakin, ys["aday_sayisi"])
                    sureler["yeniden_siralama"] = round(sureler.get("yeniden_siralama", 0) + _ms(t0), 1)
                yakin = yakin.copy()
                yakin["filtre_durumu"] = "yakin"
                if renk_istendi:
                    yakin["renk_uyumu"] = self._renk_uyumu(yakin, filtreler).to_numpy()
                sonuc = pd.concat([sonuc, yakin], ignore_index=True).head(h["sonuc_sayisi"])
                sonuc["sira"] = np.arange(1, len(sonuc) + 1)
                yakin_sayisi = int((sonuc["filtre_durumu"] == "yakin").sum())
            if filtreler is not None:
                filtreler = {
                    **filtreler,
                    "tur_kategorileri": sorted(kategoriler) if kategoriler is not None else None,
                    "tur_sorgusu": tur_sorgusu,
                    "renk_kademesi": renk_kademesi, "renk_kademe_sayilari": kademe_sayilari,
                    "uyan_sayisi": uyan_sayisi, "yakin_sayisi": yakin_sayisi, "gevsetildi": gevsetildi,
                    "gevsetilen": ([a for a, v in (("renk", filtreler["renk"]), ("cinsiyet", filtreler["cinsiyet"])) if v]
                                   if gevsetildi else []),
                }

        # Varyant gruplama en son adımdır; ürün tablosunda varyant_grubu yoksa sessizce atlanır
        if varyant_grupla is None:
            varyant_grupla = bool(h.get("varyant_gruplama", False))
        sonuc_gruplanmamis = sonuc
        if varyant_grupla and "varyant_grubu" in self.urunler.columns and not sonuc.empty:
            t0 = time.perf_counter()
            sonuc = varyantlari_grupla(sonuc, self.urunler)
            sureler["varyant"] = _ms(t0)

        sureler["toplam"] = _ms(t_toplam)
        return {
            "orijinal": sorgu, "duzeltilmis": duzeltilmis, "model_metni": model_metni, "duzeltmeler": d["duzeltmeler"],
            "oneriler": oneriler, "bm25": bm25, "vektor": vektor, "rrf": rrf_sonuc, "sonuc": sonuc,
            "sonuc_gruplanmamis": sonuc_gruplanmamis, "sureler": sureler,
            "filtreler": filtreler,
        }

    def _suz(self, liste, filtreler, aday_sayisi, kategoriler=None, gevset=False):
        """Aday listesini filtreden (ve tür kategorilerinden) geçirir ve ilk aday_sayisi kaydı tutar."""
        return self.anlayici.filtre_uygula(liste, self.urunler, filtreler, kategoriler, gevset).head(aday_sayisi)

    def _renk_uyumu(self, liste, filtreler):
        """Listedeki ürünlerin istenen renkle uyumu (kesin | kismi | bilinmiyor)."""
        satirlar = self.urunler.reindex(liste["urun_id"].tolist())
        return renk_uyumu(satirlar, filtreler["renk"], self.anlayici.bilinen_renkler)

    def _yeniden_sirala(self, sorgu, rrf_sonuc, aday_sayisi):
        """RRF listesinin ilk aday_sayisi ürününü yeniden sıralar; kalanlar sırasıyla arkaya eklenir."""
        ust = self.siralayici.sirala(sorgu, rrf_sonuc.head(aday_sayisi), self.urunler)
        kalan = rrf_sonuc.iloc[aday_sayisi:].copy()
        kalan["onceki_sira"] = np.arange(aday_sayisi + 1, aday_sayisi + 1 + len(kalan))
        kalan["rerank_puani"] = np.nan
        sonuc = pd.concat([ust, kalan], ignore_index=True)
        sonuc["sira"] = np.arange(1, len(sonuc) + 1)
        return sonuc
