"""Arama hattı: yazım düzeltme -> BM25 + anlam araması -> RRF."""
import copy
import time

import numpy as np
import pandas as pd

from arama.ayar import ayar_yukle, yol
from arama.birlestir import puan_ortalamasi, rrf
from arama.bm25 import BM25Arama
from arama.ltr import LtrModeli, hat_ozellik_tablosu, ltr_ile_sirala, ltr_profil_dogrula
from arama.metin import GEREKSIZ_KELIMELER
from arama.sorgu_anlama import (
    RENK_KADEMELERI, SorguAnlayici, aile_haritasi, fiyat_cikar, gruplara_ayir, kademeye_gore_sirala, renk_uyumu,
)
from arama.varyant import varyantlari_grupla
from arama.vektor import VektorArama, urun_metni
from arama.yazim import YazimDuzeltici, model_sorgusu, sozluk_yukle
from arama.yeniden_sirala import YenidenSiralayici


def _ms(t0):
    return round((time.perf_counter() - t0) * 1000, 1)


class AramaHatti:
    def __init__(self, ayar=None, vektor_modeli=None, siralayici_modeli=None, profil=None):
        """profil: ayardaki `profiller` anahtarı (hafif | orta | orta_ltr | tam); verilmezse ayardaki `profil`.

        orta_ltr: orta profil + öğrenen sıralama (LTR-A); model dosyası yoksa `python olcum/ltr_egit.py` gerekir.

        vektor_modeli / siralayici_modeli verilirse profilin ilgili listesini tek modelle değiştirir.
        """
        ayar = ayar or ayar_yukle("tr")
        self.ayar = ayar
        klasor = yol(ayar, "dizin_klasoru")
        kok = ayar["metin"]["kok_bulma"]
        profiller = ayar.get("profiller") or {}
        self.profil = profil or ayar.get("profil") if profiller else None
        if self.profil is not None and self.profil not in profiller:
            raise ValueError(f"Bilinmeyen profil: {self.profil!r}; geçerli: {', '.join(profiller)}")
        p = profiller.get(self.profil, {})
        self.vektor_modelleri = ([vektor_modeli] if vektor_modeli
                                 else list(p.get("vektor_modelleri") or [ayar["hibrit"]["vektor_modeli"]]))
        self.siralayici_modelleri = ([siralayici_modeli] if siralayici_modeli
                                     else list(p.get("siralayicilar") or [ayar["yeniden_siralama"]["model"]]))
        self.siralayici_birlestirme = p.get("siralayici_birlestirme", "ortalama")
        if self.siralayici_birlestirme != "ortalama":
            raise ValueError(f"Bilinmeyen siralayici_birlestirme: {self.siralayici_birlestirme!r}")
        self.vektor_modeli = self.vektor_modelleri[0]  # geriye uyumluluk: ilk model
        self.ltr_adi = p.get("ltr")
        if self.ltr_adi:
            ltr_profil_dogrula(self.profil, self.vektor_modelleri, self.siralayici_modelleri, kok)
            ltr_dosya = yol(ayar, f"{self.ltr_adi}_model")
            if not ltr_dosya.exists():
                raise FileNotFoundError(
                    f"Öğrenen sıralama modeli yok: {ltr_dosya.name}. Önce `python olcum/ltr_egit.py` çalıştırın ya da `AramaHatti(profil=\"orta\")` kullanın.")

        bm25_dosya = klasor / f"bm25_{kok}.pkl"
        sozluk_dosya = klasor / "sozluk.json"
        if not bm25_dosya.exists():
            raise FileNotFoundError(f"BM25 dizini yok: {bm25_dosya.name}. Önce `python hazirlik.py` çalıştırın.")
        if not sozluk_dosya.exists():
            raise FileNotFoundError(f"Sözlük yok: {sozluk_dosya.name}. Önce `python hazirlik.py` çalıştırın.")
        for m in self.vektor_modelleri:
            if not (klasor / f"vektor_{m}" / "faiss.index").exists():
                raise FileNotFoundError(
                    f"Vektör dizini yok: vektor_{m}. Önce `python hazirlik_vektor.py {m}` çalıştırın.")

        # BM25 dizini bu kök bulma yöntemiyle kurulduğu için ayar kopyası ona göre ayarlanır
        ayar_bm25 = copy.deepcopy(ayar)
        ayar_bm25["metin"]["kok_bulma"] = kok
        self.bm25 = BM25Arama.yukle(bm25_dosya, ayar_bm25)
        self.duzeltici = YazimDuzeltici(
            sozluk_yukle(sozluk_dosya), ayar["yazim"], GEREKSIZ_KELIMELER, kok_yontemi=kok
        )
        self.vektorler = {m: VektorArama.yukle(klasor / f"vektor_{m}", ayar, m) for m in self.vektor_modelleri}
        self.vektor = self.vektorler[self.vektor_modeli]
        # Tek vektör modelinde liste adı "vektor" (eski sütun adları); çoklu modelde "vektor_<model>"
        tek = len(self.vektorler) == 1
        self.vektor_adlari = {m: "vektor" if tek else f"vektor_{m}" for m in self.vektorler}

        # Ürün tablosu filtreler ve yeniden sıralama için bir kez yüklenir
        self.urunler = pd.read_parquet(yol(ayar, "urunler")).set_index("urun_id")
        self.siralayicilar = {}
        if ayar["yeniden_siralama"]["acik"]:
            self.siralayicilar = {m: YenidenSiralayici(ayar, m) for m in self.siralayici_modelleri}
        self.siralayici = next(iter(self.siralayicilar.values()), None)  # geriye uyumluluk: ilk sıralayıcı

        # Sorgu anlama (fiyat/renk/cinsiyet filtreleri)
        self.sorgu_anlama = ayar.get("sorgu_anlama") or {}
        self.anlayici = SorguAnlayici(self.sorgu_anlama) if self.sorgu_anlama.get("acik") else None

        # Öğrenen sıralama: özellikler ölçümdekiyle aynı kurulur (sorgu_anlama.acik kapalı olsa da kendi anlayıcısı)
        self.ltr = None
        if self.ltr_adi:
            self.ltr = LtrModeli.yukle(ltr_dosya)
            self.ltr_anlayici = SorguAnlayici(self.sorgu_anlama)
            self.ltr_aileler = aile_haritasi(self.sorgu_anlama["tur_koruma"]["kategori_aileleri"])
            self.ltr_urunler = self.urunler[~self.urunler.index.duplicated()]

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
        vektor_ham = {ad: self.vektorler[m].ara(model_metni, k=havuz) for m, ad in self.vektor_adlari.items()}
        vektor = vektor_ham
        sureler["vektor"] = _ms(t0)

        kategoriler = None
        tur_sorgusu = None
        yakin_listeler, gevsetildi = [], False
        if suz:
            # Tür koruması: filtresiz birleşik listenin baskın kategorileri (ek model çağrısı yok)
            t0 = time.perf_counter()
            if tur_acik:
                birlesik_ham = rrf({"bm25": bm25_ham, **vektor_ham}, k=h["rrf_k"])
                # Renk/cinsiyet çıkarılmış sorgu farklıysa tür için ayrı, hafif arama yapılır (yeniden sıralama yok)
                if tk.get("tur_sorgusu_kullan"):
                    aday = self.anlayici.tur_sorgusu(model_metni)
                    if aday and aday != model_metni:
                        tur_sorgusu = aday
                        n = int(tk.get("bakilan_havuz", 100))
                        birlesik_ham = rrf(
                            {"bm25": self.bm25.ara(self.duzeltici.duzelt(aday)["duzeltilmis"], k=n),
                             **{ad: self.vektorler[m].ara(aday, k=n) for m, ad in self.vektor_adlari.items()}},
                            k=h["rrf_k"],
                        )
                kategoriler = self.anlayici.tur_kategorileri(birlesik_ham, self.urunler)
            sureler["tur_koruma"] = _ms(t0)

            t0 = time.perf_counter()
            bm25 = self._suz(bm25_ham, filtreler, bm25_aday, kategoriler)
            sureler["bm25"] += _ms(t0)
            t0 = time.perf_counter()
            vektor = {ad: self._suz(df, filtreler, vektor_aday, kategoriler) for ad, df in vektor_ham.items()}
            sureler["vektor"] += _ms(t0)

            # Tam filtre yetersizse renk/cinsiyet gevşetilir; fazladan gelenler "yakın" grup olur
            if tur_acik and (filtreler["renk"] or filtreler["cinsiyet"]):
                t0 = time.perf_counter()
                gevsetildi, yakin_listeler = gruplara_ayir(
                    [bm25, *vektor.values()],
                    lambda: [self._suz(bm25_ham, filtreler, bm25_aday, kategoriler, gevset=True),
                             *[self._suz(df, filtreler, vektor_aday, kategoriler, gevset=True)
                               for df in vektor_ham.values()]],
                    int(tk.get("en_az_sonuc", 10)),
                )
                sureler["tur_koruma"] += _ms(t0)

        t0 = time.perf_counter()
        sonuc = rrf({"bm25": bm25, **vektor}, k=h["rrf_k"]).head(h["sonuc_sayisi"])
        sureler["rrf"] = _ms(t0)

        rrf_sonuc = sonuc
        siralanacak = yeniden_sirala and bool(self.siralayicilar)
        if siralanacak and not rrf_sonuc.empty:
            t0 = time.perf_counter()
            sonuc, ltr_ms = self._yeniden_sirala(model_metni, rrf_sonuc, ys["aday_sayisi"], bm25, vektor, arama_sorgusu)
            sureler["yeniden_siralama"] = round(_ms(t0) - ltr_ms, 1)
            if self.ltr is not None:
                sureler["ltr"] = ltr_ms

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
                yakin = rrf({"bm25": yakin_listeler[0], **dict(zip(vektor, yakin_listeler[1:]))},
                            k=h["rrf_k"]).head(h["sonuc_sayisi"])
                if siralanacak and not yakin.empty:
                    t0 = time.perf_counter()
                    yakin, ltr_ms = self._yeniden_sirala(
                        model_metni, yakin, ys["aday_sayisi"], yakin_listeler[0],
                        dict(zip(vektor, yakin_listeler[1:])), arama_sorgusu)
                    sureler["yeniden_siralama"] = round(sureler.get("yeniden_siralama", 0) + _ms(t0) - ltr_ms, 1)
                    if self.ltr is not None:
                        sureler["ltr"] = round(sureler.get("ltr", 0) + ltr_ms, 1)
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
            "oneriler": oneriler, "bm25": bm25, "vektor": next(iter(vektor.values())), "vektorler": vektor,
            "rrf": rrf_sonuc, "sonuc": sonuc,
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

    def _coklu_sirala(self, sorgu, adaylar):
        """Her sıralayıcı adayları ayrı puanlar; puanlar min-max normalize edilip ortalanır.

        rerank_puani_<model> sütunları model puanlarını (LightGBM özelliği), rerank_puani ortalamayı tutar.
        """
        cikti = adaylar.copy().reset_index(drop=True)
        cikti["onceki_sira"] = np.arange(1, len(cikti) + 1)
        alanlar = self.ayar["vektor"]["urun_alanlari"]
        metinler = [urun_metni(self.urunler.loc[u], alanlar) for u in cikti["urun_id"]]
        puanlar = {}
        for m, ysr in self.siralayicilar.items():
            puanlar[m] = np.round(ysr.puanla(sorgu, metinler), 4)
            cikti[f"rerank_puani_{m}"] = puanlar[m]
        cikti["rerank_puani"] = puan_ortalamasi(puanlar)
        cikti = cikti.sort_values(
            ["rerank_puani", "onceki_sira"], ascending=[False, True], kind="stable"
        ).reset_index(drop=True)
        cikti["sira"] = np.arange(1, len(cikti) + 1)
        return cikti

    def _yeniden_sirala(self, sorgu, rrf_sonuc, aday_sayisi, bm25=None, vektor=None, ltr_sorgusu=None):
        """RRF listesinin ilk aday_sayisi ürününü yeniden sıralar; kalanlar sırasıyla arkaya eklenir.

        LTR açıksa (bm25, vektor: RRF'e giren listeler; ltr_sorgusu: fiyatı çıkarılmış kullanıcı metni) ilk
        aday_sayisi ürün YTÜ puanlarıyla özellik tablosuna çevrilip ltr_puani ile yeniden sıralanır.
        Dönüş: (sonuc, ltr_ms); LTR kapalıysa ltr_ms 0.
        """
        if len(self.siralayicilar) == 1:
            ust = self.siralayici.sirala(sorgu, rrf_sonuc.head(aday_sayisi), self.urunler)
        else:
            ust = self._coklu_sirala(sorgu, rrf_sonuc.head(aday_sayisi))
        ltr_ms = 0.0
        kalan = rrf_sonuc.iloc[aday_sayisi:].copy()
        kalan["onceki_sira"] = np.arange(aday_sayisi + 1, aday_sayisi + 1 + len(kalan))
        kalan["rerank_puani"] = np.nan
        if self.ltr is not None:
            t0 = time.perf_counter()
            tablo = hat_ozellik_tablosu(ltr_sorgusu, ust, bm25, vektor, self.ltr_urunler,
                                        self.ltr_anlayici, self.ltr_aileler)
            ust = ltr_ile_sirala(ust, self.ltr, tablo)
            kalan["ltr_puani"] = np.nan
            ltr_ms = _ms(t0)
        sonuc = pd.concat([ust, kalan], ignore_index=True)
        sonuc["sira"] = np.arange(1, len(sonuc) + 1)
        return sonuc, ltr_ms
