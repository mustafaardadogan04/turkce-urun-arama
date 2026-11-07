"""Sorgu anlama birim testleri (modelsiz): python tests/test_sorgu_anlama.py"""
import sys
import traceback
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arama.ayar import ayar_yukle
from arama.sorgu_anlama import SorguAnlayici, filtre_uygula, fiyat_cikar

ANLAYICI = SorguAnlayici(ayar_yukle("tr")["sorgu_anlama"])


# ---- Fiyat kalıpları ----
def test_fiyat_alti():
    assert fiyat_cikar("500 tl altı siyah bot") == ("siyah bot", None, 500)
    assert fiyat_cikar("bot 500 TL altında") == ("bot", None, 500)
    assert fiyat_cikar("bot 500 tl'nin altında") == ("bot", None, 500)
    assert fiyat_cikar("500 ₺ altı bot") == ("bot", None, 500)
    assert fiyat_cikar("₺500 altı bot") == ("bot", None, 500)


def test_fiyat_kadar_ve_en_fazla():
    assert fiyat_cikar("bot 500 tl'ye kadar") == ("bot", None, 500)
    assert fiyat_cikar("en fazla 300 lira lacivert mont") == ("lacivert mont", None, 300)


def test_fiyat_ustu_ve_en_az():
    assert fiyat_cikar("kulaklık 2000 tl üstü") == ("kulaklık", 2000, None)
    assert fiyat_cikar("2000 TL üzeri telefon") == ("telefon", 2000, None)
    assert fiyat_cikar("telefon 2000 tl üstünde") == ("telefon", 2000, None)
    assert fiyat_cikar("en az 500 tl çanta") == ("çanta", 500, None)


def test_fiyat_aralik():
    assert fiyat_cikar("1000 ile 2000 tl arası saat") == ("saat", 1000, 2000)
    assert fiyat_cikar("saat 1000-2000 tl") == ("saat", 1000, 2000)
    assert fiyat_cikar("1000 - 2000 tl arasında saat") == ("saat", 1000, 2000)
    assert fiyat_cikar("2000 ile 1000 tl arası saat") == ("saat", 1000, 2000)


def test_fiyat_binlik_nokta():
    assert fiyat_cikar("1.500 tl altı saat") == ("saat", None, 1500)
    assert fiyat_cikar("1500 tl altı saat") == ("saat", None, 1500)
    assert fiyat_cikar("1.000 ile 2.500 tl arası saat") == ("saat", 1000, 2500)


def test_fiyat_buyuk_harf_ve_ascii():
    assert fiyat_cikar("BOT 500 TL ALTI") == ("BOT", None, 500)
    assert fiyat_cikar("bot 500 tl alti") == ("bot", None, 500)


def test_fiyat_olumsuz():
    for s in ["4k televizyon", "750 ml termos", "128 gb telefon", "5000 mah powerbank",
              "altın kolye", "gold telefon", "gümüş yüzük", "grip bandı",
              "iphone 15 pro max 256 gb", "en az 2 adet", "en az 128 gb telefon",
              "iphone 15 pro max 256", "55 inç televizyon", "3 kişilik çadır",
              "iphone 15 üstü kılıf", "500 tl bot", "128-256 gb telefon", "100-200 cm arası dolap"]:
        assert fiyat_cikar(s) == (s, None, None), s


def test_fiyat_kalan_sorgu_bozulmaz():
    assert fiyat_cikar("iphone 15 pro max 256 gb 40.000 tl altı") == ("iphone 15 pro max 256 gb", None, 40000)
    assert fiyat_cikar("128 gb telefon 20000 tl altı") == ("128 gb telefon", None, 20000)


# ---- Nitelikler ----
def _n(s):
    kesin, yumusak, cinsiyet, _ = ANLAYICI.nitelik_bul(s)
    return kesin, yumusak, cinsiyet


def test_nitelik_olumlu():
    assert _n("siyah kadın bot") == (["Siyah"], [], "Kadın")
    assert _n("beyaz erkek sneaker") == (["Beyaz"], [], "Erkek")
    assert _n("kız çocuk pembe elbise") == (["Pembe"], [], "Çocuk")
    assert _n("erkek çocuk mont") == ([], [], "Çocuk")
    assert _n("lacivert mont") == (["Lacivert"], [], None)
    assert _n("bayan çanta") == ([], [], "Kadın")
    assert _n("bebek tulum") == ([], [], "Çocuk")


def test_nitelik_cekimli():
    assert _n("siyahı") == (["Siyah"], [], None)
    assert _n("beyazlar") == (["Beyaz"], [], None)
    assert _n("kırmızılı elbise") == (["Kırmızı"], [], None)
    assert _n("kirmizi elbise") == (["Kırmızı"], [], None)
    assert _n("erkekler için") == ([], [], "Erkek")
    assert _n("çocuğa hediye") == ([], [], "Çocuk")
    assert _n("kadınlara özel") == ([], [], "Kadın")


def test_nitelik_ingilizce():
    assert _n("black hoodie") == (["Siyah"], [], None)


def test_nitelik_yanlis_pozitif_yok():
    for s in ["grip bandı", "bejeniş", "marka", "hakiki deri", "sarışın", "mormon", "kızıl",
              "grill", "morning", "redmi telefon", "iphone 15 pro max 256 gb", "4k televizyon",
              "750 ml termos", "5000 mah powerbank", "128 gb telefon"]:
        assert _n(s) == ([], [], None), s


def test_nitelik_yumusak_renk():
    for s, ad in [("altın kolye", "altın"), ("gold telefon", "gold"), ("gümüş yüzük", "gümüş")]:
        kesin, yumusak, cinsiyet = _n(s)
        assert kesin == [] and yumusak == [ad] and cinsiyet is None, s


def test_nitelik_celiski():
    assert _n("kadın erkek saat") == ([], [], None)
    assert _n("siyah beyaz ayakkabı")[0] == ["Siyah", "Beyaz"]


def test_anla_butunlesik():
    f = ANLAYICI.anla("500 tl altı siyah kadın bot")
    assert f["temiz_sorgu"] == "siyah kadın bot" and f["fiyat_max"] == 500 and f["fiyat_min"] is None
    assert f["renk"] == ["Siyah"] and f["cinsiyet"] == "Kadın" and f["var"]
    f = ANLAYICI.anla("1000 ile 2000 tl arası beyaz erkek sneaker")
    assert (f["fiyat_min"], f["fiyat_max"], f["renk"], f["cinsiyet"]) == (1000, 2000, ["Beyaz"], "Erkek")
    f = ANLAYICI.anla("en fazla 300 lira lacivert mont")
    assert (f["fiyat_max"], f["renk"]) == (300, ["Lacivert"])
    f = ANLAYICI.anla("altın kolye")
    assert not f["var"] and f["yumusak_renk"] == ["altın"]
    f = ANLAYICI.anla("iphone 15 pro max 256 gb")
    assert not f["var"] and f["bulunanlar"] == []


# ---- Filtre uygulama ----
URUNLER = pd.DataFrame({
    "urun_id": [1, 2, 3, 4, 5, 6, 7, 8],
    "fiyat": [100.0, 600.0, 300.0, 250.0, 450.0, 200.0, 150.0, 900.0],
    "renk": ["Siyah", "Siyah", None, "Çok Renkli", "Beyaz", "siyah", "Altın", "bozukrenk"],
    "cinsiyet": ["Kadın", "Kadın", None, "Unisex", "Erkek", "Çocuk", "Kadın", None],
}).set_index("urun_id")


def _sonuc(idler):
    return pd.DataFrame({"sira": range(1, len(idler) + 1), "urun_id": idler})


def _filtre(**kw):
    f = {"temiz_sorgu": "", "fiyat_min": None, "fiyat_max": None, "renk": [], "yumusak_renk": [],
         "cinsiyet": None, "bulunanlar": []}
    f.update(kw)
    f["var"] = bool(f["fiyat_min"] is not None or f["fiyat_max"] is not None or f["renk"] or f["cinsiyet"])
    return f


def _idler(df):
    return df["urun_id"].tolist()


def test_filtre_fiyat_sert():
    s = _sonuc([1, 2, 3, 4, 5])
    assert _idler(filtre_uygula(s, URUNLER, _filtre(fiyat_max=300))) == [1, 3, 4]
    assert _idler(filtre_uygula(s, URUNLER, _filtre(fiyat_min=300))) == [2, 3, 5]
    assert _idler(filtre_uygula(s, URUNLER, _filtre(fiyat_min=250, fiyat_max=450))) == [3, 4, 5]


def test_filtre_renk_kurallari():
    s = _sonuc([1, 2, 3, 4, 5, 6, 7, 8])
    # boş, çok renkli, siyah (küçük harfli dahil) ve bilinmeyen/bozuk değer kalır; beyaz ve altın elenir
    assert _idler(filtre_uygula(s, URUNLER, _filtre(renk=["Siyah"]))) == [1, 2, 3, 4, 6, 8]


def test_oglan_cocuk_sayilir():
    # "oğlan" (erkek çocuk) sorgusu Çocuk filtresi olur; katalogda kelime geçmese de sorgu tarafı tanır
    for q in ("oğlan pantolon", "oğlan çocuk pantolon"):
        _, _, cinsiyet, _ = ANLAYICI.nitelik_bul(q)
        assert cinsiyet == "Çocuk", q


def test_filtre_cinsiyet_kurallari():
    s = _sonuc([1, 2, 3, 4, 5, 6, 7, 8])
    # boş ve unisex kalır, çelişenler elenir
    assert _idler(filtre_uygula(s, URUNLER, _filtre(cinsiyet="Kadın"))) == [1, 2, 3, 4, 7, 8]
    assert _idler(filtre_uygula(s, URUNLER, _filtre(cinsiyet="Erkek"))) == [3, 4, 5, 8]


def test_filtre_belirsiz_renk_elemez():
    s = _sonuc([1, 2, 3, 4, 5, 6, 7, 8])
    sonuc = filtre_uygula(s, URUNLER, _filtre(yumusak_renk=["altın"]))
    assert _idler(sonuc) == [1, 2, 3, 4, 5, 6, 7, 8]


def test_filtre_birlesik_ve_sira():
    s = _sonuc([1, 2, 3, 4, 5, 6, 7, 8])
    sonuc = filtre_uygula(s, URUNLER, _filtre(fiyat_max=500, renk=["Siyah"], cinsiyet="Kadın"))
    assert _idler(sonuc) == [1, 3, 4]
    assert sonuc["sira"].tolist() == [1, 2, 3]


def test_filtre_bos_girdi():
    assert filtre_uygula(_sonuc([]), URUNLER, _filtre(fiyat_max=1)).empty


def test_filtre_sinifi_urun_id_sutunu():
    sonuc = ANLAYICI.filtre_uygula(_sonuc([1, 2, 3]), URUNLER.reset_index(), _filtre(fiyat_max=300))
    assert _idler(sonuc) == [1, 3]


# ---- Renk: başlıktan çıkarılan renk (baslik_renk) ----
def _renkli_urunler(baslik_renk=True):
    u = pd.DataFrame({
        "urun_id": [1, 2, 3], "fiyat": [100.0] * 3, "cinsiyet": [""] * 3,
        "renk": ["Gri", "Gri", "Siyah"],
    })
    if baslik_renk:
        u["baslik_renk"] = ["Siyah", None, None]
    return u


def test_filtre_baslik_renk_kurtarir():
    f = {"var": True, "renk": ["Siyah"]}
    sonuc = filtre_uygula(pd.DataFrame({"sira": [1, 2, 3], "urun_id": [1, 2, 3]}), _renkli_urunler(), f)
    assert sonuc["urun_id"].tolist() == [1, 3]  # 2: alan Gri, başlıkta renk yok -> elenir


def test_filtre_baslik_renk_sutunu_yoksa_eski_davranis():
    f = {"var": True, "renk": ["Siyah"]}
    sonuc = filtre_uygula(pd.DataFrame({"sira": [1, 2, 3], "urun_id": [1, 2, 3]}), _renkli_urunler(False), f)
    assert sonuc["urun_id"].tolist() == [3]


if __name__ == "__main__":
    basarisiz = 0
    testler = [(ad, f) for ad, f in sorted(globals().items()) if ad.startswith("test_") and callable(f)]
    for ad, f in testler:
        try:
            f()
            print(f"OK    {ad}")
        except AssertionError:
            basarisiz += 1
            print(f"HATA  {ad}")
            traceback.print_exc(limit=-1)
    print(f"\n{len(testler) - basarisiz}/{len(testler)} test geçti")
    sys.exit(1 if basarisiz else 0)
