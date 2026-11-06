"""Tür koruması birim testleri (modelsiz): python tests/test_tur_koruma.py"""
import sys
import traceback
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arama.ayar import ayar_yukle
from arama.sorgu_anlama import SorguAnlayici, filtre_uygula, gruplara_ayir, tur_kategorileri

AYAR = {"bakilan_ilk": 30, "en_az_pay": 0.15, "baskin_pay": 0.40}


def _urunler(kategoriler):
    """Ürün tablosu: urun_id 1..n, verilen kategori sırasıyla."""
    n = len(kategoriler)
    return pd.DataFrame({
        "urun_id": range(1, n + 1), "kategori": kategoriler,
        "fiyat": [100.0] * n, "renk": [""] * n, "cinsiyet": [""] * n,
    }).set_index("urun_id")


def _liste(idler):
    return pd.DataFrame({"sira": range(1, len(idler) + 1), "urun_id": idler})


def _idler(df):
    return df["urun_id"].tolist()


# ---- tur_kategorileri ----
def test_tur_baskin_kategori():
    u = _urunler(["Tişört"] * 26 + ["Valiz"] * 4)
    assert tur_kategorileri(_liste(list(range(1, 31))), u, AYAR) == {"tişört"}


def test_tur_cok_kategorili():
    u = _urunler(["Tişört"] * 15 + ["Gömlek"] * 10 + ["Valiz"] * 3 + ["Çanta"] * 2)
    # valiz 0.10 ve çanta 0.067 payın altında kalır
    assert tur_kategorileri(_liste(list(range(1, 31))), u, AYAR) == {"tişört", "gömlek"}


def test_tur_belirsiz_none():
    u = _urunler(["A"] * 9 + ["B"] * 9 + ["C"] * 6 + ["D"] * 6)
    assert tur_kategorileri(_liste(list(range(1, 31))), u, AYAR) is None


def test_tur_tr_kucuk_eslesme():
    u = _urunler(["ÇOCUK Giyim"] * 10 + ["çocuk giyim"] * 10 + ["Valiz"] * 10)
    assert tur_kategorileri(_liste(list(range(1, 31))), u, AYAR) == {"çocuk giyim", "valiz"}


def test_tur_yalniz_ilk_n_bakilir():
    u = _urunler(["Tişört"] * 30 + ["Valiz"] * 30)
    assert tur_kategorileri(_liste(list(range(1, 61))), u, AYAR) == {"tişört"}


def test_tur_bos_liste_none():
    u = _urunler(["A"])
    assert tur_kategorileri(_liste([]), u, AYAR) is None


# ---- filtre_uygula: kategoriler ve gevset ----
FILTRE = {"var": True, "fiyat_min": None, "fiyat_max": 200, "renk": ["Mavi"], "cinsiyet": "Çocuk"}


def _karma():
    u = _urunler(["Tişört", "Tişört", "Valiz", "Tişört"])
    u["renk"] = ["Mavi", "Kırmızı", "Mavi", "Mavi"]
    u["cinsiyet"] = ["Çocuk", "Çocuk", "Çocuk", "Erkek"]
    u.loc[4, "fiyat"] = 500.0
    return u


def test_filtre_varsayilan_eski_davranis():
    # kategori/gevset verilmezse yalnızca fiyat+renk+cinsiyet: yalnız 1 ve 3 uyar (4 pahalı)
    assert _idler(filtre_uygula(_liste([1, 2, 3, 4]), _karma(), FILTRE)) == [1, 3]


def test_filtre_kategoriler():
    sonuc = filtre_uygula(_liste([1, 2, 3, 4]), _karma(), FILTRE, kategoriler={"tişört"})
    assert _idler(sonuc) == [1]
    assert sonuc["sira"].tolist() == [1]


def test_filtre_gevset_renk_cinsiyet_atlanir():
    # gevşetme: renk ve cinsiyet atlanır, fiyat korunur (4 numara 500 TL -> elenir)
    assert _idler(filtre_uygula(_liste([1, 2, 3, 4]), _karma(), FILTRE, gevset=True)) == [1, 2, 3]


def test_filtre_gevset_kategori_korunur():
    sonuc = filtre_uygula(_liste([1, 2, 3, 4]), _karma(), FILTRE, kategoriler={"tişört"}, gevset=True)
    assert _idler(sonuc) == [1, 2]


def test_filtre_kategori_filtre_yokken():
    f = {"var": False}
    assert _idler(filtre_uygula(_liste([1, 2, 3]), _karma(), f, kategoriler={"valiz"})) == [3]
    assert _idler(filtre_uygula(_liste([1, 2, 3]), _karma(), f)) == [1, 2, 3]


# ---- gruplara_ayir ----
def test_gruplara_ayir_yeterli_gevsetmez():
    cagrildi = []
    uyan = [_liste(list(range(1, 8))), _liste(list(range(5, 13)))]  # birleşim 12 ürün
    g, yakin = gruplara_ayir(uyan, lambda: cagrildi.append(1), 10)
    assert g is False and yakin == [] and cagrildi == []


def test_gruplara_ayir_yetersiz_yakin_ayrilir():
    uyan = [_liste([1, 2]), _liste([2, 3])]  # 3 ürün < 10
    gevsek = [_liste([1, 9, 2, 8]), _liste([7, 3, 9, 6])]
    g, yakin = gruplara_ayir(uyan, lambda: gevsek, 10)
    assert g is True
    assert _idler(yakin[0]) == [9, 8] and yakin[0]["sira"].tolist() == [1, 2]
    assert _idler(yakin[1]) == [7, 9, 6] and yakin[1]["sira"].tolist() == [1, 2, 3]
    # uyan ürünler yakın grupta yok
    assert not ({1, 2, 3} & (set(_idler(yakin[0])) | set(_idler(yakin[1]))))


def test_gruplara_ayir_bos_uyan():
    g, yakin = gruplara_ayir([_liste([]), _liste([])], lambda: [_liste([4, 5]), _liste([5])], 10)
    assert g is True and _idler(yakin[0]) == [4, 5] and _idler(yakin[1]) == [5]


# ---- tur_sorgusu (renk + cinsiyet çıkarma) ----
ANLAYICI = SorguAnlayici(ayar_yukle("tr")["sorgu_anlama"])


def test_tur_sorgusu_cikarma():
    for sorgu, beklenen in [
        ("gri kadın sweatshirt", "sweatshirt"),
        ("siyah kadın bot", "bot"),
        ("haki erkek pantolon", "pantolon"),
        ("kız çocuk pembe elbise", "elbise"),
        ("kırmızı çocuk montu", "montu"),
        ("siyahlı erkek çocuk ayakkabı", "ayakkabı"),
    ]:
        assert ANLAYICI.tur_sorgusu(sorgu) == beklenen, sorgu


def test_tur_sorgusu_yumusak_renk():
    # "altın" yumuşak renk: çıkarılır. Yalnız yumuşak renk varsa filtre yok (var=False) -> tür koruması zaten çalışmaz
    assert ANLAYICI.tur_sorgusu("altın kolye") == "kolye"
    assert ANLAYICI.anla("altın kolye")["var"] is False


def test_tur_sorgusu_degismez():
    assert ANLAYICI.tur_sorgusu("4k televizyon") == "4k televizyon"


def test_tur_sorgusu_bos_none():
    assert ANLAYICI.tur_sorgusu("siyah kadın") is None
    assert ANLAYICI.tur_sorgusu("siyah") is None


# ---- Kategori aileleri ve boş kategori ----
AILELER = {"sneaker": "ayakkabi", "koşu ayakkabısı": "ayakkabi"}


def test_tur_aile_payi():
    u = _urunler(["Sneaker"] * 5 + ["Koşu Ayakkabısı"] * 3 + ["Çanta"] * 2)
    liste = _liste(list(range(1, 11)))
    # ailesiz: sneaker %50, koşu ayakkabısı %30, çanta %20 ayrı kategoridir
    assert tur_kategorileri(liste, u, AYAR) == {"sneaker", "koşu ayakkabısı", "çanta"}
    kume = tur_kategorileri(liste, u, AYAR, AILELER)
    assert kume == {"ayakkabi", "çanta"}  # çanta %20 >= en_az_pay
    u2 = _urunler(["Sneaker"] * 5 + ["Koşu Ayakkabısı"] * 3 + ["Çanta"] + ["Valiz"])
    assert tur_kategorileri(liste, u2, AYAR, AILELER) == {"ayakkabi"}  # çanta ve valiz %10


def test_filtre_aile_ile():
    u = _urunler(["Sneaker", "Koşu Ayakkabısı", "Çanta"])
    f = {"var": False}
    sonuc = filtre_uygula(_liste([1, 2, 3]), u, f, kategoriler={"ayakkabi"}, aileler=AILELER)
    assert _idler(sonuc) == [1, 2]
    # aile verilmezse eski davranış: kategori kendisi
    assert _idler(filtre_uygula(_liste([1, 2, 3]), u, f, kategoriler={"sneaker"})) == [1]


def test_filtre_bos_kategori_elenmez():
    u = _urunler(["Tişört", None, "Valiz"])
    f = {"var": False}
    assert _idler(filtre_uygula(_liste([1, 2, 3]), u, f, kategoriler={"tişört"})) == [1, 2]


def test_ayar_aileleri_kurulur():
    a = SorguAnlayici(ayar_yukle("tr")["sorgu_anlama"])
    assert a.aileler["sneaker"] == "ayakkabi"
    assert a.aileler["t-shirt"] == "tisort" and a.aileler["spor t-shirt"] == "tisort"
    assert a.aileler["büyük beden sütyen"] == "sutyen"
    assert "çanta" not in a.aileler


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
