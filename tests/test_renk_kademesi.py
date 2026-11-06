"""Renk uyumu ve kademeli sıralama birim testleri (modelsiz)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arama.ayar import ayar_yukle
from arama.sorgu_anlama import SorguAnlayici, filtre_uygula, kademeye_gore_sirala, renk_uyumu


def _uyum(alan, baslik, istenen):
    u = pd.DataFrame({"renk": [alan], "baslik_renkleri": [baslik]})
    return renk_uyumu(u, istenen).iloc[0]


@pytest.mark.parametrize("alan,baslik,istenen,beklenen", [
    ("Siyah", [], {"siyah"}, "kesin"),
    ("Beyaz", ["Beyaz", "Siyah"], {"siyah"}, "kismi"),
    (None, [], {"siyah"}, "bilinmiyor"),
    ("Çok Renkli", [], {"siyah"}, "kismi"),
    ("Gri", ["Siyah"], {"siyah"}, "kismi"),
    (None, ["Siyah"], {"siyah"}, "kesin"),
    ("NoColor-x", [], {"siyah"}, "bilinmiyor"),
    ("Beyaz", ["Beyaz", "Siyah"], {"siyah", "beyaz"}, "kesin"),
])
def test_renk_uyumu_tablosu(alan, baslik, istenen, beklenen):
    assert _uyum(alan, baslik, istenen) == beklenen


def test_renk_uyumu_baslik_renk_yedegi():
    u = pd.DataFrame({"renk": [None, "Gri"], "baslik_renk": ["Siyah", "Siyah"]})
    assert list(renk_uyumu(u, {"siyah"})) == ["kesin", "kismi"]


def _urunler(sutun=True):
    u = pd.DataFrame({"urun_id": [1, 2, 3], "fiyat": [10, 10, 10], "renk": ["Beyaz", "Beyaz", "Siyah"]})
    if sutun:
        u["baslik_renkleri"] = [["Siyah", "Beyaz"], [], []]
    return u


def test_filtre_coklu_renk_kalir():
    sonuc = pd.DataFrame({"urun_id": [1, 2, 3], "sira": [1, 2, 3]})
    f = {"var": True, "renk": ["siyah"]}
    assert list(filtre_uygula(sonuc, _urunler(), f)["urun_id"]) == [1, 3]


def test_filtre_sutun_yoksa_eski_davranis():
    sonuc = pd.DataFrame({"urun_id": [1, 2, 3], "sira": [1, 2, 3]})
    f = {"var": True, "renk": ["siyah"]}
    assert list(filtre_uygula(sonuc, _urunler(False), f)["urun_id"]) == [3]


def _df():
    return pd.DataFrame({"urun_id": [1, 2, 3, 4], "sira": [1, 2, 3, 4]})


UYUM = ["kismi", "kesin", "bilinmiyor", "kesin"]


def test_kademe_kapali():
    assert list(kademeye_gore_sirala(_df(), UYUM, "kapali")["urun_id"]) == [1, 2, 3, 4]


def test_kademe_cift_renk():
    s = kademeye_gore_sirala(_df(), UYUM, "cift_renk")
    assert list(s["urun_id"]) == [2, 3, 4, 1] and list(s["sira"]) == [1, 2, 3, 4]


def test_kademe_cift_ve_bilinmeyen():
    s = kademeye_gore_sirala(_df(), UYUM, "cift_ve_bilinmeyen")
    assert list(s["urun_id"]) == [2, 4, 1, 3]


def test_kademe_gecersiz():
    with pytest.raises(ValueError):
        kademeye_gore_sirala(_df(), UYUM, "yanlis")
    ayar = dict(ayar_yukle("tr")["sorgu_anlama"], renk_kademesi="yanlis")
    with pytest.raises(ValueError):
        SorguAnlayici(ayar)


def test_ayarda_varsayilan_cift_renk():
    assert ayar_yukle("tr")["sorgu_anlama"]["renk_kademesi"] == "cift_renk"
