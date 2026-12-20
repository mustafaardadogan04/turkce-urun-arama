"""hazirla_wands.py saf dönüşüm testleri (gerçek dosya okuma yok)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hazirla_wands import (  # noqa: E402
    alakasiz_sorgu_sayisi, bosluk_tekle, etiket_tablosu, kategori_cevir, sorgu_kimligi,
    sorgu_tablosu, urun_tablosu,
)


def _urunler_ham():
    return pd.DataFrame({
        "product_id": [0, 1, 2],
        "product_name": ["solid  wood   bed", "slow cooker", "décor lamp"],
        "product_class": ["Beds", None, "Lamps"],
        "category hierarchy": ["Furniture / Bedroom / Beds", None, "Decor / Lighting"],
        "product_description": ["good  bed", None, "nice lamp"],
        "rating_count": [10, None, 3],
        "average_rating": [4.5, None, "x"],
        "review_count": [7, 0, None],
    })


def test_urun_sutunlari_ve_degerler():
    u = urun_tablosu(_urunler_ham())
    for s in ("urun_id", "baslik", "baslik_temiz", "urun_sinifi", "kategori_yolu", "marka",
              "cinsiyet", "renk", "fiyat", "aciklama"):
        assert s in u.columns
    assert u["urun_id"].tolist() == [0, 1, 2]
    assert u["baslik"][0] == "solid wood bed"
    assert (u["baslik"] == u["baslik_temiz"]).all()
    assert u["kategori_yolu"][0] == "Furniture > Bedroom > Beds"
    assert pd.isna(u["kategori_yolu"][1]) and pd.isna(u["urun_sinifi"][1])
    assert (u["marka"] == "").all()
    assert u["cinsiyet"].isna().all() and u["renk"].isna().all() and u["fiyat"].isna().all()
    assert u["puan_sayisi"].tolist()[0] == 10.0 and pd.isna(u["puan_sayisi"][1])
    assert u["ortalama_puan"][0] == 4.5 and pd.isna(u["ortalama_puan"][1]) and pd.isna(u["ortalama_puan"][2])
    assert u["yorum_sayisi"][1] == 0.0 and pd.isna(u["yorum_sayisi"][2])
    assert str(u["puan_sayisi"].dtype) == "float64"
    assert u["baslik"][2] == "décor lamp"  # aksan korunur; normalleştirme arama katmanında


def test_bosluk_ve_kategori():
    assert bosluk_tekle("  a   b ") == "a b"
    assert bosluk_tekle("   ") is None and bosluk_tekle(None) is None and bosluk_tekle(float("nan")) is None
    assert kategori_cevir("A / B / C") == "A > B > C"
    assert kategori_cevir(None) is None


def test_sorgu_kimligi_ve_tablo():
    assert sorgu_kimligi(0) == "W000" and sorgu_kimligi(7) == "W007" and sorgu_kimligi(479) == "W479"
    s = sorgu_tablosu(pd.DataFrame({"query_id": [0, 12], "query": ["salon chair", "dinosaur  bed"],
                                    "query_class": ["Chairs", None]}))
    assert s["sorgu_id"].tolist() == ["W000", "W012"]
    assert s["sorgu"].tolist() == ["salon chair", "dinosaur bed"]
    assert s["query_id"].tolist() == [0, 12]
    assert list(s.columns) == ["sorgu_id", "sorgu", "sorgu_sinifi", "query_id"]


def test_etiket_eslemesi_ve_en_yuksek():
    ham = pd.DataFrame({
        "query_id": [0, 0, 0, 0, 1, 1],
        "product_id": [10, 11, 12, 12, 10, 10],
        "label": ["Exact", "Partial", "Irrelevant", "Partial", "Irrelevant", "Irrelevant"],
    })
    e, ist = etiket_tablosu(ham)
    harita = {(r.sorgu_id, r.urun_id): r.etiket for r in e.itertuples()}
    assert harita == {("W000", 10): 2, ("W000", 11): 1, ("W000", 12): 1, ("W001", 10): 0}
    assert ist["ham_satir"] == 6 and ist["tekrar"] == 2
    assert ist["tekrarli_cift"] == 2 and ist["celiski"] == 1


def test_bilinmeyen_etiket():
    ham = pd.DataFrame({"query_id": [0], "product_id": [1], "label": ["Maybe"]})
    try:
        etiket_tablosu(ham)
    except ValueError:
        return
    raise AssertionError("ValueError bekleniyordu")


def test_alakasiz_sorgu_sayisi():
    sorgular = pd.DataFrame({"sorgu_id": ["W000", "W001", "W002"]})
    etiketler = pd.DataFrame({"sorgu_id": ["W000", "W001"], "urun_id": [1, 2], "etiket": [1, 0]})
    assert alakasiz_sorgu_sayisi(etiketler, sorgular) == 2  # W001 (hepsi 0) ve W002 (etiketsiz)
