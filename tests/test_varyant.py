"""Varyant anahtarı ve varyant gruplama için modelsiz birim testler."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arama.varyant import varyantlari_grupla  # noqa: E402
from hazirla_veri import varyant_anahtari  # noqa: E402


def _anahtar(satirlar):
    df = pd.DataFrame(satirlar, columns=["urun_id", "marka_slug", "baslik_temiz"])
    return list(varyant_anahtari(df))


def test_renk_farki_ayni_grup():
    a = _anahtar([(1, "x", "Erkek Siyah Tişört"), (2, "x", "Erkek Beyaz Tişört"), (3, "x", "ERKEK KIRMIZI TİŞÖRT")])
    assert len(set(a)) == 1


def test_farkli_marka_ayri_grup():
    a = _anahtar([(1, "x", "Siyah Tişört"), (2, "y", "Mavi Tişört")])
    assert a[0] != a[1]


def test_model_adi_ayirir():
    a = _anahtar([(1, "x", "Telefon Pro Siyah"), (2, "x", "Telefon Max Siyah")])
    assert a[0] != a[1]


def test_renksiz_baslik_kendi_grubu():
    a = _anahtar([(1, "x", "Kot Pantolon"), (2, "x", "Kot Etek"), (3, "x", "Siyah")])
    assert len(set(a)) == 3
    assert a[0] == "x|kot pantolon"


def test_kelime_siniri():
    a = _anahtar([(1, "x", "Siyahımsı Tişört"), (2, "x", "Siyah Tişört")])
    assert a[0] != a[1]


def _urunler():
    return pd.DataFrame({
        "urun_id": [1, 2, 3, 4, 5, 6],
        "varyant_grubu": ["a", "b", "a", "c", "b", "a"],
        "renk": ["Siyah", "Mavi", None, "Gri", "Beyaz", "Pembe"],
        "fiyat": [10.0, 20.0, 11.0, 30.0, 21.0, 12.0],
        "link": [f"/l{i}" for i in range(1, 7)],
    }).set_index("urun_id")


def _sonuc(ids, durum=None):
    df = pd.DataFrame({"sira": range(1, len(ids) + 1), "urun_id": ids, "rrf_puani": [1.0 / (i + 1) for i in range(len(ids))]})
    if durum:
        df["filtre_durumu"] = durum
    return df


def test_temsilci_ve_sayilar():
    s = varyantlari_grupla(_sonuc([3, 2, 1, 4, 5, 6]), _urunler())
    assert list(s["urun_id"]) == [3, 2, 4]  # a: 3 temsilci, b: 2 temsilci, c: 4
    assert list(s["sira"]) == [1, 2, 3]
    assert list(s["varyant_sayisi"]) == [3, 2, 1]
    assert [v["urun_id"] for v in s.iloc[0]["varyantlar"]] == [1, 6]
    v = s.iloc[1]["varyantlar"][0]
    assert v == {"urun_id": 5, "renk": "Beyaz", "fiyat": 21.0, "link": "/l5"}
    assert s.iloc[2]["varyantlar"] == []
    assert "rrf_puani" in s.columns and s.iloc[1]["rrf_puani"] == 0.5  # diğer sütunlar korunur


def test_en_fazla_varyant():
    s = varyantlari_grupla(_sonuc([1, 3, 6]), _urunler(), en_fazla_varyant=1)
    assert s.iloc[0]["varyant_sayisi"] == 3 and len(s.iloc[0]["varyantlar"]) == 1


def test_filtre_durumu_ayrimi():
    s = varyantlari_grupla(_sonuc([1, 2, 3, 6], ["uyan", "uyan", "yakin", "yakin"]), _urunler())
    # 3 ve 6 (yakın) uyan grubundaki 1 ile aynı grupta: ayrı satır olmaz, 1'in varyantlarına katılır
    assert list(s["urun_id"]) == [1, 2]
    assert list(s["filtre_durumu"]) == ["uyan", "uyan"]
    assert list(s["varyant_sayisi"]) == [3, 1]


def test_sutun_yoksa_degismez():
    u = _urunler().drop(columns="varyant_grubu")
    g = _sonuc([1, 3, 6])
    s = varyantlari_grupla(g, u)
    assert list(s["urun_id"]) == [1, 3, 6] and list(s["varyant_sayisi"]) == [1, 1, 1]
    assert all(v == [] for v in s["varyantlar"])


def test_nan_grup_gruplanmaz():
    u = _urunler()
    u["varyant_grubu"] = u["varyant_grubu"].astype(object)
    u.loc[[1, 3], "varyant_grubu"] = None
    s = varyantlari_grupla(_sonuc([1, 3, 6]), u)
    assert list(s["urun_id"]) == [1, 3, 6]


def test_yakin_uyan_grubuna_katilir():
    s = varyantlari_grupla(_sonuc([1, 2, 3, 4, 6], ["uyan", "uyan", "yakin", "yakin", "yakin"]), _urunler())
    # 3 ve 6 (grup a) uyan temsilcisi 1'e katılır; 4 (grup c) yakında ayrı kalır
    assert list(s["urun_id"]) == [1, 2, 4]
    assert list(s["filtre_durumu"]) == ["uyan", "uyan", "yakin"]
    assert list(s["varyant_sayisi"]) == [3, 1, 1]
    assert [v["urun_id"] for v in s.iloc[0]["varyantlar"]] == [3, 6]
    assert list(s["sira"]) == [1, 2, 3]


def test_yakin_kendi_icinde_gruplanir():
    s = varyantlari_grupla(_sonuc([1, 4, 2, 5], ["uyan", "yakin", "yakin", "yakin"]), _urunler())
    # b grubu uyan'da yok: 2 yakın temsilci, 5 ona katılır
    assert list(s["urun_id"]) == [1, 4, 2]
    assert list(s["varyant_sayisi"]) == [1, 1, 2]


def test_filtre_durumu_yoksa_tek_bolum():
    s = varyantlari_grupla(_sonuc([1, 3, 6]), _urunler())
    assert list(s["urun_id"]) == [1] and list(s["varyant_sayisi"]) == [3]


if __name__ == "__main__":
    testler = [(ad, f) for ad, f in sorted(globals().items()) if ad.startswith("test_") and callable(f)]
    for ad, f in testler:
        f()
        print(f"OK  {ad}")
    print(f"{len(testler)} test geçti")
