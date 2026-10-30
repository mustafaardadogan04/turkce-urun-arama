"""hazirla_veri.py cinsiyet ve renk duzeltmeleri icin modelsiz birim testler."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hazirla_veri import baslik_cinsiyeti, baslik_rengi, renk_normalle, veri_duzelt  # noqa: E402


def _df(satirlar):
    return pd.DataFrame(satirlar, columns=["baslik", "cinsiyet", "renk"])


def test_cinsiyet_celiskisi_duzelir():
    df = _df([
        ("Erkek Siyah Sneaker", "Kadın", "Siyah"),
        ("Kadın Çanta", "Erkek", "Mor"),
        ("Bayan Ayakkabı", None, None),
    ])
    y, r = veri_duzelt(df)
    assert list(y["cinsiyet"]) == ["Erkek", "Kadın", "Kadın"]
    assert r["kadin_erkek"] == 1 and r["erkek_kadin"] == 1 and r["cinsiyet_bos_dolan"] == 1


def test_cocuk_ve_karisik_baslik_degismez():
    df = _df([
        ("Erkek Çocuk Tişört", "Kadın", None),
        ("Kız Çocuk Elbise Erkek Bebek", "Kadın", None),
        ("Kadın Erkek Saat", "Kadın", None),
        ("Unisex Erkek Tişört", "Kadın", None),
        ("Erkek Bebek Body", "Kadın", None),
    ])
    y, _ = veri_duzelt(df)
    assert list(y["cinsiyet"]) == ["Kadın"] * 5


def test_renk_bosken_tek_renkte_dolar():
    df = _df([
        ("Düz Siyah Tişört", None, None),
        ("Siyah Beyaz Tişört", None, None),
        ("Tişört", None, None),
    ])
    y, _ = veri_duzelt(df)
    assert list(y["renk"]) == ["Siyah", None, None]
    assert list(y["renk_kaynagi"]) == ["baslik", None, None]


def test_dolu_renge_dokunulmaz():
    df = _df([("Beyaz Tişört", None, "Mavi")])
    y, _ = veri_duzelt(df)
    assert y["renk"][0] == "Mavi" and y["renk_kaynagi"][0] == "alan"


def test_renk_yazim_normalizasyonu():
    assert renk_normalle("beyaz") == "Beyaz"
    assert renk_normalle("GRİ") == "Gri"
    assert renk_normalle("Mavi - Beyaz") == "Mavi - Beyaz"
    assert renk_normalle(None) is None


def test_yardimcilar():
    assert baslik_cinsiyeti("BAY-BAYAN Tıraş") is None
    assert baslik_rengi("Kırmızı Elbise") == "Kırmızı"
    assert baslik_rengi("Siyahımsı Elbise") is None


if __name__ == "__main__":
    testler = [(ad, f) for ad, f in sorted(globals().items()) if ad.startswith("test_") and callable(f)]
    for ad, f in testler:
        f()
        print(f"OK  {ad}")
    print(f"{len(testler)} test geçti")
