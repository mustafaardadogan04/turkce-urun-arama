"""hazirla_veri.py cinsiyet ve renk duzeltmeleri icin modelsiz birim testler."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hazirla_veri import (  # noqa: E402
    baslik_cinsiyeti, baslik_rengi, cinsiyet_kelimeleri, renk_normalle, veri_duzelt,
)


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
    # Cocuk isaretli basliklar Kadin<->Erkek duzeltmesine girmez; kadin+erkek / unisex basliklar Unisex olur
    df = _df([
        ("Erkek Çocuk Tişört", "Kadın", None),
        ("Kız Çocuk Elbise Erkek Bebek", "Kadın", None),
        ("Kadın Erkek Saat", "Kadın", None),
        ("Unisex Erkek Tişört", "Kadın", None),
        ("Erkek Bebek Body", "Kadın", None),
    ])
    y, _ = veri_duzelt(df)
    assert list(y["cinsiyet"]) == ["Kadın", "Kadın", "Unisex", "Unisex", "Kadın"]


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


def _df_yol(satirlar):
    return pd.DataFrame(satirlar, columns=["baslik", "cinsiyet", "kategori_yolu"]).assign(renk=None)


def test_bebek_kategorisi_cocuk_olur():
    df = _df_yol([
        ("Carter's Kız Bebek 3'lü Salopet Set", "Kadın", "Kadın > Giyim > Bebek Giyim > Bebek Takımları"),
        ("Hazır Kundak", "Erkek", "Erkek > Giyim > Bebek Giyim > Hastane Çıkışı"),
        ("Philips Avent Emzik 0-6 Ay Erkek", "Erkek", "Anne & Bebek & Çocuk > Çocuk Gereçleri > Biberon Emzik"),
        ("Philips Avent Ultra Air Emzik", "Erkek", "Süpermarket > Anne & Bebek Bakım > Beslenme Emzirme"),
    ])
    y, r = veri_duzelt(df)
    assert list(y["cinsiyet"]) == ["Çocuk"] * 4
    assert r["kadin_cocuk"] == 1 and r["erkek_cocuk"] == 3
    assert int(r["cocuk_maske"].sum()) == 4


def test_anne_urunleri_ve_bos_cinsiyet_degismez():
    df = _df_yol([
        ("Tupperware Bölmeli Beslenme Kabı", "Kadın", "Kadın > Süpermarket > Anne & Bebek Bakım > Beslenme Emzirme"),
        ("Yerli Anne Bebek Bakım Sırt Çantası", "Kadın", "Kadın > Anne & Bebek & Çocuk > Çocuk Gereçleri > Bebek Bakım Çantası"),
        ("Hamile Anı Kartları", "Kadın", "Kadın > Süpermarket > Anne & Bebek Bakım > Bebek Hediyelik"),
        ("Pamuklu Body", None, "Giyim > Bebek Giyim > Body"),
        ("Pamuklu Zıbın", "Çocuk", "Giyim > Bebek Giyim > Zıbın"),
    ])
    y, r = veri_duzelt(df)
    # Cocuk adimi bunlara dokunmaz; anne-bebek adimi Kadin etiketini bosaltir (Cocuk yapmaz)
    assert all(pd.isna(c) for c in y["cinsiyet"][:3])
    assert pd.isna(y["cinsiyet"][3]) and y["cinsiyet"][4] == "Çocuk"
    assert r["kadin_cocuk"] == 0 and r["erkek_cocuk"] == 0 and r["anne_bebek_bos"] == 3


def test_kategori_yolu_yoksa_cocuk_adimi_bos_gecer():
    y, r = veri_duzelt(_df([("Hazır Kundak", "Erkek", None)]))
    assert y["cinsiyet"][0] == "Erkek"
    assert r["kadin_cocuk"] == 0 and r["erkek_cocuk"] == 0 and not r["cocuk_maske"].any()


def test_yardimcilar():
    assert baslik_cinsiyeti("BAY-BAYAN Tıraş") is None
    assert baslik_rengi("Kırmızı Elbise") == "Kırmızı"
    assert baslik_rengi("Siyahımsı Elbise") is None


def _df_kat(satirlar):
    """(baslik, cinsiyet, kategori[, kategori_yolu]) satirlarindan tablo uretir."""
    satirlar = [tuple(x) + (None,) * (4 - len(x)) for x in satirlar]
    return pd.DataFrame(satirlar, columns=["baslik", "cinsiyet", "kategori", "kategori_yolu"]).assign(renk=None)


def test_bay_erkek_sinyali_degil():
    y, r = veri_duzelt(_df_kat([("Pinco Kalem Set BAY-12F", None, "Kalem Seti", "Kırtasiye > Kalem Seti")]))
    assert pd.isna(y["cinsiyet"][0]) and r["cinsiyet_bos_dolan"] == 0
    assert baslik_cinsiyeti("Baytec Bay-tec Kilit") is None
    assert baslik_cinsiyeti("BAY-BAYAN Tıraş") is None
    assert baslik_cinsiyeti("Bayan Ayakkabı") == "Kadın"
    assert baslik_cinsiyeti("Tıraş Bay Ve Bayanlar Için", ekli=True) is None


def test_ekli_haller():
    assert baslik_cinsiyeti("Erkeklere Özel Saat") is None
    assert baslik_cinsiyeti("Erkeklere Özel Saat", ekli=True) == "Erkek"
    assert baslik_cinsiyeti("Erkeğe Hediye", ekli=True) == "Erkek"
    assert baslik_cinsiyeti("Kadınlara Özel", ekli=True) == "Kadın"
    assert baslik_cinsiyeti("Bayanlar İçin", ekli=True) == "Kadın"
    assert cinsiyet_kelimeleri("Kadın Erkek Saat") == (True, True)
    assert cinsiyet_kelimeleri(None, True) == (False, False)


def test_ekli_celiski_duzelir_bos_doldurma_ekli_saymaz():
    df = _df_kat([
        ("Kerastase Homme Erkekler Için Şampuan", "Kadın", "Şampuan"),
        ("NT Duvar Tablosu Siyahi Kadınlar", None, "Tablo"),
    ])
    y, r = veri_duzelt(df)
    assert y["cinsiyet"][0] == "Erkek" and pd.isna(y["cinsiyet"][1])
    assert r["kadin_erkek"] == 1 and r["cinsiyetsiz_bos"] == 0 and r["cinsiyet_bos_dolan"] == 0


def test_unisex():
    df = _df_kat([
        ("Puma Rs-x Unisex Spor Ayakkabı", "Kadın", "Sneaker"),
        ("SHAYI Kadın Erkek UNISEX Eşofman Altı", "Kadın", "Eşofman Altı"),
        ("Unisex Çocuk Sneaker", "Kadın", "Sneaker"),
        ("Ray-Ban UNISEX Güneş Gözlüğü", "Erkek", "Güneş Gözlüğü"),
    ])
    y, r = veri_duzelt(df)
    assert list(y["cinsiyet"]) == ["Unisex", "Unisex", "Kadın", "Unisex"]
    assert r["kadin_unisex"] == 2 and r["erkek_unisex"] == 1 and int(r["unisex_maske"].sum()) == 3


def test_cinsiyetsiz_kategori():
    df = _df_kat([
        ("Bioblas Şampuan 1000ml", "Kadın", "Şampuan"),
        ("Arnica 24 Jant Bisiklet", "Kadın", "Bisiklet"),
        ("Corelli Kadın Şehir Bisikleti", "Kadın", "Bisiklet"),
        ("Pierre Cardin İpek Kravat", "Erkek", "Kravat"),
    ])
    y, r = veri_duzelt(df)
    assert pd.isna(y["cinsiyet"][0]) and pd.isna(y["cinsiyet"][1])
    assert y["cinsiyet"][2] == "Kadın" and y["cinsiyet"][3] == "Erkek"
    assert r["cinsiyetsiz_bos"] == 2 and int(r["cinsiyetsiz_maske"].sum()) == 2


def test_kategori_sutunu_yoksa_cinsiyetsiz_adimi_bos_gecer():
    y, r = veri_duzelt(_df([("Bioblas Şampuan", "Kadın", None)]))
    assert y["cinsiyet"][0] == "Kadın" and r["cinsiyetsiz_bos"] == 0


def test_anne_bebek():
    df = _df_kat([
        ("Yerli Anne Bebek Bakım Sırt Çantası", "Kadın", "Bebek Bakım Çantası",
         "Kadın > Anne & Bebek & Çocuk > Çocuk Gereçleri > Bebek Bakım Çantası"),
        ("Tupperware Beslenme Kabı", "Kadın", "Beslenme Emzirme",
         "Kadın > Süpermarket > Anne & Bebek Bakım > Beslenme Emzirme"),
        ("Philips Avent Emzik", "Erkek", "Biberon Emzik",
         "Erkek > Anne & Bebek & Çocuk > Çocuk Gereçleri > Biberon Emzik"),
    ])
    y, r = veri_duzelt(df)
    assert pd.isna(y["cinsiyet"][0]) and pd.isna(y["cinsiyet"][1]) and y["cinsiyet"][2] == "Çocuk"
    assert r["anne_bebek_bos"] == 2 and int(r["anne_bebek_maske"].sum()) == 2
    assert r["erkek_cocuk"] == 1


if __name__ == "__main__":
    testler = [(ad, f) for ad, f in sorted(globals().items()) if ad.startswith("test_") and callable(f)]
    for ad, f in testler:
        f()
        print(f"OK  {ad}")
    print(f"{len(testler)} test geçti")
