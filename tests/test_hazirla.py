"""hazirla_veri.py: baslik rengi, varyant anahtari, tekrar secimi ve baslik/link temizligi testleri."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hazirla_veri import (  # noqa: E402
    _kategori_dolu, _slug_baslikta, baslik_renkleri, baslik_rengi, baslik_temizle, link_kirp,
    tekrarlari_at, varyant_anahtari, veri_duzelt,
)


def test_renk_degil_ardindan():
    assert baslik_rengi("Siyah Nokta Bandı") is None
    assert baslik_rengi("Yeşil Elma Aromalı") is None
    assert baslik_rengi("Beyaz Eşya Seti") is None
    assert baslik_rengi("Mavi Işık Korumalı Gözlük") is None
    assert baslik_rengi("Siyah Çanta") == "Siyah"
    assert baslik_rengi("Siyah Nokta Desenli Beyaz Elbise") == "Beyaz"
    # Kelime tam/kısa ekli eşleşir: 'çaydanlık' 'çay' değildir, 'çaylı'/'elmalı' ise öyledir
    assert baslik_rengi("Siyah Çaydanlık") == "Siyah"
    assert baslik_rengi("Yeşil Çaylı Güneş Kremi") is None
    assert baslik_rengi("Yeşil Elmalı Şampuan") is None


def test_baslik_renk_sutunu():
    df = pd.DataFrame({"baslik": ["Siyah Çanta", "Beyaz Eşya Seti"], "cinsiyet": None, "renk": None})
    y, _ = veri_duzelt(df)
    assert y["baslik_renk"][0] == "Siyah" and pd.isna(y["baslik_renk"][1])


def _anahtar(satirlar):
    df = pd.DataFrame(satirlar, columns=["urun_id", "marka_slug", "baslik_temiz"])
    return list(varyant_anahtari(df))


def test_varyant_ek_renkler_ayni_grup():
    a = _anahtar([(1, "m", "Altınyıldız Antrasit Takım Elbise"), (2, "m", "Altınyıldız Lacivert Takım Elbise")])
    assert a[0] == a[1]


def test_varyant_noktalama_ayni_grup():
    a = _anahtar([(1, "m", "Bitdefender - 16 Kullanıcı - 1 Yıl"), (2, "m", "Bitdefender 16 Kullanıcı 1 Yıl")])
    assert a[0] == a[1]


def test_varyant_buyuk_i_sorunu():
    a = _anahtar([(1, "m", "SIYAH TİŞÖRT"), (2, "m", "Sıyah Tişört"), (3, "m", "Beyaz Tişört")])
    assert a[0] == a[1] == a[2]


def test_varyant_malzeme_renk_degil():
    a = _anahtar([(1, "m", "Gümüş Kolye"), (2, "m", "Altın Kolye")])
    assert a[0] != a[1]


def test_varyant_renk_kelimesi():
    a = _anahtar([(1, "m", "Siyah Renk Çanta"), (2, "m", "Kırmızı Çanta")])
    assert a[0] == a[1]


def test_slug_baslikta_ve_kategori_dolu():
    assert _slug_baslikta("https://www.trendyol.com/altin-yildiz/x-p-1", "Altın Yıldız Takım")
    assert _slug_baslikta("https://www.trendyol.com/altinyildiz/x-p-1", "Altın Yıldız Takım")
    assert _slug_baslikta("https://www.trendyol.com/nike/x-p-1?a=1", "Nike Ayakkabı")
    assert not _slug_baslikta("https://www.trendyol.com/nike/x-p-1", "Adidas Ayakkabı")
    assert not _slug_baslikta(None, "Nike Ayakkabı") and not _slug_baslikta("/nike/x", None)
    assert _kategori_dolu("['Kadın', 'Giyim']")
    assert not _kategori_dolu("[]") and not _kategori_dolu(None) and not _kategori_dolu("bozuk")


def test_tekrarlari_at_esitlik_sirasi():
    df = pd.DataFrame({
        "product_id": [1, 1, 1, 2, 2, 3, 3],
        "rating_count": [5, 5, 5, 0, 0, 9, 1],
        "categories": ["[]", "['A']", "['A']", "['A']", "['A']", "[]", "['A']"],
        "product_link": ["/x/a", "/x/b", "/nike/c", "/y/d", "/nike/e", "/z/f", "/z/g"],
        "title": ["Nike Ayakkabı"] * 5 + ["Z"] * 2,
    })
    y, farkli = tekrarlari_at(df)
    secilen = dict(zip(y["product_id"], y["product_link"]))
    # 1: kategori dolu ve slug basta -> /nike/c; 2: ikisi de dolu, slug -> /nike/e; 3: rating_count baskin
    assert secilen == {1: "/nike/c", 2: "/nike/e", 3: "/z/f"}
    assert farkli == 2  # eski kural 1'de /x/a, 2'de /y/d secerdi


def test_baslik_temizle():
    assert baslik_temizle("A &amp;amp;amp;ccedil;ay") == "A çay"
    assert baslik_temizle("Tom &quot;X&quot; &amp; Co") == 'Tom "X" & Co'
    assert baslik_temizle("Kalem [email protected] Seti") == "Kalem Seti"
    assert baslik_temizle("Kalem [email\xa0protected] Seti") == "Kalem Seti"
    assert baslik_temizle("Düz  Başlık") == "Düz  Başlık"
    assert baslik_temizle(None) is None


def test_link_kirp():
    assert link_kirp("https://www.trendyol.com/x/y-p-1?boutiqueId=1&merchantId=2") == "https://www.trendyol.com/x/y-p-1"
    assert link_kirp("https://www.trendyol.com/x/y-p-1") == "https://www.trendyol.com/x/y-p-1"
    assert link_kirp(None) is None


def test_baslik_renkleri():
    assert baslik_renkleri("Slazenger Sneaker Beyaz / Siyah") == ["Siyah", "Beyaz"]
    assert baslik_renkleri("Siyah Nokta Desenli Beyaz Elbise") == ["Beyaz"]
    assert baslik_renkleri("Kot Pantolon") == []
    assert baslik_renkleri("Mavi Işıklı Siyah Şarj Standı") == ["Siyah"]
    assert baslik_rengi("Slazenger Sneaker Beyaz / Siyah") is None


def test_baslik_renkleri_sutunu():
    df = pd.DataFrame({"baslik": ["Sneaker Beyaz / Siyah", "Siyah Çanta", "Kot Pantolon"], "cinsiyet": None, "renk": None})
    y, _ = veri_duzelt(df)
    assert [list(x) for x in y["baslik_renkleri"]] == [["Siyah", "Beyaz"], ["Siyah"], []]
