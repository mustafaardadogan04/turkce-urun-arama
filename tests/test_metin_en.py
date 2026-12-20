"""metin.py İngilizce destek testleri; Türkçe davranışın değişmediği kontroller."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arama.metin import kelimeler_ham, kok_bul, normallestir, parcala  # noqa: E402

AYAR_EN = {"dil": "en", "rakam_harf_ayir": True, "gereksiz_kelimeleri_at": True, "kok_bulma": "snowball_en"}


def test_en_aksan_ve_buyuk_harf():
    assert normallestir("Rustic DÉCOR Table", dil="en") == "rustic decor table"
    assert normallestir("İI", dil="en") == "ii"  # İ -> i (nokta işareti atılır), I -> i


def test_en_isaretler():
    assert normallestir("3 3/4 '' center finger-pull", dil="en") == "3 3 4 center finger pull"
    assert normallestir("3/4'' bolt", dil="en") == "3 4 bolt"


def test_en_rakam_harf_ayirma():
    assert normallestir("750ml bottle", dil="en") == "750 ml bottle"
    assert normallestir("750ml", rakam_harf_ayir=False, dil="en") == "750ml"


def test_en_bos_deger():
    assert normallestir(None, dil="en") == ""
    assert normallestir(float("nan"), dil="en") == ""


def test_en_turkce_harf_katlanir():
    # NFKD ile ç -> c + işaret; işaret atılır
    assert normallestir("çay", dil="en") == "cay"


def test_snowball_en():
    assert kok_bul("chairs", "snowball_en") == "chair"
    assert kok_bul("running", "snowball_en") == "run"
    assert kok_bul("ab", "snowball_en") == "ab"            # kısa kelime
    assert kok_bul("4chairs", "snowball_en") == "4chairs"  # rakamlı kelime


def test_bilinmeyen_kok_yontemi():
    try:
        kok_bul("masa", "yok_boyle")
    except ValueError as e:
        assert "snowball_en" in str(e)
    else:
        raise AssertionError("ValueError bekleniyordu")


def test_parcala_en():
    assert parcala("The chairs of a table", AYAR_EN) == ["chair", kok_bul("table", "snowball_en")]
    assert "with" in parcala("table with legs", AYAR_EN)  # "with" gereksiz kelime değil
    assert parcala("two chairs", AYAR_EN)[0] == "two"      # sayı kelimeleri atılmaz


def test_kelimeler_ham_en():
    assert kelimeler_ham("The Chairs", AYAR_EN) == ["the", "chairs"]


def test_tr_degismedi_buyuk_harf():
    assert normallestir("IŞIK İLE Işık") == "ışık ile ışık"
    assert normallestir("İstanbul") == "istanbul"
    assert normallestir("750ml Çanta") == "750 ml çanta"
    assert normallestir("décor") == "d cor"  # tr harf kümesinde é yok: eski davranış


def test_tr_varsayilan_dil():
    ayar_tr = {"rakam_harf_ayir": True, "gereksiz_kelimeleri_at": True, "kok_bulma": "snowball"}
    assert parcala("Siyah ve Kırmızı IŞIK", ayar_tr) == parcala("siyah ve kırmızı ışık", {**ayar_tr, "dil": "tr"})
    assert "ve" not in parcala("siyah ve kırmızı", ayar_tr)  # Türkçe gereksiz kelime atılır
    assert "the" in parcala("the siyah", ayar_tr)            # İngilizce listesi tr'de uygulanmaz
