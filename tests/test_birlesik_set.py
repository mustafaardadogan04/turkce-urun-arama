"""olcum/birlesik_set.py saf fonksiyonları (küçük sahte verilerle)."""
import pandas as pd
import pytest

from olcum.birlesik_set import alakali_sorgular, bolum_ata, rerank_birlestir, sistemleri_birlestir, sozluk_birlestir


def _sorgular(satirlar):
    return pd.DataFrame(satirlar, columns=["sorgu_id", "kaynak", "ek_bolum"])


def test_bolum_ata_kaynaklara_gore():
    s = _sorgular([("K01", "ana", ""), ("Y001", "yeni", ""), ("Y041", "yeni", ""), ("V001", "dog", ""),
                   ("E001", "el", ""), ("E010", "el", ""), ("U001", "ek", "egitim"), ("U002", "ek", "test"),
                   ("U050", "ek", "cakisma"), ("U290", "ek", "yedek_cakisma")])
    r = bolum_ata(s, alakali={"K01", "Y001", "V001"}).set_index("sorgu_id")
    assert r.loc["K01", "bolum"] == "egitim"
    assert r.loc["Y001", "bolum"] == "egitim"
    assert (r.loc["Y041", "bolum"], r.loc["Y041", "neden"]) == ("disarida", "alakali_yok")
    assert r.loc["V001", "bolum"] == "test"
    assert r.loc["E001", "bolum"] == "test"
    assert (r.loc["E010", "bolum"], r.loc["E010", "neden"]) == ("disarida", "fiyat_renk")
    assert r.loc["U001", "bolum"] == "egitim" and r.loc["U002", "bolum"] == "test"
    assert r.loc["U050", "neden"] == "cakisma"
    assert r.loc["U290", "neden"] == "yedek_cakisma"


def test_alakalisiz_test_sorgusu_testte_kalir():
    r = bolum_ata(_sorgular([("V031", "dog", "")]), alakali=set())
    assert r.loc[0, "bolum"] == "test"


def test_cakisma_esigi_ve_yalniz_v_e():
    s = _sorgular([("V001", "dog", ""), ("V002", "dog", ""), ("E001", "el", ""), ("U002", "ek", "test")])
    r = bolum_ata(s, set(), ortak={"V001": 10, "V002": 9, "E001": 25, "U002": 40}, esik=10).set_index("sorgu_id")
    assert (r.loc["V001", "bolum"], r.loc["V001", "neden"]) == ("disarida", "cakisma")  # eşit olan çıkar
    assert r.loc["V002", "bolum"] == "test"
    assert r.loc["E001", "neden"] == "cakisma"
    assert r.loc["U002", "bolum"] == "test"  # U sorgularına eşik uygulanmaz
    assert r.loc["V002", "en_cok_ortak"] == 9


def test_bilinmeyen_kaynak_hata():
    with pytest.raises(ValueError):
        bolum_ata(_sorgular([("X1", "baska", "")]), set())
    with pytest.raises(ValueError):
        bolum_ata(_sorgular([("U1", "ek", "garip")]), set())


def test_sozluk_birlestir_cakisan_kimlik_hata():
    assert sozluk_birlestir([("a", {"q1": 1}), ("b", {"q2": 2})]) == {"q1": 1, "q2": 2}
    with pytest.raises(ValueError, match="q1"):
        sozluk_birlestir([("a", {"q1": 1}), ("b", {"q1": 2})])


def test_sistem_ve_rerank_birlestir_filtreler():
    a = {"sistemler": {"rrf": {"K01": [[1, 1, 0.5]], "K02": [[2, 1, 0.4]]}}}
    b = {"sistemler": {"rrf": {"V01": [[3, 1, 0.3]]}}}
    r = sistemleri_birlestir([("ana", a), ("dog", b)], {"K01", "V01"})
    assert r == {"rrf": {"K01": [[1, 1, 0.5]], "V01": [[3, 1, 0.3]]}}
    pa = {"puanlar": {"ytu": {"K01": {"1": 0.1}, "K02": {"2": 0.2}}}, "sureler": {"ytu": 1}}
    pb = {"puanlar": {"ytu": {"V01": {"3": 0.3}}}, "sureler": {"ytu": 2}}
    rr = rerank_birlestir([("ana", pa), ("dog", pb)], {"K01", "V01"})
    assert rr["puanlar"]["ytu"] == {"K01": {"1": 0.1}, "V01": {"3": 0.3}}
    assert rr["sureler"] == {"ana": {"ytu": 1}, "dog": {"ytu": 2}}
    with pytest.raises(ValueError):
        sistemleri_birlestir([("a", a), ("b", {"sistemler": {"rrf": {"K01": []}}})], {"K01"})


def test_alakali_sorgular():
    e = pd.DataFrame({"sorgu_id": ["A", "A", "B"], "etiket": ["0", "1", "0"]})
    assert alakali_sorgular(e) == {"A"}
