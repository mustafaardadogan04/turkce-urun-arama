"""Zeyrek çözümlemesinin çağrılar arası kararlılığı (ortak küme değişikliği hatası); modelsiz."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
pytest.importorskip("zeyrek")
from arama import metin  # noqa: E402
from arama.metin import _zeyrek_kok, _zeyrek_kurulum, kok_bul, zeyrek_taniyor_mu  # noqa: E402
from arama.yazim import YazimDuzeltici  # noqa: E402

KELIMELER = ["örtecek", "yanacak", "alınacak", "koyacak", "tutacak"]
SIRA_KELIMELERI = ["için", "sever", "geliyor", "çakar", "kağıtı", "yürüyüş", "yürüyüşü", "bardakla", "örtecek"]


def _cozum(kelime):
    sonuc = _zeyrek_kurulum().analyze(kelime)
    return {a.formatted for grup in sonuc for a in grup}


@pytest.mark.parametrize("kelime", KELIMELER)
def test_tekrarli_analiz_ayni(kelime):
    ilk = _cozum(kelime)
    assert ilk and not any("Unk" in c.partition("] ")[0] for c in ilk)
    assert _cozum(kelime) == ilk
    assert _cozum(kelime) == ilk


def test_onbellek_temizlenince_tanima_korunur():
    kok_bul.cache_clear()
    zeyrek_taniyor_mu.cache_clear()
    for k in ("örtecek", "yanacak"):
        kok_bul(k, "zeyrek")
    for k in ("örtecek", "yanacak"):
        assert zeyrek_taniyor_mu(k) is True


def test_sira_bagimsizligi():
    duz = {k: _zeyrek_kok(k) for k in SIRA_KELIMELERI}
    ters = {k: _zeyrek_kok(k) for k in reversed(SIRA_KELIMELERI)}
    assert duz == ters


def test_kabi_kap():
    assert _zeyrek_kok("kabı") == "kap"


def test_yazim_duzeltici_cekimli_fiili_degistirmez():
    ayar = {"acik": True, "guvenli_siklik": 10, "oneri_orani": 20, "en_az_uzunluk": 3}
    duzeltici = YazimDuzeltici({"örümcek": 50, "yanak": 50}, ayar, kok_yontemi="zeyrek")
    for k in ("örtecek", "yanacak"):
        assert duzeltici.duzelt(k)["duzeltilmis"] == k
