"""Hatta öğrenen sıralama (orta_ltr): uyarlama, sıralama ve profil doğrulama (modelsiz)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arama.ayar import PROJE_KOKU, ayar_yukle, yol  # noqa: E402
from arama.ltr import (  # noqa: E402
    HAT_SORGU_ID, KAYNAKLAR, LtrModeli, hat_kaynaklari, hat_ozellik_tablosu, ltr_ile_sirala, ltr_profil_dogrula,
    sorgu_ozellikleri,
)
from arama.sorgu_anlama import SorguAnlayici, aile_haritasi  # noqa: E402


@pytest.fixture(scope="module")
def girdi():
    ayar = ayar_yukle("tr")
    urun = pd.DataFrame({
        "urun_id": [1, 2, 3, 4], "baslik_temiz": ["spor ayakkabı", "koşu ayakkabısı", "çanta", "siyah bot"],
        "kategori": ["Sneaker", "Koşu Ayakkabısı", "Çanta", "Bot"], "kategori_yolu": ["a > b", "a > b", "c", "d"],
        "marka": ["Nike", "Adidas", "Zara", "Puma"], "cinsiyet": ["Erkek", "Unisex", None, "Erkek"],
        "fiyat": [100.0, 200.0, 50.0, 300.0], "yorum_sayisi": [10, 0, 5, 7], "guvenilir_puan": [4.5, 4.0, 3.0, 3.5],
        "renk": ["Siyah", "Beyaz", None, "Siyah"],
    }).set_index("urun_id")
    anlayici = SorguAnlayici(ayar["sorgu_anlama"])
    aileler = aile_haritasi(ayar["sorgu_anlama"]["tur_koruma"]["kategori_aileleri"])
    # hat biçimi: sira / urun_id / <kaynak>_puani tabloları
    bm25 = pd.DataFrame({"sira": [1, 2, 3], "urun_id": [3, 1, 2], "bm25_puani": [9.0, 5.5, 2.0]})
    vektor = {
        "vektor_trendyol": pd.DataFrame({"sira": [1, 2, 3], "urun_id": [1, 2, 4], "vektor_puani": [0.9, 0.8, 0.4]}),
        "vektor_ytu": pd.DataFrame({"sira": [1, 2], "urun_id": [2, 1], "vektor_puani": [0.7, 0.6]}),
    }
    # YTÜ sıralamasından çıkmış aday tablosu: rerank sırasında, onceki_sira RRF sırası
    ust = pd.DataFrame({"urun_id": [2, 1, 3, 4], "onceki_sira": [3, 1, 2, 4],
                        "rerank_puani": [0.9, 0.7, 0.4, 0.1], "sira": [1, 2, 3, 4]})
    return ayar, urun, anlayici, aileler, bm25, vektor, ust


def test_hat_uyarlamasi_olcum_biçimiyle_ayni_ozellikleri_uretir(girdi):
    _, urun, anlayici, aileler, bm25, vektor, ust = girdi
    tablo = hat_ozellik_tablosu("siyah ayakkabı", ust, bm25, vektor, urun, anlayici, aileler)
    # ölçüm biçimi: kaynak[a][sid] = [[urun_id, sira, puan], ...]
    olcum_kaynak = {
        "bm25_zeyrek": {"S": [[3, 1, 9.0], [1, 2, 5.5], [2, 3, 2.0]]},
        "vektor_trendyol": {"S": [[1, 1, 0.9], [2, 2, 0.8], [4, 3, 0.4]]},
        "vektor_ytu": {"S": [[2, 1, 0.7], [1, 2, 0.6]]},
    }
    assert set(olcum_kaynak) == set(KAYNAKLAR)
    aday = [1, 3, 2, 4]  # onceki_sira sırası
    beklenen = pd.DataFrame(sorgu_ozellikleri(
        "S", "siyah ayakkabı", aday, olcum_kaynak, {2: 0.9, 1: 0.7, 3: 0.4, 4: 0.1},
        urun=urun, anlayici=anlayici, aileler=aileler))
    beklenen["sorgu_id"] = HAT_SORGU_ID
    assert list(tablo["urun_id"]) == aday
    pd.testing.assert_frame_equal(tablo, beklenen)


def test_hat_kaynaklari_tekrarlari_atar_ve_python_tipi_verir():
    bm25 = pd.DataFrame({"sira": [1, 2], "urun_id": np.array([5, 5]), "bm25_puani": [1.0, 0.5]})
    v = pd.DataFrame({"sira": [1], "urun_id": [5], "vektor_puani": [0.3]})
    k = hat_kaynaklari(bm25, {"vektor_trendyol": v, "vektor_ytu": v})
    assert k["bm25_zeyrek"][HAT_SORGU_ID] == [[5, 1, 1.0]]
    assert type(k["bm25_zeyrek"][HAT_SORGU_ID][0][0]) is int


class SahteModel(LtrModeli):
    """Tek ağaç: x0 (ytu_rr_norm) <= 0.5 ise 0, değilse 1; gerisi eşit puan."""

    def __init__(self):
        agac = {"split_feature": 0, "threshold": 0.5, "decision_type": "<=", "default_left": True,
                "missing_type": "NaN", "left_child": {"leaf_value": 0.0}, "right_child": {"leaf_value": 1.0}}
        super().__init__(["ytu_rr_norm"], [[agac]])


def test_ltr_siralamasi_puana_gore_esitlikte_onceki_sira(girdi):
    ust = girdi[-1]
    tablo = pd.DataFrame({"urun_id": [1, 3, 2, 4], "ytu_rr_norm": [0.4, 0.2, 0.9, 0.6]})  # puanlar: 0, 0, 1, 1
    s = ltr_ile_sirala(ust, SahteModel(), tablo)
    # 1 puanlılar: urun 2 (onceki 3), urun 4 (onceki 4); 0 puanlılar: urun 1 (onceki 1), urun 3 (onceki 2)
    assert list(s["urun_id"]) == [2, 4, 1, 3]
    assert list(s["sira"]) == [1, 2, 3, 4]
    assert list(s["ltr_puani"]) == [1.0, 1.0, 0.0, 0.0]
    assert dict(zip(s["urun_id"], s["rerank_puani"])) == dict(zip(ust["urun_id"], ust["rerank_puani"]))
    assert "ltr_puani" not in ust.columns  # girdi değişmez


@pytest.mark.parametrize("vektorler, siralayicilar, kok", [
    (["ytu"], ["ytu"], "zeyrek"),
    (["trendyol"], ["ytu"], "zeyrek"),
    (["trendyol", "ytu"], ["ytu", "bge"], "zeyrek"),
    (["trendyol", "ytu"], ["bge"], "zeyrek"),
    (["trendyol", "ytu"], ["ytu"], "snowball"),
])
def test_ltr_profil_dogrulama_hata(vektorler, siralayicilar, kok):
    with pytest.raises(ValueError):
        ltr_profil_dogrula("p", vektorler, siralayicilar, kok)


def test_ltr_profil_dogrulama_gecerli():
    ltr_profil_dogrula("p", ["trendyol", "ytu"], ["ytu"], "zeyrek")


def test_orta_ltr_profili_ayarda_ve_varsayilan():
    ayar = ayar_yukle("tr")
    p = ayar["profiller"]["orta_ltr"]
    ltr_profil_dogrula("orta_ltr", p["vektor_modelleri"], p["siralayicilar"], ayar["metin"]["kok_bulma"])
    assert yol(ayar, f"{p['ltr']}_model") == PROJE_KOKU / "Veri/Modeller/ltr_a/model.json"
    assert ayar["profil"] == "orta_ltr"
    assert "ltr" not in ayar["profiller"]["orta"]
