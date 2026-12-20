"""olcum/wands_ltr.py özellik fonksiyonu testleri (sahte veri, model yok)."""
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from olcum.wands_ltr import ortusme, ozellikler_sorgu, siralama_olcumu  # noqa: E402

AYAR_METIN = {"dil": "en", "kok_bulma": "yok", "gereksiz_kelimeleri_at": False, "rakam_harf_ayir": True}


def _urunler():
    return pd.DataFrame({
        "urun_id": [1, 2, 3],
        "baslik": ["wood bed frame", "metal lamp", "oak bed"],
        "urun_sinifi": ["Beds", "Lamps", "Beds"],
        "kategori_yolu": ["Furniture > Bedroom > Beds", "Decor > Lighting", None],
        "puan_sayisi": [9.0, float("nan"), 0.0],
        "ortalama_puan": [4.0, float("nan"), 5.0],
        "yorum_sayisi": [3.0, 1.0, float("nan")],
    }).set_index("urun_id")


def _sonuc(rerank=None):
    rrf = [[1, 1, 0.03], [2, 2, 0.02], [3, 3, 0.01], [9, 4, 0.005]]   # 9 ürün tablosunda yok
    return {
        "rrf3": {"Q": rrf},
        "bm25_snowball": {"Q": [[3, 1, 7.0], [1, 2, 5.0]]},
        "vektor_e5": {"Q": [[1, 1, 0.9], [3, 2, 0.8]]},
        "vektor_trendyol": {"Q": [[1, 1, 0.7]]},
        "rerank_bge_rrf3": {"Q": rerank if rerank is not None else
                            [[3, 1, 5.0], [1, 2, 3.0], [2, 3, 1.0], [9, 4, -1.0]]},
    }


def _tablo(**kw):
    return ozellikler_sorgu("Q", "bed frame", _sonuc(**kw), _urunler(), {1: 2, 3: 1}, AYAR_METIN).set_index("urun_id")


def test_sira_puan_ve_kaynaklar():
    t = _tablo()
    assert list(t.index) == [1, 2, 3, 9]
    assert t.loc[1, "rrf_sira"] == 1 and t.loc[3, "rrf_puani"] == 0.01
    assert t.loc[1, "kaynak_sayisi"] == 3 and t.loc[3, "kaynak_sayisi"] == 2 and t.loc[2, "kaynak_sayisi"] == 0
    assert t.loc[3, "bm25_sira"] == 1 and t.loc[3, "bm25_puan"] == 7.0
    assert t.loc[1, "e5_sira"] == 1 and t.loc[1, "trendyol_puan"] == 0.7
    assert math.isnan(t.loc[3, "trendyol_sira"]) and math.isnan(t.loc[2, "bm25_puan"])


def test_etiketler():
    t = _tablo()
    assert t.loc[1, "etiket"] == 2 and t.loc[1, "etiketli"] == 1
    assert t.loc[2, "etiket"] == 0 and t.loc[2, "etiketli"] == 0


def test_bge_ozellikleri():
    t = _tablo()
    assert t.loc[3, "bge_rr"] == 5.0 and t.loc[3, "bge_rr_sira"] == 1 and t.loc[9, "bge_rr_sira"] == 4
    assert t.loc[3, "bge_rr_norm"] == 1.0 and t.loc[9, "bge_rr_norm"] == 0.0
    assert t.loc[1, "bge_rr_norm"] == pytest.approx(4 / 6)
    assert t.loc[3, "bge_rr_fark"] == 0.0 and t.loc[9, "bge_rr_fark"] == 6.0


def test_bge_esit_puan_normu_sifir():
    t = _tablo(rerank=[[1, 1, 2.0], [2, 2, 2.0], [3, 3, 2.0], [9, 4, 2.0]])
    assert (t["bge_rr_norm"] == 0.0).all() and (t["bge_rr_fark"] == 0.0).all()


def test_eksik_rerank_adayi_hata():
    with pytest.raises(ValueError, match="listesinde 1 aday yok"):
        _tablo(rerank=[[1, 1, 3.0], [2, 2, 1.0], [3, 3, 0.5]])


def test_ortusme_ve_uyum():
    t = _tablo()
    assert t.loc[1, "baslik_ortusme"] == 1.0 and t.loc[3, "baslik_ortusme"] == 0.5
    assert t.loc[2, "baslik_ortusme"] == 0.0
    assert t.loc[3, "sinif_ortusme"] == 0.0   # "beds" kökü yok; "bed" ≠ "beds"
    assert t.loc[1, "sinif_ortusme"] == 0.0
    assert t.loc[1, "sorgu_kelime_sayisi"] == 2
    assert ortusme([], ["a"]) == 0.0 and ortusme(["a", "b"], ["a"]) == 0.5


def test_sinif_payi():
    t = _tablo()
    assert t.loc[1, "sinif_payi"] == 0.5 and t.loc[3, "sinif_payi"] == 0.5
    assert t.loc[2, "sinif_payi"] == 0.25
    assert t.loc[9, "sinif_payi"] == 0.0   # ürün tabloda yok -> boş sınıf


def test_urun_ozellikleri_nan():
    t = _tablo()
    assert t.loc[1, "log_puan_sayisi"] == pytest.approx(math.log1p(9)) and t.loc[1, "ortalama_puan"] == 4.0
    assert math.isnan(t.loc[2, "log_puan_sayisi"]) and math.isnan(t.loc[2, "ortalama_puan"])
    assert t.loc[3, "log_puan_sayisi"] == 0.0 and math.isnan(t.loc[3, "log_yorum_sayisi"])
    assert math.isnan(t.loc[9, "log_yorum_sayisi"])


def test_aday_siniri():
    t = ozellikler_sorgu("Q", "bed", _sonuc(), _urunler(), {}, AYAR_METIN, aday_sayisi=2)
    assert t["urun_id"].tolist() == [1, 2]


def test_siralama_olcumu_esitlikte_rrf_sirasi():
    g = pd.DataFrame({"urun_id": [1, 2, 3], "rrf_sira": [1, 2, 3]})
    o = siralama_olcumu(g, [0.0, 0.0, 0.0], {2: 2})
    assert o["p1"] == 0.0 and o["mrr10"] == 0.5   # eşitlikte 1, 2, 3 sırası
    o = siralama_olcumu(g, [0.0, 1.0, 0.0], {2: 2})
    assert o["p1"] == 1.0 and o["ndcg10"] == 1.0
