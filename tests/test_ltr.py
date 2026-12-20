"""arama/ltr.py: ağaç değerlendirici (LtrModeli) ve özellik çıkarımının isteğe bağlı bge/etiket davranışı (modelsiz)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arama.ayar import ayar_yukle  # noqa: E402
from arama.ltr import KAYNAKLAR, LtrModeli  # noqa: E402
from arama.sorgu_anlama import SorguAnlayici  # noqa: E402


def yaprak(v):
    return {"leaf_value": v}


def dugum(ozellik, esik, sol, sag, tur="NaN", varsayilan_sol=True):
    return {"split_feature": ozellik, "threshold": esik, "decision_type": "<=", "default_left": varsayilan_sol,
            "missing_type": tur, "left_child": sol, "right_child": sag}


def model(*tohumlar, ozellikler=("a", "b")):
    return LtrModeli(list(ozellikler), [list(t) for t in tohumlar])


def puan(m, **sutunlar):
    return m.puanla(pd.DataFrame(sutunlar)).tolist()


def test_normal_karsilastirma_ve_esik_esitligi_sola():
    m = model([dugum(0, 5.0, yaprak(1.0), yaprak(2.0))])
    assert puan(m, a=[4.9, 5.0, 5.1], b=[0, 0, 0]) == [1.0, 1.0, 2.0]


def test_ic_ice_agac_ve_agac_toplami():
    ic = dugum(1, 0.5, yaprak(10.0), yaprak(20.0))
    m = model([dugum(0, 1.0, ic, yaprak(30.0)), dugum(1, 0.0, yaprak(0.5), yaprak(0.25))])
    # satır 1: a<=1 -> ic: b<=0.5 -> 10; ikinci ağaç b<=0 -> 0.5; satır 2: b=1 -> 20 + 0.25; satır 3: a>1 -> 30 + 0.25
    assert puan(m, a=[0, 1, 2], b=[0, 1, 1]) == [10.5, 20.25, 30.25]


@pytest.mark.parametrize("sol_mu", [True, False])
def test_nan_missing_nan_default_yonune(sol_mu):
    m = model([dugum(0, 5.0, yaprak(1.0), yaprak(2.0), "NaN", sol_mu)])
    assert puan(m, a=[np.nan], b=[0]) == [1.0 if sol_mu else 2.0]


@pytest.mark.parametrize("esik, beklenen", [(-1.0, 2.0), (1.0, 1.0)])
@pytest.mark.parametrize("sol_mu", [True, False])
def test_nan_missing_none_sifir_sayilir(esik, beklenen, sol_mu):
    # default_left yok sayılır: NaN -> 0.0; 0 <= -1 yanlış (sağ), 0 <= 1 doğru (sol)
    m = model([dugum(0, esik, yaprak(1.0), yaprak(2.0), "None", sol_mu)])
    assert puan(m, a=[np.nan], b=[0]) == [beklenen]


@pytest.mark.parametrize("sol_mu", [True, False])
def test_missing_zero_nan_ve_sifir_default_yonune(sol_mu):
    m = model([dugum(0, -5.0, yaprak(1.0), yaprak(2.0), "Zero", sol_mu)])
    hedef = 1.0 if sol_mu else 2.0
    # NaN ve sıfır (|x| <= 1e-35) default yönüne; 0 normalde > -5 olduğundan sağa giderdi
    assert puan(m, a=[np.nan, 0.0, 1e-36, -1e-36], b=[0] * 4) == [hedef] * 4
    # sıfır olmayan değerler karşılaştırılır
    assert puan(m, a=[-6.0, 0.1], b=[0, 0]) == [1.0, 2.0]


def test_tek_yaprakli_agac():
    m = model([yaprak(3.5)])
    assert puan(m, a=[1.0, 2.0], b=[0, 0]) == [3.5, 3.5]


def test_iki_tohumun_ortalamasi():
    t1 = [dugum(0, 0.0, yaprak(1.0), yaprak(3.0))]
    t2 = [yaprak(2.0), dugum(0, 0.0, yaprak(0.0), yaprak(1.0))]
    m = model(t1, t2)
    assert puan(m, a=[-1.0, 1.0], b=[0, 0]) == [1.5, 3.0]


def test_ozellik_ada_gore_secilir_sutun_sirasi_onemsiz():
    m = model([dugum(1, 5.0, yaprak(1.0), yaprak(2.0))])  # özellik indeksi 1 = "b"
    assert puan(m, b=[9.0, 1.0], a=[0.0, 0.0]) == [2.0, 1.0]
    assert puan(m, a=[0.0, 0.0], b=[9.0, 1.0], fazla=[7, 7]) == [2.0, 1.0]


def test_desteklenmeyen_karar_turu_hata():
    kotu = dugum(0, 1.0, yaprak(1.0), yaprak(2.0))
    kotu["decision_type"] = "=="
    with pytest.raises(ValueError):
        puan(model([kotu]), a=[0.0], b=[0.0])


def test_yukle_json_gidis_donus(tmp_path):
    agac = dugum(0, 5.0, yaprak(1.0), yaprak(2.0))
    dosya = tmp_path / "m.json"
    dosya.write_text(json.dumps({"surum": 1, "ozellikler": ["a", "b"], "tohumlar": [[agac]], "bilgi": {"x": 1}}), encoding="utf-8")
    m = LtrModeli.yukle(dosya)
    assert m.ozellikler == ["a", "b"] and m.bilgi == {"x": 1}
    assert puan(m, a=[1.0, 9.0], b=[0, 0]) == [1.0, 2.0]


# --- sorgu_ozellikleri: isteğe bağlı bge / etiket ---

@pytest.fixture(scope="module")
def ozellik_girdisi():
    from arama.ltr import sorgu_ozellikleri
    urun = pd.DataFrame({
        "urun_id": [1, 2, 3], "baslik_temiz": ["spor ayakkabı", "koşu ayakkabısı", "çanta"],
        "kategori": ["Ayakkabı", "Ayakkabı", "Çanta"], "kategori_yolu": ["a > b", "a > b", "c"],
        "marka": ["Nike", "Adidas", "Zara"], "cinsiyet": ["Erkek", "Unisex", None],
        "fiyat": [100.0, 200.0, 50.0], "yorum_sayisi": [10, 0, 5], "guvenilir_puan": [4.5, 4.0, 3.0],
    }).set_index("urun_id")
    kaynak = {a: {"S1": [[1, 1, 0.9], [2, 2, 0.8], [3, 3, 0.1]]} for a in KAYNAKLAR}
    ytu = {1: 0.9, 2: 0.5, 3: 0.1}
    anlayici = SorguAnlayici(ayar_yukle("tr")["sorgu_anlama"])
    return sorgu_ozellikleri, urun, kaynak, ytu, anlayici


def _hesapla(girdi, **ek):
    f, urun, kaynak, ytu, anlayici = girdi
    return pd.DataFrame(f("S1", "erkek ayakkabı", [1, 2, 3], kaynak, ytu, urun=urun, anlayici=anlayici, aileler={}, **ek))


def test_bge_yoksa_bge_sutunu_uretilmez(ozellik_girdisi):
    df = _hesapla(ozellik_girdisi, etiket={1: 2})
    assert not any(c.startswith("bge_rr") for c in df.columns)
    assert "ytu_rr" in df.columns and "etiket" in df.columns


def test_etiket_yoksa_etiket_sutunlari_uretilmez(ozellik_girdisi):
    df = _hesapla(ozellik_girdisi, bge={1: 0.3, 2: 0.2, 3: 0.1})
    assert "etiket" not in df.columns and "etiketli" not in df.columns
    assert list(df["bge_rr_sira"]) == [1, 2, 3]


def test_ikisi_de_verilince_sutun_sirasi_eski_gibi(ozellik_girdisi):
    df = _hesapla(ozellik_girdisi, bge={1: 0.3, 2: 0.2, 3: 0.1}, etiket={1: 2})
    sutunlar = list(df.columns)
    assert sutunlar[:4] == ["sorgu_id", "urun_id", "etiket", "etiketli"]
    assert sutunlar.index("ytu_rr_fark") + 1 == sutunlar.index("bge_rr")
    assert sutunlar.index("bge_rr_fark") + 1 == sutunlar.index("sorgu_kelime_sayisi")
    assert list(df["etiket"]) == [2, 0, 0] and list(df["etiketli"]) == [1, 0, 0]
