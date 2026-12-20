"""olcum/dogrulama_kume.py: eğitimle aday çakışması, NaN sıfırlama, alt kümeler (modelsiz)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from olcum.dogrulama_kume import alt_kumeler, cakismayanlar, en_cok_ortak, ic_ice_alt_kumeler, nan_sifirla  # noqa: E402


def _df(sozluk):
    return pd.DataFrame([(s, u) for s, urunler in sozluk.items() for u in urunler], columns=["sorgu_id", "urun_id"])


def test_en_cok_ortak_kesisimsiz_kismi_ve_en_buyuk():
    egitim = _df({"E1": [1, 2, 3], "E2": [3, 4, 5, 6]})
    sinama = _df({"S1": [10, 11], "S2": [1, 2, 9], "S3": [3, 4, 5, 1]})
    sonuc = en_cok_ortak(sinama, egitim)
    assert sonuc == {"S1": 0, "S2": 2, "S3": 3}  # S3: E2 ile {3,4,5}, E1 ile {1,3}


def test_cakismayanlar_esit_olan_cikar():
    ortak = {"A": 9, "B": 10, "C": 11, "D": 0}
    assert cakismayanlar(ortak, 10) == {"A", "D"}


def test_nan_sifirla_girdiyi_degistirmez():
    girdi = {"rrf": {"A": 0.5, "B": np.nan}, "ltr": {"A": np.nan, "B": 0.2}}
    sonuc = nan_sifirla(girdi)
    assert sonuc == {"rrf": {"A": 0.5, "B": 0.0}, "ltr": {"A": 0.0, "B": 0.2}}
    assert np.isnan(girdi["rrf"]["B"]) and np.isnan(girdi["ltr"]["A"])


def test_alt_kumeler_sorgusuz_yalniz_tumu_ve_asil():
    k = alt_kumeler(["A", "B", "C"], {"B", "C", "Z"})
    assert list(k) == ["tümü", "asıl"]
    assert k["tümü"] == {"A", "B", "C"} and k["asıl"] == {"B", "C"}


def test_alt_kumeler_bolum_bos_kume_yok():
    sorgular = pd.DataFrame({
        "sorgu_id": ["A", "B", "C", "D"],
        "bolum": ["gelistirme", "kilitli", "kilitli", "gelistirme"],
        "yazan": ["kullanıcı", "kullanıcı", "Claude 1", "Claude 1"],
    })
    k = alt_kumeler(["A", "B", "C", "D"], {"B", "C"}, sorgular)
    assert k["asıl / kilitli"] == {"B", "C"}
    assert "asıl / gelistirme" not in k  # asıl ∩ gelistirme boş
    assert all(k.values())
    assert not any("yazan=" in ad for ad in k)  # yazan sütunu yok sayılır


# --- ic_ice_alt_kumeler ---
IDLER = [f"S{i:03d}" for i in range(40)]


def test_ic_ice_kucuk_buyugun_icinde():
    for alt in ic_ice_alt_kumeler(IDLER, [5, 10, 20], 4, 7):
        assert set(alt[5]) <= set(alt[10]) <= set(alt[20])


def test_ic_ice_boyutlar_ve_tekrar_sayisi():
    sonuc = ic_ice_alt_kumeler(IDLER, [5, 10, 20], 4, 7)
    assert len(sonuc) == 4
    for alt in sonuc:
        assert {n: len(v) for n, v in alt.items()} == {5: 5, 10: 10, 20: 20}
        assert len(set(alt[20])) == 20 and set(alt[20]) <= set(IDLER)


def test_ic_ice_belirlenimci_ve_tohuma_bagli():
    assert ic_ice_alt_kumeler(IDLER, [10], 3, 1) == ic_ice_alt_kumeler(IDLER, [10], 3, 1)
    assert ic_ice_alt_kumeler(IDLER, [10], 3, 1) != ic_ice_alt_kumeler(IDLER, [10], 3, 2)


def test_ic_ice_tam_boyut_tum_sorgular():
    for alt in ic_ice_alt_kumeler(IDLER, [len(IDLER)], 2, 0):
        assert sorted(alt[len(IDLER)]) == IDLER


def test_ic_ice_asan_boyut_hata():
    with pytest.raises(ValueError):
        ic_ice_alt_kumeler(IDLER, [41], 1, 0)


def test_ic_ice_girdi_sirasindan_bagimsiz():
    tersi = list(reversed(IDLER))
    assert ic_ice_alt_kumeler(IDLER, [5, 15], 3, 9) == ic_ice_alt_kumeler(tersi, [5, 15], 3, 9)
