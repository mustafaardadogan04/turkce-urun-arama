"""Hat profilleri (tr.yaml) ve puan ortalaması için modelsiz testler."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arama.ayar import ayar_yukle  # noqa: E402
from arama.birlestir import puan_ortalamasi  # noqa: E402
from olcum.topluluk import ortalama_birlestir  # noqa: E402


def test_puan_ortalamasi_min_max():
    o = puan_ortalamasi({"a": [0.0, 0.5, 1.0], "b": [10.0, 30.0, 20.0]})
    # a -> [0, .5, 1]; b -> [0, 1, .5]; ortalama
    assert np.allclose(o, [0.0, 0.75, 0.75])


def test_puan_ortalamasi_sabit_ve_tek_aday():
    assert np.allclose(puan_ortalamasi({"a": [0.7, 0.7, 0.7]}), [0.0, 0.0, 0.0])  # sabit puan -> 0
    assert np.allclose(puan_ortalamasi({"a": [0.3], "b": [0.9]}), [0.0])


def test_puan_ortalamasi_olcum_betigiyle_ayni():
    # olcum/topluluk.py ortalama_birlestir ile aynı sıralama (tarama sonuçlarının hatta taşındığının güvencesi)
    ytu = {10: 0.91, 11: 0.20, 12: 0.55, 13: 0.55}
    bge = {10: 0.30, 11: 0.80, 12: 0.60, 13: 0.10}
    liste = lambda p: [(u, i, v) for i, (u, v) in enumerate(sorted(p.items(), key=lambda x: -x[1]), start=1)]
    beklenen = [u for u, _, _ in ortalama_birlestir([liste(ytu), liste(bge)])]
    idler = list(ytu)
    o = puan_ortalamasi({"ytu": [ytu[u] for u in idler], "bge": [bge[u] for u in idler]})
    siralama = [idler[i] for i in np.argsort(-o, kind="stable")]
    assert siralama == beklenen


def test_profiller_gecerli_modellere_isaret_eder():
    ayar = ayar_yukle("tr")
    assert ayar["profil"] in ayar["profiller"]
    for ad, p in ayar["profiller"].items():
        assert p["vektor_modelleri"], ad
        assert p["siralayicilar"], ad
        for m in p["vektor_modelleri"]:
            assert m in ayar["vektor"]["modeller"], (ad, m)
        for m in p["siralayicilar"]:
            assert m in ayar["yeniden_siralama"]["modeller"], (ad, m)
        if len(p["siralayicilar"]) > 1:
            assert p.get("siralayici_birlestirme") == "ortalama", ad


def test_hafif_profil_eski_hat_gibi():
    # "hafif" profil, profilsiz eski hattın ayarlarıyla aynı: tek vektör modeli ve tek sıralayıcı
    ayar = ayar_yukle("tr")
    p = ayar["profiller"]["hafif"]
    assert p["vektor_modelleri"] == [ayar["hibrit"]["vektor_modeli"]]
    assert p["siralayicilar"] == [ayar["yeniden_siralama"]["model"]]


def test_varsayilan_profil_orta_ltr():
    # 2026-11-12 kararı: varsayılan "orta_ltr" (orta + öğrenen sıralama); değişirse rehber ve DURUM güncellenmeli
    assert ayar_yukle("tr")["profil"] == "orta_ltr"
