"""olcum/etiket_hazirla.py: kör aday üretimi ve parçalama (modelsiz, küçük elle kurulmuş veri)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

KOK = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def eh():
    spec = importlib.util.spec_from_file_location("_etiket_hazirla", KOK / "olcum" / "etiket_hazirla.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def _kaynak(kaynaklar, sorgu_idleri, n=12):
    """Her kaynak için farklı sıralı n ürünlük liste: [[urun_id, sira, puan], ...]."""
    sistemler = {}
    for j, a in enumerate(kaynaklar):
        sistemler[a] = {}
        for k, sid in enumerate(sorgu_idleri):
            ids = [100 * (k + 1) + ((i + j * 3) % n) for i in range(n)]
            sistemler[a][sid] = [[u, s + 1, 1.0 / (s + 1)] for s, u in enumerate(ids)]
    return sistemler


def _urun(sorgu_idleri, n=12):
    idler = [100 * (k + 1) + i for k in range(len(sorgu_idleri)) for i in range(n)]
    return pd.DataFrame({
        "urun_id": idler,
        "baslik": [f"urun {u}" for u in idler],
        "kategori_yolu": "A > B",
        "marka": "Marka",
        "renk": "siyah",
        "cinsiyet": "Kadın",
    }).set_index("urun_id")


def _sorgular(idler):
    return pd.DataFrame({"sorgu_id": idler, "sorgu": [f"sorgu {s}" for s in idler], "beklenen": "2"})


def test_aday_kumesi_rrf_ile_ayni(eh):
    from olcum.ltr_ozellik import KAYNAKLAR, RRF_K
    from olcum.tarama import rrf_listesi
    idler = ["S1", "S2"]
    kaynak = _kaynak(KAYNAKLAR, idler)
    df = eh.adaylari_hazirla(_sorgular(idler), kaynak, _urun(idler), 7, 42)
    for sid in idler:
        beklenen = rrf_listesi([kaynak[a][sid] for a in KAYNAKLAR], RRF_K)[:7]
        verilen = list(df.loc[df["sorgu_id"] == sid, "urun_id"])
        assert set(verilen) == set(beklenen)
        assert len(verilen) == 7
    assert len(df) == 14


def test_ayni_tohum_ayni_sira_ve_sorgu_bazli(eh):
    from olcum.ltr_ozellik import KAYNAKLAR
    idler = ["S1", "S2", "S3"]
    kaynak, urun, sorgu = _kaynak(KAYNAKLAR, idler), _urun(idler), _sorgular(idler)
    a = eh.adaylari_hazirla(sorgu, kaynak, urun, 10, 7)
    b = eh.adaylari_hazirla(sorgu, kaynak, urun, 10, 7)
    assert list(a["urun_id"]) == list(b["urun_id"])
    # bir sorgunun satırları ardışık
    assert list(dict.fromkeys(a["sorgu_id"])) == idler
    assert (a["sorgu_id"] != a["sorgu_id"].shift()).sum() == len(idler)
    # sorguyu tek başına çalıştırmak aynı sırayı verir (karıştırma sorgu bazlı)
    tek = eh.adaylari_hazirla(sorgu[sorgu["sorgu_id"] == "S2"], kaynak, urun, 10, 7)
    assert list(tek["urun_id"]) == list(a.loc[a["sorgu_id"] == "S2", "urun_id"])
    # farklı tohum farklı sıra verir
    c = eh.adaylari_hazirla(sorgu, kaynak, urun, 10, 8)
    assert list(c["urun_id"]) != list(a["urun_id"])


def test_sutunlar_ve_bos_etiket(eh):
    from olcum.ltr_ozellik import KAYNAKLAR
    idler = ["S1"]
    df = eh.adaylari_hazirla(_sorgular(idler), _kaynak(KAYNAKLAR, idler), _urun(idler), 5, 42)
    assert list(df.columns) == ["sorgu_id", "sorgu", "beklenen", "urun_id", "baslik", "kategori_yolu",
                                "marka", "renk", "cinsiyet", "etiket", "not"]
    assert (df["etiket"] == "").all() and (df["not"] == "").all()
    for yasak in ("sira", "puan", "kaynak", "rrf_sira"):
        assert yasak not in df.columns


def test_eksik_urun_alani_bos_string(eh):
    from olcum.ltr_ozellik import KAYNAKLAR
    idler = ["S1"]
    urun = _urun(idler).astype({"renk": object, "marka": object})
    urun["renk"] = np.nan
    urun["marka"] = None
    df = eh.adaylari_hazirla(_sorgular(idler), _kaynak(KAYNAKLAR, idler), urun, 5, 42)
    assert (df["renk"] == "").all()
    assert (df["marka"] == "").all()
    assert (df["baslik"] != "").all()


def test_parcalara_bol(eh):
    df = pd.DataFrame({"sorgu_id": ["A", "A", "B", "C", "C", "C", "D", "E", "E"], "urun_id": range(9)})
    parcalar = eh.parcalara_bol(df, 2)
    assert len(parcalar) == 3
    assert [sorted(set(p["sorgu_id"])) for p in parcalar] == [["A", "B"], ["C", "D"], ["E"]]
    assert sum(len(p) for p in parcalar) == len(df)
    gorulen = [s for p in parcalar for s in set(p["sorgu_id"])]
    assert len(gorulen) == len(set(gorulen))  # hiçbir sorgu iki parçada değil
    assert sorted(pd.concat(parcalar)["urun_id"]) == list(range(9))
