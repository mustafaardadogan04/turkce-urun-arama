"""--ek / --sorgular seçenekleri: etiketsiz_bul akışı (modelsiz) ve dört betiğin komut satırı arayüzü."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

KOK = Path(__file__).resolve().parent.parent
BETIKLER = ["aday_havuzu", "rerank_onbellek", "etiketsiz_bul", "ltr_ozellik"]


def _yukle(ad):
    spec = importlib.util.spec_from_file_location(f"_ek_{ad}", KOK / "olcum" / f"{ad}.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def _yaz(yol, satirlar, sutunlar=("sorgu_id", "urun_id", "etiket")):
    pd.DataFrame(satirlar, columns=list(sutunlar)).to_csv(yol, index=False, encoding="utf-8-sig")


@pytest.fixture
def eb(tmp_path, monkeypatch):
    modul = _yukle("etiketsiz_bul")
    monkeypatch.setattr(modul, "OLCUM", tmp_path)
    return modul


def test_ek_ile_bul_etiket_dosyasi_yokken_bos_sayar(eb, tmp_path):
    _yaz(tmp_path / "aday_havuzu_yeni.csv", [("Y001", "1", ""), ("Y001", "2", "")], ("sorgu_id", "urun_id", "etiket"))
    _yaz(tmp_path / "yeni_etiketler_yeni.csv", [("Y001", "1", "2")])
    eb.bul("_yeni")
    cikti = pd.read_csv(tmp_path / "yeni_etiketsiz_yeni.csv", dtype=str)
    assert list(cikti["urun_id"]) == ["2"]
    assert not (tmp_path / "yeni_etiketsiz.csv").exists()


def test_ek_ile_birlestir_hedef_yokken_olusturur(eb, tmp_path):
    _yaz(tmp_path / "yeni_etiketler_yeni.csv", [("Y001", "1", "2"), ("Y001", "2", "0")])
    eb.birlestir("_yeni")
    sonuc = pd.read_csv(tmp_path / "etiketler_yeni.csv", dtype=str)
    assert len(sonuc) == 2 and list(sonuc.columns) == ["sorgu_id", "urun_id", "etiket"]
    assert not list(tmp_path.glob("*yedek*"))  # hedef yoktu: yedek yok
    # ikinci tur: hedef artık var, yedek alınır, çakışma hata verir
    _yaz(tmp_path / "yeni_etiketler_yeni.csv", [("Y002", "5", "1")])
    eb.birlestir("_yeni")
    assert len(pd.read_csv(tmp_path / "etiketler_yeni.csv")) == 3
    assert (tmp_path / "etiketler_yeni_yedek_oncesi.csv").exists()
    with pytest.raises(SystemExit):
        eb.birlestir("_yeni")  # aynı çift artık etiketler_yeni.csv'de


def test_ek_ile_birlestir_gecersiz_etiketi_reddeder(eb, tmp_path):
    _yaz(tmp_path / "yeni_etiketler_yeni.csv", [("Y001", "1", "3")])
    with pytest.raises(SystemExit):
        eb.birlestir("_yeni")
    assert not (tmp_path / "etiketler_yeni.csv").exists()


def test_ek_yokken_eski_dosya_adlari(eb, tmp_path):
    _yaz(tmp_path / "aday_havuzu.csv", [("K01", "1", ""), ("K01", "2", "")])
    _yaz(tmp_path / "etiketler.csv", [("K01", "1", "1")])
    eb.bul()
    assert list(pd.read_csv(tmp_path / "yeni_etiketsiz.csv", dtype=str)["urun_id"]) == ["2"]
    _yaz(tmp_path / "yeni_etiketler.csv", [("K01", "2", "2")])
    eb.birlestir()
    assert len(pd.read_csv(tmp_path / "etiketler.csv")) == 2
    assert (tmp_path / "etiketler_yedek_oncesi.csv").exists()


def test_ek_yokken_etiket_dosyasi_yoksa_hata(eb, tmp_path):
    _yaz(tmp_path / "aday_havuzu.csv", [("K01", "1", "")])
    with pytest.raises(FileNotFoundError):
        eb.bul()


@pytest.mark.parametrize("betik", BETIKLER)
def test_betik_yardiminda_ek_ve_sorgular(betik):
    ortam = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, str(KOK / "olcum" / f"{betik}.py"), "--help"],
                       capture_output=True, text=True, cwd=KOK, env=ortam, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "--ek" in r.stdout
    if betik != "etiketsiz_bul":
        assert "--sorgular" in r.stdout
