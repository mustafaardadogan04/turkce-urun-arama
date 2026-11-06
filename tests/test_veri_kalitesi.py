"""Gerçek ürün tablosu üzerinde değişmezler; hazirla_veri.py yeniden çalıştırıldığında sessiz veri hatalarını yakalar. Veri yoksa atlanır."""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))
from hazirla_veri import (  # noqa: E402
    ANA_RENKLER, ANNE_BEBEK_YOL_OGELERI, CINSIYETSIZ_YAPRAKLAR, COCUK_YOL_OGELERI,
    KANONIK_RENK_ADLARI, VARYANT_RENKLERI, baslik_harfi, cinsiyet_kelimeleri,
    cocuk_isareti, katla, unisex_kelimesi,
)

# VERI_PARQUET ortam degiskeni varsa o dosya, yoksa gercek tablo kullanilir
PARQUET = Path(os.environ.get("VERI_PARQUET", KOK / "Veri" / "Islenmis" / "urunler.parquet"))
KE = ["Kadın", "Erkek"]


@pytest.fixture(scope="module")
def df():
    if not PARQUET.exists():
        pytest.skip("urunler.parquet yok")
    return pd.read_parquet(PARQUET)


def _yok(df, maske, ad):
    assert not maske.any(), f"{ad}: {int(maske.sum())} ihlal; örnek: {list(df.loc[maske, 'baslik'].head(5))}"


def _yolda(df, kume):
    return df["kategori_yolu"].map(lambda y: isinstance(y, str) and bool(set(y.split(" > ")) & kume))


def test_urun_id_tekil(df):
    assert len(df) > 0 and df["urun_id"].is_unique


def test_cinsiyet_degerleri(df):
    gecersiz = ~df["cinsiyet"].isna() & ~df["cinsiyet"].isin(["Kadın", "Erkek", "Çocuk", "Unisex"])
    _yok(df, gecersiz, "geçersiz cinsiyet")


def test_fiyat_dolu_ve_pozitif(df):
    _yok(df, ~(df["fiyat"].notna() & (df["fiyat"] > 0)), "fiyat boş/<=0")


def test_cocuk_yolu_kadin_erkek_degil(df):
    _yok(df, _yolda(df, COCUK_YOL_OGELERI) & df["cinsiyet"].isin(KE), "çocuk yolunda Kadın/Erkek")


def test_anne_bebek_yolu_kadin_erkek_degil(df):
    _yok(df, _yolda(df, ANNE_BEBEK_YOL_OGELERI) & df["cinsiyet"].isin(KE), "anne-bebek yolunda Kadın/Erkek")


def test_unisex_baslik_kadin_erkek_degil(df):
    m = df["cinsiyet"].isin(KE) & df["baslik"].map(unisex_kelimesi) & ~df["baslik"].map(cocuk_isareti)
    _yok(df, m, "başlıkta unisex ama Kadın/Erkek")


def test_cinsiyetsiz_kategori_kadin_erkek_degil(df):
    kelime = df["baslik"].map(lambda b: any(cinsiyet_kelimeleri(b, True)))
    m = df["kategori"].isin(CINSIYETSIZ_YAPRAKLAR) & df["cinsiyet"].isin(KE) & ~kelime
    _yok(df, m, "cinsiyetsiz kategoride Kadın/Erkek")


def test_bos_kategori_az(df):
    bos = df["kategori"].isna() | (df["kategori"] == "")
    assert int(bos.sum()) <= 20, f"boş kategori: {int(bos.sum())}; örnek: {list(df.loc[bos, 'baslik'].head(5))}"


def test_varyant_grubu_dolu(df):
    bos = df["varyant_grubu"].isna() | (df["varyant_grubu"] == "")
    _yok(df, bos, "varyant_grubu boş")


# --- Yeni kalite degismezleri (baslik rengi, baslik/link temizligi, varyant anahtari) ---

def test_baslik_renk_kanonik(df):
    assert "baslik_renk" in df.columns
    gecerli = set(KANONIK_RENK_ADLARI) | {baslik_harfi(r) for r in ANA_RENKLER}
    dolu = df["baslik_renk"].dropna()
    assert set(dolu) <= gecerli, f"kanonik olmayan: {sorted(set(dolu) - gecerli)[:10]}"


def test_baslik_renkleri_tutarli(df):
    assert "baslik_renkleri" in df.columns
    listeler = df["baslik_renkleri"].map(lambda x: list(x) if x is not None and not isinstance(x, float) else None)
    assert listeler.notna().all(), "baslik_renkleri her satırda liste olmalı"
    uzunluk = listeler.map(len)
    dolu = df["baslik_renk"].notna()
    assert (uzunluk[dolu] == 1).all()
    assert (listeler[dolu].map(lambda l: l[0]) == df.loc[dolu, "baslik_renk"]).all()
    assert df.loc[uzunluk >= 2, "baslik_renk"].isna().all()


def test_baslik_kacis_artigi_yok(df):
    desen = r"&amp;|&quot;|&ccedil;|email\s*protected"
    m = df["baslik"].str.contains(desen, case=False, regex=True, na=False)
    _yok(df, m, "başlıkta HTML kaçışı / e-posta artığı")


def test_link_sorgu_yok(df):
    _yok(df, df["link"].str.contains("?", regex=False, na=False), "linkte '?'")


def test_varyant_anahtarinda_renk_yok(df):
    renkler = {katla(r) for r in VARYANT_RENKLERI} | {"renk", "renkli"}
    kelimeler = df["varyant_grubu"].map(
        lambda k: set(k.split("|", 1)[1].split()) if isinstance(k, str) and "|" in k else set())
    m = kelimeler.map(lambda k: bool(k & renkler))
    m &= ~df["varyant_grubu"].str.startswith("#urun|", na=False)
    _yok(df, m, "varyant anahtarının başlık kısmında renk kelimesi")
