"""Metin hazırlama: küçük harf, normalleştirme, kök bulma, parçalama."""
import contextlib
import io
import logging
import os
import re
import unicodedata
import warnings
from functools import lru_cache

import pandas as pd

# Temkinli liste: ürün kelimeleri (adet, set, li, lı vb.) bilerek yok
GEREKSIZ_KELIMELER = {
    "ve", "ile", "için", "icin", "bir", "bu", "şu", "o", "da", "de", "ki",
    "mi", "mı", "mu", "mü", "çok", "en", "gibi", "olan", "veya", "ya", "ama",
    "fakat", "daha", "her", "hiç", "ne", "kadar", "sonra", "önce", "ise",
    "şey", "şeyler", "bana", "benim",
}

# İngilizce için küçük liste; "with" ve sayı kelimeleri bilerek yok
GEREKSIZ_KELIMELER_EN = {
    "a", "an", "the", "and", "or", "of", "for", "to", "in", "on", "at", "by",
    "from", "is", "are", "this", "that", "it",
}

HARF = "a-zçğıöşüâî"
RAKAM_HARF = re.compile(rf"(?<=[0-9])(?=[{HARF}])|(?<=[{HARF}])(?=[0-9])")
HARF_DISI = re.compile(rf"[^0-9{HARF}]+")
HARF_EN = "a-z"
RAKAM_HARF_EN = re.compile(rf"(?<=[0-9])(?=[{HARF_EN}])|(?<=[{HARF_EN}])(?=[0-9])")
HARF_DISI_EN = re.compile(rf"[^0-9{HARF_EN}]+")

KATLA_TABLO = str.maketrans("çğıöşüâî", "cgiosuai")
KOK_YONTEMLERI = ("yok", "snowball", "zeyrek", "snowball_en")
EN_KISA_KOK = 3  # bundan kısa veya rakamlı kelimeler köke indirilmez

# Pahalı nesneler ilk kullanımda bir kez kurulur
_snowball = None
_snowball_en = None
_zeyrek = None
_zeyrek_hata_sayisi = 0


def tr_kucuk(s):
    """Türkçe uyumlu küçük harf: 'I' -> 'ı', 'İ' -> 'i'. Boş değer -> ''."""
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    return str(s).replace("I", "ı").replace("İ", "i").lower()


def katla(s):
    """Türkçe karakterleri ASCII karşılığına çevirir (ç->c, ı->i ...)."""
    return s.translate(KATLA_TABLO)


def en_kucuk(s):
    """İngilizce küçük harf: aksanlar atılır (décor -> decor). Boş değer -> ''."""
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    ayrik = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in ayrik if not unicodedata.combining(c)).lower()


def normallestir(metin, rakam_harf_ayir=True, dil="tr"):
    """Küçük harf, rakam-harf ayırma, harf/rakam dışını boşluğa çevirme. dil: tr | en."""
    if dil == "en":
        m = en_kucuk(metin)
        if rakam_harf_ayir:
            m = RAKAM_HARF_EN.sub(" ", m)
        return " ".join(HARF_DISI_EN.sub(" ", m).split())
    m = tr_kucuk(metin)
    if rakam_harf_ayir:
        m = RAKAM_HARF.sub(" ", m)
    return " ".join(HARF_DISI.sub(" ", m).split())


def _snowball_en_kok(kelime):
    global _snowball_en
    if _snowball_en is None:
        import snowballstemmer  # tembel içe aktarma
        _snowball_en = snowballstemmer.stemmer("english")
    return _snowball_en.stemWord(kelime)


def _snowball_kok(kelime):
    global _snowball
    if _snowball is None:
        import snowballstemmer  # tembel içe aktarma
        _snowball = snowballstemmer.stemmer("turkish")
    return _snowball.stemWord(kelime)


_SESLI = set("aeıioöuüâî")
_YUMUSAMA = {"ğ": "k", "b": "p", "c": "ç", "d": "t"}


_zeyrek_yamali = False


def _zeyrek_yamala():
    """Zeyrek'in ortak küme değiştirme hatasını giderir (bir kez uygulanır).

    RuleBasedAnalyzer.advance path.phonetic_attributes kümesini yerinde değiştirir; bu küme sözlük
    kökü ve önbellekli calculate_phonetic_attributes sonucuyla ortak olduğundan sonraki çözümlemeler bozulur.
    """
    global _zeyrek_yamali
    if _zeyrek_yamali:
        return
    from zeyrek import morphotactics, rulebasedanalyzer

    def _oku(self):
        return set(self._fonetik)  # okuyan kopya alır, ortak küme değişmez

    def _yaz(self, deger):
        self._fonetik = deger

    morphotactics.SearchPath.phonetic_attributes = property(_oku, _yaz)

    asil = morphotactics.calculate_phonetic_attributes

    def _kopyali(*args, **kwargs):
        return set(asil(*args, **kwargs))

    morphotactics.calculate_phonetic_attributes = _kopyali
    rulebasedanalyzer.calculate_phonetic_attributes = _kopyali
    _zeyrek_yamali = True


def _zeyrek_kurulum():
    """Zeyrek'i tembel kurar; 'APPENDING RESULT' günlük satırlarını ve kurulum çıktısını susturur."""
    global _zeyrek
    if _zeyrek is None:
        import zeyrek  # tembel içe aktarma
        _zeyrek_yamala()
        # Bu satırlar logger.warning ile basılıyor; ilgili logger'ları ERROR'a çek
        for ad in ("zeyrek", "zeyrek.rulebasedanalyzer", "zeyrek.morphology"):
            logging.getLogger(ad).setLevel(logging.ERROR)
        with contextlib.redirect_stdout(io.StringIO()):
            _zeyrek = zeyrek.MorphAnalyzer()  # kurulumu yavaş, bir kez yapılır
    return _zeyrek


def _arama_govdesi(ayrisma, kelime):
    """Tek bir zeyrek ayrışmasından arama gövdesi: son yüzeyli türetme ekine kadar olan kısım.

    Çekim ekleri (çoğul, iyelik, hal) atılır; türetme ekleri (-lık, -cı, -ecek, -ken ...) korunur.
    Yüzeyli türetme yoksa sözlük biçimi (lemma) döner. Özel isim ayrışması None verir.
    """
    bicim = ayrisma.formatted  # örn. "[kulak:Noun] kulak:Noun+A3sg|lığ:Ness→Noun+A3sg+ı:Acc"
    baslik, _, govde = bicim.partition("] ")
    if "Prop" in baslik:
        return None
    # zeyrek tanımadığı kelimeler için lemma olarak "Unk" döndürür; kelime olduğu gibi kalmalı
    if "Unk" in baslik or tr_kucuk(ayrisma.lemma) == "unk" or str(ayrisma.pos).lower() == "unk":
        return None
    # "|" türetme sınırı: ilk parça kök+çekimler, sonrakiler "ek:Tür→POS+çekimler" ile başlar
    parcalar = [p.split("+") for p in govde.split("|")]
    son = 0  # yüzeyli son türetme parçasının indeksi
    for i in range(1, len(parcalar)):
        yuzey, ayirac, _ = parcalar[i][0].partition(":")
        if ayirac and yuzey:  # "Zero→Verb" gibi yüzeysiz türetmeler sayılmaz
            son = i
    if son == 0:
        return tr_kucuk(ayrisma.lemma)
    govde_metni = ""
    for i in range(son + 1):
        for ek in parcalar[i][: (1 if i == son else None)]:
            yuzey, ayirac, _ = ek.partition(":")
            if ayirac:
                govde_metni += yuzey
    govde_metni = tr_kucuk(govde_metni)
    # Sesli ile başlayan çekim eki kesildiyse yumuşayan ünsüzü geri al (kulaklığ -> kulaklık)
    kalan = tr_kucuk(kelime)[len(govde_metni):]
    if kalan and kalan[0] in _SESLI and govde_metni[-1:] in _YUMUSAMA:
        govde_metni = govde_metni[:-1] + _YUMUSAMA[govde_metni[-1]]
    return govde_metni


def _zeyrek_kok(kelime):
    """Çekim eklerini atan, türetme eklerini koruyan kök: özel isimsiz ayrışmaların en uzun gövdesi."""
    try:
        analiz = _zeyrek_kurulum()
        with contextlib.redirect_stdout(io.StringIO()):
            sonuc = analiz.analyze(kelime)
        adaylar = []
        for ayrismalar in sonuc:  # analyze: kelime başına Parse listesi
            for ayrisma in ayrismalar:
                govde = _arama_govdesi(ayrisma, kelime)
                if govde and govde not in adaylar:
                    adaylar.append(govde)
    except Exception as hata:
        # Sessizce yutulursa zeyrek hiç kök bulmaz ve fark edilmez; ilk hatada uyar.
        global _zeyrek_hata_sayisi
        _zeyrek_hata_sayisi += 1
        if _zeyrek_hata_sayisi == 1:
            warnings.warn(f"zeyrek '{kelime}' için hata verdi, kelime olduğu gibi bırakıldı: {hata!r}. "
                          "Eksik NLTK verisi istiyorsa: python -m nltk.downloader punkt punkt_tab",
                          stacklevel=2)
        return kelime
    if not adaylar:
        return kelime
    # En uzun gövde; eşitlikte kelimenin öneki olan, sonra ortak öneği uzun olan, sonra metin sırası (belirli sonuç)
    return max(adaylar, key=lambda g: (len(g), kelime.startswith(g),
                                       len(os.path.commonprefix([g, kelime])), g))


@lru_cache(maxsize=None)
def zeyrek_taniyor_mu(kelime):
    """Zeyrek kelimeyi geçerli (bilinen, özel isim olmayan) bir Türkçe kelime olarak çözümlüyor mu?"""
    if len(kelime) < EN_KISA_KOK or any(c.isdigit() for c in kelime):
        return False
    try:
        analiz = _zeyrek_kurulum()
        with contextlib.redirect_stdout(io.StringIO()):
            sonuc = analiz.analyze(kelime)
        for ayrismalar in sonuc:
            for ayrisma in ayrismalar:
                baslik = ayrisma.formatted.partition("] ")[0]
                if ("Unk" in baslik or "Prop" in baslik
                        or tr_kucuk(ayrisma.lemma) == "unk" or str(ayrisma.pos).lower() == "unk"):
                    continue
                return True
    except Exception as hata:
        global _zeyrek_hata_sayisi
        _zeyrek_hata_sayisi += 1
        if _zeyrek_hata_sayisi == 1:
            warnings.warn(f"zeyrek '{kelime}' için hata verdi, kelime tanınmıyor sayıldı: {hata!r}.",
                          stacklevel=2)
    return False


@lru_cache(maxsize=None)
def kok_bul(kelime, yontem):
    """Kelimenin kökünü verir. yontem: yok | snowball | zeyrek | snowball_en."""
    if yontem not in KOK_YONTEMLERI:
        raise ValueError(f"Bilinmeyen kök bulma yöntemi: {yontem!r} (yok | snowball | zeyrek | snowball_en)")
    if yontem == "yok":
        return kelime
    if len(kelime) < EN_KISA_KOK or any(c.isdigit() for c in kelime):
        return kelime
    if yontem == "snowball":
        return _snowball_kok(kelime)
    if yontem == "snowball_en":
        return _snowball_en_kok(kelime)
    return _zeyrek_kok(kelime)


def kelimeler_ham(metin, ayar_metin):
    """Normalleştirilmiş kelimeler; gereksiz kelime atma ve kök bulma YOK (yazım sözlüğü için)."""
    return normallestir(metin, ayar_metin.get("rakam_harf_ayir", True), ayar_metin.get("dil", "tr")).split()


def parcala(metin, ayar_metin):
    """Metni kelime listesine çevirir (ayar['metin'] bölümüne göre)."""
    kelimeler = kelimeler_ham(metin, ayar_metin)
    if ayar_metin.get("gereksiz_kelimeleri_at", True):
        gereksiz = GEREKSIZ_KELIMELER_EN if ayar_metin.get("dil", "tr") == "en" else GEREKSIZ_KELIMELER
        kelimeler = [k for k in kelimeler if k not in gereksiz]
    yontem = ayar_metin.get("kok_bulma", "yok")
    if yontem != "yok":
        kelimeler = [kok_bul(k, yontem) for k in kelimeler]
    return kelimeler
