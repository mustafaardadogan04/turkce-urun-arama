"""Sorgu anlama: sorgudan fiyat, renk ve cinsiyet çıkarır; arama sonuçlarına filtre olarak uygular."""
import re

import pandas as pd

from arama.metin import katla, normallestir, tr_kucuk

# Birimsiz sayı ("en az 500", "800 üstü") yalnızca bu değerden büyükse fiyat sayılır: "iphone 15 üstü" gibi yanlışları önler
EN_KUCUK_BIRIMSIZ_FIYAT = 50

# Verideki renkler (küçük harf): ayar dışı/bozuk değerlere dokunmamak için "bilinen renk" yalnızca bunlardır
VARSAYILAN_BILINEN_RENKLER = {
    "siyah", "beyaz", "gri", "çok renkli", "pembe", "bej", "kahverengi", "mavi", "yeşil", "lacivert",
    "turuncu", "gümüş", "kırmızı", "sarı", "altın", "mor", "haki", "ekru", "bordo", "metalik",
    "turkuaz", "inox",
}

# ---- Fiyat kalıpları (katlanmış, yani ASCII'ye çevrilmiş küçük harfli metin üzerinde çalışır) ----
def _SAYI(ad):
    return rf"(?P<{ad}>\d{{1,3}}(?:\.\d{{3}})+|\d+(?:[.,]\d{{1,2}})?)(?!\d)"



_PARA = r"(?:\s*(?:tl|₺|lira|try)(?:['’]\w+)?(?!\w))"
_ON_PARA = r"(?:₺\s*)?"
_ARASI = r"(?:\s*(?:arasi|arasinda|araligi|araliginda)(?!\w))"
_UST = r"(?:ve\s+)?(?:ustu|ustunde|ustundeki|uzeri|uzerinde|uzerindeki|fazla|yukari|yukarisi)(?!\w)"
_ALT = r"(?:ve\s+)?(?:alti|altinda|altindaki|altina|kadar|az|asagi|asagisi)(?!\w)"
_ALT_BIRIMSIZ = {"alti", "altinda", "altindaki", "altina", "ustu", "ustunde", "ustundeki", "uzeri", "uzerinde", "uzerindeki"}

_ARALIK = re.compile(
    rf"(?<!\w){_ON_PARA}{_SAYI('s1')}(?P<p1>{_PARA})?\s*(?:ile|ila|-|–|—|~)\s*{_ON_PARA}{_SAYI('s2')}(?P<p2>{_PARA})?(?P<ara>{_ARASI})?"
)
_SONEKLI = re.compile(rf"(?<!\w){_ON_PARA}{_SAYI('s')}(?P<para>{_PARA})?\s*(?P<kalip>{_UST}|{_ALT})")
_ONEKLI = re.compile(
    rf"(?<!\w)(?P<kalip>en\s+fazla|en\s+cok|maksimum|max|azami|en\s+az|minimum|min|asgari)\s+{_ON_PARA}{_SAYI('s')}(?P<para>{_PARA})?"
)

_BIRIMLER = (
    "ml|l|lt|litre|cl|gb|tb|mb|kb|mah|k|inc|inch|in|cm|mm|m|metre|km|kg|gr|g|mg|w|watt|v|hz|khz|mhz|ghz|"
    "adet|li|lu|lik|luk|kisilik|parca|parcali|mp|fps|yas|ay|yil|numara|beden|derece|bar|cc|hp|kw|rpm|dpi|"
    "katli|gozlu|bolmeli|cekmeceli|raflı|rafli|kisi|saat|dk|dakika|sn|saniye|kalem|paket|cift"
)
_BIRIM_ARDINDAN = re.compile(rf"(?:\s*(?:{_BIRIMLER})(?![a-z0-9])|['’])")


def _sayi_coz(s):
    """'1.500' -> 1500.0, '12,5' -> 12.5."""
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
        return float(s.replace(".", ""))
    return float(s.replace(",", "."))


def _birim_geliyor(metin, konum):
    return _BIRIM_ARDINDAN.match(metin, konum) is not None


def fiyat_cikar(metin):
    """Sorgudan fiyat ifadesini ayırır -> (temiz_metin, fiyat_min, fiyat_max).

    Sayı yalnızca TL/₺/lira ile ya da altı/üstü/arası/en az/en fazla kalıbıyla ve ardından
    birim (ml, gb, mah ...) gelmiyorsa fiyat sayılır. Yalnızca "500 tl" gibi niteliksiz ifadeler fiyat sayılmaz.
    """
    metin = "" if metin is None else str(metin)
    kucuk = katla(tr_kucuk(metin))
    if len(kucuk) != len(metin):  # uzunluk korunmuyorsa konumlar orijinale taşınamaz; küçük metinde çalış
        metin = kucuk
    kalan = kucuk
    araliklar, alt, ust = [], [], []

    def al(m):
        nonlocal kalan
        araliklar.append(m.span())
        kalan = kalan[:m.start()] + " " * (m.end() - m.start()) + kalan[m.end():]

    # 1) "1000 ile 2000 tl arası", "1000-2000 tl"
    for m in list(_ARALIK.finditer(kalan)):
        para = m.group("p1") or m.group("p2")
        if not (para or m.group("ara")):
            continue
        if not para and (_birim_geliyor(kalan, m.end('s1')) or _birim_geliyor(kalan, m.end('s2'))):
            continue
        a, b = sorted((_sayi_coz(m.group('s1')), _sayi_coz(m.group('s2'))))
        if not para and a < EN_KUCUK_BIRIMSIZ_FIYAT:
            continue
        alt.append(a)
        ust.append(b)
        al(m)

    # 2) "500 tl altı", "2000 tl üstü", "500 tl'ye kadar"
    for m in list(_SONEKLI.finditer(kalan)):
        deger, kalip = _sayi_coz(m.group('s')), m.group("kalip")
        kalip_ilk = re.sub(r"^ve\s+", "", kalip)
        if not m.group("para"):  # parasız yalnızca altı/üstü/üzeri kalıpları, o da makul büyüklükte
            if kalip_ilk not in _ALT_BIRIMSIZ or deger < EN_KUCUK_BIRIMSIZ_FIYAT:
                continue
        if re.match(_UST, kalip):
            alt.append(deger)
        else:
            ust.append(deger)
        al(m)

    # 3) "en fazla 300 lira", "en az 500 tl"
    for m in list(_ONEKLI.finditer(kalan)):
        deger, kalip = _sayi_coz(m.group('s')), m.group("kalip")
        if not m.group("para"):
            if (kalip in ("max", "min") or deger < EN_KUCUK_BIRIMSIZ_FIYAT
                    or _birim_geliyor(kalan, m.end('s'))):
                continue
        if kalip.startswith(("en az", "min", "asgari")):
            alt.append(deger)
        else:
            ust.append(deger)
        al(m)

    if not araliklar:
        return metin, None, None
    parcalar, onceki = [], 0
    for bas, son in sorted(araliklar):
        parcalar.append(metin[onceki:bas])
        onceki = son
    parcalar.append(metin[onceki:])
    temiz = " ".join(" ".join(parcalar).split())
    return temiz, (max(alt) if alt else None), (min(ust) if ust else None)


# ---- Renk ve cinsiyet kelime eşleşmesi ----
# Kelimeye eklenebilen çekim ekleri (katlanmış): siyahı, beyazlar, kırmızılı, mavisi, pembeyi, kadınlara ...
_EK = re.compile(
    r"(?:l[iu]|s[iu])?(?:l[ae]r)?(?:in|un|n[ae]|n[iu]n|y[aeiu]|[dt][ae]n?|yl[ae]|l[ae]|[iuae])?"
)


def _kelime_eslesir(kelime, bicim):
    """Katlanmış kelime, katlanmış biçimin kendisi ya da kısa ekli hâli mi? ('grip', 'hakiki' eşleşmez)."""
    adaylar = [bicim]
    if bicim.endswith("k"):  # ünsüz yumuşaması: erkek -> erkeğe, çocuk -> çocuğu
        adaylar.append(bicim[:-1] + "g")
    for i, aday in enumerate(adaylar):
        if kelime.startswith(aday):
            ek = kelime[len(aday):]
            if i == 1 and not ek:
                continue
            if _EK.fullmatch(ek):
                return True
    return False


class SorguAnlayici:
    def __init__(self, ayar):
        self.ayar = ayar
        self.kesin = {ad: [katla(tr_kucuk(b)) for b in bicimler] for ad, bicimler in ayar["kesin_renkler"].items()}
        self.belirsiz = {b: katla(tr_kucuk(b)) for b in ayar["belirsiz_renkler"]}
        self.cinsiyet = {ad: [katla(tr_kucuk(b)) for b in bicimler] for ad, bicimler in ayar["cinsiyet"].items()}
        self.bilinen_renkler = (
            VARSAYILAN_BILINEN_RENKLER
            | {tr_kucuk(ad) for ad in ayar["kesin_renkler"]}
            | {tr_kucuk(b) for b in ayar["belirsiz_renkler"]}
        )
        self.aileler = aile_haritasi((ayar.get("tur_koruma") or {}).get("kategori_aileleri"))
        self.renk_kademesi = ayar.get("renk_kademesi", "kapali")
        if self.renk_kademesi not in RENK_KADEMELERI:
            raise ValueError(
                f"Geçersiz renk_kademesi: {self.renk_kademesi!r}; geçerli değerler: {', '.join(RENK_KADEMELERI)}")

    def fiyat_cikar(self, metin):
        return fiyat_cikar(metin)

    def nitelik_bul(self, metin):
        """-> (kesin_renkler, yumusak_renkler, cinsiyet, bulunanlar). Kelime bazlı; çekimli hâller bulunur."""
        return self._nitelik_tara(metin)[:4]

    def tur_sorgusu(self, model_metni):
        """Renk (kesin + yumuşak) ve cinsiyet kelimeleri çıkarılmış sorgu; tür kategorisini bulmak için kullanılır.

        Çıkarılacak kelime yoksa metin aynen döner; geriye kelime kalmazsa None (eski davranış).
        """
        kelimeler, atilan = self._nitelik_tara(model_metni)[4:]
        if not atilan:
            return model_metni
        kalan = [k for i, k in enumerate(kelimeler) if i not in atilan]
        return " ".join(kalan) if kalan else None

    def _nitelik_tara(self, metin):
        """-> (kesin, yumusak, cinsiyet, bulunanlar, kelimeler, atilan_indeksler)."""
        kelimeler = normallestir(metin).split()
        atilan = set()
        katli = [katla(k) for k in kelimeler]
        kesin, yumusak, bulunanlar = [], [], []
        cinsiyetler = []
        i = 0
        while i < len(kelimeler):
            k, kk = kelimeler[i], katli[i]
            # "erkek çocuk" / "erkek bebek": Çocuk (erkek kelimesi tek başına Erkek olurdu)
            cinsiyet = self._cinsiyet_bul(kk)
            if cinsiyet == "Erkek" and i + 1 < len(kelimeler) and self._cinsiyet_bul(katli[i + 1]) == "Çocuk":
                cinsiyetler.append("Çocuk")
                bulunanlar.append({"tur": "cinsiyet", "metin": f"{k} {kelimeler[i + 1]}"})
                atilan.update((i, i + 1))
                i += 2
                continue
            if cinsiyet:
                cinsiyetler.append(cinsiyet)
                bulunanlar.append({"tur": "cinsiyet", "metin": k})
                atilan.add(i)
            else:
                renk = next((ad for ad, bicimler in self.kesin.items()
                             if any(_kelime_eslesir(kk, b) for b in bicimler)), None)
                if renk:
                    if renk not in kesin:
                        kesin.append(renk)
                    bulunanlar.append({"tur": "renk", "metin": k})
                    atilan.add(i)
                else:
                    belirsiz = next((ad for ad, b in self.belirsiz.items() if _kelime_eslesir(kk, b)), None)
                    if belirsiz:
                        if belirsiz not in yumusak:
                            yumusak.append(belirsiz)
                        bulunanlar.append({"tur": "yumusak_renk", "metin": k})
                        atilan.add(i)
            i += 1
        tekil = set(cinsiyetler)
        return kesin, yumusak, (tekil.pop() if len(tekil) == 1 else None), bulunanlar, kelimeler, atilan

    def _cinsiyet_bul(self, katli_kelime):
        for ad, bicimler in self.cinsiyet.items():
            if any(_kelime_eslesir(katli_kelime, b) for b in bicimler):
                return ad
        return None

    def filtreler(self, fiyat_min, fiyat_max, kesin, yumusak, cinsiyet, bulunanlar, temiz_sorgu=""):
        """Filtre nesnesini kurar."""
        return {
            "temiz_sorgu": temiz_sorgu, "fiyat_min": fiyat_min, "fiyat_max": fiyat_max,
            "renk": kesin, "yumusak_renk": yumusak, "cinsiyet": cinsiyet, "bulunanlar": bulunanlar,
            "var": bool(fiyat_min is not None or fiyat_max is not None or kesin or cinsiyet),
        }

    def anla(self, sorgu):
        """Kolay kullanım: fiyatı çıkarır, temiz sorgudan nitelikleri bulur."""
        temiz, fmin, fmax = fiyat_cikar(sorgu)
        kesin, yumusak, cinsiyet, bulunanlar = self.nitelik_bul(temiz)
        return self.filtreler(fmin, fmax, kesin, yumusak, cinsiyet, bulunanlar, temiz)

    def filtre_uygula(self, sonuc_df, urunler, filtreler, kategoriler=None, gevset=False):
        return filtre_uygula(sonuc_df, urunler, filtreler, self.bilinen_renkler, kategoriler, gevset, self.aileler)

    def tur_kategorileri(self, birlesik_df, urunler):
        return tur_kategorileri(birlesik_df, urunler, self.ayar.get("tur_koruma") or {}, self.aileler)


def aile_haritasi(aileler):
    """{aile: [kategori, ...]} ayarından {tr_kucuk(kategori): aile} eşlemesi kurar (aile anahtarı tr_kucuk)."""
    return {tr_kucuk(k): tr_kucuk(aile) for aile, kategoriler in (aileler or {}).items() for k in kategoriler}


def _aileye_cevir(kategoriler, aileler):
    """Kategori serisini tr_kucuk ile normalize eder; ailesi olanı aile anahtarına çevirir (yoksa kendisi)."""
    kucuk = kategoriler.map(tr_kucuk)
    return kucuk.map(lambda k: aileler.get(k, k)) if aileler else kucuk


def tur_kategorileri(birlesik_df, urunler, ayar, aileler=None):
    """Filtresiz birleşik listenin baskın ürün türlerini (kategori ailesi kümesi) bulur.

    İlk `bakilan_ilk` ürünün kategorileri sayılır. En kalabalık kategorinin payı `baskin_pay` altındaysa
    sorgu belirsizdir -> None (tür koruması uygulanmaz). Aksi hâlde payı `en_az_pay` ve üstü olan
    kategorilerin (tr_kucuk ile normalize) kümesi döner. `aileler` (aile_haritasi çıktısı) verilirse paylar
    aile bazında hesaplanır ve küme aile anahtarlarından oluşur; verilmezse her kategori kendi ailesidir.
    """
    ayar = ayar or {}
    bakilan = int(ayar.get("bakilan_ilk", 30))
    en_az_pay = float(ayar.get("en_az_pay", 0.15))
    baskin_pay = float(ayar.get("baskin_pay", 0.40))
    if birlesik_df is None or birlesik_df.empty:
        return None
    if "urun_id" in urunler.columns:
        urunler = urunler.set_index("urun_id")
    idler = birlesik_df["urun_id"].head(bakilan).tolist()
    kategoriler = _aileye_cevir(urunler.reindex(idler)["kategori"], aileler)
    kategoriler = kategoriler[kategoriler != ""]  # kategorisi bilinmeyenler paya girmez
    if kategoriler.empty:
        return None
    paylar = kategoriler.value_counts() / len(kategoriler)
    if paylar.iloc[0] < baskin_pay:
        return None
    return set(paylar[paylar >= en_az_pay].index)


def _benzersiz_sayi(listeler):
    idler = set()
    for df in listeler:
        if df is not None and not df.empty:
            idler.update(df["urun_id"].tolist())
    return len(idler)


def gruplara_ayir(uyan_listeler, gevsek_uretici, en_az_sonuc):
    """Tam filtreli listeler yetersizse gevşek listelerden 'yakın' grubu ayırır.

    uyan_listeler: tam filtreyle süzülmüş listeler; gevsek_uretici: gevşek süzülmüş listeleri üreten işlev
    (yalnızca gerektiğinde çağrılır). Dönüş: (gevsetildi, yakin_listeler); yakın listeler, uyan grupta
    bulunmayan ürünleri içerir ve sira 1..n yeniden yazılır.
    """
    if _benzersiz_sayi(uyan_listeler) >= en_az_sonuc:
        return False, []
    uyan_idler = set()
    for df in uyan_listeler:
        if df is not None and not df.empty:
            uyan_idler.update(df["urun_id"].tolist())
    yakin = []
    for df in gevsek_uretici():
        df = df[~df["urun_id"].isin(uyan_idler)].reset_index(drop=True)
        if "sira" in df.columns:
            df["sira"] = range(1, len(df) + 1)
        yakin.append(df)
    return True, yakin


def filtre_uygula(sonuc_df, urunler, filtreler, bilinen_renkler=None, kategoriler=None, gevset=False, aileler=None):
    """Sonuç listesini süzer; sira 1..n yeniden yazılır.

    Fiyat sert; renkte boş, 'çok renkli', istenen ve bilinmeyen (bozuk) renkler kalır, başka bilinen renk elenir;
    cinsiyette boş ve unisex kalır. Belirsiz (yumuşak) renkler hiçbir zaman eleme yapmaz.
    kategoriler (küme, tr_kucuk) verilirse kategorisi kümede olmayan ürünler elenir; gevset=True renk ve
    cinsiyet filtrelerini atlar (fiyat ve kategori korunur). `aileler` verilirse kategori kontrolü ürünün
    ailesiyle yapılır; kategorisi boş ürünler elenmez (tür bilinmiyorsa eleme).
    """
    filtreler = filtreler or {}
    if sonuc_df is None or sonuc_df.empty or not (filtreler.get("var") or kategoriler is not None):
        return sonuc_df
    bilinen = bilinen_renkler if bilinen_renkler is not None else VARSAYILAN_BILINEN_RENKLER
    if "urun_id" in urunler.columns:
        urunler = urunler.set_index("urun_id")
    ozet = urunler.reindex(sonuc_df["urun_id"].tolist())
    tut = pd.Series(True, index=range(len(sonuc_df)))

    fmin, fmax = filtreler.get("fiyat_min"), filtreler.get("fiyat_max")
    if fmin is not None or fmax is not None:
        fiyat = pd.to_numeric(ozet["fiyat"], errors="coerce").reset_index(drop=True)
        tut &= fiyat.notna()
        if fmin is not None:
            tut &= fiyat >= fmin
        if fmax is not None:
            tut &= fiyat <= fmax

    istenen = {tr_kucuk(r) for r in filtreler.get("renk") or []}
    if istenen and not gevset:
        renk = ozet["renk"].map(tr_kucuk).reset_index(drop=True)
        uyar = (renk == "") | (renk == "çok renkli") | renk.isin(istenen) | ~renk.isin(bilinen)
        # Renk alanı ile başlık bazı ürünlerde çelişir (625 ürün): ikisinden biri uyuyorsa ürün elenmez
        if "baslik_renk" in ozet.columns:
            uyar |= ozet["baslik_renk"].map(tr_kucuk).reset_index(drop=True).isin(istenen)
        # Başlıkta birden çok renk geçen ürünler: istenen renk bunlardan biriyse ürün elenmez
        if "baslik_renkleri" in ozet.columns:
            uyar |= ozet["baslik_renkleri"].map(
                lambda l: bool({tr_kucuk(r) for r in _liste(l)} & istenen)).reset_index(drop=True)
        tut &= uyar

    cinsiyet = tr_kucuk(filtreler.get("cinsiyet"))
    if cinsiyet and not gevset:
        c = ozet["cinsiyet"].map(tr_kucuk).reset_index(drop=True)
        tut &= (c == "") | (c == "unisex") | (c == cinsiyet)

    if kategoriler is not None:
        izinli = {tr_kucuk(k) for k in kategoriler}
        kat = _aileye_cevir(ozet["kategori"], aileler).reset_index(drop=True)
        tut &= (kat == "") | kat.isin(izinli)

    sonuc = sonuc_df[tut.to_numpy()].reset_index(drop=True)
    if "sira" in sonuc.columns:
        sonuc["sira"] = range(1, len(sonuc) + 1)
    return sonuc


RENK_KADEMELERI = ("kapali", "cift_renk", "cift_ve_bilinmeyen")


def _liste(deger):
    """Parquet'ten gelen liste/dizi/boş değeri düz listeye çevirir."""
    if deger is None or (isinstance(deger, float) and pd.isna(deger)):
        return []
    return [x for x in list(deger) if isinstance(x, str) and x]


def renk_uyumu(urun_satirlari, istenen, bilinen_renkler=None):
    """Her ürün için renk uyumu: 'kesin' | 'kismi' | 'bilinmiyor' (pd.Series, girişle aynı indeks).

    K = bilinen renk alanı (boş/'çok renkli'/bozuk değil) ∪ başlık renkleri (yoksa baslik_renk).
    K boş ve alan 'çok renkli' değilse bilinmiyor; K istenenin altkümesi ve alan 'çok renkli' değilse kesin; aksi kısmi.
    """
    bilinen = bilinen_renkler if bilinen_renkler is not None else VARSAYILAN_BILINEN_RENKLER
    istenen = {tr_kucuk(r) for r in istenen}
    renkler = urun_satirlari["renk"] if "renk" in urun_satirlari.columns else pd.Series("", index=urun_satirlari.index)
    if "baslik_renkleri" in urun_satirlari.columns:
        basliklar = urun_satirlari["baslik_renkleri"].map(_liste)
    elif "baslik_renk" in urun_satirlari.columns:
        basliklar = urun_satirlari["baslik_renk"].map(lambda r: _liste([r]) if isinstance(r, str) else [])
    else:
        basliklar = pd.Series([[] for _ in range(len(urun_satirlari))], index=urun_satirlari.index)

    def sinifla(alan, baslik):
        a = tr_kucuk(alan)
        cok = a == "çok renkli"
        k = {tr_kucuk(r) for r in baslik}
        if a and not cok and a in bilinen:
            k.add(a)
        if cok:
            return "kismi"
        if not k:
            return "bilinmiyor"
        return "kesin" if k <= istenen else "kismi"

    return pd.Series([sinifla(a, b) for a, b in zip(renkler, basliklar)], index=urun_satirlari.index, dtype=object)


def kademeye_gore_sirala(df, uyum_serisi, kademe):
    """Sonuç listesini renk kademesine göre kararlı (stabil) yeniden sıralar; sira 1..n yazılır.

    kapali: değişmez; cift_renk: 'kismi' olanlar sona; cift_ve_bilinmeyen: önce 'kesin', sonra diğerleri.
    """
    if kademe not in RENK_KADEMELERI:
        raise ValueError(f"Geçersiz renk_kademesi: {kademe!r}; geçerli değerler: {', '.join(RENK_KADEMELERI)}")
    if kademe == "kapali" or df is None or df.empty:
        return df
    uyum = pd.Series(list(uyum_serisi), index=range(len(df)))
    if kademe == "cift_renk":
        anahtar = (uyum == "kismi").astype(int)
    else:
        anahtar = (uyum != "kesin").astype(int)
    sira = anahtar.sort_values(kind="stable").index
    sonuc = df.iloc[list(sira)].reset_index(drop=True)
    if "sira" in sonuc.columns:
        sonuc["sira"] = range(1, len(sonuc) + 1)
    return sonuc
