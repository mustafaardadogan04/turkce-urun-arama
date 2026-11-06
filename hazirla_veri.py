"""Hibrit arama projesi: ham urun verisini temizleyip parquet olarak yazar."""
import ast
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

KOK = Path(__file__).parent
GIRDI = KOK / "Veri" / "Ham" / "prepared_all_products.csv"
CIKTI = KOK / "Veri" / "Islenmis" / "urunler.parquet"
KOLONLAR = [
    "product_id", "product_link", "title", "price", "categories",
    "average_rating", "rating_count", "comment_count", "Metadata",
]
CINSIYET_UST = {"Kadın": "Kadın", "Erkek": "Erkek", "Çocuk": "Çocuk"}
UST_SEVIYE = {"Kadın", "Erkek", "Çocuk", "Kız Çocuk", "Erkek Çocuk", "Bebek", "Unisex"}
DESEN = {"Düz Renk": "Düz", "Desensiz": "Düz", "Dijital Baskı": "Baskılı"}
MATERYAL = {"Pamuklu": "Pamuk", "%100 Pamuk": "Pamuk", "%100 pamuk": "Pamuk"}
KOD_DESENI = re.compile(r"^(?=.*\d)(?=.*[A-Za-z])[A-Za-z0-9\-_./]{8,}$")
OLCU_M = 20  # Bayesci puan icin onsel agirlik
SON_KOLONLAR = [
    "urun_id", "baslik", "baslik_temiz", "satici_kodu", "marka", "marka_slug",
    "kategori_yolu", "ust_kategori", "kategori", "cinsiyet", "fiyat", "puan",
    "puan_sayisi", "yorum_sayisi", "guvenilir_puan", "renk", "renk_kaynagi", "baslik_renk", "baslik_renkleri",
    "materyal", "desen",
    "ozellikler", "link", "varyant_grubu",
]
ANA_RENKLER = [
    "siyah", "beyaz", "gri", "pembe", "mavi", "lacivert", "kırmızı", "yeşil", "bej",
    "kahverengi", "mor", "turuncu", "sarı", "haki", "bordo", "ekru", "turkuaz",
]
CINSIYET_COCUK = ("çocuk", "bebek", "kız", "oğlan")
# Trendyol bebek giyimini Kadin/Erkek agaci altinda tutuyor; yol ogesi tam eslesmeli.
# "Bebek Bakim Cantasi", genel "Beslenme Emzirme" gibi anne urunleri bilerek haric.
COCUK_YOL_OGELERI = {"Bebek Giyim", "Biberon Emzik"}
EMZIK_YOL_OGESI = "Beslenme Emzirme"  # yalnizca basliginda "emzik" gecenler
# Anne urunleri (bebek bakim cantasi, beslenme kabi) Kadin/Erkek agacina konmus; cinsiyetsiz say.
ANNE_BEBEK_YOL_OGELERI = {"Anne & Bebek Bakım", "Anne & Bebek & Çocuk"}
# Trendyol bu turleri Kadin/Erkek agacina koyuyor; Kravat, Yuzuk, Hirka, Eldiven bilerek haric.
CINSIYETSIZ_YAPRAKLAR = {
    "Şampuan", "Saç Serum ve Yağı", "Saç Kremi", "Saç Bakım Seti", "Saç Boyası", "Bel Çantası",
    "Valiz", "Akıllı Saat", "Bisiklet", "Şapka", "Forma", "Futbol Forması", "Spor Çorap",
    "Spor Korse", "Koruyucu Aksesuar", "Voleybol Dizlik", "Mavi Işık Korumalı Gözlük",
    "Peluş Oyuncaklar",
}
# Kadin/erkek kelimesi ve yalin/ekli hali (katlanmis metinde; erkek -> erkeğe yumusamasi dahil)
_EK = r"(?:lar|ler)?(?:a|e|in|un|i|u|da|de|dan|den|la|le|ya|ye|nin|nun)?"
_KADIN_EKLI = rf"(?:kadin|bayan){_EK}"
_ERKEK_EKLI = rf"erke[kg]{_EK}"

pd.options.display.width = 160
pd.options.display.max_columns = 30


def baslik_yaz(metin):
    print(f"\n=== {metin} ===")


def bos_mu(x):
    return x is None or (isinstance(x, float) and pd.isna(x))


# --- Metin yardimcilari ---

def tr_kucuk(s):
    return str(s).replace("I", "ı").replace("İ", "i").lower()


def katla(s):
    """Turkce harfleri ASCII karsiliklarina katlar."""
    return str(s).translate(str.maketrans("çğıöşüâî", "cgiosuai"))


def normal(s):
    """Kucuk harf + katlama + alfanumerik disi karakterleri bosluga cevirme."""
    if bos_mu(s):
        return ""
    return re.sub(r"[\W_]+", " ", katla(tr_kucuk(s))).strip()


def baslik_harfi(kelime):
    """Turkce uyumlu ilk harfi buyutur: 'i' -> 'İ'."""
    if not kelime:
        return kelime
    ilk = "İ" if kelime[0] == "i" else kelime[0].upper()
    return ilk + kelime[1:]


# --- Marka ---

def slug_cikar(link):
    if bos_mu(link):
        return None
    yol = re.sub(r"^https?://[^/]+", "", str(link).strip())
    parca = [p for p in yol.split("?")[0].split("/") if p]
    return parca[0].lower() if parca else None


def marka_bul(slug, title):
    """Basliktaki 1-4 kelimelik onekle slug eslesirse onu, yoksa slug'i kullanir."""
    if not slug:
        return None
    hedef = slug.replace("-", " ")
    kelimeler = str(title).split() if not bos_mu(title) else []
    for n in range(1, min(4, len(kelimeler)) + 1):
        onek = " ".join(kelimeler[:n])
        nm = normal(onek)
        if nm == hedef or nm.replace(" ", "") == hedef.replace(" ", ""):
            return onek
    return " ".join(baslik_harfi(k) for k in hedef.split())


# --- Kategori ---

def kategori_ayristir(x):
    if bos_mu(x):
        return []
    try:
        v = ast.literal_eval(str(x))
        if isinstance(v, (list, tuple)):
            return [str(e).strip() for e in v if not bos_mu(e) and str(e).strip()]
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        pass
    return []


def ardisik_tekrar_at(lst):
    sonuc = []
    for e in lst:
        if not sonuc or sonuc[-1] != e:
            sonuc.append(e)
    return sonuc


def sondan_tekrar_at(lst):
    lst = list(lst)
    while len(lst) > 1 and lst[-1] in lst[:-1]:
        lst.pop()
    return lst


def markaya_ozgu_mu(e, marka, slug, title, digerleri):
    """Oge marka adiyla basliyor ve geri kalani listede ayrica varsa markaya ozgudur.

    Ornek: 'HAKKE Trençkot' -> 'trenckot' listede var -> markaya ozgu.
    'Spor Outdoor' gibi gercek kategoriler, geri kalanlari listede olmadigi icin korunur.
    """
    ne = normal(e)
    if not ne or e in UST_SEVIYE:
        return False
    onekler = {normal(marka), slug.replace("-", " ") if slug else ""}
    bk = normal(title).split()
    if bk:
        onekler.add(bk[0])
    for onek in filter(None, onekler):
        if ne.startswith(onek + " ") and ne[len(onek):].strip() in digerleri:
            return True
    return False


def kategori_temizle(lst, marka, slug, title):
    """(temiz liste, c adimi degisti mi, d adimi degisti mi) doner."""
    a = sondan_tekrar_at(ardisik_tekrar_at(lst))
    c_degisti = a != ardisik_tekrar_at(lst)
    normaller = [normal(x) for x in a]
    d = [e for i, e in enumerate(a)
         if i == 0 or not markaya_ozgu_mu(e, marka, slug, title, set(normaller[:i] + normaller[i + 1:]))]
    d_degisti = d != a
    son = sondan_tekrar_at(ardisik_tekrar_at(d))
    return son, c_degisti, d_degisti


# --- Cinsiyet ---

def kelime_var(metin, kelime):
    return re.search(rf"(?<![a-zçğıöşü]){kelime}(?![a-zçğıöşü])", metin) is not None


def cinsiyet_bul(ust, title):
    """(cinsiyet, kaynak) doner."""
    if ust in CINSIYET_UST:
        return CINSIYET_UST[ust], "kategori"
    t = tr_kucuk(title) if not bos_mu(title) else ""
    kadin, erkek = kelime_var(t, "kadın"), kelime_var(t, "erkek")
    if kelime_var(t, "çocuk") or kelime_var(t, "bebek"):
        return "Çocuk", "başlık"
    if (kadin and erkek) or kelime_var(t, "unisex"):
        return "Unisex", "başlık"
    if kadin:
        return "Kadın", "başlık"
    if erkek:
        return "Erkek", "başlık"
    return None, None


# --- Metadata ---

def metadata_ayristir(x):
    """(sozluk, durum) doner; durum: bos / bozuk / ok."""
    if bos_mu(x) or not str(x).strip():
        return {}, "bos"
    try:
        v = json.loads(str(x))
    except (ValueError, TypeError, RecursionError):
        return {}, "bozuk"
    sonuc = {}
    if isinstance(v, list):
        for d in v:
            if isinstance(d, dict):
                for k, val in d.items():
                    sonuc.setdefault(str(k).strip(), str(val).strip())
    elif isinstance(v, dict):
        sonuc = {str(k).strip(): str(val).strip() for k, val in v.items()}
    else:
        return {}, "bozuk"
    return sonuc, ("ok" if sonuc else "bos")


def ozellik_al(d, anahtar, harita=None):
    v = d.get(anahtar)
    if bos_mu(v):
        return None
    v = " ".join(str(v).split())
    if not v:
        return None
    return harita.get(v, v) if harita else v


# --- Baslik ---

_EPOSTA_ARTIGI = re.compile(r"\[email[\s\xa0]*protected\]", re.IGNORECASE)


def baslik_temizle(title):
    """HTML kaçışlarını çözer (iç içe olanlar dahil), e-posta gizleme artığını siler."""
    if bos_mu(title):
        return title
    s = str(title)
    for _ in range(5):
        c = html.unescape(s)
        if c == s:
            break
        s = c
    if _EPOSTA_ARTIGI.search(s):
        s = " ".join(_EPOSTA_ARTIGI.sub(" ", s).split())
    return s


def link_kirp(link):
    """Linkteki '?' sonrasını (izleme parametreleri) atar."""
    return link if bos_mu(link) else str(link).split("?")[0]


# --- Tekrar eden ürünler ---

def _kategori_dolu(x):
    """categories alani ayrıştırılınca en az bir oge veriyorsa True."""
    return len(kategori_ayristir(x)) > 0


def _slug_baslikta(link, title):
    """Link slug'ı basligin ilk 1-4 kelimesiyle (marka_bul ile aynı kuralla) eşleşiyorsa True."""
    slug = slug_cikar(link)
    if not slug or bos_mu(title):
        return False
    hedef = slug.replace("-", " ")
    kelimeler = str(title).split()
    for n in range(1, min(4, len(kelimeler)) + 1):
        nm = normal(" ".join(kelimeler[:n]))
        if nm == hedef or nm.replace(" ", "") == hedef.replace(" ", ""):
            return True
    return False


def tekrarlari_at(df):
    """product_id başına tek satır tutar; (yeni df, eşitlikte eski kurala göre farklı seçilen id sayısı) döner.

    Sıra: rating_count azalan; eşitlikte categories dolu olan, sonra link slug'ı başlıkta geçen.
    """
    df = df.reset_index(drop=True)
    rc = pd.to_numeric(df["rating_count"], errors="coerce").fillna(0)
    df = df.assign(
        _rc=rc,
        _kat=df["categories"].map(_kategori_dolu),
        _slug=[_slug_baslikta(l, t) for l, t in zip(df["product_link"], df["title"])],
        _sira=range(len(df)),
    )
    eski = df.sort_values("_rc", ascending=False, kind="stable").drop_duplicates("product_id", keep="first")
    yeni = df.sort_values(["_rc", "_kat", "_slug"], ascending=False, kind="stable")
    yeni = yeni.drop_duplicates("product_id", keep="first")
    farkli = int((eski.set_index("product_id")["_sira"] != yeni.set_index("product_id")["_sira"]
                  .reindex(eski["product_id"].values)).sum())
    yeni = yeni.drop(columns=["_rc", "_kat", "_slug", "_sira"]).reset_index(drop=True)
    return yeni, farkli


def kod_ayir(title):
    """(temiz baslik, satici kodu) doner; sondan en fazla 2 kod soyar."""
    kelimeler = str(title).split() if not bos_mu(title) else []
    cikan = []
    for _ in range(2):
        if len(kelimeler) > 2 and KOD_DESENI.match(kelimeler[-1]):
            cikan.insert(0, kelimeler.pop())
        else:
            break
    return " ".join(kelimeler), (" ".join(cikan) if cikan else None)

# --- Veri duzeltmeleri (cinsiyet, renk) ---

KANONIK_RENK_ADLARI = [baslik_harfi(r) for r in ANA_RENKLER] + [
    "Gümüş", "Altın", "Şeffaf", "Metalik", "Çok Renkli", "Renkli", "Krem", "Kahve", "Inox",
]
KANONIK_RENK = {tr_kucuk(r): r for r in KANONIK_RENK_ADLARI}


def renk_normalle(renk):
    """Yalnizca buyuk/kucuk harf farki olan bilinen renk yazimlarini kanonik hale getirir."""
    if bos_mu(renk):
        return renk
    return KANONIK_RENK.get(tr_kucuk(renk).strip(), renk)


def cinsiyet_kelimeleri(baslik, ekli=False):
    """Basliktaki (kadin_var, erkek_var) doner; 'bayan' kadin sayilir. ekli=True ekli halleri de yakalar."""
    f = katla(tr_kucuk(baslik)) if not bos_mu(baslik) else ""
    if ekli:
        return kelime_var(f, _KADIN_EKLI), kelime_var(f, _ERKEK_EKLI)
    return kelime_var(f, "kadin") or kelime_var(f, "bayan"), kelime_var(f, "erkek")


def cocuk_isareti(baslik):
    """Basliktaki cocuk/bebek/kiz/oglan kelimelerinden biri varsa True (katlanmis metinde)."""
    f = katla(tr_kucuk(baslik)) if not bos_mu(baslik) else ""
    return any(kelime_var(f, katla(k)) for k in CINSIYET_COCUK)


def unisex_kelimesi(baslik):
    f = katla(tr_kucuk(baslik)) if not bos_mu(baslik) else ""
    return kelime_var(f, "unisex")


def baslik_cinsiyeti(baslik, ekli=False):
    """Basliktan 'Kadın' / 'Erkek' doner; belirsiz, cocuk veya unisex ise None.

    ekli=True: 'erkekler', 'kadınlara' gibi ekli haller de sayilir.
    """
    if cocuk_isareti(baslik) or unisex_kelimesi(baslik):
        return None
    f = katla(tr_kucuk(baslik)) if not bos_mu(baslik) else ""
    # 'bay' erkek sinyali degil (BAY-12F kodu, Bay-tec markasi); yalnizca 'bay' ile 'bayan'
    # birlikte geciyorsa ('BAY-BAYAN') belirsiz sayilmasini saglayan bir isarettir.
    if kelime_var(f, "bay") and kelime_var(f, rf"bayan{_EK}" if ekli else "bayan"):
        return None
    kadin, erkek = cinsiyet_kelimeleri(baslik, ekli)
    if kadin == erkek:
        return None
    return "Kadın" if kadin else "Erkek"


# Renk kelimesinden hemen sonra bunlardan biri geliyorsa kelime renk degildir
# ('Siyah Nokta Bandi', 'Yesil Elma Aromali', 'Beyaz Esya'). Kelime tam ya da kisa ekli eslesmeli:
# onek eslesmesi 'Siyah Caydanlik' gibi gercek renkleri de siliyordu.
RENK_DEGIL_ARDINDAN = (
    "nokta", "sarımsak", "elma", "çay", "sabun", "zeytin", "üzüm", "peynir", "eşya", "ışık",
)
_RENK_DEGIL_DESENI = re.compile(
    "(?:" + "|".join(RENK_DEGIL_ARDINDAN) + r")(?:l[ıiuü]|s[ıiuü]|[ıiuü]|lar|ler)?"
)


def _renk_gecerli(t, eslesme):
    """Renk kelimesinin ardindaki kelime RENK_DEGIL_ARDINDAN'dan biri (ya da kisa ekli hali) ise False."""
    sonraki = re.match(r"\s*([a-zçğıöşü]+)", t[eslesme.end():])
    return not (sonraki and _RENK_DEGIL_DESENI.fullmatch(sonraki.group(1)))


def baslik_renkleri(baslik):
    """Basliktaki tum gecerli ana renkleri (kanonik ad, ANA_RENKLER sirasinda) liste olarak doner; yoksa []."""
    t = tr_kucuk(baslik) if not bos_mu(baslik) else ""
    bulunan = []
    for r in ANA_RENKLER:
        eslesmeler = re.finditer(rf"(?<![a-zçğıöşü]){r}(?![a-zçğıöşü])", t)
        if any(_renk_gecerli(t, m) for m in eslesmeler):
            bulunan.append(baslik_harfi(r))
    return bulunan


def baslik_rengi(baslik):
    """Basliktaki tek gecerli ana rengi doner; hic yoksa veya birden cok ise None."""
    bulunan = baslik_renkleri(baslik)
    return bulunan[0] if len(bulunan) == 1 else None


def veri_duzelt(df):
    """Cinsiyet, bebek/cocuk kategorisi ve renk duzeltmelerini uygular; (yeni df, rapor sozlugu) doner."""
    df = df.copy()
    rapor = {}

    # Cinsiyet: basliktaki tek kadin/erkek ifadesi alanla celisiyorsa baslik esas
    # Celiskide ekli haller sayilir; bos doldurmada sayilmaz ('Siyahi Kadınlar' duvar tablosu
    # gibi ekli gecisler bos alani yanlis doldurmasin).
    hedef_ekli = df["baslik"].map(lambda b: baslik_cinsiyeti(b, ekli=True))
    hedef = df["baslik"].map(baslik_cinsiyeti)
    celisir = hedef_ekli.notna() & df["cinsiyet"].isin(["Kadın", "Erkek"]) & (hedef_ekli != df["cinsiyet"])
    bos = hedef.notna() & df["cinsiyet"].isna()
    rapor["cinsiyet_onceki"] = df["cinsiyet"].copy()
    yeni = hedef_ekli.where(celisir, hedef)
    df.loc[celisir | bos, "cinsiyet"] = yeni[celisir | bos]
    rapor["cinsiyet_maske"] = celisir | bos
    rapor["kadin_erkek"] = int((celisir & (rapor["cinsiyet_onceki"] == "Kadın")).sum())
    rapor["erkek_kadin"] = int((celisir & (rapor["cinsiyet_onceki"] == "Erkek")).sum())
    rapor["cinsiyet_bos_dolan"] = int(bos.sum())

    # Bebek/cocuk kategorisi: Kadin/Erkek agaci altindaki bebek urunleri Cocuk olur
    cocuk = pd.Series(False, index=df.index)
    if "kategori_yolu" in df.columns:
        ogeler = df["kategori_yolu"].map(lambda y: set(y.split(" > ")) if isinstance(y, str) else set())
        yol_cocuk = ogeler.map(lambda o: bool(o & COCUK_YOL_OGELERI))
        emzik = ogeler.map(lambda o: EMZIK_YOL_OGESI in o) & df["baslik"].map(
            lambda b: not bos_mu(b) and kelime_var(tr_kucuk(b), "emzik"))
        cocuk = (yol_cocuk | emzik) & df["cinsiyet"].isin(["Kadın", "Erkek"])
    onceki_cins = df["cinsiyet"].copy()
    df.loc[cocuk, "cinsiyet"] = "Çocuk"
    rapor["cocuk_maske"] = cocuk
    rapor["kadin_cocuk"] = int((cocuk & (onceki_cins == "Kadın")).sum())
    rapor["erkek_cocuk"] = int((cocuk & (onceki_cins == "Erkek")).sum())

    # Unisex: Kadin/Erkek alani olup basligi unisex (ya da kadin + erkek birlikte) diyen, cocuk olmayanlar
    kadin_e = df["baslik"].map(lambda b: cinsiyet_kelimeleri(b, True)[0])
    erkek_e = df["baslik"].map(lambda b: cinsiyet_kelimeleri(b, True)[1])
    unisex = (df["cinsiyet"].isin(["Kadın", "Erkek"])
              & (df["baslik"].map(unisex_kelimesi) | (kadin_e & erkek_e))
              & ~df["baslik"].map(cocuk_isareti))
    onceki_cins = df["cinsiyet"].copy()
    df.loc[unisex, "cinsiyet"] = "Unisex"
    rapor["unisex_maske"] = unisex
    rapor["kadin_unisex"] = int((unisex & (onceki_cins == "Kadın")).sum())
    rapor["erkek_unisex"] = int((unisex & (onceki_cins == "Erkek")).sum())

    # Cinsiyetsiz kategori: sampuan, bisiklet gibi turler, basliginda kadin/erkek yoksa cinsiyetsiz
    cinsiyetsiz = pd.Series(False, index=df.index)
    if "kategori" in df.columns:
        cinsiyetsiz = (df["cinsiyet"].isin(["Kadın", "Erkek"]) & df["kategori"].isin(CINSIYETSIZ_YAPRAKLAR)
                       & ~(kadin_e | erkek_e))
    df.loc[cinsiyetsiz, "cinsiyet"] = None
    rapor["cinsiyetsiz_maske"] = cinsiyetsiz
    rapor["cinsiyetsiz_bos"] = int(cinsiyetsiz.sum())

    # Anne-bebek: anne/bebek bakim yolundaki Kadin/Erkek urunler cinsiyetsiz olur
    anne = pd.Series(False, index=df.index)
    if "kategori_yolu" in df.columns:
        ogeler = df["kategori_yolu"].map(lambda y: set(y.split(" > ")) if isinstance(y, str) else set())
        anne = ogeler.map(lambda o: bool(o & ANNE_BEBEK_YOL_OGELERI)) & df["cinsiyet"].isin(["Kadın", "Erkek"])
    df.loc[anne, "cinsiyet"] = None
    rapor["anne_bebek_maske"] = anne
    rapor["anne_bebek_bos"] = int(anne.sum())

    # Renk: once yazim normalizasyonu, sonra bos alanlari basliktan doldur
    onceki = df["renk"].copy()
    df["renk"] = onceki.map(renk_normalle)
    degisen = onceki.notna() & (onceki != df["renk"])
    rapor["renk_yazim"] = pd.DataFrame({"onceki": onceki[degisen], "sonraki": df["renk"][degisen]})         .value_counts().rename("adet").reset_index()
    dolu_ozgun = df["renk"].notna()
    br = df["baslik"].map(baslik_rengi)
    df["baslik_renk"] = br
    df["baslik_renkleri"] = df["baslik"].map(baslik_renkleri)
    doldur = ~dolu_ozgun & br.notna()
    df.loc[doldur, "renk"] = br[doldur]
    df["renk_kaynagi"] = None
    df.loc[dolu_ozgun, "renk_kaynagi"] = "alan"
    df.loc[doldur, "renk_kaynagi"] = "baslik"
    rapor["renk_maske"] = doldur
    rapor["renk_bos_once"] = int((~dolu_ozgun).sum())
    rapor["renk_doldurulan"] = int(doldur.sum())
    return df, rapor


# Varyant anahtarinda renk sayilan kelimeler. Gumus, altin, tas bilerek yok: malzeme anlami tasir.
VARYANT_RENKLERI = ANA_RENKLER + [
    "krem", "lila", "füme", "antrasit", "vizon", "kahve", "camel", "mürdüm", "pudra", "mint",
    "taba", "fuşya", "indigo",
]
# Katlanmis metinde calisir; 'renk' ve 'renkli' de renk gibi cikarilir.
VARYANT_DESENI = re.compile(
    r"(?<![a-z])(?:" + "|".join(katla(r) for r in VARYANT_RENKLERI) + r"|renkli|renk)(?![a-z])"
)


def varyant_anahtari(df):
    """Aynı ürünün renk kopyalarını birleştiren anahtar: marka_slug | renksiz katlanmış başlık.

    Başlık küçültülüp katlanır (Sıyah/Unısex gibi yazımlar eşlenir), ayrı renk kelimeleri
    çıkarılır, harf/rakam dışı karakterler boşluğa çevrilir. Marka anahtara dahil olduğu için
    marka adındaki renkler (ör. 'Pembe Panjur') gruplamayı bozmaz.
    """
    def bir(marka, baslik, urun_id):
        t = katla(tr_kucuk(baslik)) if not bos_mu(baslik) else ""
        t = " ".join(re.sub(r"[\W_]+", " ", VARYANT_DESENI.sub(" ", t)).split())
        if not t:
            return f"#urun|{urun_id}"  # başlık yalnızca renkten oluşuyorsa kendi grubu
        return f"{'' if bos_mu(marka) else marka}|{t}"

    return pd.Series(
        [bir(m, b, u) for m, b, u in zip(df["marka_slug"], df["baslik_temiz"], df["urun_id"])],
        index=df.index,
    )


def varyant_raporu_yaz(anahtar):
    """Varyant gruplarının özetini basar."""
    baslik_yaz("Varyant grupları")
    boyut = anahtar.value_counts()
    coklu = boyut[boyut > 1]
    print(f"Benzersiz grup: {len(boyut)} | Çoklu grup: {len(coklu)} | Çoklu gruptaki ürün: {int(coklu.sum())}")
    print("En büyük 3 grup:")
    for k, n in coklu.head(3).items():
        print(f"  {n:>3}  {k[:90]}")


def duzeltme_raporu_yaz(rapor):
    baslik_yaz("Veri düzeltmeleri: cinsiyet")
    print(f"Kadın -> Erkek: {rapor['kadin_erkek']} | Erkek -> Kadın: {rapor['erkek_kadin']} "
          f"| Boşken doldurulan: {rapor['cinsiyet_bos_dolan']}")
    print(f"Bebek/çocuk kategorisi -> Çocuk: Kadın {rapor['kadin_cocuk']} | Erkek {rapor['erkek_cocuk']}")
    print(f"Unisex (başlık): Kadın {rapor['kadin_unisex']} | Erkek {rapor['erkek_unisex']}")
    print(f"Cinsiyetsiz kategori (şampuan, bisiklet vb.) -> boş: {rapor['cinsiyetsiz_bos']}")
    print(f"Anne-bebek kategorisi -> boş: {rapor['anne_bebek_bos']}")
    baslik_yaz("Veri düzeltmeleri: renk")
    print(f"Boş renk (öncesi): {rapor['renk_bos_once']} | Başlıktan doldurulan: {rapor['renk_doldurulan']}")
    if len(rapor["renk_yazim"]):
        print("Yazımı normalize edilen renkler:")
        print(rapor["renk_yazim"].to_string(index=False))
    print("Uyarı: başlıktaki renk adı marka adının parçası olabilir (ör. 'Pembe Panjur'); doldurma buna karşı korumasızdır.")


def main():
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        print("HATA: pyarrow kurulu değil. Şunu çalıştırın: pip install pyarrow")
        sys.exit(1)
    if not GIRDI.exists():
        print(f"HATA: Veri dosyası bulunamadı. Beklenen yol: {GIRDI}")
        sys.exit(1)

    # 1. Okuma
    baslik_yaz("1. Okuma")
    df = pd.read_csv(GIRDI, usecols=KOLONLAR)
    print(f"Okunan satır sayısı: {len(df)}")

    # 2. Tekrarlari at
    baslik_yaz("2. Tekrar eden ürünler")
    onceki = len(df)
    df, farkli_secim = tekrarlari_at(df)
    print(f"Kaldırılan tekrar: {onceki - len(df)} | Kalan satır: {len(df)}")
    print(f"Eşitlikte eski kurala göre farklı satır seçilen id: {farkli_secim}")

    # Baslik temizligi (HTML kacislari, e-posta gizleme artigi)
    temiz_baslik = df["title"].map(baslik_temizle)
    degisen_baslik = int((df["title"].notna() & (df["title"] != temiz_baslik)).sum())
    df = df.assign(title=temiz_baslik)
    print(f"Başlığı temizlenen ürün: {degisen_baslik}")

    # 3. Marka
    baslik_yaz("3. Marka")
    slugs = df["product_link"].map(slug_cikar)
    markalar = [marka_bul(s, t) for s, t in zip(slugs, df["title"])]
    print(f"Slug çıkarılamayan satır: {int(slugs.isna().sum())}")
    print(f"Benzersiz marka_slug: {slugs.nunique()} | Benzersiz marka: {pd.Series(markalar).nunique()}")

    # 4. Kategoriler
    baslik_yaz("4. Kategoriler")
    ham = df["categories"].map(kategori_ayristir)
    ham_son = ham.map(lambda l: l[-1] if l else None)
    sonuclar = [kategori_temizle(l, m, s, t)
                for l, m, s, t in zip(ham, markalar, slugs, df["title"])]
    temiz = [r[0] for r in sonuclar]
    print(f"Ayrıştırılamayan/boş kategori listesi: {int((ham.map(len) == 0).sum())}")
    print(f"c adımı (sondaki tekrar) ile değişen liste: {sum(r[1] for r in sonuclar)}")
    print(f"d adımı (markaya özgü öğe) ile değişen liste: {sum(r[2] for r in sonuclar)}")
    yol = pd.Series([" > ".join(l) if l else None for l in temiz])
    ust = pd.Series([l[0] if l else None for l in temiz])
    kat = pd.Series([l[-1] if l else None for l in temiz])
    print(f"Benzersiz kategori (ham son öğe): {ham_son.nunique()} -> temizlenmiş: {kat.nunique()}")
    print("Temizlenmiş en sık 20 kategori:")
    print(kat.value_counts().head(20))

    # 5. Cinsiyet
    baslik_yaz("5. Cinsiyet")
    cs = [cinsiyet_bul(u, t) for u, t in zip(ust, df["title"])]
    cins = pd.Series([c[0] for c in cs])
    kaynak = pd.Series([c[1] for c in cs])
    print("Kaynağa göre:")
    print(kaynak.fillna("bulunamadı").value_counts())
    print("Değere göre:")
    print(cins.fillna("bulunamadı").value_counts())

    # 6. Puanlar
    baslik_yaz("6. Puanlar")
    rc = pd.to_numeric(df["rating_count"], errors="coerce").fillna(0).astype(int)
    yc = pd.to_numeric(df["comment_count"], errors="coerce").fillna(0).astype(int)
    ort = pd.to_numeric(df["average_rating"], errors="coerce")
    puan = ort.where(rc > 0)
    c_ort = float(puan.mean())
    guvenilir = ((rc * puan.fillna(0) + OLCU_M * c_ort) / (rc + OLCU_M)).round(3)
    print(f"Ortalama puan C (puanlı ürünler): {c_ort:.4f} | M = {OLCU_M}")
    print(f"Puansız ürün sayısı: {int((rc == 0).sum())}")

    # 7. Metadata
    baslik_yaz("7. Metadata")
    meta = [metadata_ayristir(x) for x in df["Metadata"]]
    durum = pd.Series([m[1] for m in meta])
    sozlukler = [m[0] for m in meta]
    print(f"Boş/NaN: {int((durum == 'bos').sum())} | Bozuk JSON: {int((durum == 'bozuk').sum())} "
          f"| Tamam: {int((durum == 'ok').sum())}")
    renk = pd.Series([ozellik_al(d, "Renk") for d in sozlukler])
    materyal = pd.Series([ozellik_al(d, "Materyal", MATERYAL) for d in sozlukler])
    desen = pd.Series([ozellik_al(d, "Desen", DESEN) for d in sozlukler])
    for ad, seri in [("renk", renk), ("materyal", materyal), ("desen", desen)]:
        print(f"\n{ad} en sık 10 ({int(seri.notna().sum())} üründe var):")
        print(seri.value_counts().head(10))
    ozellikler = pd.Series([json.dumps(d, ensure_ascii=False) for d in sozlukler])

    # 8. Baslik
    baslik_yaz("8. Başlık")
    kodlu = [kod_ayir(t) for t in df["title"]]
    kodlu_sayi = sum(1 for k in kodlu if k[1])
    print(f"Satıcı/model kodu ayrılan başlık: {kodlu_sayi}")
    ham_baslik = df["title"].map(lambda t: "" if bos_mu(t) else str(t).strip())

    # 9-10. Birlestirme ve yazma
    baslik_yaz("9. Çıktı")
    cikti = pd.DataFrame({
        "urun_id": df["product_id"],
        "baslik": ham_baslik,
        "baslik_temiz": [k[0] for k in kodlu],
        "satici_kodu": [k[1] for k in kodlu],
        "marka": markalar,
        "marka_slug": slugs,
        "kategori_yolu": yol,
        "ust_kategori": ust,
        "kategori": kat,
        "cinsiyet": cins,
        "fiyat": pd.to_numeric(df["price"], errors="coerce").astype(float),
        "puan": puan,
        "puan_sayisi": rc,
        "yorum_sayisi": yc,
        "guvenilir_puan": guvenilir,
        "renk": renk,
        "materyal": materyal,
        "desen": desen,
        "ozellikler": ozellikler,
        "link": df["product_link"].map(link_kirp),
    })
    cikti, rapor = veri_duzelt(cikti)
    duzeltme_raporu_yaz(rapor)
    cikti["varyant_grubu"] = varyant_anahtari(cikti)
    varyant_raporu_yaz(cikti["varyant_grubu"])
    cikti = cikti[SON_KOLONLAR]
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    cikti.to_parquet(CIKTI, index=False)
    mb = CIKTI.stat().st_size / 1024 / 1024
    print(f"Yazıldı: {CIKTI}")
    print(f"Satır sayısı: {len(cikti)} | Dosya boyutu: {mb:.2f} MB")
    print("\n3 örnek satır:")
    print(cikti.sample(min(3, len(cikti)), random_state=42)
          .drop(columns=["ozellikler", "link"]).T)


if __name__ == "__main__":
    main()
