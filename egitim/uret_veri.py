"""Embedding ince ayarı için (sorgu, pozitif, negatif) eğitim verisi üretir.

Çıktı: egitim/veri/{egitim,dogrulama}.jsonl, dislanan_kategoriler.json,
dogrulama_kategoriler.json, ozet.txt
Ölçüm setindeki ürün kategorileri ve test sorguları dışlanır (sızıntı önleme).
Ek girdiler (varsa): dogal_sorgular_p*.json (doğal sorgular), zor_negatifler.json
(egitim/zor_negatif.py çıktısı; örneklerin yarısında negatif bununla değişir).
Sıra: uret_veri.py -> zor_negatif.py -> uret_veri.py.
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))
from arama.ayar import ayar_yukle  # noqa: E402
from arama.metin import normallestir, tr_kucuk  # noqa: E402

TOHUM = 42
CIKTI = KOK / "egitim" / "veri"
EN_AZ_URUN = 5            # eğitim kategorisi için en az ürün
KATEGORI_BASINA_URUN = 40
HEDEF_TOPLAM = 40000
AYNI_SORGU_SINIRI = 30    # bir kategoride aynı sorgu metni en çok bu kadar
DOGRULAMA_KATEGORI_ORANI = 0.10
DOGRULAMA_ORNEK = 500
BASLIK_OLASILIGI = 0.4
BAYAN_OLASILIGI = 0.25
DOGAL_DOGRULAMA_KATEGORI_ORANI = 0.10   # doğal sorgulu eğitim kategorilerinin doğrulamaya ayrılan payı
DOGAL_DOGRULAMA_ORNEK = 150
ZOR_NEGATIF_ORANI = 0.5                 # model_zor negatifi bulunan örneklerin değiştirilen payı

CINSIYET_SOZ = {"Kadın": "kadın", "Erkek": "erkek", "Çocuk": "çocuk"}
# Sorguda kullanılabilen sade renkler (Çok Renkli, Metalik, Şeffaf vb. dışarıda)
RENKLER = {
    "Siyah", "Beyaz", "Gri", "Pembe", "Bej", "Kahverengi", "Mavi", "Yeşil", "Lacivert",
    "Kırmızı", "Turuncu", "Gümüş", "Sarı", "Altın", "Mor", "Haki", "Ekru", "Bordo", "Turkuaz",
}
MARKA_DESEN = re.compile(r"^[a-z0-9çğıöşü]+( [a-z0-9çğıöşü]+)?$")


def etiketli_urunler():
    """Ölçüm setinde etiketi >=1 olan ürün kimlikleri (O06 hariç)."""
    e1 = pd.read_csv(KOK / "olcum" / "etiketler.csv", encoding="utf-8-sig")
    e1 = e1[(e1["sorgu_id"] != "O06") & (e1["etiket"] >= 1)]
    e2 = pd.read_csv(KOK / "olcum" / "filtreli_etiketler.csv", encoding="utf-8-sig")
    e2 = e2[e2["etiket"] >= 1]
    return set(e1["urun_id"]) | set(e2["urun_id"])


def test_sorgulari():
    """Ölçüm sorgularının normalleştirilmiş kümesi."""
    s1 = pd.read_csv(KOK / "olcum" / "test_sorgulari.csv", encoding="utf-8-sig")["sorgu"]
    s2 = pd.read_csv(KOK / "olcum" / "filtreli_sorgular.csv", encoding="utf-8-sig")["sorgu"]
    return {normallestir(s) for s in pd.concat([s1, s2])}


def baslik_sorgusu(baslik, marka, rng):
    """Marka adı çıkarılmış başlığın ilk 3-5 kelimesi; kodlu/rakamlı kelimeler atlanır."""
    b = tr_kucuk(baslik)
    m = tr_kucuk(marka)
    if m:
        b = b.replace(m, " ")
    kelimeler = [k for k in normallestir(b, rakam_harf_ayir=False).split()
                 if not any(c.isdigit() for c in k) or len(k) <= 3]
    if len(kelimeler) < 3:
        return None
    return " ".join(kelimeler[:rng.randint(3, 5)])


def dogal_sozluk_oku(klasor):
    """dogal_sorgular_p*.json dosyalarını birleştirir: {kategori: [sorgu, ...]}; dosya yoksa boş."""
    birlesik = {}
    for dosya in sorted(Path(klasor).glob("dogal_sorgular_p*.json")):
        try:
            veri = json.loads(dosya.read_text(encoding="utf-8"))
        except ValueError as hata:
            print(f"Uyarı: {dosya.name} okunamadı ({hata}); atlandı.")
            continue
        if not isinstance(veri, dict):
            print(f"Uyarı: {dosya.name} sözlük değil; atlandı.")
            continue
        for kat, sorgular in veri.items():
            if not isinstance(sorgular, list):
                continue
            liste = birlesik.setdefault(tr_kucuk(str(kat)).strip(), [])
            for s in sorgular:
                if isinstance(s, str) and s.strip() and s.strip() not in liste:
                    liste.append(s.strip())
    return birlesik


def dogal_filtrele(sozluk, gecerli_kategoriler, yasak_sorgular):
    """Geçersiz kategoriyi ve test sorgusuyla eşleşenleri atar; (temiz sözlük, sayaçlar) döndürür."""
    temiz, sayac = {}, Counter()
    for kat, sorgular in sozluk.items():
        if kat not in gecerli_kategoriler:
            sayac["kategori_atilan"] += 1
            continue
        for s in sorgular:
            if normallestir(s) in yasak_sorgular:
                sayac["test_sorgusu_atilan"] += 1
                continue
            temiz.setdefault(kat, []).append(s)
    return temiz, sayac


def dogal_pozitifler(urunler, adet, rng):
    """Kategorideki ürünlerden varyant grubu tekrarsız en çok `adet` ürün seçer."""
    karisik = list(urunler)
    rng.shuffle(karisik)
    gruplar = {}
    for u in karisik:
        gruplar.setdefault(u["varyant_grubu"], u)
    secim = list(gruplar.values())
    return secim if len(secim) <= adet else rng.sample(secim, adet)


def zor_negatif_uygula(ornekler, zor, oran, rng):
    """Anahtarı ("sorgu|pozitif_id") zor sözlükte olan örneklerin `oran` kadarında negatifi değiştirir."""
    degisen = 0
    for o in ornekler:
        neg = zor.get(f"{o['sorgu']}|{o['pozitif']}")
        if neg is None or int(neg) == o["pozitif"]:
            continue
        if rng.random() < oran:
            o["negatif"] = int(neg)
            o["negatif_turu"] = "model_zor"
            degisen += 1
    return degisen


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rng = random.Random(TOHUM)
    CIKTI.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(KOK / "Veri" / "Islenmis" / "urunler.parquet")
    df["kat"] = df["kategori"].map(tr_kucuk)
    df["cins"] = df["cinsiyet"].where(df["cinsiyet"].notna(), None)
    df["rengim"] = df["renk"].where(df["renk"].notna(), None)

    # Sızıntı önleme: etiketli ürünlerin kategorileri tümüyle dışlanır
    et_ids = etiketli_urunler()
    dislanan = sorted(set(df.loc[df["urun_id"].isin(et_ids), "kat"]))
    dislanan_set = set(dislanan)
    (CIKTI / "dislanan_kategoriler.json").write_text(
        json.dumps(dislanan, ensure_ascii=False, indent=1), encoding="utf-8")
    yasak_sorgular = test_sorgulari()

    temiz = df[~df["kat"].isin(dislanan_set)].copy()
    sayac = temiz["kat"].value_counts()
    # "diğer ..." kategorileri anlamsız sorgu üretir; eğitim kategorisi olmaz
    egitim_kat = sorted(k for k, n in sayac.items() if n >= EN_AZ_URUN and k and not k.startswith("diğer"))
    rng.shuffle(egitim_kat)
    n_dog = max(1, round(len(egitim_kat) * DOGRULAMA_KATEGORI_ORANI))
    dog_kat = set(egitim_kat[:n_dog])
    egi_kat = set(egitim_kat[n_dog:])

    # Doğal sorgular: yalnızca eğitim kategorileri; %10'u doğrulamaya ayrılır (eğitimden tümüyle çıkar)
    e_ayar = ayar_yukle("tr")["egitim"]
    dogal_urun = int(e_ayar.get("dogal_urun_basina", 5))
    dogal_ham = dogal_sozluk_oku(CIKTI)
    dogal, dogal_sayac = dogal_filtrele(dogal_ham, egi_kat, yasak_sorgular)
    dogal_dog_kat = set()
    if dogal:
        adaylar = sorted(dogal)
        rng.shuffle(adaylar)
        dogal_dog_kat = set(adaylar[:max(1, round(len(adaylar) * DOGAL_DOGRULAMA_KATEGORI_ORANI))])
        egi_kat -= dogal_dog_kat
    (CIKTI / "dogrulama_kategoriler.json").write_text(
        json.dumps(sorted(dog_kat | dogal_dog_kat), ensure_ascii=False, indent=1), encoding="utf-8")

    kayitlar = temiz.to_dict("records")
    kat_urun = defaultdict(list)
    for r in kayitlar:
        yol = [p.strip() for p in str(r["kategori_yolu"]).split(">")]
        r["ebeveyn"] = tr_kucuk(" > ".join(yol[:-1]))
        r["ust"] = tr_kucuk(r["ust_kategori"])
        kat_urun[r["kat"]].append(r)

    def havuz_kur(kategoriler):
        eb, ust = defaultdict(set), defaultdict(set)
        for k in kategoriler:
            r0 = kat_urun[k][0]
            eb[r0["ebeveyn"]].add(k)
            ust[r0["ust"]].add(k)
        return {k: sorted(v) for k, v in eb.items()}, {k: sorted(v) for k, v in ust.items()}

    # Negatif havuzları: eğitim yalnızca eğitim kategorilerinden; doğrulama dışlanmayan tümünden
    tum_kat = [k for k in kat_urun if k]
    havuzlar = {
        "egitim": (egi_kat,) + havuz_kur(egi_kat),
        "dogrulama": (set(tum_kat),) + havuz_kur(tum_kat),
    }
    sorgu_atilan = 0

    def rastgele_urun(kat, kosul, deneme=30):
        """Kategoriden koşulu sağlayan rastgele ürün; yoksa None."""
        liste = kat_urun[kat]
        for _ in range(deneme):
            u = rng.choice(liste)
            if kosul(u):
                return u
        uygun = [u for u in liste if kosul(u)]
        return rng.choice(uygun) if uygun else None

    def kardes_negatif(poz, kosul, bolum):
        """Kardeş kategoriden, olmazsa aynı üst kategoriden, olmazsa rastgele üst kategoriden ürün."""
        _, eb, ust = havuzlar[bolum]
        for adaylar in (eb.get(poz["ebeveyn"], []), ust.get(poz["ust"], [])):
            adaylar = [k for k in adaylar if k != poz["kat"]]
            rng.shuffle(adaylar)
            for k in adaylar[:8]:
                u = rastgele_urun(k, kosul)
                if u:
                    return u, "kardes_kategori"
        diger = [u for u in ust if u != poz["ust"]]
        for _ in range(10):
            if not diger:
                break
            u = rastgele_urun(rng.choice(ust[rng.choice(diger)]), kosul)
            if u:
                return u, "rastgele"
        return None, None

    def ornek_uret(bolum, kategoriler):
        nonlocal sorgu_atilan
        cikti = []
        havuz_kat = havuzlar[bolum][0]
        for kat in sorted(kategoriler):
            urunler = list(kat_urun[kat])
            rng.shuffle(urunler)
            sorgu_sayac = Counter()
            gorulen = set()
            for poz in urunler[:KATEGORI_BASINA_URUN]:
                cins = poz["cins"] if poz["cins"] in CINSIYET_SOZ else None
                renk = poz["rengim"] if poz["rengim"] in RENKLER else None
                kat_kelimeleri = set(kat.split())
                if cins and (CINSIYET_SOZ[cins] in kat_kelimeleri or "bayan" in kat_kelimeleri):
                    cins = None  # kategori adı zaten cinsiyet içeriyor
                if renk and tr_kucuk(renk) in kat_kelimeleri:
                    renk = None
                marka = tr_kucuk(poz["marka"]).strip()
                marka_ok = bool(marka) and len(marka) <= 15 and MARKA_DESEN.match(marka) \
                    and marka not in kat

                sablonlar = [("kategori", None, None, None)]
                if cins:
                    sablonlar.append(("cinsiyet_kategori", cins, None, None))
                if renk:
                    sablonlar.append(("renk_kategori", None, renk, None))
                if renk and cins:
                    sablonlar.append(("renk_cinsiyet_kategori", cins, renk, None))
                if marka_ok:
                    sablonlar.append(("marka_kategori", None, None, marka))
                secilen = rng.sample(sablonlar, min(len(sablonlar), rng.randint(2, 3)))
                if rng.random() < BASLIK_OLASILIGI:
                    secilen.append(("baslik", None, None, None))

                for tur, c, r, mk in secilen:
                    if tur == "baslik":
                        sorgu = baslik_sorgusu(poz["baslik_temiz"], poz["marka"], rng)
                        if not sorgu:
                            continue
                    else:
                        parcalar = []
                        if r:
                            parcalar.append(tr_kucuk(r))
                        if c:
                            bayan = c == "Kadın" and rng.random() < BAYAN_OLASILIGI
                            parcalar.append("bayan" if bayan else CINSIYET_SOZ[c])
                        if mk:
                            parcalar.append(mk)
                        parcalar.append(kat)
                        sorgu = " ".join(parcalar)
                    if normallestir(sorgu) in yasak_sorgular:
                        sorgu_atilan += 1
                        continue
                    if (sorgu, poz["urun_id"]) in gorulen or sorgu_sayac[sorgu] >= AYNI_SORGU_SINIRI:
                        continue

                    # Negatif: sorgudaki özelliği taşımayan zor negatif
                    def temel(u):
                        return u["varyant_grubu"] != poz["varyant_grubu"] and u["kat"] in havuz_kat

                    secenekler = []
                    if c:
                        secenekler.append(lambda u: temel(u) and u["cins"] in CINSIYET_SOZ and u["cins"] != c)
                    if r:
                        secenekler.append(lambda u: temel(u) and u["rengim"] in RENKLER and u["rengim"] != r)
                    rng.shuffle(secenekler)
                    neg, neg_turu = None, None
                    for kosul in secenekler:
                        neg = rastgele_urun(kat, kosul)
                        if neg:
                            neg_turu = "ozellik_celisen"
                            break
                    if not neg:
                        def kosul(u):
                            if not temel(u):
                                return False
                            if mk and tr_kucuk(u["marka"]).strip() == mk:
                                return False
                            # Sorgudaki tüm özellikleri taşıyan ürün negatif olamaz
                            if c or r:
                                return not ((c is None or u["cins"] == c) and (r is None or u["rengim"] == r))
                            return True
                        neg, neg_turu = kardes_negatif(poz, kosul, bolum)
                    if not neg:
                        continue

                    gorulen.add((sorgu, poz["urun_id"]))
                    sorgu_sayac[sorgu] += 1
                    cikti.append({"sorgu": sorgu, "pozitif": int(poz["urun_id"]),
                                  "negatif": int(neg["urun_id"]), "tur": tur,
                                  "kategori": kat, "negatif_turu": neg_turu})
        return cikti

    def dogal_uret(kategoriler, bolum):
        """Doğal sorgu başına kategoriden farklı varyantlı pozitifler; negatif kardeş kategoriden."""
        havuz_kat = havuzlar[bolum][0]
        cikti = []
        for kat in sorted(kategoriler):
            for sorgu in dogal.get(kat, []):
                for poz in dogal_pozitifler(kat_urun[kat], dogal_urun, rng):
                    def kosul(u, poz=poz):
                        return u["varyant_grubu"] != poz["varyant_grubu"] and u["kat"] in havuz_kat

                    neg, neg_turu = kardes_negatif(poz, kosul, bolum)
                    if not neg:
                        continue
                    cikti.append({"sorgu": sorgu, "pozitif": int(poz["urun_id"]),
                                  "negatif": int(neg["urun_id"]), "tur": "dogal",
                                  "kategori": kat, "negatif_turu": neg_turu})
        return cikti

    egitim = ornek_uret("egitim", egi_kat)
    dogrulama = ornek_uret("dogrulama", dog_kat)
    rng.shuffle(egitim)
    rng.shuffle(dogrulama)
    dogal_egitim = dogal_uret(set(dogal) - dogal_dog_kat, "egitim")
    dogal_dog = dogal_uret(dogal_dog_kat, "dogrulama")
    if len(dogal_dog) > DOGAL_DOGRULAMA_ORNEK:
        dogal_dog = rng.sample(dogal_dog, DOGAL_DOGRULAMA_ORNEK)
    egitim = egitim[:max(0, HEDEF_TOPLAM - len(dogal_egitim))] + dogal_egitim
    dogrulama = dogrulama[:DOGRULAMA_ORNEK] + dogal_dog
    rng.shuffle(egitim)
    rng.shuffle(dogrulama)

    # Model tabanlı zor negatifler (varsa): örneklerin yarısında negatif değişir
    zor_dosya = CIKTI / "zor_negatifler.json"
    zor_degisen = 0
    if zor_dosya.exists():
        zor = json.loads(zor_dosya.read_text(encoding="utf-8"))
        zor_degisen = zor_negatif_uygula(egitim, zor, ZOR_NEGATIF_ORANI, random.Random(TOHUM + 1))

    for ad, veri in (("egitim", egitim), ("dogrulama", dogrulama)):
        with open(CIKTI / f"{ad}.jsonl", "w", encoding="utf-8") as f:
            for s in veri:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

    baslik_haritasi = dict(zip(df["urun_id"], df["baslik_temiz"]))
    sat = [
        f"Eğitim örneği: {len(egitim)} | doğrulama örneği: {len(dogrulama)}",
        f"Eğitim kategorisi: {len({s['kategori'] for s in egitim})} | ayrılan doğrulama kategorisi: "
        f"{len(dog_kat)} (doğrulamada görünen: {len({s['kategori'] for s in dogrulama})})",
        f"Dışlanan kategori: {len(dislanan)}",
        f"Test sorgusuyla eşleşip atılan örnek: {sorgu_atilan}",
        f"Doğal sorgu: {sum(len(v) for v in dogal.values())} kullanıldı / {len(dogal)} kategori "
        f"(ham {sum(len(v) for v in dogal_ham.values())}); geçersiz kategoriden atılan: "
        f"{dogal_sayac['kategori_atilan']}; test sorgusuyla eşleşip atılan: {dogal_sayac['test_sorgusu_atilan']}",
        f"Doğal örnek: eğitim {len(dogal_egitim)} | doğrulama {len(dogal_dog)} "
        f"(doğrulamaya ayrılan doğal kategori: {len(dogal_dog_kat)})",
        f"Zor negatif (model_zor) uygulanan örnek: {zor_degisen}"
        + ("" if zor_dosya.exists() else " (zor_negatifler.json yok)"),
        "Tür (eğitim): " + json.dumps(Counter(s["tur"] for s in egitim), ensure_ascii=False),
        "Negatif türü (eğitim): " + json.dumps(Counter(s["negatif_turu"] for s in egitim), ensure_ascii=False),
        "", "15 rastgele örnek (sorgu | pozitif | negatif):",
    ]
    for s in rng.sample(egitim, min(15, len(egitim))):
        sat.append(f"[{s['tur']}/{s['negatif_turu']}] {s['sorgu']} | {baslik_haritasi[s['pozitif']]} "
                   f"| {baslik_haritasi[s['negatif']]}")
    metin = "\n".join(sat)
    (CIKTI / "ozet.txt").write_text(metin, encoding="utf-8")
    print(metin)


if __name__ == "__main__":
    main()
