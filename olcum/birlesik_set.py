"""Dağınık sorgu setlerini tek "eğitim 200 / test 135" setinde toplar (yalnız okur, kaynak dosyalara dokunmaz).

Kullanım (proje kökünden; torch/lightgbm gerekmez):
    source .venv/bin/activate && python olcum/birlesik_set.py
Çıktılar (olcum/): sorgular_birlesik.csv, etiketler_birlesik.csv, ltr_ozellikler_30_birlesik.parquet,
sistem_sonuclari_birlesik.json, rerank_puanlari_birlesik.json.

Bölme kuralları:
- egitim: ana 74 + yeni Y (alakalı etiketi olmayanlar hariç) + ek_sorgular'da bolum=egitim olan U sorguları.
- test: V ve E (fiyat/renk sorguları hariç; eğitimle >= eşik ortak adayı olanlar hariç) + ek'te bolum=test + U066.
- disarida: neden = alakali_yok | fiyat_renk | cakisma | yedek_cakisma.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import pandas as pd  # noqa: E402

from olcum.dogrulama_kume import en_cok_ortak  # noqa: E402

OLCUM = KOK / "olcum"
CAKISMA_ESIGI = 10
FIYAT_RENK = {"E010", "E019", "E020", "E059", "E066"}
BEKLENEN = {"egitim": 200, "egitim_191": 191, "test": 135, "test_dog": 54, "test_el": 64, "test_ek": 17,
            "alakali_yok": 3}

# kaynak adı -> (sorgu dosyası, etiket dosyası, özellik dosyası, sistem sonuç/rerank soneki)
KAYNAKLAR = {
    "ana": ("test_sorgulari.csv", "etiketler.csv", "ltr_ozellikler_30.parquet", ""),
    "yeni": ("yeni_sorgular.csv", "etiketler_yeni.csv", "ltr_ozellikler_30_yeni.parquet", "_yeni"),
    "dog": ("dogrulama_sorgulari.csv", "etiketler_dog.csv", "ltr_ozellikler_30_dog.parquet", "_dog"),
    "el": ("el_sorgulari.csv", "etiketler_el.csv", "ltr_ozellikler_30_el.parquet", "_el"),
    "ek": ("ek_sorgular.csv", "etiketler_ek.csv", "ltr_ozellikler_30_ek.parquet", "_ek"),
    "ekyedek": ("ek_yedek_sorgular.csv", "etiketler_ekyedek.csv", "ltr_ozellikler_30_ekyedek.parquet", "_ekyedek"),
}
SORGU_SUTUNLARI = ["sorgu_id", "zorluk", "tur", "sorgu", "beklenen"]
YEDEK_TEST = {"U066"}  # yedek dosyasından yalnız bu kullanılır; U290, U208 çakışma nedeniyle dışarıda


def bolum_ata(sorgular, alakali, ortak=None, esik=CAKISMA_ESIGI, fiyat_renk=FIYAT_RENK):
    """sorgular: sorgu_id, kaynak (ana|yeni|dog|el|ek), ek_bolum (yalnız ek: egitim|test|cakisma|yedek_cakisma) sütunlu.

    alakali: alakalı (etiket >= 1) ürünü olan sorgu kümesi; ortak: {sorgu_id: eğitimle en çok ortak aday} (yoksa boş).
    V ve E için ortak >= esik ise çakışma olarak dışarıda kalır. -> bolum, neden, en_cok_ortak eklenmiş kopya.
    """
    ortak = ortak or {}
    bolumler, nedenler = [], []
    for r in sorgular.itertuples():
        bolum, neden = "test", ""
        if r.kaynak == "ana":
            bolum = "egitim"
        elif r.kaynak == "yeni":
            bolum, neden = ("egitim", "") if r.sorgu_id in alakali else ("disarida", "alakali_yok")
        elif r.kaynak == "ek":
            if r.ek_bolum in ("egitim", "test"):
                bolum = r.ek_bolum
            elif r.ek_bolum in ("cakisma", "yedek_cakisma"):
                bolum, neden = "disarida", r.ek_bolum
            else:
                raise ValueError(f"bilinmeyen ek bolum: {r.sorgu_id} {r.ek_bolum!r}")
        elif r.kaynak == "el" and r.sorgu_id in fiyat_renk:
            bolum, neden = "disarida", "fiyat_renk"
        elif r.kaynak not in ("dog", "el"):
            raise ValueError(f"bilinmeyen kaynak: {r.sorgu_id} {r.kaynak!r}")
        if bolum == "test" and r.kaynak in ("dog", "el") and ortak.get(r.sorgu_id, 0) >= esik:
            bolum, neden = "disarida", "cakisma"
        bolumler.append(bolum)
        nedenler.append(neden)
    sonuc = sorgular.copy()
    sonuc["bolum"], sonuc["neden"] = bolumler, nedenler
    sonuc["en_cok_ortak"] = sonuc["sorgu_id"].map(ortak)
    return sonuc


def sozluk_birlestir(parcalar):
    """parcalar: [(ad, {anahtar: deger})] -> tek sözlük; aynı anahtar iki parçada varsa ValueError."""
    sonuc, gelen = {}, {}
    for ad, d in parcalar:
        for k, v in d.items():
            if k in sonuc:
                raise ValueError(f"sorgu kimliği çakışıyor: {k!r} ({gelen[k]} ve {ad})")
            sonuc[k] = v
            gelen[k] = ad
    return sonuc


def sistemleri_birlestir(parcalar, tutulacak):
    """parcalar: [(ad, sistem_sonuclari sözlüğü)] -> {sistem: {sorgu_id: liste}} yalnız tutulacak sorgularla."""
    sistemler = None
    for ad, p in parcalar:
        if sistemler is None:
            sistemler = {s: [] for s in p["sistemler"]}
        elif set(p["sistemler"]) != set(sistemler):
            raise ValueError(f"sistem kümeleri uyuşmuyor: {ad}")
        for s, d in p["sistemler"].items():
            sistemler[s].append((ad, {q: v for q, v in d.items() if q in tutulacak}))
    return {s: sozluk_birlestir(l) for s, l in sistemler.items()}


def rerank_birlestir(parcalar, tutulacak):
    """parcalar: [(ad, rerank_puanlari sözlüğü)] -> {"puanlar": {siralayici: {sorgu_id: {urun_id: puan}}}, "sureler": {ad: ...}}."""
    siralayicilar = set(parcalar[0][1]["puanlar"])
    for ad, p in parcalar:
        if set(p["puanlar"]) != siralayicilar:
            raise ValueError(f"sıralayıcı kümeleri uyuşmuyor: {ad}")
    puanlar = {m: sozluk_birlestir([(ad, {q: v for q, v in p["puanlar"][m].items() if q in tutulacak})
                                    for ad, p in parcalar]) for m in siralayicilar}
    return {"puanlar": puanlar, "sureler": {ad: p.get("sureler") for ad, p in parcalar}}


def alakali_sorgular(etiket_df):
    """En az bir etiketi >= 1 olan sorgu kimlikleri."""
    return set(etiket_df.loc[etiket_df["etiket"].astype(int) >= 1, "sorgu_id"])


def _oku(dosya):
    return pd.read_csv(OLCUM / dosya, encoding="utf-8-sig", dtype=str).fillna("")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    # 1) sorgular
    parcalar = []
    for kaynak, (sorgu_d, _, _, _) in KAYNAKLAR.items():
        d = _oku(sorgu_d)
        if kaynak == "ekyedek":
            d = d.assign(ek_bolum=["test" if s in YEDEK_TEST else "yedek_cakisma" for s in d["sorgu_id"]])
            kaynak = "ek"
        elif kaynak == "ek":
            d = d.assign(ek_bolum=d["bolum"])
        else:
            d = d.assign(ek_bolum="")
        parcalar.append(d[SORGU_SUTUNLARI + ["ek_bolum"]].assign(kaynak=kaynak))
    sorgular = pd.concat(parcalar, ignore_index=True)
    assert not sorgular["sorgu_id"].duplicated().any(), \
        f"sorgu kimliği çakışması: {sorgular[sorgular['sorgu_id'].duplicated()]['sorgu_id'].tolist()}"

    # 2) etiketler (alakalı olan sorgular) ve özellik tabloları
    etiketler = {k: _oku(v[1]) for k, v in KAYNAKLAR.items()}
    alakali = set().union(*(alakali_sorgular(e) for e in etiketler.values()))
    ozellik = {k: pd.read_parquet(OLCUM / v[2]) for k, v in KAYNAKLAR.items()}
    kume = [set(d.columns) for d in ozellik.values()]
    assert all(k == kume[0] for k in kume), "özellik tablolarının sütunları farklı"
    tum_ozellik = pd.concat(ozellik.values(), ignore_index=True)

    # 3) bölüm: önce çakışmasız atama, sonra test adaylarının eğitimle ortak adayı
    ilk = bolum_ata(sorgular, alakali)
    egitim_ids = set(ilk.loc[ilk["bolum"] == "egitim", "sorgu_id"])
    aday_ids = set(ilk.loc[ilk["bolum"] == "test", "sorgu_id"])
    assert len(egitim_ids) == BEKLENEN["egitim"], f"eğitim {len(egitim_ids)} sorgu, beklenen {BEKLENEN['egitim']}"
    egitim_ozellik = tum_ozellik[tum_ozellik["sorgu_id"].isin(egitim_ids)]
    ortak = en_cok_ortak(tum_ozellik[tum_ozellik["sorgu_id"].isin(aday_ids)], egitim_ozellik)
    son = bolum_ata(sorgular, alakali, ortak)

    # 4) sayı denetimi
    bolum_say = son.groupby(["bolum", "kaynak"]).size()
    say = lambda b, k=None: int(((son["bolum"] == b) & ((son["kaynak"] == k) if k else True)).sum())  # noqa: E731
    gercek = {"egitim": say("egitim"), "egitim_191": say("egitim") - say("egitim", "ek"), "test": say("test"),
              "test_dog": say("test", "dog"), "test_el": say("test", "el"), "test_ek": say("test", "ek"),
              "alakali_yok": int((son["neden"] == "alakali_yok").sum())}
    assert gercek == BEKLENEN, f"sayılar beklenenden farklı: gercek={gercek} beklenen={BEKLENEN}"
    assert set(son.loc[son["neden"] == "alakali_yok", "sorgu_id"]) == {"Y041", "Y103", "Y107"}, "alakali_yok sorguları beklenenden farklı"

    # 5) çıktılar
    tut = set(son.loc[son["bolum"] != "disarida", "sorgu_id"])
    son[SORGU_SUTUNLARI + ["kaynak", "bolum", "neden", "en_cok_ortak"]].to_csv(
        OLCUM / "sorgular_birlesik.csv", index=False, encoding="utf-8-sig")
    kaynak_haritasi = son.set_index("sorgu_id")["kaynak"].to_dict()
    bolum_haritasi = son.set_index("sorgu_id")["bolum"].to_dict()

    ortak_sutun = ["sorgu_id", "zorluk", "sorgu", "urun_id", "baslik", "kategori_yolu", "renk", "cinsiyet", "etiket", "not"]
    etk = pd.concat([e[e["sorgu_id"].isin(tut)][ortak_sutun] for e in etiketler.values()], ignore_index=True)
    assert not etk.duplicated(["sorgu_id", "urun_id"]).any(), "etiket satırı çakışıyor (sorgu, ürün)"
    etk["kaynak"] = etk["sorgu_id"].map(kaynak_haritasi)
    etk.to_csv(OLCUM / "etiketler_birlesik.csv", index=False, encoding="utf-8-sig")

    oz = tum_ozellik[tum_ozellik["sorgu_id"].isin(tut)].copy()
    assert not oz.duplicated(["sorgu_id", "urun_id"]).any(), "özellik satırı çakışıyor (sorgu, ürün)"
    oz["bolum"] = oz["sorgu_id"].map(bolum_haritasi)
    oz["kaynak"] = oz["sorgu_id"].map(kaynak_haritasi)
    oz = oz.sort_values(["sorgu_id", "rrf_sira"]).reset_index(drop=True)
    oz.to_parquet(OLCUM / "ltr_ozellikler_30_birlesik.parquet", index=False)
    assert set(oz["sorgu_id"]) == tut, "özellik tablosunda eksik sorgu var"

    sonuc_parca = [(k, json.load(open(OLCUM / f"sistem_sonuclari{v[3]}.json", encoding="utf-8"))) for k, v in KAYNAKLAR.items()]
    rerank_parca = [(k, json.load(open(OLCUM / f"rerank_puanlari{v[3]}.json", encoding="utf-8"))) for k, v in KAYNAKLAR.items()]
    meta = {"kaynak_dosyalari": {k: f"sistem_sonuclari{KAYNAKLAR[k][3]}.json" for k in KAYNAKLAR},
            "tarih": datetime.now().isoformat(timespec="seconds"), "sorgu_sayisi": len(tut)}
    sistemler = sistemleri_birlestir(sonuc_parca, tut)
    with open(OLCUM / "sistem_sonuclari_birlesik.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "sistemler": sistemler}, f, ensure_ascii=False)
    rr = rerank_birlestir(rerank_parca, tut)
    rr["meta"] = {**meta, "kaynak_dosyalari": {k: f"rerank_puanlari{KAYNAKLAR[k][3]}.json" for k in KAYNAKLAR}}
    with open(OLCUM / "rerank_puanlari_birlesik.json", "w", encoding="utf-8") as f:
        json.dump(rr, f, ensure_ascii=False)

    print("Bölüm x kaynak")
    print(son.pivot_table(index="bolum", columns="kaynak", values="sorgu_id", aggfunc="count", fill_value=0, margins=True).to_string())
    print("\nDışarıda nedenleri")
    print(son[son["bolum"] == "disarida"]["neden"].value_counts().to_string())
    print(f"\nToplam sorgu {len(son)} | etiket satırı {len(etk)} | özellik satırı {len(oz)}")
    print("Yazıldı: sorgular_birlesik.csv, etiketler_birlesik.csv, ltr_ozellikler_30_birlesik.parquet, "
          "sistem_sonuclari_birlesik.json, rerank_puanlari_birlesik.json")


if __name__ == "__main__":
    main()
