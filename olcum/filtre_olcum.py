"""Sorgu anlama filtrelerinin etkisini ölçer: her sorgu filtreli ve filtresiz aranır, ilk 10 beklenen kısıtlarla karşılaştırılır.

Kullanım (proje kökünden):
    python olcum/filtre_olcum.py
Girdiler: olcum/filtreli_sorgular.csv (elle yazılmış beklenen kısıtlar), olcum/filtreli_etiketler.csv (isteğe bağlı)
Çıktılar: olcum/filtre_sonuclari.csv, olcum/filtre_ozet.csv, olcum/filtreli_etiketsiz.csv
"""
import argparse
import math
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from arama.hat import AramaHatti  # noqa: E402
from arama.metin import tr_kucuk  # noqa: E402

OLCUM = KOK / "olcum"
K = 10
MODLAR = [("filtreli", True), ("filtresiz", False)]
METRIKLER = [
    "fiyat_uyum", "renk_celismeyen", "renk_kesin", "cinsiyet_celismeyen", "cinsiyet_kesin", "tum_kisit",
]
ESKI_SORGULAR = {f"F{i:02d}" for i in range(1, 17)}  # ilk 16 sorgu: eski sonuçlarla karşılaştırılabilirlik için ayrı raporlanır
ETIKETSIZ_SUTUNLAR = ["sorgu_id", "sorgu", "urun_id", "baslik", "kategori_yolu", "renk", "cinsiyet", "fiyat"]


def _sayi(deger):
    """Boş/NaN -> None, aksi halde float."""
    if deger is None or (isinstance(deger, float) and math.isnan(deger)):
        return None
    s = str(deger).strip()
    return float(s.replace(",", ".")) if s else None


def _ayni_sayi(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) < 1e-9


def fiyat_uygun(fiyat, fmin, fmax):
    """Kısıt yoksa True; fiyat bilinmiyorsa kısıt varken False."""
    if fmin is None and fmax is None:
        return True
    f = pd.to_numeric(fiyat, errors="coerce")
    if pd.isna(f):
        return False
    return (fmin is None or f >= fmin) and (fmax is None or f <= fmax)


def _renk_kumesi(beklenen):
    """"Siyah|Beyaz" -> {"siyah", "beyaz"}; boş -> boş küme."""
    return {tr_kucuk(r).strip() for r in str(beklenen or "").split("|")} - {""}


def renk_durumu(renk, beklenen):
    """-> 'yok' (kısıt yok) | 'kesin' | 'belirsiz' (boş / çok renkli) | 'celisen'."""
    if not beklenen:
        return "yok"
    r = tr_kucuk(renk).strip()
    if r in _renk_kumesi(beklenen):  # beklenen "Siyah|Beyaz" gibi birden çok renk olabilir
        return "kesin"
    if r in ("", "çok renkli"):
        return "belirsiz"
    return "celisen"


def cinsiyet_durumu(cinsiyet, beklenen):
    """-> 'yok' (kısıt yok) | 'kesin' | 'belirsiz' (boş / unisex) | 'celisen'."""
    if not beklenen:
        return "yok"
    c = tr_kucuk(cinsiyet).strip()
    if c == tr_kucuk(beklenen):
        return "kesin"
    if c in ("", "unisex"):
        return "belirsiz"
    return "celisen"


def oran(sayi, toplam):
    return sayi / toplam if toplam else float("nan")


def metrikler(satirlar):
    """Bir sorgu-mod için ilk 10 satırından kısıt metrikleri. Boş liste -> NaN.

    tum_kisit yalnızca "uyan" (ve filtresiz modda tüm) satırlar üzerinden hesaplanır: "yakın" ürünlerde
    renk/cinsiyet kısıtı beklenmez.
    """
    n = len(satirlar)
    uyan = [s for s in satirlar if s.get("filtre_durumu") != "yakin"]
    rd = [s["renk_durum"] for s in satirlar]
    cd = [s["cinsiyet_durum"] for s in satirlar]
    return {
        "fiyat_uyum": oran(sum(s["fiyat_ok"] for s in satirlar), n),
        "renk_celismeyen": oran(sum(d != "celisen" for d in rd), n),
        "renk_kesin": oran(sum(d in ("kesin", "yok") for d in rd), n),
        "cinsiyet_celismeyen": oran(sum(d != "celisen" for d in cd), n),
        "cinsiyet_kesin": oran(sum(d in ("kesin", "yok") for d in cd), n),
        "tum_kisit": oran(sum(s["fiyat_ok"] and s["renk_durum"] != "celisen" and s["cinsiyet_durum"] != "celisen"
                              for s in uyan), len(uyan)),
    }


def ayristirici_kontrol(filtreler, beklenen):
    """Bulunan filtreler beklenenle aynı mı? -> (dogru, bulunan_metin)."""
    f = filtreler or {}
    b_min, b_max = _sayi(beklenen["fiyat_min"]), _sayi(beklenen["fiyat_max"])
    b_renk = _renk_kumesi(beklenen["renk"])
    b_cins = tr_kucuk(beklenen["cinsiyet"]).strip()
    bulunan_renk = {tr_kucuk(r).strip() for r in f.get("renk") or []} - {""}
    bulunan_cins = tr_kucuk(f.get("cinsiyet")).strip()
    dogru = (
        _ayni_sayi(f.get("fiyat_min"), b_min) and _ayni_sayi(f.get("fiyat_max"), b_max)
        and bulunan_renk == b_renk and bulunan_cins == b_cins
    )
    kontrol = beklenen["grup"] == "kontrol"
    if kontrol:  # kontrol sorgularında hiç filtre "var" olmamalı
        dogru = dogru and not f.get("var", False)
    metin = (f"fiyat={f.get('fiyat_min')}-{f.get('fiyat_max')} renk={sorted(bulunan_renk) or '-'} "
             f"cinsiyet={bulunan_cins or '-'} var={f.get('var', False)}")
    return bool(dogru), metin


def dcg(kazanclar):
    """Kazanç = 2^rel - 1, indirim = log2(sıra + 1) (degerlendir.py ile aynı)."""
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(kazanclar))


def tur_olcumleri(ilk_idler, etiket):
    """-> (tur_p@10, nDCG@10); etiketli ürünü olmayan sorgu için NaN."""
    nan = float("nan")
    if not etiket:
        return nan, nan
    rel = [etiket.get(u, 0) for u in ilk_idler[:K]]
    ideal = dcg(sorted(etiket.values(), reverse=True)[:K])
    ndcg = dcg(rel) / ideal if ideal > 0 else nan
    return oran(sum(r >= 1 for r in rel), len(rel)), ndcg


def ortalama(degerler):
    d = [x for x in degerler if not pd.isna(x)]
    return float(np.mean(d)) if d else float("nan")


def bicim(x):
    return "  -  " if pd.isna(x) else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser(description="Filtre ölçümü.")
    ap.add_argument("--profil", default=None, help="hat profili (hafif | tam); verilmezse ayardaki profil")
    ap.add_argument("--etiketler", default=None, help="etiket dosyası (varsayılan olcum/filtreli_etiketler.csv)")
    args = ap.parse_args()
    ek = f"_{args.profil}" if args.profil else ""  # profil verilince resmi çıktıların üzerine yazılmaz
    sys.stdout.reconfigure(encoding="utf-8")
    sorgular = pd.read_csv(OLCUM / "filtreli_sorgular.csv", encoding="utf-8-sig", dtype=str).fillna("")

    hat = AramaHatti(**({"profil": args.profil} if args.profil else {}))
    print(f"Isınma: {hat.isinma()} ms")

    etiket_dosya = Path(args.etiketler) if args.etiketler else OLCUM / "filtreli_etiketler.csv"
    etiketler = None  # sorgu_id -> {urun_id: etiket}
    if etiket_dosya.exists():
        etk = pd.read_csv(etiket_dosya, encoding="utf-8-sig", dtype=str).fillna("")
        etiketler = {}
        for r in etk.itertuples():
            if r.etiket != "":
                etiketler.setdefault(r.sorgu_id, {})[int(r.urun_id)] = int(r.etiket)

    satirlar = []     # ilk 10 ürün satırları (konsol + CSV)
    ozet_satirlari = []
    ilk_kumeler = {}  # (sorgu_id, mod) -> ilk 10 urun_id kümesi (kontrol karşılaştırması)
    ilk_listeler = {}
    tur_bilgi = {}    # sorgu_id -> (tür kategorileri, gevşetildi mi, gevşetilenler, tür sorgusu)
    for b in sorgular.to_dict("records"):
        sid, fmin, fmax = b["sorgu_id"], _sayi(b["fiyat_min"]), _sayi(b["fiyat_max"])
        ozet = {"sorgu_id": sid, "sorgu": b["sorgu"], "grup": b["grup"]}
        for mod, filtre_acik in MODLAR:
            r = hat.ara(b["sorgu"], filtre=filtre_acik)
            sonuc = r["sonuc"]
            ilk = sonuc.head(K)
            durumlar = ilk["filtre_durumu"].tolist() if "filtre_durumu" in ilk.columns else [""] * len(ilk)
            mod_satirlari = []
            for sira, (uid, durum) in enumerate(zip(ilk["urun_id"].tolist(), durumlar), start=1):
                u = hat.urunler.loc[uid]
                satir = {
                    "sorgu_id": sid, "mod": mod, "sira": sira, "urun_id": int(uid), "filtre_durumu": durum,
                    "baslik": u["baslik"], "kategori_yolu": u["kategori_yolu"],
                    "renk": u["renk"], "cinsiyet": u["cinsiyet"], "fiyat": u["fiyat"],
                    "fiyat_ok": fiyat_uygun(u["fiyat"], fmin, fmax),
                    "renk_durum": renk_durumu(u["renk"], b["renk"]),
                    "cinsiyet_durum": cinsiyet_durumu(u["cinsiyet"], b["cinsiyet"]),
                    "etiket": "",
                }
                if etiketler is not None and uid in etiketler.get(sid, {}):
                    satir["etiket"] = etiketler[sid][uid]
                mod_satirlari.append(satir)
            satirlar.extend(mod_satirlari)
            ids = [s["urun_id"] for s in mod_satirlari]
            ilk_kumeler[(sid, mod)] = set(ids)
            ilk_listeler[(sid, mod)] = ids

            m = metrikler(mod_satirlari)
            for ad, d in m.items():
                ozet[f"{ad}_{mod}"] = d
            ozet[f"sonuc_sayisi_{mod}"] = len(sonuc)
            if etiketler is not None:
                p, nd = tur_olcumleri(ids, etiketler.get(sid, {}))
                ozet[f"tur_p_{mod}"], ozet[f"ndcg_{mod}"] = p, nd
            if filtre_acik:
                ozet["ayristirici_dogru"], ozet["bulunan"] = ayristirici_kontrol(r["filtreler"], b)
                f = r["filtreler"] or {}
                ozet["uyan_sayisi"] = sum(d == "uyan" for d in durumlar)
                ozet["yakin_sayisi"] = sum(d == "yakin" for d in durumlar)
                tur_bilgi[sid] = (f.get("tur_kategorileri"), f.get("gevsetildi", False), f.get("gevsetilen") or [],
                                  f.get("tur_sorgusu"))
        ozet_satirlari.append(ozet)

    # 1) İlk 10 ürün satırları
    sonuc_df = pd.DataFrame(satirlar)
    sonuc_df.to_csv(OLCUM / f"filtre_sonuclari{ek}.csv", index=False, encoding="utf-8-sig")
    for (sid, mod), g in sonuc_df.groupby(["sorgu_id", "mod"], sort=False):
        sorgu = sorgular.loc[sorgular["sorgu_id"] == sid, "sorgu"].iloc[0]
        print(f"\n[{sid}] {sorgu}  ({mod})")
        if mod == "filtreli" and sid in tur_bilgi:
            kat, gevsetildi, gevsetilen, tur_sorgusu = tur_bilgi[sid]
            print(f"  tür kategorileri: {kat if kat else '(yok: belirsiz sorgu / koruma kapalı)'} | "
                  f"tür sorgusu: {tur_sorgusu if tur_sorgusu else '(tam sorgu)'} | "
                  f"gevşetme: {'evet ' + str(gevsetilen) if gevsetildi else 'hayır'}")
        for s in g.itertuples():
            print(f"  {s.sira:>2}. {str(s.baslik)[:60]:<60} | {s.renk} | {s.cinsiyet} | {s.fiyat} "
                  f"| fiyat_ok={s.fiyat_ok} renk={s.renk_durum} cins={s.cinsiyet_durum}"
                  + (f" | {s.filtre_durumu}" if s.filtre_durumu else "")
                  + (f" | etiket={s.etiket}" if s.etiket != "" else ""))

    # 2) Özet tablo
    ozet_df = pd.DataFrame(ozet_satirlari)
    sayisal = [c for c in ozet_df.columns if c not in ("sorgu_id", "sorgu", "grup", "ayristirici_dogru", "bulunan")
               and not c.startswith("sonuc_sayisi")]
    genel = {"sorgu_id": "GENEL", "sorgu": "(ortalama)", "grup": "",
             "ayristirici_dogru": float(ozet_df["ayristirici_dogru"].mean())}
    for c in sayisal + [c for c in ozet_df.columns if c.startswith("sonuc_sayisi")]:
        genel[c] = ortalama(ozet_df[c])
    genel_satirlari = [genel]
    for ad, maske in (("GENEL_ESKI", ozet_df["sorgu_id"].isin(ESKI_SORGULAR)),
                      ("GENEL_YENI", ~ozet_df["sorgu_id"].isin(ESKI_SORGULAR))):
        if maske.any():
            g = {"sorgu_id": ad, "sorgu": f"(ortalama, {int(maske.sum())} sorgu)", "grup": "",
                 "ayristirici_dogru": float(ozet_df.loc[maske, "ayristirici_dogru"].mean())}
            for c in sayisal + [c for c in ozet_df.columns if c.startswith("sonuc_sayisi")]:
                g[c] = ortalama(ozet_df.loc[maske, c])
            genel_satirlari.append(g)
    ozet_df = pd.concat([ozet_df, pd.DataFrame(genel_satirlari)], ignore_index=True)
    ozet_df.round(4).to_csv(OLCUM / f"filtre_ozet{ek}.csv", index=False, encoding="utf-8-sig")

    print("\n\nÖZET (filtreli / filtresiz, ilk 10)")
    baslik = f"{'id':<5}{'dogru':<7}" + "".join(f"{m[:11]:>19}" for m in METRIKLER) + f"{'sonuc':>12}"
    print(baslik)
    print(" " * 12 + "".join(f"{'filtreli':>10}{'filtresiz':>9}" for _ in METRIKLER) + f"{'f / fsz':>12}{'uyan':>6}{'yakın':>6}")
    for r in ozet_df.to_dict("records"):
        dogru = r["ayristirici_dogru"]
        dogru = f"{dogru:.2f}" if r["sorgu_id"].startswith("GENEL") else ("evet" if dogru else "HAYIR")
        hucre = "".join(f"{bicim(r[f'{m}_filtreli']):>10}{bicim(r[f'{m}_filtresiz']):>9}" for m in METRIKLER)
        sayi = f"{r['sonuc_sayisi_filtreli']:.0f} / {r['sonuc_sayisi_filtresiz']:.0f}"
        uy, ya = r.get("uyan_sayisi"), r.get("yakin_sayisi")
        uy_ya = f"{uy:>6.1f}{ya:>6.1f}" if r["sorgu_id"].startswith("GENEL") else f"{uy:>6.0f}{ya:>6.0f}"
        print(f"{r['sorgu_id']:<5}{dogru:<7}{hucre}{sayi:>12}{uy_ya}")
    print("\nAyrıştırıcı hataları:")
    hatali = [r for r in ozet_satirlari if not r["ayristirici_dogru"]]
    for r in hatali:
        print(f"  {r['sorgu_id']} \"{r['sorgu']}\" -> {r['bulunan']}")
    if not hatali:
        print("  yok")

    # 3) Kontrol sorguları: filtreli ve filtresiz ilk 10 özdeş mi
    print("\nKontrol sorguları (filtreli ilk 10 == filtresiz ilk 10?)")
    for b in sorgular[sorgular["grup"] == "kontrol"].to_dict("records"):
        sid = b["sorgu_id"]
        kume = ilk_kumeler[(sid, "filtreli")] == ilk_kumeler[(sid, "filtresiz")]
        sira = ilk_listeler[(sid, "filtreli")] == ilk_listeler[(sid, "filtresiz")]
        print(f"  {sid} \"{b['sorgu']}\": aynı küme={'evet' if kume else 'HAYIR'}, aynı sıra={'evet' if sira else 'HAYIR'}")

    # 4) Tür doğruluğu
    if etiketler is not None:
        print("\nTür doğruluğu (etiket >= 1 oranı ve nDCG@10; etiketli ürünü olmayan sorgular atlanır)")
        gercek = ~ozet_df["sorgu_id"].str.startswith("GENEL")
        for ad, maske in (("tüm", gercek), ("eski (F01-F16)", gercek & ozet_df["sorgu_id"].isin(ESKI_SORGULAR)),
                          ("yeni (F17+)", gercek & ~ozet_df["sorgu_id"].isin(ESKI_SORGULAR))):
            if not maske.any():
                continue
            for mod, _ in MODLAR:
                p = ortalama(ozet_df.loc[maske, f"tur_p_{mod}"])
                nd = ortalama(ozet_df.loc[maske, f"ndcg_{mod}"])
                print(f"  {ad:<16}{mod:<10} tur_p@10={bicim(p)}  nDCG@10={bicim(nd)}")
    else:
        print(f"\n{etiket_dosya.name} yok; tür doğruluğu atlandı.")

    # Etiketlenecek (sorgu, ürün) çiftleri: tekrarsız; etiket dosyası varsa yalnızca etiketsizler
    cift = sonuc_df.drop_duplicates(["sorgu_id", "urun_id"])
    if etiketler is not None:
        cift = cift[[u not in etiketler.get(s, {}) for s, u in zip(cift["sorgu_id"], cift["urun_id"])]]
    sorgu_adi = sorgular.set_index("sorgu_id")["sorgu"]
    cift = cift.assign(sorgu=cift["sorgu_id"].map(sorgu_adi))[ETIKETSIZ_SUTUNLAR]
    if etiketler is None or len(cift):
        cift.to_csv(OLCUM / f"filtreli_etiketsiz{ek}.csv", index=False, encoding="utf-8-sig")
        print(f"Etiketlenecek çift: {len(cift)} -> olcum/filtreli_etiketsiz.csv")
    print(f"\nYazıldı: olcum/filtre_sonuclari{ek}.csv, olcum/filtre_ozet{ek}.csv")


if __name__ == "__main__":
    main()
