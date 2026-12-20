"""WANDS (Wayfair) İngilizce kıyaslaması: sistemleri çalıştırır ve etiketlere göre ölçer.

Kullanım (proje kökünden):
    python olcum/wands_olcum.py [--sinir N] [--degerlendir] [--rerank-yok]
Önkoşul: hazirla_wands.py, hazirlik.py --ayar en, hazirlik_vektor.py --ayar en e5 trendyol
Çıktılar: olcum/sistem_sonuclari_wands.json, olcum/wands_sonuclar_ozet.csv, olcum/wands_sonuclar_sorgu.csv
--sinir N: yalnızca ilk N sorgu (deneme); çıktı adlarına _deneme eklenir.
--degerlendir: modelleri çalıştırmadan mevcut JSON'dan yalnız ölçüm yapar.
--rerank-yok: BGE adımlarını atlar.
Yazım düzeltme yok: BM25'e ve modellere ham sorgu metni gider.
"""
import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))
sys.path.insert(0, str(KOK / "olcum"))

import pandas as pd  # noqa: E402

from aday_havuzu import _liste, _tablo  # noqa: E402
from arama.ayar import ayar_yukle, yol  # noqa: E402
from arama.birlestir import rrf  # noqa: E402
from arama.bm25 import BM25Arama  # noqa: E402
from arama.vektor import VektorArama  # noqa: E402
from arama.yeniden_sirala import YenidenSiralayici  # noqa: E402
from degerlendir import BASLIKLAR, K, METRIKLER, bootstrap, sorgu_olcumleri, tablo_yaz  # noqa: E402

OLCUM = KOK / "olcum"
KAYIT_DERINLIK = 50      # JSON'a yazılan liste uzunluğu (bm25 / vektör / rrf)
ILERLEME_ARALIGI = 50    # BGE ilerlemesi kaç sorguda bir basılır
SISTEMLER = [
    "bm25_yok", "bm25_snowball", "vektor_e5", "vektor_trendyol",
    "rrf_e5", "rrf_trendyol", "rrf3", "rerank_bge_e5", "rerank_bge_rrf3",
]
BM25_DIZINLERI = {"bm25_yok": ("yok", "bm25_yok.pkl"), "bm25_snowball": ("snowball_en", "bm25_snowball_en.pkl")}
# sistem -> (bm25 kaynağı, vektör modelleri)
RRF_TANIMLARI = {
    "rrf_e5": ("bm25_snowball", ["e5"]),
    "rrf_trendyol": ("bm25_snowball", ["trendyol"]),
    "rrf3": ("bm25_snowball", ["e5", "trendyol"]),
}
# sistem -> aday kaynağı (BGE ile yeniden sıralanır)
RERANK_TANIMLARI = {"rerank_bge_e5": "rrf_e5", "rerank_bge_rrf3": "rrf3"}
CIFTLER = [
    ("bm25_snowball", "bm25_yok"), ("vektor_trendyol", "vektor_e5"),
    ("rrf_e5", "bm25_snowball"), ("rrf_e5", "vektor_e5"), ("rrf3", "rrf_e5"),
    ("rerank_bge_e5", "rrf_e5"), ("rerank_bge_rrf3", "rrf3"), ("rerank_bge_rrf3", "vektor_trendyol"),
]


def sorgu_etiketsiz_orani(ilk, etiket):
    """İlk 10'daki etiketsiz ürün oranı (liste kısaysa listenin uzunluğuna göre)."""
    ilk = ilk[:K]
    return sum(1 for u in ilk if u not in etiket) / len(ilk) if ilk else float("nan")


def olc(sonuc, sorgular, etiketler):
    """Sorgu x sistem ölçüm tablosu (sorgu_id, sorgu, sistem, metrikler, etiketsiz)."""
    satirlar = []
    for r in sorgular.itertuples():
        etiket = etiketler.get(r.sorgu_id, {})
        for s, liste_s in sonuc.items():
            liste = sorted(liste_s.get(r.sorgu_id, []), key=lambda x: x[1])
            ilk = [int(x[0]) for x in liste[:K]]
            satirlar.append({
                "sorgu_id": r.sorgu_id, "sorgu": r.sorgu, "sistem": s,
                **sorgu_olcumleri(ilk, etiket),
                "etiketsiz_ilk10_orani": sorgu_etiketsiz_orani(ilk, etiket),
            })
    return pd.DataFrame(satirlar)


def calistir(ayar, sorgular, urunler, rerank, sureler):
    """Sistemleri çalıştırır; sistem -> sorgu_id -> [(urun_id, sira, puan)]."""
    klasor = yol(ayar, "dizin_klasoru")
    h, ys = ayar["hibrit"], ayar["yeniden_siralama"]
    sorgu_ids = list(sorgular["sorgu_id"])
    metin = dict(zip(sorgular["sorgu_id"], sorgular["sorgu"]))
    sonuc = {}

    # 1) BM25 (ham sorgu metni; BM25Arama kendi parcala'sını yapar)
    for ad, (kok, dosya_adi) in BM25_DIZINLERI.items():
        dosya = klasor / dosya_adi
        if not dosya.exists():
            warnings.warn(f"{dosya.name} yok; {ad} atlandı.")
            continue
        t0 = time.perf_counter()
        bm25 = BM25Arama.yukle(dosya)
        sonuc[ad] = {sid: _liste(bm25.ara(metin[sid], KAYIT_DERINLIK), "bm25_puani") for sid in sorgu_ids}
        sureler[ad] = time.perf_counter() - t0
        print(f"[{ad}] {sureler[ad]:.1f} sn")

    # 2) Vektör modelleri (tek tek yüklenir, bitince boşaltılır)
    for m in ("e5", "trendyol"):
        ad = f"vektor_{m}"
        k = klasor / ad
        if not (k / "faiss.index").exists():
            warnings.warn(f"{ad} dizini yok; atlandı.")
            continue
        t0 = time.perf_counter()
        vek = VektorArama.yukle(k, ayar, m)
        try:
            sonuc[ad] = {sid: _liste(vek.ara(metin[sid], KAYIT_DERINLIK), "vektor_puani") for sid in sorgu_ids}
        finally:
            vek.bosalt()
        sureler[ad] = time.perf_counter() - t0
        print(f"[{ad}] {sureler[ad]:.1f} sn")

    # 3) RRF birleşimleri
    for ad, (bm, vektorler) in RRF_TANIMLARI.items():
        gerekli = [bm] + [f"vektor_{m}" for m in vektorler]
        if not all(g in sonuc for g in gerekli):
            warnings.warn(f"{ad} için {', '.join(gerekli)} gerekli; atlandı.")
            continue
        t0 = time.perf_counter()
        sonuc[ad] = {}
        for sid in sorgu_ids:
            kaynaklar = {"bm25": _tablo(sonuc[bm][sid], "bm25_puani")}
            for m in vektorler:
                kaynaklar[f"v_{m}"] = _tablo(sonuc[f"vektor_{m}"][sid], "vektor_puani")
            birlesik = rrf(kaynaklar, k=h["rrf_k"]).head(KAYIT_DERINLIK)
            sonuc[ad][sid] = _liste(birlesik, "rrf_puani")
        sureler[ad] = time.perf_counter() - t0
        print(f"[{ad}] {sureler[ad]:.1f} sn")

    # 4) BGE ile yeniden sıralama (RRF'nin ilk aday_sayisi ürünü)
    if not rerank:
        print("BGE adımları atlandı (--rerank-yok).")
        return sonuc
    isler = [(ad, kay) for ad, kay in RERANK_TANIMLARI.items() if kay in sonuc]
    for ad, kay in RERANK_TANIMLARI.items():
        if kay not in sonuc:
            warnings.warn(f"{ad} için {kay} gerekli; atlandı.")
    if not isler:
        return sonuc
    ysr = YenidenSiralayici(ayar, "bge")
    try:
        for ad, kay in isler:
            t0 = time.perf_counter()
            sonuc[ad] = {}
            for i, sid in enumerate(sorgu_ids, 1):
                adaylar = pd.DataFrame({"urun_id": [u for u, _, _ in sonuc[kay][sid][: ys["aday_sayisi"]]]})
                s = ysr.sirala(metin[sid], adaylar, urunler)
                sonuc[ad][sid] = _liste(s, "rerank_puani")
                if i % ILERLEME_ARALIGI == 0 or i == len(sorgu_ids):
                    print(f"  [{ad}] {i}/{len(sorgu_ids)} sorgu, {time.perf_counter() - t0:.0f} sn")
            sureler[ad] = time.perf_counter() - t0
            print(f"[{ad}] {sureler[ad]:.1f} sn")
    finally:
        ysr.bosalt()
    return sonuc


def rapor(df, sorgular, sistemler):
    """Metrik tablosu, etiketsiz oranı ve bootstrap farklarını basar; CSV özetini döndürür."""
    ilk_s = df[df["sistem"] == sistemler[0]]
    olculen = int(ilk_s["ndcg10"].notna().sum())
    print(f"\nSorgu sayısı: {len(sorgular)} | nDCG ölçülen (en az bir alakalı etiketi olan): {olculen} "
          f"| NaN (alakalı etiketi yok, ortalamaya girmez): {len(ilk_s) - olculen}")
    print(f"MRR ölçülen (en az bir Exact etiketi olan): {int(ilk_s['mrr10'].notna().sum())}")

    genel = df.groupby("sistem")[METRIKLER + ["etiketsiz_ilk10_orani"]].mean().reindex(sistemler)
    print("\nGenel sonuçlar (sorgu ortalaması, * = en iyi)")
    tablo_yaz([(s, list(genel.loc[s, METRIKLER])) for s in sistemler], [BASLIKLAR[m] for m in METRIKLER])

    print("\nİlk 10'daki etiketsiz ürün oranı (etiketsiz ürün alakasız = 0 sayıldı; yüksek oran ölçümü kötümser yapar)")
    for s in sistemler:
        print(f"  {s:<17}{genel.loc[s, 'etiketsiz_ilk10_orani']:>8.3f}")

    print("\nEşleştirilmiş bootstrap (nDCG@10 ortalama farkı, %95 GA)")
    nd = df.pivot(index="sorgu_id", columns="sistem", values="ndcg10")
    for a, b in CIFTLER:
        if a not in nd or b not in nd:
            continue
        fark = (nd[a] - nd[b]).dropna().to_numpy()
        if len(fark) == 0:
            continue
        ort, alt, ust = bootstrap(fark)
        anlamli = "  anlamlı" if (alt > 0 or ust < 0) else ""
        print(f"  {a} − {b}: {ort:+.3f} [{alt:+.3f}, {ust:+.3f}] (n={len(fark)}){anlamli}")
    ozet = genel.copy()
    ozet.index.name = "sistem"
    return ozet


def main():
    ap = argparse.ArgumentParser(description="WANDS kıyaslaması.")
    ap.add_argument("--sinir", type=int, default=None, help="yalnızca ilk N sorgu (deneme)")
    ap.add_argument("--degerlendir", action="store_true", help="modelleri çalıştırmadan mevcut JSON'dan ölç")
    ap.add_argument("--rerank-yok", action="store_true", help="BGE adımlarını atla")
    args = ap.parse_args()
    ek = "_deneme" if args.sinir else ""
    sys.stdout.reconfigure(encoding="utf-8")

    ayar = ayar_yukle("en")
    sorgular = pd.read_csv(yol(ayar, "wands_sorgular"), encoding="utf-8-sig", dtype=str).fillna("")
    etk = pd.read_csv(yol(ayar, "wands_etiketler"), encoding="utf-8-sig", dtype=str).fillna("")
    etiketler = {}  # sorgu_id -> {urun_id: etiket}
    for r in etk.itertuples():
        etiketler.setdefault(r.sorgu_id, {})[int(r.urun_id)] = int(r.etiket)
    if args.sinir:
        sorgular = sorgular.head(args.sinir)

    json_yolu = OLCUM / f"sistem_sonuclari_wands{ek}.json"
    sureler = {}
    t_basla = time.perf_counter()
    if args.degerlendir:
        if not json_yolu.exists():
            print(f"HATA: {json_yolu.name} yok; önce --degerlendir olmadan çalıştırın.")
            sys.exit(1)
        with open(json_yolu, encoding="utf-8") as f:
            veri = json.load(f)
        sonuc = veri["sistemler"]
        kayitli = veri.get("meta", {}).get("sorgu_idleri")
        if kayitli:
            sorgular = sorgular[sorgular["sorgu_id"].isin(set(kayitli))]
    else:
        urunler = pd.read_parquet(yol(ayar, "urunler")).set_index("urun_id")
        sonuc = calistir(ayar, sorgular, urunler, not args.rerank_yok, sureler)
        cikti = {
            "meta": {
                "zaman": datetime.now().isoformat(timespec="seconds"),
                "sorgu_sayisi": len(sorgular),
                "sorgu_idleri": list(sorgular["sorgu_id"]),
                "vektor_surumleri": {m: ayar["vektor"]["modeller"][m]["surum"] for m in ("e5", "trendyol")},
                "siralayici_surumleri": {"bge": ayar["yeniden_siralama"]["modeller"]["bge"]["surum"]},
                "rrf_k": ayar["hibrit"]["rrf_k"], "aday_sayisi": ayar["yeniden_siralama"]["aday_sayisi"],
            },
            "sistemler": {a: {sid: [list(x) for x in l] for sid, l in d.items()} for a, d in sonuc.items()},
        }
        with open(json_yolu, "w", encoding="utf-8") as f:
            json.dump(cikti, f, ensure_ascii=False)
        print(f"Yazıldı: {json_yolu.name} ({time.perf_counter() - t_basla:.1f} sn)")

    sistemler = [s for s in SISTEMLER if s in sonuc]
    if not sistemler:
        print("HATA: ölçülecek sistem yok.")
        sys.exit(1)
    t0 = time.perf_counter()
    df = olc({s: sonuc[s] for s in sistemler}, sorgular, etiketler)
    ozet = rapor(df, sorgular, sistemler)
    ozet.round(4).to_csv(OLCUM / f"wands_sonuclar_ozet{ek}.csv", encoding="utf-8-sig")
    df[["sorgu_id", "sorgu", "sistem"] + METRIKLER + ["etiketsiz_ilk10_orani"]].round(4).to_csv(
        OLCUM / f"wands_sonuclar_sorgu{ek}.csv", index=False, encoding="utf-8-sig")
    sureler["olcum"] = time.perf_counter() - t0
    print(f"\nYazıldı: olcum/wands_sonuclar_ozet{ek}.csv, olcum/wands_sonuclar_sorgu{ek}.csv")
    print("Süreler (sn): " + ", ".join(f"{a}={s:.1f}" for a, s in sureler.items())
          + f" | toplam {time.perf_counter() - t_basla:.1f}")


if __name__ == "__main__":
    main()
