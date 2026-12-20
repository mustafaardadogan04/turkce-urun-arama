"""LightGBM sıralayıcının sorguya göre çapraz doğrulaması ve mevcut sıralayıcılarla karşılaştırma.

Kullanım (proje kökünden; macOS'ta libomp için torch'un kopyası kullanılabilir):
    DYLD_FALLBACK_LIBRARY_PATH=.venv/lib/python3.12/site-packages/torch/lib python olcum/ltr_cv.py [--aday 30] [--haric O06]
Girdi: olcum/ltr_ozellikler_<aday>.parquet (ltr_ozellik.py). Çıktı: ekrana tablo + olcum/ltr_sonuclari.csv.

Protokol: 5 katlı sorgu bazlı bölme (zorluk içinde dönüşümlü), 5 tekrar (farklı karıştırma); hiperparametreler
sabit (taranmaz). Her sorgunun nDCG@10'u tekrarlar üzerinden ortalanır; karşılaştırma sorgu bazlı bootstrap GA.
Özellik kümeleri: A = BGE'siz (orta profil girdileri), B = BGE'li (tam profil girdileri).
"""
import argparse
import sys
import warnings
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from olcum.degerlendir import K, bootstrap, sorgu_olcumleri  # noqa: E402

OLCUM = KOK / "olcum"
KATLAR, TEKRAR, TOHUM = 5, 5, 42
PARAM = dict(objective="lambdarank", n_estimators=100, learning_rate=0.05, num_leaves=7, min_child_samples=20,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=1, verbose=-1)

GRUPLAR = {
    "rrf": ["rrf_sira", "rrf_puani", "kaynak_sayisi", "bm25_sira", "bm25_puan", "trendyol_sira", "trendyol_puan",
            "ytu_vektor_sira", "ytu_vektor_puan"],
    "ytu_rr": ["ytu_rr", "ytu_rr_sira", "ytu_rr_norm", "ytu_rr_fark"],
    "bge_rr": ["bge_rr", "bge_rr_sira", "bge_rr_norm", "bge_rr_fark"],
    "uyum": ["sorgu_cinsiyet_var", "cinsiyet_uyumu", "sorgu_renk_var", "renk_uyumu", "baslik_ortusme", "marka_sorguda",
             "tur_payi", "sorgu_kelime_sayisi"],
    "urun": ["log_yorum", "guvenilir_puan", "log_fiyat", "goreli_fiyat"],
}
TUM = [c for g in GRUPLAR.values() for c in g]
KUME_A = [c for c in TUM if c not in GRUPLAR["bge_rr"]]
KUME_B = TUM


def minmax(v):
    v = np.asarray(v, float)
    a = v.max() - v.min()
    return (v - v.min()) / a if a > 0 else np.zeros_like(v)


def ndcg(df, siralama_puani, etiketler):
    """df: tek sorgunun adayları; siralama_puani: yüksek = üst. Etiketsiz = 0 (sorgu_olcumleri)."""
    sira = np.lexsort((df["rrf_sira"].to_numpy(), -np.asarray(siralama_puani)))  # eşitlikte RRF sırası
    ilk = df["urun_id"].to_numpy()[sira][:K].tolist()
    return sorgu_olcumleri(ilk, etiketler)["ndcg10"]


def katlari_bol(sorgular, zorluk, rng, grup=None):
    """Zorluk içinde karıştırıp dönüşümlü dağıtır -> {sorgu_id: kat}.

    grup verilirse ({sorgu_id: grup_no}) aynı gruptaki sorgular aynı kata gider (yakın sorgular eğitim/sınama ayrımını sızdırmasın).
    """
    if grup:
        gruplar = {}
        for s in sorgular:
            gruplar.setdefault(grup[s], []).append(s)
        sirali = list(gruplar.values())
        rng.shuffle(sirali)
        sirali.sort(key=len, reverse=True)  # büyük gruplar önce, her biri en az dolu kata
        doluluk = [0] * KATLAR
        kat = {}
        for uyeler in sirali:
            k = int(np.argmin(doluluk))
            doluluk[k] += len(uyeler)
            kat.update({s: k for s in uyeler})
        return kat
    kat = {}
    for z in sorted(set(zorluk.values())):
        ids = [s for s in sorgular if zorluk[s] == z]
        rng.shuffle(ids)
        for i, s in enumerate(ids):
            kat[s] = i % KATLAR
    return kat


def capraz_dogrula(df, ozellikler, etiket_sozluk, zorluk, aday_sayisi, sorgu_grup=None):
    """-> {sorgu_id: tekrarlar üzerinden ortalama nDCG@10}"""
    sorgular = sorted(df["sorgu_id"].unique())
    sonuc = {s: [] for s in sorgular}
    for t in range(TEKRAR):
        rng = np.random.default_rng(TOHUM + t)
        kat = katlari_bol(sorgular, zorluk, rng, sorgu_grup)
        for k in range(KATLAR):
            egitim = df[df["sorgu_id"].map(kat) != k]
            sinama = df[df["sorgu_id"].map(kat) == k]
            grup = egitim.groupby("sorgu_id", sort=False).size().to_numpy()
            m = lgb.LGBMRanker(**PARAM, random_state=TOHUM + t * 10 + k)
            m.fit(egitim[ozellikler], egitim["etiket"], group=grup)
            tahmin = m.predict(sinama[ozellikler])
            sinama = sinama.assign(tahmin=tahmin)
            for s, g in sinama.groupby("sorgu_id"):
                sonuc[s].append(ndcg(g, g["tahmin"].to_numpy(), etiket_sozluk[s]))
    return {s: float(np.mean(v)) for s, v in sonuc.items()}


def taban_cizgiler(df, etiket_sozluk):
    """Aynı aday kümesinde mevcut sıralamalar: rrf, orta (YTÜ), bge, tam (YTÜ+BGE puan ortalaması)."""
    sonuc = {"rrf": {}, "orta_ytu": {}, "bge": {}, "tam_ort": {}}
    for s, g in df.groupby("sorgu_id"):
        e = etiket_sozluk[s]
        sonuc["rrf"][s] = ndcg(g, -g["rrf_sira"].to_numpy(), e)
        sonuc["orta_ytu"][s] = ndcg(g, g["ytu_rr"].to_numpy(), e)
        sonuc["bge"][s] = ndcg(g, g["bge_rr"].to_numpy(), e)
        sonuc["tam_ort"][s] = ndcg(g, (minmax(g["ytu_rr"]) + minmax(g["bge_rr"])) / 2, e)
    return sonuc


def karsilastir(ad_a, a, ad_b, b):
    ids = sorted(set(a) & set(b))
    fark = np.array([a[s] - b[s] for s in ids if not (np.isnan(a[s]) or np.isnan(b[s]))])
    ort, alt, ust = bootstrap(fark)
    isaret = "  anlamlı" if (alt > 0 or ust < 0) else ""
    return f"  {ad_a} − {ad_b}: {ort:+.4f} [{alt:+.4f}, {ust:+.4f}]{isaret}"


def sorgu_gruplari(df, en_az_ortak=5):
    """Aday kümelerinde en az en_az_ortak ortak ürünü olan sorgular aynı gruba girer (bağlantılı bileşenler)."""
    ata = {s: s for s in df["sorgu_id"].unique()}

    def bul(x):
        while ata[x] != x:
            ata[x] = ata[ata[x]]
            x = ata[x]
        return x

    kume = df.groupby("sorgu_id")["urun_id"].apply(set).to_dict()
    ids = sorted(kume)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if len(kume[a] & kume[b]) >= en_az_ortak:
                ata[bul(a)] = bul(b)
    return {s: bul(s) for s in ids}


def etiketleri_oku(dosya):
    etk = pd.read_csv(OLCUM / dosya, encoding="utf-8-sig", dtype=str).fillna("")
    sozluk = {}
    for r in etk.itertuples():
        sozluk.setdefault(r.sorgu_id, {})[int(r.urun_id)] = int(r.etiket)
    return sozluk


def egit_ve_sinama(egitim, sinama, ozellikler, etiket_sozluk, tohum_sayisi=5):
    """egitim ile eğitip sinama sorgularını puanlar (birkaç tohumun ortalaması) -> {sorgu_id: nDCG@10}"""
    grup = egitim.groupby("sorgu_id", sort=False).size().to_numpy()
    tahmin = np.zeros(len(sinama))
    for t in range(tohum_sayisi):
        m = lgb.LGBMRanker(**PARAM, random_state=TOHUM + t).fit(egitim[ozellikler], egitim["etiket"], group=grup)
        tahmin += m.predict(sinama[ozellikler])
    sinama = sinama.assign(tahmin=tahmin / tohum_sayisi)
    return {s: ndcg(g, g["tahmin"].to_numpy(), etiket_sozluk[s]) for s, g in sinama.groupby("sorgu_id")}


def ana_yeni(args):
    """--yeni: (1) yeni sorgularla eğit, ana 74'lük kör testte ölç; (2) ana + yeni birlikte çapraz doğrula."""
    ana = pd.read_parquet(OLCUM / f"ltr_ozellikler_{args.aday}.parquet")
    yeni = pd.read_parquet(OLCUM / f"ltr_ozellikler_{args.aday}{args.yeni}.parquet")
    haric = {s.strip() for s in args.haric.split(",") if s.strip()}
    ana = ana[~ana["sorgu_id"].isin(haric)].sort_values(["sorgu_id", "rrf_sira"]).reset_index(drop=True)
    yeni = yeni.sort_values(["sorgu_id", "rrf_sira"]).reset_index(drop=True)
    etk_ana, etk_yeni = etiketleri_oku("etiketler.csv"), etiketleri_oku(f"etiketler{args.yeni}.csv")
    etk = {**etk_ana, **etk_yeni}
    taban = taban_cizgiler(pd.concat([ana, yeni]), etk)
    gecerli = {s for s, v in taban["rrf"].items() if not np.isnan(v)}
    ana, yeni = ana[ana["sorgu_id"].isin(gecerli)], yeni[yeni["sorgu_id"].isin(gecerli)]
    taban = {k: {s: v for s, v in d.items() if s in gecerli} for k, d in taban.items()}
    kume_ana, kume_yeni = set(ana["sorgu_id"]), set(yeni["sorgu_id"])
    print(f"Aday {args.aday} | ana {len(kume_ana)} sorgu, yeni {len(kume_yeni)} sorgu (nDCG hesaplanamayan dışlandı)")

    def alt(d, kume):
        return {s: v for s, v in d.items() if s in kume}

    print("\n[1] Yeni sorgularla eğit -> ana 74'lük kör test")
    kor = {"rrf": alt(taban["rrf"], kume_ana), "orta_ytu": alt(taban["orta_ytu"], kume_ana),
           "tam_ort": alt(taban["tam_ort"], kume_ana)}
    kor["ltr_A"] = egit_ve_sinama(yeni, ana, KUME_A, etk)
    kor["ltr_B"] = egit_ve_sinama(yeni, ana, KUME_B, etk)
    for ad, d in kor.items():
        print(f"  {ad:<10}{ort(d):.4f}")
    for a, b in [("ltr_A", "orta_ytu"), ("ltr_A", "tam_ort"), ("ltr_B", "orta_ytu"), ("ltr_B", "tam_ort")]:
        print(karsilastir(a, kor[a], b, kor[b]))

    print("\n[2] Ana + yeni birlikte, sorguya göre çapraz doğrulama")
    tum = pd.concat([ana, yeni], ignore_index=True).sort_values(["sorgu_id", "rrf_sira"]).reset_index(drop=True)
    zorluk = tum.drop_duplicates("sorgu_id").set_index("sorgu_id")["zorluk"].to_dict()
    cv = {"rrf": taban["rrf"], "orta_ytu": taban["orta_ytu"], "tam_ort": taban["tam_ort"]}
    grup = sorgu_gruplari(tum) if args.grupla else None
    if grup:
        sayilar = pd.Series(grup).value_counts()
        print(f"  gruplu bölme: {len(sayilar)} grup, en büyük {sayilar.iloc[0]} sorgu, tek sorgulu {int((sayilar == 1).sum())}")
    cv["ltr_A"] = capraz_dogrula(tum, KUME_A, etk, zorluk, args.aday, grup)
    cv["ltr_B"] = capraz_dogrula(tum, KUME_B, etk, zorluk, args.aday, grup)
    for bolum, kume in (("tümü", kume_ana | kume_yeni), ("ana 74", kume_ana), ("yeni 120", kume_yeni)):
        print(f"  [{bolum}] " + "  ".join(f"{ad} {ort(alt(d, kume)):.4f}" for ad, d in cv.items()))
        for a, b in [("ltr_A", "orta_ytu"), ("ltr_B", "tam_ort"), ("ltr_B", "orta_ytu")]:
            print("  " + karsilastir(a, alt(cv[a], kume), b, alt(cv[b], kume)))
    satirlar = [{"aday": args.aday, "sistem": f"kor_{ad}", "ndcg10": round(ort(d), 4)} for ad, d in kor.items()]
    satirlar += [{"aday": args.aday, "sistem": f"birlesik_{ad}", "ndcg10": round(ort(d), 4)} for ad, d in cv.items()]
    dosya = OLCUM / "ltr_sonuclari.csv"
    pd.DataFrame(satirlar).to_csv(dosya, mode="a", header=not dosya.exists(), index=False, encoding="utf-8-sig")


def ort(d):
    v = [x for x in d.values() if not np.isnan(x)]
    return float(np.mean(v))


def main():
    ap = argparse.ArgumentParser(description="LightGBM çapraz doğrulama.")
    ap.add_argument("--aday", type=int, default=30)
    ap.add_argument("--haric", default="O06", help="virgülle ayrılmış, dışlanacak sorgu_id'ler")
    ap.add_argument("--yeni", default=None, help="ek soneki (örn. _yeni): yeni sorgularla eğit/ana testte ölç + birleşik CV")
    ap.add_argument("--grupla", action="store_true", help="--yeni ile: ortak adayı olan sorguları aynı kata koy")
    ap.add_argument("--ablation", action="store_true", help="özellik grubu çıkarma deneyi (A kümesi)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    if args.yeni:
        return ana_yeni(args)

    df = pd.read_parquet(OLCUM / f"ltr_ozellikler_{args.aday}.parquet")
    haric = {s.strip() for s in args.haric.split(",") if s.strip()}
    df = df[~df["sorgu_id"].isin(haric)].sort_values(["sorgu_id", "rrf_sira"]).reset_index(drop=True)
    etk = pd.read_csv(OLCUM / "etiketler.csv", encoding="utf-8-sig", dtype=str).fillna("")
    etiket_sozluk = {}
    for r in etk.itertuples():
        etiket_sozluk.setdefault(r.sorgu_id, {})[int(r.urun_id)] = int(r.etiket)
    zorluk = df.drop_duplicates("sorgu_id").set_index("sorgu_id")["zorluk"].to_dict()
    # nDCG hesaplanamayan sorgular (ideal DCG = 0) dışlanır
    taban = taban_cizgiler(df, etiket_sozluk)
    gecerli = {s for s, v in taban["rrf"].items() if not np.isnan(v)}
    df = df[df["sorgu_id"].isin(gecerli)].reset_index(drop=True)
    taban = {k: {s: v for s, v in d.items() if s in gecerli} for k, d in taban.items()}
    print(f"Aday {args.aday} | {len(gecerli)} sorgu | {len(df)} satır | etiketli oran {df['etiketli'].mean():.2f}")

    sonuclar = dict(taban)
    sonuclar["ltr_A"] = capraz_dogrula(df, KUME_A, etiket_sozluk, zorluk, args.aday)
    sonuclar["ltr_B"] = capraz_dogrula(df, KUME_B, etiket_sozluk, zorluk, args.aday)
    if args.ablation:
        for g in ("rrf", "ytu_rr", "uyum", "urun"):
            cikan = set(GRUPLAR[g])
            sonuclar[f"A_eksi_{g}"] = capraz_dogrula(df, [c for c in KUME_A if c not in cikan], etiket_sozluk, zorluk, args.aday)

    print("\nnDCG@10 (sorgu ortalaması)")
    z = {s: zorluk[s] for s in gecerli}
    satirlar = []
    for ad, d in sonuclar.items():
        parca = {zz: np.nanmean([v for s, v in d.items() if z[s] == zz]) for zz in ("kolay", "orta", "zor")}
        print(f"  {ad:<14}{ort(d):.4f}   kolay {parca['kolay']:.3f}  orta {parca['orta']:.3f}  zor {parca['zor']:.3f}")
        satirlar.append({"aday": args.aday, "sistem": ad, "ndcg10": round(ort(d), 4), **{k: round(v, 4) for k, v in parca.items()}})

    print("\nEşleştirilmiş fark (sorgu bazlı bootstrap, %95 GA)")
    for a, b in [("ltr_A", "orta_ytu"), ("ltr_A", "tam_ort"), ("ltr_B", "orta_ytu"), ("ltr_B", "tam_ort"),
                 ("ltr_B", "ltr_A"), ("tam_ort", "orta_ytu")]:
        print(karsilastir(a, sonuclar[a], b, sonuclar[b]))
    if args.ablation:
        for g in ("rrf", "ytu_rr", "uyum", "urun"):
            print(karsilastir(f"A_eksi_{g}", sonuclar[f"A_eksi_{g}"], "ltr_A", sonuclar["ltr_A"]))

    # Özellik önemi (tüm veriyle bir model; yalnızca yorum için, başarı ölçüsü değil)
    for ad, kume in (("A", KUME_A), ("B", KUME_B)):
        grup = df.groupby("sorgu_id", sort=False).size().to_numpy()
        m = lgb.LGBMRanker(**PARAM, random_state=TOHUM, importance_type="gain").fit(df[kume], df["etiket"], group=grup)
        onem = pd.Series(m.feature_importances_, index=kume)
        onem = (onem / onem.sum()).sort_values(ascending=False)
        print(f"\nÖzellik önemi (gain payı), küme {ad}: " + ", ".join(f"{k} {v:.2f}" for k, v in onem.head(8).items()))

    dosya = OLCUM / "ltr_sonuclari.csv"
    pd.DataFrame(satirlar).to_csv(dosya, mode="a", header=not dosya.exists(), index=False, encoding="utf-8-sig")
    print(f"\nEklendi: {dosya.name}")


if __name__ == "__main__":
    main()
