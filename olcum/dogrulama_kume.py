"""Kör doğrulama için saf yardımcılar: eğitim kümesiyle aday çakışması, NaN sıfırlama, alt kümeler.
Yalnız numpy/pandas kullanır (lightgbm, torch, faiss yok)."""
import numpy as np


def en_cok_ortak(sinama, egitim):
    """Her sınama sorgusu için, aday kümesinin herhangi bir eğitim sorgusuyla en büyük kesişim boyutu."""
    egitim_kume = [set(v) for v in egitim.groupby("sorgu_id")["urun_id"].apply(list)]
    sonuc = {}
    for s, g in sinama.groupby("sorgu_id"):
        adaylar = set(g["urun_id"])
        sonuc[s] = max((len(adaylar & e) for e in egitim_kume), default=0)
    return sonuc


def cakismayanlar(ortak, esik):
    """En büyük ortak aday sayısı esik'ten küçük olan sorgular (eşit olan çıkar)."""
    return {s for s, n in ortak.items() if n < esik}


def nan_sifirla(sonuc):
    """{sistem: {sorgu_id: ndcg}} içinde NaN değerleri 0.0 yapar; girdiyi değiştirmez."""
    return {ad: {s: (0.0 if np.isnan(v) else v) for s, v in d.items()} for ad, d in sonuc.items()}


def alt_kumeler(sorgu_idleri, asil, sorgular=None):
    """Raporlanacak sorgu kümeleri: tümü, asıl ve (varsa bolum sütunu) "asıl / <bolum>". Boş kümeler girmez.

    Sorgular CSV'sindeki başka sütunlar (örn. yazan) yok sayılır."""
    tum = set(sorgu_idleri)
    asil_kume = tum & set(asil)
    kumeler = {"tümü": tum, "asıl": asil_kume}
    if sorgular is not None and "bolum" in sorgular.columns:
        for deger in sorgular["bolum"].dropna().unique():
            ids = set(sorgular.loc[sorgular["bolum"] == deger, "sorgu_id"])
            kumeler[f"asıl / {deger}"] = asil_kume & ids
    return {ad: k for ad, k in kumeler.items() if k}


def ic_ice_alt_kumeler(sorgu_idleri, boyutlar, tekrar, tohum):
    """Öğrenme eğrisi için iç içe rastgele alt kümeler: tekrar başına [{boyut: [sorgu_id, ...]}].

    Her tekrarda sıralı sorgu listesinin bir permütasyonu (tohum + t) alınır; N boyutlu alt küme permütasyonun ilk N
    öğesidir, yani küçük küme büyüğün içindedir. N toplam sorgu sayısını aşarsa ValueError."""
    ids = sorted(sorgu_idleri)
    boyutlar = list(boyutlar)
    if boyutlar and max(boyutlar) > len(ids):
        raise ValueError(f"boyut {max(boyutlar)} toplam sorgu sayısını ({len(ids)}) aşıyor")
    sonuc = []
    for t in range(tekrar):
        perm = np.random.default_rng(tohum + t).permutation(len(ids))
        karisik = [ids[i] for i in perm]
        sonuc.append({n: karisik[:n] for n in boyutlar})
    return sonuc
