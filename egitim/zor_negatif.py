"""Model tabanlı zor negatif madenciliği (GPU kullanır; elle çalıştırılır).

Kullanım: python egitim/zor_negatif.py   (önce uret_veri.py çalışmış olmalı)

Taban ytu modeliyle aday ürünler ve eğitim sorguları kodlanır. Her (sorgu, pozitif) için
sorguya en benzer ürünler sıralanır; pozitifle aynı kategoriden ya da aynı varyant grubundan
olanlar elenir. Elemeden sonra ilk `zor_negatif_atla` aday atlanır (farklı adlı eş kategori
= yanlış negatif riski); ilk `zor_negatif_aralik` aday içinden (6.-60.) rastgele biri seçilir.
Çıktı: egitim/veri/zor_negatifler.json  {"<sorgu>|<pozitif_id>": negatif_id}
Ardından uret_veri.py yeniden çalıştırılır; örneklerin yarısında negatif bununla değişir.
"""
import json
import random
import sys
import time
from pathlib import Path

PROJE_KOKU = Path(__file__).resolve().parent.parent
if str(PROJE_KOKU) not in sys.path:
    sys.path.insert(0, str(PROJE_KOKU))

import numpy as np
import pandas as pd

from arama.ayar import ayar_yukle, yol
from arama.metin import tr_kucuk

HAM_ADAY = 400  # elemeden önce sorgu başına bakılan en yakın ürün sayısı


def negatif_sec(adaylar, atla, aralik, rng):
    """Sıralı (elenmiş) aday listesinde ilk `atla` adayı geçip [atla, aralik) dilimden rastgele biri; yoksa None."""
    dilim = adaylar[atla:aralik]
    return rng.choice(dilim) if dilim else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import torch
    from arama.vektor import model_yukle, urun_metni
    from egitim.egit import veri_yukle

    ayar = ayar_yukle("tr")
    e = ayar["egitim"]
    atla = int(e.get("zor_negatif_atla", 5))
    aralik = int(e.get("zor_negatif_aralik", 60))
    veri = PROJE_KOKU / e["veri_klasoru"]
    egitim = veri_yukle(veri / "egitim.jsonl")

    dislanan = set(json.loads((veri / "dislanan_kategoriler.json").read_text(encoding="utf-8")))
    dog_dosya = veri / "dogrulama_kategoriler.json"
    if dog_dosya.exists():
        dogrulama_kat = set(json.loads(dog_dosya.read_text(encoding="utf-8")))
    else:
        print("Uyarı: dogrulama_kategoriler.json yok; dogrulama.jsonl kategorileri kullanılıyor.")
        dogrulama_kat = {k["kategori"] for k in veri_yukle(veri / "dogrulama.jsonl")}
    egitim_kat = {k["kategori"] for k in egitim}

    df = pd.read_parquet(yol(ayar, "urunler"))
    df["kat"] = df["kategori"].map(tr_kucuk)
    # Varyant grubu boşsa ürün kendi grubudur
    grup = df["varyant_grubu"].where(df["varyant_grubu"].notna(), df["urun_id"]).astype(str)
    df["grup_kodu"] = pd.factorize(grup)[0]
    grup_harita = dict(zip(df["urun_id"], df["grup_kodu"]))
    kat_harita = dict(zip(df["urun_id"], df["kat"]))

    # Aday ürünler: yalnızca eğitim kategorileri (dışlanan ve doğrulama kategorileri hariç)
    aday = df[df["kat"].isin(egitim_kat - dislanan - dogrulama_kat)].reset_index(drop=True)
    print(f"Eğitim örneği: {len(egitim)} | aday ürün: {len(aday)} | aday kategori: {aday['kat'].nunique()}")

    temel_ayari = ayar["vektor"]["modeller"][e["temel_model"]]
    model, cihaz = model_yukle(temel_ayari, ayar["vektor"])
    model.eval()
    toplu = ayar["vektor"]["toplu_boyut"]

    # Ürünler: eğitimdeki ürün metni biçimiyle
    alanlar = ayar["vektor"]["urun_alanlari"]
    onek = temel_ayari.get("belge_oneki") or ""
    metinler = [onek + urun_metni(r, alanlar) for r in aday.to_dict("records")]
    model.max_seq_length = e["urun_en_uzun"]
    t0 = time.perf_counter()
    urun_vek = model.encode(metinler, batch_size=toplu, normalize_embeddings=True,
                            convert_to_tensor=True, show_progress_bar=True)
    print(f"Ürünler kodlandı: {tuple(urun_vek.shape)} | {time.perf_counter() - t0:.0f} sn")

    # Sorgular (benzersiz)
    sorgular = sorted({k["sorgu"] for k in egitim})
    sorgu_indeks = {s: i for i, s in enumerate(sorgular)}
    model.max_seq_length = e["sorgu_en_uzun"]
    prompt_adi = temel_ayari.get("sorgu_prompt_adi")
    oneki = temel_ayari.get("sorgu_oneki") or ""
    sorgu_vek = model.encode([oneki + s for s in sorgular], batch_size=toplu, normalize_embeddings=True,
                             convert_to_tensor=True, show_progress_bar=True,
                             **({"prompt_name": prompt_adi} if prompt_adi else {}))
    print(f"Sorgular kodlandı: {tuple(sorgu_vek.shape)}")

    # Sorgu başına en yakın HAM_ADAY ürün
    k_ham = min(HAM_ADAY, len(aday))
    en_yakin = []
    with torch.no_grad():
        for a in range(0, len(sorgular), 256):
            benzerlik = sorgu_vek[a:a + 256].float() @ urun_vek.float().T
            en_yakin.append(benzerlik.topk(k_ham, dim=1).indices.cpu().numpy())
    en_yakin = np.concatenate(en_yakin)

    aday_id = aday["urun_id"].to_numpy()
    aday_kat = aday["kat"].to_numpy()
    aday_grup = aday["grup_kodu"].to_numpy()

    rng = random.Random(e["seed"])
    sonuc, bos = {}, 0
    for k in egitim:
        poz = k["pozitif"]
        poz_kat, poz_grup = kat_harita.get(poz), grup_harita.get(poz)
        siralama = en_yakin[sorgu_indeks[k["sorgu"]]]
        uygun = [int(aday_id[i]) for i in siralama
                 if aday_kat[i] != poz_kat and aday_grup[i] != poz_grup and aday_id[i] != poz][:aralik]
        secim = negatif_sec(uygun, atla, aralik, rng)
        if secim is None:
            bos += 1
            continue
        sonuc[f"{k['sorgu']}|{poz}"] = secim

    hedef = veri / "zor_negatifler.json"
    hedef.write_text(json.dumps(sonuc, ensure_ascii=False), encoding="utf-8")
    print(f"Yazıldı: {hedef} | {len(sonuc)} negatif | aday bulunamayan: {bos}")
    print("Sıradaki adım: python egitim/uret_veri.py")


if __name__ == "__main__":
    main()
