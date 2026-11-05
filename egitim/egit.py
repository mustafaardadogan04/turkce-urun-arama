"""Embedding modelini (ytu) e-ticaret verisiyle ince ayarlar: özel eğitim döngüsü.

Kullanım: python egitim/egit.py

Veri: egitim/veri/egitim.jsonl ve dogrulama.jsonl (egitim/uret_veri.py üretir).
Kayıp: toplu içi + zor negatif çapraz entropi; aynı kategorideki başka örneğin
pozitif/negatifi yanlış negatif sayılmasın diye logit'ten maskelenir.
Yalnızca son `egitilen_katman` transformer katmanı eğitilir; gerisi donuktur.
Doğrulama: sorgu için doğrulama pozitifleri arasında aynı kategoriden ürün top-1/top-10'da mı
(kategori_top1/kategori_top10); en iyi checkpoint kategori_top10'a göre seçilir.
Bitişte WiSE-FT: son = (1-a)*taban + a*ince_ayarli (egitim.enterpolasyon).
Çıktı: Veri/Modeller/ytu_ft (enterpolasyonlu) ve ytu_ft_ham (a=1) + egitim_meta.json.
Ctrl+C ile durdurulursa o ana kadarki en iyi model korunur.
"""
import hashlib
import json
import math
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

PROJE_KOKU = Path(__file__).resolve().parent.parent
if str(PROJE_KOKU) not in sys.path:
    sys.path.insert(0, str(PROJE_KOKU))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from arama.ayar import ayar_yukle, yol
from arama.vektor import model_yukle, urun_metni

GEREKLI_ALANLAR = ("sorgu", "pozitif", "negatif", "kategori")


# --------------------------------------------------------------------------- saf işlevler

def veri_yukle(dosya):
    """JSONL eğitim verisini okur ve biçimini denetler; kayıt listesi döndürür."""
    dosya = Path(dosya)
    if not dosya.exists():
        raise FileNotFoundError(f"Veri dosyası yok: {dosya}")
    kayitlar = []
    with open(dosya, encoding="utf-8") as f:
        for no, satir in enumerate(f, 1):
            satir = satir.strip()
            if not satir:
                continue
            try:
                k = json.loads(satir)
            except ValueError as e:
                raise ValueError(f"{dosya.name}:{no} geçersiz JSON: {e}") from e
            eksik = [a for a in GEREKLI_ALANLAR if a not in k or k[a] is None]
            if eksik:
                raise ValueError(f"{dosya.name}:{no} eksik alan: {', '.join(eksik)}")
            if not isinstance(k["sorgu"], str) or not k["sorgu"].strip():
                raise ValueError(f"{dosya.name}:{no} sorgu boş")
            if k["pozitif"] == k["negatif"]:
                raise ValueError(f"{dosya.name}:{no} pozitif ve negatif aynı ürün")
            kayitlar.append(k)
    if not kayitlar:
        raise ValueError(f"Veri dosyası boş: {dosya}")
    return kayitlar


def kategori_maskesi(kategoriler):
    """[B, 2B] bool maske: True = o sütun bu satır için yanlış negatif olabilir (logit maskelenir).

    Sütunlar [p_0..p_{B-1}, n_0..n_{B-1}]. i. satır için j != i ve kategori_j == kategori_i
    ise j. pozitif ve j. negatif maskelenir; i. satırın kendi pozitifi ve negatifi asla.
    """
    b = len(kategoriler)
    kat = np.asarray(kategoriler, dtype=object)
    ayni = kat[:, None] == kat[None, :]
    ayni &= ~np.eye(b, dtype=bool)
    return torch.from_numpy(np.concatenate([ayni, ayni], axis=1))


def kayip_hesapla(q, p, n, kategoriler, olcek=20.0):
    """Maskeli çapraz entropi. q, p, n: [B, D] L2 normalize. (kayıp, logits) döndürür."""
    b = q.shape[0]
    adaylar = torch.cat([p, n], dim=0)
    logits = (q.float() @ adaylar.float().T) * olcek
    maske = kategori_maskesi(kategoriler).to(logits.device)
    logits = logits.masked_fill(maske, float("-inf"))
    hedef = torch.arange(b, device=logits.device)
    return F.cross_entropy(logits, hedef), logits


def pozitif_siralamasi(q, pozitifler, hedef_idx, kesmeler=(1, 10)):
    """Mini arama: her sorgu için tüm benzersiz pozitifler arasında kendi pozitifinin sırası.

    q: [N, D], pozitifler: [M, D] (normalize); hedef_idx: her sorgunun pozitifinin satırı.
    {top1, top10, mrr} döndürür.
    """
    benzerlik = q.float() @ pozitifler.float().T
    hedef = torch.as_tensor(hedef_idx, device=benzerlik.device)
    hedef_puan = benzerlik.gather(1, hedef[:, None])
    sira = (benzerlik > hedef_puan).sum(dim=1) + 1  # 1 tabanlı
    sonuc = {f"top{k}": (sira <= k).float().mean().item() for k in kesmeler}
    sonuc["mrr"] = (1.0 / sira.float()).mean().item()
    return sonuc


def kategori_topk(q, urunler, urun_kategori, sorgu_kategori, kesmeler=(1, 10)):
    """Kategori düzeyinde arama ölçüsü: sorgunun top-k ürünü arasında aynı kategoriden ürün var mı.

    q: [N, D], urunler: [M, D] (normalize); urun_kategori: M, sorgu_kategori: N etiket.
    {kategori_top1, kategori_top10} döndürür.
    """
    etiketler = {}
    u_kod = torch.tensor([etiketler.setdefault(k, len(etiketler)) for k in urun_kategori],
                         device=urunler.device)
    s_kod = torch.tensor([etiketler.setdefault(k, len(etiketler)) for k in sorgu_kategori],
                         device=urunler.device)
    benzerlik = q.float() @ urunler.float().T
    en_buyuk = min(max(kesmeler), urunler.shape[0])
    siralama = benzerlik.topk(en_buyuk, dim=1).indices          # [N, k]
    dogru = u_kod[siralama] == s_kod[:, None]                   # [N, k]
    return {f"kategori_top{k}": dogru[:, :k].any(dim=1).float().mean().item() for k in kesmeler}


def agirlik_enterpole(taban, ince, alfa):
    """WiSE-FT: float tensörlerde (1-alfa)*taban + alfa*ince; diğerleri ince'den alınır.

    taban/ince: state_dict benzeri sözlükler. Yeni bir sözlük döndürür.
    """
    sonuc = {}
    for ad, deger in ince.items():
        if torch.is_floating_point(deger) and ad in taban:
            sonuc[ad] = ((1.0 - alfa) * taban[ad].float() + alfa * deger.float()).to(deger.dtype)
        else:
            sonuc[ad] = deger.clone()
    return sonuc


def transformer_katmanlari(govde):
    """Gövdedeki ardışık transformer katmanları (ModernBERT: .layers, BERT: .encoder.layer)."""
    if hasattr(govde, "layers"):
        return list(govde.layers)
    kodlayici = getattr(govde, "encoder", None)
    if kodlayici is not None and hasattr(kodlayici, "layer"):
        return list(kodlayici.layer)
    raise RuntimeError("Transformer katmanları bulunamadı (layers / encoder.layer).")


def katman_dondur(govde, son_n, ek_moduller=()):
    """Yalnızca son `son_n` katman, son norm ve `ek_moduller` eğitilir; gerisi donuk.

    Eğitilen katman sayısını döndürür; son_n None/0 ise hiçbir şey dondurulmaz.
    """
    if not son_n:
        return None
    katmanlar = transformer_katmanlari(govde)
    son_n = min(int(son_n), len(katmanlar))
    for p in govde.parameters():
        p.requires_grad_(False)
    acik = list(katmanlar[-son_n:]) + list(ek_moduller)
    for ad in ("final_norm", "layer_norm", "norm"):
        modul = getattr(govde, ad, None)
        if modul is not None:
            acik.append(modul)
            break
    for modul in acik:
        for p in modul.parameters():
            p.requires_grad_(True)
    return son_n


def tur_kayiplari(ornek_kayip, turler):
    """Örnek başına kayıptan {tur: (toplam, adet)} (günlük ortalaması için)."""
    sonuc = {}
    for kayip, tur in zip(ornek_kayip, turler):
        t, n = sonuc.get(tur, (0.0, 0))
        sonuc[tur] = (t + float(kayip), n + 1)
    return sonuc


def daha_iyi(yeni, eski):
    """Checkpoint seçimi: kategori_top10 yüksek olan; eşitse kayıp düşük olan."""
    if eski is None:
        return True
    return (yeni["kategori_top10"], -yeni["kayip"]) > (eski["kategori_top10"], -eski["kayip"])


def sha256_dosya(dosya):
    ozet = hashlib.sha256()
    with open(dosya, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            ozet.update(parca)
    return ozet.hexdigest()


def lr_carpani(adim, toplam, isinma_orani):
    """Doğrusal ısınma, ardından 0'a doğrusal azalma."""
    isinma = max(1, int(toplam * isinma_orani))
    if adim < isinma:
        return (adim + 1) / isinma
    return max(0.0, (toplam - adim) / max(1, toplam - isinma))


# --------------------------------------------------------------------------- model yardımcıları

class Kodlayici:
    """SentenceTransformer üzerinden türevlenebilir, normalize gömme üretir (prompt/önek dahil)."""

    def __init__(self, model, ayar, temel_ayari):
        e = ayar["egitim"]
        self.model = model
        self.sorgu_en_uzun = e["sorgu_en_uzun"]
        self.urun_en_uzun = e["urun_en_uzun"]
        self.cihaz = next(model.parameters()).device
        prompt_adi = temel_ayari.get("sorgu_prompt_adi")
        prompt = ""
        if prompt_adi:
            if prompt_adi not in (model.prompts or {}):
                raise RuntimeError(f"Modelde '{prompt_adi}' prompt'u yok: {list((model.prompts or {}))}")
            prompt = model.prompts[prompt_adi]
        self.sorgu_oneki = prompt + (temel_ayari.get("sorgu_oneki") or "")
        self.belge_oneki = temel_ayari.get("belge_oneki") or ""

    def _kodla(self, metinler, en_uzun):
        self.model.max_seq_length = en_uzun
        ozellik = self.model.tokenize(metinler)
        ozellik = {k: v.to(self.cihaz) if hasattr(v, "to") else v for k, v in ozellik.items()}
        gomme = self.model(ozellik)["sentence_embedding"]
        return F.normalize(gomme.float(), dim=-1)

    def sorgular(self, sorgular):
        return self._kodla([self.sorgu_oneki + s for s in sorgular], self.sorgu_en_uzun)

    def urunler(self, metinler):
        return self._kodla([self.belge_oneki + m for m in metinler], self.urun_en_uzun)


def urun_metinleri_hazirla(ayar, idler):
    """urun_id -> ürün metni (vektör dizinindekiyle aynı biçim)."""
    tablo = pd.read_parquet(yol(ayar, "urunler")).set_index("urun_id")
    alanlar = ayar["vektor"]["urun_alanlari"]
    metin = {}
    for uid in idler:
        if uid in tablo.index:
            metin[uid] = urun_metni(tablo.loc[uid], alanlar)
    return metin


def kayitlari_filtrele(kayitlar, metin, ad):
    """Ürün metni bulunamayan kayıtları atar."""
    temiz = [k for k in kayitlar if k["pozitif"] in metin and k["negatif"] in metin]
    if len(temiz) < len(kayitlar):
        print(f"Uyarı [{ad}]: {len(kayitlar) - len(temiz)} kayıt ürün tablosunda bulunamadığı için atıldı.")
    return temiz


# --------------------------------------------------------------------------- doğrulama

@torch.no_grad()
def dogrula(kod, kayitlar, metin, ayar, mikro):
    """Doğrulama kaybı + kategori_top1/kategori_top10 (+ tek-pozitif top1/top10/MRR, bilgi amaçlı)."""
    kod.model.eval()
    olcek = ayar["egitim"]["olcek"]
    fp16 = ayar["egitim"]["fp16"] and torch.cuda.is_available()
    toplam_kayip, parti = 0.0, 0
    sorgu_g = []
    benzersiz = list(dict.fromkeys(k["pozitif"] for k in kayitlar))
    indeks = {uid: i for i, uid in enumerate(benzersiz)}
    urun_kat = {k["pozitif"]: k["kategori"] for k in kayitlar}

    with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
        for a in range(0, len(kayitlar), mikro):
            kume = kayitlar[a:a + mikro]
            q = kod.sorgular([k["sorgu"] for k in kume])
            p = kod.urunler([metin[k["pozitif"]] for k in kume])
            n = kod.urunler([metin[k["negatif"]] for k in kume])
            kayip, _ = kayip_hesapla(q, p, n, [k["kategori"] for k in kume], olcek)
            toplam_kayip += kayip.item() * len(kume)
            parti += len(kume)
            sorgu_g.append(q)
        poz_g = [kod.urunler([metin[u] for u in benzersiz[a:a + mikro]]) for a in range(0, len(benzersiz), mikro)]

    q_hepsi, p_hepsi = torch.cat(sorgu_g), torch.cat(poz_g)
    sonuc = pozitif_siralamasi(q_hepsi, p_hepsi, [indeks[k["pozitif"]] for k in kayitlar])
    sonuc.update(kategori_topk(q_hepsi, p_hepsi, [urun_kat[u] for u in benzersiz],
                               [k["kategori"] for k in kayitlar]))
    sonuc["kayip"] = toplam_kayip / max(1, parti)
    kod.model.train()
    return sonuc


def dogrulama_yazdir(etiket, s):
    print(f"  [dogrulama @ {etiket}] kategori_top1 {s['kategori_top1']:.3f} | "
          f"kategori_top10 {s['kategori_top10']:.3f} | kayip {s['kayip']:.4f} | "
          f"(tek-pozitif top1 {s['top1']:.3f} top10 {s['top10']:.3f} mrr {s['mrr']:.3f})")


# --------------------------------------------------------------------------- kaydetme

def model_kaydet(model, hedef, meta):
    """Modeli geçici klasöre yazıp hedefin yerine koyar (yarım kayıt kalmasın)."""
    hedef = Path(hedef)
    gecici = hedef.with_name(hedef.name + "_yazim")
    if gecici.exists():
        shutil.rmtree(gecici)
    gecici.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(gecici))
    with open(gecici / "egitim_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    if hedef.exists():
        shutil.rmtree(hedef)
    gecici.rename(hedef)


def gpu_bellek():
    if not torch.cuda.is_available():
        return "CPU"
    return f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GB (tepe)"


# --------------------------------------------------------------------------- ana akış

def main():
    ayar = ayar_yukle("tr")
    e = ayar["egitim"]
    random.seed(e["seed"])
    np.random.seed(e["seed"])
    torch.manual_seed(e["seed"])

    veri_klasoru = PROJE_KOKU / e["veri_klasoru"]
    cikti = PROJE_KOKU / e["cikti_klasoru"]
    egitim_dosyasi = veri_klasoru / "egitim.jsonl"
    egitim = veri_yukle(egitim_dosyasi)
    dogrulama = veri_yukle(veri_klasoru / "dogrulama.jsonl")

    idler = {k[a] for k in egitim + dogrulama for a in ("pozitif", "negatif")}
    metin = urun_metinleri_hazirla(ayar, idler)
    egitim = kayitlari_filtrele(egitim, metin, "egitim")
    dogrulama = kayitlari_filtrele(dogrulama, metin, "dogrulama")
    print(f"Eğitim: {len(egitim)} | Doğrulama: {len(dogrulama)} | Ürün metni: {len(metin)}")

    temel_anahtar = e["temel_model"]
    temel_ayari = ayar["vektor"]["modeller"][temel_anahtar]
    if temel_ayari.get("yerel_yol"):
        raise RuntimeError("temel_model yerel bir model olamaz; sabit sürümlü taban model seçin.")
    cuda = torch.cuda.is_available()
    fp16 = bool(e["fp16"]) and cuda
    print(f"Taban model: {temel_ayari['ad']} @ {temel_ayari['surum'][:8]} | fp16={fp16}")

    model, cihaz = model_yukle(temel_ayari, ayar["vektor"], yarim_hassasiyet=False)  # fp32 ana ağırlık
    model.train()
    govde = model[0].auto_model
    # WiSE-FT için taban ağırlıkların CPU kopyası (eğitimden önce)
    taban_durum = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if e["gradient_checkpointing"]:
        govde.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    eklenen = katman_dondur(govde, e.get("egitilen_katman", 6), ek_moduller=list(model)[1:])
    if eklenen:
        print(f"Yalnızca son {eklenen}/{len(transformer_katmanlari(govde))} transformer katmanı eğitiliyor.")
    if e["gomme_dondur"]:
        govde.get_input_embeddings().weight.requires_grad_(False)
    parametreler = [p for p in model.parameters() if p.requires_grad]
    print(f"Eğitilen parametre: {sum(p.numel() for p in parametreler) / 1e6:.1f} M")

    kod = Kodlayici(model, ayar, temel_ayari)
    toplu, mikro = e["toplu_boyut"], min(e["mikro_boyut"], e["toplu_boyut"])
    if toplu % mikro:
        raise ValueError("toplu_boyut, mikro_boyut'un katı olmalı.")
    birikim = toplu // mikro
    adim_epoch = len(egitim) // toplu  # eksik son toplu atılır
    if adim_epoch == 0:
        raise ValueError(f"Eğitim verisi ({len(egitim)}) toplu boyuttan ({toplu}) küçük.")
    toplam_adim = adim_epoch * e["epoch"]
    print(f"Adım/epoch: {adim_epoch} | toplam: {toplam_adim} | toplu {toplu} = {birikim} x {mikro}")

    alfa = float(e.get("enterpolasyon", 0.5))
    ham_cikti = PROJE_KOKU / e.get("ham_cikti_klasoru", "Veri/Modeller/ytu_ft_ham")
    optimizer = torch.optim.AdamW(parametreler, lr=e["ogrenme_orani"], weight_decay=e["agirlik_sonumu"])
    zamanlayici = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda a: lr_carpani(a, toplam_adim, e["isinma_orani"]))
    olcekleyici = torch.amp.GradScaler("cuda", enabled=fp16)

    meta = {
        "taban_model": temel_ayari["ad"], "taban_surum": temel_ayari["surum"],
        "egitim_ayari": e, "urun_alanlari": ayar["vektor"]["urun_alanlari"],
        "egitim_ornek": len(egitim), "dogrulama_ornek": len(dogrulama),
        "egitim_jsonl_sha256": sha256_dosya(egitim_dosyasi),
    }
    en_iyi = None
    adim = 0
    t0 = time.perf_counter()
    rng = random.Random(e["seed"])
    tur_toplam = {}

    en_iyi_durum = None  # en iyi ham (a=1) ağırlıkların CPU kopyası

    taban_sonuc = dogrula(kod, dogrulama, metin, ayar, mikro)
    dogrulama_yazdir("TABAN (egitim oncesi)", taban_sonuc)
    meta["taban_dogrulama"] = taban_sonuc

    def degerlendir_ve_kaydet(etiket):
        nonlocal en_iyi, en_iyi_durum
        sonuc = dogrula(kod, dogrulama, metin, ayar, mikro)
        dogrulama_yazdir(etiket, sonuc)
        if daha_iyi(sonuc, en_iyi):
            en_iyi = dict(sonuc, adim=adim)
            en_iyi_durum = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            meta_k = dict(meta, tarih=datetime.now().isoformat(timespec="seconds"),
                          en_iyi_dogrulama=en_iyi, tamamlanan_adim=adim, toplam_adim=toplam_adim,
                          enterpolasyon=1.0)
            model_kaydet(model, ham_cikti, meta_k)
            print(f"  -> en iyi ham model kaydedildi: {ham_cikti}")

    durduruldu = False
    try:
        for epoch in range(e["epoch"]):
            sira = list(range(len(egitim)))
            rng.shuffle(sira)
            for b in range(adim_epoch):
                parti = [egitim[i] for i in sira[b * toplu:(b + 1) * toplu]]
                optimizer.zero_grad(set_to_none=True)
                toplam_kayip = 0.0
                for m in range(birikim):
                    kume = parti[m * mikro:(m + 1) * mikro]
                    with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                        q = kod.sorgular([k["sorgu"] for k in kume])
                        p = kod.urunler([metin[k["pozitif"]] for k in kume])
                        n = kod.urunler([metin[k["negatif"]] for k in kume])
                    kayip, logits = kayip_hesapla(q, p, n, [k["kategori"] for k in kume], e["olcek"])
                    olcekleyici.scale(kayip / birikim).backward()
                    toplam_kayip += kayip.item() / birikim
                    with torch.no_grad():  # tür başına kayıp günlüğü
                        hedef = torch.arange(len(kume), device=logits.device)
                        ornek = F.cross_entropy(logits.detach(), hedef, reduction="none").tolist()
                    for tur, (t, c) in tur_kayiplari(ornek, [k.get("tur", "?") for k in kume]).items():
                        tt, tc = tur_toplam.get(tur, (0.0, 0))
                        tur_toplam[tur] = (tt + t, tc + c)
                olcekleyici.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parametreler, e["grad_kirpma"])
                olcekleyici.step(optimizer)
                olcekleyici.update()
                zamanlayici.step()
                adim += 1

                if adim % 10 == 0 or adim == 1:
                    gecen = time.perf_counter() - t0
                    tur_ozet = " ".join(f"{t}={s / c:.3f}" for t, (s, c) in sorted(tur_toplam.items()))
                    tur_toplam.clear()
                    print(f"adim {adim}/{toplam_adim} | epoch {epoch + 1} | kayip {toplam_kayip:.4f} | "
                          f"lr {zamanlayici.get_last_lr()[0]:.2e} | GPU {gpu_bellek()} | {gecen:.0f} sn")
                    print(f"    tur ortalama kayip: {tur_ozet}")
                if adim % e["ispat_adimi"] == 0 and adim < toplam_adim:
                    degerlendir_ve_kaydet(f"adim {adim}")
    except KeyboardInterrupt:
        durduruldu = True
        print("\nCtrl+C: eğitim durduruldu; en iyi model korunuyor.")
    except torch.cuda.OutOfMemoryError:
        print("\nHATA: GPU belleği yetmedi. egitim.mikro_boyut'u düşürün (16/8; toplu_boyut aynı kalsın), "
              "gradient_checkpointing: true ya da urun_en_uzun'u azaltın.")
        raise

    if not durduruldu:
        degerlendir_ve_kaydet(f"adim {adim} (son)")
    if en_iyi is None:
        print("Kaydedilecek model yok (hiç doğrulama yapılmadı).")
        return
    print(f"\nBitti: {adim}/{toplam_adim} adım, {(time.perf_counter() - t0) / 60:.1f} dk")
    print(f"En iyi ham doğrulama (adım {en_iyi['adim']}): kategori_top10 {en_iyi['kategori_top10']:.3f} | "
          f"kategori_top1 {en_iyi['kategori_top1']:.3f} | kayip {en_iyi['kayip']:.4f}")
    print(f"Taban: kategori_top10 {taban_sonuc['kategori_top10']:.3f} | "
          f"kategori_top1 {taban_sonuc['kategori_top1']:.3f}")
    if en_iyi["kategori_top10"] < taban_sonuc["kategori_top10"]:
        print("UYARI: ince ayarlı model tabandan kötü (kategori_top10); enterpolasyon ve ölçüm sonucuna bakın.")

    # WiSE-FT: en iyi ham ağırlıklar ile tabanın enterpolasyonu -> asıl çıktı
    model.load_state_dict(agirlik_enterpole(taban_durum, en_iyi_durum, alfa))
    enterpole_sonuc = dogrula(kod, dogrulama, metin, ayar, mikro)
    dogrulama_yazdir(f"ENTERPOLASYON a={alfa}", enterpole_sonuc)
    meta_son = dict(meta, tarih=datetime.now().isoformat(timespec="seconds"),
                    en_iyi_dogrulama=en_iyi, enterpolasyon=alfa,
                    enterpolasyon_dogrulama=enterpole_sonuc, tamamlanan_adim=adim, toplam_adim=toplam_adim)
    model_kaydet(model, cikti, meta_son)
    print(f"Model (enterpolasyonlu, a={alfa}): {cikti}")
    print(f"Ham model (a=1): {ham_cikti}")


if __name__ == "__main__":
    main()
