"""Eğitim mantığı birim testleri (modelsiz): python tests/test_egitim.py"""
import json
import sys
import tempfile
import traceback
from pathlib import Path

import random

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from egitim.egit import (agirlik_enterpole, daha_iyi, kategori_maskesi, kategori_topk, katman_dondur,
                         kayip_hesapla, lr_carpani, pozitif_siralamasi, tur_kayiplari, veri_yukle)
from egitim.uret_veri import dogal_filtrele, dogal_pozitifler, dogal_sozluk_oku, zor_negatif_uygula
from egitim.zor_negatif import negatif_sec


def test_maske_ayni_kategori():
    m = kategori_maskesi(["a", "a", "b"])
    assert m.shape == (3, 6)
    # satır 0: diğer 'a' (örnek 1) pozitif ve negatif sütunları maskeli
    assert m[0].tolist() == [False, True, False, False, True, False]
    assert m[1].tolist() == [True, False, False, True, False, False]
    # 'b' tek başına: hiçbir şey maskelenmez
    assert not m[2].any()


def test_maske_kendi_sutunlari_acik():
    m = kategori_maskesi(["x"] * 4)
    for i in range(4):
        assert not m[i, i] and not m[i, 4 + i]
        assert m[i].sum().item() == 6  # 3 diğer pozitif + 3 diğer negatif


def test_kayip_maskeli_sutunlar_eksi_sonsuz():
    torch.manual_seed(0)
    q, p, n = (torch.nn.functional.normalize(torch.randn(3, 8), dim=-1) for _ in range(3))
    kayip, logits = kayip_hesapla(q, p, n, ["a", "a", "b"], olcek=20.0)
    assert torch.isinf(logits[0, 1]) and torch.isinf(logits[0, 4])
    assert torch.isfinite(logits[0, 0]) and torch.isfinite(logits[0, 3])
    assert torch.isfinite(logits[2]).all()
    assert torch.isfinite(kayip)


def test_kayip_maske_yanlis_negatifi_cikarir():
    # Örnek 1'in pozitifi, örnek 0 ile birebir aynı: maskesiz kayıp yüksek, maskeli düşük olmalı
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    p = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    n = torch.tensor([[0.0, -1.0], [0.0, -1.0]])
    maskeli, _ = kayip_hesapla(q, p, n, ["a", "a"])
    maskesiz, _ = kayip_hesapla(q, p, n, ["a", "b"])
    assert maskeli.item() < maskesiz.item()


def test_siralama_metrikleri():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    poz = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
    s = pozitif_siralamasi(q, poz, [0, 1])
    assert s["top1"] == 1.0 and s["top10"] == 1.0 and s["mrr"] == 1.0
    s = pozitif_siralamasi(q, poz, [2, 0])  # hedefler yanlış: sıra 3. ve 2.
    assert s["top1"] == 0.0 and s["top10"] == 1.0


def test_lr_carpani():
    assert lr_carpani(0, 100, 0.1) == 0.1
    assert abs(lr_carpani(9, 100, 0.1) - 1.0) < 1e-9
    assert lr_carpani(100, 100, 0.1) == 0.0
    assert 0 < lr_carpani(50, 100, 0.1) < 1


def test_enterpolasyon():
    taban = {"w": torch.zeros(2), "n": torch.tensor(1)}
    ince = {"w": torch.ones(2) * 4, "n": torch.tensor(5)}
    sonuc = agirlik_enterpole(taban, ince, 0.25)
    assert torch.allclose(sonuc["w"], torch.ones(2))      # 0.75*0 + 0.25*4
    assert sonuc["n"].item() == 5                        # tamsayı tensör ince'den
    assert torch.equal(agirlik_enterpole(taban, ince, 1.0)["w"], ince["w"])
    assert torch.equal(agirlik_enterpole(taban, ince, 0.0)["w"], taban["w"])
    assert ince["w"].tolist() == [4.0, 4.0]              # girdi değişmez


def test_kategori_topk():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    urun = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    # q0 kategori a: top1 ürün 0 (a) doğru. q1 kategori a: top1 ürün 2 (b) yanlış ama top2'de a yok
    s = kategori_topk(q, urun, ["a", "a", "b"], ["a", "a"], kesmeler=(1, 2))
    assert s["kategori_top1"] == 0.5
    assert s["kategori_top2"] == 1.0                      # q1: sıra 2 (0.9,0.1 -> 0.1) = ürün 1 (a)
    s = kategori_topk(q, urun, ["a", "a", "b"], ["b", "b"], kesmeler=(1, 10))
    assert s["kategori_top1"] == 0.5 and s["kategori_top10"] == 1.0   # k ürün sayısını aşınca kırpılır


def test_daha_iyi():
    a = {"kategori_top10": 0.8, "kayip": 1.0}
    assert daha_iyi(a, None)
    assert daha_iyi({"kategori_top10": 0.9, "kayip": 2.0}, a)
    assert daha_iyi({"kategori_top10": 0.8, "kayip": 0.5}, a)
    assert not daha_iyi({"kategori_top10": 0.7, "kayip": 0.1}, a)


def test_katman_dondur():
    class Govde(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = torch.nn.Linear(2, 2)
            self.layers = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(4))
            self.final_norm = torch.nn.LayerNorm(2)

    g = Govde()
    assert katman_dondur(g, 0) is None and all(p.requires_grad for p in g.parameters())
    assert katman_dondur(g, 2) == 2
    assert not any(p.requires_grad for p in g.embeddings.parameters())
    assert not any(p.requires_grad for l in g.layers[:2] for p in l.parameters())
    assert all(p.requires_grad for l in g.layers[2:] for p in l.parameters())
    assert all(p.requires_grad for p in g.final_norm.parameters())
    assert katman_dondur(g, 99) == 4                      # katman sayısını aşan değer kırpılır


def test_tur_kayiplari():
    s = tur_kayiplari([1.0, 3.0, 2.0], ["a", "a", "b"])
    assert s == {"a": (4.0, 2), "b": (2.0, 1)}


def test_dogal_birlestirme_ve_filtre():
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "dogal_sorgular_p1.json").write_text(
            json.dumps({"Ayakkabı": ["koşu için rahat ayakkabı", "koşu için rahat ayakkabı"], "bilinmeyen": ["x y"]},
                       ensure_ascii=False), encoding="utf-8")
        (Path(t) / "dogal_sorgular_p2.json").write_text(
            json.dumps({"ayakkabı": ["test sorgusu", "  "], "çanta": ["günlük sırt çantası"]},
                       ensure_ascii=False), encoding="utf-8")
        (Path(t) / "dogal_sorgular_p3.json").write_text("{bozuk", encoding="utf-8")
        sozluk = dogal_sozluk_oku(t)
        assert sozluk["ayakkabı"] == ["koşu için rahat ayakkabı", "test sorgusu"]   # tekrarsız, küçük harf
        temiz, sayac = dogal_filtrele(sozluk, {"ayakkabı", "çanta"}, {"test sorgusu"})
        assert temiz == {"ayakkabı": ["koşu için rahat ayakkabı"], "çanta": ["günlük sırt çantası"]}
        assert sayac["kategori_atilan"] == 1 and sayac["test_sorgusu_atilan"] == 1
        assert dogal_sozluk_oku(Path(t) / "yok") == {}


def test_dogal_pozitifler_varyant_tekrarsiz():
    urunler = [{"urun_id": i, "varyant_grubu": f"g{i % 3}"} for i in range(9)]
    sec = dogal_pozitifler(urunler, 5, random.Random(42))
    assert len(sec) == 3 and len({u["varyant_grubu"] for u in sec}) == 3
    assert len(dogal_pozitifler(urunler, 2, random.Random(42))) == 2


def test_zor_negatif_uygula_ve_sec():
    ornekler = [{"sorgu": f"s{i}", "pozitif": i, "negatif": 0, "negatif_turu": "k"} for i in range(1, 201)]
    zor = {f"s{i}|{i}": 999 for i in range(1, 201)}
    zor["s1|1"] = 1  # pozitifle aynı: uygulanmaz
    n = zor_negatif_uygula(ornekler, zor, 0.5, random.Random(1))
    assert 60 < n < 140
    assert sum(o["negatif_turu"] == "model_zor" for o in ornekler) == n
    assert ornekler[0]["negatif"] == 0
    assert negatif_sec(list(range(10)), 5, 8, random.Random(0)) in (5, 6, 7)
    assert negatif_sec([1, 2, 3], 5, 60, random.Random(0)) is None


def _yaz(klasor, satirlar):
    d = Path(klasor) / "v.jsonl"
    d.write_text("\n".join(json.dumps(s, ensure_ascii=False) if isinstance(s, dict) else s for s in satirlar),
                 encoding="utf-8")
    return d


def test_veri_yukle_gecerli():
    kayit = {"sorgu": "siyah ayakkabı", "pozitif": 1, "negatif": 2, "tur": "x", "kategori": "ayakkabı",
             "negatif_turu": "y"}
    with tempfile.TemporaryDirectory() as t:
        assert veri_yukle(_yaz(t, [kayit, "", kayit])) == [kayit, kayit]


def test_veri_yukle_hatali():
    iyi = {"sorgu": "a", "pozitif": 1, "negatif": 2, "kategori": "k"}
    with tempfile.TemporaryDirectory() as t:
        for kotu in ({**iyi, "negatif": 1}, {"sorgu": "a", "pozitif": 1, "negatif": 2},
                     {**iyi, "sorgu": "  "}, "{bozuk"):
            try:
                veri_yukle(_yaz(t, [kotu]))
            except ValueError:
                continue
            raise AssertionError(f"hata beklenirdi: {kotu}")
        try:
            veri_yukle(Path(t) / "yok.jsonl")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("dosya yok hatası beklenirdi")


if __name__ == "__main__":
    basarisiz = 0
    testler = [(ad, f) for ad, f in sorted(globals().items()) if ad.startswith("test_") and callable(f)]
    for ad, f in testler:
        try:
            f()
            print(f"OK    {ad}")
        except AssertionError:
            basarisiz += 1
            print(f"HATA  {ad}")
            traceback.print_exc(limit=-1)
    print(f"\n{len(testler) - basarisiz}/{len(testler)} test geçti")
    sys.exit(1 if basarisiz else 0)
