"""Sorgu yazım düzeltme: ürün sözlüğü + Levenshtein yakınlığı."""
import json
import re
from collections import Counter
from pathlib import Path

from arama.metin import katla, kelimeler_ham, kok_bul, normallestir, zeyrek_taniyor_mu

ALANLAR = ("baslik", "kategori_yolu", "marka")


def sozluk_kur(urunler, ayar):
    """Ürün alanlarındaki ham kelimelerin sıklık sözlüğünü ({kelime: sayı}) döndürür."""
    ayar_metin = ayar["metin"]
    en_az = ayar["yazim"]["en_az_uzunluk"]
    sayac = Counter()
    for degerler in zip(*(urunler[a] for a in ALANLAR)):
        for deger in degerler:
            sayac.update(kelimeler_ham(deger, ayar_metin))  # NaN -> '' -> boş liste
    return {
        k: n for k, n in sorted(sayac.items(), key=lambda x: -x[1])
        if len(k) >= en_az and not any(c.isdigit() for c in k)
    }


def sozluk_kaydet(sozluk, yol):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    with open(yol, "w", encoding="utf-8") as f:
        json.dump(sozluk, f, ensure_ascii=False)


def sozluk_yukle(yol):
    with open(yol, encoding="utf-8") as f:
        return json.load(f)


def model_sorgusu(orijinal, duzeltmeler):
    """Anlam araması ve yeniden sıralama için sorgu: kullanıcının yazdığı metin + yalnızca otomatik düzeltmeler.

    BM25 normalleştirilmiş metni kullanır; sinir ağı modelleri ise metni olduğu gibi görmeyi tercih eder
    ("4k" -> "4 k" gibi bölmeler ve noktalama silme bu modellerin anlamasını bozabilir).
    """
    metin = orijinal.strip()
    for z in duzeltmeler:
        if z.get("tur") != "otomatik":
            continue
        # Düzeltme kelimesi normalleştirilmiş (küçük harf) biçimde; Türkçe küçük harfe göre bütün kelime eşleşmesi aranır
        desen = re.compile(rf"(?<![0-9a-zçğıöşüâî]){re.escape(z['kelime'])}(?![0-9a-zçğıöşüâî])")
        kucuk = metin.replace("I", "ı").replace("İ", "i").lower()
        m = desen.search(kucuk)
        if m:
            metin = metin[:m.start()] + z["oneri"] + metin[m.end():]
    return metin


class YazimDuzeltici:
    def __init__(self, sozluk, ayar_yazim, gereksiz_kelimeler=(), kok_yontemi="yok"):
        try:
            from rapidfuzz import process
            from rapidfuzz.distance import Levenshtein
        except ImportError as e:
            raise ImportError("Yazım düzeltme için rapidfuzz gerekli: pip install rapidfuzz") from e
        self._process = process
        self._uzaklik = Levenshtein.distance
        self.sozluk = sozluk
        self.ayar = ayar_yazim
        self.gereksiz = set(gereksiz_kelimeler)
        self.kok_yontemi = kok_yontemi
        self.kelimeler = list(sozluk)
        self.katli = [katla(w) for w in self.kelimeler]
        # Aynı katlanmış biçime düşen kelimelerden en sık olanı
        self.katli_en_sik = {}
        for w, k in zip(self.kelimeler, self.katli):
            eski = self.katli_en_sik.get(k)
            if eski is None or sozluk[w] > sozluk[eski]:
                self.katli_en_sik[k] = w

    def _aday(self, t, f):
        """(aday, uzaklık) ya da None. A: Türkçe karakter düzeltmesi, B: Levenshtein."""
        katli_t = katla(t)
        w = self.katli_en_sik.get(katli_t)
        if w and w != t and self.sozluk[w] > f:
            return w, 0
        d = 1 if len(t) <= 5 else 2
        sonuclar = self._process.extract(
            katli_t, self.katli, scorer=self._uzaklik, score_cutoff=d, limit=20
        )
        en_iyi = None
        for _, uzaklik, idx in sonuclar:
            w = self.kelimeler[idx]
            if w == t:
                continue
            anahtar = (uzaklik, -self.sozluk[w])
            if en_iyi is None or anahtar < en_iyi[0]:
                en_iyi = (anahtar, w, uzaklik)
        return (en_iyi[1], en_iyi[2]) if en_iyi else None

    def duzelt(self, sorgu):
        """Sorguyu düzeltir; otomatik değişiklikler uygulanır, öneriler yalnızca listelenir."""
        kelimeler = normallestir(sorgu).split()
        cikti, duzeltmeler = [], []
        en_az = self.ayar["en_az_uzunluk"]
        for t in kelimeler:
            f = self.sozluk.get(t, 0)
            if (not self.ayar.get("acik", True) or any(c.isdigit() for c in t)
                    or len(t) < en_az or t in self.gereksiz
                    or f >= self.ayar["guvenli_siklik"]):
                cikti.append(t)
                continue
            # Sözlükteki bir kökün geçerli çekimi ise yazım hatası sayılmaz
            kok = kok_bul(t, self.kok_yontemi)
            if kok != t and self.sozluk.get(kok, 0) >= self.ayar["guvenli_siklik"]:
                cikti.append(t)
                continue
            # Zeyrek'in geçerli saydığı kelime düzeltilmez (katalogda geçmemesi hata değildir);
            # ancak ASCII yazılmış kelimenin belirgin sıklıkta Türkçe karakterli karşılığı varsa kural atlanır
            if self.kok_yontemi == "zeyrek" and zeyrek_taniyor_mu(t):
                w_tr = self.katli_en_sik.get(katla(t))
                if not (w_tr and w_tr != t and self.sozluk[w_tr] >= self.ayar["oneri_orani"] * max(f, 1)):
                    cikti.append(t)
                    continue
            aday = self._aday(t, f)
            if not aday:
                cikti.append(t)
                continue
            w, uzaklik = aday
            neden = "türkçe karakter" if uzaklik == 0 else "yazım hatası"
            # Türkçe karakter düzeltmesi: aday belirgin biçimde daha sıksa uygulanır
            if f == 0 or (uzaklik == 0 and self.sozluk[w] >= self.ayar["oneri_orani"] * f):
                cikti.append(w)
                tur = "otomatik"
            elif self.sozluk[w] >= self.ayar["oneri_orani"] * f:
                cikti.append(t)
                tur = "oneri"
            else:
                cikti.append(t)
                continue
            duzeltmeler.append({"kelime": t, "oneri": w, "uzaklik": uzaklik, "tur": tur, "neden": neden})
        return {"orijinal": sorgu, "duzeltilmis": " ".join(cikti), "duzeltmeler": duzeltmeler}
