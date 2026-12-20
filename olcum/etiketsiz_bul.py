"""Havuzda olup etiketi olmayan (sorgu_id, urun_id) çiftlerini bulur.

Kullanım (proje kökünden):
    python olcum/etiketsiz_bul.py              # etiketsizleri yeni_etiketsiz.csv'ye yazar
    python olcum/etiketsiz_bul.py --birlestir  # yeni_etiketler.csv'yi etiketler.csv'ye ekler
    --ek _yeni ile tüm dosya adlarına sonek eklenir (aday_havuzu_yeni.csv, etiketler_yeni.csv, ...).
Girdiler: olcum/aday_havuzu{ek}.csv, olcum/etiketler{ek}.csv (ek varken yoksa boş sayılır),
          (varsa) olcum/yeni_etiketler{ek}.csv
Çıktı: olcum/yeni_etiketsiz{ek}.csv (aday_havuzu sütunları); etiketler{ek}.csv yalnızca --birlestir ile değişir.
"""
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

OLCUM = Path(__file__).resolve().parent
GECERLI_ETIKETLER = {"0", "1", "2"}


def _oku(dosya):
    return pd.read_csv(dosya, encoding="utf-8-sig", dtype=str).fillna("")


def _cift_kumesi(df):
    return set(zip(df["sorgu_id"], df["urun_id"]))


def birlestir(ek=""):
    """yeni_etiketler{ek}.csv satırlarını etiketler{ek}.csv'ye ekler (hedef varsa önce yedek alır)."""
    etiket_yolu, yeni_yolu = OLCUM / f"etiketler{ek}.csv", OLCUM / f"yeni_etiketler{ek}.csv"
    if not yeni_yolu.exists():
        sys.exit(f"HATA: olcum/{yeni_yolu.name} yok; birleştirilecek bir şey yok.")
    yeni = _oku(yeni_yolu)
    hedef_var = etiket_yolu.exists()
    # hedef yoksa yeni dosyadaki sütunlarla oluşturulur
    mevcut = _oku(etiket_yolu) if hedef_var else yeni.iloc[0:0]

    gecersiz = yeni[~yeni["etiket"].isin(GECERLI_ETIKETLER)]
    if len(gecersiz):
        print(gecersiz[["sorgu_id", "urun_id", "etiket"]].head(20).to_string(index=False))
        sys.exit(f"HATA: {yeni_yolu.name}'de {len(gecersiz)} satırın etiketi 0/1/2 değil; birleştirme yapılmadı.")
    kendi_ici = yeni.duplicated(["sorgu_id", "urun_id"], keep=False)
    if kendi_ici.any():
        print(yeni.loc[kendi_ici, ["sorgu_id", "urun_id"]].head(20).to_string(index=False))
        sys.exit(f"HATA: {yeni_yolu.name} içinde {int(kendi_ici.sum())} satır tekrar ediyor; birleştirme yapılmadı.")
    cakisan = _cift_kumesi(yeni) & _cift_kumesi(mevcut)
    if cakisan:
        print("Çakışan çiftler (ilk 20):", sorted(cakisan)[:20])
        sys.exit(f"HATA: {len(cakisan)} (sorgu_id, urun_id) çifti {etiket_yolu.name}'de zaten var; birleştirme yapılmadı.")

    yedek = OLCUM / f"etiketler{ek}_yedek_oncesi.csv"
    if hedef_var:
        shutil.copyfile(etiket_yolu, yedek)
    # mevcut sütun düzeni korunur; yeni dosyada olmayan sütun boş kalır
    eklenen = yeni.reindex(columns=mevcut.columns, fill_value="")
    pd.concat([mevcut, eklenen], ignore_index=True).to_csv(etiket_yolu, index=False, encoding="utf-8-sig")
    if hedef_var:
        print(f"Yedek: {yedek.name}")
    print(f"Eklendi: {len(yeni)} satır -> {etiket_yolu.name} toplam {len(mevcut) + len(yeni)} satır")


def bul(ek=""):
    havuz = _oku(OLCUM / f"aday_havuzu{ek}.csv")
    etiket_yolu = OLCUM / f"etiketler{ek}.csv"
    # ek varken etiket dosyası henüz olmayabilir (boş küme); eksiz halde yoksa hata verir
    if ek and not etiket_yolu.exists():
        etiketli = set()
    else:
        etiketli = _cift_kumesi(_oku(etiket_yolu))
    yeni_yolu = OLCUM / f"yeni_etiketler{ek}.csv"
    if yeni_yolu.exists():
        yeni = _cift_kumesi(_oku(yeni_yolu))
        print(f"{yeni_yolu.name} bulundu: {len(yeni)} çift etiketli sayıldı.")
        etiketli |= yeni
    maske = [c not in etiketli for c in zip(havuz["sorgu_id"], havuz["urun_id"])]
    etiketsiz = havuz[maske]
    etiketsiz.to_csv(OLCUM / f"yeni_etiketsiz{ek}.csv", index=False, encoding="utf-8-sig")

    print(f"Havuz: {len(havuz)} çift; etiketsiz: {len(etiketsiz)}")
    if len(etiketsiz):
        print("Sorgu başına etiketsiz sayısı:")
        for sid, n in etiketsiz.groupby("sorgu_id").size().items():
            print(f"  {sid:<5}{n:>4}")
    print(f"Yazıldı: olcum/yeni_etiketsiz{ek}.csv")


def main():
    ap = argparse.ArgumentParser(description="Etiketsiz havuz çiftlerini bulur / yeni etiketleri birleştirir.")
    ap.add_argument("--birlestir", action="store_true",
                    help="yeni_etiketler.csv'yi etiketler.csv'ye ekler (yedek alır)")
    ap.add_argument("--ek", default="", help="dosya adı soneki (örn. _yeni)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    birlestir(args.ek) if args.birlestir else bul(args.ek)


if __name__ == "__main__":
    main()
