"""Havuzda olup etiketi olmayan (sorgu_id, urun_id) çiftlerini bulur.

Kullanım (proje kökünden):
    python olcum/etiketsiz_bul.py              # etiketsizleri yeni_etiketsiz.csv'ye yazar
    python olcum/etiketsiz_bul.py --birlestir  # yeni_etiketler.csv'yi etiketler.csv'ye ekler
Girdiler: olcum/aday_havuzu.csv, olcum/etiketler.csv, (varsa) olcum/yeni_etiketler.csv
Çıktı: olcum/yeni_etiketsiz.csv (aday_havuzu.csv sütunları); etiketler.csv yalnızca --birlestir ile değişir.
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


def birlestir():
    """yeni_etiketler.csv satırlarını etiketler.csv'ye ekler (önce yedek alır)."""
    etiket_yolu, yeni_yolu = OLCUM / "etiketler.csv", OLCUM / "yeni_etiketler.csv"
    if not yeni_yolu.exists():
        sys.exit("HATA: olcum/yeni_etiketler.csv yok; birleştirilecek bir şey yok.")
    mevcut, yeni = _oku(etiket_yolu), _oku(yeni_yolu)

    gecersiz = yeni[~yeni["etiket"].isin(GECERLI_ETIKETLER)]
    if len(gecersiz):
        print(gecersiz[["sorgu_id", "urun_id", "etiket"]].head(20).to_string(index=False))
        sys.exit(f"HATA: yeni_etiketler.csv'de {len(gecersiz)} satırın etiketi 0/1/2 değil; birleştirme yapılmadı.")
    kendi_ici = yeni.duplicated(["sorgu_id", "urun_id"], keep=False)
    if kendi_ici.any():
        print(yeni.loc[kendi_ici, ["sorgu_id", "urun_id"]].head(20).to_string(index=False))
        sys.exit(f"HATA: yeni_etiketler.csv içinde {int(kendi_ici.sum())} satır tekrar ediyor; birleştirme yapılmadı.")
    cakisan = _cift_kumesi(yeni) & _cift_kumesi(mevcut)
    if cakisan:
        print("Çakışan çiftler (ilk 20):", sorted(cakisan)[:20])
        sys.exit(f"HATA: {len(cakisan)} (sorgu_id, urun_id) çifti etiketler.csv'de zaten var; birleştirme yapılmadı.")

    yedek = OLCUM / "etiketler_yedek_oncesi.csv"
    shutil.copyfile(etiket_yolu, yedek)
    # mevcut sütun düzeni korunur; yeni dosyada olmayan sütun boş kalır
    ek = yeni.reindex(columns=mevcut.columns, fill_value="")
    pd.concat([mevcut, ek], ignore_index=True).to_csv(etiket_yolu, index=False, encoding="utf-8-sig")
    print(f"Yedek: {yedek.name}")
    print(f"Eklendi: {len(yeni)} satır -> etiketler.csv toplam {len(mevcut) + len(yeni)} satır")


def bul():
    havuz = _oku(OLCUM / "aday_havuzu.csv")
    etiketli = _cift_kumesi(_oku(OLCUM / "etiketler.csv"))
    yeni_yolu = OLCUM / "yeni_etiketler.csv"
    if yeni_yolu.exists():
        yeni = _cift_kumesi(_oku(yeni_yolu))
        print(f"yeni_etiketler.csv bulundu: {len(yeni)} çift etiketli sayıldı.")
        etiketli |= yeni
    maske = [c not in etiketli for c in zip(havuz["sorgu_id"], havuz["urun_id"])]
    etiketsiz = havuz[maske]
    etiketsiz.to_csv(OLCUM / "yeni_etiketsiz.csv", index=False, encoding="utf-8-sig")

    print(f"Havuz: {len(havuz)} çift; etiketsiz: {len(etiketsiz)}")
    if len(etiketsiz):
        print("Sorgu başına etiketsiz sayısı:")
        for sid, n in etiketsiz.groupby("sorgu_id").size().items():
            print(f"  {sid:<5}{n:>4}")
    print("Yazıldı: olcum/yeni_etiketsiz.csv")


def main():
    ap = argparse.ArgumentParser(description="Etiketsiz havuz çiftlerini bulur / yeni etiketleri birleştirir.")
    ap.add_argument("--birlestir", action="store_true",
                    help="yeni_etiketler.csv'yi etiketler.csv'ye ekler (yedek alır)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    birlestir() if args.birlestir else bul()


if __name__ == "__main__":
    main()
