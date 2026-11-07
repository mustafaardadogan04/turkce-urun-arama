"""Hat profillerinin hız ve bellek ölçümü.

Kullanım (proje kökünden; her profil ayrı süreçte çalıştırılır ki bellek karışmasın):
    python olcum/hiz_olcum.py --profil hafif
    python olcum/hiz_olcum.py --profil tam --aday 20 --sorgu-sayisi 30
Çıktı: ekrana tablo + olcum/hiz_sonuclari.csv'ye bir satır eklenir (profil, aday, sorgu sayısı, süreler, bellek).
Sorgular test_sorgulari.csv'den eşit aralıkla seçilir; filtre ve varyant gruplama kapalı (tarama.py koşulu).
İlk sorgu (ısınma) ayrı raporlanır, istatistiğe girmez.
"""
import argparse
import csv
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

import pandas as pd  # noqa: E402

from arama.hat import AramaHatti  # noqa: E402

OLCUM = KOK / "olcum"
ASAMALAR = ["yazim", "bm25", "vektor", "rrf", "yeniden_siralama", "toplam"]


def swap_mb():
    """macOS toplam swap kullanımı (MB); okunamazsa None."""
    try:
        cikti = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        return float(cikti.split("used =")[1].split("M")[0])
    except Exception:
        return None


def yuzdelik(degerler, y):
    s = sorted(degerler)
    return s[min(len(s) - 1, int(round(y / 100 * (len(s) - 1))))]


def main():
    ap = argparse.ArgumentParser(description="Hat hız ve bellek ölçümü.")
    ap.add_argument("--profil", required=True)
    ap.add_argument("--aday", type=int, default=None, help="yeniden sıralanan aday sayısı (ayarı geçersiz kılar)")
    ap.add_argument("--sorgu-sayisi", type=int, default=30)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    sorgular = pd.read_csv(OLCUM / "test_sorgulari.csv", encoding="utf-8-sig", dtype=str).fillna("")
    adim = max(1, len(sorgular) // args.sorgu_sayisi)
    secili = sorgular.iloc[::adim].head(args.sorgu_sayisi)

    swap0 = swap_mb()
    t0 = time.perf_counter()
    hat = AramaHatti(profil=args.profil)
    if args.aday:
        hat.ayar["yeniden_siralama"]["aday_sayisi"] = args.aday
    yukleme = time.perf_counter() - t0
    isinma = hat.isinma() / 1000
    rss_isinma = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # macOS: bayt -> MB

    sureler = {a: [] for a in ASAMALAR}
    for r in secili.itertuples():
        s = hat.ara(r.sorgu, filtre=False, varyant_grupla=False)["sureler"]
        for a in ASAMALAR:
            sureler[a].append(s.get(a, 0.0))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    swap1 = swap_mb()

    n = len(secili)
    print(f"Profil: {args.profil} | aday: {args.aday or hat.ayar['yeniden_siralama']['aday_sayisi']} | {n} sorgu")
    print(f"Dizin+model nesneleri yükleme: {yukleme:.1f} sn | ısınma (ilk sorgu): {isinma:.1f} sn")
    print(f"{'aşama':<18}{'medyan ms':>11}{'ort ms':>10}{'p95 ms':>10}")
    for a in ASAMALAR:
        v = sureler[a]
        print(f"{a:<18}{statistics.median(v):>11.0f}{statistics.mean(v):>10.0f}{yuzdelik(v, 95):>10.0f}")
    print(f"En yüksek bellek (RSS): ısınmadan sonra {rss_isinma:.0f} MB, sonda {rss:.0f} MB")
    print(f"Swap kullanımı: önce {swap0} MB, sonra {swap1} MB")

    dosya = OLCUM / "hiz_sonuclari.csv"
    yeni = not dosya.exists()
    with open(dosya, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if yeni:
            w.writerow(["profil", "aday", "sorgu", "yukleme_sn", "isinma_sn", "yazim_ms", "bm25_ms", "vektor_ms", "rrf_ms",
                        "siralama_ms", "toplam_medyan_ms", "toplam_p95_ms", "rss_mb", "swap_once_mb", "swap_sonra_mb"])
        w.writerow([args.profil, args.aday or hat.ayar["yeniden_siralama"]["aday_sayisi"], n, round(yukleme, 1),
                    round(isinma, 1)] + [round(statistics.median(sureler[a])) for a in ASAMALAR[:5]]
                   + [round(statistics.median(sureler["toplam"])), round(yuzdelik(sureler["toplam"], 95)),
                      round(rss), swap0, swap1])
    print("Eklendi: olcum/hiz_sonuclari.csv")


if __name__ == "__main__":
    main()
