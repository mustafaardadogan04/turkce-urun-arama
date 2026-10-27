"""Ayar dosyalarını okur ve proje yollarını çözer."""
from pathlib import Path

import yaml

PROJE_KOKU = Path(__file__).resolve().parent.parent


def ayar_yukle(ad="tr"):
    """ayarlar/<ad>.yaml dosyasını sözlük olarak döndürür."""
    dosya = PROJE_KOKU / "ayarlar" / f"{ad}.yaml"
    with open(dosya, encoding="utf-8") as f:
        return yaml.safe_load(f)


def yol(ayar, anahtar):
    """Ayardaki 'veri' bölümünden proje köküne göre mutlak yol üretir."""
    return PROJE_KOKU / ayar["veri"][anahtar]
