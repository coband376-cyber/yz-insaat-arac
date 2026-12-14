# -*- coding: utf-8 -*-
"""
Modül doğrulama betiği. Hem öğrenci kendi modelini kontrol etmek için hem de hoca puanlamak için kullanır.

  python tools/test_modul.py enerji                 # tek modül
  python tools/test_modul.py --hepsi                # yedi modülün hepsi, özet tablo
  python tools/test_modul.py --hepsi --gizli KLASOR # hocanın gizli test dosyalarıyla puanlama

Gizli test klasöründe <modul>_gizli_test.csv dosyaları bulunur (yalnızca hocada olur).
Gizli klasör verilmezse model yalnızca tutarlılık kontrollerinden geçirilir, başarı puanlanmaz.
"""
import argparse
import json
import os
import re
import sys
import warnings
from pathlib import Path

if "--depo" in sys.argv:  # öğretmen: başka bir deponun modüllerini bu (temiz) kopyanın kurallarıyla değerlendirir
    os.environ["YZ_DEPO"] = str(Path(sys.argv[sys.argv.index("--depo") + 1]).resolve())
BETIK_KOKU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BETIK_KOKU))

import joblib
import numpy as np
import pandas as pd
import sklearn

from core.moduller import KOK, MODULLER, ORTAK_VERI, meta_yolu, model_yolu, veri_yolu
from core.yardimci import _metrikler, veri_ozeti

ESIKLER = json.load(open(BETIK_KOKU / "tools" / "esikler.json", encoding="utf-8"))
OK, UYARI, HATA = "TAMAM", "UYARI", "HATA"


def _requirements_surumu(paket):
    for satir in (BETIK_KOKU / "requirements.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(rf"{paket}==([\w.]+)", satir.strip(), re.I)
        if m:
            return m.group(1)
    return None


def _taban_satir(girdiler):
    satir = {}
    for g in girdiler:
        satir[g["ad"]] = g.get("varsayilan", g["secenekler"][0]) if g["tip"] == "kategori" else (int(g["medyan"]) if g.get("tamsayi") else g["medyan"])
    return satir


def modul_test(ad, gizli_klasor=None, kayit=None, paket=None):
    """(durum, [(kontrol, sonuc, mesaj)...], bilgi sözlüğü) döndürür. durum: BOŞ / KALDI / GEÇTİ / EK PUAN / KONTROLLÜ"""
    m = MODULLER[ad]
    kontroller, bilgi = [], {}

    def ekle(kontrol, sonuc, mesaj=""):
        kontroller.append((kontrol, sonuc, mesaj))

    if m.get("hazir_degil") or not model_yolu(ad).exists() or not meta_yolu(ad).exists():
        return "BOŞ", kontroller, bilgi

    # --- meta.json ---
    try:
        meta = json.load(open(meta_yolu(ad), encoding="utf-8"))
    except Exception as e:
        ekle("meta.json okunuyor", HATA, str(e))
        return "KALDI", kontroller, bilgi
    ekle("meta.json okunuyor", OK)

    adlar = [g["ad"] for g in meta.get("girdiler", [])]
    if adlar != m["girdiler"]:
        ekle("girdi sütunları sözleşmeyle aynı", HATA, f"beklenen {m['girdiler']}, bulunan {adlar}")
    else:
        ekle("girdi sütunları sözleşmeyle aynı", OK)
    eksik = [k for k in ("cv", "taban", "algoritma", "parametreler", "sinirlar", "n_egitim") if not meta.get(k)]
    ekle("meta alanları (cv, taban, algoritma, parametreler, sinirlar) dolu", HATA if eksik else OK,
         f"eksik: {eksik}" if eksik else "")
    if m["gorev"] == "siniflandirma" and not meta.get("siniflar"):
        ekle("sınıf etiketleri", HATA, "meta.json içinde 'siniflar' yok")

    # --- veri paketi ve kopya kontrolü ---
    if ad not in ORTAK_VERI:
        kimlik_yolu = KOK / "ogrenci_kimligi.json"
        kimlik = json.load(open(kimlik_yolu, encoding="utf-8")) if kimlik_yolu.exists() else None
        yol = veri_yolu(ad)
        if kimlik is None or not yol.exists():
            ekle("VeriPaketi kopyalanmış (ogrenci_kimligi.json ve veri dosyası var)", HATA, "README adım 2'ye bakın")
        else:
            ozet = veri_ozeti(yol)
            beklenen = kimlik["veri_ozeti"].get(ad)
            if kayit is not None:
                if paket is None or str(paket) not in kayit:
                    ekle("kayıt tablosunda paket", HATA, f"paket {paket} yok")
                    beklenen = None
                else:
                    ekle("kimlik dosyası kayıt tablosuyla uyumlu", OK if kimlik.get("paket_no") == int(paket) else HATA,
                         "" if kimlik.get("paket_no") == int(paket) else f"kimlik paket_no={kimlik.get('paket_no')}, beklenen {paket}")
                    beklenen = kayit[str(paket)].get(ad)
            ekle("veri dosyası pakete ait ve değiştirilmemiş", OK if ozet == beklenen else HATA,
                 "" if ozet == beklenen else "veri dosyasının içeriği paketle uyuşmuyor (başka birinin dosyası ya da değiştirilmiş)")
            ekle("model bu veri dosyasıyla eğitilmiş", OK if meta.get("veri_ozeti") == ozet else HATA,
                 "" if meta.get("veri_ozeti") == ozet else "meta.json başka bir veriyle eğitilmiş bir modele ait; modeli kendi verinizle yeniden eğitin")
            bilgi["paket_no"] = kimlik.get("paket_no")

    # --- sürüm ---
    pin, kurulu = _requirements_surumu("scikit-learn"), sklearn.__version__
    if meta.get("sklearn_versiyonu") != pin:
        ekle("scikit-learn sürümü requirements.txt ile uyumlu", HATA,
             f"model {meta.get('sklearn_versiyonu')} ile eğitilmiş, requirements.txt {pin} diyor. "
             f"Önce `pip install -r requirements.txt`, sonra yeniden eğitin.")
    elif kurulu != pin:
        ekle("scikit-learn sürümü requirements.txt ile uyumlu", UYARI, f"bu ortamda {kurulu} kurulu, {pin} olmalı")
    else:
        ekle("scikit-learn sürümü requirements.txt ile uyumlu", OK)

    # --- yükleme ---
    with warnings.catch_warnings(record=True) as uyarilar:
        warnings.simplefilter("always")
        try:
            model = joblib.load(model_yolu(ad))
        except Exception as e:
            ekle("model yükleniyor", HATA, f"{type(e).__name__}: {e}")
            return "KALDI", kontroller, bilgi
    surum_uyari = [w for w in uyarilar if "version" in str(w.message).lower()]
    ekle("model yükleniyor", UYARI if surum_uyari else OK, "sürüm uyarısı alındı" if surum_uyari else "")

    # --- tahmin kontrolleri (ham veriyle) ---
    egitim = pd.read_csv(veri_yolu(ad))[m["girdiler"]]
    try:
        tahmin = np.asarray(model.predict(egitim.head(30)), dtype=float)
        gecerli = len(tahmin) == 30 and np.isfinite(tahmin).all()
        ekle("ham veriyle tahmin (30 satır)", OK if gecerli else HATA, "" if gecerli else "NaN/sonsuz ya da yanlış uzunluk")
    except Exception as e:
        ekle("ham veriyle tahmin (30 satır)", HATA, f"{type(e).__name__}: {e}")
        return "KALDI", kontroller, bilgi

    taban = _taban_satir(meta["girdiler"])
    try:
        sorun = []
        for g in meta["girdiler"]:
            if g["tip"] == "kategori":
                for s in g["secenekler"]:
                    tahmin1 = model.predict(pd.DataFrame([{**taban, g["ad"]: s}]))
                    if not np.isfinite(np.asarray(tahmin1, dtype=float)).all():
                        sorun.append(f"{g['ad']}={s}")
        ekle("her kategori seçeneği çalışıyor", HATA if sorun else OK, ", ".join(sorun))
    except Exception as e:
        ekle("her kategori seçeneği çalışıyor", HATA, f"{type(e).__name__}: {e}")

    try:
        uclar = []
        for g in meta["girdiler"]:
            if g["tip"] == "sayi":
                for v in (g["min"], g["max"]):
                    v = int(v) if g.get("tamsayi") else v
                    tahmin1 = np.asarray(model.predict(pd.DataFrame([{**taban, g["ad"]: v}])), dtype=float)
                    uclar.append(tahmin1[0])
        ekle("aralık uç değerlerinde sonlu tahmin", OK if np.isfinite(uclar).all() else HATA)
        if m["gorev"] == "regresyon" and m.get("negatif_olamaz"):
            ekle("uç değerlerde negatif tahmin yok", UYARI if min(uclar) < 0 else OK,
                 f"en küçük tahmin {min(uclar):.3g}" if min(uclar) < 0 else "")
    except Exception as e:
        ekle("aralık uç değerlerinde sonlu tahmin", HATA, f"{type(e).__name__}: {e}")

    if m["gorev"] == "regresyon" and m.get("negatif_olamaz"):
        ekle("eğitim verisinde negatif tahmin yok", HATA if (tahmin < 0).any() else OK)

    # tutarlılık: aynı girdi aynı çıktı, sıra ve toplu/tek satır fark etmez
    ornek = egitim.sample(10, random_state=1)
    a = np.asarray(model.predict(ornek), dtype=float)
    b = np.asarray(model.predict(ornek), dtype=float)
    c = np.asarray(model.predict(ornek.iloc[::-1]), dtype=float)[::-1]
    d = np.array([np.asarray(model.predict(ornek.iloc[[i]]), dtype=float)[0] for i in range(len(ornek))])
    tutarli = np.allclose(a, b) and np.allclose(a, c) and np.allclose(a, d)
    ekle("tutarlılık (tekrar, sıra, tek satır/toplu)", OK if tutarli else HATA)

    hatalar = [k for k in kontroller if k[1] == HATA]
    durum = "KALDI" if hatalar else "KONTROLLÜ"

    # --- gizli test ---
    if gizli_klasor:
        yol = Path(gizli_klasor) / f"{ad}_gizli_test.csv"
        if not yol.exists():
            ekle("gizli test dosyası", UYARI, f"{yol.name} bulunamadı")
        elif not hatalar:
            test = pd.read_csv(yol)
            y_tahmin = np.asarray(model.predict(test[m["girdiler"]]))
            sonuc = _metrikler(ad, test[m["hedef"]], y_tahmin)
            bilgi["gizli"] = sonuc
            es = ESIKLER[ad]
            olcut = es["olcut"]
            deger = sonuc[olcut]
            gecer = deger >= es["gecer"]
            hedef = deger >= es["hedef"]
            for ek_olcut, alt in es.get("ek_kosullar", {}).items():
                if sonuc.get(ek_olcut, 0) < alt["gecer"]:
                    gecer = False
                if sonuc.get(ek_olcut, 0) < alt["hedef"]:
                    hedef = False
            durum = "EK PUAN" if hedef else ("GEÇTİ" if gecer else "KALDI")
            ekle(f"gizli test: {olcut} = {deger:.3f} (geçme ≥ {es['gecer']}, hedef ≥ {es['hedef']})",
                 OK if gecer else HATA, ", ".join(f"{k}={v:.3f}" for k, v in sonuc.items()))
            cv_deger = (meta.get("cv") or {}).get(olcut)
            if cv_deger is not None and cv_deger - deger > 0.15:
                ekle("rapordaki çapraz doğrulama ile gizli test uyumu", UYARI,
                     f"CV {cv_deger:.3f} ama gizli test {deger:.3f}: aşırı öğrenme ya da sızıntı olabilir")
    return durum, kontroller, bilgi


def _yazdir(ad, durum, kontroller, bilgi):
    print(f"\n=== {ad}: {MODULLER[ad]['baslik']} ===")
    if durum == "BOŞ":
        print("  model dosyaları yok (modül eklenmemiş)")
        return
    for k, s, mesaj in kontroller:
        isaret = {"TAMAM": "[ok]  ", "UYARI": "[uyarı]", "HATA": "[HATA]"}[s]
        print(f"  {isaret} {k}" + (f" — {mesaj}" if mesaj else ""))
    print(f"  SONUÇ: {durum}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modul", nargs="?", choices=list(MODULLER))
    p.add_argument("--hepsi", action="store_true")
    p.add_argument("--gizli", default=None, help="<modul>_gizli_test.csv dosyalarının klasörü")
    p.add_argument("--depo", default=None, help="(öğretmen) değerlendirilecek öğrenci deposu")
    p.add_argument("--kayit", default=None, help="(öğretmen) ogrenci_hashleri.json")
    p.add_argument("--paket", default=None, help="(öğretmen) öğrencinin paket numarası")
    p.add_argument("--json", default=None, help="sonucu JSON olarak yaz")
    a = p.parse_args()
    if not a.modul and not a.hepsi:
        p.error("modül adı verin ya da --hepsi kullanın")

    adlar = list(MODULLER) if a.hepsi else [a.modul]
    kayit = json.load(open(a.kayit, encoding="utf-8")) if a.kayit else None
    ozet, js = [], {}
    for ad in adlar:
        durum, kontroller, bilgi = modul_test(ad, a.gizli, kayit, a.paket)
        js[ad] = {"durum": durum, "gizli": bilgi.get("gizli"), "paket_no": bilgi.get("paket_no"),
                  "hatalar": [f"{k}: {m}" for k, s, m in kontroller if s == HATA]}
        _yazdir(ad, durum, kontroller, bilgi)
        ozet.append((ad, durum, bilgi))
    if a.hepsi:
        print("\n=== ÖZET ===")
        for ad, durum, bilgi in ozet:
            g = bilgi.get("gizli")
            extra = "  " + ", ".join(f"{k}={v:.3f}" for k, v in g.items()) if g else ""
            print(f"  {ad:8s} {durum}{extra}")
        sayilan = [(ad, d) for ad, d, _ in ozet if ad != "enerji"]  # enerji örnek modüldür, sayılmaz
        eklenen = sum(d != "BOŞ" for _, d in sayilan)
        gecen = sum(d in ("GEÇTİ", "EK PUAN", "KONTROLLÜ") for _, d in sayilan)
        print(f"\n  Eklenen modül: {eklenen}, geçen: {gecen} (zorunlu en az 3; enerji örnek olduğu için sayılmaz)")
    if a.json:
        json.dump(js, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    sys.exit(1 if any(d == "KALDI" for _, d, _ in ozet) else 0)


if __name__ == "__main__":
    main()
