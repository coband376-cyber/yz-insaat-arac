# -*- coding: utf-8 -*-
"""
Yedi modülün tek merkezden tanımı.

Bu dosya UYGULAMANIN, EĞİTİM BETİKLERİNİN ve TEST BETİĞİNİN ortak sözleşmesidir.
Öğrenciler bu dosyayı DEĞİŞTİRMEZ: girdi sütunları, hedef ve görev türü burada sabittir.
Böylece her öğrencinin modeli aynı formu doldurur ve aynı ölçütle değerlendirilir.
"""
import os
from pathlib import Path

KOK = Path(os.environ.get("YZ_DEPO") or Path(__file__).resolve().parent.parent)  # YZ_DEPO: öğretmen, başka bir depoyu değerlendirirken

MODULLER = {
    "maliyet": dict(
        sira=1, baslik="İnşaat Maliyet Tahmini",
        ozet="Alan, kat sayısı, yapım yılı, zemin sınıfı ve şehre göre toplam proje maliyeti.",
        gorev="regresyon", hedef="toplam_maliyet_TL", birim="TL",
        gosterim=dict(carpan=1e6, birim="milyon TL", ondalik=1),
        veri="maliyet_egitim.csv",
        girdiler=["alan_m2", "kat_sayisi", "insaat_yili", "zemin_sinifi", "sehir"],
        negatif_olamaz=True, olcut="r2",
    ),
    "sure": dict(
        sira=2, baslik="Yapım Süresi Tahmini",
        ozet="Alan, kat sayısı, yapım yılı, zemin sınıfı ve şehre göre proje süresi (ay).",
        gorev="regresyon", hedef="sure_ay", birim="ay",
        gosterim=dict(carpan=1.0, birim="ay", ondalik=1),
        veri="sure_egitim.csv",
        girdiler=["alan_m2", "kat_sayisi", "insaat_yili", "zemin_sinifi", "sehir"],
        negatif_olamaz=True, olcut="r2",
    ),
    "sehim": dict(
        sira=3, baslik="Kiriş Sehim Tahmini",
        ozet="Malzeme, kesit ve yüke göre kirişin orta nokta sehimi (mm).",
        gorev="regresyon", hedef="sehim_mm", birim="mm",
        gosterim=dict(carpan=1.0, birim="mm", ondalik=1),
        veri="sehim_egitim.csv",
        girdiler=["malzeme", "kesit_tipi", "aciklik_m", "yayili_yuk_kNm", "noktasal_yuk_kN",
                  "kesit_genislik_m", "kesit_yukseklik_m"],
        negatif_olamaz=True, olcut="r2",
    ),
    "hasar": dict(
        sira=4, baslik="Bina Hasar Seviyesi Tahmini",
        ozet="Yapı bilgisi, deprem ve çatlak yoğunluğuna göre hasar seviyesi (Hasarsız … Yıkık).",
        gorev="siniflandirma", hedef="hasar_seviyesi", birim="",
        siniflar={0: "Hasarsız", 1: "Hafif", 2: "Orta", 3: "Ağır", 4: "Yıkık"},
        veri="hasar_egitim.csv",
        girdiler=["yapi_turu", "kat_sayisi", "insaat_yili", "deprem_bolgesi", "pga_g",
                  "catl_yogunluk", "deformasyon_yuzde", "doseme_hasari", "kolon_hasari"],
        olcut="accuracy",
    ),
    "zemin": dict(
        sira=5, baslik="Sıvılaşma Riski Tahmini",
        ozet="SPT ve deprem verisine göre kumlu tabakada sıvılaşma riski (var / beklenmiyor).",
        gorev="siniflandirma", hedef="sivilasma", birim="",
        siniflar={0: "Sıvılaşma beklenmiyor", 1: "Sıvılaşma riski var"},
        pozitif_sinif=1,
        veri="zemin_egitim.csv", grup="sondaj_no",
        girdiler=["PGA_g", "derinlik_m", "gwt_m", "N1_60", "ince_dane_yuzde", "sigma_v_eff_kPa"],
        olcut="accuracy",
    ),
    "enerji": dict(
        sira=6, baslik="Bina Enerji Tüketimi Tahmini",
        ozet="Bina, yalıtım ve sistem özelliklerine göre yıllık enerji tüketimi (kWh/m²) ve enerji sınıfı.",
        gorev="regresyon", hedef="enerji_tuk_kWh_m2", birim="kWh/m²",
        gosterim=dict(carpan=1.0, birim="kWh/m² yıl", ondalik=1),
        sinif_esikleri=dict(sinirlar=[75, 100, 150, 200, 250], etiketler=["A", "B", "C", "D", "E", "F"]),
        veri="enerji_egitim.csv",
        girdiler=["bina_tipi", "iklim_bolgesi", "cephe_yonu", "kat_sayisi", "bina_yasi", "brut_alan_m2",
                  "pencere_orani", "hava_sizintisi_ACH", "yalitim_turu", "yalitim_kalinlik_cm", "isitma_sistemi"],
        negatif_olamaz=True, olcut="r2",
    ),
    "beton": dict(
        sira=7, baslik="Beton Dayanımı Tahmini",
        ozet="Beton karışım bileşenlerine ve yaşına göre basınç dayanımı (MPa).",
        gorev="regresyon", hedef="dayanim_MPa", birim="MPa",
        gosterim=dict(carpan=1.0, birim="MPa", ondalik=1),
        veri="beton_egitim.csv",
        girdiler=["cimento_kg", "curuf_kg", "kul_kg", "su_kg", "superakiskan_kg", "iri_agrega_kg",
                  "ince_agrega_kg", "yas_gun"],
        negatif_olamaz=True, olcut="r2",
    ),
}


ORTAK_VERI = {"enerji"}  # verisi depoyla gelen (öğrenciye özel olmayan) modüller


def modul_klasoru(ad):
    return KOK / "modules" / ad


def model_yolu(ad):
    return modul_klasoru(ad) / "model" / "model.joblib"


def meta_yolu(ad):
    return modul_klasoru(ad) / "model" / "meta.json"


def veri_yolu(ad):
    m = MODULLER[ad]
    return modul_klasoru(ad) / "data" / m["veri"] if m["veri"] else None
