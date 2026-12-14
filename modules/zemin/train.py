# -*- coding: utf-8 -*-
"""
ZEMİN MODÜLÜ — Sıvılaşma riski tahmini (ikili sınıflandırma: 0 beklenmiyor / 1 risk var).

Çalıştırma (depo klasöründen):   python modules/zemin/train.py
Ürettiği dosyalar:                modules/zemin/model/model.joblib ve meta.json
Sonra test:                       python tools/test_modul.py zemin

Çapraz doğrulama GroupKFold(5) ile sondaj_no'ya göre gruplanır (aynı sondajın
tabakaları hem eğitimde hem doğrulamada olmasın diye); bu, core/yardimci.py
içinde otomatik yapılır. Seçim kuralı: sıvılaşan tabakaları yakalama oranı
(recall) en az PARAMETRELER["en_az_recall"] olan adaylar arasından en yüksek
doğruluk. Sıvılaşmayı kaçırmak, yanlış alarmdan daha tehlikelidir.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # depo kökünü içe aktarma yoluna ekle

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "en_az_recall": 0.80,                          # seçimde aranan en düşük sıvılaşma yakalama oranı
    "lojistik": {"C": 1.0, "class_weight": None, "max_iter": 5000},
    "lojistik_dengeli": {"C": 1.0, "class_weight": "balanced", "max_iter": 5000},
    "lojistik_polinom_derecesi": 2,                # etkileşimli lojistik (ör. PGA × derinlik, N1_60²)
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 3,
                       "max_features": "sqrt", "class_weight": "balanced"},
    "gradient_boosting": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8},
    "rastgele_tohum": 0,                           # ağaç modelleri için tekrarlanabilirlik
}

MODUL = "zemin"
X, y, gruplar = veri_yukle(MODUL)   # gruplar = sondaj_no; kayit_no, deprem_bolgesi, zemin_tipi, N60 KULLANILMAZ

sayi = X.columns.tolist()           # tüm girdiler sayısal: PGA_g, derinlik_m, gwt_m, N1_60, ince_dane_yuzde, sigma_v_eff_kPa


def on_isleme():
    """Tüm girdiler sayısal olduğundan yalnız standartlaştırma (Pipeline'ın içinde)."""
    return ColumnTransformer([("sayi", StandardScaler(), sayi)])


tohum = PARAMETRELER["rastgele_tohum"]
d = PARAMETRELER["lojistik_polinom_derecesi"]
adaylar = {
    "Lojistik regresyon": Pipeline([("on", on_isleme()), ("model", LogisticRegression(**PARAMETRELER["lojistik"]))]),
    "Lojistik regresyon (dengeli sınıf ağırlığı)": Pipeline([
        ("on", on_isleme()), ("model", LogisticRegression(**PARAMETRELER["lojistik_dengeli"]))]),
    f"Lojistik regresyon + polinom({d})": Pipeline([
        ("on", on_isleme()), ("polinom", PolynomialFeatures(degree=d, include_bias=False)),
        ("model", LogisticRegression(**PARAMETRELER["lojistik"]))]),
    "Rastgele orman": Pipeline([("on", on_isleme()), ("model", RandomForestClassifier(
        **PARAMETRELER["rastgele_orman"], random_state=tohum, n_jobs=-1))]),
    "Gradient Boosting": Pipeline([("on", on_isleme()), ("model", GradientBoostingClassifier(
        **PARAMETRELER["gradient_boosting"], random_state=tohum))]),
}

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# Seçim: recall >= en_az_recall olanlar içinde en yüksek doğruluk (hiçbiri yoksa en yüksek recall).
uygun = [a for a in sonuclar if sonuclar[a]["recall_pozitif"] >= PARAMETRELER["en_az_recall"]]
if uygun:
    secilen = max(uygun, key=lambda a: (sonuclar[a]["accuracy"], sonuclar[a]["recall_pozitif"]))
else:
    secilen = max(sonuclar, key=lambda a: sonuclar[a]["recall_pozitif"])
print(f"\nSeçilen model: {secilen}  (CV doğruluk = {sonuclar[secilen]['accuracy']:.4f}, "
      f"recall = {sonuclar[secilen]['recall_pozitif']:.4f})")
model = adaylar[secilen].fit(X, y)

if "polinom" in secilen:
    model_ayari = {"lojistik": PARAMETRELER["lojistik"], "polinom_derecesi": d}
elif "dengeli" in secilen:
    model_ayari = {"lojistik": PARAMETRELER["lojistik_dengeli"]}
elif "Lojistik" in secilen:
    model_ayari = {"lojistik": PARAMETRELER["lojistik"]}
elif "orman" in secilen:
    model_ayari = {"rastgele_orman": PARAMETRELER["rastgele_orman"]}
else:
    model_ayari = {"gradient_boosting": PARAMETRELER["gradient_boosting"]}

model_kaydet(
    MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={
        "on_isleme": "StandardScaler (tüm girdiler sayısal)",
        "cv": "GroupKFold(5), sondaj_no'ya göre gruplu",
        "secim_kurali": f"recall_pozitif >= {PARAMETRELER['en_az_recall']} olanlar içinde en yüksek doğruluk",
        **model_ayari,
    },
    sinirlar=[
        "Model 49 sondajdan 283 yapay tabaka kaydıyla eğitildi; gerçek sahada SPT ölçüm hataları ve zemin heterojenliği sonucu belirgin şekilde değiştirebilir.",
        "Sıvılaşma sınırına yakın tabakalarda (güvenlik faktörü ≈ 1) model en çok yanılır; sıvılaşan tabakaların yaklaşık %10'unu kaçırabilir, bu nedenle sonuç kesin bir sıvılaşma analizinin yerini tutmaz.",
        "Eğitim aralığının dışında (PGA 0.20–0.40 g, derinlik 1.5–15 m, YASS 1–3 m, N1_60 3–101, ince dane %0–38) tahmin güvenilmezdir.",
        "Deprem büyüklüğü (Mw), zemin plastisitesi ve yaş gibi sıvılaşmayı etkileyen etkenler modelde yoktur; kumlu olmayan zeminlerde kullanılmamalıdır.",
    ],
)
