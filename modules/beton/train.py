# -*- coding: utf-8 -*-
"""
BETON MODÜLÜ — Beton basınç dayanımı tahmini (regresyon, MPa).

Çalıştırma (depo klasöründen):   python modules/beton/train.py
Ürettiği dosyalar:                modules/beton/model/model.joblib ve meta.json
Sonra test:                       python tools/test_modul.py beton

Mühendislik fikri: dayanım numune yaşıyla logaritmik artar (3, 7, 28, 90 gün ...) ve
su/bağlayıcı oranı ile ters orantılıdır (Abrams yasası). yas_gun log1p'den geçirilir;
ikinci derece polinom terimleri su × çimento gibi etkileşimleri (dolaylı olarak su/bağlayıcı
etkisini) yakalar. su_bag_orani sütunu yasaklı olduğu için KULLANILMAZ; model bu etkiyi
ham bileşenlerden kendisi öğrenir.

Yapı modules/enerji/train.py örneğini izler: taban model ölçülür, adaylar
KFold(5, shuffle=True, random_state=42) ile karşılaştırılır, en yüksek R² veren aday
TÜM veriyle eğitilip kaydedilir.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # depo kökünü içe aktarma yoluna ekle

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "yas_log": True,                               # yas_gun'e log1p uygula (dayanım yaşla logaritmik artar)
    "ridge": {"alpha": 1.0},                       # Ridge cezası (büyük = daha düzgün model)
    "polinom_derecesi": 2,                         # polinom Ridge adayında terim derecesi
    "gradient_boosting": {"n_estimators": 1500, "learning_rate": 0.02, "max_depth": 3,
                          "subsample": 0.8, "min_samples_leaf": 1},
    "sinir_agi": {"hidden_layer_sizes": (64, 32), "alpha": 0.01, "learning_rate_init": 0.001,
                  "max_iter": 3000, "early_stopping": False},
    "rastgele_tohum": 0,                           # ağaç ve sinir ağı için tekrarlanabilirlik
}

MODUL = "beton"
X, y, gruplar = veri_yukle(MODUL)   # yalnız sözleşmedeki 8 girdi; numune_no ve su_bag_orani KULLANILMAZ

sayi = X.columns.tolist()           # tüm girdiler sayısal
diger = [c for c in sayi if c != "yas_gun"]


def on_isleme():
    """Tüm sayılar standartlaştırılır; yas_gun isteğe bağlı olarak önce log1p'den geçer."""
    if not PARAMETRELER["yas_log"]:
        return ColumnTransformer([("sayi", StandardScaler(), sayi)])
    return ColumnTransformer([
        ("yas", Pipeline([("log", FunctionTransformer(np.log1p)), ("olcek", StandardScaler())]), ["yas_gun"]),
        ("diger", StandardScaler(), diger),
    ])


tohum = PARAMETRELER["rastgele_tohum"]
d = PARAMETRELER["polinom_derecesi"]
adaylar = {
    "Ridge (ham girdiler)": Pipeline([
        ("on", ColumnTransformer([("sayi", StandardScaler(), sayi)])),
        ("model", Ridge(**PARAMETRELER["ridge"]))]),
    "Ridge + log(yaş)": Pipeline([("on", on_isleme()), ("model", Ridge(**PARAMETRELER["ridge"]))]),
    f"Polinom({d}) Ridge + log(yaş)": Pipeline([
        ("on", on_isleme()),
        ("polinom", PolynomialFeatures(degree=d, include_bias=False)),
        ("model", Ridge(**PARAMETRELER["ridge"]))]),
    "Gradient Boosting": Pipeline([("on", on_isleme()), ("model", GradientBoostingRegressor(
        **PARAMETRELER["gradient_boosting"], random_state=tohum))]),
    # Sinir ağı: TALIMAT gereği hedef StandardScaler ile standartlaştırılır (log ALINMAZ).
    "Yapay sinir ağı (MLP) + standart hedef": TransformedTargetRegressor(
        regressor=Pipeline([("on", on_isleme()), ("model", MLPRegressor(
            **PARAMETRELER["sinir_agi"], random_state=tohum))]),
        transformer=StandardScaler()),
}

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# En yüksek çapraz doğrulama R²'sine sahip adayı seç, TÜM veriyle eğit, kaydet.
secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
print(f"\nSeçilen model: {secilen}  (CV R² = {sonuclar[secilen]['r2']:.4f})")
model = adaylar[secilen].fit(X, y)

if "Polinom" in secilen:
    model_ayari = {"polinom_derecesi": d, "ridge": PARAMETRELER["ridge"]}
elif "Ridge" in secilen:
    model_ayari = {"ridge": PARAMETRELER["ridge"]}
elif "Boosting" in secilen:
    model_ayari = {"gradient_boosting": PARAMETRELER["gradient_boosting"]}
else:
    model_ayari = {"sinir_agi": PARAMETRELER["sinir_agi"], "hedef_olcekleme": "StandardScaler"}

model_kaydet(
    MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={
        "on_isleme": "StandardScaler" + ("; yas_gun için log1p" if "log(yaş)" in secilen or "MLP" in secilen
                                         or "Boosting" in secilen else ""),
        "cv": "KFold(5, shuffle=True, random_state=42)",
        **model_ayari,
    },
    sinirlar=[
        "Model 400 yapay karışımla eğitildi; gerçek betonda çimento tipi, agrega kalitesi, kür koşulları (sıcaklık, nem) ve döküm işçiliği dayanımı belirgin şekilde değiştirebilir, bunlar modelde yoktur.",
        "Eğitim aralığının dışında (çimento 122–540 kg, su 126–225 kg, yaş 3–365 gün vb.) tahmin güvenilmezdir; ikinci derece polinom terimleri nedeniyle aralık dışına çıkıldıkça hata hızla büyüyebilir.",
        "Tek bir karışım için tahmin ortalama yaklaşık ±3–4 MPa sapabilir; sonuç laboratuvar küp/silindir deneyinin ya da TS EN 206 uygunluk değerlendirmesinin yerini tutmaz.",
        "Model eğitim verisindeki yaşlar (3, 7, 14, 28, 56, 90, 180, 365 gün) arasında yumuşak bir eğri varsayar; çok erken yaşlarda (3 günden önce) ya da 1 yıldan sonra dayanım gelişimini doğru vermez.",
    ],
)
