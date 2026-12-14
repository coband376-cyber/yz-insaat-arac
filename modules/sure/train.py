# -*- coding: utf-8 -*-
"""
SÜRE MODÜLÜ — Yapım süresi tahmini (regresyon, ay).

Çalıştırma (depo klasöründen):   python modules/sure/train.py
Ürettiği dosyalar:                modules/sure/model/model.joblib ve meta.json
Sonra test:                       python tools/test_modul.py sure

Yapı modules/enerji/train.py örneğini izler: taban model ölçülür, lineer ve ağaç
tabanlı adaylar 5 katlı çapraz doğrulama (KFold, shuffle, random_state=42) ile
karşılaştırılır, en yüksek R² veren aday TÜM veriyle eğitilip kaydedilir.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # depo kökünü içe aktarma yoluna ekle

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "ridge": {"alpha": 1.0},                       # Ridge cezası (büyük = daha düzgün model)
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 3, "max_features": 1.0},
    "gradient_boosting": {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 2,
                          "subsample": 0.8, "min_samples_leaf": 3},
    "log_hedef_dene": True,                        # "Lineer + log hedef" adayı denensin mi?
    "rastgele_tohum": 0,                           # ağaç modelleri için tekrarlanabilirlik
}

MODUL = "sure"
X, y, gruplar = veri_yukle(MODUL)   # yalnız sözleşmedeki 5 girdi; proje_no ve toplam_maliyet_TL KULLANILMAZ

kategori = X.select_dtypes(exclude="number").columns.tolist()   # zemin_sinifi, sehir
sayi = X.select_dtypes(include="number").columns.tolist()       # alan_m2, kat_sayisi, insaat_yili


def on_isleme():
    """Metin sütunları -> one-hot, sayılar -> standartlaştırma (Pipeline'ın içinde)."""
    return ColumnTransformer([
        ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
        ("sayi", StandardScaler(), sayi),
    ])


tohum = PARAMETRELER["rastgele_tohum"]
adaylar = {
    "Lineer regresyon": Pipeline([("on", on_isleme()), ("model", LinearRegression())]),
    "Ridge": Pipeline([("on", on_isleme()), ("model", Ridge(**PARAMETRELER["ridge"]))]),
    "Rastgele orman": Pipeline([("on", on_isleme()), ("model", RandomForestRegressor(
        **PARAMETRELER["rastgele_orman"], random_state=tohum, n_jobs=-1))]),
    "Gradient Boosting": Pipeline([("on", on_isleme()), ("model", GradientBoostingRegressor(
        **PARAMETRELER["gradient_boosting"], random_state=tohum))]),
}
if PARAMETRELER["log_hedef_dene"]:
    adaylar["Lineer + log hedef"] = TransformedTargetRegressor(
        regressor=Pipeline([("on", on_isleme()), ("model", LinearRegression())]),
        func=np.log, inverse_func=np.exp)

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# En yüksek çapraz doğrulama R²'sine sahip adayı seç (eşitlikte sözlükteki ilk, yani daha basit olan kalır).
secilen = max(sonuclar, key=lambda a: round(sonuclar[a]["r2"], 3))
print(f"\nSeçilen model: {secilen}  (CV R² = {sonuclar[secilen]['r2']:.4f})")
model = adaylar[secilen].fit(X, y)

if secilen == "Ridge":
    model_ayari = {"ridge": PARAMETRELER["ridge"]}
elif "orman" in secilen:
    model_ayari = {"rastgele_orman": PARAMETRELER["rastgele_orman"]}
elif "Boosting" in secilen:
    model_ayari = {"gradient_boosting": PARAMETRELER["gradient_boosting"]}
else:
    model_ayari = {"model": "LinearRegression (varsayılan ayarlar)"}

model_kaydet(
    MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={
        "on_isleme": "OneHotEncoder(handle_unknown='ignore') + StandardScaler",
        "hedef_donusumu": "log (TransformedTargetRegressor)" if "log" in secilen else "yok",
        "cv": "KFold(5, shuffle=True, random_state=42)",
        **model_ayari,
    },
    sinirlar=[
        "Model 400 yapay projeyle eğitildi; gerçek şantiyelerde hava koşulları, finansman, malzeme tedariki ve iş gücü gecikmeleri süreyi büyük ölçüde değiştirebilir.",
        "Süredeki değişimin yaklaşık %15'i girdilerle açıklanamıyor; tek bir proje için tahmin ortalama ±2 ay civarında sapabilir.",
        "Eğitim aralığının dışında (alan 304–3455 m², 2–15 kat, 2015–2024 yılları) ve verideki 8 şehir dışında tahmin güvenilmezdir.",
        "Lineer yapı nedeniyle alan ve kat sayısının etkisi sabit eğimle varsayılır; çok büyük veya çok küçük projelerde gerçek ilişki doğrusal olmayabilir.",
    ],
)
