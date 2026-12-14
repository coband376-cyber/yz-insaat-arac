# -*- coding: utf-8 -*-
"""
MALİYET MODÜLÜ — İnşaat maliyet tahmini (regresyon).

Çalıştırma (depo klasöründen):   python modules/maliyet/train.py
Ürettiği dosyalar:                modules/maliyet/model/model.joblib ve meta.json
Sonra test:                       python tools/test_modul.py maliyet

Yapı modules/enerji/train.py örneğini izler: taban model ölçülür, birkaç aday
5 katlı çapraz doğrulama (KFold, shuffle, random_state=42) ile karşılaştırılır,
en yüksek R² veren aday TÜM veriyle eğitilip kaydedilir.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # depo kökünü içe aktarma yoluna ekle

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    # Log dönüşümü uygulanacak sayısal girdiler (maliyet alan ve kat sayısıyla çarpımsal büyür).
    # insaat_yili log'a alınmaz (2015-2024 dar aralık, log anlamsız).
    "log_girdiler": ["alan_m2", "kat_sayisi"],
    "ridge": {"alpha": 1.0},                       # Ridge cezası (büyük = daha düzgün model)
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    "gradient_boosting": {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 3,
                          "subsample": 0.8, "min_samples_leaf": 1},
    "rastgele_tohum": 0,                           # ağaç modelleri için tekrarlanabilirlik
}

MODUL = "maliyet"
X, y, gruplar = veri_yukle(MODUL)   # yalnız sözleşmedeki 5 girdi; proje_no ve sure_ay KULLANILMAZ

kategori = X.select_dtypes(exclude="number").columns.tolist()   # zemin_sinifi, sehir
sayi = X.select_dtypes(include="number").columns.tolist()       # alan_m2, kat_sayisi, insaat_yili
log_sayi = [c for c in PARAMETRELER["log_girdiler"] if c in sayi]
duz_sayi = [c for c in sayi if c not in log_sayi]


def on_isleme(log_x=False):
    """Metin -> one-hot, sayı -> standartlaştırma. log_x=True ise seçili sayılar önce log1p'den geçer."""
    if not log_x:
        return ColumnTransformer([
            ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
            ("sayi", StandardScaler(), sayi),
        ])
    return ColumnTransformer([
        ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
        ("sayi", StandardScaler(), duz_sayi),
        ("log_sayi", Pipeline([("log", FunctionTransformer(np.log1p)), ("olcek", StandardScaler())]), log_sayi),
    ])


def log_hedef(regresor):
    """Model log(y) öğrenir, tahmini exp ile geri çevirir (negatif maliyet üretmez)."""
    return TransformedTargetRegressor(regressor=regresor, func=np.log, inverse_func=np.exp)


tohum = PARAMETRELER["rastgele_tohum"]
adaylar = {
    "Lineer regresyon": Pipeline([("on", on_isleme()), ("model", LinearRegression())]),
    "Lineer + log hedef + log(alan, kat)": log_hedef(
        Pipeline([("on", on_isleme(log_x=True)), ("model", LinearRegression())])),
    "Ridge + log hedef + log(alan, kat)": log_hedef(
        Pipeline([("on", on_isleme(log_x=True)), ("model", Ridge(**PARAMETRELER["ridge"]))])),
    "Rastgele orman": Pipeline([("on", on_isleme()), ("model", RandomForestRegressor(
        **PARAMETRELER["rastgele_orman"], random_state=tohum, n_jobs=-1))]),
    "Gradient Boosting + log hedef": log_hedef(Pipeline([("on", on_isleme()), ("model", GradientBoostingRegressor(
        **PARAMETRELER["gradient_boosting"], random_state=tohum))])),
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

if "Ridge" in secilen:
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
        "on_isleme": "OneHotEncoder(handle_unknown='ignore') + StandardScaler"
                     + (f"; log1p: {log_sayi}" if "log(" in secilen else ""),
        "hedef_donusumu": "log (TransformedTargetRegressor, exp ile geri)" if "log hedef" in secilen else "yok",
        "cv": "KFold(5, shuffle=True, random_state=42)",
        **model_ayari,
    },
    sinirlar=[
        "Model yalnızca 400 yapay projeyle eğitildi; gerçek projelerde birim fiyat, enflasyon ve piyasa koşulları farklı olduğundan hata büyük olabilir.",
        "Eğitim aralığının dışında (alan 304–3479 m², 2–15 kat, 2015–2024 yılları) tahmin güvenilmezdir; özellikle 2024 sonrası yıllar için model fiyat artışını ancak doğrusal-log eğilimle uzatır.",
        "Yalnızca eğitim verisindeki 8 şehir ve A–D zemin sınıfları tanınır; başka bir şehir seçilirse şehir etkisi hesaba katılmaz.",
        "Proje süresi, kalite sınıfı, kullanım amacı ve tasarım ayrıntıları gibi maliyeti etkileyen başka etkenler modelde yoktur.",
    ],
)
