# -*- coding: utf-8 -*-
"""
HASAR MODÜLÜ — Bina hasar seviyesi tahmini (sınıflandırma, 0 Hasarsız … 4 Yıkık).

Çalıştırma (depo klasöründen):   python modules/hasar/train.py
Ürettiği dosyalar:                modules/hasar/model/model.joblib ve meta.json
Sonra test:                       python tools/test_modul.py hasar

Yapı modules/enerji/train.py örneğini izler: taban model (en sık sınıf) ölçülür,
lojistik regresyon ve ağaç tabanlı adaylar 5 katlı tabakalı çapraz doğrulama
(StratifiedKFold, shuffle, random_state=42) ile karşılaştırılır, en yüksek doğruluğa
sahip aday TÜM veriyle eğitilip kaydedilir.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # depo kökünü içe aktarma yoluna ekle

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "lojistik": {"C": 1.0, "class_weight": None, "max_iter": 5000},
    "lojistik_polinom_derecesi": 2,                # etkileşimli lojistik regresyon adayı (ör. pga × çatlak)
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1,
                       "max_features": "sqrt", "class_weight": None},
    "gradient_boosting": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8},
    "rastgele_tohum": 0,                           # ağaç modelleri için tekrarlanabilirlik
}

MODUL = "hasar"
X, y, gruplar = veri_yukle(MODUL)   # bina_no ve hasar_etiketi KULLANILMAZ

kategori = X.select_dtypes(exclude="number").columns.tolist()   # yapi_turu, deprem_bolgesi
sayi = X.select_dtypes(include="number").columns.tolist()       # kat, yıl, pga, çatlak, deformasyon, döşeme/kolon hasarı


def on_isleme():
    """Metin sütunları -> one-hot, sayılar -> standartlaştırma (Pipeline'ın içinde)."""
    return ColumnTransformer([
        ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
        ("sayi", StandardScaler(), sayi),
    ])


tohum = PARAMETRELER["rastgele_tohum"]
d = PARAMETRELER["lojistik_polinom_derecesi"]
adaylar = {
    "Lojistik regresyon": Pipeline([("on", on_isleme()), ("model", LogisticRegression(**PARAMETRELER["lojistik"]))]),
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

# En yüksek çapraz doğrulama doğruluğuna sahip adayı seç, TÜM veriyle eğit, kaydet.
secilen = max(sonuclar, key=lambda a: sonuclar[a]["accuracy"])
print(f"\nSeçilen model: {secilen}  (CV doğruluk = {sonuclar[secilen]['accuracy']:.4f})")
model = adaylar[secilen].fit(X, y)

if "polinom" in secilen:
    model_ayari = {"lojistik": PARAMETRELER["lojistik"], "polinom_derecesi": d}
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
        "on_isleme": "OneHotEncoder(handle_unknown='ignore') + StandardScaler",
        "cv": "StratifiedKFold(5, shuffle=True, random_state=42)",
        **model_ayari,
    },
    sinirlar=[
        "Model 400 yapay binayla eğitildi ve 'Yıkık' sınıfında yalnızca 23 örnek var; en ağır hasar seviyeleri daha az örnekle öğrenildiği için bu sınıflarda yanılma olasılığı daha yüksektir.",
        "Hatalar çoğunlukla komşu sınıflar arasındadır (ör. Orta yerine Ağır); sonuç kesin bir hasar tespiti değil, yerinde mühendis incelemesi için ön sınıflandırmadır.",
        "Çatlak yoğunluğu ve deformasyon ölçümü hatalıysa (kötü fotoğraf, yanlış ölçek) tahmin de yanlış olur; model bu ölçümlerin doğru olduğunu varsayar.",
        "Eğitim aralığının dışında (1970–2022 yapım yılı, 1–11 kat, PGA 0.05–0.80 g) ve verideki yapı türleri dışında tahmin güvenilmezdir.",
    ],
)
