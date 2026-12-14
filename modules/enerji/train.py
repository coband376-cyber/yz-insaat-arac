# -*- coding: utf-8 -*-
"""
ENERJİ MODÜLÜ — ÖRNEK ÇÖZÜM (bu modül hazır verilmiştir; diğer modüller sizin işiniz).

Çalıştırma (depo klasöründen):   python modules/enerji/train.py
Üretir:  modules/enerji/model/model.joblib  ve  modules/enerji/model/meta.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # depo kökünü içe aktarma yoluna ekle

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "rastgele_orman": {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    "lineer_log_hedef": True,      # "Lineer + log hedef" adayı denensin mi?
}

MODUL = "enerji"
X, y, gruplar = veri_yukle(MODUL)

# 1) Ön işleme: metin sütunlarını one-hot'a, sayı sütunlarını standartlaştırmaya çevir.
#    Bu adım Pipeline'ın İÇİNDE olduğu için uygulama ham veriyi doğrudan verebilir.
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

# 2) Adaylar: taban, lineer, rastgele orman ve "lineer + log hedef".
#    TransformedTargetRegressor: model log(y) öğrenir, tahmini exp ile geri çevirir
#    (etkiler yüzde olarak çarpılır, negatif tahmin üretmez).
adaylar = {
    "Lineer": Pipeline([("on", on_isleme), ("model", LinearRegression())]),
    "Rastgele orman": Pipeline([("on", on_isleme), ("model", RandomForestRegressor(**PARAMETRELER["rastgele_orman"], random_state=0))]),
}
if PARAMETRELER["lineer_log_hedef"]:
    adaylar["Lineer + log hedef"] = TransformedTargetRegressor(
        regressor=Pipeline([("on", on_isleme), ("model", LinearRegression())]),
        func=np.log, inverse_func=np.exp)

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# 3) En iyi çapraz doğrulama R²'sine sahip adayı seç, TÜM veriyle eğit, kaydet.
secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
print(f"\nSeçilen model: {secilen}")
model = adaylar[secilen].fit(X, y)

model_kaydet(
    MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={"on_isleme": "OneHotEncoder + StandardScaler", "hedef_donusumu": "log" if "log" in secilen else "yok",
                  "cv": "KFold(5, shuffle, random_state=42)", **PARAMETRELER},
    sinirlar=[
        "Eğitim verisi yalnızca 160 yapay bina içerir; gerçek binalarda hata büyük olabilir.",
        "Eğitim aralığının dışındaki değerlerde (örn. çok kalın yalıtım, çok yüksek kat sayısı) tahmin güvenilmezdir.",
        "Yalnızca tabloda yer alan özellikleri görür; kullanıcı davranışı ve bakım durumu gibi etkiler modelde yoktur.",
    ],
)
