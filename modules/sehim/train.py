# -*- coding: utf-8 -*-
"""
SEHİM MODÜLÜ — Kiriş orta nokta sehimi tahmini (regresyon, mm).

Çalıştırma (depo klasöründen):   python modules/sehim/train.py
Ürettiği dosyalar:                modules/sehim/model/model.joblib ve meta.json
Sonra test:                       python tools/test_modul.py sehim

Mühendislik fikri: basit kirişte sehim  δ = 5wL⁴/(384EI) + PL³/(48EI),  I = b·h³/12.
Yani sehim girdilerin ÇARPIMI ve KUVVETLERİYLE büyür. Hem hedefin hem de pozitif
sayısal girdilerin logaritması alınınca bu ilişki toplamsal (doğrusala yakın) olur;
ikinci derece terimler de yayılı ve noktasal yükün birlikte etkisini yakalar.
Malzeme (E modülü) ve kesit tipi one-hot ile log uzayında sabit bir kayma olarak girer.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # depo kökünü içe aktarma yoluna ekle

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "polinom_derecesi": 2,                         # log uzayında polinom terimleri (1 = yalnız doğrusal)
    "ridge": {"alpha": 1.0},                       # polinom modelinde Ridge cezası
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    "gradient_boosting": {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 3,
                          "subsample": 0.8, "min_samples_leaf": 1},
    "rastgele_tohum": 0,                           # ağaç modelleri için tekrarlanabilirlik
}

MODUL = "sehim"
X, y, gruplar = veri_yukle(MODUL)   # kiris_no, atalet_momenti_m4, izin_verilen_sehim_mm, sinir_asimi KULLANILMAZ

kategori = X.select_dtypes(exclude="number").columns.tolist()   # malzeme, kesit_tipi
sayi = X.select_dtypes(include="number").columns.tolist()       # açıklık, yükler, kesit boyutları


def on_isleme(log_x=False):
    """Metin -> one-hot; sayı -> (isteğe bağlı log1p) + standartlaştırma.
    log1p kullanılır çünkü noktasal_yuk_kN 0 olabilir (log(0) tanımsız)."""
    sayi_adimi = (Pipeline([("log", FunctionTransformer(np.log1p)), ("olcek", StandardScaler())])
                  if log_x else StandardScaler())
    return ColumnTransformer([
        ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
        ("sayi", sayi_adimi, sayi),
    ])


def log_hedef(regresor):
    """Model log(y) öğrenir, tahmini exp ile geri çevirir (negatif sehim üretmez)."""
    return TransformedTargetRegressor(regressor=regresor, func=np.log, inverse_func=np.exp)


tohum = PARAMETRELER["rastgele_tohum"]
d = PARAMETRELER["polinom_derecesi"]
adaylar = {
    "Lineer regresyon": Pipeline([("on", on_isleme()), ("model", LinearRegression())]),
    "Lineer + log hedef + log girdiler": log_hedef(
        Pipeline([("on", on_isleme(log_x=True)), ("model", LinearRegression())])),
    f"Polinom({d}) Ridge + log hedef + log girdiler": log_hedef(Pipeline([
        ("on", on_isleme(log_x=True)),
        ("polinom", PolynomialFeatures(degree=d, include_bias=False)),
        ("model", Ridge(**PARAMETRELER["ridge"]))])),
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

if "Polinom" in secilen:
    model_ayari = {"polinom_derecesi": d, "ridge": PARAMETRELER["ridge"]}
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
                     + ("; sayısal girdilere log1p" if "log girdiler" in secilen else ""),
        "hedef_donusumu": "log (TransformedTargetRegressor, exp ile geri)" if "log hedef" in secilen else "yok",
        "cv": "KFold(5, shuffle=True, random_state=42)",
        **model_ayari,
    },
    sinirlar=[
        "Model yalnızca basit mesnetli kirişe benzer 400 yapay örnekle eğitildi; konsol, sürekli kiriş veya farklı mesnet koşullarında sonuç yanıltıcıdır.",
        "Eğitim aralığının dışında (açıklık 2.2–12 m, yayılı yük 5–80 kN/m, noktasal yük 0–150 kN, kesit 0.10–0.40 × 0.20–0.80 m) tahmin güvenilmezdir; sehim açıklığın 3–4. kuvvetiyle büyüdüğü için dışarıya taşmada hata hızla artar.",
        "Malzemenin elastisite modülü yalnızca Çelik/Beton/Ahşap sınıfı olarak bilinir; betonun çatlaması, sünme ve rötre gibi zamana bağlı etkiler modelde yoktur.",
        "Çok küçük sehimlerde (birkaç mm altı) bağıl hata büyüktür; sonuç L/300 gibi bir sınır kontrolü için kesin hesap yerine ön tahmin olarak kullanılmalıdır.",
    ],
)
