# -*- coding: utf-8 -*-
"""
Eğitim betiklerinin kullandığı ortak yardımcılar.

Öğrencinin işi: bir sklearn Pipeline kurmak. Aşağıdaki işlevler geri kalanı yapar:
  veri_yukle   -> modülün X, y (ve varsa gruplar) verisini hazır verir
  cv_olc       -> çapraz doğrulama sonucunu (tüm öğrencilerde aynı yöntemle) hesaplar
  taban_olc    -> "hiç öğrenmeyen" taban modelin sonucunu hesaplar
  model_kaydet -> model.joblib ve meta.json dosyalarını doğru biçimde yazar
"""
import json
import platform
import sys
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (accuracy_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from core.moduller import MODULLER, meta_yolu, model_yolu, veri_yolu

CV_SEED = 42
CV_KATLAR = 5


def veri_ozeti(yol):
    """Veri dosyasının içeriğinin SHA-256 özeti (satır sonu farklarından etkilenmez)."""
    import hashlib
    df = pd.read_csv(yol)
    return hashlib.sha256(df.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()


def kimlik_oku():
    """Kök klasördeki ogrenci_kimligi.json (VeriPaketi ile gelir). Yoksa None."""
    from core.moduller import KOK
    yol = KOK / "ogrenci_kimligi.json"
    return json.load(open(yol, encoding="utf-8")) if yol.exists() else None


def veri_yukle(modul):
    """X (yalnız sözleşmedeki girdi sütunları), y ve gruplar (yoksa None) döndürür."""
    m = MODULLER[modul]
    yol = veri_yolu(modul)
    if yol is None or not yol.exists():
        raise FileNotFoundError(f"'{modul}' modülünün veri dosyası bulunamadı ({yol}). "
                                "VeriPaketi klasörünün içindekileri depoya kopyaladınız mı? (README, adım 2)")
    df = pd.read_csv(yol)
    X = df[m["girdiler"]].copy()
    y = df[m["hedef"]].copy()
    gruplar = df[m["grup"]].copy() if m.get("grup") else None
    return X, y, gruplar


def _cv(modul, y, gruplar):
    m = MODULLER[modul]
    if gruplar is not None:
        return GroupKFold(n_splits=CV_KATLAR)
    if m["gorev"] == "siniflandirma":
        return StratifiedKFold(n_splits=CV_KATLAR, shuffle=True, random_state=CV_SEED)
    return KFold(n_splits=CV_KATLAR, shuffle=True, random_state=CV_SEED)


def _metrikler(modul, y_gercek, y_tahmin):
    m = MODULLER[modul]
    if m["gorev"] == "regresyon":
        return {
            "mae": float(mean_absolute_error(y_gercek, y_tahmin)),
            "rmse": float(np.sqrt(mean_squared_error(y_gercek, y_tahmin))),
            "r2": float(r2_score(y_gercek, y_tahmin)),
        }
    sonuc = {"accuracy": float(accuracy_score(y_gercek, y_tahmin))}
    if modul == "hasar":
        sonuc["bir_sinif_dogrulugu"] = float(np.mean(np.abs(np.asarray(y_tahmin) - np.asarray(y_gercek)) <= 1))
    if m.get("pozitif_sinif") is not None:
        p = m["pozitif_sinif"]
        sonuc["recall_pozitif"] = float(recall_score(y_gercek, y_tahmin, pos_label=p, zero_division=0))
        sonuc["precision_pozitif"] = float(precision_score(y_gercek, y_tahmin, pos_label=p, zero_division=0))
    return sonuc


def cv_olc(modul, model, X, y, gruplar=None):
    """5 katlı çapraz doğrulama (grup varsa GroupKFold). Sonucu sözlük olarak verir ve yazdırır."""
    tahmin = cross_val_predict(model, X, y, cv=_cv(modul, y, gruplar), groups=gruplar)
    sonuc = _metrikler(modul, y, tahmin)
    print("Çapraz doğrulama:", {k: round(v, 4) for k, v in sonuc.items()})
    return sonuc


def taban_olc(modul, X, y, gruplar=None):
    """Hiçbir şey öğrenmeyen taban model (ortalama / en sık sınıf)."""
    gorev = MODULLER[modul]["gorev"]
    taban = DummyRegressor(strategy="mean") if gorev == "regresyon" else DummyClassifier(strategy="most_frequent")
    tahmin = cross_val_predict(Pipeline([("t", taban)]), X, y, cv=_cv(modul, y, gruplar), groups=gruplar)
    sonuc = _metrikler(modul, y, tahmin)
    print("Taban model:     ", {k: round(v, 4) for k, v in sonuc.items()})
    return sonuc


def _json_guvenli(o):
    if isinstance(o, dict):
        return {str(k): _json_guvenli(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_guvenli(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return str(o)


def model_kaydet(modul, model, X, y, cv, taban, algoritma, parametreler, sinirlar):
    """
    Eğitilmiş modeli ve meta bilgisini kaydeder.

    model       : TÜM eğitim verisiyle .fit() edilmiş sklearn Pipeline. Ham X sütunlarını
                  (kategoriler metin olarak) doğrudan alabilmeli; ön işleme Pipeline'ın İÇİNDE olmalı.
    cv, taban   : cv_olc ve taban_olc'un döndürdüğü sözlükler.
    algoritma   : kullandığınız yöntemin kısa adı, örn. "Lineer regresyon + log hedef".
    parametreler: önemli ayarlar sözlüğü, örn. {"n_estimators": 200}.
    sinirlar    : "Bu araç ne zaman yanıltır?" sorusunun cevabı; en az 2 cümle (liste).
    """
    m = MODULLER[modul]
    if list(X.columns) != list(m["girdiler"]):
        raise ValueError(f"X sütunları sözleşmedeki girdilerle aynı olmalı: {m['girdiler']}")
    if not parametreler or not isinstance(parametreler, dict):
        raise ValueError("'parametreler' dolu bir sözlük olmalı (kullandığınız önemli ayarlar).")
    if not sinirlar or not all(isinstance(s, str) and len(s.strip()) > 15 for s in sinirlar):
        raise ValueError("'sinirlar' en az bir tam cümle içermeli (araç ne zaman yanıltır?).")

    ornek = model.predict(X.head(5))
    if len(ornek) != 5 or pd.isna(pd.Series(ornek)).any():
        raise ValueError("Model, ham X ile 5 satırlık örnekte düzgün tahmin üretemedi.")

    girdiler = []
    for ad in m["girdiler"]:
        s = X[ad]
        if pd.api.types.is_numeric_dtype(s):
            tamsayi = bool(pd.api.types.is_integer_dtype(s) or np.all(np.mod(s.dropna(), 1) == 0))
            girdiler.append({"ad": ad, "tip": "sayi", "tamsayi": tamsayi,
                             "min": float(s.min()), "max": float(s.max()), "medyan": float(s.median())})
        else:
            girdiler.append({"ad": ad, "tip": "kategori", "secenekler": sorted(map(str, s.dropna().unique())),
                             "varsayilan": str(s.mode().iloc[0])})

    meta = {
        "modul": modul, "baslik": m["baslik"], "gorev": m["gorev"], "hedef": m["hedef"], "birim": m["birim"],
        "olcut": m["olcut"], "girdiler": girdiler,
        "siniflar": {str(k): v for k, v in m.get("siniflar", {}).items()} or None,
        "cv": _json_guvenli(cv), "taban": _json_guvenli(taban),
        "algoritma": algoritma, "parametreler": _json_guvenli(parametreler),
        "n_egitim": int(len(X)), "sinirlar": list(sinirlar),
        "veri_ozeti": veri_ozeti(veri_yolu(modul)), "paket_no": (kimlik_oku() or {}).get("paket_no"),
        "sklearn_versiyonu": sklearn.__version__, "pandas_versiyonu": pd.__version__,
        "python_versiyonu": platform.python_version(), "tarih": date.today().isoformat(),
    }

    model_yolu(modul).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_yolu(modul), compress=3)
    yeniden = joblib.load(model_yolu(modul))
    if not np.allclose(np.asarray(yeniden.predict(X.head(5)), dtype=float), np.asarray(ornek, dtype=float)):
        raise RuntimeError("Kaydedilen model yeniden yüklenince farklı sonuç verdi.")
    with open(meta_yolu(modul), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    boyut = model_yolu(modul).stat().st_size / 1024
    print(f"\nKaydedildi: {model_yolu(modul).relative_to(model_yolu(modul).parents[3])} ({boyut:.0f} KB) ve meta.json")
    print(f"Sonraki adım: python tools/test_modul.py {modul}")
    return meta
