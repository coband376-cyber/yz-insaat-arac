# -*- coding: utf-8 -*-
"""
Her modül sayfasının ortak arayüzü. Form, meta.json içindeki girdi tanımlarından kurulur;
yani yeni bir modül eklemek için arayüz kodu yazmak gerekmez.
"""
import json

import joblib
import pandas as pd
import sklearn
import streamlit as st

from core.moduller import MODULLER, meta_yolu, model_yolu


@st.cache_resource(show_spinner=False)
def _yukle(ad, damga):
    # damga (dosya değişim zamanı) cache'i dosya değişince yeniler
    model = joblib.load(model_yolu(ad))
    with open(meta_yolu(ad), encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def model_hazir_mi(ad):
    return model_yolu(ad).exists() and meta_yolu(ad).exists()


def meta_oku(ad):
    with open(meta_yolu(ad), encoding="utf-8") as f:
        return json.load(f)


def _bicim(deger, g):
    return f"{deger / g['carpan']:,.{g['ondalik']}f}".replace(",", " ") + f" {g['birim']}"


def _form(meta, ad):
    degerler, disinda = {}, []
    sutunlar = st.columns(2)
    for i, g in enumerate(meta["girdiler"]):
        with sutunlar[i % 2]:
            if g["tip"] == "kategori":
                varsayilan = g.get("varsayilan", g["secenekler"][0])
                degerler[g["ad"]] = st.selectbox(g["ad"], g["secenekler"], index=g["secenekler"].index(varsayilan),
                                                 key=f"{ad}_{g['ad']}")
            elif g["tamsayi"]:
                v = st.number_input(g["ad"], value=int(g["medyan"]), step=1, key=f"{ad}_{g['ad']}",
                                    help=f"Eğitim aralığı: {int(g['min'])} – {int(g['max'])}")
                degerler[g["ad"]] = int(v)
            else:
                adim = max((g["max"] - g["min"]) / 100, 1e-6)
                v = st.number_input(g["ad"], value=float(g["medyan"]), step=float(f"{adim:.2g}"), format="%g",
                                    key=f"{ad}_{g['ad']}",
                                    help=f"Eğitim aralığı: {g['min']:g} – {g['max']:g}")
                degerler[g["ad"]] = float(v)
            if g["tip"] == "sayi" and not (g["min"] <= degerler[g["ad"]] <= g["max"]):
                disinda.append(g)
    return degerler, disinda


def modul_sayfasi(ad):
    m = MODULLER[ad]
    st.set_page_config(page_title=m["baslik"], layout="centered")
    st.title(m["baslik"])
    st.caption(m["ozet"])

    if not model_hazir_mi(ad):
        st.info("Bu modül henüz eklenmedi. Eğitim yönergesi: `modules/%s/TALIMAT.md`" % ad)
        return

    model, meta = _yukle(ad, model_yolu(ad).stat().st_mtime)
    if meta.get("sklearn_versiyonu") != sklearn.__version__:
        st.warning(f"Model scikit-learn {meta.get('sklearn_versiyonu')} ile eğitilmiş, bu ortamda "
                   f"{sklearn.__version__} kurulu. Sonuçlar güvenilir olmayabilir; requirements.txt sürümüyle yeniden eğitin.")

    st.subheader("Girdiler")
    degerler, disinda = _form(meta, ad)

    if st.button("Tahmin et", type="primary", key=f"{ad}_btn"):
        satir = pd.DataFrame([degerler], columns=[g["ad"] for g in meta["girdiler"]])
        try:
            tahmin = model.predict(satir)[0]
        except Exception as e:  # kullanıcıya ham hata yerine anlaşılır mesaj
            st.error(f"Tahmin üretilemedi: {e}")
            return

        if meta["gorev"] == "regresyon":
            uyari = ""
            if m.get("negatif_olamaz") and tahmin < 0:
                tahmin, uyari = 0.0, "Model negatif değer üretti; fiziksel olarak anlamsız olduğu için 0 gösteriliyor."
            st.metric("Tahmin", _bicim(tahmin, m["gosterim"]))
            es = m.get("sinif_esikleri")
            if es:
                sinif = es["etiketler"][sum(tahmin >= s for s in es["sinirlar"])]
                st.metric("Enerji sınıfı", sinif)
            if uyari:
                st.warning(uyari)
        else:
            etiket = meta["siniflar"][str(int(tahmin))]
            st.metric("Tahmin", etiket)
            if hasattr(model, "predict_proba"):
                olas = model.predict_proba(satir)[0]
                siniflar = [meta["siniflar"][str(int(c))] for c in model.classes_]
                st.bar_chart(pd.DataFrame({"Olasılık": olas}, index=siniflar))

        if disinda:
            st.warning("Şu girdiler modelin eğitim aralığının dışında; tahmin güvenilir değil: "
                       + ", ".join(g["ad"] for g in disinda))

    with st.expander("Model başarısı"):
        olc = meta["cv"]
        taban = meta["taban"]
        tablo = pd.DataFrame({"Model (çapraz doğrulama)": olc, "Taban (öğrenmeyen)": taban}).round(3)
        st.dataframe(tablo)
        st.caption(f"Algoritma: {meta['algoritma']} · Eğitim satırı: {meta['n_egitim']} · "
                   f"scikit-learn {meta['sklearn_versiyonu']} · {meta['tarih']}")
    with st.expander("Bu aracın sınırları"):
        for s in meta["sinirlar"]:
            st.markdown(f"- {s}")
