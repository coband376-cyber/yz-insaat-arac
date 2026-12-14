# -*- coding: utf-8 -*-
"""Ana sayfa: modüllerin durumunu gösterir. Modül sayfaları 'pages' klasöründedir."""
import pandas as pd
import streamlit as st

from core.arac import meta_oku, model_hazir_mi
from core.moduller import MODULLER

st.set_page_config(page_title="İnşaat Yapay Zekâ Aracı", layout="centered")
st.title("İnşaat Mühendisliğinde Yapay Zekâ Aracı")
st.caption("Dönem projesi: yedi tahmin modülü tek çatı altında. Soldaki menüden bir modül seçin.")

satirlar, hazir = [], 0
for ad, m in sorted(MODULLER.items(), key=lambda kv: kv[1]["sira"]):
    if model_hazir_mi(ad):
        hazir += 1
        meta = meta_oku(ad)
        sonuc = meta["cv"].get(m["olcut"])
        durum, basari = "Hazır", f"{m['olcut']} = {sonuc:.3f}" if sonuc is not None else ""
    else:
        durum, basari = "Henüz eklenmedi", ""
    satirlar.append({"Modül": m["baslik"], "Durum": durum, "Çapraz doğrulama": basari})

st.metric("Hazır modül", f"{hazir} / {len(MODULLER)}")
st.dataframe(pd.DataFrame(satirlar), hide_index=True, use_container_width=True)
st.info("Bu araç eğitim amaçlıdır. Tahminler yapay (simüle) verilerle eğitilmiş modellerden gelir; "
        "gerçek bir mühendislik kararında kullanılamaz.")
