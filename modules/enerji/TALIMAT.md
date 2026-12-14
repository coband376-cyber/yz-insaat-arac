# Bina Enerji Tüketimi Tahmini — Eğitim Yönergesi

Bina, yalıtım ve sistem özelliklerine göre yıllık enerji tüketimi (kWh/m²) ve enerji sınıfı.

## 1. Ne yapacaksınız?

**Bu modül size örnek olarak hazır verilmiştir.** `python modules/enerji/train.py` komutunu çalıştırıp çıktıyı okuyun, kodu inceleyin; diğer modülleri aynı iskeletle yazacaksınız. Aşağıdaki yönerge diğer modüllerdeki yapının aynısıdır.

`modules/enerji/train.py` dosyasını yazıp çalıştırarak `modules/enerji/model/` klasöründe iki dosya üreteceksiniz: `model.joblib` (eğitilmiş model) ve `meta.json` (modelin kimliği ve başarısı). Streamlit uygulaması bu iki dosyayı okuyup formu kendisi kurar; arayüz kodu yazmanız gerekmez.

## 2. Veri

Dosya: `modules/enerji/data/enerji_egitim.csv` (160 satır). Bu modülün verisi depoyla birlikte gelir ve herkeste aynıdır.

| Sütun | Tür | Rol |
|---|---|---|
| `bina_no` | kimlik | Kullanmayın |
| `bina_tipi` | metin | Girdi |
| `iklim_bolgesi` | metin | Girdi |
| `cephe_yonu` | metin | Girdi |
| `kat_sayisi` | sayı | Girdi |
| `bina_yasi` | sayı | Girdi |
| `brut_alan_m2` | sayı | Girdi |
| `pencere_orani` | sayı (0–1) | Girdi |
| `hava_sizintisi_ACH` | sayı | Girdi — hava değişim hızı |
| `yalitim_turu` | metin | Girdi |
| `yalitim_kalinlik_cm` | sayı | Girdi |
| `isitma_sistemi` | metin | Girdi |
| `enerji_tuk_kWh_m2` | sayı | HEDEF |
| `co2_emisyon_kg_m2` | sayı | KULLANMAYIN — enerjiden türetilir |
| `ep_sinifi` | A–F | KULLANMAYIN — hedefin sınıf hâli |

## 3. Sözleşme (değiştirilemez)

- Görev: regresyon (sayı tahmini)
- Hedef: `enerji_tuk_kWh_m2` (kWh/m²)
- Girdiler, bu sırayla: `bina_tipi`, `iklim_bolgesi`, `cephe_yonu`, `kat_sayisi`, `bina_yasi`, `brut_alan_m2`, `pencere_orani`, `hava_sizintisi_ACH`, `yalitim_turu`, `yalitim_kalinlik_cm`, `isitma_sistemi`
- Model: ham girdi tablosunu kabul eden tek bir sklearn Pipeline (ön işleme Pipeline'ın içinde)
- Çapraz doğrulama: `KFold(5, shuffle=True, random_state=42)`
- Ölçütler: `r2`, `mae` ve `rmse`

## 4. Serbest parametreler

Aşağıdakileri istediğiniz gibi değiştirebilirsiniz. Yapay zekâ asistanının hazırladığı `train.py` dosyasında bu ayarlar dosyanın başındaki `PARAMETRELER` bölümünde toplanır; sayıyı orada bulup değiştirin ve dosyayı yeniden çalıştırın. Hangi ayarı seçeceğinize siz karar verirsiniz; ölçüt, aşağıdaki başarı ölçütüdür.

- **Model türü:** Lineer regresyon, Ridge, Rastgele orman, Gradient Boosting (ya da başka bir scikit-learn regresyon modeli).
- **Hedef dönüşümü:** hedefin logaritmasını alma (`TransformedTargetRegressor`) açık ya da kapalı.
- **Ridge:** `alpha`.
- **Rastgele orman:** `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`.
- **Gradient Boosting:** `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `min_samples_leaf`.

## 5. Başarı ölçütü

Test betiği, sizde olmayan gizli test verisiyle modelinizi ölçer.

| Ölçüt | Geçer | Ek puan hedefi |
|---|---|---|
| Gizli test R² | ≥ 0.8 | ≥ 0.93 |

`python tools/test_modul.py enerji` komutu eşikleri ve kontrolleri size gösterir; gizli test sonucunu yalnızca öğretim üyesi görür. Kontrollerden biri `[HATA]` verirse (örneğin farklı scikit-learn sürümü) modül geçmez, çünkü uygulamada çalışmaz.

## 6. Raporda bu modül için isteyeceğimiz bilgiler

Yalnızca **son hâl** raporlanır; denemelerinizi anlatmanız gerekmez.

1. Seçtiğiniz algoritma ve kullandığınız parametre değerleri (`meta.json` içindeki `algoritma` ve `parametreler`).
2. Çapraz doğrulama ve taban model sonuçları (`meta.json` içindeki sayılar).
3. Modeliniz hangi durumlarda yanılır? (`sinirlar` bölümüyle tutarlı olsun.)
4. Yapay zekâ asistanından aldığınız en önemli yardım ve onu düzeltmeniz gereken bir hata.

Kodun içeriğini açıklamanız gerekmez; modelin doğru ve tutarlı çalışması ve raporunuz değerlendirilir.

## 7. Yapay zekâ asistanına verebileceğiniz hazır istem

**Önce şu dosyaların içeriğini asistana verin** (dosyayı açıp metni kopyalayın ya da dosyayı sohbete ekleyin); aksi hâlde asistan işlevlerin çıktısını tahmin eder ve kod çalışmayabilir:

1. `core/yardimci.py`
2. `modules/enerji/train.py` (çalışan örnek)
3. `modules/enerji/train.py` (tamamlayacağınız şablon)
4. Bu `TALIMAT.md` dosyası

Sonra aşağıdaki metni yapıştırın ve çıktıyı `modules/enerji/train.py` içine uygulayın. Asistanın yazdığı kodu çalıştırmadan önce okuyun; yasaklı sütunları kullanıp kullanmadığına ve `# VARSAYIM` gibi işaretlerle belirttiği tahminlere bakın.

```text
Bir Python projesinde `modules/enerji/train.py` dosyasını tamamlamama yardım et.

Bağlam: Depoda `core/yardimci.py` içinde şu hazır işlevler var: `veri_yukle(modul)` (X, y, gruplar döndürür), `cv_olc(modul, model, X, y, gruplar)`, `taban_olc(modul, X, y, gruplar)` ve `model_kaydet(modul, model, X, y, cv, taban, algoritma, parametreler, sinirlar)`. Çalışan bir örnek `modules/enerji/train.py` içindedir; aynı yapıyı izle.

Görev: `enerji` modülü için regresyon (sayı tahmini). Girdi sütunları tam olarak şunlar: bina_tipi, iklim_bolgesi, cephe_yonu, kat_sayisi, bina_yasi, brut_alan_m2, pencere_orani, hava_sizintisi_ACH, yalitim_turu, yalitim_kalinlik_cm, isitma_sistemi. Hedef: `enerji_tuk_kWh_m2`.

Kurallar:
- Tüm ön işleme (metin sütunları için OneHotEncoder(handle_unknown="ignore"), sayılar için StandardScaler) bir sklearn Pipeline'ın içinde olsun; model ham X DataFrame'ini doğrudan alabilsin.
- Önce taban_olc ile taban modeli ölç, sonra en az iki farklı adayı cv_olc ile karşılaştır (biri basit, biri daha esnek).
- Hedefin logaritmasını alıp tahmini geri çeviren (TransformedTargetRegressor) bir adayı da dene.
- Değiştirilebilir tüm ayarları (model türü, hiperparametreler, hedef dönüşümü) dosyanın EN ÜSTÜNDE `PARAMETRELER` adlı tek bir sözlükte topla ve kısa yorumlarla açıkla; sayılar kodun ortasında gömülü kalmasın. Hangi ayarların serbest olduğu TALIMAT.md'de "Serbest parametreler" bölümünde yazıyor. `modules/enerji/train.py` bu düzeni gösteriyor; aynısını kullan. Seçilen modelin ayarlarını `model_kaydet`'e `parametreler` olarak ver.
- En iyi adayı çapraz doğrulama sonucuna göre seç, TÜM veriyle fit et ve model_kaydet ile kaydet. `sinirlar` listesine aracın ne zaman yanıltabileceğini anlatan en az iki tam cümle yaz.
- Yasaklı sütunlar (girdi yapma): `bina_no`, `co2_emisyon_kg_m2`, `ep_sinifi`.

Kodu satır satır açıkla ve çalıştırdığımda hangi çıktıyı görmem gerektiğini söyle.
```
