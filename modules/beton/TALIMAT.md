# Beton Dayanımı Tahmini — Eğitim Yönergesi

Karışım bileşenlerine ve numune yaşına göre betonun basınç dayanımı (MPa).

## 1. Ne yapacaksınız?



`modules/beton/train.py` dosyasını yazıp çalıştırarak `modules/beton/model/` klasöründe iki dosya üreteceksiniz: `model.joblib` (eğitilmiş model) ve `meta.json` (modelin kimliği ve başarısı). Streamlit uygulaması bu iki dosyayı okuyup formu kendisi kurar; arayüz kodu yazmanız gerekmez.

Örnek olarak `modules/enerji/train.py` dosyasına bakın; `modules/beton/train.py` içindeki üç TODO'yu doldurmanız yeterlidir.

## 2. Veri

Dosya: `modules/beton/data/beton_egitim.csv` (400 satır). Bu dosya **VeriPaketi_<öğrenci numaranız>** ile size verilir ve SİZE ÖZELDİR; her öğrencinin verisi farklıdır. Paketi depoya kopyalamadıysanız README adım 2'ye bakın. Test verisi sizde yoktur; modeliniz, sizde olmayan ve hocaya ait gizli bir test verisiyle ölçülür. Başka birinin veri dosyasını ya da model dosyasını kullanırsanız test betiği bunu `[HATA]` olarak gösterir; dosyaların içeriğini değiştirmeyin.

| Sütun | Tür | Rol |
|---|---|---|
| `numune_no` | kimlik | Kullanmayın |
| `cimento_kg` | sayı | Girdi — 1 m³ betondaki çimento (kg) |
| `curuf_kg` | sayı | Girdi — yüksek fırın cürufu (kg, 0 olabilir) |
| `kul_kg` | sayı | Girdi — uçucu kül (kg, 0 olabilir) |
| `su_kg` | sayı | Girdi — su (kg) |
| `superakiskan_kg` | sayı | Girdi — süperakışkanlaştırıcı (kg, 0 olabilir) |
| `iri_agrega_kg` | sayı | Girdi — iri agrega (kg) |
| `ince_agrega_kg` | sayı | Girdi — ince agrega, kum (kg) |
| `yas_gun` | sayı | Girdi — numune yaşı (gün) |
| `su_bag_orani` | sayı | Kullanmayın — su ve bağlayıcıdan türetilir, uygulama formunda yok |
| `dayanim_MPa` | sayı | HEDEF — basınç dayanımı (MPa) |

## 3. Sözleşme (değiştirilemez)

- Görev: regresyon (sayı tahmini)
- Hedef: `dayanim_MPa` (MPa)
- Girdiler, bu sırayla: `cimento_kg`, `curuf_kg`, `kul_kg`, `su_kg`, `superakiskan_kg`, `iri_agrega_kg`, `ince_agrega_kg`, `yas_gun`
- Model: ham girdi tablosunu kabul eden tek bir sklearn Pipeline (ön işleme Pipeline'ın içinde)
- Çapraz doğrulama: `KFold(5, shuffle=True, random_state=42)`
- Ölçütler: `r2`, `mae` ve `rmse`

## 4. Serbest parametreler

Aşağıdakileri istediğiniz gibi değiştirebilirsiniz. Yapay zekâ asistanının hazırladığı `train.py` dosyasında bu ayarlar dosyanın başındaki `PARAMETRELER` bölümünde toplanır; sayıyı orada bulup değiştirin ve dosyayı yeniden çalıştırın. Hangi ayarı seçeceğinize siz karar verirsiniz; ölçüt, aşağıdaki başarı ölçütüdür.

- **Model türü:** Lineer regresyon, Ridge, Rastgele orman, Gradient Boosting, yapay sinir ağı (`MLPRegressor`) ya da başka bir scikit-learn regresyon modeli.
- **Ridge:** `alpha`.
- **Rastgele orman:** `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`.
- **Gradient Boosting:** `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `min_samples_leaf`.
- **Yapay sinir ağı (`MLPRegressor`):** `hidden_layer_sizes` (örn. `(16,)` ya da `(32, 16)`), `alpha`, `learning_rate_init`, `max_iter`, `early_stopping`, `random_state`.
- **Hedef ölçeklendirme:** hedefi standartlaştırma (`TransformedTargetRegressor` ile `StandardScaler`). Sinir ağı kullanırsanız bunu mutlaka açık tutun: dayanım onlarca MPa mertebesinde olduğu için ölçeklenmemiş hedefle ağ öğrenemeyebilir. Sinir ağında hedefin logaritmasını almak işe yaramaz.

## 5. Başarı ölçütü

Test betiği, sizde olmayan gizli test verisiyle modelinizi ölçer.

| Ölçüt | Geçer | Ek puan hedefi |
|---|---|---|
| Gizli test R² | ≥ 0.80 | ≥ 0.92 |

`python tools/test_modul.py beton` komutu eşikleri ve kontrolleri size gösterir; gizli test sonucunu yalnızca öğretim üyesi görür. Kontrollerden biri `[HATA]` verirse (örneğin farklı scikit-learn sürümü) modül geçmez, çünkü uygulamada çalışmaz.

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
3. `modules/beton/train.py` (tamamlayacağınız şablon)
4. Bu `TALIMAT.md` dosyası

Sonra aşağıdaki metni yapıştırın ve çıktıyı `modules/beton/train.py` içine uygulayın. Asistanın yazdığı kodu çalıştırmadan önce okuyun; yasaklı sütunları kullanıp kullanmadığına ve `# VARSAYIM` gibi işaretlerle belirttiği tahminlere bakın.

```text
Bir Python projesinde `modules/beton/train.py` dosyasını tamamlamama yardım et.

Bağlam: Depoda `core/yardimci.py` içinde şu hazır işlevler var: `veri_yukle(modul)` (X, y, gruplar döndürür), `cv_olc(modul, model, X, y, gruplar)`, `taban_olc(modul, X, y, gruplar)` ve `model_kaydet(modul, model, X, y, cv, taban, algoritma, parametreler, sinirlar)`. Çalışan bir örnek `modules/enerji/train.py` içindedir; aynı yapıyı izle.

Görev: `beton` modülü için regresyon (sayı tahmini). Girdi sütunları tam olarak şunlar (hepsi sayı): cimento_kg, curuf_kg, kul_kg, su_kg, superakiskan_kg, iri_agrega_kg, ince_agrega_kg, yas_gun. Hedef: `dayanim_MPa`.

Kurallar:
- Tüm ön işleme (StandardScaler gibi) bir sklearn Pipeline'ın içinde olsun; model ham X DataFrame'ini doğrudan alabilsin.
- Önce taban_olc ile taban modeli ölç, sonra en az iki farklı adayı cv_olc ile karşılaştır (biri basit, örneğin Ridge; biri daha esnek, örneğin Gradient Boosting ya da MLPRegressor).
- MLPRegressor denersen hedefi TransformedTargetRegressor ve StandardScaler ile standartlaştır (func yerine transformer=StandardScaler() kullan); hedefin logaritmasını ALMA.
- Değiştirilebilir tüm ayarları (model türü, hiperparametreler) dosyanın EN ÜSTÜNDE `PARAMETRELER` adlı tek bir sözlükte topla ve kısa yorumlarla açıkla; sayılar kodun ortasında gömülü kalmasın. Hangi ayarların serbest olduğu TALIMAT.md'de "Serbest parametreler" bölümünde yazıyor. `modules/enerji/train.py` bu düzeni gösteriyor; aynısını kullan. Seçilen modelin ayarlarını `model_kaydet`'e `parametreler` olarak ver.
- En iyi adayı çapraz doğrulama sonucuna göre seç, TÜM veriyle fit et ve model_kaydet ile kaydet. `sinirlar` listesine aracın ne zaman yanıltabileceğini anlatan en az iki tam cümle yaz.
- Yasaklı sütunlar (girdi yapma): `numune_no`, `su_bag_orani`.

Kodu satır satır açıkla ve çalıştırdığımda hangi çıktıyı görmem gerektiğini söyle.
```
