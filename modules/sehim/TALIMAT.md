# Kiriş Sehim Tahmini — Eğitim Yönergesi

Malzeme, kesit ve yüke göre kirişin orta nokta sehimi (mm).

## 1. Ne yapacaksınız?



`modules/sehim/train.py` dosyasını yazıp çalıştırarak `modules/sehim/model/` klasöründe iki dosya üreteceksiniz: `model.joblib` (eğitilmiş model) ve `meta.json` (modelin kimliği ve başarısı). Streamlit uygulaması bu iki dosyayı okuyup formu kendisi kurar; arayüz kodu yazmanız gerekmez.

Örnek olarak `modules/enerji/train.py` dosyasına bakın; `modules/sehim/train.py` içindeki üç TODO'yu doldurmanız yeterlidir.

## 2. Veri

Dosya: `modules/sehim/data/sehim_egitim.csv` (400 satır). Bu dosya **VeriPaketi_<öğrenci numaranız>** ile size verilir ve SİZE ÖZELDİR; her öğrencinin verisi farklıdır. Paketi depoya kopyalamadıysanız README adım 2'ye bakın. Test verisi sizde yoktur; modeliniz, sizde olmayan ve hocaya ait gizli bir test verisiyle ölçülür. Başka birinin veri dosyasını ya da model dosyasını kullanırsanız test betiği bunu `[HATA]` olarak gösterir; dosyaların içeriğini değiştirmeyin.

| Sütun | Tür | Rol |
|---|---|---|
| `kiris_no` | kimlik | Kullanmayın |
| `malzeme` | metin (Çelik/Beton/Ahşap) | Girdi |
| `kesit_tipi` | metin | Girdi |
| `aciklik_m` | sayı | Girdi |
| `yayili_yuk_kNm` | sayı | Girdi |
| `noktasal_yuk_kN` | sayı | Girdi (0 olabilir) |
| `kesit_genislik_m` | sayı | Girdi |
| `kesit_yukseklik_m` | sayı | Girdi |
| `atalet_momenti_m4` | sayı | Kullanmayın — kesitten türetilir, uygulama formunda yok |
| `izin_verilen_sehim_mm` | sayı | Kullanmayın — açıklıktan hesaplanan sınır (L/300) |
| `sehim_mm` | sayı | HEDEF — orta nokta sehimi (mm) |
| `sinir_asimi` | 0/1 | KULLANMAYIN — hedeften türetilmiştir |

## 3. Sözleşme (değiştirilemez)

- Görev: regresyon (sayı tahmini)
- Hedef: `sehim_mm` (mm)
- Girdiler, bu sırayla: `malzeme`, `kesit_tipi`, `aciklik_m`, `yayili_yuk_kNm`, `noktasal_yuk_kN`, `kesit_genislik_m`, `kesit_yukseklik_m`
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
| Gizli test R² | ≥ 0.62 | ≥ 0.84 |

`python tools/test_modul.py sehim` komutu eşikleri ve kontrolleri size gösterir; gizli test sonucunu yalnızca öğretim üyesi görür. Kontrollerden biri `[HATA]` verirse (örneğin farklı scikit-learn sürümü) modül geçmez, çünkü uygulamada çalışmaz.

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
3. `modules/sehim/train.py` (tamamlayacağınız şablon)
4. Bu `TALIMAT.md` dosyası

Sonra aşağıdaki metni yapıştırın ve çıktıyı `modules/sehim/train.py` içine uygulayın. Asistanın yazdığı kodu çalıştırmadan önce okuyun; yasaklı sütunları kullanıp kullanmadığına ve `# VARSAYIM` gibi işaretlerle belirttiği tahminlere bakın.

```text
Bir Python projesinde `modules/sehim/train.py` dosyasını tamamlamama yardım et.

Bağlam: Depoda `core/yardimci.py` içinde şu hazır işlevler var: `veri_yukle(modul)` (X, y, gruplar döndürür), `cv_olc(modul, model, X, y, gruplar)`, `taban_olc(modul, X, y, gruplar)` ve `model_kaydet(modul, model, X, y, cv, taban, algoritma, parametreler, sinirlar)`. Çalışan bir örnek `modules/enerji/train.py` içindedir; aynı yapıyı izle.

Görev: `sehim` modülü için regresyon (sayı tahmini). Girdi sütunları tam olarak şunlar: malzeme, kesit_tipi, aciklik_m, yayili_yuk_kNm, noktasal_yuk_kN, kesit_genislik_m, kesit_yukseklik_m. Hedef: `sehim_mm`.

Kurallar:
- Tüm ön işleme (metin sütunları için OneHotEncoder(handle_unknown="ignore"), sayılar için StandardScaler) bir sklearn Pipeline'ın içinde olsun; model ham X DataFrame'ini doğrudan alabilsin.
- Önce taban_olc ile taban modeli ölç, sonra en az iki farklı adayı cv_olc ile karşılaştır (biri basit, biri daha esnek).
- Hedefin logaritmasını alıp tahmini geri çeviren (TransformedTargetRegressor) bir adayı da dene.
- Değiştirilebilir tüm ayarları (model türü, hiperparametreler, hedef dönüşümü) dosyanın EN ÜSTÜNDE `PARAMETRELER` adlı tek bir sözlükte topla ve kısa yorumlarla açıkla; sayılar kodun ortasında gömülü kalmasın. Hangi ayarların serbest olduğu TALIMAT.md'de "Serbest parametreler" bölümünde yazıyor. `modules/enerji/train.py` bu düzeni gösteriyor; aynısını kullan. Seçilen modelin ayarlarını `model_kaydet`'e `parametreler` olarak ver.
- En iyi adayı çapraz doğrulama sonucuna göre seç, TÜM veriyle fit et ve model_kaydet ile kaydet. `sinirlar` listesine aracın ne zaman yanıltabileceğini anlatan en az iki tam cümle yaz.
- Yasaklı sütunlar (girdi yapma): `kiris_no`, `atalet_momenti_m4`, `izin_verilen_sehim_mm`, `sinir_asimi`.

Kodu satır satır açıkla ve çalıştırdığımda hangi çıktıyı görmem gerektiğini söyle.
```
