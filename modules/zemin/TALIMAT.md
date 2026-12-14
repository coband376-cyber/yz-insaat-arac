# Sıvılaşma Riski Tahmini — Eğitim Yönergesi

SPT ve deprem verisine göre kumlu tabakada sıvılaşma riski (var / beklenmiyor).

## 1. Ne yapacaksınız?



`modules/zemin/train.py` dosyasını yazıp çalıştırarak `modules/zemin/model/` klasöründe iki dosya üreteceksiniz: `model.joblib` (eğitilmiş model) ve `meta.json` (modelin kimliği ve başarısı). Streamlit uygulaması bu iki dosyayı okuyup formu kendisi kurar; arayüz kodu yazmanız gerekmez.

Örnek olarak `modules/enerji/train.py` dosyasına bakın; `modules/zemin/train.py` içindeki üç TODO'yu doldurmanız yeterlidir.

## 2. Veri

Dosya: `modules/zemin/data/zemin_egitim.csv` (yaklaşık 300 satır). Bu dosya **VeriPaketi_<öğrenci numaranız>** ile size verilir ve SİZE ÖZELDİR; her öğrencinin verisi farklıdır. Paketi depoya kopyalamadıysanız README adım 2'ye bakın. Test verisi sizde yoktur; modeliniz, sizde olmayan ve hocaya ait gizli bir test verisiyle ölçülür. Başka birinin veri dosyasını ya da model dosyasını kullanırsanız test betiği bunu `[HATA]` olarak gösterir; dosyaların içeriğini değiştirmeyin.

| Sütun | Tür | Rol |
|---|---|---|
| `kayit_no` | kimlik | Kullanmayın |
| `sondaj_no` | sondaj kimliği | Yalnızca GRUPLAMA için (çapraz doğrulamada otomatik kullanılır); girdi değil |
| `deprem_bolgesi` | metin | Kullanmayın — PGA'nın kategorisi |
| `PGA_g` | sayı | Girdi — deprem yer ivmesi (g) |
| `derinlik_m` | sayı | Girdi |
| `gwt_m` | sayı | Girdi — yeraltı su seviyesi derinliği (m) |
| `zemin_tipi` | metin | Kullanmayın — N değeriyle iç içe zemin türü |
| `N60` | sayı | Kullanmayın — N1_60 ile aynı bilgi |
| `N1_60` | sayı | Girdi — düzeltilmiş SPT değeri |
| `sigma_v_eff_kPa` | sayı | Girdi — efektif düşey gerilme |
| `ince_dane_yuzde` | sayı | Girdi — ince dane oranı (%) |
| `CSR` | sayı | KULLANMAYIN — hesaplanmış büyüklük |
| `CRR` | sayı | KULLANMAYIN — hesaplanmış büyüklük |
| `FS` | sayı | KULLANMAYIN — güvenlik faktörü, etikete çok yakın |
| `sivilasma` | 0/1 | HEDEF |

## 3. Sözleşme (değiştirilemez)

- Görev: sınıflandırma
- Hedef: `sivilasma`
- Girdiler, bu sırayla: `PGA_g`, `derinlik_m`, `gwt_m`, `N1_60`, `ince_dane_yuzde`, `sigma_v_eff_kPa`
- Model: ham girdi tablosunu kabul eden tek bir sklearn Pipeline (ön işleme Pipeline'ın içinde)
- Çapraz doğrulama: `GroupKFold(5)`, `sondaj_no`'ya göre gruplanarak
- Ölçütler: `accuracy` (doğru sınıflama oranı) ve `recall_pozitif` (sıvılaşan tabakaları yakalama oranı)

## 4. Serbest parametreler

Aşağıdakileri istediğiniz gibi değiştirebilirsiniz. Yapay zekâ asistanının hazırladığı `train.py` dosyasında bu ayarlar dosyanın başındaki `PARAMETRELER` bölümünde toplanır; sayıyı orada bulup değiştirin ve dosyayı yeniden çalıştırın. Hangi ayarı seçeceğinize siz karar verirsiniz; ölçüt, aşağıdaki başarı ölçütüdür.

- **Model türü:** Lojistik regresyon, Rastgele orman, Gradient Boosting (ya da başka bir scikit-learn sınıflandırma modeli).
- **Lojistik regresyon:** `C`, `class_weight`, `max_iter`.
- **Rastgele orman:** `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`, `class_weight`.
- **Gradient Boosting:** `n_estimators`, `learning_rate`, `max_depth`, `subsample`.

## 5. Başarı ölçütü

Test betiği, sizde olmayan gizli test verisiyle modelinizi ölçer.

| Ölçüt | Geçer | Ek puan hedefi |
|---|---|---|
| Gizli test doğruluk | ≥ 0.8 | ≥ 0.86 |
| Gizli test duyarlılık (recall) (sıvılaşan sınıf) | ≥ 0.65 | ≥ 0.8 |

`python tools/test_modul.py zemin` komutu eşikleri ve kontrolleri size gösterir; gizli test sonucunu yalnızca öğretim üyesi görür. Kontrollerden biri `[HATA]` verirse (örneğin farklı scikit-learn sürümü) modül geçmez, çünkü uygulamada çalışmaz.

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
3. `modules/zemin/train.py` (tamamlayacağınız şablon)
4. Bu `TALIMAT.md` dosyası

Sonra aşağıdaki metni yapıştırın ve çıktıyı `modules/zemin/train.py` içine uygulayın. Asistanın yazdığı kodu çalıştırmadan önce okuyun; yasaklı sütunları kullanıp kullanmadığına ve `# VARSAYIM` gibi işaretlerle belirttiği tahminlere bakın.

```text
Bir Python projesinde `modules/zemin/train.py` dosyasını tamamlamama yardım et.

Bağlam: Depoda `core/yardimci.py` içinde şu hazır işlevler var: `veri_yukle(modul)` (X, y, gruplar döndürür), `cv_olc(modul, model, X, y, gruplar)`, `taban_olc(modul, X, y, gruplar)` ve `model_kaydet(modul, model, X, y, cv, taban, algoritma, parametreler, sinirlar)`. Çalışan bir örnek `modules/enerji/train.py` içindedir; aynı yapıyı izle.

Görev: `zemin` modülü için sınıflandırma. Girdi sütunları tam olarak şunlar: PGA_g, derinlik_m, gwt_m, N1_60, ince_dane_yuzde, sigma_v_eff_kPa. Hedef: `sivilasma`.

Kurallar:
- Tüm ön işleme (metin sütunları için OneHotEncoder(handle_unknown="ignore"), sayılar için StandardScaler) bir sklearn Pipeline'ın içinde olsun; model ham X DataFrame'ini doğrudan alabilsin.
- Önce taban_olc ile taban modeli ölç, sonra en az iki farklı adayı cv_olc ile karşılaştır (biri basit, biri daha esnek).
- Lojistik regresyon ve Rastgele Orman gibi iki sınıflandırıcıyı karşılaştır.
- Değiştirilebilir tüm ayarları (model türü, hiperparametreler, hedef dönüşümü) dosyanın EN ÜSTÜNDE `PARAMETRELER` adlı tek bir sözlükte topla ve kısa yorumlarla açıkla; sayılar kodun ortasında gömülü kalmasın. Hangi ayarların serbest olduğu TALIMAT.md'de "Serbest parametreler" bölümünde yazıyor. `modules/enerji/train.py` bu düzeni gösteriyor; aynısını kullan. Seçilen modelin ayarlarını `model_kaydet`'e `parametreler` olarak ver.
- En iyi adayı çapraz doğrulama sonucuna göre seç, TÜM veriyle fit et ve model_kaydet ile kaydet. `sinirlar` listesine aracın ne zaman yanıltabileceğini anlatan en az iki tam cümle yaz.
- Yasaklı sütunlar (girdi yapma): `kayit_no`, `deprem_bolgesi`, `zemin_tipi`, `N60`, `CSR`, `CRR`, `FS`.

Kodu satır satır açıkla ve çalıştırdığımda hangi çıktıyı görmem gerektiğini söyle.
```
