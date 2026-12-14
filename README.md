# İnşaat Mühendisliğinde Yapay Zekâ Aracı — Dönem Projesi

Bu depo, derste gördüğümüz yedi tahmin probleminin **tek bir Streamlit uygulamasında** toplandığı çatıdır. Uygulama ve test altyapısı hazırdır; sizin işiniz modüllerin **model dosyalarını üretmektir**.

| # | Modül | Görev | Durum |
|---|---|---|---|
| 1 | Maliyet | regresyon | sizin |
| 2 | Yapım süresi | regresyon | sizin |
| 3 | Kiriş sehimi | regresyon | sizin |
| 4 | Bina hasarı | sınıflandırma | sizin |
| 5 | Sıvılaşma riski | sınıflandırma | sizin |
| 6 | Enerji tüketimi | regresyon | **örnek, hazır verilmiştir** |
| 7 | Beton dayanımı | regresyon | veri gelecek hafta verilecek |

**Kural:** En az **3 modülü** tamamlamanız zorunludur. Her ek modül ek puan getirir. Enerji modülü örnektir ve zorunlu üç modülün sayısına dahil değildir.

## Klasör yapısı

```text
app.py                      ana sayfa (modül durumları)
pages/                      her modül için bir sayfa (dokunmayın)
core/                       ortak kod: modül tanımları, form, eğitim yardımcıları (dokunmayın)
tools/test_modul.py         modelinizi kontrol eden betik
modules/<modül>/
    TALIMAT.md              bu modülün eğitim yönergesi (önce bunu okuyun)
    data/                   eğitim verisi (VeriPaketi ile gelir; enerji'de hazır)
    train.py                SİZİN YAZACAĞINIZ dosya
    model/                  train.py'nin ürettiği model.joblib ve meta.json buraya gelir
```

## Adım adım

Her öğrenci bağımsız çalışır: kendi GitHub deposunu kurar, kendi veri paketini kullanır, kendi modellerini eğitir. **Adımları sırayla ve dikkatle uygulayın; her adımın sonundaki kontrolü yapmadan bir sonrakine geçmeyin.**

Gerekenler: GitHub hesabı, Streamlit Community Cloud hesabı (GitHub ile giriş), Google hesabı (Colab için).

### Adım 1 — Depoyu kendi GitHub hesabınızda kurun

1. `yz-insaat-arac.zip` dosyasını bilgisayarınızda bir klasöre açın. Çıkan `yz-insaat-arac` klasörünün içinde `app.py`, `core`, `modules`, `pages`, `tools`, `requirements.txt` gibi öğeler vardır.
2. github.com → sağ üstte **+** → **New repository**. Depo adı: `yz-insaat-arac` (başka ad da olabilir). **Public** seçin. README, .gitignore ve lisans **eklemeyin**. **Create repository** deyin.
3. Açılan boş depo sayfasında **uploading an existing file** bağlantısına tıklayın.
4. `yz-insaat-arac` klasörünün **içindeki her şeyi** seçin (Ctrl+A) ve tarayıcıya sürükleyin. **Klasörün kendisini değil, içindekileri** sürükleyin.
5. Yükleme ilerleme çubukları bitene kadar bekleyin, sayfayı kapatmayın. Sonra **Commit changes** deyin.

**Kontrol:** Depo ana sayfasında şu altı öğeyi doğrudan görmelisiniz: `app.py`, `requirements.txt`, `core`, `modules`, `pages`, `tools`. `app.py` bir alt klasörün içinde görünüyorsa yanlış yüklemişsiniz; depoyu silip (Settings → en altta Delete) yeniden başlayın. `modules` içinde yedi klasör (`beton`, `enerji`, `hasar`, `maliyet`, `sehim`, `sure`, `zemin`) olmalı. Her birinde `model` klasörü, `beton` hariç beş öğrenci modülünde `data` klasörü de vardır.

### Adım 2 — Kendi veri paketinizi ekleyin

1. Size verilen `VeriPaketi_<öğrenci numaranız>.zip` dosyasını bir klasöre açın. İçinde `modules` klasörü, `ogrenci_kimligi.json` ve `OKU_BENI.txt` vardır. **Başkasının paketini kullanmayın; dosyaların içeriğini değiştirmeyin.**
2. GitHub'da deponuzun ana sayfasında **Add file → Upload files** deyin.
3. Paketteki **`modules` klasörünü** ve **`ogrenci_kimligi.json`** dosyasını sürükleyin. (`OKU_BENI.txt`'yi yüklemeyin.) Mevcut klasörlerle birleşir, hiçbir şey silinmez.
4. **Commit changes** deyin.

**Kontrol:** `modules/maliyet/data/` içinde `maliyet_egitim.csv` görünüyor mu? Aynı şekilde `sure`, `sehim`, `hasar`, `zemin` için de kendi `*_egitim.csv` dosyaları olmalı. Ana sayfada `ogrenci_kimligi.json` var mı? `enerji/data` içindeki CSV (zaten vardı) yerinde mi?

### Adım 3 — Bir modül seçin ve train.py'yi tamamlayın

1. `modules/<modül>/TALIMAT.md` dosyasını okuyun. Dosyanın sonunda bir yapay zekâ asistanına verebileceğiniz hazır bir istem vardır. Örnek (tamamlanmış) çözüm: `modules/enerji/train.py`.
2. `modules/<modül>/train.py` dosyasını yapay zekâ yardımıyla tamamlayın. GitHub'da dosyanın sayfasında kalem simgesiyle (Edit) düzenleyip **Commit changes** diyebilirsiniz.
3. Model türünü ya da parametreleri değiştirmek isterseniz `TALIMAT.md` içindeki **Serbest parametreler** bölümüne bakın; ayarlar `train.py` dosyasının başındaki `PARAMETRELER` bölümündedir. Dosyayı GitHub'da değiştirdikten sonra Colab'da güncel hâlini almak için `!git pull` hücresini çalıştırın, sonra eğitimi yeniden çalıştırın.

### Adım 4 — Eğitimi Google Colab'da çalıştırın

colab.research.google.com → **Yeni not defteri**. Aşağıdaki hücreleri sırayla çalıştırın (`KULLANICI_ADINIZ`'ı kendi GitHub kullanıcı adınızla değiştirin; depo adınız farklıysa onu da):

```python
!git clone https://github.com/KULLANICI_ADINIZ/yz-insaat-arac.git
%cd yz-insaat-arac
!pip install -q -r requirements.txt
```

`git clone` adresi için tarayıcıdaki dosya adresini değil, deponuzun ana sayfasındaki yeşil **Code** düğmesinin altındaki HTTPS adresini kullanın (`.git` ile biter).

`pip install` sonunda kırmızı **"ERROR: pip's dependency resolver ... protobuf ... incompatible"** yazıları çıkarsa **endişelenmeyin**: bunlar Colab'ın kendi paketleriyle ilgili uyarıdır, eğitimi etkilemez.

**`pip install` bittikten sonra oturumu mutlaka yeniden başlatın** (Colab sormasa da): üst menüden **Çalışma zamanı → Oturumu yeniden başlat** (Runtime → Restart session). Başlatmazsanız eski ve yeni paket sürümleri karışır ve `numpy has no attribute ...` gibi garip hatalar alırsınız. Başlattıktan sonra **`pip install` hücresini tekrar çalıştırmayın**; yalnızca şunu çalıştırın:

```python
%cd /content/yz-insaat-arac
```

Sürümleri kontrol edin (beklenen: `1.6.1 2.2.3 2.1.3`):

```python
import sklearn, pandas, numpy
print(sklearn.__version__, pandas.__version__, numpy.__version__)
```

Sonra:

```python
!python modules/maliyet/train.py
!python tools/test_modul.py maliyet
```

**Kontrol:** `train.py` sonunda "Kaydedildi" yazmalı. `test_modul.py` çıktısında **`[HATA]` satırı olmamalı**; sonuç `GEÇTİ` ya da `EK PUAN` yazar. (Gizli test sonucu sizde görünmez; onu öğretim üyesi ölçer.)

Önemli: Colab'daki scikit-learn sürümü `requirements.txt`'dekiyle aynı olmalıdır (1.6.1). `pip install` hücresi bunu sağlar; atlamayın, aksi hâlde test sürüm hatası verir.

### Adım 5 — Model dosyalarını GitHub'a yükleyin

Colab dosyaları geçicidir. Sol taraftaki dosya panelinden `yz-insaat-arac/modules/maliyet/model/` içindeki **`model.joblib`** ve **`meta.json`** dosyalarını bilgisayarınıza indirin (sağ tık → İndir). GitHub'da deponuzda `modules/maliyet/model/` klasörüne girin, **Add file → Upload files** ile bu iki dosyayı yükleyip commit edin.

**Kontrol:** GitHub'da `modules/maliyet/model/` içinde `model.joblib` ve `meta.json` görünmeli.

Her modül için Adım 3–5'i tekrarlayın.

### Adım 6 — Streamlit'te yayınlayın

share.streamlit.io → **New app** → depo ve `main` dalı → ana dosya `app.py` → **Advanced settings → Python 3.12** → **Deploy**. Henüz eklenmemiş modüllerin sayfaları "henüz eklenmedi" mesajı gösterir; bu normaldir.

**Kontrol:** Yayınlanan adreste her tamamladığınız modül sayfasında bir tahmin deneyin.

## Sık karşılaşılan sorunlar

- **`app.py` GitHub'da bir alt klasörde:** Adım 1'de klasörün kendisini yüklemişsiniz. Depoyu silip yeniden kurun.
- **`FileNotFoundError ... veri dosyası bulunamadı`:** Veri paketini (Adım 2) yüklemediniz ya da yanlış klasöre koydunuz.
- **Test: "veri dosyası pakete ait ve değiştirilmemiş" HATA:** Başka birinin paketini kullandınız ya da CSV'yi değiştirdiniz. Kendi paketinizdeki orijinal dosyayı yeniden yükleyin.
- **Test: "model bu veri dosyasıyla eğitilmiş" HATA:** Model başka bir veriyle eğitilmiş ya da veri dosyası sonradan değişmiş. Kendi verinizle `train.py`'yi yeniden çalıştırın.
- **`numpy has no attribute ...` veya benzeri garip içe aktarma hatası:** `pip install` sonrası oturumu yeniden başlatmadınız. Çalışma zamanı → Oturumu yeniden başlat, sonra `%cd /content/yz-insaat-arac`.
- **Test: scikit-learn sürümü HATA:** Colab'da `pip install -r requirements.txt` hücresini çalıştırmadınız (ya da oturumu yeniden başlatmadınız). Çalıştırıp modeli yeniden eğitin.
- **Streamlit'te modül "henüz eklenmedi":** `model.joblib` ve `meta.json` GitHub'da `modules/<modül>/model/` içinde değil.

## Raporda ne istenir?

`RAPOR_SABLONU.md` dosyasına bakın. Kodu değil, her modül için modelin nasıl elde edildiğini, eğitim ve test sonuçlarını ve sınırlarını anlatacaksınız.

## Önemli uyarılar

- `core/` ve `pages/` klasörlerini değiştirmeyin; tüm öğrencilerin uygulaması aynı sözleşmeyle çalışır.
- Modülün girdi sütunları ve hedefi `TALIMAT.md`'de sabittir.
- Yalnızca kendi veri paketinizdeki dosyaları kullanın. Test betiği, model ve veri dosyalarının size ait pakete uygun olduğunu denetler; başkasının veri veya model dosyasını kullanan modül geçmez. Arkadaşlarınızla yöntem konuşabilirsiniz, dosya paylaşamazsınız.
- Modeliniz, sizde bulunmayan gizli bir test verisiyle ölçülür. Bu yüzden eğitim verisinde ezberleyen değil, genelleyen bir model kurun.
- Veriler yapay (simüle) veridir; bu araç gerçek mühendislik kararı için kullanılamaz.
