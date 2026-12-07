# Türkiye Hassas Hava Durumu Sunucusu ve PWA Uygulaması

Türkiye'nin **81 ili ve 973 ilçesinin tamamı** için doğrudan resmi küresel ve bölgesel meteoroloji merkezlerinden **ham `GRIB2` ikili (binary) verilerini** indirip `ecCodes` ile çözümleyen, her ilçenin gerçek uydu rakımı (~115m SRTM DEM), vadi/çanak ayaz indeksi, yamaç eğimi ve kıyı mesafesine göre fiziksel atmosfer denklemleriyle harmanlayan bağımsız hava durumu sunucusu ve sade PWA web uygulaması.

## Veri Kaynakları ve Zirve Doğruluk v3 Harmanlama Mimarisi
- **ECMWF IFS (`0.1°` ~9 km HRES + `0.25°` 240 Saat):** `data.ecmwf.int` üzerinden `.index` byte-range okuma ile 10 günlük ana fiziksel küresel omurga (`mn2t/mx2t` gerçek ekstrem sıcaklıklar, `925/850/700 hPa`, `lcc/mcc/hcc` bulut katmanları, `sd` kar örtüsü ve `skt` deniz yüzeyi sıcaklığı dahil).
- **ECMWF AIFS (`0.25°` 240 Saat Yapay Zeka Modeli):** `aifs-single` ham `GRIB2` akışıyla özellikle 3–10. gün orta-uzun vadede fiziksel modelleri tamamlayan 4. ana model (Fizik + Yapay Zeka hibriti).
- **DWD ICON-EU (`0.0625°` ~6.5 km Doğal Izgara, İlk 36 Saat 1-Saatlik!):** `opendata.dwd.de` üzerinden Türkiye'nin sarp kıyı, boğaz ve dağ ilçelerini 1 saatlik çözünürlükle tarayan bölgesel uzman model.
- **NOAA GFS (`0.25°` 240 Saat):** `nomads.ncep.noaa.gov` üzerinden Türkiye koordinat kutusuna kesilmiş kararsızlık (`CAPE`) ve çoklu-model hakem modeli.
- **~130–160 Canlı Yer İstasyonu (`METAR` + `WMO 17xxx MGM SYNOP`) & 14 Günlük `MOS` Öğrenme Hafızası:** Havalimanı `METAR` gözlemlerine ek olarak resmi WMO `17xxx` Türkiye kara istasyonlarıyla anlık kalibrasyon yapar ve her modelin yerel gece/gündüz yanılma payını SQLite içinde 14 günlük kayan hafızayla öğrenip otomatik düzeltir.

## Çalıştırma

### Hızlı Başlatma (Windows)
Proje klasöründeki `baslat.bat` dosyasına çift tıklayın veya terminalde:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Ardından tarayıcınızda `http://localhost:8000` adresini açın. (Telefon veya bilgisayarınızda tarayıcı menüsünden **"Ana Ekrana Ekle / Uygulamayı Yükle"** seçeneğiyle PWA olarak kurabilirsiniz.)

### Manuel Veri Senkronizasyonu ve Doğrulama Testi
```powershell
# Tüm modellerden canlı ham GRIB2 + METAR verilerini çekip 973 ilçeyi güncelle
.\.venv\Scripts\python.exe -m backend.engine.pipeline

# 81 il ve 973 ilçenin tamamı için doğrulama testini çalıştır
.\.venv\Scripts\python.exe backend\tests\verify_all_districts.py

# Statik CDN dağıtım paketini (dist/) üret
.\.venv\Scripts\python.exe -m backend.scripts.build_static_site --output dist
```

## Ücretsiz 7/24 Otomatik Canlı Yayın (`GitHub Actions` + `Cloudflare Pages`)
- [`.github/workflows/update_and_deploy.yml`](.github/workflows/update_and_deploy.yml) iş akışı her **30 dakikada bir** (`16 GB RAM` Ubuntu makinede) otomatik çalışır.
- 4 modelin ham `GRIB2` önbelleğini ve **14 günlük `MOS` istasyon öğrenme hafızasını** (`mos-state` tekil yedek dalı + Actions Cache) koruyarak `1.054` il/ilçenin statik JSON tahminlerini üretir ve doğrudan **Cloudflare Pages** küresel CDN ağına yükler.
