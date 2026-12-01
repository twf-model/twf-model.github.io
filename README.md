# 🌍 TWF — Multi-Model Super-Ensemble

**TWF**, Avrupa – Kuzey Atlantik – Türkiye kadrajında (`22°N–82°N, 70°W–55°E`, `0.25° x 0.25°`) büyük sayısal hava tahmin (NWP) ve yapay zeka (AI) modellerini **2D Gaussian bölgesel ağırlık maskesi**, **vade uyumu** ve **aykırı değer baskılama** ile harmanlayarak Meteociel görünümünde **500 hPa Jeopotansiyel + MSLP** ve **850 hPa Sıcaklık** haritaları üreten açık kaynaklı süper-ensemble sistemidir.

## 🛰️ Birleştirilen Modeller (8 Model Mimarisi)
- **ECMWF IFS** (`ecmwf-opendata`, 0–240h)
- **ECMWF AIFS** (`aifs-single`, yapay zeka modeli, 0–360h, 120h+ ağırlık artışı)
- **UKMO Global 10km** (AWS S3 NetCDF, 0–168h)
- **NOAA GEFS Mean** (AWS S3 `geavg` `.idx` byte-range, 0–384h, 120h+ ağırlık artışı)
- **CMC GEM / GDPS 15km** (MSC Datamart GRIB2, 0–240h)
- **DWD ICON Global** (DWD Open Data ikosahedral GRIB2.bz2 → IDW, 0–180h)
- **NOAA GFS** (AWS S3 `.idx` byte-range, 0–384h)
- **CNR-ISAC GLOBO** (opsiyonel plugin, 15 sn timeout ve otomatik atlama korumalı)

## 🔄 Otomatik Canlı Site (GitHub Actions + GitHub Pages)
- `.github/workflows/update_twf.yml` iş akışı her gün **2 kez** (`06:30 UTC` / 00Z run ve `18:30 UTC` / 12Z run) otomatik çalışır.
- `0h` ile `240h` arasında **6'şar saatlik adımlarla** (41 vade × 2 katman = 82 harita) üretip **GitHub Pages** (`docs/index.html`) üzerinde canlı yayınlar.

## 💻 Yerel Kullanım (Windows / Conda)
```bash
conda env create -f environment.yml
conda activate meteo_model
streamlit run app.py
```
Veya proje içi izole ortamla doğrudan:
```powershell
.\run_app.ps1
```
