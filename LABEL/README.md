# TIFF Annotator V1

## Daxil olan funksiyalar
- GeoTIFF açmaq
- Brush
- Eraser
- Polygon
- Zoom
- Undo / Redo
- 8 annotasiya sinfi
- Birbandlı GeoTIFF class-mask export

## Windows quraşdırılması

Python 3.11 və ya 3.12 tövsiyə olunur.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Brauzerdə Streamlit ünvanı açılacaq (adətən http://localhost:8501).

## Export
Export edilən fayl birbandlı UInt8 GeoTIFF-dir:
- 0 = background / unlabeled
- 1..8 = Class 1..8

CRS və transform orijinal GeoTIFF-dən götürülür. Orijinal TIFF dəyişdirilmir.

## Vacib məhdudiyyət
Bu V1 ilkin annotasiya prototipidir. Böyük rastrlarda canvas brauzer üçün kiçildilmiş preview ölçüsündə işləyir; export zamanı maska orijinal ölçüyə nearest-neighbor ilə böyüdülür. Həqiqi full-resolution, pəncərə/tile əsaslı annotasiya növbəti ayrıca mərhələ olmalıdır.
