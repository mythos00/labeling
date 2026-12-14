# Before / After TIFF Annotator

## Lokal işə salmaq
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

## GitHub / Streamlit Cloud
Repository root-da `app.py`, `requirements.txt`, `runtime.txt` və `dual_canvas/index.html` saxla.
Main file path: `app.py`.

## Qeydlər
- BEFORE və AFTER eyni ölçülü preview gridində olmalıdır.
- Auto Align translation (dy, dx) hesablayır; böyük georeferencing fərqləri və rotation/scale fərqləri üçün ayrıca registration tələb olunur.
- Bu ilkin versiyanın alignment-i preview ölçüsündə aparılır; eksport da preview ölçüsündədir.
- Mouse göstəricisi iki paneldə canlı sinxron göstərilir; annotasiya AFTER panelində çəkilir.
- Polygon üçün nöqtələri kliklə, Enter və ya iki dəfə kliklə tamamla.
