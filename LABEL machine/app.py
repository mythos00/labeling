from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import rasterio
import streamlit as st
from PIL import Image
from rasterio.enums import Resampling, ColorInterp
from rasterio.io import MemoryFile
from streamlit_drawable_canvas import st_canvas


st.set_page_config(page_title="TIFF Annotator V1", layout="wide")
st.title("TIFF Annotator — V1")
st.caption(
    "TIFF üzərində seçilmiş sahəni şəffaf rənglə annotasiya et. "
    "Əvvəlki annotasiyalar saxlanılır."
)

PALETTE = {
    0: (0, 0, 0),
    1: (255, 55, 55),
    2: (45, 220, 85),
    3: (45, 125, 255),
    4: (255, 205, 35),
    5: (210, 70, 230),
    6: (25, 210, 220),
    7: (255, 135, 35),
    8: (235, 235, 235),
}
ERASER_COLOR = (255, 0, 255)
MAX_PREVIEW_W = 1200
MAX_PREVIEW_H = 900
MAX_CANVAS_W = 1500
MAX_CANVAS_H = 1100
MAX_HISTORY = 60
OVERLAY_ALPHA = 105


def to_display_uint8(band: np.ndarray) -> np.ndarray:
    """Preserve 8-bit source values; stretch other data types for screen display."""
    if band.dtype == np.uint8:
        return band.copy()
    arr = band.astype(np.float32)
    valid = np.isfinite(arr)
    if not valid.any():
        return np.zeros(arr.shape, dtype=np.uint8)
    low, high = np.percentile(arr[valid], [2, 98])
    if high <= low:
        high = low + 1.0
    scaled = np.clip((arr - low) / (high - low), 0, 1) * 255
    scaled[~valid] = 0
    return scaled.astype(np.uint8)


def read_preview(path: str):
    with rasterio.open(path) as src:
        scale = min(MAX_PREVIEW_W / src.width, MAX_PREVIEW_H / src.height, 1.0)
        pw = max(1, int(round(src.width * scale)))
        ph = max(1, int(round(src.height * scale)))
        indexes = [1, 2, 3] if src.count >= 3 else [1]

        data = src.read(
            indexes=indexes,
            out_shape=(len(indexes), ph, pw),
            resampling=Resampling.bilinear,
        )

        if len(indexes) == 1:
            gray = to_display_uint8(data[0])
            rgb = np.stack([gray, gray, gray], axis=-1)
        else:
            rgb = np.stack([to_display_uint8(data[i]) for i in range(3)], axis=-1)

        return (
            Image.fromarray(rgb, mode="RGB"),
            src.profile.copy(),
            src.width,
            src.height,
            pw,
            ph,
            str(src.crs) if src.crs else None,
            str(src.transform),
            src.count,
            src.dtypes,
        )


def resize_class_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    image = Image.fromarray(mask.astype(np.uint8), mode="L")
    return np.asarray(
        image.resize((width, height), Image.Resampling.NEAREST),
        dtype=np.uint8,
    )


def overlay_on_tiff(base_rgb: np.ndarray, class_mask: np.ndarray, alpha: int) -> np.ndarray:
    """Blend only annotated pixels; every other TIFF pixel remains unchanged."""
    output = base_rgb.astype(np.float32).copy()
    opacity = alpha / 255.0

    for class_id in range(1, 9):
        selected = class_mask == class_id
        if selected.any():
            color = np.asarray(PALETTE[class_id], dtype=np.float32)
            output[selected] = (
                base_rgb[selected].astype(np.float32) * (1.0 - opacity)
                + color * opacity
            )

    return np.clip(output, 0, 255).astype(np.uint8)


def detect_stroke_pixels(
    canvas_rgba: np.ndarray,
    background_rgb: np.ndarray,
    stroke_rgb: tuple[int, int, int],
) -> np.ndarray:
    """
    Detect only pixels whose color is consistent with the current brush/polygon
    color blended over the exact canvas background.

    This avoids treating the whole TIFF as painted when the canvas returns
    slightly different background pixels.
    """
    output = canvas_rgba[:, :, :3].astype(np.float32)
    background = background_rgb.astype(np.float32)
    target = np.asarray(stroke_rgb, dtype=np.float32)

    direction = target[None, None, :] - background
    delta = output - background

    denominator = np.sum(direction * direction, axis=2)
    numerator = np.sum(delta * direction, axis=2)

    coverage = np.zeros(denominator.shape, dtype=np.float32)
    valid = denominator > 500.0
    coverage[valid] = numerator[valid] / denominator[valid]

    projected = background + coverage[:, :, None] * direction
    residual = np.sqrt(np.sum((output - projected) ** 2, axis=2))
    change_strength = np.sqrt(np.sum(delta * delta, axis=2))

    # Only accept pixels matching the expected stroke color blend.
    return (
        valid
        & (coverage >= 0.10)
        & (coverage <= 1.35)
        & (residual <= 34.0)
        & (change_strength >= 18.0)
    )


def push_mask(new_mask: np.ndarray) -> bool:
    old_mask = st.session_state.mask
    if np.array_equal(old_mask, new_mask):
        return False

    st.session_state.undo_stack.append(old_mask.copy())
    if len(st.session_state.undo_stack) > MAX_HISTORY:
        st.session_state.undo_stack.pop(0)

    st.session_state.redo_stack.clear()
    st.session_state.mask = new_mask.copy()
    return True


def clean_profile(profile: dict) -> dict:
    result = profile.copy()
    for key in (
        "photometric", "interleave", "blockxsize", "blockysize",
        "predictor", "nbits", "nodata"
    ):
        result.pop(key, None)
    return result


def export_overlay_rgba(mask: np.ndarray, width: int, height: int, profile: dict) -> bytes:
    """Transparent RGBA GeoTIFF: untouched pixels have alpha=0."""
    full_mask = resize_class_mask(mask, width, height)
    rgba = np.zeros((4, height, width), dtype=np.uint8)

    for class_id in range(1, 9):
        selected = full_mask == class_id
        if selected.any():
            rgba[0, selected] = PALETTE[class_id][0]
            rgba[1, selected] = PALETTE[class_id][1]
            rgba[2, selected] = PALETTE[class_id][2]
            rgba[3, selected] = OVERLAY_ALPHA

    out_profile = clean_profile(profile)
    out_profile.update(
        driver="GTiff",
        width=width,
        height=height,
        count=4,
        dtype="uint8",
        compress="deflate",
        photometric="RGB",
        interleave="pixel",
    )

    with MemoryFile() as mem:
        with mem.open(**out_profile) as dst:
            dst.write(rgba)
            dst.colorinterp = (
                ColorInterp.red, ColorInterp.green,
                ColorInterp.blue, ColorInterp.alpha,
            )
            dst.set_band_description(4, "Alpha: 0=transparent, 105=annotation")
        return mem.read()


def export_annotated_rgb(source_path: str, mask: np.ndarray) -> bytes:
    """
    RGB visual export. For uint8 RGB source, source pixel values are preserved
    exactly wherever no annotation exists.
    """
    with rasterio.open(source_path) as src:
        width, height = src.width, src.height
        full_mask = resize_class_mask(mask, width, height)

        if src.count >= 3:
            source = src.read([1, 2, 3])
            if all(dtype == "uint8" for dtype in src.dtypes[:3]):
                rgb = np.moveaxis(source, 0, -1).copy()
            else:
                rgb = np.stack([to_display_uint8(source[i]) for i in range(3)], axis=-1)
        else:
            gray = to_display_uint8(src.read(1))
            rgb = np.stack([gray, gray, gray], axis=-1)

        result = overlay_on_tiff(rgb, full_mask, OVERLAY_ALPHA)
        bands = np.moveaxis(result, -1, 0)

        out_profile = clean_profile(src.profile)
        out_profile.update(
            driver="GTiff",
            width=width,
            height=height,
            count=3,
            dtype="uint8",
            compress="deflate",
            photometric="RGB",
            interleave="pixel",
        )

        with MemoryFile() as mem:
            with mem.open(**out_profile) as dst:
                dst.write(bands)
                dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
            return mem.read()


# -------------------- TIFF upload --------------------
with st.sidebar:
    st.header("1. TIFF faylı")
    uploaded = st.file_uploader("GeoTIFF seç", type=["tif", "tiff"])

if uploaded is None:
    st.info("Başlamaq üçün soldan TIFF faylını yüklə.")
    st.stop()

file_signature = (uploaded.name, uploaded.size)

if st.session_state.get("file_signature") != file_signature:
    suffix = Path(uploaded.name).suffix or ".tif"
    with tempfile.NamedTemporaryFile(
        prefix="tiff_annotator_",
        suffix=suffix,
        delete=False,
    ) as temp_file:
        temp_file.write(uploaded.getvalue())
        source_path = Path(temp_file.name)

    try:
        (
            preview_image, profile, source_width, source_height,
            preview_width, preview_height, crs, transform,
            band_count, dtypes,
        ) = read_preview(str(source_path))
    except Exception:
        source_path.unlink(missing_ok=True)
        raise

    previous_path = st.session_state.get("source_path")
    if previous_path:
        try:
            Path(previous_path).unlink(missing_ok=True)
        except OSError:
            pass

    st.session_state.file_signature = file_signature
    st.session_state.source_path = str(source_path)
    st.session_state.preview_image = preview_image
    st.session_state.base_rgb = np.asarray(preview_image, dtype=np.uint8)
    st.session_state.profile = profile
    st.session_state.source_width = source_width
    st.session_state.source_height = source_height
    st.session_state.preview_width = preview_width
    st.session_state.preview_height = preview_height
    st.session_state.crs = crs
    st.session_state.transform = transform
    st.session_state.band_count = band_count
    st.session_state.dtypes = dtypes
    st.session_state.mask = np.zeros((preview_height, preview_width), dtype=np.uint8)
    st.session_state.undo_stack = []
    st.session_state.redo_stack = []
    st.session_state.canvas_revision = 0

# -------------------- Tools --------------------
with st.sidebar:
    st.divider()
    st.header("2. Alətlər")

    tool = st.radio("Alət", ["Brush", "Eraser", "Polygon"])
    brush_size = st.slider("Brush ölçüsü", 1, 100, 18)
    zoom = st.slider("Zoom", 50, 200, 100, 10)
    active_class = st.selectbox(
        "Sinif",
        list(range(1, 9)),
        format_func=lambda value: f"Class {value}",
    )
    alpha = st.slider("Rəng şəffaflığı", 20, 220, OVERLAY_ALPHA, 5)

    st.markdown(
        f"Sinif rəngi: <span style='display:inline-block;width:16px;height:16px;"
        f"background:rgb{PALETTE[active_class]};border:1px solid #777;"
        f"vertical-align:middle'></span>",
        unsafe_allow_html=True,
    )

    undo_col, redo_col = st.columns(2)
    with undo_col:
        if st.button("↶ Undo", use_container_width=True, disabled=not st.session_state.undo_stack):
            st.session_state.redo_stack.append(st.session_state.mask.copy())
            st.session_state.mask = st.session_state.undo_stack.pop()
            st.session_state.canvas_revision += 1
            st.rerun()

    with redo_col:
        if st.button("↷ Redo", use_container_width=True, disabled=not st.session_state.redo_stack):
            st.session_state.undo_stack.append(st.session_state.mask.copy())
            st.session_state.mask = st.session_state.redo_stack.pop()
            st.session_state.canvas_revision += 1
            st.rerun()

    if st.button("Bütün annotasiyanı sil", use_container_width=True):
        if push_mask(np.zeros_like(st.session_state.mask)):
            st.session_state.canvas_revision += 1
        st.rerun()

# -------------------- Build TIFF background --------------------
mask = st.session_state.mask
base_rgb = st.session_state.base_rgb
preview_width = st.session_state.preview_width
preview_height = st.session_state.preview_height

canvas_width = min(MAX_CANVAS_W, max(1, int(round(preview_width * zoom / 100))))
canvas_height = min(MAX_CANVAS_H, max(1, int(round(preview_height * zoom / 100))))

zoomed_base = np.asarray(
    Image.fromarray(base_rgb, mode="RGB").resize(
        (canvas_width, canvas_height), Image.Resampling.BILINEAR
    ),
    dtype=np.uint8,
)
zoomed_mask = resize_class_mask(mask, canvas_width, canvas_height)
canvas_background_rgb = overlay_on_tiff(zoomed_base, zoomed_mask, alpha)
canvas_background = Image.fromarray(canvas_background_rgb, mode="RGB")

if tool == "Brush":
    drawing_mode = "freedraw"
    stroke_rgb = PALETTE[active_class]
    stroke_color = "#%02x%02x%02x" % stroke_rgb
    fill_color = "rgba(0,0,0,0)"
    stroke_width = max(1, int(round(brush_size * zoom / 100)))
elif tool == "Eraser":
    drawing_mode = "freedraw"
    stroke_rgb = ERASER_COLOR
    stroke_color = "#%02x%02x%02x" % ERASER_COLOR
    fill_color = "rgba(0,0,0,0)"
    stroke_width = max(1, int(round(brush_size * zoom / 100)))
else:
    drawing_mode = "polygon"
    stroke_rgb = PALETTE[active_class]
    stroke_color = "#%02x%02x%02x" % stroke_rgb
    r, g, b = stroke_rgb
    fill_color = f"rgba({r},{g},{b},0.45)"
    stroke_width = 2

st.subheader("3. TIFF üzərində annotasiya")
st.caption(
    "Rəng yalnız çəkilən sahəyə tətbiq olunur. Rəngin altında TIFF görüntüsü görünür. "
    "Yeni obyekt əlavə etdikdə əvvəlki annotasiyalar saxlanılır."
)

canvas_result = st_canvas(
    fill_color=fill_color,
    stroke_width=stroke_width,
    stroke_color=stroke_color,
    background_image=canvas_background,
    update_streamlit=True,
    height=canvas_height,
    width=canvas_width,
    drawing_mode=drawing_mode,
    return_image_data=True,
    key=(
        f"tiff_canvas_{st.session_state.canvas_revision}_"
        f"{tool}_{zoom}_{active_class}_{alpha}"
    ),
)

# -------------------- Safely merge only current stroke --------------------
if canvas_result.image_data is not None:
    canvas_pixels = np.asarray(canvas_result.image_data, dtype=np.uint8)

    if (
        canvas_pixels.ndim == 3
        and canvas_pixels.shape[2] >= 3
        and canvas_pixels.shape[0] == canvas_background_rgb.shape[0]
        and canvas_pixels.shape[1] == canvas_background_rgb.shape[1]
    ):
        stroke_pixels_zoom = detect_stroke_pixels(
            canvas_pixels,
            canvas_background_rgb,
            stroke_rgb,
        )

        if stroke_pixels_zoom.any():
            stroke_pixels_preview = np.asarray(
                Image.fromarray(
                    (stroke_pixels_zoom.astype(np.uint8) * 255),
                    mode="L",
                ).resize(
                    (preview_width, preview_height),
                    Image.Resampling.NEAREST,
                ),
                dtype=np.uint8,
            ) > 0

            # Safety guard: reject suspiciously huge accidental fills.
            painted_fraction = float(stroke_pixels_preview.mean())
            if painted_fraction > 0.35:
                st.error(
                    "Çəkilmiş sahə görüntünün 35%-dən çoxunu tutur. "
                    "Təsadüfi tam-ekran rənglənməsinin qarşısını almaq üçün "
                    "bu əməliyyat qəbul edilmədi. Daha kiçik sahədə yenidən çək."
                )
            else:
                updated_mask = st.session_state.mask.copy()
                if tool == "Eraser":
                    updated_mask[stroke_pixels_preview] = 0
                else:
                    updated_mask[stroke_pixels_preview] = active_class

                if push_mask(updated_mask):
                    st.session_state.canvas_revision += 1
                    st.rerun()
    else:
        st.warning(
            "Canvas ölçüsü fon görüntüsü ilə uyğun deyil. "
            "Heç bir annotasiya tətbiq edilmədi."
        )

# -------------------- Preview and metadata --------------------
st.divider()
st.subheader("4. Nəticəyə baxış")
result_preview = overlay_on_tiff(
    base_rgb,
    st.session_state.mask,
    alpha,
)
st.image(
    result_preview,
    caption="Orijinal TIFF + yalnız annotasiya olunmuş sahələrin şəffaf rəngi",
    use_container_width=True,
)

classes_used = [int(x) for x in np.unique(st.session_state.mask) if x != 0]
c1, c2, c3 = st.columns(3)
c1.metric("Orijinal ölçü", f"{st.session_state.source_width} × {st.session_state.source_height}")
c2.metric("Band sayı", str(st.session_state.band_count))
c3.metric("İstifadə olunan siniflər", str(len(classes_used)))

with st.expander("TIFF metadata"):
    st.write({
        "Fayl": uploaded.name,
        "CRS": st.session_state.crs or "Mənbə TIFF-də CRS yoxdur",
        "Transform": st.session_state.transform,
        "Band sayı": st.session_state.band_count,
        "Data type": st.session_state.dtypes,
    })

# -------------------- Export --------------------
st.divider()
st.subheader("5. GeoTIFF export")
st.write(
    "Rəngli TIFF — orijinal görüntü ilə annotasiyaların birləşmiş nəticəsi. "
    "Şəffaf overlay — yalnız annotasiya rəngləri, qalan sahələr alpha=0."
)

try:
    annotated_bytes = export_annotated_rgb(
        st.session_state.source_path,
        st.session_state.mask,
    )
    overlay_bytes = export_overlay_rgba(
        st.session_state.mask,
        st.session_state.source_width,
        st.session_state.source_height,
        st.session_state.profile,
    )

    exp1, exp2 = st.columns(2)
    with exp1:
        st.download_button(
            "Rəngli TIFF-i yüklə",
            data=annotated_bytes,
            file_name=f"{Path(uploaded.name).stem}_annotated.tif",
            mime="image/tiff",
            use_container_width=True,
        )
    with exp2:
        st.download_button(
            "Şəffaf overlay TIFF-i yüklə",
            data=overlay_bytes,
            file_name=f"{Path(uploaded.name).stem}_overlay.tif",
            mime="image/tiff",
            use_container_width=True,
        )
except Exception as error:
    st.error(f"GeoTIFF export xətası: {error}")

if not st.session_state.crs:
    st.warning(
        "Mənbə TIFF-də CRS yoxdur. Export faylı mövcud transform məlumatını "
        "saxlayır, lakin mənbədə olmayan CRS avtomatik əlavə edilmir."
    )

st.caption(
    "Qeyd: V1 annotasiyanı ekranda göstərilən preview ölçüsündə aparır. "
    "Export zamanı maska original TIFF ölçüsünə nearest-neighbor ilə uyğunlaşdırılır. "
    "8-bit RGB TIFF-də annotasiya olunmayan piksellərin RGB dəyərləri saxlanılır."
)
