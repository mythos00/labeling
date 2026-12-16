from __future__ import annotations

import base64
import hashlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import rasterio
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from rasterio.enums import Resampling, ColorInterp
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from scipy.ndimage import gaussian_filter

st.set_page_config(page_title="Before / After TIFF Annotator", layout="wide")

_COMPONENT_DIR = Path(__file__).parent / "dual_canvas"
dual_canvas = components.declare_component(
    "dual_canvas_annotator", path=str(_COMPONENT_DIR)
)

PALETTE = {
    1: (255, 55, 55), 2: (45, 220, 85), 3: (45, 125, 255),
    4: (255, 205, 35), 5: (210, 70, 230), 6: (25, 210, 220),
    7: (255, 135, 35), 8: (235, 235, 235),
}
ALPHA = 105
MAX_SIDE = 1800
EPS = 1e-6
SCALES = (16, 32, 64)
MAX_SHIFT = 160


def to_rgb_preview(path: str, max_side: int = MAX_SIDE):
    with rasterio.open(path) as src:
        scale = min(max_side / max(src.width, src.height), 1.0)
        w, h = max(1, round(src.width * scale)), max(1, round(src.height * scale))
        indexes = [1, 2, 3] if src.count >= 3 else [1]
        data = src.read(indexes, out_shape=(len(indexes), h, w),
                        resampling=Resampling.bilinear).astype(np.float32)
        if len(indexes) == 1:
            a = data[0]
            lo, hi = np.nanpercentile(a, [2, 98])
            a = np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
            rgb = np.repeat(a[..., None], 3, axis=2)
        else:
            chans = []
            for band in data:
                if src.dtypes[0] == "uint8":
                    chans.append(np.clip(band, 0, 255).astype(np.uint8))
                else:
                    lo, hi = np.nanpercentile(band, [2, 98])
                    chans.append(np.clip((band - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8))
            rgb = np.stack(chans, axis=-1)
        return rgb, src.profile.copy(), (src.height, src.width), (h, w), src.transform, src.crs


def luminance(a):
    return .2126*a[..., 0] + .7152*a[..., 1] + .0722*a[..., 2]


def foliage(a):
    return (a[..., 1] - a[..., 2]) / (a[..., 1] + a[..., 2] + EPS)


def local_norm(x, sigma):
    m = gaussian_filter(x, sigma)
    d = x - m
    return d / (np.sqrt(gaussian_filter(d*d, sigma)) + 1e-3)


def corr_surface(a, b, max_shift):
    a = a - a.mean()
    b = b - b.mean()
    cc = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), s=a.shape)
    cc = np.fft.fftshift(cc) / (a.size * a.std() * b.std() + EPS)
    cy, cx = np.array(cc.shape)//2
    return cc[cy-max_shift:cy+max_shift+1, cx-max_shift:cx+max_shift+1]


def estimate_shift(a, b, max_shift=MAX_SHIFT):
    total, votes = None, []
    for channel in (luminance, foliage):
        ca, cb = channel(a), channel(b)
        for sigma in SCALES:
            na = local_norm(gaussian_filter(ca, sigma/3), sigma)
            nb = local_norm(gaussian_filter(cb, sigma/3), sigma)
            surf = corr_surface(na, nb, max_shift)
            iy, ix = np.unravel_index(np.argmax(surf), surf.shape)
            votes.append((iy-max_shift, ix-max_shift))
            total = surf.copy() if total is None else total + surf
    iy, ix = np.unravel_index(np.argmax(total), total.shape)
    dy, dx = int(iy-max_shift), int(ix-max_shift)
    peak = float(total[iy, ix] / len(votes))
    v = np.asarray(votes, dtype=float)
    spread = float(np.median(np.hypot(v[:, 0]-dy, v[:, 1]-dx)))
    return (dy, dx), peak, spread


def shift_image(arr, dy, dx):
    h, w = arr.shape[:2]
    out = np.zeros_like(arr)
    ys = slice(max(0, -dy), min(h, h-dy))
    yd = slice(max(0, dy), min(h, h+dy))
    xs = slice(max(0, -dx), min(w, w-dx))
    xd = slice(max(0, dx), min(w, w+dx))
    out[yd, xd] = arr[ys, xs]
    valid = np.zeros((h, w), bool)
    valid[yd, xd] = True
    return out, valid


def encode_png(rgb):
    bio = io.BytesIO()
    Image.fromarray(rgb).save(bio, format="PNG")
    return base64.b64encode(bio.getvalue()).decode("ascii")


def clean_profile(profile):
    p = profile.copy()
    for k in ("photometric", "interleave", "blockxsize", "blockysize",
              "predictor", "nbits", "nodata", "alpha"):
        p.pop(k, None)
    return p


def write_rgb_tiff(path, rgb, profile, transform):
    h, w = rgb.shape[:2]
    p = clean_profile(profile)
    p.update(driver="GTiff", width=w, height=h, count=3, dtype="uint8",
             transform=transform, compress="deflate", photometric="RGB",
             interleave="pixel", nodata=None)
    with rasterio.open(path, "w", **p) as dst:
        dst.write(np.moveaxis(rgb, -1, 0))
        dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)


def rasterize_strokes(strokes, h, w):
    # Stroke coordinates are normalized [0..1] in the common image frame.
    mask = np.zeros((h, w), dtype=np.uint8)
    from PIL import ImageDraw
    im = Image.fromarray(mask, mode="L")
    draw = ImageDraw.Draw(im)
    for s in strokes or []:
        pts = [(int(x*(w-1)), int(y*(h-1))) for x, y in s.get("points", [])]
        if not pts:
            continue
        width = max(1, int(float(s.get("size", 12)) * min(w, h) / 900))
        mode = s.get("mode", "brush")
        if mode == "polygon" and len(pts) >= 3:
            if s.get("erase"):
                draw.polygon(pts, fill=0)
            else:
                draw.polygon(pts, fill=int(s.get("class_id", 1)))
        elif len(pts) == 1:
            x, y = pts[0]
            draw.ellipse((x-width//2, y-width//2, x+width//2, y+width//2),
                         fill=0 if s.get("erase") else int(s.get("class_id", 1)))
        else:
            draw.line(pts, fill=0 if s.get("erase") else int(s.get("class_id", 1)),
                      width=width, joint="curve")
    return np.asarray(im, dtype=np.uint8)


def composite(rgb, mask):
    out = rgb.astype(np.float32).copy()
    a = ALPHA / 255.0
    for cid, color in PALETTE.items():
        sel = mask == cid
        if sel.any():
            out[sel] = out[sel]*(1-a) + np.asarray(color)*a
    return np.clip(out, 0, 255).astype(np.uint8)



def expand_crop_mask(mask_crop, full_shape, row_offset, col_offset):
    full = np.zeros(full_shape, dtype=np.uint8)
    h, w = mask_crop.shape
    H, W = full_shape
    r0, c0 = int(row_offset), int(col_offset)
    r1, c1 = min(H, r0+h), min(W, c0+w)
    if r1 > r0 and c1 > c0:
        full[r0:r1, c0:c1] = mask_crop[:r1-r0, :c1-c0]
    return full


def undo_alignment_shift(mask_aligned, dy, dx):
    h, w = mask_aligned.shape
    original = np.zeros_like(mask_aligned)
    src_r0, src_r1 = max(0, -dy), min(h, h-dy)
    src_c0, src_c1 = max(0, -dx), min(w, w-dx)
    dst_r0, dst_r1 = max(0, dy), min(h, h+dy)
    dst_c0, dst_c1 = max(0, dx), min(w, w+dx)
    if src_r1 > src_r0 and src_c1 > src_c0:
        original[src_r0:src_r1, src_c0:src_c1] = mask_aligned[dst_r0:dst_r1, dst_c0:dst_c1]
    return original


def resize_mask_to_source(mask_preview, source_path):
    with rasterio.open(source_path) as src:
        if mask_preview.shape == (src.height, src.width):
            return mask_preview.astype(np.uint8)
        im = Image.fromarray(mask_preview.astype(np.uint8), mode="L")
        return np.asarray(im.resize((src.width, src.height), Image.Resampling.NEAREST), dtype=np.uint8)


def export_annotated_original(source_path, mask_full, output_path):
    with rasterio.open(source_path) as src:
        data = src.read()
        if mask_full.shape != (src.height, src.width):
            raise ValueError(f"Maska {mask_full.shape}, TIFF {(src.height, src.width)}")
        profile = src.profile.copy()
        tags = src.tags()
        band_tags = [src.tags(i) for i in range(1, src.count+1)]
        descriptions = src.descriptions
        colorinterp = src.colorinterp
        if src.count >= 3:
            dtype = np.dtype(src.dtypes[0])
            if np.issubdtype(dtype, np.integer):
                info = np.iinfo(dtype); lo, hi = float(info.min), float(info.max)
            else:
                lo, hi = 0.0, 1.0
            alpha = ALPHA / 255.0
            for cid, color in PALETTE.items():
                selected = mask_full == cid
                if not selected.any(): continue
                for bi in range(3):
                    cv = float(color[bi]) / 255.0
                    if np.issubdtype(dtype, np.integer): cv = lo + cv*(hi-lo)
                    original = data[bi, selected].astype(np.float64)
                    data[bi, selected] = np.clip(original*(1-alpha)+cv*alpha, lo, hi).astype(dtype)
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(data)
            if tags: dst.update_tags(**tags)
            for i, bt in enumerate(band_tags, 1):
                if bt: dst.update_tags(i, **bt)
            for i, desc in enumerate(descriptions, 1):
                if desc: dst.set_band_description(i, desc)
            try: dst.colorinterp = colorinterp
            except Exception: pass


def export_label_mask(source_path, mask_full, output_path):
    with rasterio.open(source_path) as src:
        profile = src.profile.copy()
        profile.update(driver="GTiff", count=1, dtype="uint8", nodata=0)
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(mask_full.astype(np.uint8), 1)
            tags = src.tags()
            if tags: dst.update_tags(**tags)


st.title("Before / After — TIFF Annotator")
st.caption("Auto Align • ortaq Zoom • sinxron annotasiya • canlı mouse göstəricisi")

with st.sidebar:
    st.header("1. TIFF faylları")
    before_file = st.file_uploader("BEFORE TIFF", type=["tif", "tiff"], key="before_file")
    after_file = st.file_uploader("AFTER TIFF", type=["tif", "tiff"], key="after_file")
    st.divider()
    st.header("2. Annotasiya")
    tool = st.selectbox("Alət", ["Brush", "Eraser", "Polygon"])
    class_id = st.selectbox("Sinif", list(PALETTE), format_func=lambda x: f"Class {x}")
    brush_size = st.slider("Brush ölçüsü", 1, 80, 14)
    zoom = st.slider("Ortaq Zoom", 25, 200, 35, 5)
    auto_align = st.checkbox("Auto Align (ilk yükləmədə)", value=True)
    run_align = st.button("Alignment-i yenidən hesabla", use_container_width=True)

if not before_file or not after_file:
    st.info("Başlamaq üçün həm BEFORE, həm də AFTER TIFF faylını yüklə.")
    st.stop()

before_bytes = before_file.getvalue()
after_bytes = after_file.getvalue()
before_digest = hashlib.sha256(before_bytes).hexdigest()
after_digest = hashlib.sha256(after_bytes).hexdigest()
sig = (before_file.name, before_digest, after_file.name, after_digest)

if st.session_state.get("pair_sig") != sig:
    st.session_state["strokes"] = []
    st.session_state["history"] = []
    st.session_state["redo"] = []
    st.session_state.pop("dual_canvas_result", None)

st.session_state.before_file_name = before_file.name
st.session_state.after_file_name = after_file.name
if st.session_state.get("pair_sig") != sig or run_align:
    tmp_paths = []
    for f in (before_file, after_file):
        suffix = Path(f.name).suffix or ".tif"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as t:
            t.write(before_bytes if f is before_file else after_bytes)
            tmp_paths.append(t.name)
    try:
        before_rgb, before_profile, before_shape, before_preview_shape, before_tf, before_crs = to_rgb_preview(tmp_paths[0])
        after_rgb, after_profile, after_shape, after_preview_shape, after_tf, after_crs = to_rgb_preview(tmp_paths[1])
        if before_rgb.shape != after_rgb.shape:
            st.error("BEFORE və AFTER preview ölçüləri fərqlidir. Eyni piksel gridinə gətirilməlidir.")
            st.stop()
        if before_crs != after_crs:
            st.error("BEFORE və AFTER CRS fərqlidir. Əvvəlcə eyni CRS-ə reprojection lazımdır.")
            st.stop()
        if before_tf != after_tf:
            st.warning("Geotransform-lar fərqlidir. Bu V1 alignment-i eyni ölçülü, eyni gridli TIFF-lər üçün nəzərdə tutulub.")
        if auto_align:
            # Estimate on preview. Shift search radius and smoothing scales are reduced
            # in proportion to preview downsampling.
            full_w = before_shape[1]
            ratio = before_rgb.shape[1] / full_w
            max_shift = max(8, int(MAX_SHIFT * ratio))
            scales = tuple(max(2, int(s * ratio)) for s in SCALES)
            # local estimate with preview-adapted scales
            total, votes = None, []
            for channel in (luminance, foliage):
                ca, cb = channel(before_rgb.astype(np.float32)/255), channel(after_rgb.astype(np.float32)/255)
                for sigma in scales:
                    na = local_norm(gaussian_filter(ca, max(1, sigma/3)), max(1, sigma))
                    nb = local_norm(gaussian_filter(cb, max(1, sigma/3)), max(1, sigma))
                    surf = corr_surface(na, nb, max_shift)
                    iy, ix = np.unravel_index(np.argmax(surf), surf.shape)
                    votes.append((iy-max_shift, ix-max_shift))
                    total = surf.copy() if total is None else total + surf
            iy, ix = np.unravel_index(np.argmax(total), total.shape)
            dy_p, dx_p = int(iy-max_shift), int(ix-max_shift)
            peak = float(total[iy, ix]/len(votes))
            vv = np.asarray(votes, float)
            spread = float(np.median(np.hypot(vv[:,0]-dy_p, vv[:,1]-dx_p)))
        else:
            dy_p, dx_p, peak, spread = 0, 0, 0.0, 0.0
        aligned_after, valid = shift_image(after_rgb, dy_p, dx_p)
        common = valid
        ys, xs = np.where(common)
        if len(ys) == 0:
            st.error("AFTER və BEFORE arasında ortaq sahə tapılmadı.")
            st.stop()
        margin = 2
        r0, r1 = max(0, ys.min()+margin), min(common.shape[0], ys.max()+1-margin)
        c0, c1 = max(0, xs.min()+margin), min(common.shape[1], xs.max()+1-margin)
        before_crop = before_rgb[r0:r1, c0:c1]
        after_crop = aligned_after[r0:r1, c0:c1]
        # Both exported previews use the BEFORE grid. Account for preview scale and crop.
        full_h, full_w = before_shape
        preview_h, preview_w = before_rgb.shape[:2]
        preview_to_source = Affine.scale(full_w / preview_w, full_h / preview_h)
        common_preview_transform = before_tf * preview_to_source * Affine.translation(c0, r0)
        before_export_profile = before_profile.copy()
        after_export_profile = after_profile.copy()
        before_export_profile.update(transform=common_preview_transform, crs=before_crs)
        after_export_profile.update(transform=common_preview_transform, crs=before_crs)
        st.session_state.update({
            "pair_sig": sig, "before_rgb": before_crop, "after_rgb": after_crop,
            "before_profile": before_export_profile, "after_profile": after_export_profile,
            "before_shape": before_shape, "after_shape": after_shape,
            "before_tf": before_tf, "before_crs": before_crs,
            "shift_preview": (dy_p, dx_p), "peak": peak, "spread": spread,
            "quality": "good" if spread <= 6 and peak >= .15 else ("fair" if spread <= 20 and peak >= .08 else "POOR"),
            "crop": (r0, c0), "full_preview_shape": before_rgb.shape[:2],
            "strokes": [], "history": [], "redo": [],
            "tmp_paths": tmp_paths
        })
    except Exception as e:
        for p in tmp_paths:
            Path(p).unlink(missing_ok=True)
        st.exception(e)
        st.stop()

if "strokes" not in st.session_state:
    st.session_state.strokes = []

dy, dx = st.session_state.shift_preview
st.info(
    f"Alignment: dy={dy}px, dx={dx}px · peak={st.session_state.peak:.3f} · "
    f"spread={st.session_state.spread:.1f}px · quality={st.session_state.quality}"
)
if st.session_state.quality == "POOR":
    st.warning("Alignment etibarlılığı zəifdir. Crown-level analizdən əvvəl görüntüləri vizual yoxla və lazım olsa manual düzəliş et.")

before_rgb = st.session_state.before_rgb
after_rgb = st.session_state.after_rgb
h, w = before_rgb.shape[:2]
if after_rgb.shape[:2] != (h, w):
    st.error("Daxili xəta: uyğunlaşdırılmış görüntülərin ölçüləri eyni deyil.")
    st.stop()

before_png = encode_png(before_rgb)
after_png = encode_png(after_rgb)

component_result = dual_canvas(
    before_image=before_png,
    after_image=after_png,
    strokes=st.session_state.strokes,
    pair_key=f"{before_digest}:{after_digest}",
    zoom=zoom,
    tool=tool.lower(),
    class_id=int(class_id),
    brush_size=int(brush_size),
    palette={str(k): list(v) for k, v in PALETTE.items()},
    height=760,
    key=f"dual_canvas_{before_digest[:12]}_{after_digest[:12]}",
    default=None,
)

if isinstance(component_result, dict) and "strokes" in component_result:
    new_strokes = component_result["strokes"]
    if new_strokes != st.session_state.strokes:
        st.session_state.history.append(st.session_state.strokes)
        st.session_state.redo = []
        st.session_state.strokes = new_strokes
        st.rerun()

c1, c2 = st.columns(2)
with c1:
    if st.button("↶ Undo", use_container_width=True, disabled=not st.session_state.history):
        st.session_state.redo.append(st.session_state.strokes)
        st.session_state.strokes = st.session_state.history.pop()
        st.rerun()
with c2:
    if st.button("↷ Redo", use_container_width=True, disabled=not st.session_state.redo):
        st.session_state.history.append(st.session_state.strokes)
        st.session_state.strokes = st.session_state.redo.pop()
        st.rerun()

mask_crop = rasterize_strokes(st.session_state.strokes, h, w)
crop_r0, crop_c0 = st.session_state.crop
full_preview_shape = st.session_state.full_preview_shape
before_mask_preview = expand_crop_mask(mask_crop, full_preview_shape, crop_r0, crop_c0)

dy, dx = st.session_state.shift_preview
after_mask_preview = undo_alignment_shift(before_mask_preview, dy, dx)

before_source_path, after_source_path = st.session_state.tmp_paths
before_mask_full = resize_mask_to_source(before_mask_preview, before_source_path)
after_mask_full = resize_mask_to_source(after_mask_preview, after_source_path)

before_result = composite(before_rgb, mask_crop)
after_result = composite(after_rgb, mask_crop)

st.subheader("Nəticə")
p1, p2 = st.columns(2)
with p1:
    st.image(before_result, caption="BEFORE — aligned/crop annotasiya preview", use_container_width=True)
with p2:
    st.image(after_result, caption="AFTER — aligned/crop annotasiya preview", use_container_width=True)

# Orijinal görüntüləri ayrıca göstər; annotasiya maskası ilkin koordinatlara qaytarılıb.
original_before_rgb, *_ = to_rgb_preview(before_source_path)
original_after_rgb, *_ = to_rgb_preview(after_source_path)

def mask_for_preview(mask_full, preview_shape):
    ph, pw = preview_shape
    if mask_full.shape == (ph, pw):
        return mask_full
    return np.asarray(
        Image.fromarray(mask_full.astype(np.uint8), mode="L").resize(
            (pw, ph), Image.Resampling.NEAREST
        ),
        dtype=np.uint8
    )

original_before_mask_preview = mask_for_preview(before_mask_full, original_before_rgb.shape[:2])
original_after_mask_preview = mask_for_preview(after_mask_full, original_after_rgb.shape[:2])
original_before_result = composite(original_before_rgb, original_before_mask_preview)
original_after_result = composite(original_after_rgb, original_after_mask_preview)

st.subheader("Orijinal görüntülərdə annotasiya preview")
o1, o2 = st.columns(2)
with o1:
    st.image(original_before_result, caption="ORIGINAL BEFORE — annotasiyalı preview", use_container_width=True)
with o2:
    st.image(original_after_result, caption="ORIGINAL AFTER — annotasiyalı preview", use_container_width=True)

st.subheader("Export")
import tempfile as _tempfile
def _temp_tif():
    f = _tempfile.NamedTemporaryFile(delete=False, suffix=".tif")
    f.close()
    return f.name

b_ann, a_ann, b_lab, a_lab = [_temp_tif() for _ in range(4)]
try:
    export_annotated_original(before_source_path, before_mask_full, b_ann)
    export_annotated_original(after_source_path, after_mask_full, a_ann)
    export_label_mask(before_source_path, before_mask_full, b_lab)
    export_label_mask(after_source_path, after_mask_full, a_lab)

    bn = Path(st.session_state.before_file_name)
    an = Path(st.session_state.after_file_name)
    e1, e2 = st.columns(2)
    with e1:
        st.download_button("BEFORE annotated — original TIFF", Path(b_ann).read_bytes(),
                           f"{bn.stem}_annotated{bn.suffix or '.tif'}", "image/tiff", use_container_width=True)
        st.download_button("BEFORE LABEL mask", Path(b_lab).read_bytes(),
                           f"{bn.stem}_LABEL{bn.suffix or '.tif'}", "image/tiff", use_container_width=True)
    with e2:
        st.download_button("AFTER annotated — original TIFF", Path(a_ann).read_bytes(),
                           f"{an.stem}_annotated{an.suffix or '.tif'}", "image/tiff", use_container_width=True)
        st.download_button("AFTER LABEL mask", Path(a_lab).read_bytes(),
                           f"{an.stem}_LABEL{an.suffix or '.tif'}", "image/tiff", use_container_width=True)
except Exception as export_error:
    st.error(f"Export xətası: {export_error}")

st.caption("Export orijinal TIFF-in tam ölçüsündə hazırlanır. Ölçü, band sayı, dtype, CRS, GeoTransform, NoData və raster profili qorunur. Annotasiya olunmayan piksel dəyərləri dəyişdirilmir.")
