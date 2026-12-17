from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import streamlit.components.v1 as st_components


def _configure_keras_backend() -> str:
    """Select a working Keras 3 backend before importing keras."""
    if "KERAS_BACKEND" in os.environ:
        return os.environ["KERAS_BACKEND"]
    try:
        import tensorflow as tf  # noqa: F401
        from tensorflow.python.eager import context  # noqa: F401

        return "tensorflow"
    except Exception:
        os.environ["KERAS_BACKEND"] = "torch"
        return "torch"


ACTIVE_BACKEND = _configure_keras_backend()

import keras  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
CANVAS_COMPONENT_DIR = APP_DIR / "components" / "drawing_canvas"

MODEL_CONFIGS = {
    "Digits (0–9)": {
        "path": APP_DIR / "my_custom_cnn_model.keras",
        "num_classes": 10,
        "class_desc": "0–9 (10 classes)",
        "item_noun": "Digit",
        "multi_noun": "Number",
        "single_placeholder": "Draw a digit (0–9) here",
        "multi_placeholder": "Draw a number (e.g., 25 or 104)",
        "labels": [str(i) for i in range(10)],
    },
    "Alphabets (A–Z)": {
        "path": APP_DIR / "my_emnist_az_model.keras",
        "num_classes": 26,
        "class_desc": "A–Z (26 classes)",
        "item_noun": "Letter",
        "multi_noun": "Word / Text",
        "single_placeholder": "Draw a letter (A–Z) here",
        "multi_placeholder": "Draw a word (e.g., CAT or HELLO)",
        "labels": [chr(65 + i) for i in range(26)],
    },
}

_drawing_canvas = st_components.declare_component(
    "drawing_canvas",
    path=str(CANVAS_COMPONENT_DIR),
)

st.set_page_config(
    page_title="Handwritten Character & Word Recognizer",
    page_icon="✍️",
    layout="wide",
)


@st.cache_resource
def load_cnn_model(model_path: str):
    """Load a Keras model without compiling to avoid JIT C++ compiler issues."""
    return keras.models.load_model(model_path, compile=False)


def decode_data_url(data_url: str) -> Image.Image:
    """Decode a base64 PNG data URL returned by the canvas component."""
    _, encoded = data_url.split(",", 1)
    raw = base64.b64decode(encoded)
    return Image.open(io.BytesIO(raw))


def _flatten_transparency(image: Image.Image) -> Image.Image:
    """Composite transparent images against white or black depending on ink brightness."""
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        alpha = np.array(rgba.getchannel("A"))
        rgb = np.array(rgba.convert("RGB"))
        opaque_mask = alpha > 10
        mean_lum = float(rgb[opaque_mask].mean()) if np.any(opaque_mask) else 0.0
        bg_color = (255, 255, 255) if mean_lum < 128 else (0, 0, 0)
        background = Image.new("RGBA", rgba.size, (*bg_color, 255))
        return Image.alpha_composite(background, rgba)
    return image


def normalize_uploaded_image(
    image: Image.Image,
    invert_mode: str,
    remove_ruled_lines: bool = True,
) -> Image.Image:
    """Normalize uploaded photos or drawings into clean white-on-black grayscale.

    Handles uneven shadows via morphological background subtraction and optionally
    suppresses ruled notebook lines / border-touching margin lines.
    """
    image = _flatten_transparency(image)
    gray = image.convert("L")
    gray_u8 = np.array(gray, dtype=np.uint8)
    h, w = gray_u8.shape

    border = np.concatenate([gray_u8[0, :], gray_u8[-1, :], gray_u8[:, 0], gray_u8[:, -1]])
    border_med = float(np.median(border))

    # Check if background has uneven lighting / shadows (real camera photo vs clean digital)
    border_iqr = float(np.percentile(border, 75) - np.percentile(border, 25))
    near_border_frac = float(np.mean(np.abs(gray_u8.astype(np.float32) - border_med) <= 12.0))
    is_uneven_photo = border_iqr > 10.0 or near_border_frac < 0.65

    k = max(15, (min(h, w) // 14) | 1)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    if invert_mode == "Force invert (dark ink on light background)":
        dark_on_light = True
    elif invert_mode == "No invert (white ink on black background)":
        dark_on_light = False
    elif not is_uneven_photo:
        dark_on_light = border_med > 127.0
    else:
        # On shadowed paper, border median can dip below 127; check whole-frame paper tone & stroke polarity
        d_dark = cv2.subtract(cv2.morphologyEx(gray_u8, cv2.MORPH_CLOSE, bg_kernel), gray_u8)
        d_light = cv2.subtract(gray_u8, cv2.morphologyEx(gray_u8, cv2.MORPH_OPEN, bg_kernel))
        dark_on_light = (
            float(np.percentile(gray_u8, 60)) > 115.0
            or float(np.percentile(d_dark, 99.5)) >= float(np.percentile(d_light, 99.5))
        )

    if not is_uneven_photo:
        out = ImageOps.invert(gray) if dark_on_light else gray
        out_arr = np.array(out, dtype=np.uint8)
        bg_p20 = float(np.percentile(out_arr, 20))
        if bg_p20 <= 8.0:
            return out
        # Uniform grey-paper photo: subtract flat background & contrast-stretch ink
        shifted = np.clip(out_arr.astype(np.float32) - bg_p20, 0, 255).astype(np.uint8)
        _, thresh_u = cv2.threshold(shifted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg_u = np.where(thresh_u > 0, shifted, 0)
        if np.any(fg_u > 0):
            p98_u = float(np.percentile(fg_u[fg_u > 0], 98))
            norm_u = np.clip((fg_u.astype(np.float32) / max(1.0, p98_u)) * 255.0, 0, 255).astype(np.uint8)
        else:
            norm_u = fg_u.astype(np.uint8)
        if float(np.mean(norm_u > 0)) < 0.08:
            norm_u = cv2.dilate(norm_u, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        return Image.fromarray(norm_u, mode="L")

    # 1. Estimate smooth local background to eliminate shadows and lighting gradients
    if dark_on_light:
        bg = cv2.morphologyEx(gray_u8, cv2.MORPH_CLOSE, bg_kernel)
        diff = cv2.subtract(bg, gray_u8)
    else:
        bg = cv2.morphologyEx(gray_u8, cv2.MORPH_OPEN, bg_kernel)
        diff = cv2.subtract(gray_u8, bg)

    if int(diff.max()) < 15:
        return Image.fromarray(diff, mode="L")

    # 2. Otsu segmentation on illumination-normalized foreground
    _, thresh = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 3. Remove long ruled horizontal lines and border-touching margin lines
    if remove_ruled_lines:
        line_mask = np.zeros_like(thresh)
        lines_h = cv2.HoughLinesP(
            thresh,
            1,
            np.pi / 180,
            threshold=max(35, w // 5),
            minLineLength=max(40, int(w * 0.25)),
            maxLineGap=20,
        )
        if lines_h is not None:
            for x1, y1, x2, y2 in lines_h.reshape(-1, 4):
                dx, dy = abs(int(x2) - int(x1)), abs(int(y2) - int(y1))
                if dx > 0 and dy / dx < 0.22:
                    cv2.line(line_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 3)

        lines_v = cv2.HoughLinesP(
            thresh,
            1,
            np.pi / 180,
            threshold=max(25, h // 5),
            minLineLength=max(30, int(h * 0.25)),
            maxLineGap=20,
        )
        if lines_v is not None:
            for x1, y1, x2, y2 in lines_v.reshape(-1, 4):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                dx, dy = abs(x2 - x1), abs(y2 - y1)
                if dy > 0 and dx / dy < 0.22:
                    touches_edge = min(y1, y2) <= 10 or max(y1, y2) >= h - 10
                    spans_most = dy >= int(h * 0.70)
                    if touches_edge or spans_most:
                        cv2.line(line_mask, (x1, y1), (x2, y2), 255, 3)

        thresh = cv2.bitwise_and(thresh, cv2.bitwise_not(line_mask))
        thresh = cv2.morphologyEx(
            thresh, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7))
        )

    fg = np.where(thresh > 0, diff, 0)
    if np.any(fg > 0):
        p98 = float(np.percentile(fg[fg > 0], 98))
        norm = np.clip((fg.astype(np.float32) / max(1.0, p98)) * 255.0, 0, 255).astype(
            np.uint8
        )
    else:
        norm = fg.astype(np.uint8)

    # Gently thicken thin pen strokes so they survive 20x20 MNIST/EMNIST downscaling
    fg_ratio = float(np.mean(norm > 0))
    if fg_ratio < 0.08:
        norm = cv2.dilate(norm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    return Image.fromarray(norm, mode="L")


def preprocess_character(
    gray_image: Image.Image,
    center_mnist: bool = True,
) -> tuple[np.ndarray | None, Image.Image | None]:
    """Preprocess a grayscale white-on-black character image into (1, 28, 28, 1)."""
    gray = gray_image.convert("L")
    arr = np.array(gray, dtype=np.float32)

    if arr.max() < 15.0 or int(np.sum(arr > 25.0)) < 5:
        return None, None

    if not center_mnist:
        resized = gray.resize((28, 28), Image.Resampling.LANCZOS)
        norm = np.array(resized, dtype=np.float32) / 255.0
        return norm.reshape(1, 28, 28, 1), resized

    # Crop tight bounding box around ink
    fg_mask = arr > 20.0
    ys, xs = np.where(fg_mask)
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1

    cropped = Image.fromarray(arr[y_min:y_max, x_min:x_max].astype(np.uint8), mode="L")
    h, w = y_max - y_min, x_max - x_min

    # Scale longest side to 20px (standard MNIST/EMNIST normalization)
    if h >= w:
        new_h = 20
        new_w = max(1, int(round((w / h) * 20)))
    else:
        new_w = 20
        new_h = max(1, int(round((h / w) * 20)))

    char_20 = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
    char_arr = np.array(char_20, dtype=np.float32)

    # Place into 28x28 canvas aligned by center of mass
    canvas_28 = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas_28[top : top + new_h, left : left + new_w] = char_arr

    total_mass = float(canvas_28.sum())
    if total_mass > 0:
        grid_y, grid_x = np.indices((28, 28))
        cy = float((grid_y * canvas_28).sum() / total_mass)
        cx = float((grid_x * canvas_28).sum() / total_mass)
        shift_y = int(round(13.5 - cy))
        shift_x = int(round(13.5 - cx))

        shifted = np.zeros((28, 28), dtype=np.float32)
        src_y0 = max(0, -shift_y)
        src_y1 = min(28, 28 - shift_y)
        src_x0 = max(0, -shift_x)
        src_x1 = min(28, 28 - shift_x)

        dst_y0 = max(0, shift_y)
        dst_y1 = dst_y0 + (src_y1 - src_y0)
        dst_x0 = max(0, shift_x)
        dst_x1 = dst_x0 + (src_x1 - src_x0)

        if src_y1 > src_y0 and src_x1 > src_x0:
            shifted[dst_y0:dst_y1, dst_x0:dst_x1] = canvas_28[
                src_y0:src_y1, src_x0:src_x1
            ]
            canvas_28 = shifted

    preview = Image.fromarray(np.clip(canvas_28, 0, 255).astype(np.uint8), mode="L")
    model_input = (canvas_28 / 255.0).astype(np.float32).reshape(1, 28, 28, 1)
    return model_input, preview


def _should_merge_boxes(
    b1: tuple[int, int, int, int],
    b2: tuple[int, int, int, int],
) -> bool:
    """Return True if two boxes are stacked parts of the same character (e.g. 'i'/'j' dot or split stroke)."""
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2

    overlap_x = min(x1 + w1, x2 + w2) - max(x1, x2)
    min_w = min(w1, w2)
    gap_y = max(y1, y2) - min(y1 + h1, y2 + h2)
    max_gap_y = max(10, int(0.25 * max(h1, h2)))
    if min_w > 0 and (overlap_x / min_w) >= 0.45 and gap_y <= max_gap_y:
        return True

    # Handle small dot/accent directly above a taller stem (e.g. lowercase 'i' or 'j')
    if (w1 * h1) <= (w2 * h2):
        sx, sy, sw, sh = b1
        tx, ty, tw, th = b2
    else:
        sx, sy, sw, sh = b2
        tx, ty, tw, th = b1

    if sh <= 0.45 * th and (sy + sh) <= (ty + int(0.35 * th)):
        dot_gap_y = ty - (sy + sh)
        cx_small = sx + sw / 2.0
        x_margin = max(10.0, 0.5 * tw)
        if dot_gap_y <= max(18, int(0.65 * th)) and (tx - x_margin) <= cx_small <= (tx + tw + x_margin):
            return True

    return False


def _merge_stacked_groups(
    items: list[tuple[tuple[int, int, int, int], list[int]]],
) -> list[tuple[tuple[int, int, int, int], list[int]]]:
    """Merge vertically stacked contour groups belonging to the same character."""
    merged = list(items)
    changed = True
    while changed:
        changed = False
        next_items: list[tuple[tuple[int, int, int, int], list[int]]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            box_i, cids_i = merged[i]
            x1, y1, w1, h1 = box_i
            cids = list(cids_i)
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                box_j, cids_j = merged[j]
                if _should_merge_boxes((x1, y1, w1, h1), box_j):
                    x2, y2, w2, h2 = box_j
                    nx0 = min(x1, x2)
                    ny0 = min(y1, y2)
                    nx1 = max(x1 + w1, x2 + w2)
                    ny1 = max(y1 + h1, y2 + h2)
                    x1, y1, w1, h1 = nx0, ny0, nx1 - nx0, ny1 - ny0
                    cids.extend(cids_j)
                    used[j] = True
                    changed = True
            next_items.append(((x1, y1, w1, h1), cids))
            used[i] = True
        merged = next_items
    return merged


def segment_multi_characters(
    gray_image: Image.Image,
    min_contour_area: int = 35,
    center_mnist: bool = True,
) -> tuple[list[dict], Image.Image]:
    """Detect separate characters left-to-right with cv2.findContours and prepare 28x28 crops."""
    gray_arr = np.array(gray_image.convert("L"), dtype=np.uint8)
    img_h, img_w = gray_arr.shape

    baseline = int(np.percentile(gray_arr, 15))
    cleaned = np.clip(gray_arr.astype(np.int16) - baseline, 0, 255).astype(np.uint8)
    _, thresh = cv2.threshold(cleaned, 30, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    min_h = max(10, int(img_h * 0.06))
    min_w = 3

    # Keep small dots above stems (e.g. 'i'/'j' dot) even if slightly shorter than min_h
    dot_min_area = max(12, min_contour_area // 3)
    raw_items: list[tuple[tuple[int, int, int, int], list[int]]] = []
    for cid, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        if area < dot_min_area and (w * h) < (dot_min_area * 2):
            continue
        if h < min_h and area < min_contour_area:
            continue
        if w < min_w:
            continue
        raw_items.append(((x, y, w, h), [cid]))

    merged_items = _merge_stacked_groups(raw_items)
    # After merging dots into stems, drop any unmerged tiny dots that stayed below min_h
    filtered_items = [
        (box, cids)
        for box, cids in merged_items
        if box[3] >= min_h and (box[2] * box[3]) >= min_contour_area
    ]
    filtered_items.sort(key=lambda item: (item[0][0], item[0][1]))

    annotated = cv2.cvtColor(gray_arr, cv2.COLOR_GRAY2RGB)
    segments: list[dict] = []

    for idx, ((x, y, w, h), cids) in enumerate(filtered_items, start=1):
        pad = 2
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(img_w, x + w + pad)
        y1 = min(img_h, y + h + pad)

        # Mask out neighboring overlapping characters using only this character's contours
        local_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        for cid in cids:
            cv2.drawContours(
                local_mask,
                contours,
                cid,
                255,
                thickness=cv2.FILLED,
                offset=(-x0, -y0),
            )
        local_mask = cv2.dilate(
            local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        isolated_crop = np.where(local_mask > 0, cleaned[y0:y1, x0:x1], 0)

        crop_pil = Image.fromarray(isolated_crop, mode="L")
        model_input, preview_28 = preprocess_character(
            crop_pil, center_mnist=center_mnist
        )
        if model_input is None or preview_28 is None:
            continue

        cv2.rectangle(annotated, (x, y), (x + w, y + h), (59, 130, 246), 2)
        label_y = max(16, y - 6)
        cv2.putText(
            annotated,
            f"#{idx}",
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (34, 197, 94),
            1,
            cv2.LINE_AA,
        )

        segments.append(
            {
                "index": idx,
                "bbox": (x, y, w, h),
                "model_input": model_input,
                "preview": preview_28,
            }
        )

    return segments, Image.fromarray(annotated)


def predict_batch(model, batch_inputs: np.ndarray) -> np.ndarray:
    """Run an eager forward pass for a batch (N, 28, 28, 1) -> (N, C)."""
    outputs = model(batch_inputs, training=False)
    return np.asarray(keras.ops.convert_to_numpy(outputs), dtype=np.float32)


def render_single_prediction(
    probs: np.ndarray,
    preview_28: Image.Image,
    labels: list[str],
    item_noun: str,
) -> None:
    """Display single-character prediction, confidence metrics, 28x28 preview, and chart."""
    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])
    top_label = labels[top_idx]
    top_conf = float(probs[top_idx]) * 100.0
    runner_idx = int(order[1])
    runner_label = labels[runner_idx]
    runner_conf = float(probs[runner_idx]) * 100.0

    col_preview, col_metrics = st.columns([1, 2])
    with col_preview:
        st.caption("CNN Input (28×28)")
        upscaled = preview_28.resize((140, 140), Image.Resampling.NEAREST)
        st.image(upscaled, width=140)

    with col_metrics:
        st.metric(
            label=f"Predicted {item_noun}",
            value=top_label,
            delta=f"{top_conf:.2f}% confidence",
        )
        st.caption(f"Runner-up: **{runner_label}** ({runner_conf:.2f}%)")

    st.subheader(f"Class Probabilities ({labels[0]}–{labels[-1]})")
    st.bar_chart({labels[i]: float(probs[i]) for i in range(len(labels))})

    with st.expander("Detailed Probability Table"):
        rows = [
            {
                item_noun: labels[i],
                "Probability (%)": round(float(probs[i]) * 100.0, 4),
            }
            for i in order
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)


def render_multi_prediction(
    segments: list[dict],
    probs_batch: np.ndarray,
    annotated_img: Image.Image,
    labels: list[str],
    multi_noun: str,
) -> None:
    """Display combined multi-character prediction, bounding-box view, and cropped previews."""
    predicted_chars = [labels[int(np.argmax(p))] for p in probs_batch]
    confidences = [float(np.max(p)) * 100.0 for p in probs_batch]
    combined_text = "".join(predicted_chars)
    avg_conf = float(np.mean(confidences))
    min_conf = float(np.min(confidences))

    m1, m2, m3 = st.columns(3)
    m1.metric(f"Predicted {multi_noun}", combined_text)
    m2.metric("Characters Detected", str(len(segments)))
    m3.metric("Avg Confidence", f"{avg_conf:.1f}%", delta=f"min {min_conf:.1f}%")

    st.caption("Detected Bounding Boxes (left → right)")
    st.image(annotated_img, use_container_width=True)

    st.subheader("Individual Cropped Characters (28×28)")
    per_row = min(5, len(segments))
    for start in range(0, len(segments), per_row):
        row_cols = st.columns(per_row)
        for col, seg, pred, conf in zip(
            row_cols,
            segments[start : start + per_row],
            predicted_chars[start : start + per_row],
            confidences[start : start + per_row],
        ):
            with col:
                upscaled = seg["preview"].resize((96, 96), Image.Resampling.NEAREST)
                st.image(upscaled, width=96)
                st.markdown(f"**#{seg['index']} → `{pred}`**")
                st.caption(f"{conf:.1f}% conf")

    with st.expander("Per-Character Breakdown"):
        rows = []
        for seg, probs in zip(segments, probs_batch):
            order = np.argsort(probs)[::-1]
            rows.append(
                {
                    "Order": f"#{seg['index']}",
                    "Predicted": labels[int(order[0])],
                    "Confidence (%)": round(float(probs[order[0]]) * 100.0, 2),
                    "Runner-up": f"{labels[int(order[1])]} ({float(probs[order[1]]) * 100.0:.1f}%)",
                    "Box (x, y, w, h)": str(seg["bbox"]),
                }
            )
        st.dataframe(rows, use_container_width=True, hide_index=True)


def main() -> None:
    st.title("✍️ Handwritten Character & Word Recognition")

    with st.sidebar:
        st.header("Model Selection")
        model_mode = st.radio(
            "Model Mode",
            options=list(MODEL_CONFIGS.keys()),
            help="Switch between Digits (0–9) and EMNIST Alphabets (A–Z).",
        )
        cfg = MODEL_CONFIGS[model_mode]
        model_path: Path = cfg["path"]

        st.divider()
        st.header("Settings")

    if not model_path.exists():
        st.error(
            f"Model file not found at `{model_path}`. "
            f"Place `{model_path.name}` in the same folder as `app.py`."
        )
        st.stop()

    input_mode = st.radio(
        "Input Mode",
        options=["Single Character", "Multi-Character / Word / Number"],
        horizontal=True,
        help=(
            "Single Character uses a 280×280 canvas. Multi-Character widens the canvas to "
            "560×280 and segments individual characters left-to-right using OpenCV."
        ),
    )
    is_multi = input_mode != "Single Character"

    st.caption(
        f"Active model: **`{model_path.name}`** ({cfg['class_desc']}) — "
        + (
            "draw or upload a multi-character number/word."
            if is_multi
            else f"draw or upload a single {cfg['item_noun'].lower()}."
        )
    )

    with st.sidebar:
        stroke_width = st.slider(
            "Brush thickness", min_value=8, max_value=32, value=16 if is_multi else 18
        )
        center_mnist = st.toggle(
            "MNIST/EMNIST bounding-box centering",
            value=True,
            help=(
                "Crops each character, scales it into a 20×20 box, and centers its "
                "center of mass inside 28×28."
            ),
        )
        remove_ruled_lines = st.toggle(
            "Clean shadows & ruled lines (uploads)",
            value=True,
            help=(
                "Normalizes uneven camera lighting and suppresses ruled notebook "
                "lines when uploading photos."
            ),
        )
        min_contour_area = 35
        if is_multi:
            min_contour_area = st.slider(
                "Noise filter (min contour area)",
                min_value=10,
                max_value=200,
                value=35,
                help="Contours smaller than this pixel area are ignored as stray dots.",
            )
        auto_predict = st.toggle(
            "Auto-predict after each stroke",
            value=False,
            help="Run inference automatically as soon as you finish drawing a stroke.",
        )

        st.divider()
        st.subheader("Model Info")
        st.markdown(
            f"- **Mode:** `{model_mode}`\n"
            f"- **File:** `{model_path.name}`\n"
            f"- **Input shape:** `(28, 28, 1)`\n"
            f"- **Classes:** `{cfg['class_desc']}`\n"
            f"- **Keras:** `{keras.__version__}` (`{ACTIVE_BACKEND}` backend)"
        )
        if is_multi:
            st.caption(
                "Tip: Leave a small gap between characters so each forms its own contour."
            )
        else:
            st.caption(
                f"Tip: Draw a single large {cfg['item_noun'].lower()} centered in the box for highest accuracy."
            )

    model = load_cnn_model(str(model_path))

    left_col, right_col = st.columns([1.2 if is_multi else 1.0, 1.05], gap="large")

    source_image: Image.Image | None = None
    should_predict = False

    canvas_w = 560 if is_multi else 280
    canvas_h = 280
    placeholder = (
        cfg["multi_placeholder"] if is_multi else cfg["single_placeholder"]
    )

    with left_col:
        tab_draw, tab_upload = st.tabs(["✏️ Draw", "📤 Upload Image"])

        with tab_draw:
            canvas_data_url = _drawing_canvas(
                stroke_width=stroke_width,
                canvas_width=canvas_w,
                canvas_height=canvas_h,
                placeholder=placeholder,
                key="char_canvas",
            )
            btn_label = (
                f"Predict {cfg['multi_noun']}"
                if is_multi
                else f"Predict {cfg['item_noun']}"
            )
            predict_clicked = st.button(
                btn_label,
                type="primary",
                use_container_width=True,
                key="predict_draw_btn",
            )
            if canvas_data_url:
                source_image = decode_data_url(canvas_data_url).convert("L")
                if predict_clicked or auto_predict:
                    should_predict = True
            elif predict_clicked:
                st.warning("Please draw on the canvas first.")

        with tab_upload:
            uploaded_file = st.file_uploader(
                "Choose an image of handwritten character(s)",
                type=["png", "jpg", "jpeg", "bmp", "webp"],
            )
            invert_mode = st.selectbox(
                "Color handling",
                options=[
                    "Auto (detect light vs dark background)",
                    "Force invert (dark ink on light background)",
                    "No invert (white ink on black background)",
                ],
            )
            if uploaded_file is not None:
                raw_img = Image.open(uploaded_file)
                st.image(raw_img, caption="Uploaded image", width=320 if is_multi else 220)
                if st.button(
                    "Predict Uploaded Image",
                    type="primary",
                    use_container_width=True,
                    key="predict_upload_btn",
                ):
                    source_image = normalize_uploaded_image(
                        raw_img,
                        invert_mode=invert_mode,
                        remove_ruled_lines=remove_ruled_lines,
                    )
                    should_predict = True

    with right_col:
        st.subheader("Prediction")
        if should_predict and source_image is not None:
            if is_multi:
                segments, annotated_img = segment_multi_characters(
                    source_image,
                    min_contour_area=min_contour_area,
                    center_mnist=center_mnist,
                )
                if not segments:
                    st.warning(
                        "No characters were detected. Draw clearer strokes or lower the "
                        "noise filter threshold in the sidebar."
                    )
                else:
                    batch = np.concatenate(
                        [seg["model_input"] for seg in segments], axis=0
                    )
                    probs_batch = predict_batch(model, batch)
                    render_multi_prediction(
                        segments,
                        probs_batch,
                        annotated_img,
                        labels=cfg["labels"],
                        multi_noun=cfg["multi_noun"],
                    )
            else:
                model_input, preview_28 = preprocess_character(
                    source_image, center_mnist=center_mnist
                )
                if model_input is None or preview_28 is None:
                    st.warning("The input appears blank. Draw or upload a clearer character.")
                else:
                    probs = predict_batch(model, model_input)[0]
                    render_single_prediction(
                        probs,
                        preview_28,
                        labels=cfg["labels"],
                        item_noun=cfg["item_noun"],
                    )
        else:
            if is_multi:
                st.info(
                    f"Draw on the left ({cfg['multi_placeholder'].lower()}) "
                    "or upload an image to segment and classify each character."
                )
            else:
                st.info(
                    f"Draw a single {cfg['item_noun'].lower()} on the left "
                    "or upload an image to see the prediction and confidence chart."
                )


if __name__ == "__main__":
    main()
