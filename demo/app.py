"""Full-page Khmer handwriting demo.

Upload a page, find text lines, and read each line with the fine-tuned Chakkhu
checkpoint. The transcription is Khmer Unicode, not an English translation.
"""
from __future__ import annotations

import html
import io
import base64
import os
import time
import traceback

import gradio as gr
from PIL import Image

from detector import detect_text_lines
from recognizer import DEFAULT_CHECKPOINT, MODEL_NAMES, get_recognizer
from utils import (
    bgr_to_pil,
    crop_bgr,
    load_pil,
    pil_to_bgr,
    rotate_bgr,
    thumbnail_bgr,
    write_utf8_text,
)
from visualization import draw_line_boxes

def recognize_page(image, beam: int = 4, rotation: int = 0, model_name: str = "Chakkhu", progress=None) -> dict:
    """Run detection and recognition with the selected repository model."""
    started = time.perf_counter()
    if image is None:
        raise ValueError("Upload a PNG, JPG, or JPEG image of a handwritten Khmer page.")

    pil = load_pil(image)
    page = pil_to_bgr(pil)
    if rotation:
        page = rotate_bgr(page, int(rotation))
        pil = bgr_to_pil(page)

    height, width = page.shape[:2]
    if min(height, width) < 32:
        raise ValueError("This image is too small. Use a photo of the whole page.")
    if max(height, width) > 12000:
        raise ValueError("This image is too large. Resize it so the long side is under 12000 pixels.")

    if progress is not None:
        progress(0.08, desc="Finding Khmer text lines")
    detected = detect_text_lines(page)
    detect_s = time.perf_counter() - started

    crops = []
    rows = []
    errors = list(detected.warnings)
    for index, line in enumerate(detected.lines, start=1):
        crop = crop_bgr(page, line.x, line.y, line.w, line.h)
        if crop is None:
            errors.append(f"Line {index}: the crop is too small to recognize.")
            rows.append(_row(index, line, "", None, "Crop is smaller than 8 pixels."))
            crops.append(None)
            continue
        crops.append(bgr_to_pil(crop))
        rows.append(_row(index, line, "", None, ""))

    try:
        recognizer = get_recognizer(model_name)
    except Exception as exc:
        raise RuntimeError(f"{model_name} could not be loaded on CPU: {exc}") from exc
    valid = [(i, crop) for i, crop in enumerate(crops) if crop is not None]

    def _on_batch(done, total):
        if progress is not None and total:
            progress(0.15 + 0.8 * done / total, desc=f"Reading line {done} of {total} with {model_name}")

    if valid:
        predictions = recognizer.recognize(
            [crop for _, crop in valid],
            beam=int(beam),
            batch_size=4,
            on_progress=_on_batch,
        )
        for (row_index, _), pred in zip(valid, predictions):
            rows[row_index]["text"] = pred["text"]
            rows[row_index]["confidence"] = pred["confidence"]
            rows[row_index]["error"] = pred["error"]
            if pred["error"]:
                errors.append(f"Line {rows[row_index]['line']}: {pred['error']}")

    recognized = [row for row in rows if row["error"] == ""]
    # Keep a blank line where recognition failed so the remaining lines stay in order.
    transcript = "\n".join(row["text"] if row["error"] == "" else "" for row in rows)
    elapsed = time.perf_counter() - started
    info = _info_text(
        n_lines=len(rows),
        n_ok=len(recognized),
        elapsed=elapsed,
        detect_s=detect_s,
        method=detected.method,
        beam=int(beam),
        device=recognizer.device,
        checkpoint=recognizer.checkpoint,
        errors=errors,
        width=width,
        height=height,
    )
    annotated = bgr_to_pil(draw_line_boxes(page, detected.lines)) if detected.lines else pil
    gallery = []
    for row, crop in zip(rows, crops):
        if crop is None:
            continue
        caption = f"{row['line']}. {row['text']}" if row["text"] else f"{row['line']}. {row['error'] or '(empty)'}"
        gallery.append((crop, caption))
    return {
        "original": pil,
        "annotated": annotated,
        "text": transcript,
        "rows": rows,
        "gallery": gallery,
        "table_html": _table_html(rows, crops),
        "info": info,
        "errors": errors,
        "elapsed": elapsed,
    }


def _row(index, line, text, confidence, error) -> dict:
    return {
        "line": index,
        "x": line.x,
        "y": line.y,
        "w": line.w,
        "h": line.h,
        "text": text,
        "confidence": confidence,
        "error": error,
    }


def _info_text(**kwargs) -> str:
    lines = [
        f"Detected lines: {kwargs['n_lines']}",
        f"Successfully recognized lines: {kwargs['n_ok']}",
        f"Image size: {kwargs['width']} × {kwargs['height']}",
        f"Detection method: {kwargs['method']}",
        f"Device: {kwargs['device']}",
        f"Beam: {kwargs['beam']} (0 uses the CTC head only)",
        f"Checkpoint: {kwargs['checkpoint']}",
        f"Processing time: {kwargs['elapsed']:.1f} s (detection {kwargs['detect_s']:.1f} s, recognition {kwargs['elapsed'] - kwargs['detect_s']:.1f} s)",
    ]
    if kwargs["errors"]:
        lines.append("")
        lines.append("Warnings and errors:")
        lines.extend(f"- {item}" for item in kwargs["errors"])
    else:
        lines.append("")
        lines.append("No detection or recognition errors.")
    return "\n".join(lines)


def _table_html(rows: list[dict], crops: list) -> str:
    head = (
        "<table class='khmer-table'><thead><tr>"
        "<th>Line</th><th>Box (x, y, w, h)</th><th>Crop</th>"
        "<th>Khmer text</th><th>Confidence</th><th>Error</th>"
        "</tr></thead><tbody>"
    )
    body = []
    for row, crop in zip(rows, crops):
        if crop is None:
            image_html = ""
        else:
            thumb = thumbnail_bgr(_pil_to_bgr_small(crop), height=64)
            image_html = (
                "<img alt='line crop' style='height:64px;width:auto' src='data:image/jpeg;base64,"
                + _jpeg_b64(thumb)
                + "'/>"
            )
        confidence = "" if row["confidence"] is None else f"{row['confidence']:.3f}"
        body.append(
            "<tr>"
            f"<td>{row['line']}</td>"
            f"<td>{row['x']}, {row['y']}, {row['w']}, {row['h']}</td>"
            f"<td>{image_html}</td>"
            f"<td class='khmer-text'>{html.escape(row['text'])}</td>"
            f"<td>{confidence}</td>"
            f"<td>{html.escape(row['error'])}</td>"
            "</tr>"
        )
    if not body:
        body.append("<tr><td colspan='6'>No text lines detected.</td></tr>")
    return head + "".join(body) + "</tbody></table>"


def _pil_to_bgr_small(image: Image.Image):
    from utils import pil_to_bgr

    return pil_to_bgr(image)


def _jpeg_b64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=70)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _dataframe(rows: list[dict]):
    table = []
    for row in rows:
        confidence = "" if row["confidence"] is None else round(row["confidence"], 3)
        table.append(
            [
                row["line"],
                row["x"],
                row["y"],
                row["w"],
                row["h"],
                row["text"],
                confidence,
                row["error"],
            ]
        )
    return table


def gradio_predict(image, beam, rotation, model_name, progress=gr.Progress()):
    empty_table = []
    try:
        if image is None:
            message = "Upload a PNG, JPG, or JPEG image of a handwritten Khmer page."
            return None, None, "", empty_table, [], f"<p>{html.escape(message)}</p>", message, None
        rotation_deg = {"0°": 0, "90° clockwise": 90, "180°": 180, "90° counter-clockwise": 270}[rotation]
        result = recognize_page(
            image, beam=int(beam), rotation=rotation_deg,
            model_name=model_name, progress=progress,
        )
        return (
            result["original"],
            result["annotated"],
            result["text"],
            _dataframe(result["rows"]),
            result["gallery"],
            result["table_html"],
            result["info"],
            write_utf8_text(result["text"]),
        )
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        trace = traceback.format_exc(limit=8)
        message = detail + "\n\n" + trace
        return None, None, "", empty_table, [], f"<p>{html.escape(detail)}</p>", message, None


CSS = """
textarea, .khmer-text, .khmer-table, .prose, .md {
  font-family: "Khmer UI", "Leelawadee UI", "Noto Sans Khmer", "DaunPenh", sans-serif !important;
}
textarea { font-size: 18px !important; line-height: 1.7 !important; }
.khmer-table { border-collapse: collapse; width: 100%; }
.khmer-table th, .khmer-table td {
  border: 1px solid #ccc; padding: 6px 8px; vertical-align: top; text-align: left;
}
.khmer-text { font-size: 18px; }
"""

with gr.Blocks(title="Khmer Handwriting OCR", css=CSS) as demo:
    gr.Markdown(
        """
# Khmer Handwriting OCR

Upload a handwritten Khmer page to detect and recognize its text.
        """
    )
    gr.Markdown("## Section 1: Upload Image")
    source = gr.Image(
        type="pil",
        label="Handwritten page",
        sources=["upload"],
    )
    model_selector = gr.Dropdown(
        choices=list(MODEL_NAMES),
        value="Chakkhu",
        label="Recognition model",
    )
    beam = gr.Slider(0, 8, value=4, step=1, label="Decoder beam", visible=False)
    rotation = gr.Radio(
        ["0°", "90° clockwise", "180°", "90° counter-clockwise"],
        value="0°",
        label="Rotate the page before detection",
        visible=False,
    )
    with gr.Row():
        run = gr.Button("Recognize Text", variant="primary")
        clear = gr.Button("Clear")

    gr.Markdown("## Section 2: Results")
    gr.Markdown("### Detected Text Lines")
    annotated = gr.Image(type="pil", label="Uploaded page with numbered bounding boxes")
    gr.Markdown("### Recognized Khmer Text")
    transcript = gr.Textbox(
        label="Complete Khmer transcription",
        lines=14,
        show_copy_button=True,
    )
    download = gr.File(label="Download transcription (.txt)")
    gr.Markdown("### Line-by-Line Results")
    table = gr.Dataframe(
        headers=["Line", "x", "y", "w", "h", "Khmer text", "Confidence", "Error"],
        label="Line results",
        wrap=True,
    )
    gallery = gr.Gallery(label="Line crops", columns=1, height="auto")
    html_table = gr.HTML(label="Line table with crops")
    gr.Markdown("### Processing Information")
    info = gr.Textbox(label="Processing information", lines=12)
    run.click(
        gradio_predict,
        inputs=[source, beam, rotation, model_selector],
        outputs=[source, annotated, transcript, table, gallery, html_table, info, download],
    )
    clear.click(
        lambda: (None, None, "", [], [], "", "", None),
        outputs=[source, annotated, transcript, table, gallery, html_table, info, download],
    )


if __name__ == "__main__":
    print("Models load on CPU when selected.")
    configured_port = os.getenv("GRADIO_SERVER_PORT")
    launch_options = {"server_name": "127.0.0.1"}
    if configured_port:
        launch_options["server_port"] = int(configured_port)
    demo.queue().launch(**launch_options)
