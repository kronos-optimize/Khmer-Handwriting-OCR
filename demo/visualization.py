"""Draw numbered line boxes.

Line numbers are Western digits, drawn with OpenCV. Khmer transcriptions are
not painted onto the image: OpenCV's putText does not shape Khmer Unicode.
The transcription is shown as text in the interface instead.
"""
from __future__ import annotations

import cv2
import numpy as np

from detector import TextLine

BOX_COLOR = (0, 110, 255)  # orange, visible on blue ink and on white paper


def draw_line_boxes(image_bgr: np.ndarray, lines: list[TextLine]) -> np.ndarray:
    canvas = image_bgr.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    height, width = canvas.shape[:2]
    thickness = max(2, int(round(min(height, width) / 500)))
    font_scale = max(0.45, min(height, width) / 1500.0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for index, line in enumerate(lines, start=1):
        cv2.rectangle(
            canvas,
            (line.x, line.y),
            (line.x2 - 1, line.y2 - 1),
            BOX_COLOR,
            thickness,
            lineType=cv2.LINE_AA,
        )
        label = str(index)
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, max(1, thickness - 1))
        tx = line.x
        ty = line.y - 4
        if ty - text_h < 0:
            ty = min(height - baseline - 1, line.y + text_h + 4)
        left = tx
        top = max(0, ty - text_h - 2)
        right = min(width, tx + text_w + 8)
        bottom = min(height, ty + baseline + 2)
        cv2.rectangle(canvas, (left, top), (right, bottom), BOX_COLOR, thickness=-1)
        cv2.putText(
            canvas,
            label,
            (left + 3, min(height - 2, ty)),
            font,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return canvas
