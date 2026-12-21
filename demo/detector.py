"""Detect handwritten Khmer text lines on a page.

This repository has no trained page detector. Chakkhu reads one line crop at a
time, so lines are found with classical image processing:

1. Flatten illumination and raise local contrast without binarizing the crop
   that Chakkhu will read. The mask is only for locating lines.
2. Remove long ruling lines and margin lines. Those are straight and much
   longer than a Khmer letter. A horizontal open of that length does not
   survive the gaps inside handwriting, so letter strokes stay.
3. Group connected components into lines. Small pieces (vowels above a
   consonant, subscripts below it, and other Khmer marks) are attached to the
   nearest line, and the capture zone stops at the midpoint between lines so
   a mark is not given to the wrong row.
4. Merge fragments of the same line, then split a box that still contains two
   rows when a clear horizontal gap remains.

Boxes are axis-aligned in the original image. They are not English-OCR line
cuts: the extra vertical room is there so combining marks stay with the line.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class TextLine:
    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h


@dataclass
class Component:
    x: int
    y: int
    w: int
    h: int
    area: int
    cx: float
    cy: float


@dataclass
class DetectionResult:
    lines: list[TextLine]
    method: str
    warnings: list[str] = field(default_factory=list)


def detect_text_lines(image_bgr: np.ndarray) -> DetectionResult:
    if image_bgr is None or image_bgr.size == 0:
        return DetectionResult([], "none", ["The image is empty."])
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        return DetectionResult([], "none", ["The image must be grayscale or color."])

    full_h, full_w = image_bgr.shape[:2]
    warnings: list[str] = []
    if min(full_h, full_w) < 32:
        return DetectionResult([], "none", ["The image is too small to detect text lines."])
    if max(full_h, full_w) > 8000:
        warnings.append(
            "The image is very large. Detection runs on a smaller copy and maps boxes back to the original."
        )

    work, scale = _resize_max_side(image_bgr, 1600)
    angle = _skew_degrees(work)
    rotated = work
    rotation = None
    if abs(angle) >= 0.5:
        rotated, rotation = _rotate(work, -angle)
        warnings.append(f"Corrected a page skew of about {angle:.1f} degrees before finding lines.")

    ink, rule_ys = _ink_mask(rotated)
    ink_pixels = int((ink > 0).sum())
    if ink_pixels < 40:
        return DetectionResult(
            [],
            "none",
            warnings + ["No handwriting was found. The page may be blank, or the ink is too faint."],
        )

    spacing = _estimate_spacing(ink, rule_ys)
    components = _components(ink)
    if not components:
        return DetectionResult(
            [],
            "none",
            warnings + ["Ruling lines were found, but no handwriting components remained."],
        )

    groups = _group_components(components, spacing)
    lines = _boxes_from_groups(groups, ink)
    for _ in range(3):
        lines = _merge_same_line(lines, ink.shape[1])
        lines = _split_tall_lines(lines, ink, spacing)
    lines = _merge_same_line(lines, ink.shape[1])
    lines = _pad_lines(lines, ink.shape[1], ink.shape[0])
    lines = _drop_weak(lines, ink)
    lines = _sort_reading_order(lines)

    if not lines:
        return DetectionResult(
            [],
            "component-grouping",
            warnings + ["No text line was large enough to recognize."],
        )

    mapped = [_map_box(line, scale, rotation, full_w, full_h) for line in lines]
    method = "ruling-spacing" if len(rule_ys) >= 5 else "component-grouping"
    if len(mapped) == 1 and full_h > 3 * mapped[0].h:
        warnings.append(
            "Only one line was found on a tall page. Adjacent lines may have been merged."
        )
    if len(mapped) > 60:
        warnings.append(
            f"{len(mapped)} regions were found. Some may be noise, stamps, or split marks."
        )
    return DetectionResult(mapped, method, warnings)


def _resize_max_side(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image, 1.0
    scale = max_side / longest
    resized = cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _rotate(image: np.ndarray, angle_deg: float):
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int(round(height * sin + width * cos))
    new_h = int(round(height * cos + width * sin))
    matrix[0, 2] += new_w / 2.0 - center[0]
    matrix[1, 2] += new_h / 2.0 - center[1]
    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return rotated, matrix


def _skew_degrees(image_bgr: np.ndarray) -> float:
    """Median angle of long horizontal rules, in degrees. 0 when no rules exist."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    dark = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 8
    )
    width = dark.shape[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, width // 6), 1))
    horizontal = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    found = cv2.HoughLinesP(
        horizontal,
        1,
        np.pi / 180,
        threshold=60,
        minLineLength=max(40, width // 4),
        maxLineGap=24,
    )
    if found is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in np.asarray(found).reshape(-1, 4):
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if abs(angle) <= 12:
            angles.append(angle)
    if len(angles) < 3:
        return 0.0
    return float(np.median(angles))


def _ink_mask(image_bgr: np.ndarray) -> tuple[np.ndarray, list[int]]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=21, sigmaY=21)
    flat = cv2.divide(gray, np.maximum(background, 1), scale=255)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    flat = clahe.apply(flat)

    height, width = flat.shape
    block = 41 if min(height, width) >= 48 else max(3, (min(height, width) // 2) * 2 - 1)
    dark = cv2.adaptiveThreshold(
        flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 7
    )

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    colored = (((hsv[:, :, 1] > 28) & (hsv[:, :, 2] > 30)).astype(np.uint8)) * 255
    ink_src = cv2.bitwise_or(dark, colored)

    horiz_len = max(36, width // 7)
    vert_len = max(36, height // 6)
    horizontal = cv2.morphologyEx(
        ink_src, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
    )
    vertical = cv2.morphologyEx(
        ink_src, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len))
    )
    rules = cv2.dilate(cv2.bitwise_or(horizontal, vertical), np.ones((3, 3), np.uint8))
    ink = cv2.bitwise_and(ink_src, cv2.bitwise_not(rules))
    # Bridge breaks inside a stroke. The kernel is too small to join two text lines.
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    return ink, _rule_centers(horizontal, width)


def _rule_centers(horizontal: np.ndarray, width: int) -> list[int]:
    row_count = (horizontal > 0).sum(axis=1)
    ys = np.flatnonzero(row_count > width * 0.28)
    if len(ys) == 0:
        return []
    groups = []
    start = previous = int(ys[0])
    for y in ys[1:]:
        y = int(y)
        if y - previous <= 3:
            previous = y
        else:
            groups.append((start + previous) // 2)
            start = previous = y
    groups.append((start + previous) // 2)
    return groups


def _estimate_spacing(ink: np.ndarray, rule_ys: list[int]) -> float:
    if len(rule_ys) >= 5:
        diffs = np.diff(np.array(rule_ys, dtype=np.float32))
        diffs = diffs[(diffs > 10) & (diffs < ink.shape[0] * 0.25)]
        if len(diffs) >= 3:
            median = float(np.median(diffs))
            # Keep gaps that agree with the median, so a header rule does not distort the pitch.
            consistent = diffs[(diffs > 0.7 * median) & (diffs < 1.4 * median)]
            if len(consistent) >= 3:
                return float(np.median(consistent))
            return median

    projection = (ink > 0).sum(axis=1).astype(np.float32)
    projection = _smooth(projection, 3)
    centered = projection - float(projection.mean())
    correlation = np.correlate(centered, centered, mode="full")
    mid = len(correlation) // 2
    low, high = 14, max(15, ink.shape[0] // 5)
    window = correlation[mid + low : mid + high]
    if len(window) == 0 or float(window.max()) <= 0 or correlation[mid] <= 0:
        return 36.0
    if float(window.max()) < 0.08 * float(correlation[mid]):
        return 36.0
    return float(low + int(np.argmax(window)))


def _components(ink: np.ndarray) -> list[Component]:
    count, _, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    height, width = ink.shape
    components = []
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index])
        if area < 8:
            continue
        if w > 0.92 * width and h < 8:
            continue
        if h > 0.92 * height and w < 8:
            continue
        fill = area / max(1, w * h)
        if w > 0.28 * width and h > 0.07 * height and fill < 0.12:
            continue
        if h > 0 and w / h > 16 and h < 12:
            continue
        components.append(
            Component(x, y, w, h, area, float(centroids[index, 0]), float(centroids[index, 1]))
        )
    return components


def _group_components(components: list[Component], spacing: float) -> list[list[Component]]:
    spacing = float(max(16.0, spacing))
    body_cutoff = 0.30 * spacing
    bodies = [c for c in components if c.h >= body_cutoff or c.area >= spacing * spacing * 0.08]
    body_ids = {id(c) for c in bodies}
    smalls = [c for c in components if id(c) not in body_ids]
    if len(bodies) < 3:
        bodies = list(components)
        smalls = []

    bodies.sort(key=lambda c: (c.cy, c.cx))
    groups: list[list[Component]] = []
    threshold = 0.42 * spacing
    for component in bodies:
        best = None
        best_distance = threshold
        for index, group in enumerate(groups):
            median_y = float(np.median([item.cy for item in group]))
            distance = abs(component.cy - median_y)
            if distance < best_distance and _close_stack(component, group, spacing):
                best_distance = distance
                best = index
        if best is None:
            groups.append([component])
        else:
            groups[best].append(component)

    if smalls and groups:
        zones = _capture_zones(groups, ink_height=_page_height(components))
        for component in smalls:
            owner = _zone_owner(component.cy, zones)
            if owner is None:
                owner = _nearest_group(component.cy, groups, 0.50 * spacing)
            if owner is not None:
                groups[owner].append(component)

    kept = []
    for group in groups:
        area = sum(c.area for c in group)
        width = max(c.x + c.w for c in group) - min(c.x for c in group)
        if area < 35 and width < 18:
            continue
        kept.append(group)
    return kept


def _close_stack(component: Component, group: list[Component], spacing: float) -> bool:
    """Reject a match that jumps across a clear gap onto the next line."""
    median_y = float(np.median([item.cy for item in group]))
    if abs(component.cy - median_y) <= 0.28 * spacing:
        return True
    for other in group:
        if not _horizontal_overlap(component, other):
            continue
        if component.y >= other.y:
            gap = component.y - (other.y + other.h)
        else:
            gap = other.y - (component.y + component.h)
        if gap <= 0.20 * spacing:
            return True
    return False


def _horizontal_overlap(a: Component, b: Component) -> bool:
    return min(a.x + a.w, b.x + b.w) - max(a.x, b.x) > 0


def _page_height(components: list[Component]) -> int:
    if not components:
        return 1
    return max(c.y + c.h for c in components)


def _capture_zones(groups: list[list[Component]], ink_height: int) -> list[tuple[float, float]]:
    stats = []
    for group in groups:
        top = min(c.y for c in group)
        bottom = max(c.y + c.h for c in group)
        body_h = max(8.0, float(np.median([c.h for c in group])))
        stats.append((top, bottom, body_h))
    zones = []
    for index, (top, bottom, body_h) in enumerate(stats):
        z_top = top - 0.75 * body_h
        z_bottom = bottom + 0.55 * body_h
        if index > 0:
            previous_bottom = stats[index - 1][1]
            z_top = max(z_top, 0.5 * (previous_bottom + top))
        if index + 1 < len(stats):
            next_top = stats[index + 1][0]
            z_bottom = min(z_bottom, 0.5 * (bottom + next_top))
        z_top = min(z_top, top)
        z_bottom = max(z_bottom, bottom)
        zones.append((max(0.0, z_top), min(float(ink_height), z_bottom)))
    return zones


def _zone_owner(cy: float, zones: list[tuple[float, float]]) -> int | None:
    best = None
    best_distance = 1e9
    for index, (top, bottom) in enumerate(zones):
        if top <= cy <= bottom:
            center = 0.5 * (top + bottom)
            distance = abs(cy - center)
            if distance < best_distance:
                best_distance = distance
                best = index
    return best


def _nearest_group(cy: float, groups: list[list[Component]], limit: float) -> int | None:
    best = None
    best_distance = limit
    for index, group in enumerate(groups):
        median_y = float(np.median([item.cy for item in group]))
        distance = abs(cy - median_y)
        if distance < best_distance:
            best_distance = distance
            best = index
    return best


def _boxes_from_groups(groups: list[list[Component]], ink: np.ndarray) -> list[TextLine]:
    lines = []
    for group in groups:
        x1 = min(c.x for c in group)
        y1 = min(c.y for c in group)
        x2 = max(c.x + c.w for c in group)
        y2 = max(c.y + c.h for c in group)
        lines.extend(_tighten(TextLine(x1, y1, max(1, x2 - x1), max(1, y2 - y1)), ink))
    return lines


def _tighten(line: TextLine, ink: np.ndarray, min_pixels: int = 20) -> list[TextLine]:
    height, width = ink.shape
    x1 = min(max(0, line.x), width - 1)
    y1 = min(max(0, line.y), height - 1)
    x2 = min(width, max(x1 + 1, line.x2))
    y2 = min(height, max(y1 + 1, line.y2))
    ys, xs = np.nonzero(ink[y1:y2, x1:x2])
    if len(xs) < min_pixels:
        return []
    left = x1 + int(xs.min())
    right = x1 + int(xs.max()) + 1
    top = y1 + int(ys.min())
    bottom = y1 + int(ys.max()) + 1
    if right - left < 8 or bottom - top < 8:
        return []
    return [TextLine(left, top, right - left, bottom - top)]


def _y_overlap_ratio(a: TextLine, b: TextLine) -> float:
    overlap = min(a.y2, b.y2) - max(a.y, b.y)
    if overlap <= 0:
        return 0.0
    return overlap / max(1, min(a.h, b.h))


def _horizontal_gap(a: TextLine, b: TextLine) -> int:
    if b.x2 < a.x:
        return a.x - b.x2
    if a.x2 < b.x:
        return b.x - a.x2
    return 0


def _union(a: TextLine, b: TextLine) -> TextLine:
    x1 = min(a.x, b.x)
    y1 = min(a.y, b.y)
    x2 = max(a.x2, b.x2)
    y2 = max(a.y2, b.y2)
    return TextLine(x1, y1, x2 - x1, y2 - y1)


def _merge_same_line(lines: list[TextLine], page_w: int) -> list[TextLine]:
    lines = sorted(lines, key=lambda line: (line.y, line.x))
    changed = True
    while changed and lines:
        changed = False
        used = [False] * len(lines)
        merged = []
        for i, current in enumerate(lines):
            if used[i]:
                continue
            used[i] = True
            box = current
            for j in range(i + 1, len(lines)):
                if used[j]:
                    continue
                other = lines[j]
                if _y_overlap_ratio(box, other) >= 0.58 and _horizontal_gap(box, other) < 0.28 * page_w:
                    box = _union(box, other)
                    used[j] = True
                    changed = True
            merged.append(box)
        lines = merged
    return lines


def _split_tall_lines(lines: list[TextLine], ink: np.ndarray, spacing: float) -> list[TextLine]:
    if len(lines) < 1:
        return lines
    median_h = float(np.median([line.h for line in lines]))
    limit = max(1.85 * median_h, 1.65 * spacing)
    output = []
    for line in lines:
        if line.h < limit:
            output.append(line)
            continue
        strip = (ink[line.y:line.y2, line.x:line.x2] > 0).sum(axis=1).astype(np.float32)
        if len(strip) < 12:
            output.append(line)
            continue
        smooth = _smooth(strip, max(2.0, spacing * 0.08))
        start = int(len(smooth) * 0.32)
        stop = int(len(smooth) * 0.68)
        if stop <= start:
            output.append(line)
            continue
        cut = start + int(np.argmin(smooth[start:stop]))
        if cut < 8 or cut > len(smooth) - 8:
            output.append(line)
            continue
        left_peak = float(smooth[:cut].max())
        right_peak = float(smooth[cut:].max())
        valley = float(smooth[cut])
        if min(left_peak, right_peak) < 8 or valley > 0.40 * min(left_peak, right_peak):
            output.append(line)
            continue
        output.extend(_tighten(TextLine(line.x, line.y, line.w, cut), ink))
        output.extend(_tighten(TextLine(line.x, line.y + cut, line.w, line.h - cut), ink))
    return output


def _pad_lines(lines: list[TextLine], page_w: int, page_h: int) -> list[TextLine]:
    lines = sorted(lines, key=lambda line: line.y)
    padded = []
    for index, line in enumerate(lines):
        pad_y = max(3, int(round(0.10 * line.h)))
        pad_x = max(4, int(round(0.008 * page_w)))
        if index > 0:
            gap = line.y - lines[index - 1].y2
            if gap >= 0:
                pad_y = min(pad_y, max(2, int(gap * 0.30)))
        if index + 1 < len(lines):
            gap = lines[index + 1].y - line.y2
            if gap >= 0:
                pad_y = min(pad_y, max(2, int(gap * 0.30)))
        x1 = max(0, line.x - pad_x)
        y1 = max(0, line.y - pad_y)
        x2 = min(page_w, line.x2 + pad_x)
        y2 = min(page_h, line.y2 + pad_y)
        padded.append(TextLine(x1, y1, max(1, x2 - x1), max(1, y2 - y1)))
    return padded


def _drop_weak(lines: list[TextLine], ink: np.ndarray) -> list[TextLine]:
    kept = []
    for line in lines:
        roi = ink[line.y:line.y2, line.x:line.x2]
        if line.w < 10 or line.h < 8 or int((roi > 0).sum()) < 25:
            continue
        kept.append(line)
    return kept


def _sort_reading_order(lines: list[TextLine]) -> list[TextLine]:
    if not lines:
        return lines
    median_h = float(np.median([line.h for line in lines])) or 1.0
    return sorted(lines, key=lambda line: (int(round((line.y + line.h / 2) / (0.65 * median_h))), line.x))


def _map_box(
    line: TextLine,
    scale: float,
    rotation: np.ndarray | None,
    full_w: int,
    full_h: int,
) -> TextLine:
    corners = np.array(
        [[line.x, line.y], [line.x2, line.y], [line.x2, line.y2], [line.x, line.y2]],
        dtype=np.float32,
    )
    if rotation is not None:
        inverse = cv2.invertAffineTransform(rotation)
        hom = np.concatenate([corners, np.ones((4, 1), dtype=np.float32)], axis=1)
        corners = (inverse @ hom.T).T
    if scale != 1.0:
        corners = corners / scale
    x1 = int(np.floor(corners[:, 0].min()))
    y1 = int(np.floor(corners[:, 1].min()))
    x2 = int(np.ceil(corners[:, 0].max()))
    y2 = int(np.ceil(corners[:, 1].max()))
    x1 = min(max(0, x1), full_w - 1)
    y1 = min(max(0, y1), full_h - 1)
    x2 = min(max(x1 + 1, x2), full_w)
    y2 = min(max(y1 + 1, y2), full_h)
    return TextLine(x1, y1, x2 - x1, y2 - y1)


def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0.8:
        return values.astype(np.float32)
    radius = max(1, int(round(sigma * 3)))
    kernel = cv2.getGaussianKernel(radius * 2 + 1, sigma)
    flat = values.astype(np.float32).reshape(-1, 1)
    return cv2.filter2D(flat, -1, kernel).ravel()
