"""Test line detection and, optionally, Chakkhu on handwritten pages.

Examples (from the repository root):

    python demo/test_pipeline.py "C:\\path\\to\\page.jpg" --out D:\\khmer_ocr_debug
    python demo/test_pipeline.py page.jpg --recognize --beam 4 --limit-lines 5
    python demo/test_pipeline.py --csv Chakkhu\\results\\test_predictions_comparison.csv

Detection writes an annotated image. It does not claim a line count is correct
unless you pass several already-cropped lines via --stack, which builds a page
with a known number of lines.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from detector import detect_text_lines  # noqa: E402
from utils import bgr_to_pil, crop_bgr, load_pil, pil_to_bgr  # noqa: E402
from visualization import draw_line_boxes  # noqa: E402


def cer_wer(reference: str, hypothesis: str) -> tuple[float, float]:
    """Character and whitespace-word error after the project's khnormal."""
    from Chakkhu.code.khnormal import khnormal
    from rapidfuzz.distance import Levenshtein

    ref = khnormal(reference or "")
    hyp = khnormal(hypothesis or "")
    ref_chars = list(ref)
    hyp_chars = list(hyp)
    if not ref_chars and not hyp_chars:
        char_error = 0.0
    elif not ref_chars:
        char_error = 1.0
    else:
        char_error = Levenshtein.distance(ref_chars, hyp_chars) / len(ref_chars)
    ref_words = ref.split()
    hyp_words = hyp.split()
    if not ref_words and not hyp_words:
        word_error = 0.0
    elif not ref_words:
        word_error = 1.0
    else:
        word_error = Levenshtein.distance(ref_words, hyp_words) / len(ref_words)
    return char_error, word_error


def score_csv(path: Path) -> None:
    original_chars = original_edits = 0
    tuned_chars = tuned_edits = 0
    original_words = original_word_edits = 0
    tuned_words = tuned_word_edits = 0
    rows = 0
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows += 1
            truth = row["ground_truth"]
            for name, pred in (
                ("original", row["original_prediction"]),
                ("finetuned", row["finetuned_prediction"]),
            ):
                char_error, word_error = cer_wer(truth, pred)
                ref_n = max(1, len(__import__("Chakkhu.code.khnormal", fromlist=["khnormal"]).khnormal(truth)))
                # Recompute with raw counts so the micro-average is exact.
                from Chakkhu.code.khnormal import khnormal
                from rapidfuzz.distance import Levenshtein

                ref = khnormal(truth)
                hyp = khnormal(pred)
                edits = Levenshtein.distance(list(ref), list(hyp))
                word_edits = Levenshtein.distance(ref.split(), hyp.split())
                if name == "original":
                    original_chars += len(ref)
                    original_edits += edits
                    original_words += len(ref.split())
                    original_word_edits += word_edits
                else:
                    tuned_chars += len(ref)
                    tuned_edits += edits
                    tuned_words += len(ref.split())
                    tuned_word_edits += word_edits
                del char_error, word_error, ref_n
    print(f"CSV rows: {rows}")
    print(
        f"original  CER {original_edits / max(1, original_chars):.4f}  "
        f"WER {original_word_edits / max(1, original_words):.4f}"
    )
    print(
        f"finetuned CER {tuned_edits / max(1, tuned_chars):.4f}  "
        f"WER {tuned_word_edits / max(1, tuned_words):.4f}"
    )


def stack_lines(paths: list[Path], gap: int = 36) -> np.ndarray:
    images = [pil_to_bgr(load_pil(path)) for path in paths]
    width = max(image.shape[1] for image in images) + 40
    height = sum(image.shape[0] for image in images) + gap * (len(images) + 1)
    canvas = np.full((height, width, 3), 255, np.uint8)
    y = gap
    for image in images:
        x = 20
        canvas[y : y + image.shape[0], x : x + image.shape[1]] = image
        y += image.shape[0] + gap
    return canvas


def run_pages(paths: list[Path], out_dir: Path, recognize: bool, beam: int, limit_lines: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    recognizer = None
    if recognize:
        from recognizer import ChakkhuRecognizer

        recognizer = ChakkhuRecognizer(device="cpu")
        print("checkpoint", recognizer.checkpoint)
    for path in paths:
        pil = load_pil(path)
        page = pil_to_bgr(pil)
        detected = detect_text_lines(page)
        annotated = draw_line_boxes(page, detected.lines)
        out_path = out_dir / f"{path.stem}_lines.jpg"
        cv2.imwrite(str(out_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(
            f"{path.name}: lines={len(detected.lines)} method={detected.method} "
            f"size={page.shape[1]}x{page.shape[0]} -> {out_path}"
        )
        for warning in detected.warnings:
            print("  warning:", warning)
        if recognizer is None:
            continue
        chosen = detected.lines if limit_lines <= 0 else detected.lines[:limit_lines]
        crops = []
        kept = []
        for line in chosen:
            crop = crop_bgr(page, line.x, line.y, line.w, line.h)
            if crop is None:
                print(f"  line crop too small at {(line.x, line.y, line.w, line.h)}")
                continue
            crops.append(bgr_to_pil(crop))
            kept.append(line)
        preds = recognizer.recognize(crops, beam=beam, batch_size=2)
        text_path = out_dir / f"{path.stem}_text.txt"
        with text_path.open("w", encoding="utf-8") as handle:
            for index, (line, pred) in enumerate(zip(kept, preds), start=1):
                handle.write(pred["text"] + "\n")
                print(
                    f"  {index:02d} box=({line.x},{line.y},{line.w},{line.h}) "
                    f"conf={pred['confidence']} err={pred['error']!r}"
                )
                print("     ", pred["text"])
        print("  wrote", text_path)


def recognize_files(paths: list[Path], labels: dict[str, str] | None, beam: int) -> None:
    from recognizer import ChakkhuRecognizer

    recognizer = ChakkhuRecognizer(device="cpu")
    images = [load_pil(path) for path in paths]
    preds = recognizer.recognize(images, beam=beam, batch_size=2)
    char_edits = char_n = word_edits = word_n = 0
    khmer_ok = 0
    from Chakkhu.code.khnormal import khnormal
    from rapidfuzz.distance import Levenshtein

    for path, pred in zip(paths, preds):
        text = pred["text"]
        has_khmer = any("\u1780" <= ch <= "\u17ff" for ch in text)
        if has_khmer or text == "":
            khmer_ok += 1
        print(f"{path.name}: conf={pred['confidence']} err={pred['error']!r}")
        print("  ", text)
        if labels and path.name in labels:
            ref = khnormal(labels[path.name])
            hyp = khnormal(text)
            char_edits += Levenshtein.distance(list(ref), list(hyp))
            char_n += len(ref)
            word_edits += Levenshtein.distance(ref.split(), hyp.split())
            word_n += max(1, len(ref.split()))
            print(f"  gt: {labels[path.name]}")
    print(f"outputs that are Khmer or empty: {khmer_ok}/{len(paths)}")
    if labels and char_n:
        print(f"sample CER {char_edits / char_n:.4f}  WER {word_edits / word_n:.4f}  lines {len(paths)}")


def load_labels(path: Path) -> dict[str, str]:
    labels = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            labels[row["file_name"]] = row["ground_truth"]
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Khmer line detection and Chakkhu")
    parser.add_argument("images", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, default=Path(r"D:\khmer_ocr_debug"))
    parser.add_argument("--recognize", action="store_true")
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--limit-lines", type=int, default=0)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--score-lines", type=Path, default=None, help="Folder of line images named as in the CSV")
    parser.add_argument("--stack", type=Path, default=None, help="Folder of line crops to stack into one synthetic page")
    parser.add_argument("--stack-count", type=int, default=8)
    args = parser.parse_args()

    if args.csv and not args.score_lines and not args.images:
        score_csv(args.csv)
        return

    labels = load_labels(args.csv) if args.csv else None
    if args.stack:
        paths = sorted(args.stack.glob("*.png"))[: args.stack_count]
        if len(paths) < 2:
            raise SystemExit(f"Need line images in {args.stack}")
        canvas = stack_lines(paths)
        args.out.mkdir(parents=True, exist_ok=True)
        stacked = args.out / "stacked_page.png"
        cv2.imwrite(str(stacked), canvas)
        print(f"stacked {len(paths)} known lines -> {stacked}")
        run_pages([stacked], args.out, recognize=False, beam=args.beam, limit_lines=0)
        return

    if args.score_lines:
        paths = sorted(args.score_lines.glob("*.png"))
        if args.limit_lines:
            paths = paths[: args.limit_lines]
        recognize_files(paths, labels, args.beam)
        return

    if not args.images:
        raise SystemExit("Pass page images, --csv, --stack, or --score-lines.")
    run_pages(args.images, args.out, args.recognize, args.beam, args.limit_lines)


if __name__ == "__main__":
    main()
