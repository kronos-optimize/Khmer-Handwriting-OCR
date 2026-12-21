# Khmer Handwriting OCR Demo

This demo requires Python 3.10-3.12, Git with Git LFS, and sufficient disk/RAM
for the four checkpoints. A CPU-only environment is supported.

This Gradio application lets the user choose among the repository's four OCR
implementations: Chakkhu, CNN + Attention, CNN + Transformer + CTC, and
CRNN + CTC. It detects text-line regions, crops them with extra vertical padding
for Khmer marks, and passes each crop to the selected model for CPU recognition.

After cloning:

```powershell
git lfs install
git lfs pull
cd C:\path\to\Khmer-Handwriting-OCR
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python demo\app.py
```

## Windows PowerShell setup

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r demo\requirements.txt
python demo\app.py
```

Open `http://127.0.0.1:7860`.

To select an explicit local checkpoint:

```powershell
$env:CHAKKHU_MODEL_PATH=(Resolve-Path .\Chakkhu\checkpoints\best_chakkhu_model.pt)
python demo\app.py
```

## Files

- `app.py`: Gradio interface and page workflow.
- `detector.py`: classical page text-line detection.
- `recognizer.py`: loads and calls the repository's Chakkhu implementation.
- `visualization.py`: numbered bounding-box rendering (digit labels only).
- `utils.py`: image and UTF-8 download helpers.
- `requirements.txt`: demo dependencies.

## Model availability

Chakkhu, CNN + Attention, CNN + Transformer + CTC, and CRNN + CTC load from
their repository checkpoints/assets. If a checkpoint was cloned as a Git LFS
pointer, obtain it with `git lfs pull` (or download the object), then restart
the demo. The app reports missing pointer/object conditions instead of pretending
to recognize.

## Status and validation still needed

- Run a representative handwritten page and tune detector bands if lines are merged or split.
- Verify the checkpoint/config/tokenizer are compatible with the installed PyTorch CPU build.
- Verify Khmer shaping in the browser and available fonts (Noto Sans Khmer or Khmer UI).
- Confirm CPU memory and recognition speed for target page sizes.

The app does not substitute another OCR model or generate dummy text. Missing
assets or recognition failures are surfaced as errors.
