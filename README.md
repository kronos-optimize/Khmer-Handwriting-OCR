# Khmer Handwriting OCR
Hugging Face of all 4 models: https://huggingface.co/kronos-optimize/khmer-ocr/tree/main

Repository for Khmer handwriting OCR research with four selectable line-recognition
implementations and a Gradio page demo.

Video demo: https://drive.google.com/file/d/1k1Md1gf7WFc8bDqJUfS-LCxdDetmQSet/view?usp=sharing

## Members and Models:

- Chum Phalla: `Chakkhu/`: Chakkhu fine-tuned checkpoint and source.
- Soeun Sokchetra: `CNN_Attention_Decoder/`: CNN + attention decoder.
- Khy Pichsereyvathanak: `CNN_Transformer_CTC/`: CNN + Transformer + CTC.
- Tang Techleng: `CRNN_CTC/`: CRNN + CTC.
- `demo/`: shared line detector, model adapters, and Gradio interface.

## Windows setup

Install Git, Git LFS, and Python 3.10-3.12. From PowerShell:

```powershell
git clone https://github.com/kronos-optimize/Khmer-Handwriting-OCR.git
cd Khmer-Handwriting-OCR
git lfs install
git lfs pull

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python demo\app.py
```

Open `http://127.0.0.1:7860`. If the port is occupied:

```powershell
$env:GRADIO_SERVER_PORT="7863"
python demo\app.py
```

The `.pt` checkpoints tracked by Git LFS must be downloaded by `git lfs pull`.
CNN + Attention, CNN + Transformer + CTC, CRNN + CTC, and Chakkhu should be
selected and tested individually after a clean clone.

See [demo/README.md](demo/README.md) for demo details.
