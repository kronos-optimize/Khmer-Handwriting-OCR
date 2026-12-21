"""
Inference for the demo: give it one handwritten line image, get the recognized text.

Needs three things (all in the repo):
  - model.py                    the architecture (same as training.ipynb)
  - models/cnn_attn_best.pt     the trained weights (also holds img_h, max_w, max_len and model sizes)
  - artifacts/vocab.json        the list of characters the model can write

Use from Python (for example inside the demo app):
    from inference import Recognizer
    rec = Recognizer()                       # loads the model once
    text = rec.predict("line.png")           # a file path or a PIL image

Use from the terminal:
    python inference.py line.png
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import CNNAttnOCR, EOS, PAD, SOS, UNK

# This file sits in <project>/Notebooks/, so the project root is one level up
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = ROOT / "models" / "cnn_attn_best.pt"
DEFAULT_VOCAB = ROOT / "artifacts" / "vocab.json"


def nfc(s):
    """Same normalization as the evaluation: Unicode NFC and collapse repeated spaces."""
    return re.sub(r" +", " ", unicodedata.normalize("NFC", s)).strip()


class Recognizer:
    def __init__(self, checkpoint=DEFAULT_CKPT, vocab_path=DEFAULT_VOCAB, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if torch.backends.mps.is_available() else "cpu")
        ckpt = torch.load(checkpoint, map_location=self.device, weights_only=True)

        cfg, hp = ckpt["cfg"], ckpt["hparams"]                  # saved next to the weights during training
        self.img_h, self.max_w, self.max_len = cfg["img_h"], cfg["max_w"], cfg["max_len"]

        # vocab.json is the list of tokens: 4 special tokens first, then the characters
        self.itos = json.loads(Path(vocab_path).read_text(encoding="utf-8"))

        self.model = CNNAttnOCR(len(self.itos), hp["enc_dim"], hp["dec_dim"], hp["emb_dim"],
                                hp["att_dim"], hp["dropout"], pretrained=False)   # no ImageNet download needed
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device).eval()

    def _prepare(self, image):
        """Same steps as the training pipeline: grayscale, height = img_h with aspect ratio kept,
        pixel values in [-1, 1], white padding so the width is a multiple of 4."""
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = image.convert("L")
        w, h = image.size
        new_w = int(min(max(round(w * self.img_h / h), 16), self.max_w))
        image = image.resize((new_w, self.img_h), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)
        x = (x - 0.5) / 0.5                                      # white background becomes +1
        padded_w = (new_w + 3) // 4 * 4
        batch = torch.ones(1, 1, self.img_h, padded_w)
        batch[0, 0, :, :new_w] = x
        return batch.to(self.device), torch.tensor([new_w])

    def _decode(self, ids):
        chars = []
        for i in ids:
            if i == EOS:
                break
            if i in (PAD, SOS, UNK):
                continue
            chars.append(self.itos[i])
        return nfc("".join(chars))

    @torch.no_grad()
    def predict(self, image):
        """image: a file path or a PIL image of ONE handwritten text line. Returns the text."""
        x, widths = self._prepare(image)
        ids = self.model.greedy_decode(x, widths, self.max_len)[0]
        return self._decode(ids)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Recognize the text in one handwritten line image")
    ap.add_argument("image", help="path to the line image")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    ap.add_argument("--vocab", default=str(DEFAULT_VOCAB))
    args = ap.parse_args()
    print(Recognizer(args.checkpoint, args.vocab).predict(args.image))
