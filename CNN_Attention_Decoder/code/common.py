"""
Shared helpers for the Khmer handwritten line OCR project.

Put this file in the same folder as the notebooks (Notebooks/common.py).
It holds everything that eda / preprocessing / training / evaluation all need,
so the notebooks stay short and the logic is defined only once:
  - paths
  - loading a split (images + transcriptions + script tag)
  - Unicode NFC normalization and script detection (Khmer / Latin / mixed)
  - CER / WER metrics (the project's main metrics)
  - vocabulary, Dataset and batch collation
"""
import json
import random
import re
import unicodedata
from pathlib import Path
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein
from torch.utils.data import Dataset
from torchvision import transforms as T

# --------------------------------------------------------------------------
# Paths (this file lives in <project>/Notebooks/, so ROOT is one level up)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("OCR_DATA", ROOT / "khmer_hw_ocr_v1.0_gold"))   # can point to Colab local disk
ART_DIR = ROOT / "artifacts"   # cleaned csv files, vocab, config
MODEL_DIR = ROOT / "models"    # checkpoints
ART_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# Special tokens for the attention decoder
PAD, SOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<sos>", "<eos>", "<unk>"]

# If the automatic column detection in load_split() picks the wrong column,
# write the real column name here, e.g. {"image": "file_name", "text": "label"}
COLUMN_OVERRIDE = {"image": None, "text": None, "script": None, "id": None}

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# --------------------------------------------------------------------------
# Text utilities
# --------------------------------------------------------------------------
def nfc(s):
    """Unicode NFC + collapse repeated spaces. Used on BOTH labels and predictions."""
    s = unicodedata.normalize("NFC", str(s))
    return re.sub(r" +", " ", s).strip()


def script_of(text):
    """Detect the script of a line from its characters: khmer / latin / mixed / other."""
    n_khmer = sum(1 for c in text if "\u1780" <= c <= "\u17ff" or "\u19e0" <= c <= "\u19ff")
    n_latin = sum(1 for c in text if ("a" <= c <= "z") or ("A" <= c <= "Z"))
    if n_khmer and n_latin:
        return "mixed"
    if n_khmer:
        return "khmer"
    if n_latin:
        return "latin"
    return "other"


# --------------------------------------------------------------------------
# Loading a split
# --------------------------------------------------------------------------
def _find_label_file(split):
    exts = {".csv", ".tsv", ".jsonl", ".json"}
    d = DATA_DIR / split
    hits = [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    hits += [p for p in DATA_DIR.glob("*") if p.is_file() and p.suffix.lower() in exts
             and split in p.stem.lower()]
    hits = [p for p in hits if p.name != "stats.json"]
    if not hits:
        return None
    # prefer files whose name looks like an annotation file
    hits.sort(key=lambda p: (not re.search(r"label|annot|transcr|manifest|gt|meta", p.stem.lower()),
                             len(str(p))))
    return hits[0]


def _read_table(p):
    suf = p.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(p)
    if suf == ".tsv":
        return pd.read_csv(p, sep="\t")
    if suf == ".jsonl":
        return pd.read_json(p, lines=True)
    return pd.read_json(p)


def _pick_col(cols, candidates, override):
    if override:
        return override
    low = {c.lower(): c for c in cols}
    for c in candidates:
        if c in low:
            return low[c]
    return None


def load_split(split):
    """
    Return a DataFrame for 'train' / 'val' / 'test' with columns:
      id, path, text, text_nfc, script (declared tag if present, else auto), script_auto
    """
    d = DATA_DIR / split
    image_index = {p.name: p for p in d.rglob("*") if p.suffix.lower() in IMG_EXTS}
    label_file = _find_label_file(split)

    if label_file is not None:
        df = _read_table(label_file)
        cols = list(df.columns)
        c_img = _pick_col(cols, ["image", "image_path", "img", "path", "file", "filename",
                                 "file_name", "image_file", "img_path"], COLUMN_OVERRIDE["image"])
        c_txt = _pick_col(cols, ["text", "transcription", "transcript", "label", "gt",
                                 "ground_truth", "annotation"], COLUMN_OVERRIDE["text"])
        c_scr = _pick_col(cols, ["script", "script_tag", "lang", "language", "type"],
                          COLUMN_OVERRIDE["script"])
        c_id = _pick_col(cols, ["id", "line_id", "lineid"], COLUMN_OVERRIDE["id"])
        if c_img is None or c_txt is None:
            raise ValueError(f"Could not detect image/text columns in {label_file}. "
                             f"Columns are {cols}. Set COLUMN_OVERRIDE in common.py.")
        bases = [label_file.parent, d, d / "images", DATA_DIR]
        paths = []
        for ref in df[c_img].astype(str):
            found = None
            for b in bases:
                if (b / ref).exists():
                    found = b / ref
                    break
            if found is None:
                found = image_index.get(Path(ref).name)
            paths.append(str(found) if found else None)
        out = pd.DataFrame({
            "id": df[c_id].astype(str) if c_id else [Path(r).stem for r in df[c_img].astype(str)],
            "path": paths,
            "text": df[c_txt].fillna("").astype(str),
        })
        declared = df[c_scr].astype(str).str.lower().str.strip() if c_scr else None
    else:
        # fallback: one .txt file next to each image (same file name stem)
        rows = []
        for name, p in sorted(image_index.items()):
            t = p.with_suffix(".txt")
            rows.append({"id": p.stem, "path": str(p),
                         "text": t.read_text(encoding="utf-8") if t.exists() else ""})
        if not rows:
            raise FileNotFoundError(f"No label file and no images found under {d}")
        out = pd.DataFrame(rows)
        declared = None

    out["text_nfc"] = out["text"].map(nfc)
    out["script_auto"] = out["text_nfc"].map(script_of)
    out["script"] = declared.values if declared is not None else out["script_auto"]
    out["script_declared"] = declared is not None
    return out


def save_clean(df, name):
    """Save a cleaned split to artifacts/<name>.csv with paths relative to the project root."""
    keep = ["id", "path", "text_nfc", "script", "script_auto"]
    o = df[keep].copy()
    o["path"] = o["path"].map(lambda p: str(Path(p).relative_to(ROOT)))
    o.to_csv(ART_DIR / f"{name}.csv", index=False)


def read_clean(name):
    """Read artifacts/<name>.csv and turn the relative image paths back into absolute ones."""
    df = pd.read_csv(ART_DIR / f"{name}.csv", keep_default_na=False)
    def _resolve(p):
        parts = Path(p).parts   # saved paths start with the dataset folder name
        return str(DATA_DIR.joinpath(*parts[1:])) if parts[0] == DATA_DIR.name else str(ROOT / p)
    df["path"] = df["path"].map(_resolve)
    return df


def save_config(cfg):
    (ART_DIR / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def load_config():
    return json.loads((ART_DIR / "config.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Metrics: CER (main) and WER, always on NFC-normalized text
# --------------------------------------------------------------------------
def corpus_cer(preds, refs):
    """Total character edits / total reference characters (corpus-level CER)."""
    preds, refs = [nfc(p) for p in preds], [nfc(r) for r in refs]
    edits = sum(Levenshtein.distance(p, r) for p, r in zip(preds, refs))
    return edits / max(1, sum(len(r) for r in refs))


def corpus_wer(preds, refs):
    """Word error rate on whitespace-separated tokens (Khmer has no spaces between
    words, so a 'word' here is a space-separated chunk of the line)."""
    preds, refs = [nfc(p).split() for p in preds], [nfc(r).split() for r in refs]
    edits = sum(Levenshtein.distance(p, r) for p, r in zip(preds, refs))
    return edits / max(1, sum(len(r) for r in refs))


def evaluate_predictions(preds, refs, scripts):
    """Overall CER/WER plus CER separately for khmer / latin / mixed lines."""
    res = {"cer": corpus_cer(preds, refs), "wer": corpus_wer(preds, refs)}
    scripts = np.array(scripts)
    for s in ["khmer", "latin", "mixed"]:
        idx = np.where(scripts == s)[0]
        res[f"cer_{s}"] = (corpus_cer([preds[i] for i in idx], [refs[i] for i in idx])
                           if len(idx) else float("nan"))
    return res


# --------------------------------------------------------------------------
# Vocabulary (character level: every Unicode code point is one token)
# --------------------------------------------------------------------------
class Vocab:
    def __init__(self, chars):
        self.itos = SPECIALS + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def build(cls, texts):
        return cls(sorted(set("".join(texts))))

    def encode(self, text):
        return [self.stoi.get(c, UNK) for c in text]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == EOS:
                break
            if i in (PAD, SOS, UNK):
                continue
            out.append(self.itos[i])
        return "".join(out)

    def __len__(self):
        return len(self.itos)

    def save(self, path):
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        itos = json.loads(Path(path).read_text(encoding="utf-8"))
        v = cls([])
        v.itos = itos
        v.stoi = {c: i for i, c in enumerate(itos)}
        return v


# --------------------------------------------------------------------------
# Dataset + collate
# --------------------------------------------------------------------------
class LineDataset(Dataset):
    """
    One item = one handwritten line image.
    Image steps: grayscale -> (train only: light augmentation) -> resize to height img_h
    keeping the aspect ratio (width capped at max_w) -> scale pixels to [-1, 1].
    """

    def __init__(self, df, vocab, img_h, max_w, train=False):
        self.df = df.reset_index(drop=True)
        self.vocab, self.img_h, self.max_w, self.train = vocab, img_h, max_w, train
        # Light augmentation: small geometric change, contrast change, blur.
        self.aug = T.Compose([
            T.RandomApply([T.RandomAffine(degrees=2, translate=(0.02, 0.08), scale=(0.9, 1.05),
                                          shear=(-5, 5), fill=255)], p=0.7),
            T.RandomApply([T.ColorJitter(brightness=0.3, contrast=0.3)], p=0.7),
            T.RandomApply([T.GaussianBlur(3, (0.1, 1.2))], p=0.3),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r["path"]).convert("L")
        if self.train:
            img = self.aug(img)
        w, h = img.size
        new_w = int(min(max(round(w * self.img_h / h), 16), self.max_w))
        img = img.resize((new_w, self.img_h), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).unsqueeze(0)
        x = (x - 0.5) / 0.5  # white background becomes +1
        ids = [SOS] + self.vocab.encode(r["text_nfc"]) + [EOS]
        return x, torch.tensor(ids), r["text_nfc"], r["script"]


def collate_fn(batch):
    """Pad images (with white) and targets (with PAD) to the longest item in the batch."""
    xs, ids, texts, scripts = zip(*batch)
    widths = torch.tensor([x.shape[-1] for x in xs])
    max_w = int(widths.max())
    max_w = (max_w + 3) // 4 * 4  # CNN downsamples width by 4, so keep it a multiple of 4
    imgs = torch.ones(len(xs), 1, xs[0].shape[1], max_w)
    for i, x in enumerate(xs):
        imgs[i, :, :, : x.shape[-1]] = x
    tgt = torch.full((len(ids), max(len(t) for t in ids)), PAD, dtype=torch.long)
    for i, t in enumerate(ids):
        tgt[i, : len(t)] = t
    return {"images": imgs, "widths": widths, "targets": tgt,
            "texts": list(texts), "scripts": list(scripts)}


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
