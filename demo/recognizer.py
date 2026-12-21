"""Model registry and line recognizer adapters for the demo."""
from __future__ import annotations

import sys
import tempfile
import threading
import importlib.util
from pathlib import Path
import shutil

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODEL_NAMES = {
    "Chakkhu": "Chakkhu",
    "CNN + Attention": "CNN_Attention_Decoder",
    "CNN + Transformer + CTC": "CNN_Transformer_CTC",
    "CRNN + CTC": "CRNN_CTC",
}

DEFAULT_CHECKPOINT = REPO_ROOT / "Chakkhu" / "checkpoints" / "best_chakkhu_model.pt"


class ChakkhuRecognizer:
    def __init__(self, device: str = "cpu"):
        from Chakkhu.code.model_loader import load_chakkhu, resolve_model_source
        from Chakkhu.code import read

        self.device = device
        source, _ = resolve_model_source()
        self.checkpoint = str(source)
        self.model, self.tokenizer = load_chakkhu(device=self.device)
        self._read = read
        self._lock = threading.Lock()

    def recognize(self, images: list[Image.Image], beam: int = 4, batch_size: int = 4,
                  on_progress=None) -> list[dict]:
        results = []
        with self._lock:
            for start in range(0, len(images), batch_size):
                chunk = images[start:start + batch_size]
                try:
                    predictions = self._read(
                        self.model, self.tokenizer, chunk, beam=beam,
                        batch=batch_size, confidence=True,
                    )
                    for text, confidence in predictions:
                        results.append({"text": text, "confidence": float(confidence), "error": ""})
                except Exception as exc:
                    for _ in chunk:
                        results.append({"text": "", "confidence": None, "error": f"{type(exc).__name__}: {exc}"})
                if on_progress:
                    on_progress(min(start + len(chunk), len(images)), len(images))
        return results


class CNNAttentionRecognizer:
    def __init__(self, device: str = "cpu"):
        code_dir = REPO_ROOT / "CNN_Attention_Decoder" / "code"
        sys.path.insert(0, str(code_dir))
        import importlib
        module = importlib.import_module("inference")
        checkpoint = REPO_ROOT / "CNN_Attention_Decoder" / "checkpoints" / "cnn_attn_best.pt"
        vocab = REPO_ROOT / "CNN_Attention_Decoder" / "configs" / "vocab.json"
        self.checkpoint = str(checkpoint)
        self.device = device
        if checkpoint.is_file():
            with checkpoint.open("rb") as handle:
                prefix = handle.read(100)
            if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise FileNotFoundError(
                    f"{checkpoint} is a Git LFS pointer, not the downloaded checkpoint. "
                    "Run `git lfs pull` or download/pull the LFS object first."
                )
        original_torch_load = torch.load

        def trusted_legacy_load(*args, **kwargs):
            kwargs["weights_only"] = False
            return original_torch_load(*args, **kwargs)

        torch.load = trusted_legacy_load
        try:
            self.engine = module.Recognizer(checkpoint, vocab, device=device)
        finally:
            torch.load = original_torch_load

    def recognize(self, images: list[Image.Image], beam: int = 4, batch_size: int = 4,
                  on_progress=None) -> list[dict]:
        results = []
        for index, image in enumerate(images):
            try:
                results.append({"text": self.engine.predict(image), "confidence": None, "error": ""})
            except Exception as exc:
                results.append({"text": "", "confidence": None, "error": f"{type(exc).__name__}: {exc}"})
            if on_progress:
                on_progress(index + 1, len(images))
        return results


class CNNTransformerRecognizer:
    def __init__(self, device: str = "cpu"):
        code_dir = REPO_ROOT / "CNN_Transformer_CTC" / "code"
        sys.path.insert(0, str(code_dir))
        from khmer_ocr import KhmerOCR

        source = REPO_ROOT / "CNN_Transformer_CTC"
        self._temp = tempfile.TemporaryDirectory(prefix="khmer_ocr_assets_")
        folder = Path(self._temp.name)
        for name in ("config.json", "vocab.json", "char_lm.json"):
            shutil.copy2(source / "configs" / name, folder / name)
        shutil.copy2(source / "checkpoints" / "model.safetensors", folder / "model.safetensors")
        self.checkpoint = str(source / "checkpoints" / "model.safetensors")
        self.device = device
        self.engine = KhmerOCR(folder, device=device)

    def recognize(self, images: list[Image.Image], beam: int = 4, batch_size: int = 4,
                  on_progress=None) -> list[dict]:
        results = []
        for index, image in enumerate(images):
            try:
                details = self.engine.predict(image, return_details=True)
                results.append({"text": details["text"], "confidence": float(details["confidence"]), "error": ""})
            except Exception as exc:
                results.append({"text": "", "confidence": None, "error": f"{type(exc).__name__}: {exc}"})
            if on_progress:
                on_progress(index + 1, len(images))
        return results


class CRNNRecognizer:
    def __init__(self, device: str = "cpu"):
        code_dir = REPO_ROOT / "CRNN_CTC" / "code"
        model_spec = importlib.util.spec_from_file_location(
            "crnn_demo_model", code_dir / "model.py"
        )
        crnn_model = importlib.util.module_from_spec(model_spec)
        assert model_spec.loader is not None
        model_spec.loader.exec_module(crnn_model)

        inference_spec = importlib.util.spec_from_file_location(
            "crnn_demo_inference", code_dir / "inference.py"
        )
        crnn_inference = importlib.util.module_from_spec(inference_spec)
        assert inference_spec.loader is not None
        previous_model = sys.modules.get("model")
        sys.modules["model"] = crnn_model
        try:
            inference_spec.loader.exec_module(crnn_inference)
        finally:
            if previous_model is None:
                sys.modules.pop("model", None)
            else:
                sys.modules["model"] = previous_model

        source = REPO_ROOT / "CRNN_CTC"
        self._temp = tempfile.TemporaryDirectory(prefix="crnn_assets_")
        folder = Path(self._temp.name)
        shutil.copy2(source / "checkpoints" / "final_crnn_ctc_experiment_A.pth", folder / "final_crnn_ctc_experiment_A.pth")
        shutil.copy2(source / "configs" / "vocabulary.json", folder / "vocabulary.json")
        self.checkpoint = str(source / "checkpoints" / "final_crnn_ctc_experiment_A.pth")
        self.device = device
        self._predict = crnn_inference.predict
        self.bundle = crnn_inference.load_model(device=device, model_dir=str(folder))

    def recognize(self, images: list[Image.Image], beam: int = 4, batch_size: int = 4,
                  on_progress=None) -> list[dict]:
        results = []
        for index, image in enumerate(images):
            try:
                results.append({"text": self._predict(self.bundle, image), "confidence": None, "error": ""})
            except Exception as exc:
                results.append({"text": "", "confidence": None, "error": f"{type(exc).__name__}: {exc}"})
            if on_progress:
                on_progress(index + 1, len(images))
        return results


_recognizers = {}


def get_recognizer(model_name: str):
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name}")
    if model_name not in _recognizers:
        classes = {
            "Chakkhu": ChakkhuRecognizer,
            "CNN + Attention": CNNAttentionRecognizer,
            "CNN + Transformer + CTC": CNNTransformerRecognizer,
            "CRNN + CTC": CRNNRecognizer,
        }
        _recognizers[model_name] = classes[model_name](device="cpu")
    return _recognizers[model_name]
