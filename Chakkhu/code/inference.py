import torch
try:
    from . import read
    from .khnormal import khnormal
    from .model_loader import load_chakkhu
except ImportError:
    from __init__ import read
    from khnormal import khnormal
    from model_loader import load_chakkhu

class ChakkhuInference:
    def __init__(self, model_dir_path=None, checkpoint_path=None, device=None):
        """Initialize Chakkhu; model_dir_path/checkpoint_path override environment config."""
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading Chakkhu model onto {self.device}...")

        if model_dir_path is not None or checkpoint_path is not None:
            import os
            selected = checkpoint_path or model_dir_path
            os.environ["CHAKKHU_MODEL_PATH"] = str(selected)
        self.model, self.tokenizer = load_chakkhu(device=self.device)
        print("Chakkhu weights loaded successfully.")

    def predict(self, image_paths, beam_size=4, batch_size=8):
        # Transcribe handwriting images to Khmer Unicode
        # :param image_paths: List of filepaths to handwriting images
        # :return: List of normalized text transcriptions
        predictions = read(
            self.model,
            self.tokenizer,
            image_paths,
            beam=beam_size,
            batch=batch_size,
            checker=None
        )
        # Clean text outputs
        return [khnormal(pred) for pred in predictions]