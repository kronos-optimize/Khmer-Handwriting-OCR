import sys
import torch
from pathlib import Path
from chakkhu import load, read
from chakkhu.khnormal import khnormal

class ChakkhuInference:
    def __init__(self, model_dir_path, checkpoint_path, device=None):
        # Initialize and load the fine-tuned Chakkhu model.
        # :param model_dir_path: Directory containing config.json and tokenizer.json
        # :param checkpoint_path: Path to best_chakkhu_model.pt
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading Chakkhu model onto {self.device}...")

        # Load base structural model and tokenizer
        self.model, self.tokenizer = load(str(model_dir_path), device=self.device)

        # Load fine-tuned weights
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.eval()
        print("Fine-tuned weights loaded successfully.")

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