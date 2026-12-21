
import json
import unicodedata
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import CRNN


def normalize_text(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u200b", "")
    return " ".join(text.split())


def preprocess(image, target_height=64):
    image = image.convert("L")
    arr = np.asarray(image).copy()

    border = np.concatenate([
        arr[0, :],
        arr[-1, :],
        arr[:, 0],
        arr[:, -1]
    ])

    if float(np.median(border)) < 127:
        arr = 255 - arr

    image = Image.fromarray(arr)

    width, height = image.size
    resized_width = max(
        4, round(width * target_height / height)
    )

    image = image.resize(
        (resized_width, target_height),
        Image.Resampling.LANCZOS
    )

    image_array = np.asarray(
        image, dtype=np.float32
    ) / 255.0

    tensor = torch.from_numpy(
        image_array
    ).unsqueeze(0)

    padded_width = ((resized_width + 3) // 4) * 4

    padded = torch.ones(
        (1, target_height, padded_width),
        dtype=torch.float32
    )

    padded[:, :, :resized_width] = tensor

    input_length = resized_width // 4

    return (
        padded.unsqueeze(0),
        torch.tensor([input_length], dtype=torch.long)
    )


def decode_greedy(log_probs, input_length, idx_to_char):
    predictions = log_probs[:input_length, 0]
    predictions = predictions.argmax(dim=-1).cpu().tolist()

    output = []
    previous = None

    for index in predictions:
        if index != previous and index != 0:
            output.append(idx_to_char[index])

        previous = index

    return normalize_text("".join(output))


def load_model(device="cpu", model_dir="model"):
    model_dir = Path(model_dir)

    checkpoint_path = (
        model_dir / "final_crnn_ctc_experiment_A.pth"
    )

    vocabulary_path = model_dir / "vocabulary.json"

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    if not vocabulary_path.exists():
        raise FileNotFoundError(vocabulary_path)

    device = torch.device(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    config = checkpoint["model_config"]

    with open(vocabulary_path, "r", encoding="utf-8") as f:
        vocabulary = json.load(f)

    idx_to_char = {
        int(k): v
        for k, v in vocabulary["idx_to_char"].items()
    }

    model = CRNN(
        num_classes=int(config["num_classes"]),
        hidden_size=int(config["hidden_size"]),
        num_layers=int(config["num_layers"])
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(device)
    model.eval()

    return {
        "model": model,
        "device": device,
        "idx_to_char": idx_to_char,
        "target_height": int(config["image_height"])
    }


@torch.inference_mode()
def predict(model_bundle, image: Image.Image):
    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image")

    tensor, input_length = preprocess(
        image,
        model_bundle["target_height"]
    )

    tensor = tensor.to(model_bundle["device"])

    log_probs = model_bundle["model"](
        tensor,
        input_length
    )

    return decode_greedy(
        log_probs,
        int(input_length.item()),
        model_bundle["idx_to_char"]
    )
