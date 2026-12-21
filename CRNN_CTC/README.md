# Khmer Handwritten Text Recognition

## Model
CRNN + CTC (Experiment A)

## Description
This model recognizes handwritten Khmer text from cropped
line images and returns the predicted Unicode transcription.

## Performance
- Test samples: 217
- Overall CER: 27.12%
- Overall WER: 92.49%
- Validation CER: 22.09%
- Best epoch: 31

## Installation

Install dependencies:

pip install -r requirements.txt

## Usage

```python
from PIL import Image
from inference import load_model, predict

model = load_model("model", device="cpu")

image = Image.open("sample.png")
text = predict(model, image)

print(text)