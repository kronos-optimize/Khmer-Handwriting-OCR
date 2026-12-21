# Khmer Handwritten Line OCR: CNN + attention decoder

Final project for the Computer Vision course. Task: given an image of one handwritten text line, output its transcription (Khmer, Latin or mixed). This repository holds the **CNN + attention decoder** model of this group member, trained and evaluated on the class dataset `khmer_hw_ocr_v1.0_gold`, and compared with the zero-shot Netra-OCR baseline.

## Model

- **Encoder:** ResNet34 pretrained on ImageNet (cut after `layer3`, grayscale input, strides in `layer2` and `layer3` changed to (2,1) to keep horizontal detail), then a linear layer and a 1-layer bidirectional GRU.
- **Decoder:** 1-layer GRU decoder with location-aware additive attention, writing one character at a time (greedy decoding at test time).
- **Training:** cross-entropy plus a guided attention loss, teacher forcing decreasing from 1.0 to 0.5, 20% of previous characters hidden, AdamW (learning rate 5e-4), light image augmentation. No CTC.
- **Input:** line image converted to grayscale, resized to height 64 with the aspect ratio kept (width at most 920), pixel values scaled to [-1, 1]. Labels and predictions are Unicode NFC-normalized before scoring.

## Repository layout

```
khmer_hw_ocr_v1.0_gold/   dataset from the instructors (not included, see "Data")
artifacts/                files made by preprocessing: train_clean.csv, val.csv, test.csv, vocab.json, config.json
models/                   trained weights: cnn_attn_best.pt (not in git, see "Trained weights")
Notebooks/
  eda.ipynb               data exploration
  preprocessing.ipynb     cleaning the train split, vocabulary, image size
  training.ipynb          model training
  evaluation.ipynb        Netra-OCR baseline and our model on the test set
  common.py               data loading, NFC, CER/WER metrics, vocabulary, dataset
  model.py                the network
  inference.py            recognize one line image (used by the demo)
test_predictions.csv      predictions of our best model on the test set (line ID, predicted text)
requirements.txt
```

## Setup

Python 3.10 or newer.

```
pip install -r requirements.txt
```

## Data

Download the class dataset `khmer_hw_ocr_v1.0_gold` from the instructors and put the folder in the project root, so that `khmer_hw_ocr_v1.0_gold/train`, `val` and `test` exist. The train / validation / test split is used exactly as released. The test split is never used for training or tuning.

## How to train

Open the notebooks from the `Notebooks/` folder and run them in this order:

1. `preprocessing.ipynb`: cleans the train split, builds the character vocabulary from the cleaned train split, and writes `artifacts/`.
2. `training.ipynb`: trains the model and saves the best checkpoint (lowest validation CER) to `models/cnn_attn_best.pt`. Set `SMOKE_TEST = True` first for a quick check that everything runs, then `False` for the full run. If `models/cnn_attn_last.pt` exists, training resumes from it, so delete it to start a fresh run.

`eda.ipynb` is optional and can be run at any time.

## How to evaluate

Run `evaluation.ipynb`. It runs Netra-OCR (zero-shot) and our model on the same test lines, scores both with CER (main metric) and WER, reports CER separately for Khmer, Latin and mixed lines, shows typical errors, and writes `test_predictions.csv`. Netra-OCR needs `pip install "netra-ocr[cpu]"` (included in `requirements.txt`) and an internet connection the first time, to download its weights.

## Recognize one image

```
python Notebooks/inference.py path/to/line_image.png
```

or from Python:

```python
from inference import Recognizer   # run from the Notebooks/ folder
text = Recognizer().predict("line_image.png")
```

This needs `models/cnn_attn_best.pt` and `artifacts/vocab.json`.

## Trained weights

`cnn_attn_best.pt` (38 MB)

## Training setup

Trained on a Mac using the `mps` GPU backend, about 70 to 140 seconds per epoch. Early stopping ended the run after 12 epochs, and the best epoch (6) had a validation CER of 0.8232. Random seed 42. Hyperparameters are at the top of `training.ipynb`.

## Repository scope

This repository contains only the CNN + attention decoder model. The other group members' models (<LIST THEM>) are in <WHERE?>.

## Results (test split, 217 lines)

Scores use NFC normalization. The test split has 215 Khmer lines, 2 mixed lines and no Latin lines, so CER for Latin cannot be computed and CER for mixed lines is based on only 2 lines.

| Model | CER | WER | CER Khmer | CER mixed |
|---|---|---|---|---|
| Netra-OCR (zero-shot) | 0.5092 | 1.5588 | 0.5081 | 0.6286 |
| CNN + attention decoder (ours) | <FILL IN FROM evaluation.ipynb> | | | |

Training data: 1,586 lines (the 1,606 lines of the class train split after cleaning, which removed 20 lines). No extra datasets were used.


## Limitations

The model did not learn to read the handwriting well. CER on training lines (0.805) is about the same as on validation lines (0.823), so this is not overfitting: the attention decoder did not learn to align the text with the image from only 1,586 training lines. Test CER is 0.8231 against 0.5092 for zero-shot Netra-OCR. Ideas that were not tried because of time: more handwritten data (public Khmer datasets, synthetic printed Khmer for pretraining).