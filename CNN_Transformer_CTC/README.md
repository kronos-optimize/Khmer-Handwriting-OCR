# Khmer handwritten text recognition

Extract this inference package. Install requirements.txt in your Python environment.
Use a single cropped line, word or character:

    from khmer_ocr import KhmerOCR
    ocr = KhmerOCR("path/to/Final_Khmer_OCR_Model", device="cpu")
    print(ocr.predict("line.png"))
    result = ocr.predict("page.png", bbox=(x1,y1,x2,y2), return_details=True)

The crop coordinates use EXIF-corrected original image pixels, not resized browser
coordinates. Convert the user's rectangle to original image coordinates in the UI.
The result contains text and a heuristic acoustic confidence (not calibrated).
If whole pages are uploaded, crop individual lines before calling the recognizer.
Initialize the model once at application startup; reuse for subsequent requests.
No training datasets or Internet are required at inference.

The model is a multi-scale ResNet18 CNN, Transformer encoder and hybrid Khmer CTC.
See metrics.json for measured validation/test results and source availability.
Private course use only. Do not publish class transcripts, images, or derived
model assets without appropriate course permission. Consult public data licenses.

Sources:
- Thareah/khmer-handwriting (dataset card: MIT)
- SoyVitou/khmer-handwritten-dataset-4.2k (dataset card: MIT)
- LaySopanha/Khmer-Handwritten-Dataset (if available; see repository license)
- SoyVitou/KhmerSynthetic1M (dataset card: Apache-2.0)
- KimkosalYon/khmer-ocr-200k-siemreap-arial (optional fallback; dataset card: MIT)
- Google Fonts (SIL Open Font License), torchvision ResNet18 ImageNet weights
