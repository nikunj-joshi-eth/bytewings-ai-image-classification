# Verification

Verified on Windows using 64-bit Python 3.11.15 and CPU inference. Automated tests reported 2 passed.

Four CPU epochs (three frozen-head epochs and one fine-tuning epoch). Verified held-out inference, Grad-CAM overlay, and TensorFlow Lite probability parity. Playwright exercised image upload and captured the resulting prediction.

- [Observed dataset and split sizes](dataset.json)
- [Held-out evaluation](evaluation.json)
- [Artifact reproduction and launch commands](../README.md)
