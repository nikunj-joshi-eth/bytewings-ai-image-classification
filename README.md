# Flower Species Classification

An independent implementation of the ByteWings Artificial Intelligence internship assignment specifications.

[TensorFlow Flowers](https://www.tensorflow.org/tutorials/load_data/images) contains 3,670 images across five classes. The source includes a CC BY attribution file. Preparation writes observed per-class counts to `reports/dataset.json`.

## Windows quick start

Use 64-bit Python 3.11 or 3.12 and PowerShell from this repository. Pass the exact executable path to `setup.ps1` if multiple Python versions are installed.

```powershell
.\setup.ps1
.\run.ps1 pipeline
.\run.ps1 test
.\run.ps1 dashboard -Port 8501
```

Open `http://127.0.0.1:8501`. The pipeline can also be run as separate `prepare`, `train` and `evaluate` steps.

## Artifacts and reports

Datasets and model artifacts are cached locally in `data/` and `artifacts/`. The evaluation scripts write measured results under `reports/`. See [verification status](reports/STATUS.md) for this checkout and [architecture](ARCHITECTURE.md) for experimental design.

The MIT license covers original project code only. Third-party data, pretrained weights and dependencies retain their own terms.


## Reproduce the measured run

After `setup.ps1`, run these commands from the repository root. The first training run downloads ImageNet EfficientNetB0 weights. The exported `artifacts/flowers.tflite` takes a single 160 × 160 RGB float32 image with pixel values in the 0–255 range and returns class probabilities ordered by `artifacts/classes.json`.

```powershell
.\run.ps1 prepare
.\.venv\Scripts\python.exe train.py --head-epochs 3 --fine-epochs 1
.\run.ps1 evaluate
```
