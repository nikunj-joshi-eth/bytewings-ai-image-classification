# Flower Species Classification

An independent implementation of the ByteWings Artificial Intelligence internship assignment specifications.

[TensorFlow Flowers](https://www.tensorflow.org/tutorials/load_data/images) contains 3,670 images across five classes. The source includes a CC BY attribution file. Preparation writes observed per-class counts to `reports/dataset.json`.

## Windows quick start

Use 64-bit Python 3.12 and PowerShell from this repository. Pass the exact executable path to `setup.ps1` if Python 3.12 is installed alongside other versions.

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
