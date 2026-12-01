import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from flowers import MODEL, dataset, read_manifest


def main():
    manifest = read_manifest()
    classes = manifest["classes"]
    model = tf.keras.models.load_model(MODEL, compile=False)
    labels, predictions = [], []
    for images, targets in dataset(manifest, "test"):
        labels.extend(targets.numpy())
        predictions.extend(np.argmax(model(images, training=False), axis=1))
    reports = Path("reports")
    result = classification_report(labels, predictions, labels=range(len(classes)),
                                   target_names=classes, zero_division=0, output_dict=True)
    result["test_images"] = len(labels)
    (reports / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    ConfusionMatrixDisplay.from_predictions(labels, predictions, labels=range(len(classes)),
                                            display_labels=classes, xticks_rotation=35)
    plt.tight_layout()
    plt.savefig(reports / "confusion.png", dpi=150)
    plt.close()
    history = json.loads((reports / "history.json").read_text(encoding="utf-8"))
    figure, panels = plt.subplots(1, 2, figsize=(10, 4))
    for panel, metric in zip(panels, ("accuracy", "loss")):
        for prefix, label in (("", "Training"), ("val_", "Validation")):
            series = [value for stage in history.values() for value in stage[prefix + metric]]
            panel.plot(range(1, len(series) + 1), series, label=label)
        panel.axvline(len(history["head"][metric]) + 0.5, color="gray", linestyle=":")
        panel.set(xlabel="Epoch", ylabel=metric.title())
        panel.legend()
    figure.tight_layout()
    figure.savefig(reports / "learning_curves.png", dpi=150)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
