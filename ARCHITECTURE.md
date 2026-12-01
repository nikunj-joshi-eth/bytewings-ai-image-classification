# Architecture

1. Download the flower archive into `data/`, hash JPEGs to remove byte-identical duplicates, and create a seeded, per-class 70/15/15 manifest.
2. Train an ImageNet-pretrained EfficientNetB0 at 160 × 160 pixels. Apply rotation, horizontal flips, zoom and brightness during training. The head uses global average pooling, batch normalization and dropout.
3. Fine-tune the final 25 backbone layers, keeping backbone batch normalization frozen. Choose the checkpoint by validation loss and generate learning curves from both training stages.
4. Evaluate that checkpoint once on the test split. Compute Grad-CAM from the last feature map and export a single-image float32 TensorFlow Lite model with softmax output. Training checks Lite predictions against Keras.
5. Streamlit loads `artifacts/flowers.keras` and `artifacts/classes.json`. Lite clients use RGB values in the 0–255 range and the same class ordering.

## Limitations

Exact duplicate removal does not catch resized or recropped copies. Native Windows TensorFlow uses CPU with this setup. Grad-CAM highlights features influencing the model's score.
