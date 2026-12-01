import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

SIZE = 160
ARTIFACTS = Path("artifacts")
MODEL = ARTIFACTS / "flowers.keras"


def read_manifest():
    return json.loads(Path("data/manifest.json").read_text(encoding="utf-8"))


def decode(path, label):
    image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    return tf.image.resize(image, (SIZE, SIZE)), label


def dataset(manifest, split, batch=32):
    paths, labels = zip(*manifest["splits"][split])
    values = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if split == "train":
        values = values.shuffle(len(paths), seed=42)
    return values.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)


def build(classes, weights="imagenet"):
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomBrightness(0.2),
    ], name="augmentation")
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False, weights=weights, input_shape=(SIZE, SIZE, 3))
    backbone.trainable = False
    inputs = tf.keras.Input((SIZE, SIZE, 3))
    features = backbone(augmentation(inputs), training=False)
    features = tf.keras.layers.Activation("linear", name="cam_features")(features)
    pooled = tf.keras.layers.GlobalAveragePooling2D()(features)
    pooled = tf.keras.layers.BatchNormalization()(pooled)
    pooled = tf.keras.layers.Dropout(0.35)(pooled)
    logits = tf.keras.layers.Dense(classes, name="logits")(pooled)
    return tf.keras.Model(inputs, logits), backbone


def grad_cam(model, batch, class_index):
    probe = tf.keras.Model(model.inputs, [model.get_layer("cam_features").output, model.output])
    with tf.GradientTape() as tape:
        tape.watch(batch)
        features, logits = probe(batch, training=False)
        score = logits[:, class_index]
    weights = tf.reduce_mean(tape.gradient(score, features), axis=(1, 2), keepdims=True)
    heat = tf.nn.relu(tf.reduce_sum(features * weights, axis=-1))[0]
    return tf.math.divide_no_nan(heat, tf.reduce_max(heat)).numpy()


def infer(model, image):
    image = ImageOps.exif_transpose(image).convert("RGB").resize((SIZE, SIZE))
    batch = tf.convert_to_tensor(np.asarray(image)[None], dtype=tf.float32)
    probabilities = tf.nn.softmax(model(batch, training=False))[0].numpy()
    heat = grad_cam(model, batch, int(probabilities.argmax()))
    overlay = np.asarray(image, dtype=float)
    red = np.array([255, 36, 12])
    alpha = tf.image.resize(heat[..., None], (SIZE, SIZE)).numpy() * 0.65
    return probabilities, image, Image.fromarray((overlay * (1 - alpha) + red * alpha).astype("uint8"))
