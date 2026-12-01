import argparse
import json
from pathlib import Path

import tensorflow as tf

from flowers import ARTIFACTS, MODEL, SIZE, build, dataset, read_manifest


def compile_model(model, rate):
    model.compile(optimizer=tf.keras.optimizers.Adam(rate),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--fine-epochs", type=int, default=5)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    print("TensorFlow GPUs:", tf.config.list_physical_devices("GPU"))
    manifest = read_manifest()
    model, backbone = build(len(manifest["classes"]))
    train, val = [dataset(manifest, split) for split in ("train", "validation")]
    history = {}
    best_loss = float("inf")
    ARTIFACTS.mkdir(exist_ok=True)
    for stage, epochs, rate in (("head", args.head_epochs, 1e-3), ("fine", args.fine_epochs, 1e-5)):
        if stage == "fine":
            backbone.trainable = True
            for layer in backbone.layers:
                layer.trainable = False
            for layer in backbone.layers[-25:]:
                layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)
        compile_model(model, rate)
        callback = tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)
        result = model.fit(train, validation_data=val, epochs=epochs, callbacks=[callback])
        history[stage] = result.history
        loss = model.evaluate(val, verbose=0)[0]
        if loss < best_loss:
            model.save(MODEL)
            best_loss = loss
    (ARTIFACTS / "classes.json").write_text(json.dumps(manifest["classes"]), encoding="utf-8")
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    (reports / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    selected = tf.keras.models.load_model(MODEL, compile=False)

    @tf.function(input_signature=[tf.TensorSpec([1, SIZE, SIZE, 3], tf.float32)])
    def predict(images):
        return tf.nn.softmax(selected(images, training=False))

    # Freezing variables avoids resource-variable dependencies in the mobile model.
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    concrete = convert_variables_to_constants_v2(predict.get_concrete_function())
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
    (ARTIFACTS / "flowers.tflite").write_bytes(converter.convert())
    interpreter = tf.lite.Interpreter(model_path=str(ARTIFACTS / "flowers.tflite"))
    interpreter.allocate_tensors()
    images, _ = next(iter(val))
    batch = images[:1]
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], batch.numpy())
    interpreter.invoke()
    tf.debugging.assert_near(interpreter.get_tensor(interpreter.get_output_details()[0]["index"]),
                             predict(batch), atol=1e-4)


if __name__ == "__main__":
    main()
