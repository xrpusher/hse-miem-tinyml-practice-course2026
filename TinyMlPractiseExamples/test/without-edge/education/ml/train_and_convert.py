from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf
from sklearn.model_selection import train_test_split


def list_data(root: Path):
    class_names = sorted([p.name for p in root.iterdir() if p.is_dir()])
    if not class_names:
        raise RuntimeError(f"No class folders in {root}")

    paths, labels = [], []
    for i, cname in enumerate(class_names):
        for p in (root / cname).glob("*.png"):
            paths.append(p)
            labels.append(i)

    if not paths:
        raise RuntimeError("No images found")

    return paths, labels, class_names


def decode_png(path: tf.Tensor, label: tf.Tensor):
    b = tf.io.read_file(path)
    img = tf.io.decode_png(b, channels=1)                 # uint8
    img = tf.image.convert_image_dtype(img, tf.float32)   # float32 0..1
    return img, label


def make_ds(paths, labels, batch, shuffle):
    ds = tf.data.Dataset.from_tensor_slices(
        (tf.constant([str(p) for p in paths]), tf.constant(labels, tf.int32))
    )
    if shuffle:
        ds = ds.shuffle(min(len(paths), 4000), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(decode_png, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(num_classes: int) -> tf.keras.Model:
    inp = tf.keras.Input(shape=(96, 96, 1), name="image")
    x = tf.keras.layers.Conv2D(8, 3, strides=2, padding="same", activation="relu")(inp)   # 48x48
    x = tf.keras.layers.MaxPool2D()(x)                                                   # 24x24
    x = tf.keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu")(x)   # 12x12
    x = tf.keras.layers.MaxPool2D()(x)                                                   # 6x6
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)              # 6x6
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return tf.keras.Model(inp, out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed_96_gray")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    data_root = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths, labels, class_names = list_data(data_root)

    p_tr, p_tmp, y_tr, y_tmp = train_test_split(
        paths, labels, test_size=0.3, random_state=42, stratify=labels
    )
    p_val, p_te, y_val, y_te = train_test_split(
        p_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp
    )

    ds_tr = make_ds(p_tr, y_tr, args.batch, shuffle=True)
    ds_val = make_ds(p_val, y_val, args.batch, shuffle=False)
    ds_te = make_ds(p_te, y_te, args.batch, shuffle=False)

    model = build_model(len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(ds_tr, validation_data=ds_val, epochs=args.epochs)
    loss, acc = model.evaluate(ds_te)
    print(f"TEST acc={acc:.4f} loss={loss:.4f}")

    (out_dir / "labels.txt").write_text("\n".join(class_names), encoding="utf-8")
    model.save(out_dir / "model_fp32.keras")

    # --- INT8 TFLite ---
    def rep_data():
        for imgs, _ in ds_tr.take(50):
            yield [imgs]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_data
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8

    tflite_int8 = conv.convert()
    (out_dir / "model_int8.tflite").write_bytes(tflite_int8)

    print("Saved artifacts/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
