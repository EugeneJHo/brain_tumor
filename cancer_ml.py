"""
Train a CNN to classify brain tumor MRI images using TensorFlow/Keras.

Expected folder structure (defaults):
  ./Training/<class_name>/*.png|jpg|jpeg
  ./Testing/<class_name>/*.png|jpg|jpeg

The script auto-detects binary vs multi-class classification from the number of
subfolders under Training/ (class names). It trains with a validation split and
evaluates on Testing/ with confusion matrix + classification report.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix


def build_model(num_classes: int, image_size: tuple[int, int]) -> tf.keras.Model:
    if num_classes < 2:
        raise ValueError(
            f"Need at least 2 classes (found {num_classes}). "
            "Check your Training/ folder has >=2 class subfolders."
        )

    inputs = tf.keras.Input(shape=(*image_size, 3))
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)

    x = tf.keras.layers.Conv2D(32, 3, activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(128, 3, activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    if num_classes == 2:
        outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
        loss = "binary_crossentropy"
        metrics = [tf.keras.metrics.BinaryAccuracy(name="accuracy")]
    else:
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
        loss = tf.keras.losses.SparseCategoricalCrossentropy()
        metrics = [tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")]

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss=loss, metrics=metrics)
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=str, default="Training", help="Training data directory")
    parser.add_argument("--test-dir", type=str, default="Testing", help="Test data directory")
    parser.add_argument("--image-size", type=int, nargs=2, default=[224, 224], help="Image size: H W")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-split", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    train_dir = Path(args.train_dir).resolve()
    test_dir = Path(args.test_dir).resolve()
    image_size = (int(args.image_size[0]), int(args.image_size[1]))

    if not train_dir.exists():
        raise FileNotFoundError(f"Train dir not found: {train_dir}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Test dir not found: {test_dir}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        image_size=image_size,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
        validation_split=args.val_split,
        subset="training",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        image_size=image_size,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
        validation_split=args.val_split,
        subset="validation",
    )

    class_names = list(train_ds.class_names)
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}")

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        image_size=image_size,
        batch_size=args.batch_size,
        shuffle=False,
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)
    test_ds = test_ds.cache().prefetch(buffer_size=autotune)

    model = build_model(num_classes=num_classes, image_size=image_size)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    eval_metrics = model.evaluate(test_ds, verbose=0)
    metric_names = model.metrics_names
    print("Test metrics:", dict(zip(metric_names, eval_metrics)))

    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    y_prob = model.predict(test_ds, verbose=0)

    if num_classes == 2:
        y_pred = (y_prob.reshape(-1) >= 0.5).astype(int)
    else:
        y_pred = np.argmax(y_prob, axis=1)

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))


if __name__ == "__main__":
    main()