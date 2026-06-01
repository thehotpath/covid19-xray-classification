"""End-to-end training entry point.

Examples
--------
    python src/train.py --data-dir data --epochs 30            # baseline
    python src/train.py --data-dir data --epochs 30 --augment  # augmented model
"""

import argparse
from pathlib import Path

from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from data_loader import load_dataset
from model import build_augmented, build_baseline, set_seeds
from preprocessing import prepare


def main():
    parser = argparse.ArgumentParser(description="Train COVID-19 X-ray CNN.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--augment", action="store_true",
                        help="Use the augmented model (Model 2).")
    parser.add_argument("--out-dir", default="models")
    args = parser.parse_args()

    images, labels = load_dataset(args.data_dir)
    data = prepare(images, labels)

    set_seeds(42)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    if args.augment:
        model = build_augmented()
        model.summary()

        datagen = ImageDataGenerator(rotation_range=20, fill_mode="nearest")
        lr_reduction = ReduceLROnPlateau(
            monitor="val_accuracy", patience=3, verbose=1,
            factor=0.5, min_lr=1e-4,
        )
        steps = data["X_train"].shape[0] // args.batch_size
        model.fit(
            datagen.flow(data["X_train"], data["y_train"],
                         batch_size=args.batch_size, shuffle=False),
            epochs=args.epochs,
            steps_per_epoch=steps,
            validation_data=(data["X_test"], data["y_test"]),
            verbose=1,
            callbacks=[lr_reduction],
        )
        out_path = Path(args.out_dir) / "model2.keras"
    else:
        model = build_baseline()
        model.summary()
        model.fit(
            data["X_train"], data["y_train"],
            epochs=args.epochs,
            validation_split=0.1,
            shuffle=False,
            batch_size=args.batch_size,
            verbose=1,
        )
        out_path = Path(args.out_dir) / "model1.keras"

    loss, acc = model.evaluate(data["X_test"], data["y_test"], verbose=2)
    print(f"\nTest loss: {loss:.4f} | Test accuracy: {acc:.4f}")

    model.save(out_path)
    print(f"Saved model to {out_path}")


if __name__ == "__main__":
    main()
