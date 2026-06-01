"""Preprocessing: BGR->RGB, resize, split, encode, normalize."""

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer


def bgr_to_rgb(images):
    """Convert an array of BGR images (OpenCV default) to RGB."""
    converted = images.copy()
    for i in range(len(converted)):
        converted[i] = cv2.cvtColor(converted[i], cv2.COLOR_BGR2RGB)
    return converted


def resize_images(images, width=64, height=64):
    """Resize every image to (width, height)."""
    dimensions = (width, height)
    resized = [
        cv2.resize(img, dimensions, interpolation=cv2.INTER_LINEAR)
        for img in images
    ]
    return np.array(resized)


def split_data(images, labels, test_size=0.1, random_state=42):
    """Stratified train/test split that preserves class balance."""
    X_train, X_test, y_train, y_test = train_test_split(
        images,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    return X_train, X_test, y_train, y_test


def encode_labels(y_train, y_test):
    """One-hot encode string labels with LabelBinarizer.

    Returns the fitted encoder so predictions can be inverse-transformed.
    """
    enc = LabelBinarizer()
    y_train_encoded = enc.fit_transform(y_train)
    y_test_encoded = enc.transform(y_test)
    return y_train_encoded, y_test_encoded, enc


def normalize(images):
    """Scale pixel values from [0, 255] to [0, 1]."""
    return images.astype("float32") / 255.0


def prepare(images, labels, width=64, height=64, test_size=0.1, random_state=42):
    """Run the full preprocessing pipeline end to end.

    Returns a dict with normalized splits and the fitted label encoder.
    """
    images = bgr_to_rgb(images)
    images = resize_images(images, width, height)

    label_values = labels["Label"] if hasattr(labels, "columns") else labels
    X_train, X_test, y_train, y_test = split_data(
        images, label_values, test_size, random_state
    )
    y_train_encoded, y_test_encoded, enc = encode_labels(y_train, y_test)

    return {
        "X_train": normalize(X_train),
        "X_test": normalize(X_test),
        "X_test_raw": X_test,            # un-normalized, for display
        "y_train": y_train_encoded,
        "y_test": y_test_encoded,
        "encoder": enc,
    }
