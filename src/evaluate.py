"""Evaluate a trained model: confusion matrix + classification report."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn import metrics
from tensorflow.keras.models import load_model

from data_loader import load_dataset
from preprocessing import prepare

CLASS_NAMES = ["Covid", "Normal", "Viral Pneumonia"]


def plot_confusion_matrix(y_true_arg, y_pred_arg, class_names=CLASS_NAMES):
    """Plot a confusion matrix heatmap."""
    cm = tf.math.confusion_matrix(y_true_arg, y_pred_arg)
    f, ax = plt.subplots(figsize=(8, 8))
    sns.heatmap(cm, annot=True, linewidths=.4, fmt="d", square=True, ax=ax)
    ax.set_xlabel("Predicted labels")
    ax.set_ylabel("True labels")
    ax.set_title("Confusion Matrix")
    ax.xaxis.set_ticklabels(class_names, rotation=20)
    ax.yaxis.set_ticklabels(class_names, rotation=20)
    plt.tight_layout()
    return f


def evaluate(model, X_test, y_test_encoded):
    """Print accuracy/loss, classification report, and show confusion matrix."""
    loss, acc = model.evaluate(X_test, y_test_encoded, verbose=2)
    print(f"Test loss: {loss:.4f} | Test accuracy: {acc:.4f}\n")

    y_pred = model.predict(X_test)
    y_pred_arg = np.argmax(y_pred, axis=1)
    y_test_arg = np.argmax(y_test_encoded, axis=1)

    print(metrics.classification_report(
        y_test_arg, y_pred_arg, target_names=CLASS_NAMES))

    fig = plot_confusion_matrix(y_test_arg, y_pred_arg)
    return fig


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained CNN.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--weights", required=True, help="Path to .keras model.")
    args = parser.parse_args()

    images, labels = load_dataset(args.data_dir)
    data = prepare(images, labels)

    model = load_model(args.weights)
    fig = evaluate(model, data["X_test"], data["y_test"])
    fig.savefig("confusion_matrix.png", dpi=150)
    print("Saved confusion_matrix.png")


if __name__ == "__main__":
    main()
