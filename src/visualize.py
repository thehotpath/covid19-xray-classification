"""EDA plots and single-image prediction visualization."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_images(images, labels, rows=3, cols=4):
    """Plot a grid of random images with their class labels."""
    keys = dict(labels["Label"])
    fig = plt.figure(figsize=(10, 8))
    for i in range(cols):
        for j in range(rows):
            idx = np.random.randint(0, len(labels))
            ax = fig.add_subplot(rows, cols, i * rows + j + 1)
            ax.imshow(images[idx, :])
            ax.set_title(keys[idx])
            ax.axis("off")
    plt.tight_layout()
    return fig


def plot_class_distribution(labels):
    """Count plot of the target variable to check for class imbalance."""
    fig, ax = plt.subplots()
    sns.countplot(x=labels["Label"], ax=ax)
    plt.xticks(rotation="vertical")
    plt.tight_layout()
    return fig


def plot_training_history(history):
    """Plot train vs. validation accuracy across epochs."""
    fig, ax = plt.subplots()
    ax.plot(history.history["accuracy"])
    ax.plot(history.history["val_accuracy"])
    ax.set_title("Model Accuracy")
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Epoch")
    ax.legend(["Train", "Validation"], loc="upper left")
    return fig


def predict_single(model, encoder, X_test_raw, X_test_norm, index):
    """Show one test image with its predicted and true labels."""
    plt.figure(figsize=(2, 2))
    plt.imshow(X_test_raw[index])
    plt.axis("off")
    plt.show()

    img = X_test_norm[index].reshape(1, 64, 64, 3)
    pred = encoder.inverse_transform(model.predict(img))
    print("Predicted Label:", pred)
    return pred
