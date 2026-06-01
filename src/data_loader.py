"""Load the COVID-19 chest X-ray dataset (images + labels)."""

from pathlib import Path

import numpy as np
import pandas as pd


def load_dataset(data_dir="data",
                 images_file="CovidImages.npy",
                 labels_file="CovidLabels.csv"):
    """Load images and labels.

    Parameters
    ----------
    data_dir : str
        Folder containing the dataset files.
    images_file : str
        NumPy file with the image array, shape (N, 128, 128, 3).
    labels_file : str
        CSV file with a single ``Label`` column.

    Returns
    -------
    images : np.ndarray
        Array of shape (N, 128, 128, 3).
    labels : pandas.DataFrame
        DataFrame with a ``Label`` column.
    """
    data_dir = Path(data_dir)
    images = np.load(data_dir / images_file)
    labels = pd.read_csv(data_dir / labels_file)
    return images, labels


if __name__ == "__main__":
    imgs, lbls = load_dataset()
    print("Images shape:", imgs.shape)
    print("Labels shape:", lbls.shape)
    print("Classes:", lbls["Label"].unique())
    print("Class counts:\n", lbls["Label"].value_counts())
