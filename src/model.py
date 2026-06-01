"""CNN architectures for COVID-19 X-ray classification."""

import random

import numpy as np
import tensorflow as tf
from tensorflow.keras import backend
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam


def set_seeds(seed=42):
    """Make training reproducible."""
    backend.clear_session()
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)


def build_baseline(input_shape=(64, 64, 3), num_classes=3):
    """Baseline CNN (Model 1): three conv blocks + dense head."""
    model = Sequential()
    model.add(Conv2D(128, (3, 3), activation="relu", padding="same",
                     input_shape=input_shape))
    model.add(MaxPooling2D((2, 2), padding="same"))

    model.add(Conv2D(64, (3, 3), activation="relu", padding="same"))
    model.add(MaxPooling2D((2, 2), padding="same"))

    model.add(Conv2D(32, (3, 3), activation="relu", padding="same"))
    model.add(MaxPooling2D((2, 2), padding="same"))

    model.add(Flatten())
    model.add(Dense(16, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(num_classes, activation="softmax"))

    model.compile(optimizer=Adam(), loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def build_augmented(input_shape=(64, 64, 3), num_classes=3):
    """Improved CNN (Model 2): adds BatchNormalization, paired with
    data augmentation and ReduceLROnPlateau during training."""
    model = Sequential()
    model.add(Conv2D(64, (3, 3), activation="relu", padding="same",
                     input_shape=input_shape))
    model.add(MaxPooling2D((2, 2), padding="same"))

    model.add(Conv2D(32, (3, 3), activation="relu", padding="same"))
    model.add(MaxPooling2D((2, 2), padding="same"))
    model.add(BatchNormalization())

    model.add(Flatten())
    model.add(Dense(16, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(num_classes, activation="softmax"))

    model.compile(optimizer=Adam(), loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model
