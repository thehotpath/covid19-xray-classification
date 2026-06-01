# Methodology

This document describes the end-to-end pipeline used to classify chest X-ray images into **COVID-19**, **Normal**, and **Viral Pneumonia**.

## 1. Data loading

Images are stored as a single NumPy array (`CovidImages.npy`) of shape `(N, 128, 128, 3)` and labels in `CovidLabels.csv` with a single `Label` column. They are read with `np.load` and `pd.read_csv`.

```python
images = np.load("data/CovidImages.npy")
labels = pd.read_csv("data/CovidLabels.csv")
print(images.shape, labels.shape)
```

## 2. Exploratory Data Analysis (EDA)

- **Sample visualization** — random images are plotted in a 3×4 grid with their class labels to confirm diagnostic quality and visual differences between classes.
- **Class balance** — a count plot of the `Label` column confirms the dataset is balanced across the three classes, so accuracy is a meaningful metric and no class re-weighting is required.

## 3. Preprocessing

| Step | What | Why |
|------|------|-----|
| BGR → RGB | `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` | OpenCV loads images in BGR; convert so colors display/feed correctly. |
| Resize | 128×128 → 64×64 via `cv2.resize` | Smaller inputs reduce compute and memory while keeping diagnostic features. |
| Train/val/test split | `train_test_split`, `test_size=0.1`, `stratify=labels` | Stratifying preserves class balance across splits. |
| Label encoding | `LabelBinarizer` (one-hot) | Multi-class softmax output needs one-hot targets. |
| Normalization | `pixels / 255.0` → `[0, 1]` | Speeds convergence and stabilizes training. |

## 4. Model architecture

### Baseline CNN (Model 1)
```
Conv2D(128, 3x3, relu, same) → MaxPool(2x2)
Conv2D(64,  3x3, relu, same) → MaxPool(2x2)
Conv2D(32,  3x3, relu, same) → MaxPool(2x2)
Flatten → Dense(16, relu) → Dropout(0.3) → Dense(3, softmax)
```
- **Optimizer:** Adam
- **Loss:** categorical cross-entropy
- **Metric:** accuracy

### Augmented CNN (Model 2)
Adds robustness on top of the baseline:
- `ImageDataGenerator(rotation_range=20, fill_mode='nearest')` for on-the-fly augmentation.
- `BatchNormalization` after the second conv block to stabilize activations.
- `ReduceLROnPlateau(monitor='val_accuracy', patience=3, factor=0.5, min_lr=1e-4)` to lower the learning rate when validation accuracy stalls.

## 5. Training

Both models train for 30 epochs with a batch size of 64. The baseline uses an internal `validation_split=0.1`; the augmented model validates against the held-out test set while consuming augmented batches from the generator.

## 6. Evaluation

- **Accuracy/loss curves** across epochs to diagnose over/underfitting.
- **Confusion matrix** (`tf.math.confusion_matrix`) over the 3 classes.
- **Classification report** (`sklearn.metrics.classification_report`) for per-class precision, recall, and F1.
- **Single-image prediction** with `enc.inverse_transform` to map probabilities back to class names.

## 7. Model selection

Model 2 is selected as the final model: augmentation, batch normalization, and adaptive learning-rate reduction reduce overfitting and improve test-set generalization relative to the baseline.
