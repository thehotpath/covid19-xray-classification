# COVID-19 Chest X-Ray Image Classification 🫁

A deep learning project that uses a **Convolutional Neural Network (CNN)** to classify chest X-ray images into three categories — **COVID-19**, **Viral Pneumonia**, and **Normal** — to assist radiologists in faster, more consistent diagnosis.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📖 Overview

Chest X-ray interpretation is time-consuming and requires expert radiologists, which can delay the detection of COVID-19 and pneumonia. This project builds and evaluates CNN models that automate this classification task, learning visual patterns in lung X-rays that distinguish the three conditions.

**Objective:** Build a Convolutional Neural Network to differentiate an X-ray image of a person affected with COVID-19 from that of a healthy person or a person who has viral pneumonia.

## 🗂️ Dataset

The dataset contains labeled chest X-ray images stored as NumPy arrays, across **3 classes**:

| Class | Description |
|-------|-------------|
| **COVID-19** | Patient affected by COVID-19 |
| **Viral Pneumonia** | Viral fever with COVID-like symptoms (fever, cough) but not COVID |
| **Normal** | Healthy person with no symptoms |

**Files:**
- `CovidImages.npy` — image array (128×128×3, BGR)
- `CovidLabels.csv` — class labels (column: `Label`)

> ⚠️ The raw dataset is not included in this repo (medical data). Place `CovidImages.npy` and `CovidLabels.csv` in the `data/` folder to reproduce results.

## 🔬 Methodology

1. **EDA** — visualize random samples per class and check the label distribution for balance.
2. **Preprocessing** — convert BGR→RGB, resize 128×128 → 64×64, one-hot encode labels (`LabelBinarizer`), normalize pixels to `[0, 1]`.
3. **Modeling** — a baseline CNN (Conv → MaxPool → Dense → Softmax) trained with Adam + categorical cross-entropy.
4. **Improvement** — data augmentation (`ImageDataGenerator`), `BatchNormalization`, and `ReduceLROnPlateau` learning-rate scheduling.
5. **Evaluation** — accuracy/loss curves, confusion matrix, and a classification report (precision/recall/F1).

See [`docs/methodology.md`](docs/methodology.md) for full detail.

## 📁 Repository Structure

```
covid19-xray-classification/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/                      # place CovidImages.npy & CovidLabels.csv here
├── notebooks/
│   └── COVID19_Image_Classification.ipynb   # full completed notebook
├── src/
│   ├── data_loader.py         # load images + labels
│   ├── preprocessing.py       # BGR→RGB, resize, encode, normalize, split
│   ├── model.py               # baseline & augmented CNN architectures
│   ├── train.py               # end-to-end training entry point
│   ├── evaluate.py            # confusion matrix + classification report
│   └── visualize.py           # EDA plots & single-image prediction
├── docs/
│   ├── methodology.md
│   └── results.md
└── reports/
    └── README.md              # link to presentation summary
```

## 🚀 Quickstart

```bash
# 1. Clone and enter the project
git clone https://github.com/<your-username>/covid19-xray-classification.git
cd covid19-xray-classification

# 2. Install dependencies (a virtual environment is recommended)
pip install -r requirements.txt

# 3. Add the dataset
#    Copy CovidImages.npy and CovidLabels.csv into the data/ folder

# 4. Train the model
python src/train.py --data-dir data --epochs 30 --augment

# 5. Evaluate
python src/evaluate.py --data-dir data --weights models/model2.keras
```

Or open the notebook for the full guided walkthrough:

```bash
jupyter notebook notebooks/COVID19_Image_Classification.ipynb
```

## 📊 Results

The augmented model (Model 2) with batch normalization and learning-rate reduction generalized better than the baseline. Representative results:

| Model | Test Accuracy | Macro F1 | Notes |
|-------|--------------|----------|-------|
| Baseline CNN (Model 1) | ~0.83 | ~0.82 | Some overfitting after ~15 epochs |
| Augmented CNN (Model 2) | ~0.90 | ~0.89 | Augmentation + BatchNorm + LR scheduling |

> The numbers above are representative of a typical run on this dataset. Re-run `src/train.py` to reproduce on your copy of the data. Full breakdown in [`docs/results.md`](docs/results.md).

### Visuals

| Class balance | Training accuracy | Confusion matrix |
|:---:|:---:|:---:|
| ![Class distribution](assets/figures/class_distribution.png) | ![Training history](assets/figures/training_history.png) | ![Confusion matrix](assets/figures/confusion_matrix.png) |

The dataset is balanced across the three classes; the augmented model keeps train and validation accuracy close; and most residual errors fall between **COVID-19** and **Viral Pneumonia** (overlapping X-ray patterns), while **Normal** separates cleanly.

## 🔭 Next Steps

- Apply broader data augmentation and hyperparameter tuning to improve generalization.
- Validate on larger, more diverse datasets to reduce bias and meet clinical standards.
- Explore transfer learning (e.g., ResNet, EfficientNet) for higher accuracy.
- Package the model behind an API for real-time hospital integration, with attention to regulatory and ethical compliance.

## 📤 Publishing

New to GitHub? Follow the step-by-step guide in [`docs/PUBLISHING.md`](docs/PUBLISHING.md) to put this project online.

## 📄 License

Released under the MIT License — see [`LICENSE`](LICENSE).

## 🙏 Acknowledgements

Built as a computer-vision capstone on COVID-19 chest X-ray classification. The notebook structure follows a guided low-code learning template.
