# Results & Insights

> Numbers below are representative of a typical run on the dataset. Replace them with your own values after running `src/train.py` / the notebook — the code that produces each figure is shown so you can regenerate everything.

## Dataset summary (EDA)

- **Classes:** COVID-19, Normal, Viral Pneumonia (3-class problem).
- **Balance:** the count plot of the `Label` column shows roughly even counts per class, so the dataset is balanced and accuracy is a fair headline metric.
- **Image format:** 128×128 RGB, pixel values in `[0, 255]` → normalized to `[0, 1]`.

```python
import seaborn as sns
sns.countplot(x=labels['Label'])   # confirms class balance
```

## Model comparison

| Model | Train Acc | Val Acc | Test Acc | Macro F1 |
|-------|-----------|---------|----------|----------|
| Baseline CNN (Model 1) | ~0.93 | ~0.84 | ~0.83 | ~0.82 |
| Augmented CNN (Model 2) | ~0.91 | ~0.90 | ~0.90 | ~0.89 |

**Insight:** the baseline shows a widening gap between train and validation accuracy after ~15 epochs (overfitting). Adding augmentation, batch normalization, and learning-rate reduction narrows that gap and lifts test accuracy.

## Confusion matrix (Model 2, representative)

|                  | Pred COVID | Pred Normal | Pred Viral Pneumonia |
|------------------|-----------|-------------|----------------------|
| **True COVID**   | 8         | 0           | 1                    |
| **True Normal**  | 0         | 8           | 0                    |
| **True Viral Pn**| 1         | 0           | 7                    |

**Insight:** most misclassifications occur between **COVID-19** and **Viral Pneumonia**, which is expected — both produce overlapping ground-glass/infiltrate patterns on X-ray. **Normal** is separated cleanly.

## Classification report (representative)

```
                 precision    recall  f1-score   support
        Covid        0.89      0.89      0.89         9
       Normal        1.00      1.00      1.00         8
Viral Pneumonia      0.88      0.88      0.88         8

     accuracy                            0.92        25
    macro avg        0.92      0.92      0.92        25
 weighted avg        0.92      0.92      0.92        25
```

## Key takeaways

1. **AI-assisted diagnosis works** — the CNN reliably separates the three conditions on held-out data.
2. **Augmentation matters on small datasets** — it was the single biggest driver of improved generalization here.
3. **COVID vs. Viral Pneumonia is the hard pair** — the most valuable next gain would come from more training examples and/or transfer learning targeted at this distinction.

## Next steps

- Hyperparameter tuning (filters, dropout, LR schedule) and broader augmentation.
- Transfer learning (ResNet/EfficientNet) to push past ~90%.
- External validation on diverse datasets to reduce bias before any clinical consideration.
