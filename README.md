# Pneumonia detection on chest X-rays: DenseNet-201 in PyTorch

A PyTorch reimplementation of my DenseNet-201 pneumonia classifier (originally TensorFlow/Keras, from the paper *"Addressing the Limitation of VGG19 in Pneumonia Detection using DenseNet Model-201"*, NCRRAC 2024), rebuilt with a stricter evaluation protocol and Grad-CAM explanations.

## Results

Single run, seed 42, on one RTX 4070 Laptop GPU (torch 2.6.0+cu124). It took 16 minutes end to end. Numbers are copied from [`results/metrics.json`](results/metrics.json).

**Held-out test set (624 images: 390 pneumonia, 234 normal)**

| Metric | Threshold 0.06 (chosen on validation, **headline**) | Threshold 0.5 (default, for reference) |
|---|---|---|
| ROC-AUC | **0.991** (95% CI 0.982–0.997) | same |
| PR-AUC | 0.993 | same |
| Accuracy | 93.8% | 96.2% |
| Pneumonia recall (sensitivity) | **99.0%** (386/390) | 97.9% (382/390) |
| Normal recall (specificity) | 85.0% (199/234) | 93.2% (218/234) |
| Precision | 91.7% | 96.0% |
| F1 | 0.952 | 0.970 |

The headline column uses the threshold chosen on validation. The 0.5 column happens to score higher on test, but picking it for that reason would mean tuning on the test set.

Training: 3 epochs with only the head trained (validation AUC 0.978), then fine-tuning stopped early after 8 epochs. The best checkpoint was fine-tuning epoch 5, with validation AUC 0.9997.

**Caveats found while checking the run**
- Validation (AUC 0.9997) is easier than test (0.991), so the test number is the one to quote.
- Train and validation share no patient IDs. Some "person" numbers do appear in both train and test. None match on number plus infection type, and no image files are identical, which suggests the numbers were reused for different patients. Filenames alone can't rule out overlap, though.
- **Grad-CAM is mixed.** On the confident correct pneumonia cases, the heatmaps fall on the lung fields. On the errors in the grid, they fall on the timestamp text, the image corner or the "R" side marker instead. Text and markers like these are known shortcut cues in this dataset.

![Test ROC and confusion matrix](results/roc_confusion.png)

![Grad-CAM on test images: 4 true positives, 2 true negatives, 2 false positives, 2 false negatives](results/gradcam_grid.png)

*Grad-CAM on `denseblock4`. Left to right: 4 correct pneumonia, 2 correct normal, 2 normal scans flagged as pneumonia, and 2 missed pneumonia cases. Labels show the true class and the model's probability.*

## Evaluation protocol

- **Data:** [Kaggle chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (5,856 pediatric chest X-rays).
- **Patient-level split:** the official `val/` folder has only 16 images, so it is merged into `train/`, and 15% of **patients** are held out for validation (`GroupShuffleSplit`). No patient appears in both train and validation.
- **Held-out test:** the official 624-image `test/` folder is scored once, after training and threshold selection are done.
- **Threshold:** chosen on validation (Youden's J) and never tuned on test. Test metrics are reported at that threshold and at 0.5.
- **Metrics:** accuracy, pneumonia recall (sensitivity), normal recall (specificity), precision, F1, ROC-AUC with a 1,000-sample bootstrap 95% CI, PR-AUC, confusion matrix.

## Model and training

- ImageNet-pretrained `torchvision` DenseNet-201, with a new dropout + single-logit head.
- Two phases: 3 epochs with the head only (backbone frozen, lr 1e-3), then up to 12 epochs of full fine-tuning (lr 1e-4, cosine schedule, early stopping on validation AUC).
- AdamW, mixed precision, class-weighted `BCEWithLogitsLoss` for the roughly 3:1 pneumonia-to-normal imbalance.
- Augmentation: random resized crop, rotation of ±10°, brightness and contrast jitter. 224×224 input. Seed 42.
- **Explainability:** Grad-CAM on `denseblock4` for correct and incorrect test predictions.

## Run it

```bash
python -m venv .venv && .venv\Scripts\activate        # Windows (source .venv/bin/activate on Linux/macOS)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python train.py
```

The dataset downloads automatically through `kagglehub`. Outputs go to `results/`: `metrics.json`, `history.csv`, `roc_confusion.png` and `gradcam_grid.png`.
You can also open `pneumonia_densenet201_pytorch.ipynb` in Colab with a T4 GPU and choose Run all.

## Limitations

This is a single-dataset, single-seed academic study on pediatric X-rays from one hospital. It is not a clinical tool. The test set's class balance (390 pneumonia, 234 normal) differs from real-world prevalence.
