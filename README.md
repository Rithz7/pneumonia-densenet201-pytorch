# Pneumonia detection on chest X-rays: DenseNet-201 in PyTorch

A PyTorch reimplementation of my DenseNet-201 pneumonia classifier (originally TensorFlow/Keras, from the paper *"Addressing the Limitation of VGG19 in Pneumonia Detection using DenseNet Model-201"*, NCRRAC 2024), rebuilt with a stricter evaluation protocol and Grad-CAM explanations.

## Results

_Results will be added after the training run. Every number here comes from `results/metrics.json`._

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
