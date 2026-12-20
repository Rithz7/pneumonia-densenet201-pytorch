"""Pneumonia detection: DenseNet-201 in PyTorch (script version of the notebook).
Setup: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
       pip install kagglehub grad-cam==1.5.4 scikit-learn pandas matplotlib pillow
Run:   python train.py   (writes results/ and results.zip next to where you run it)"""
import matplotlib; matplotlib.use("Agg")
import os, re, json, random, time, glob
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (accuracy_score, recall_score, precision_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, average_precision_score)
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "| device", DEVICE, torch.cuda.get_device_name(0) if DEVICE=="cuda" else "")
os.makedirs("results", exist_ok=True)

import kagglehub
path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
DATA = os.path.join(path, "chest_xray")
if os.path.isdir(os.path.join(DATA, "chest_xray")): DATA = os.path.join(DATA, "chest_xray")
def collect(split):
    rows = []
    for label in ["NORMAL", "PNEUMONIA"]:
        for f in glob.glob(os.path.join(DATA, split, label, "*.jpeg")):
            name = os.path.basename(f)
            m = re.match(r"(person\d+)", name)            # pneumonia files: personN_bacteria_M.jpeg
            pid = m.group(1) if m else os.path.splitext(name)[0].rsplit("-", 1)[0]  # IM-0115-0001 -> IM-0115
            rows.append({"path": f, "y": int(label == "PNEUMONIA"), "patient": f"{label}_{pid}"})
    return pd.DataFrame(rows)
trainval = pd.concat([collect("train"), collect("val")], ignore_index=True)
test = collect("test")
gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
tr_idx, va_idx = next(gss.split(trainval, trainval.y, groups=trainval.patient))
train, val = trainval.iloc[tr_idx].reset_index(drop=True), trainval.iloc[va_idx].reset_index(drop=True)
assert not set(train.patient) & set(val.patient)
for n, d in [("train", train), ("val", val), ("test", test)]:
    print(f"{n:5s} {len(d):5d} images | normal {(d.y==0).sum():4d} | pneumonia {(d.y==1).sum():4d} | patients {d.patient.nunique()}")

IMG = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = transforms.Compose([
    transforms.Resize((IMG + 32, IMG + 32)), transforms.RandomResizedCrop(IMG, scale=(0.8, 1.0)),
    transforms.RandomRotation(10), transforms.ColorJitter(0.2, 0.2),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
eval_tf = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
class XRay(Dataset):
    def __init__(self, df, tf): self.df, self.tf = df, tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(Image.open(r.path).convert("RGB")), torch.tensor(r.y, dtype=torch.float32)
BS = 32
dl = lambda df, tf, sh: DataLoader(XRay(df, tf), batch_size=BS, shuffle=sh, num_workers=0 if os.name == "nt" else 2, pin_memory=True)
train_dl, val_dl, test_dl = dl(train, train_tf, True), dl(val, eval_tf, False), dl(test, eval_tf, False)

model = models.densenet201(weights=models.DenseNet201_Weights.IMAGENET1K_V1)
model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier.in_features, 1))
model = model.to(DEVICE)
pos_weight = torch.tensor([(train.y==0).sum() / (train.y==1).sum()], device=DEVICE)  # down-weight majority class
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

@torch.no_grad()
def predict(loader):
    model.eval(); ps, ys = [], []
    for x, y in loader:
        with torch.autocast(DEVICE, enabled=DEVICE=="cuda"):
            ps.append(torch.sigmoid(model(x.to(DEVICE)).squeeze(1)).float().cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()

def run_phase(epochs, lr, train_backbone, tag, patience=3):
    for p in model.features.parameters(): p.requires_grad = train_backbone
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE=="cuda")
    best, bad = -1, 0
    for ep in range(epochs):
        model.train(); t0, tot = time.time(), 0.0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE); opt.zero_grad()
            with torch.autocast(DEVICE, enabled=DEVICE=="cuda"):
                loss = criterion(model(x).squeeze(1), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tot += loss.item() * len(y)
        sched.step()
        yv, pv = predict(val_dl); auc = roc_auc_score(yv, pv)
        history.append({"phase": tag, "epoch": len(history)+1, "train_loss": tot/len(train), "val_auc": auc,
                        "val_acc": accuracy_score(yv, pv > 0.5)})
        print(f"[{tag}] ep {ep+1}/{epochs} loss {tot/len(train):.4f} val AUC {auc:.4f} val acc@0.5 {history[-1]['val_acc']:.4f} ({time.time()-t0:.0f}s)")
        if auc > best: best, bad = auc, 0; torch.save(model.state_dict(), "best.pt")
        else:
            bad += 1
            if bad >= patience: print("early stop"); break
    model.load_state_dict(torch.load("best.pt"))

history = []
run_phase(epochs=3,  lr=1e-3, train_backbone=False, tag="head")      # warm up the new head
run_phase(epochs=12, lr=1e-4, train_backbone=True,  tag="finetune")  # fine-tune the whole network
pd.DataFrame(history).to_csv("results/history.csv", index=False)

# Pick threshold on VALIDATION only (Youden's J), then evaluate the untouched test set once.
yv, pv = predict(val_dl)
fpr, tpr, thr = roc_curve(yv, pv); THR = float(thr[np.argmax(tpr - fpr)])
yt, pt = predict(test_dl)
def report(y, p, t):
    yp = (p > t).astype(int); tn, fp, fn, tp = confusion_matrix(y, yp).ravel()
    return {"threshold": round(t, 4), "accuracy": accuracy_score(y, yp), "pneumonia_recall": recall_score(y, yp),
            "normal_recall_specificity": tn / (tn + fp), "precision": precision_score(y, yp), "f1": f1_score(y, yp),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
# 1,000-sample bootstrap 95% CI for test AUC
rng = np.random.default_rng(SEED); boots = []
for _ in range(1000):
    i = rng.integers(0, len(yt), len(yt))
    if len(np.unique(yt[i])) == 2: boots.append(roc_auc_score(yt[i], pt[i]))
results = {"n_train": len(train), "n_val": len(val), "n_test": len(test),
           "val_auc": roc_auc_score(yv, pv), "test_auc": roc_auc_score(yt, pt),
           "test_auc_95ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
           "test_pr_auc": average_precision_score(yt, pt),
           "test_at_val_threshold": report(yt, pt, THR), "test_at_0.5": report(yt, pt, 0.5)}
json.dump(results, open("results/metrics.json", "w"), indent=2, default=float)
print("===== FINAL REPORT =====")
print(json.dumps(results, indent=2, default=lambda o: round(float(o), 4)))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
f, t, _ = roc_curve(yt, pt)
ax[0].plot(f, t, lw=2, label=f"DenseNet-201 (AUC {results['test_auc']:.3f})"); ax[0].plot([0,1],[0,1],"--",c="gray")
ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Test ROC (n=624)"); ax[0].legend()
cm = confusion_matrix(yt, (pt > THR).astype(int))
ax[1].imshow(cm, cmap="Blues"); [ax[1].text(j, i, cm[i,j], ha="center", va="center", fontsize=14) for i in range(2) for j in range(2)]
ax[1].set(xticks=[0,1], yticks=[0,1], xticklabels=["Normal","Pneumonia"], yticklabels=["Normal","Pneumonia"],
          xlabel="Predicted", ylabel="True", title=f"Confusion matrix @ thr={THR:.2f}")
plt.tight_layout(); plt.savefig("results/roc_confusion.png", dpi=150); plt.show()

# Grad-CAM on the last dense block: 4 correct pneumonia, 2 correct normal, and up to 2 errors of each kind
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
cam = GradCAM(model=model, target_layers=[model.features.denseblock4])
yp = (pt > THR).astype(int); pick = []
for cond, k in [((yt==1)&(yp==1), 4), ((yt==0)&(yp==0), 2), ((yt==0)&(yp==1), 2), ((yt==1)&(yp==0), 2)]:
    idx = np.where(cond)[0]; pick += list(rng.choice(idx, min(k, len(idx)), replace=False))
fig, axes = plt.subplots(2, len(pick), figsize=(2.6*len(pick), 5.6))
model.eval()
for c, i in enumerate(pick):
    x, _ = XRay(test, eval_tf)[i]
    g = cam(input_tensor=x.unsqueeze(0).to(DEVICE), targets=[BinaryClassifierOutputTarget(1)])[0]
    raw = np.asarray(Image.open(test.path[i]).convert("RGB").resize((IMG, IMG))) / 255.0
    axes[0, c].imshow(raw); axes[1, c].imshow(show_cam_on_image(raw.astype(np.float32), g, use_rgb=True))
    axes[0, c].set_title(f"true {'PNEU' if yt[i] else 'NORM'}\np={pt[i]:.2f}", fontsize=9)
    for a in axes[:, c]: a.axis("off")
plt.suptitle("Grad-CAM (DenseNet-201 denseblock4), test set"); plt.tight_layout()
plt.savefig("results/gradcam_grid.png", dpi=150); plt.show()

import shutil
shutil.make_archive("results", "zip", "results")
try:
    from google.colab import files; files.download("results.zip")
except ImportError:
    print("Saved", os.path.abspath("results.zip"))
