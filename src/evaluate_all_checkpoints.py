import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_curve, auc,
    precision_recall_curve,
    confusion_matrix
)

from model import create_model


# ======================================================
# 路径
# ======================================================
PROJECT_ROOT = r"F:\2021cRNN"
DATA_VAL = os.path.join(PROJECT_ROOT, "data", "val")
CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoint")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================================================
# 与 val 阶段一致的 transform
# ======================================================
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ======================================================
# Dataset / Loader
# ======================================================
val_dataset = ImageFolder(DATA_VAL, transform=val_transform)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

positive_class = val_dataset.class_to_idx["hornet"]


# ======================================================
# 收集 checkpoint
# ======================================================
ckpts = sorted(
    [f for f in os.listdir(CKPT_DIR) if f.endswith(".pth")],
    key=lambda x: int(x.split("_")[1].split(".")[0])  # epoch_x.pth
)


# ======================================================
# 输出汇总表头
# ======================================================
print("\nEpoch | Recall | ROC_AUC | PR_AUC")
print("---------------------------------")


# ======================================================
# 遍历 checkpoint
# ======================================================
for ckpt_name in ckpts:
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)

    # ---------- 加载模型 ----------
    model = create_model().to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    all_probs = []
    all_labels = []

    # ---------- 推理 ----------
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(DEVICE)
            logits = model(imgs)
            prob = torch.sigmoid(logits).item()

            all_probs.append(prob)
            all_labels.append(1 if labels.item() == positive_class else 0)

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # ---------- Recall（threshold = 0.5，仅用于比较） ----------
    preds = (all_probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(all_labels, preds).ravel()
    recall = tp / (tp + fn + 1e-8)

    # ---------- ROC ----------
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)

    # ---------- PR ----------
    precision, recall_curve, _ = precision_recall_curve(all_labels, all_probs)
    pr_auc = np.trapz(precision[::-1], recall_curve[::-1])

    epoch = ckpt["epoch"] + 1

    print(f"{epoch:5d} | {recall:6.3f} | {roc_auc:7.3f} | {pr_auc:6.3f}")

    # ---------- 画 ROC ----------
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title(f"ROC Curve - Epoch {epoch}")
    plt.legend()
    plt.grid()
    plt.show()

    # ---------- 画 PR ----------
    plt.figure()
    plt.plot(recall_curve, precision, label=f"AP={pr_auc:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"PR Curve - Epoch {epoch}")
    plt.legend()
    plt.grid()
    plt.show()
