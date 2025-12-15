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
# 路径配置
# ======================================================
PROJECT_ROOT = r"F:\2021cRNN"
DATA_VAL = os.path.join(PROJECT_ROOT, "data", "val")
CHECKPOINT = r"F:\2021cRNN\checkpoint\epoch_40.pth"  # 改成你的最佳模型
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================================================
# 数据预处理（必须与 val 一致）
# ======================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ======================================================
# 加载数据
# ======================================================
val_dataset = ImageFolder(DATA_VAL, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

# class_to_idx: {'hornet': 0, 'other': 1} 或相反
idx_to_class = {v: k for k, v in val_dataset.class_to_idx.items()}
positive_class = val_dataset.class_to_idx["hornet"]


# ======================================================
# 加载模型
# ======================================================
model = create_model().to(DEVICE)
ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()


# ======================================================
# 推理：收集所有概率与真实标签
# ======================================================
all_probs = []
all_labels = []

with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(DEVICE)
        logits = model(imgs)
        prob = torch.sigmoid(logits).item()

        all_probs.append(prob)
        all_labels.append(1 if labels.item() == positive_class else 0)

all_probs = np.array(all_probs)
all_labels = np.array(all_labels)


# ======================================================
# ROC 曲线 & AUC
# ======================================================
fpr, tpr, roc_thresholds = roc_curve(all_labels, all_probs)
roc_auc = auc(fpr, tpr)


# ======================================================
# PR 曲线
# ======================================================
precision, recall, pr_thresholds = precision_recall_curve(all_labels, all_probs)
ap = np.trapz(precision[::-1], recall[::-1])  # Average Precision


# ======================================================
# 自动选择最优阈值（Recall ≥ 0.9，FPR 最小）
# ======================================================
best_threshold = None
best_fpr = 1.0

for thr in np.linspace(0.01, 0.99, 200):
    preds = (all_probs >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(all_labels, preds).ravel()

    cur_recall = tp / (tp + fn + 1e-8)
    cur_fpr = fp / (fp + tn + 1e-8)

    if cur_recall >= 0.9 and cur_fpr < best_fpr:
        best_fpr = cur_fpr
        best_threshold = thr

# ======================================================
# 输出数值结果
# ======================================================
print("\n================ 评估结果 ================\n")
print(f"ROC AUC        : {roc_auc:.4f}")
print(f"PR AP          : {ap:.4f}")

if best_threshold is not None:
    print(f"\n推荐部署阈值  : {best_threshold:.3f}")
    print(f"该阈值下 FPR  : {best_fpr:.4f}")
else:
    print("\n未找到 Recall ≥ 0.9 的阈值（数据可能过少）")


# ======================================================
# 画图
# ======================================================
plt.figure()
plt.plot(fpr, tpr, label=f"ROC (AUC={roc_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve")
plt.legend()
plt.grid()
plt.show()


plt.figure()
plt.plot(recall, precision, label=f"PR (AP={ap:.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.grid()
plt.show()
