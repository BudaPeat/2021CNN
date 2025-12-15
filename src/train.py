import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
import torchvision.transforms.functional as TF

from model import create_model


# ================================================================
# 路径
# ================================================================
PROJECT_ROOT = r"F:\2021cRNN"
DATA_TRAIN = os.path.join(PROJECT_ROOT, "data", "train")
DATA_VAL = os.path.join(PROJECT_ROOT, "data", "val")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoint")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ================================================================
# 正样本增强（hornet）
# ================================================================
class StrongPositiveAug:
    def __init__(self):
        self.color_jitter = transforms.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.05,
        )
        self.rcrop = transforms.RandomResizedCrop(224, scale=(0.6, 1.0))

    def __call__(self, img):
        img = TF.rotate(img, random.uniform(-30, 30))

        if random.random() < 0.5:
            img = TF.hflip(img)
        if random.random() < 0.5:
            img = TF.vflip(img)

        img = TF.affine(
            img,
            angle=random.uniform(-10, 10),
            translate=(random.randint(-10, 10), random.randint(-10, 10)),
            scale=random.uniform(0.8, 1.2),
            shear=random.uniform(-10, 10)
        )

        img = self.color_jitter(img)
        img = self.rcrop(img)

        return transforms.ToTensor()(img)


positive_tf = StrongPositiveAug()

negative_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ================================================================
# 自定义 Dataset：只增强 hornet 类
# ================================================================
class HornetDataset(ImageFolder):
    def __init__(self, root, pos_class="hornet"):
        super().__init__(root)
        self.pos_class_id = self.class_to_idx[pos_class]

    def __getitem__(self, index):
        path, label = self.samples[index]
        img = self.loader(path).convert("RGB")

        if label == self.pos_class_id:
            img = positive_tf(img)
        else:
            img = negative_tf(img)

        return img, label


# ================================================================
# Label Smoothing（二分类版本）
# ================================================================
class SmoothBCELoss(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing
        return self.bce(logits, targets)


# ================================================================
# 自动续训
# ================================================================
def load_latest_checkpoint(model, optimizer):
    files = [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith(".pth")]
    if not files:
        print("未找到 checkpoint，从头训练")
        return 0

    files.sort(key=lambda x: os.path.getmtime(os.path.join(CHECKPOINT_DIR, x)))
    ckpt_path = os.path.join(CHECKPOINT_DIR, files[-1])

    print(f"加载 checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["epoch"] + 1


# ================================================================
# 主训练流程
# ================================================================
def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 载入数据
    train_dataset = HornetDataset(DATA_TRAIN)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=8)

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    val_dataset = ImageFolder(DATA_VAL, transform=val_tf)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=8)

    # 模型
    model = create_model().to(device)

    pos = 27
    neg = 3194
    pos_weight = torch.tensor([neg / pos]).to(device)

    criterion = SmoothBCELoss(smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

    # 自动续训
    start_epoch = load_latest_checkpoint(model, optimizer)

    EPOCHS = 40

    # ================================================================
    # 训练
    # ================================================================
    for epoch in range(start_epoch, EPOCHS):

        model.train()
        total_loss = 0

        print(f"\n================ Epoch {epoch+1}/{EPOCHS} ================")

        for i, (imgs, labels) in enumerate(train_loader):
            imgs = imgs.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            print(f"Train step {i+1}: loss = {loss.item():.6f}")

        avg_train_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} Train Loss (avg): {avg_train_loss:.6f}")

        # =======================
        # 验证
        # =======================
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.float().unsqueeze(1).to(device)

                logits = model(imgs)
                loss = criterion(logits, labels)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch+1} Val Loss: {avg_val_loss:.6f}")

        scheduler.step()

        # =======================
        # 保存 checkpoint
        # =======================
        save_path = os.path.join(CHECKPOINT_DIR, f"epoch_{epoch+1}.pth")

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict()
        }, save_path)

        print(f"已保存 checkpoint: {save_path}")


if __name__ == "__main__":
    main()