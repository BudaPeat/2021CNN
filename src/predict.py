import os
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from model import create_model


# ======================================================
# 路径
# ======================================================
IMAGE_DIR = r"/data/other2"
CHECKPOINT = r"F:\2021cRNN\checkpoint\epoch_40.pth"  # 换成你最好的模型
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================================================
# 预处理（必须与 val 阶段一致）
# ======================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ======================================================
# 加载模型
# ======================================================
model = create_model().to(DEVICE)
ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()


# ======================================================
# 推理
# ======================================================
THRESHOLD = 0.7  # 判定亚洲大黄蜂的阈值

print("\n开始预测：\n")

with torch.no_grad():
    for fname in os.listdir(IMAGE_DIR):
        if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        img_path = os.path.join(IMAGE_DIR, fname)
        img = Image.open(img_path).convert("RGB")
        img = transform(img).unsqueeze(0).to(DEVICE)

        logit = model(img)
        prob = torch.sigmoid(logit).item()

        if prob >= THRESHOLD:
            label = "Asian Giant Hornet (高风险)"
        elif prob >= 0.4:
            label = "Suspicious (可疑)"
        else:
            label = "Other Bee (非大黄蜂)"

        print(f"{fname:30s} | prob={prob:.4f} | {label}")