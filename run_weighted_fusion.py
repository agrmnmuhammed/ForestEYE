from models_def import UNetRGB, UNetThermal
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog

# =========================
# MODEL YÜKLEME
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

rgb_model = UNetRGB().to(DEVICE)
thermal_model = UNetThermal().to(DEVICE)

rgb_model.load_state_dict(torch.load("models/rgb_smoke_unet_best.pth", map_location=DEVICE))
thermal_model.load_state_dict(torch.load("models/thermal_unet_best.pth", map_location=DEVICE))

rgb_model.eval()
thermal_model.eval()

print("✅ Models loaded correctly")

# =========================
# PARAMETRELER
# =========================
ALPHA = 0.5
IMG_SIZE = 256

# =========================
# TEK GÖRÜNTÜ SEÇME
# =========================
def select_image(title):
    Tk().withdraw()
    path = filedialog.askopenfilename(
        title=title,
        filetypes=[("Images", "*.png *.jpg *.jpeg *.tif *.tiff")]
    )
    return path


# =========================
# FÜZYON + TESPİT
# =========================
def run_weighted_fusion(rgb_path, thermal_path):

    # --- RGB ---
    rgb = cv2.imread(rgb_path)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
    rgb_n = rgb.astype(np.float32) / 255.0
    rgb_t = torch.tensor(rgb_n).permute(2,0,1).unsqueeze(0).to(DEVICE)

    # --- Thermal ---
    th = cv2.imread(thermal_path, cv2.IMREAD_GRAYSCALE)
    th = cv2.resize(th, (IMG_SIZE, IMG_SIZE))
    th_n = th.astype(np.float32) / 255.0
    th_t = torch.tensor(th_n).unsqueeze(0).unsqueeze(0).to(DEVICE)

    # --- Inference ---
    with torch.no_grad():
        pR = rgb_model(rgb_t)[0,0].cpu().numpy()     # Smoke
        pT = thermal_model(th_t)[0,0].cpu().numpy() # Fire

    # --- Weighted Sum ---
    pF = ALPHA * pT + (1 - ALPHA) * pR

    return rgb_n, th_n, pT, pR, pF

# =========================
# OVERLAY
# =========================
def overlay_fire_smoke(rgb, pT, pR):
    fire_mask  = pT > 0.5
    smoke_mask = pR > 0.5

    overlay = (rgb * 255).astype(np.uint8)

    # 1️⃣ ÇAKIŞAN ALANLAR (Fire + Smoke)
    both_mask = fire_mask & smoke_mask
    overlay[both_mask] = [255, 0, 255]   # MOR → Fire + Smoke

    # 2️⃣ SADECE FIRE
    fire_only = fire_mask & (~smoke_mask)
    overlay[fire_only] = [255, 0, 0]      # KIRMIZI → Fire

    # 3️⃣ SADECE SMOKE
    smoke_only = smoke_mask & (~fire_mask)
    overlay[smoke_only] = [0, 180, 255]   # MAVİ → Smoke

    return overlay


# =========================
# ANA AKIŞ
# =========================
rgb_path     = select_image("Select RGB Image")
thermal_path = select_image("Select THERMAL Image")

rgb, th, pT, pR, pF = run_weighted_fusion(rgb_path, thermal_path)
overlay = overlay_fire_smoke(rgb, pT, pR)

# =========================
# GÖRSELLEŞTİRME
# =========================
plt.figure(figsize=(20,4))

titles = [
    "Thermal Input",
    "RGB Input",
    "Fire Probability pT(x,y)",
    "Smoke Probability pR(x,y)",
    "Fused Output pF(x,y)",
    "RGB + Fire + Smoke Overlay"
]

images = [th, rgb, pT, pR, pF, overlay]
cmaps  = ["gray", None, "hot", "hot", "hot", None]

for i in range(6):
    plt.subplot(1,6,i+1)
    plt.title(titles[i])
    plt.imshow(images[i], cmap=cmaps[i])
    plt.axis("off")

plt.suptitle(f"🔥 Weighted Sum Fusion (α = {ALPHA}) — Single Scene")
plt.show()
