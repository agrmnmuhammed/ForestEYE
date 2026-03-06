from models_def import UNetRGB, UNetThermal
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
from datetime import datetime
import os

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
THRESH = 0.5

# Görsel tema (LinkedIn-friendly)
FIG_BG = "#0f172a"   # koyu lacivert
AX_BG  = "#020617"   # daha koyu panel arka planı

TITLE_COLOR = "white"
SUBTITLE_COLOR = "#cbd5e1"

# Maske renkleri (RGB)
COL_FIRE  = np.array([220, 38, 38], dtype=np.float32)   # kırmızı (daha premium)
COL_SMOKE = np.array([14, 165, 233], dtype=np.float32)  # mavi/cyan
COL_BOTH  = np.array([168, 85, 247], dtype=np.float32)  # mor

MASK_ALPHA = 0.55  # overlay şeffaflığı

# =========================
# TEK GÖRÜNTÜ SEÇME
# =========================
def select_image(title):
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title=title,
        filetypes=[("Images", "*.png *.jpg *.jpeg *.tif *.tiff")]
    )
    root.destroy()
    return path

# =========================
# ALPHA-BLEND OVERLAY (daha şık)
# =========================
def alpha_blend_overlay(rgb_float01, pT, pR, thresh=0.5, alpha=0.55):
    """
    rgb_float01: (H,W,3) float [0,1]
    pT: fire prob (H,W)
    pR: smoke prob (H,W)
    """
    fire_mask  = pT > thresh
    smoke_mask = pR > thresh

    fire_only  = fire_mask & (~smoke_mask)
    smoke_only = smoke_mask & (~fire_mask)
    both_mask  = fire_mask & smoke_mask

    base = (rgb_float01 * 255).astype(np.float32)
    out  = base.copy()

    # Smoke
    out[smoke_only] = (1 - alpha) * out[smoke_only] + alpha * COL_SMOKE
    # Fire
    out[fire_only]  = (1 - alpha) * out[fire_only]  + alpha * COL_FIRE
    # Both (kritik)
    out[both_mask]  = (1 - alpha) * out[both_mask]  + alpha * COL_BOTH

    return np.clip(out, 0, 255).astype(np.uint8)

# =========================
# GÜVENLİ OKU + RESIZE
# =========================
def read_rgb(path, size):
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(f"RGB image could not be read: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return rgb.astype(np.float32) / 255.0  # float [0,1]

def read_thermal(path, size):
    th = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if th is None:
        raise FileNotFoundError(f"Thermal image could not be read: {path}")
    th = cv2.resize(th, (size, size), interpolation=cv2.INTER_AREA)
    return th.astype(np.float32) / 255.0  # float [0,1]

# =========================
# ÇALIŞTIR + LINKEDIN GÖRSELİ ÜRET + KAYDET
# =========================
def run_and_export(rgb_path, thermal_path,
                   alpha_fusion=0.5, img_size=256, thresh=0.5,
                   out_dir="outputs", base_name=None,
                   show_window=True, dpi=220):
    os.makedirs(out_dir, exist_ok=True)

    # Dosya adı
    if base_name is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"fusion_{ts}"

    # Inputları oku
    rgb_n = read_rgb(rgb_path, img_size)
    th_n  = read_thermal(thermal_path, img_size)

    # Tensör
    rgb_t = torch.tensor(rgb_n).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    th_t  = torch.tensor(th_n).unsqueeze(0).unsqueeze(0).to(DEVICE)

    # Inference
    with torch.no_grad():
        pR = rgb_model(rgb_t)[0, 0].detach().cpu().numpy()     # smoke
        pT = thermal_model(th_t)[0, 0].detach().cpu().numpy()  # fire

    # Weighted sum (istersen ileride kullanırsın)
    pF = alpha_fusion * pT + (1 - alpha_fusion) * pR

    # Şık overlay
    overlay = alpha_blend_overlay(rgb_n, pT, pR, thresh=thresh, alpha=MASK_ALPHA)

    # =========================
    # LINKEDIN-FRIENDLY FIGURE
    # =========================
    fig = plt.figure(figsize=(16, 5), facecolor=FIG_BG)

    # Üst başlıklar (TR)
    big_title = "Yapay Zekâ Tabanlı RGB–Termal Füzyon ile Yangın/Duman Tespiti"
    small_title = f"Fire: Kırmızı | Smoke: Mavi | Fire+Smoke: Mor   •   α={alpha_fusion}  •  thr={thresh}"

    fig.suptitle(big_title, fontsize=18, fontweight="bold", color=TITLE_COLOR, y=0.98)
    fig.text(0.5, 0.92, small_title, ha="center", va="center", color=SUBTITLE_COLOR, fontsize=11)

    # 3 panel
    gs = fig.add_gridspec(1, 3, left=0.03, right=0.97, top=0.86, bottom=0.06, wspace=0.08)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(AX_BG)
    ax1.set_title("Thermal Image", fontsize=14, fontweight="bold", color=TITLE_COLOR, pad=10)
    ax1.imshow(th_n, cmap="gray")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(AX_BG)
    ax2.set_title("RGB Image", fontsize=14, fontweight="bold", color=TITLE_COLOR, pad=10)
    ax2.imshow((rgb_n * 255).astype(np.uint8))
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(AX_BG)
    ax3.set_title("Detection Result (Overlay)", fontsize=14, fontweight="bold", color=TITLE_COLOR, pad=10)
    ax3.imshow(overlay)
    ax3.axis("off")

    # =========================
    # KAYITLAR
    # =========================
    # 1) LinkedIn görseli (tasarımlı)
    out_fig = os.path.join(out_dir, f"{base_name}_linkedin.png")
    fig.savefig(out_fig, dpi=dpi, bbox_inches="tight", facecolor=FIG_BG)
    print(f"✅ Saved LinkedIn figure: {out_fig}")

    # 2) Overlay tek başına (istersen ikinci görsel olarak)
    out_overlay = os.path.join(out_dir, f"{base_name}_overlay.png")
    cv2.imwrite(out_overlay, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"✅ Saved overlay: {out_overlay}")

    # 3) (Opsiyonel) thermal ve rgb inputları da kaydedelim
    out_rgb = os.path.join(out_dir, f"{base_name}_rgb.png")
    cv2.imwrite(out_rgb, cv2.cvtColor((rgb_n * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    print(f"✅ Saved rgb: {out_rgb}")

    out_th = os.path.join(out_dir, f"{base_name}_thermal.png")
    cv2.imwrite(out_th, (th_n * 255).astype(np.uint8))
    print(f"✅ Saved thermal: {out_th}")

    # göster / kapat
    if show_window:
        plt.show(block=True)
    else:
        plt.close(fig)

    return {
        "rgb": rgb_n, "thermal": th_n,
        "overlay": overlay,
        "pT": pT, "pR": pR, "pF": pF,
        "paths": {"linkedin": out_fig, "overlay": out_overlay, "rgb": out_rgb, "thermal": out_th}
    }

# =========================
# ANA AKIŞ
# =========================
rgb_path     = select_image("Select RGB Image")
thermal_path = select_image("Select THERMAL Image")

if not rgb_path or not thermal_path:
    raise SystemExit("❌ Image selection cancelled.")

run_and_export(
    rgb_path=rgb_path,
    thermal_path=thermal_path,
    alpha_fusion=ALPHA,
    img_size=IMG_SIZE,
    thresh=THRESH,
    out_dir="outputs",
    base_name=None,         # otomatik timestamp
    show_window=True,
    dpi=240
)
