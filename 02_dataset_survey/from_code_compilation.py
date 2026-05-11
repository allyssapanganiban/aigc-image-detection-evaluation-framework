#!/usr/bin/env python
# coding: utf-8

# ## Exploratory

# ### First Dataset: Self-Synthesis (GAN Based)

# In[5]:


get_ipython().run_line_magic('pip', 'install numpy matplotlib pillow opencv-python scipy pandas torch torchvision data data.dct')


# In[34]:


import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

from scipy.fftpack import dct
from scipy.signal import convolve2d


# In[17]:


from pathlib import Path
import pandas as pd
import random

def collect_image_paths(data_root: Path, max_per_class=200, seed=42, exts=(".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff")):
    """
    Assumes structure:
    data_root/
      ModelA/
        0_real/...
        1_fake/...
      ModelB/
        0_real/...
        1_fake/...
    Returns DataFrame columns: model, label, path
    """
    data_root = Path(data_root)
    rng = random.Random(seed)
    rows = []

    # model folders
    model_dirs = [p for p in data_root.iterdir() if p.is_dir() and not p.name.startswith(".")]
    model_dirs = sorted(model_dirs, key=lambda p: p.name.lower())

    for model_dir in model_dirs:
        for label, sub in [(0, "0_real"), (1, "1_fake")]:
            cls_dir = model_dir / sub
            if not cls_dir.exists():
                # skip if dataset has different structure
                continue

            imgs = [p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts]
            if len(imgs) == 0:
                continue

            rng.shuffle(imgs)
            imgs = imgs[:max_per_class]  # cap per class per model

            for p in imgs:
                rows.append((model_dir.name, label, p))

    df = pd.DataFrame(rows, columns=["model", "label", "path"])
    return df


# In[53]:


import importlib.util
from pathlib import Path

AIDE_REPO = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Code/AIDE")

# --- Load DCT module ---
spec = importlib.util.spec_from_file_location("aide_dct", str(AIDE_REPO / "data" / "dct.py"))
aide_dct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aide_dct)
DCT_base_Rec_Module = aide_dct.DCT_base_Rec_Module
print("Loaded DCT_base_Rec_Module from:", aide_dct.__file__)

# --- Load SRM kernel module ---
spec2 = importlib.util.spec_from_file_location("aide_srm", str(AIDE_REPO / "models" / "srm_filter_kernel.py"))
aide_srm = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(aide_srm)

all_normalized_hpf_list = aide_srm.all_normalized_hpf_list
print("Loaded SRM kernels:", len(all_normalized_hpf_list))


# In[28]:


import torch
import numpy as np

def _make_srm_conv(kernel_list, ksize):
    """
    Build an SRM conv bank where ALL kernels are the same size (ksize x ksize).
    kernel_list: list of np arrays
    ksize: 3 or 5
    """
    ks = []
    for k in kernel_list:
        k = np.asarray(k, dtype=np.float32)
        if k.shape != (ksize, ksize):
            continue
        ks.append(torch.tensor(k, dtype=torch.float32))

    if len(ks) == 0:
        raise ValueError(f"No kernels of size {ksize}x{ksize} found.")

    # weight: [K, 1, H, W]
    weight = torch.stack([k.unsqueeze(0) for k in ks], dim=0)

    conv = torch.nn.Conv2d(
        in_channels=1,
        out_channels=weight.shape[0],
        kernel_size=(ksize, ksize),
        bias=False,
        padding=ksize // 2,
    )
    conv.weight.data = weight
    conv.weight.requires_grad_(False)
    conv.eval()
    return conv

# Split kernels by size
kernels_3x3 = [k for k in all_normalized_hpf_list if np.asarray(k).shape == (3,3)]
kernels_5x5 = [k for k in all_normalized_hpf_list if np.asarray(k).shape == (5,5)]

_srm_3x3 = _make_srm_conv(kernels_3x3, ksize=3)
_srm_5x5 = _make_srm_conv(kernels_5x5, ksize=5)

print("SRM 3x3 kernels:", len(kernels_3x3))
print("SRM 5x5 kernels:", len(kernels_5x5))


# In[ ]:





# In[29]:


import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

# --- helpers ---
to_tensor = T.ToTensor()
resize_256 = T.Resize((256, 256))

def _img_to_tensor(path, img_size=256):
    img = Image.open(path).convert("RGB")
    img = resize_256(img)
    x = to_tensor(img)
    return x

def _summary_stats(x: torch.Tensor, prefix: str):
    # x: [C,H,W]
    x_flat = x.flatten()
    return {
        f"{prefix}_mean": float(x_flat.mean().item()),
        f"{prefix}_std": float(x_flat.std(unbiased=False).item()),
        f"{prefix}_abs_mean": float(x_flat.abs().mean().item()),
        f"{prefix}_energy": float((x_flat ** 2).mean().item()),  # mean energy (scale-stable)
    }

def _make_srm_conv(kernel_list):
    ks = [torch.tensor(k, dtype=torch.float32) for k in kernel_list]
    weight = torch.stack([k.unsqueeze(0) for k in ks], dim=0)
    conv = torch.nn.Conv2d(1, weight.shape[0], kernel_size=weight.shape[-2:], bias=False, padding="same")
    conv.weight.data = weight
    conv.weight.requires_grad_(False)
    return conv

# build SRM convs once
_srm_all = _make_srm_conv(all_normalized_hpf_list)
_srm_3x3 = _make_srm_conv([k for k in all_normalized_hpf_list if k.shape == (3,3)])
_srm_5x5 = _make_srm_conv([k for k in all_normalized_hpf_list if k.shape == (5,5)])

# DCT recon module (from AIDE repo)
_dct_mod = DCT_base_Rec_Module()

def compute_aide_features(df_paths: pd.DataFrame, img_size=256, device="cpu"):
    """
    df_paths columns: model, label, path
    Returns df with AIDE-style scalar summary features from:
      - DCT recon patches: minmin, maxmax, minmin1, maxmax1
      - SRM residuals: all, 3x3, 5x5 + kernel energy distribution stats
    """
    rows = []
    _dct_mod.to(device)
    _srm_all.to(device)
    _srm_3x3.to(device)
    _srm_5x5.to(device)

    for _, r in df_paths.iterrows():
        path = str(r["path"])
        model = r["model"]
        label = int(r["label"])

        try:
            x = _img_to_tensor(path, img_size=img_size).to(device)  # [C,H,W]
        except Exception as e:
            continue

        out = {"path": path, "model": model, "label": label}

        # --- DCT recon patches ---
        with torch.no_grad():
            # AIDE dct module expects [C,H,W] in tensor
            x_minmin, x_maxmax, x_minmin1, x_maxmax1 = _dct_mod(x)

        def _squeeze_img(t):
            t = t.squeeze(0)
            return t

        out.update(_summary_stats(_squeeze_img(x_minmin), "dct_minmin"))
        out.update(_summary_stats(_squeeze_img(x_maxmax), "dct_maxmax"))
        out.update(_summary_stats(_squeeze_img(x_minmin1), "dct_minmin1"))
        out.update(_summary_stats(_squeeze_img(x_maxmax1), "dct_maxmax1"))

        # --- SRM residuals ---
        # convert to grayscale [1,1,H,W]
        gray = x.mean(dim=0, keepdim=True).unsqueeze(0)

        with torch.no_grad():
            r_all = _srm_all(gray)   # [1,K,H,W]
            r_3  = _srm_3x3(gray)
            r_5  = _srm_5x5(gray)

        def _srm_stats(resp, prefix):
            # resp: [1,K,H,W]
            v = resp.flatten()
            return {
                f"{prefix}_abs_mean": float(v.abs().mean().item()),
                f"{prefix}_std": float(v.std(unbiased=False).item()),
                f"{prefix}_energy": float((v ** 2).mean().item()),
            }

        out.update(_srm_stats(r_all, "srm_all"))
        out.update(_srm_stats(r_3,  "srm_3x3"))
        out.update(_srm_stats(r_5,  "srm_5x5"))

        # kernel energy distribution (per kernel)
        with torch.no_grad():
            # energy per kernel: mean over H,W
            e_k = (r_all ** 2).mean(dim=(0,2,3)).cpu().numpy()  # [K]
        out["srm_kernel_energy_mean"] = float(e_k.mean())
        out["srm_kernel_energy_std"]  = float(e_k.std())

        rows.append(out)

    return pd.DataFrame(rows)



import numpy as np
import torch

def _make_srm_conv(kernel_list, ksize):
    ks = []
    for k in kernel_list:
        k = np.asarray(k, dtype=np.float32)
        if k.shape == (ksize, ksize):
            ks.append(torch.tensor(k, dtype=torch.float32))
    if len(ks) == 0:
        raise ValueError(f"No kernels of size {ksize}x{ksize} found")

    # [K,1,H,W]
    weight = torch.stack([k.unsqueeze(0) for k in ks], dim=0)

    conv = torch.nn.Conv2d(
        in_channels=1,
        out_channels=weight.shape[0],
        kernel_size=(ksize, ksize),
        bias=False,
        padding=ksize // 2
    )
    conv.weight.data = weight
    conv.weight.requires_grad_(False)
    conv.eval()
    return conv

# split kernels
kernels_3x3 = [k for k in all_normalized_hpf_list if np.asarray(k).shape == (3,3)]
kernels_5x5 = [k for k in all_normalized_hpf_list if np.asarray(k).shape == (5,5)]

_srm_3x3 = _make_srm_conv(kernels_3x3, ksize=3)
_srm_5x5 = _make_srm_conv(kernels_5x5, ksize=5)

print("SRM kernels:", len(kernels_3x3), "3x3 and", len(kernels_5x5), "5x5")


# In[22]:


# point to dataset root folder
DATA_ROOT = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/Self-Synthesis (GAN Based)/Self-Synthesis (GAN Based)")

df_paths = collect_image_paths(DATA_ROOT, max_per_class=200) # 200 real + 200 fake per model
df_feats = compute_features(df_paths, img_size=256)

df_feats.head()


# In[33]:


def dct2(x):
    return dct(dct(x.T, norm="ortho").T, norm="ortho")


# In[45]:


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

# grab image files
def find_model_folders(data_root: Path):
    """Return list of model folders that contain 0_real and 1_fake subfolders."""
    data_root = Path(data_root)
    model_folders = []
    for p in data_root.iterdir():
        if p.is_dir():
            if (p / "0_real").is_dir() and (p / "1_fake").is_dir():
                model_folders.append(p)
    return sorted(model_folders)

def collect_image_paths(data_root: Path, max_per_class=None):
    data_root = Path(data_root)
    model_folders = find_model_folders(data_root)
    if not model_folders:
        raise ValueError(f"No model folders found under {data_root} that contain 0_real/1_fake")

    rows = []
    for model_dir in model_folders:
        model = model_dir.name
        for cls_name, label in [("0_real", 0), ("1_fake", 1)]:
            cls_dir = model_dir / cls_name
            paths = [p for p in cls_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
            paths = sorted(paths)
            if max_per_class is not None:
                paths = paths[:max_per_class]
            for p in paths:
                rows.append({"path": str(p), "label": label, "model": model})
    return pd.DataFrame(rows)


# In[35]:


# loads + normalizes each image
def load_gray(path, size=256):
    """Load image, convert to grayscale float32 in [0,1], resize for consistency."""
    img = Image.open(path).convert("RGB")
    img = img.resize((size, size), Image.BICUBIC)
    gray = np.array(img.convert("L"), dtype=np.float32) / 255.0
    return gray


# In[36]:


# dct band energy ratios
def dct_band_ratios(gray, t1=0.15, t2=0.40):
    """
    Compute DCT energy ratios in low/mid/high bands using radial frequency thresholds.
    t1, t2 are normalized radius thresholds in [0, ~0.7].
    """
    C = dct2(gray)
    E = C**2

    h, w = E.shape
    u = np.arange(h).reshape(-1, 1) / h
    v = np.arange(w).reshape(1, -1) / w
    r = np.sqrt(u**2 + v**2)  # normalized "frequency radius"

    low = r <= t1
    mid = (r > t1) & (r <= t2)
    high = r > t2

    total = E.sum() + 1e-12
    low_ratio = float(E[low].sum() / total)
    mid_ratio = float(E[mid].sum() / total)
    high_ratio = float(E[high].sum() / total)

    # extra: high-to-low (often very separable)
    hl_ratio = float((E[high].sum() + 1e-12) / (E[low].sum() + 1e-12))

    return low_ratio, mid_ratio, high_ratio, hl_ratio


# In[37]:


# SRM residual features (noise patterns)
SRM_LIKE_KERNELS = [
    # Simple Laplacian-ish
    np.array([[0, -1, 0],
              [-1, 4, -1],
              [0, -1, 0]], dtype=np.float32),

    np.array([[-1, -1, -1],
              [-1,  8, -1],
              [-1, -1, -1]], dtype=np.float32),

    np.array([[1, -2, 1],
              [-2, 4, -2],
              [1, -2, 1]], dtype=np.float32),
]

def residual_stats(gray):
    """
    Apply several high-pass filters; aggregate residual magnitude/spread.
    Returns mean(|res|) and std(res) averaged across kernels.
    """
    abs_means = []
    stds = []
    for k in SRM_LIKE_KERNELS:
        r = convolve2d(gray, k, mode="same", boundary="symm")
        abs_means.append(np.mean(np.abs(r)))
        stds.append(np.std(r))
    return float(np.mean(abs_means)), float(np.mean(stds))


# In[38]:


# classic sharpness/noise proxy
def laplacian_var(gray: np.ndarray) -> float:
    """
    gray: 2D float array in [0,1] or [0,255]
    returns: variance of Laplacian response (higher often = sharper / more high-freq content)
    """
    g = gray.astype(np.float32)
    if g.max() <= 1.5:
        g = g * 255.0
    lap = cv2.Laplacian(g, ddepth=cv2.CV_32F, ksize=3)
    return float(lap.var())


# In[23]:


# compute low-level features per image -> dct band ratios, residual stats, laplacian variance
def compute_features(df_paths, img_size=256):
    feats = []
    for i, row in df_paths.iterrows():
        p = row["path"]
        try:
            gray = load_gray(p, size=img_size)
            low, mid, high, hl = dct_band_ratios(gray)
            r_abs_mean, r_std = residual_stats(gray)

            feats.append({
                "path": p,
                "label": row["label"],
                "model": row["model"],
                "dct_low_ratio": low,
                "dct_mid_ratio": mid,
                "dct_high_ratio": high,
                "dct_high_low_ratio": hl,
                "residual_abs_mean": r_abs_mean,
                "residual_std": r_std,
                "lap_var": laplacian_var(gray),
            })
        except Exception as e:
            print("skip:", p, "err:", e)
    return pd.DataFrame(feats)


# In[16]:


# histogram by feature
def plot_hist(df, feature, title=None, bins=50):
    real = df[df["label"] == 0][feature].dropna()
    fake = df[df["label"] == 1][feature].dropna()

    plt.figure()
    plt.hist(real, bins=bins, alpha=0.6, label="Real")
    plt.hist(fake, bins=bins, alpha=0.6, label="Fake")
    plt.xlabel(feature)
    plt.ylabel("count")
    plt.title(title or feature)
    plt.legend()
    plt.show()


# In[17]:


for f in ["dct_high_ratio", "dct_high_low_ratio", "residual_abs_mean", "residual_std", "lap_var"]:
    plot_hist(df_feats, f, title=f"Real vs Fake — {f}")


# In[18]:


for f in ["dct_high_ratio", "dct_high_low_ratio", "residual_abs_mean", "residual_std"]:
    plot_hist(df_feats, f, title=f"Real vs Fake — {f}")


# In[ ]:


for f in ["dct_high_ratio", "dct_high_low_ratio", "residual_abs_mean", "residual_std"]:
    plot_hist(df_feats, f, title=f"Real vs Fake — {f}")


# In[ ]:


# plot per GAN
FEATURES = ["dct_high_ratio", "dct_high_low_ratio", "residual_abs_mean", "residual_std", "lap_var"]

# ---------------------------
# 1) Histogram helpers (same as dataset 2)
# ---------------------------
def plot_hist(df, feature, title=None, bins=50):
    real = df[df["label"] == 0][feature].dropna()
    fake = df[df["label"] == 1][feature].dropna()

    if len(real) == 0 or len(fake) == 0:
        print(f"Skipping {feature} — missing real/fake in this subset.")
        return

    plt.figure(figsize=(7,4))
    plt.hist(real, bins=bins, alpha=0.6, label="Real")
    plt.hist(fake, bins=bins, alpha=0.6, label="Fake")
    plt.xlabel(feature)
    plt.ylabel("count")
    plt.legend()
    plt.title(title or f"Real vs Fake — {feature}")
    plt.tight_layout()
    plt.show()

def plot_hist_logx(df, feature, title=None, bins=40):
    """
    Same as your dataset-2 helper: plots log1p(feature) for real vs fake.
    Use for heavily-skewed ratio-like features.
    """
    real = df[df["label"] == 0][feature].dropna()
    fake = df[df["label"] == 1][feature].dropna()

    if len(real) == 0 or len(fake) == 0:
        print(f"Skipping log1p({feature}) — missing real/fake in this subset.")
        return

    real_log = np.log1p(real.astype(float))
    fake_log = np.log1p(fake.astype(float))

    plt.figure(figsize=(7,4))
    plt.hist(real_log, bins=bins, alpha=0.6, label="Real")
    plt.hist(fake_log, bins=bins, alpha=0.6, label="Fake")
    plt.xlabel(f"log1p({feature})")
    plt.ylabel("count")
    plt.legend()
    plt.title(title or f"Real vs Fake — log1p({feature})")
    plt.tight_layout()
    plt.show()


# ---------------------------
# 2) Run histograms (overall + per model), exactly like dataset 2
# ---------------------------

# Overall histograms across all GANs/models
for f in FEATURES:
    if f == "dct_high_low_ratio":
        plot_hist_logx(df_feats, f, title=f"Dataset 1 (overall) — log DCT high/low", bins=60)
    else:
        plot_hist(df_feats, f, title=f"Dataset 1 (overall) — {f}", bins=60)


# In[ ]:


# Per-model histograms for all features
for model_name, sub in df_feats.groupby("model"):
    # Optional: skip tiny groups
    n_real = (sub["label"] == 0).sum()
    n_fake = (sub["label"] == 1).sum()
    if n_real < 10 or n_fake < 10:
        continue

    for f in FEATURES:
        if f == "dct_high_low_ratio":
            plot_hist_logx(sub, f, title=f"{model_name}: log DCT high/low", bins=40)
        else:
            plot_hist(sub, f, title=f"{model_name}: {f}", bins=40)


# In[ ]:


# quantify separation per model
def cohen_d(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    # pooled std (average of variances)
    return (a.mean() - b.mean()) / (np.sqrt((a.var() + b.var()) / 2) + 1e-12)

def sep_table(df, feature, min_n=10):
    rows = []
    for m in sorted(df["model"].unique()):
        sub = df[df["model"] == m]
        r = sub[sub["label"] == 0][feature].dropna()
        f = sub[sub["label"] == 1][feature].dropna()
        if len(r) < min_n or len(f) < min_n:
            continue
        rows.append({
            "model": m,
            "cohen_d (real-fake)": cohen_d(r, f),
            "real_mean": float(np.mean(r)),
            "fake_mean": float(np.mean(f)),
            "n_real": int(len(r)),
            "n_fake": int(len(f)),
        })

    out = pd.DataFrame(rows)
    if len(out) == 0:
        return out
    return out.sort_values("cohen_d (real-fake)", key=lambda s: s.abs(), ascending=False)

# Generate Cohen's d ranking for each feature
for f in FEATURES:
    print("\n" + "="*70)
    print(f"Dataset 1 — Cohen's d per GAN/model for: {f}")
    display(sep_table(df_feats, f, min_n=10))


