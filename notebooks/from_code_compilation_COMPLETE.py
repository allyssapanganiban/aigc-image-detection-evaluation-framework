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
# IMPORTANT: the filename in AIDE is usually "srm_filter_kernel.py" (one underscore)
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
        padding=ksize // 2,   # “same” padding for odd kernels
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
    x = to_tensor(img)  # [C,H,W] in [0,1]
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
    # kernels: list of 2D numpy arrays (HxW)
    ks = [torch.tensor(k, dtype=torch.float32) for k in kernel_list]
    # shape: [K,1,H,W]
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

        # each is [1, C, win, win] or [1,C,H,W] depending on fold; make [C,H,W]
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


# In[31]:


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


# SRM-ish residual features (noise patterns)
SRM_LIKE_KERNELS = [
    # Simple Laplacian-ish
    np.array([[0, -1, 0],
              [-1, 4, -1],
              [0, -1, 0]], dtype=np.float32),

    # 8-neighbor Laplacian
    np.array([[-1, -1, -1],
              [-1,  8, -1],
              [-1, -1, -1]], dtype=np.float32),

    # A common SRM-ish high-pass (1, -2, 1)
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
# 1) Histogram helpers (same vibe as dataset 2)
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
    # log only for the DCT ratio (same idea you used)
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


# ### Second Dataset: UniversalFakeDetect (DM Based)

# In[ ]:


DATA_ROOT2 = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/UniversalFakeDetect (DM Based)/UniversalFakeDetect (DM Based)")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# In[39]:


def list_model_folders(root: Path):
    """Top-level generator/model folders (e.g., dalle, glide_100_10, ldm_200, etc.)."""
    return sorted([p for p in root.iterdir() if p.is_dir()])

def collect_paths2(data_root: Path):
    """
    Returns a list of tuples: (model_name, label, path)
      label: 0=real, 1=fake
    Expects folder structure:
      DATA_ROOT2/
        modelA/0_real/*.jpg ...
        modelA/1_fake/*.jpg ...
        modelB/0_real/...
        modelB/1_fake/...
    """
    rows = []
    for model_dir in list_model_folders(data_root):
        real_dir = model_dir / "0_real"
        fake_dir = model_dir / "1_fake"
        if not real_dir.exists() or not fake_dir.exists():
            # skip anything that doesn't match expected structure
            continue

        for p in real_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                rows.append((model_dir.name, 0, p))

        for p in fake_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                rows.append((model_dir.name, 1, p))

    return rows


# In[46]:


rows2 = collect_paths2(DATA_ROOT2)
df_paths2 = pd.DataFrame(rows2, columns=["model", "label", "path"])
df_paths2["path"] = df_paths2["path"].astype(str)

print("Dataset 2 — num images:", len(df_paths2))
print("Dataset 2 — num models:", df_paths2["model"].nunique())
display(df_paths2.head())


# In[ ]:


def compute_features2(df_paths, img_size=256):
    feats = []
    for _, row in df_paths.iterrows():
        p = row["path"]
        try:
            gray = load_gray(p, size=img_size)

            low, mid, high, hl = dct_band_ratios(gray)      #  DCT band ratios
            r_abs_mean, r_std = residual_stats(gray)         #  residual stats
            lap = laplacian_var(gray)                        # sharpness/noise proxy

            feats.append({
                "path": p,
                "label": int(row["label"]),
                "model": row["model"],
                "dct_low_ratio": low,
                "dct_mid_ratio": mid,
                "dct_high_ratio": high,
                "dct_high_low_ratio": hl,
                "residual_abs_mean": r_abs_mean,
                "residual_std": r_std,
                "lap_var": lap,
            })
        except Exception as e:
            print("skip:", p, "err:", e)
            continue

    return pd.DataFrame(feats)


# In[47]:


# optional: stratified sampling
SAMPLES_PER_CLASS_PER_MODEL2 = 200   # adjust if you want
SEED2 = 42
random.seed(SEED2)

def stratified_sample_df(df_paths, n_per_class_per_model=50, seed=42):
    rng = random.Random(seed)
    sampled = []
    for model_name, sub in df_paths.groupby("model"):
        for label in [0, 1]:
            sub2 = sub[sub["label"] == label]
            k = min(n_per_class_per_model, len(sub2))
            if k == 0:
                continue
            idx = rng.sample(list(sub2.index), k)
            sampled.append(df_paths.loc[idx])
    if len(sampled) == 0:
        return df_paths.iloc[0:0].copy()
    return pd.concat(sampled, ignore_index=True)

df_sample2 = stratified_sample_df(df_paths2, n_per_class_per_model=SAMPLES_PER_CLASS_PER_MODEL2, seed=SEED2)
print("Dataset 2 — sampled:", len(df_sample2))
display(df_sample2.head())


# In[ ]:


df_feats2 = compute_features2(df_sample2, img_size=256)
print("Dataset 2 — features computed:", len(df_feats2))
display(df_feats2.head())


# In[ ]:


def plot_hist(df, feature, title=None, bins=50):
    real = df[df["label"] == 0][feature].dropna()
    fake = df[df["label"] == 1][feature].dropna()

    plt.figure(figsize=(7,4))
    plt.hist(real, bins=bins, alpha=0.6, label="Real")
    plt.hist(fake, bins=bins, alpha=0.6, label="Fake")
    plt.xlabel(feature)
    plt.ylabel("count")
    plt.legend()
    plt.title(title or f"Real vs Fake — {feature}")
    plt.tight_layout()
    plt.show()

# overall
for f in ["dct_high_ratio", "dct_high_low_ratio", "residual_abs_mean", "residual_std", "lap_var"]:
    plot_hist(df_feats2, f, title=f"Dataset 2 (overall) — {f}")

# per model (recommended for seeing shifts)
for model_name, sub in df_feats2.groupby("model"):
    # log1p just for the DCT ratio (usually helps visualization)
    if "dct_high_low_ratio" in sub.columns:
        sub_plot = sub.copy()
        sub_plot["log_dct_high_low_ratio"] = np.log1p(sub_plot["dct_high_low_ratio"])
        plot_hist(sub_plot, "log_dct_high_low_ratio", title=f"{model_name}: log DCT high/low", bins=40)


# In[ ]:


# plot per GAN
FEATURES = ["dct_high_ratio", "dct_high_low_ratio", "residual_abs_mean", "residual_std", "lap_var"]

def plot_hist(df, feature, title=None, bins=50, log1p=False):
    df = df.copy()
    if log1p:
        df[feature] = np.log1p(df[feature].astype(float))

    real = df[df["label"] == 0][feature].dropna().astype(float)
    fake = df[df["label"] == 1][feature].dropna().astype(float)

    if len(real) == 0 or len(fake) == 0:
        print(f"Skipping {title or feature} (missing real/fake samples)")
        return

    plt.figure(figsize=(7,4))
    plt.hist(real, bins=bins, alpha=0.6, label="Real")
    plt.hist(fake, bins=bins, alpha=0.6, label="Fake")
    plt.xlabel(("log1p(" + feature + ")") if log1p else feature)
    plt.ylabel("count")
    plt.legend()
    plt.title(title or f"Real vs Fake — {feature}")
    plt.tight_layout()
    plt.show()


def plot_per_model_hists(df_feats, features=FEATURES, bins=40,
                         log1p_features={"dct_high_low_ratio"}):
    """
    For each model folder (dalle, glide_100_10, ldm_200, ...),
    plot Real vs Fake histograms for each feature.
    """
    for model_name, sub in df_feats.groupby("model"):
        # optional: skip tiny groups to avoid noisy hists
        n_real = (sub["label"] == 0).sum()
        n_fake = (sub["label"] == 1).sum()
        if n_real < 10 or n_fake < 10:
            continue

        for feat in features:
            use_log = feat in log1p_features
            plot_hist(
                sub,
                feat,
                title=f"{model_name}: {'log ' if use_log else ''}{feat}",
                bins=bins,
                log1p=use_log
            )

# Run for dataset 2:
plot_per_model_hists(df_feats2)


# In[ ]:


# quantify separation
def cohen_d(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return (a.mean() - b.mean()) / (np.sqrt((a.var() + b.var()) / 2) + 1e-12)

def sep_table(df, feature, log1p=False, min_n=10):
    rows = []
    for m in sorted(df["model"].unique()):
        sub = df[df["model"] == m].copy()
        if log1p:
            sub[feature] = np.log1p(sub[feature].astype(float))

        r = sub[sub["label"] == 0][feature].dropna().astype(float)
        f = sub[sub["label"] == 1][feature].dropna().astype(float)

        if len(r) < min_n or len(f) < min_n:
            continue

        rows.append({
            "model": m,
            "cohen_d (real-fake)": cohen_d(r, f),
            "real_mean": r.mean(),
            "fake_mean": f.mean(),
            "n_real": len(r),
            "n_fake": len(f),
        })

    out = pd.DataFrame(rows)
    if len(out) == 0:
        return out
    return out.sort_values("cohen_d (real-fake)", key=lambda s: s.abs(), ascending=False)

# Generate one table per feature:
for feat in FEATURES:
    use_log = (feat == "dct_high_low_ratio")  # match your histogram habit
    print("\n" + "="*80)
    print(f"Dataset 2 — separation table for: {feat}" + (" (log1p)" if use_log else ""))
    display(sep_table(df_feats2, feat, log1p=use_log, min_n=10))


# ## AIDE's Code

# In[28]:


import sys
from pathlib import Path
import importlib

AIDE_REPO = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Code/AIDE")

print("AIDE_REPO exists:", AIDE_REPO.exists())
print("AIDE_REPO contents sample:", [p.name for p in AIDE_REPO.iterdir()][:15])
print("data/dct.py exists:", (AIDE_REPO/"data"/"dct.py").exists())
print("data/__init__.py exists:", (AIDE_REPO/"data"/"__init__.py").exists())

# Put repo at the VERY front
sys.path.insert(0, str(AIDE_REPO))
print("sys.path[0]:", sys.path[0])

# If a different 'data' got imported earlier, remove it so Python re-imports correctly
if "data" in sys.modules:
    print("Removing preloaded 'data' module from sys.modules (was:", sys.modules["data"], ")")
    del sys.modules["data"]

# Try importing
try:
    dct_mod = importlib.import_module("data.dct")
    print("Imported data.dct from:", dct_mod.__file__)
except Exception as e:
    print("Import failed:", repr(e))


# In[29]:


# import and point to AIDE repo
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

AIDE_REPO = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Code/AIDE")
spec = importlib.util.spec_from_file_location("aide_dct", str(AIDE_REPO/"data"/"dct.py"))
aide_dct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aide_dct)

DCT_base_Rec_Module = aide_dct.DCT_base_Rec_Module
print("Loaded DCT_base_Rec_Module from:", aide_dct.__file__)

spec = importlib.util.spec_from_file_location("aide_srm", str(AIDE_REPO/"models"/"srm_filter_kernel.py"))
aide_srm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aide_srm)

all_normalized_hpf_list = aide_srm.all_normalized_hpf_list
print("Loaded SRM kernels:", len(all_normalized_hpf_list))


# In[30]:


get_ipython().run_line_magic('matplotlib', 'inline')
import matplotlib.pyplot as plt
plt.rcParams["figure.figsize"] = (7,4)


# In[31]:


def collect_paths(data_root: Path) -> pd.DataFrame:
    """
    Expects:
      data_root/
        <model_name>/
          0_real/
          1_fake/
    OR possibly an extra wrapper folder (sometimes):
      data_root/
        <something>/
          <model_name>/
            0_real/
            1_fake/

    Returns a DataFrame with columns: model, label, path
    """
    data_root = Path(data_root)

    # If the user accidentally points one level too high and there is a single child folder
    # that contains the actual dataset, step into it.
    kids = [p for p in data_root.iterdir() if p.is_dir()]
    if len(kids) == 1 and (kids[0] / "0_real").exists() is False:
        # only step into it if it looks like a wrapper folder
        data_root = kids[0]

    rows = []
    for model_dir in sorted([p for p in data_root.iterdir() if p.is_dir()]):
        real_dir = model_dir / "0_real"
        fake_dir = model_dir / "1_fake"
        if not (real_dir.exists() and fake_dir.exists()):
            # skip folders that aren't model folders
            continue

        for img_path in real_dir.rglob("*"):
            if img_path.is_file() and img_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"]:
                rows.append((model_dir.name, 0, img_path))

        for img_path in fake_dir.rglob("*"):
            if img_path.is_file() and img_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"]:
                rows.append((model_dir.name, 1, img_path))

    df = pd.DataFrame(rows, columns=["model", "label", "path"])
    df["path"] = df["path"].astype(str)
    return df


# In[32]:


# optional
import random

def stratified_sample_df(df_paths, n_per_class_per_model=200, seed=42):
    rng = random.Random(seed)
    sampled_chunks = []
    for model_name, sub in df_paths.groupby("model"):
        for label in [0, 1]:
            sub2 = sub[sub["label"] == label]
            k = min(n_per_class_per_model, len(sub2))
            if k == 0:
                continue
            idx = rng.sample(list(sub2.index), k)
            sampled_chunks.append(df_paths.loc[idx])
    if not sampled_chunks:
        return df_paths.iloc[0:0].copy()
    return pd.concat(sampled_chunks, ignore_index=True)


# In[33]:


# summary stats per patch
    # mean, std
    # energy = mean(x^2)
    # abs_mean = mean(abs(x))

dct_mod = DCT_base_Rec_Module()  # defaults: window_size=32, output=256
dct_mod.eval()

def summarize_tensor(x):
    # x: torch tensor
    x = x.float()
    return {
        "mean": float(x.mean().item()),
        "std": float(x.std().item()),
        "abs_mean": float(x.abs().mean().item()),
        "energy": float((x * x).mean().item()),
    }

@torch.no_grad()
def extract_aide_dct_stats(x_rgb):
    # x_rgb: [C,256,256]
    x_minmin, x_maxmax, x_minmin1, x_maxmax1 = dct_mod(x_rgb)

    out = {}
    for name, t in [
        ("dct_minmin", x_minmin),
        ("dct_maxmax", x_maxmax),
        ("dct_minmin1", x_minmin1),
        ("dct_maxmax1", x_maxmax1),
    ]:
        stats = summarize_tensor(t)
        for k, v in stats.items():
            out[f"{name}_{k}"] = v
    return out


# In[34]:


def rgb_to_gray(x_rgb):
    # x_rgb: [3,H,W]
    r, g, b = x_rgb[0], x_rgb[1], x_rgb[2]
    return (0.2989*r + 0.5870*g + 0.1140*b).unsqueeze(0)  # [1,H,W]

def build_kernel_bank(kernel_list, device="cpu"):
    # returns weight tensor [K,1,kh,kw] and list of sizes
    weights = []
    sizes = []
    for k in kernel_list:
        k = torch.tensor(k, dtype=torch.float32, device=device)
        weights.append(k.unsqueeze(0).unsqueeze(0))  # [1,1,kh,kw]
        sizes.append(k.shape[-1])
    W = torch.cat(weights, dim=0)  # [K,1,kh,kw] (but kh/kw vary!)
    return W, sizes

# Because kernels are mixed 3x3 and 5x5, we apply them in groups:
kernels_3 = [k for k in all_normalized_hpf_list if k.shape[0] == 3]
kernels_5 = [k for k in all_normalized_hpf_list if k.shape[0] == 5]

def apply_kernels(gray, kernel_list):
    # gray: [1,H,W]
    # returns responses [K,H,W]
    device = gray.device
    responses = []
    for k in kernel_list:
        w = torch.tensor(k, dtype=torch.float32, device=device).view(1,1,k.shape[0],k.shape[1])
        pad = k.shape[0] // 2
        y = F.conv2d(gray.unsqueeze(0), w, padding=pad)  # [1,1,H,W]
        responses.append(y.squeeze(0))  # [1,H,W]
    return torch.cat(responses, dim=0)  # [K,H,W]

@torch.no_grad()
def extract_aide_srm_stats(x_rgb):
    gray = rgb_to_gray(x_rgb)  # [1,H,W]

    r3 = apply_kernels(gray, kernels_3)  # [K3,H,W]
    r5 = apply_kernels(gray, kernels_5)  # [K5,H,W]
    rall = torch.cat([r3, r5], dim=0)    # [K,H,W]

    out = {}
    # summary over all responses stacked
    out["srm_all_abs_mean"] = float(rall.abs().mean().item())
    out["srm_all_std"] = float(rall.std().item())
    out["srm_all_energy"] = float((rall*rall).mean().item())

    # size-specific
    out["srm_3x3_abs_mean"] = float(r3.abs().mean().item())
    out["srm_3x3_std"] = float(r3.std().item())
    out["srm_3x3_energy"] = float((r3*r3).mean().item())

    out["srm_5x5_abs_mean"] = float(r5.abs().mean().item())
    out["srm_5x5_std"] = float(r5.std().item())
    out["srm_5x5_energy"] = float((r5*r5).mean().item())

    # per-kernel energy (mean across kernels)
    per_kernel_energy = (rall*rall).mean(dim=(1,2))  # [K]
    out["srm_kernel_energy_mean"] = float(per_kernel_energy.mean().item())
    out["srm_kernel_energy_std"] = float(per_kernel_energy.std().item())
    return out


# In[43]:


@torch.no_grad()
def compute_aide_features(df_paths, img_size=256, max_print_errors=10):
    feats = []
    err_count = 0

    for _, row in df_paths.iterrows():
        p = row["path"]
        try:
            x = load_rgb_tensor(p, size=img_size)
            dct_stats = extract_aide_dct_stats(x)
            srm_stats = extract_aide_srm_stats(x)

            rec = {
                "path": p,
                "label": int(row["label"]),
                "model": row["model"],
            }
            rec.update(dct_stats)
            rec.update(srm_stats)
            feats.append(rec)

        except Exception as e:
            err_count += 1
            if err_count <= max_print_errors:
                print("skip:", p, "err:", e)
            continue

    return pd.DataFrame(feats)


# In[36]:


def plot_hist(df, feature, title=None, bins=60):
    real = df[df["label"] == 0][feature].dropna()
    fake = df[df["label"] == 1][feature].dropna()

    plt.figure(figsize=(7,4))
    plt.hist(real, bins=bins, alpha=0.6, label="Real")
    plt.hist(fake, bins=bins, alpha=0.6, label="Fake")
    plt.xlabel(feature)
    plt.ylabel("count")
    plt.title(title or f"Real vs Fake — {feature}")
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_hist_log1p(df, feature, title=None, bins=60):
    real = df[df["label"] == 0][feature].dropna()
    fake = df[df["label"] == 1][feature].dropna()

    real_log = np.log1p(real)
    fake_log = np.log1p(fake)

    plt.figure(figsize=(7,4))
    plt.hist(real_log, bins=bins, alpha=0.6, label="Real")
    plt.hist(fake_log, bins=bins, alpha=0.6, label="Fake")
    plt.xlabel(f"log1p({feature})")
    plt.ylabel("count")
    plt.title(title or f"Real vs Fake — log1p({feature})")
    plt.legend()
    plt.tight_layout()
    plt.show()

def cohen_d(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return (a.mean() - b.mean()) / (np.sqrt((a.var() + b.var())/2) + 1e-12)

def sep_table(df, feature):
    rows = []
    for m in sorted(df["model"].unique()):
        sub = df[df["model"] == m]
        r = sub[sub["label"] == 0][feature].dropna()
        f = sub[sub["label"] == 1][feature].dropna()
        if len(r) < 10 or len(f) < 10:
            continue
        rows.append({
            "model": m,
            "cohen_d (real-fake)": cohen_d(r, f),
            "real_mean": float(r.mean()),
            "fake_mean": float(f.mean()),
        })
    out = pd.DataFrame(rows)
    if len(out) == 0:
        return out
    return out.sort_values("cohen_d (real-fake)", key=lambda s: s.abs(), ascending=False)


# In[48]:


# dataset 1 (GAN based)
DATA_ROOT1 = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/Self-Synthesis (GAN Based)/Self-Synthesis (GAN Based)")
df_paths1 = collect_paths(DATA_ROOT1)

df_sample1 = stratified_sample_df(df_paths1, n_per_class_per_model=200, seed=42)
df_aide1 = compute_aide_features(df_sample1, img_size=256)

df_aide1.head(), df_aide1["model"].nunique(), len(df_aide1)


# In[49]:


# dataset 2 (DM based)
DATA_ROOT2 = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/UniversalFakeDetect (DM Based)/UniversalFakeDetect (DM Based)")
df_paths2 = collect_paths(DATA_ROOT2)

df_sample2 = stratified_sample_df(df_paths2, n_per_class_per_model=200, seed=42)
df_aide2 = compute_aide_features(df_sample2, img_size=256)

df_aide2.head(), df_aide2["model"].nunique(), len(df_aide2)


# In[ ]:


df_aide1.shape, df_aide1.columns


# In[ ]:


[c for c in df_aide1.columns if c not in ["path","label","model"]]


# In[ ]:


AIDE_FEATURES = [
 'dct_minmin_mean','dct_minmin_std','dct_minmin_abs_mean','dct_minmin_energy',
 'dct_maxmax_mean','dct_maxmax_std','dct_maxmax_abs_mean','dct_maxmax_energy',
 'dct_minmin1_mean','dct_minmin1_std','dct_minmin1_abs_mean','dct_minmin1_energy',
 'dct_maxmax1_mean','dct_maxmax1_std','dct_maxmax1_abs_mean','dct_maxmax1_energy',
 'srm_all_abs_mean','srm_all_std','srm_all_energy',
 'srm_3x3_abs_mean','srm_3x3_std','srm_3x3_energy',
 'srm_5x5_abs_mean','srm_5x5_std','srm_5x5_energy',
 'srm_kernel_energy_mean','srm_kernel_energy_std'
]


# In[67]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def get_existing_numeric_features(df, features):
    existing = []
    for f in features:
        if f in df.columns:
            s = pd.to_numeric(df[f], errors="coerce")
            if s.notna().sum() > 0:
                existing.append(f)
    return existing

def maybe_log_feature_name(feature):
    return ("energy" in feature) or ("abs_mean" in feature) or ("std" in feature)

def plot_feature_overall_and_per_model(df, feature, bins=60, log_mode="auto", max_models=None):
    """
    log_mode: "auto" | "always" | "never"
    max_models: limit number of models plotted (None = all)
    """
    df = df.copy()
    df[feature] = pd.to_numeric(df[feature], errors="coerce")

    use_log = (log_mode == "always") or (log_mode == "auto" and maybe_log_feature_name(feature))

    # overall
    if use_log:
        plot_hist_log1p(df, feature, title=f"OVERALL — log1p({feature})", bins=bins)
    else:
        plot_hist(df, feature, title=f"OVERALL — {feature}", bins=bins)

    # per model
    models = sorted(df["model"].dropna().unique())
    if max_models is not None:
        models = models[:max_models]

    for m in models:
        sub = df[df["model"] == m]
        if (sub["label"] == 0).sum() < 10 or (sub["label"] == 1).sum() < 10:
            continue

        if use_log:
            plot_hist_log1p(sub, feature, title=f"{m} — log1p({feature})", bins=bins)
        else:
            plot_hist(sub, feature, title=f"{m} — {feature}", bins=bins)


# In[ ]:


# dataset 1
# ---- controls you can tweak ----
MAX_MODELS_1   = None     # None = all models
MAX_FEATURES_1 = 6     # None = all features
BINS_1         = 60
LOG_MODE_1     = "auto"  # "auto" | "always" | "never"

# ---- figure out which features exist + are numeric ----
features1_all = get_existing_numeric_features(df_aide1, AIDE_FEATURES)
print("Dataset 1 (AIDE)")
print("Rows:", len(df_aide1), "| Models:", df_aide1["model"].nunique(), "| Labels:", df_aide1["label"].value_counts().to_dict())
print("Available numeric features:", len(features1_all))
print(features1_all)

# ---- choose how many to plot ----
features1_plot = features1_all if MAX_FEATURES_1 is None else features1_all[:MAX_FEATURES_1]
print("\nPlotting features (Dataset 1):", len(features1_plot))
print(features1_plot)

# ---- plot them ----
for feat in features1_plot:
    print(f"\n=== Dataset 1: {feat} ===")
    plot_feature_overall_and_per_model(df_aide1, feat, bins=BINS_1, log_mode=LOG_MODE_1, max_models=MAX_MODELS_1)


# In[ ]:


# ---- controls you can tweak ----
MAX_MODELS_2   = None     # None = all models
MAX_FEATURES_2 = 6     # None = all features
BINS_2         = 60
LOG_MODE_2     = "auto"  # "auto" | "always" | "never"

# ---- figure out which features exist + are numeric ----
features2_all = get_existing_numeric_features(df_aide2, AIDE_FEATURES)
print("Dataset 2 (AIDE)")
print("Rows:", len(df_aide2), "| Models:", df_aide2["model"].nunique(), "| Labels:", df_aide2["label"].value_counts().to_dict())
print("Available numeric features:", len(features2_all))
print(features2_all)

# ---- choose how many to plot ----
features2_plot = features2_all if MAX_FEATURES_2 is None else features2_all[:MAX_FEATURES_2]
print("\nPlotting features (Dataset 2):", len(features2_plot))
print(features2_plot)

# ---- plot them ----
for feat in features2_plot:
    print(f"\n=== Dataset 2: {feat} ===")
    plot_feature_overall_and_per_model(df_aide2, feat, bins=BINS_2, log_mode=LOG_MODE_2, max_models=MAX_MODELS_2)


# In[ ]:


# specific features to plot:
FEATURES_TO_PLOT = [
    # SRM (log1p)
    "srm_all_energy",
    "srm_3x3_energy",
    "srm_kernel_energy_std",

    # DCT (log1p)
    "dct_maxmax_energy",
    "dct_maxmax_abs_mean",
    "dct_maxmax1_energy",
]


# In[ ]:


def plot_selected_features_per_model(df, dataset_name="Dataset", features=None, bins=60):
    if features is None:
        features = FEATURES_TO_PLOT

    print(f"\n===== {dataset_name} =====")
    print("Rows:", len(df), "| Models:", df["model"].nunique(), "| Labels:", df["label"].value_counts().to_dict())

    # Keep only features that exist
    features_existing = [f for f in features if f in df.columns]
    missing = [f for f in features if f not in df.columns]
    if missing:
        print("Missing features (skip):", missing)

    print("Plotting features:", features_existing)

    # For each feature: plot per model, then show Cohen's d table
    for feat in features_existing:
        print(f"\n--- {dataset_name}: log1p({feat}) per model ---")

        for m in sorted(df["model"].dropna().unique()):
            sub = df[df["model"] == m]

            # need enough examples
            if (sub["label"] == 0).sum() < 10 or (sub["label"] == 1).sum() < 10:
                continue

            # log1p histogram (your helper)
            plot_hist_log1p(sub, feat, title=f"{dataset_name} — {m}: log1p({feat})", bins=bins)

        # Cohen's d table per model for this feature
        tbl = sep_table(df, feat)
        if len(tbl) == 0:
            print("No Cohen's d table (not enough data per model).")
        else:
            display(tbl)


# In[ ]:


# Dataset 1
plot_selected_features_per_model(
    df_aide1,
    dataset_name="Dataset 1 (Self-Synthesis GAN-based)",
    features=FEATURES_TO_PLOT,
    bins=60
)

# Dataset 2
plot_selected_features_per_model(
    df_aide2,
    dataset_name="Dataset 2 (UniversalFakeDetect DM-based)",
    features=FEATURES_TO_PLOT,
    bins=60
)


# In[ ]:


# ranks strongest features per model and then plots those
def cohen_d(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return (a.mean() - b.mean()) / (np.sqrt((a.var() + b.var())/2) + 1e-12)

def strongest_features_per_model(df, features=AIDE_FEATURES, min_n=30, top_k=5):
    rows = []
    for model_name in sorted(df["model"].unique()):
        sub = df[df["model"] == model_name]
        for feat in features:
            if feat not in sub.columns:
                continue
            r = sub[sub["label"] == 0][feat].dropna()
            f = sub[sub["label"] == 1][feat].dropna()
            if len(r) < min_n or len(f) < min_n:
                continue
            d = cohen_d(r, f)
            rows.append({
                "model": model_name,
                "feature": feat,
                "cohen_d (real-fake)": float(d),
                "abs_d": float(abs(d)),
                "real_mean": float(r.mean()),
                "fake_mean": float(f.mean()),
                "n_real": int(len(r)),
                "n_fake": int(len(f)),
            })

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    # top-k per model by abs(d)
    out = out.sort_values(["model", "abs_d"], ascending=[True, False])
    return out.groupby("model").head(top_k).reset_index(drop=True)


# In[ ]:


# ranks strongest models for a specific features
def strongest_models_for_feature(df, feature, min_n=30):
    rows = []
    for model_name in sorted(df["model"].unique()):
        sub = df[df["model"] == model_name]
        if feature not in sub.columns:
            continue
        r = sub[sub["label"] == 0][feature].dropna()
        f = sub[sub["label"] == 1][feature].dropna()
        if len(r) < min_n or len(f) < min_n:
            continue
        rows.append({
            "model": model_name,
            "cohen_d (real-fake)": float(cohen_d(r, f)),
            "abs_d": float(abs(cohen_d(r, f))),
            "real_mean": float(r.mean()),
            "fake_mean": float(f.mean()),
            "n_real": int(len(r)),
            "n_fake": int(len(f)),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("abs_d", ascending=False).reset_index(drop=True)


# In[ ]:


# Dataset 1: strongest features per GAN model
top1 = strongest_features_per_model(df_aide1, top_k=5, min_n=50)
display(top1)

# Dataset 2: strongest features per model folder
top2 = strongest_features_per_model(df_aide2, top_k=5, min_n=50)
display(top2)


# In[ ]:


SHORTLIST = [
    "srm_all_energy",
    "srm_3x3_energy",
    "srm_kernel_energy_std",
    "dct_maxmax_energy",
    "dct_maxmax_abs_mean",
]

for feat in SHORTLIST:
    print("\n=== Dataset 1 strongest models for:", feat, "===")
    display(strongest_models_for_feature(df_aide1, feat, min_n=50))

    print("\n=== Dataset 2 strongest models for:", feat, "===")
    display(strongest_models_for_feature(df_aide2, feat, min_n=50))


# In[ ]:


import numpy as np
import pandas as pd

# ----------------------------
# Helpers
# ----------------------------
def cohen_d(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    # pooled std (population-style)
    denom = np.sqrt((a.var() + b.var()) / 2.0) + 1e-12
    return (a.mean() - b.mean()) / denom

def infer_feature_cols(df, exclude=("path", "label", "model")):
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]

def compute_cohens_all(df, feature_cols=None, min_n=20):
    """
    Returns a long dataframe with cohen's d for every (model, feature).
    Columns: model, feature, cohen_d, abs_d, real_mean, fake_mean, n_real, n_fake
    """
    if feature_cols is None:
        feature_cols = infer_feature_cols(df)

    rows = []
    for model_name, sub in df.groupby("model"):
        real = sub[sub["label"] == 0]
        fake = sub[sub["label"] == 1]

        for feat in feature_cols:
            r = real[feat].dropna().astype(float)
            f = fake[feat].dropna().astype(float)

            if len(r) < min_n or len(f) < min_n:
                continue

            d = cohen_d(r.values, f.values)
            rows.append({
                "model": model_name,
                "feature": feat,
                "cohen_d (real-fake)": float(d),
                "abs_d": float(abs(d)),
                "real_mean": float(r.mean()),
                "fake_mean": float(f.mean()),
                "n_real": int(len(r)),
                "n_fake": int(len(f)),
            })

    out = pd.DataFrame(rows)
    if len(out) == 0:
        return out
    return out.sort_values("abs_d", ascending=False).reset_index(drop=True)

def summarize_top_features(cohens_df, top_k=15, agg="median"):
    """
    Aggregate across models to find the strongest features overall.
    agg: "median" or "mean" of abs_d across models.
    """
    if len(cohens_df) == 0:
        return cohens_df

    g = cohens_df.groupby("feature")["abs_d"]
    if agg == "mean":
        score = g.mean()
    else:
        score = g.median()

    out = score.sort_values(ascending=False).head(top_k).reset_index()
    out = out.rename(columns={"abs_d": f"{agg}_abs_d_across_models"})
    # also show how many models contributed
    out["n_models"] = cohens_df.groupby("feature")["model"].nunique().reindex(out["feature"]).values
    return out

def summarize_top_pairs(cohens_df, top_k=25):
    """Strongest model+feature pairs."""
    if len(cohens_df) == 0:
        return cohens_df
    return cohens_df.sort_values("abs_d", ascending=False).head(top_k).reset_index(drop=True)

def summarize_top_features_per_model(cohens_df, top_k=10):
    """For each model, return its top_k strongest features."""
    if len(cohens_df) == 0:
        return cohens_df
    return (cohens_df.sort_values(["model", "abs_d"], ascending=[True, False])
                     .groupby("model")
                     .head(top_k)
                     .reset_index(drop=True))

# ----------------------------
# Run for Dataset 1 and Dataset 2
# ----------------------------
# If you want to restrict to AIDE-only features explicitly:
AIDE_FEATURES = [
 'dct_minmin_mean','dct_minmin_std','dct_minmin_abs_mean','dct_minmin_energy',
 'dct_maxmax_mean','dct_maxmax_std','dct_maxmax_abs_mean','dct_maxmax_energy',
 'dct_minmin1_mean','dct_minmin1_std','dct_minmin1_abs_mean','dct_minmin1_energy',
 'dct_maxmax1_mean','dct_maxmax1_std','dct_maxmax1_abs_mean','dct_maxmax1_energy',
 'srm_all_abs_mean','srm_all_std','srm_all_energy',
 'srm_3x3_abs_mean','srm_3x3_std','srm_3x3_energy',
 'srm_5x5_abs_mean','srm_5x5_std','srm_5x5_energy',
 'srm_kernel_energy_mean','srm_kernel_energy_std'
]

# Use intersection with columns to be safe
feat_cols1 = [c for c in AIDE_FEATURES if c in df_aide1.columns]
feat_cols2 = [c for c in AIDE_FEATURES if c in df_aide2.columns]

cohens1 = compute_cohens_all(df_aide1, feature_cols=feat_cols1, min_n=20)
cohens2 = compute_cohens_all(df_aide2, feature_cols=feat_cols2, min_n=20)

print("Dataset 1: cohen rows =", len(cohens1), "| models =", df_aide1["model"].nunique(), "| feats =", len(feat_cols1))
print("Dataset 2: cohen rows =", len(cohens2), "| models =", df_aide2["model"].nunique(), "| feats =", len(feat_cols2))

# ----------------------------
# Outputs you want
# ----------------------------
TOP_K_FEATS = 15
TOP_K_PAIRS = 30
TOP_K_PER_MODEL = 8

# 1) Top features overall (aggregated across models)
top_feats1 = summarize_top_features(cohens1, top_k=TOP_K_FEATS, agg="median")
top_feats2 = summarize_top_features(cohens2, top_k=TOP_K_FEATS, agg="median")

# 2) Top model+feature pairs
top_pairs1 = summarize_top_pairs(cohens1, top_k=TOP_K_PAIRS)
top_pairs2 = summarize_top_pairs(cohens2, top_k=TOP_K_PAIRS)

# 3) For each model: its strongest features
top_per_model1 = summarize_top_features_per_model(cohens1, top_k=TOP_K_PER_MODEL)
top_per_model2 = summarize_top_features_per_model(cohens2, top_k=TOP_K_PER_MODEL)

display(top_feats1)
display(top_feats2)

display(top_pairs1)
display(top_pairs2)

display(top_per_model1)
display(top_per_model2)

# (optional) Save to CSV so you can inspect/sort in Excel
cohens1.to_csv("cohens_dataset1_all_features.csv", index=False)
cohens2.to_csv("cohens_dataset2_all_features.csv", index=False)
print("Saved CSVs: cohens_dataset1_all_features.csv, cohens_dataset2_all_features.csv")


# In[ ]:





# # Next Deliverable

# In[ ]:


import sys
get_ipython().system('{sys.executable} -m pip install -U scikit-learn')


# In[ ]:


from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC


# In[27]:


import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score, classification_report

# -------------------------
# Utilities
# -------------------------
def get_feature_cols(df):
    """All numeric feature columns excluding metadata."""
    drop = {"path", "label", "model"}
    feat_cols = []
    for c in df.columns:
        if c in drop: 
            continue
        # keep numeric
        if pd.api.types.is_numeric_dtype(df[c]):
            feat_cols.append(c)
    return feat_cols

def make_svm_pipeline(use_pca=False, n_components=0.95, C=1.0, gamma="scale"):
    """
    SVM pipeline:
      Standardize -> (optional PCA) -> SVC
    """
    steps = [("scaler", StandardScaler())]
    if use_pca:
        # n_components can be float (variance) or int
        steps.append(("pca", PCA(n_components=n_components, random_state=42)))
    steps.append(("svm", SVC(kernel="rbf", C=C, gamma=gamma, probability=True, class_weight="balanced", random_state=42)))
    return Pipeline(steps)

def eval_binary(clf, X_train, y_train, X_test, y_test, name="model"):
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)

    acc = accuracy_score(y_test, pred)
    bacc = balanced_accuracy_score(y_test, pred)
    cm = confusion_matrix(y_test, pred)

    # ROC-AUC (needs probabilities)
    try:
        proba = clf.predict_proba(X_test)[:,1]
        auc = roc_auc_score(y_test, proba)
    except Exception:
        auc = np.nan

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f} | Balanced Acc: {bacc:.4f} | ROC-AUC: {auc:.4f}")
    print("Confusion matrix [ [TN FP] [FN TP] ]:")
    print(cm)
    print("\nClassification report:")
    print(classification_report(y_test, pred, digits=4))
    return {"acc": acc, "bacc": bacc, "auc": auc, "cm": cm}

# -------------------------
# A) Random split evaluation (quick sanity check)
# -------------------------
def run_random_split(df, test_size=0.25, use_pca=False, n_components=0.95, C=1.0, gamma="scale", seed=42):
    feat_cols = get_feature_cols(df)
    X = df[feat_cols].values
    y = df["label"].astype(int).values

    # Stratify by y only (basic)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    clf = make_svm_pipeline(use_pca=use_pca, n_components=n_components, C=C, gamma=gamma)
    return eval_binary(clf, X_train, y_train, X_test, y_test,
                       name=f"SVM{' + PCA' if use_pca else ''} (random split)")

# -------------------------
# B) Cross-model evaluation (more “universal” test)
#    Train on all models except one; test on held-out model.
# -------------------------
def run_leave_one_model_out(df, use_pca=False, n_components=0.95, C=1.0, gamma="scale", min_per_class=50):
    feat_cols = get_feature_cols(df)
    results = []

    for m in sorted(df["model"].unique()):
        test_df = df[df["model"] == m].copy()
        train_df = df[df["model"] != m].copy()

        # Ensure held-out model has enough real/fake to be meaningful
        n0 = (test_df["label"] == 0).sum()
        n1 = (test_df["label"] == 1).sum()
        if min(n0, n1) < min_per_class:
            print(f"Skipping model={m} (too few samples: real={n0}, fake={n1})")
            continue

        X_train = train_df[feat_cols].values
        y_train = train_df["label"].astype(int).values
        X_test  = test_df[feat_cols].values
        y_test  = test_df["label"].astype(int).values

        clf = make_svm_pipeline(use_pca=use_pca, n_components=n_components, C=C, gamma=gamma)
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)

        acc  = accuracy_score(y_test, pred)
        bacc = balanced_accuracy_score(y_test, pred)

        try:
            proba = clf.predict_proba(X_test)[:,1]
            auc = roc_auc_score(y_test, proba)
        except Exception:
            auc = np.nan

        results.append({
            "heldout_model": m,
            "n_test": len(test_df),
            "real_test": int(n0),
            "fake_test": int(n1),
            "acc": acc,
            "bacc": bacc,
            "auc": auc
        })

    res_df = pd.DataFrame(results).sort_values("bacc", ascending=False)
    print(f"\n=== Leave-one-model-out results: SVM{' + PCA' if use_pca else ''} ===")
    display(res_df)
    print("\nSummary (mean):")
    print(res_df[["acc","bacc","auc"]].mean(numeric_only=True))
    return res_df


# In[40]:


# Run for Dataset 1
# Dataset 1 (AIDE features)
df = df_aide1.copy()

# Quick baseline
run_random_split(df, use_pca=False)
run_random_split(df, use_pca=True, n_components=0.95)

# Universal-ish test: hold out each GAN model
run_leave_one_model_out(df, use_pca=False)
run_leave_one_model_out(df, use_pca=True, n_components=0.95)


# In[ ]:


# Dataset 2 (AIDE features)
df = df_aide2.copy()

run_random_split(df, use_pca=False)
run_random_split(df, use_pca=True, n_components=0.95)

run_leave_one_model_out(df, use_pca=False)
run_leave_one_model_out(df, use_pca=True, n_components=0.95)


# In[ ]:





# # Low-Level AIDE Features: SVM + PCA + CNN Pipeline

# In[19]:


import os, random, math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

import torch
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score, classification_report


# In[20]:


def collect_image_paths(DATA_ROOT: Path, exts=(".png",".jpg",".jpeg",".webp"), max_per_class=None, seed=42):
    """
    Returns DataFrame with columns: model, label, path
    DATA_ROOT/
      ModelA/
        0_real/
        1_fake/
      ModelB/
        0_real/
        1_fake/
    """
    rng = random.Random(seed)
    rows = []

    DATA_ROOT = Path(DATA_ROOT)
    assert DATA_ROOT.exists() and DATA_ROOT.is_dir(), f"Bad DATA_ROOT: {DATA_ROOT}"

    for model_dir in sorted([p for p in DATA_ROOT.iterdir() if p.is_dir()]):
        model = model_dir.name
        for label_name, label in [("0_real", 0), ("1_fake", 1)]:
            cls_dir = model_dir / label_name
            if not cls_dir.exists():
                continue

            paths = [p for p in cls_dir.rglob("*") if p.suffix.lower() in exts]
            if max_per_class is not None and len(paths) > max_per_class:
                rng.shuffle(paths)
                paths = paths[:max_per_class]

            for p in paths:
                rows.append((model, label, p))

    df = pd.DataFrame(rows, columns=["model","label","path"])
    return df


# In[21]:


from scipy.fftpack import dct

def dct2(x):
    return dct(dct(x.T, norm="ortho").T, norm="ortho")

def idct2(X):
    from scipy.fftpack import idct
    return idct(idct(X.T, norm="ortho").T, norm="ortho")

def extract_dct_extreme_patches(gray_256, patch=32, stride=16):
    H, W = gray_256.shape
    patches = []
    energies = []

    for y in range(0, H - patch + 1, stride):
        for x in range(0, W - patch + 1, stride):
            p = gray_256[y:y+patch, x:x+patch]
            C = dct2(p)
            E = float((C**2).sum())
            patches.append(p)
            energies.append(E)

    energies = np.array(energies)
    min_idx = int(np.argmin(energies))
    max_idx = int(np.argmax(energies))

    return patches[min_idx], patches[max_idx]


# In[22]:


# --- SRM kernels (normalized-style bank) ---
# Subset representative of AIDE SRM bank:
#  - classic 3x3/5x5 high-pass and "square" residual kernels

def _np(a): return np.array(a, dtype=np.float32)

# 3x3 "square" and edges
square_3x3 = _np([[-1,2,-1],[2,-4,2],[-1,2,-1]]) / 4.0

filter_edge_3x3 = [
    _np([[-1,2,-1],[2,-4,2],[0,0,0]]) / 4.0,
    _np([[0,2,-1],[0,-4,2],[0,2,-1]]) / 4.0,
    _np([[0,0,0],[2,-4,2],[-1,2,-1]]) / 4.0,
    _np([[-1,2,0],[2,-4,0],[-1,2,0]]) / 4.0,
]

# 5x5 "square" and edges
square_5x5 = _np([
  [-1, 2,-2, 2,-1],
  [ 2,-6, 8,-6, 2],
  [-2, 8,-12,8,-2],
  [ 2,-6, 8,-6, 2],
  [-1, 2,-2, 2,-1]
]) / 12.0

filter_edge_5x5 = [
    _np([
      [-1, 2,-2, 2,-1],
      [ 2,-6, 8,-6, 2],
      [-2, 8,-12,8,-2],
      [ 0, 0, 0, 0, 0],
      [ 0, 0, 0, 0, 0]
    ]) / 12.0,
    _np([
      [0,0,-2,2,-1],
      [0,0, 8,-6,2],
      [0,0,-12,8,-2],
      [0,0, 8,-6,2],
      [0,0,-2,2,-1]
    ]) / 12.0,
]

# kernel bank
SRM_3x3 = filter_edge_3x3 + [square_3x3]
SRM_5x5 = filter_edge_5x5 + [square_5x5]

def make_srm_conv(kernel_list, ksize):
    ks = []
    for k in kernel_list:
        k = np.asarray(k, dtype=np.float32)
        assert k.shape == (ksize, ksize)
        ks.append(torch.tensor(k, dtype=torch.float32))

    weight = torch.stack([k.unsqueeze(0) for k in ks], dim=0)  # [K,1,H,W]
    conv = torch.nn.Conv2d(1, weight.shape[0], kernel_size=(ksize,ksize),
                           bias=False, padding=ksize//2)
    conv.weight.data = weight
    conv.weight.requires_grad_(False)
    conv.eval()
    return conv

_srm_3x3 = make_srm_conv(SRM_3x3, 3)
_srm_5x5 = make_srm_conv(SRM_5x5, 5)

@torch.no_grad()
def srm_apply_all(gray_1xHxW):
    x = gray_1xHxW.unsqueeze(0)   # [1,1,H,W]
    r3 = _srm_3x3(x).squeeze(0)   # [K3,H,W]
    r5 = _srm_5x5(x).squeeze(0)   # [K5,H,W]
    r_all = torch.cat([r3, r5], dim=0)
    return r_all, r3, r5


# In[23]:


def img_to_gray_256(path):
    img = Image.open(path).convert("RGB").resize((256,256))
    arr = np.asarray(img).astype(np.float32) / 255.0
    gray = 0.299*arr[:,:,0] + 0.587*arr[:,:,1] + 0.114*arr[:,:,2]
    return gray

def patch_stats(patch):
    patch = patch.astype(np.float32)
    mean = float(patch.mean())
    std  = float(patch.std())
    abs_mean = float(np.abs(patch).mean())
    energy = float((patch**2).mean())
    return mean, std, abs_mean, energy

def bank_stats(rbank):
    abs_mean = float(rbank.abs().mean().cpu())
    std      = float(rbank.std().cpu())
    energy   = float((rbank**2).mean().cpu())
    return abs_mean, std, energy

def compute_features(df_paths, max_images=None, seed=42):
    """
    df_paths: columns model,label,path
    returns df_feats with feature columns.
    """
    rng = random.Random(seed)
    rows = df_paths.to_dict("records")
    if max_images is not None and len(rows) > max_images:
        rng.shuffle(rows)
        rows = rows[:max_images]

    out = []
    for r in rows:
        path = Path(r["path"])
        label = int(r["label"])
        model = r["model"]

        try:
            gray = img_to_gray_256(path)
        except Exception as e:
            continue

        # --- DCT extreme patches ---
        pmin, pmax = extract_dct_extreme_patches(gray, patch=32, stride=16)
        dmin_mean, dmin_std, dmin_abs, dmin_eng = patch_stats(pmin)
        dmax_mean, dmax_std, dmax_abs, dmax_eng = patch_stats(pmax)

        # --- SRM residuals ---
        t = torch.tensor(gray, dtype=torch.float32).unsqueeze(0)  # [1,H,W]
        r_all, r3, r5 = srm_apply_all(t)

        srm_all_abs, srm_all_std, srm_all_eng = bank_stats(r_all)
        srm_3_abs,  srm_3_std,  srm_3_eng  = bank_stats(r3)
        srm_5_abs,  srm_5_std,  srm_5_eng  = bank_stats(r5)

        kernel_energy = (r_all**2).mean(dim=(1,2))  # [K]
        srm_ke_mean = float(kernel_energy.mean().cpu())
        srm_ke_std  = float(kernel_energy.std().cpu())

        out.append({
            "path": str(path),
            "label": label,
            "model": model,

            "dct_minmin_mean": dmin_mean,
            "dct_minmin_std": dmin_std,
            "dct_minmin_abs_mean": dmin_abs,
            "dct_minmin_energy": dmin_eng,

            "dct_maxmax_mean": dmax_mean,
            "dct_maxmax_std": dmax_std,
            "dct_maxmax_abs_mean": dmax_abs,
            "dct_maxmax_energy": dmax_eng,

            "srm_all_abs_mean": srm_all_abs,
            "srm_all_std": srm_all_std,
            "srm_all_energy": srm_all_eng,

            "srm_3x3_abs_mean": srm_3_abs,
            "srm_3x3_std": srm_3_std,
            "srm_3x3_energy": srm_3_eng,

            "srm_5x5_abs_mean": srm_5_abs,
            "srm_5x5_std": srm_5_std,
            "srm_5x5_energy": srm_5_eng,

            "srm_kernel_energy_mean": srm_ke_mean,
            "srm_kernel_energy_std": srm_ke_std,
        })

    return pd.DataFrame(out)


# In[29]:


def get_feature_cols(df):
    drop = {"path", "label", "model"}
    feat_cols = []
    for c in df.columns:
        if c in drop: 
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            feat_cols.append(c)
    return feat_cols

def make_svm_pipeline(use_pca=False, n_components=0.95, C=1.0, gamma="scale"):
    steps = [("scaler", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=n_components, random_state=42)))
    steps.append(("svm", SVC(kernel="rbf", C=C, gamma=gamma, probability=True,
                             class_weight="balanced", random_state=42)))
    return Pipeline(steps)

def eval_binary(clf, X_train, y_train, X_test, y_test, name="model"):
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)

    acc = accuracy_score(y_test, pred)
    bacc = balanced_accuracy_score(y_test, pred)
    cm = confusion_matrix(y_test, pred)

    try:
        proba = clf.predict_proba(X_test)[:,1]
        auc = roc_auc_score(y_test, proba)
    except Exception:
        auc = np.nan

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f} | Balanced Acc: {bacc:.4f} | ROC-AUC: {auc:.4f}")
    print("Confusion matrix [ [TN FP] [FN TP] ]:")
    print(cm)
    print("\nClassification report:")
    print(classification_report(y_test, pred, digits=4))
    return {"acc": acc, "bacc": bacc, "auc": auc, "cm": cm}

def run_random_split(df, test_size=0.25, use_pca=False, n_components=0.95, C=1.0, gamma="scale", seed=42):
    feat_cols = get_feature_cols(df)
    X = df[feat_cols].values
    y = df["label"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    clf = make_svm_pipeline(use_pca=use_pca, n_components=n_components, C=C, gamma=gamma)
    return eval_binary(clf, X_train, y_train, X_test, y_test,
                       name=f"SVM{' + PCA' if use_pca else ''} (random split)")

def run_leave_one_model_out(df, use_pca=False, n_components=0.95, C=1.0, gamma="scale", min_per_class=50):
    feat_cols = get_feature_cols(df)
    results = []

    for m in sorted(df["model"].unique()):
        test_df = df[df["model"] == m].copy()
        train_df = df[df["model"] != m].copy()

        n0 = (test_df["label"] == 0).sum()
        n1 = (test_df["label"] == 1).sum()
        if min(n0, n1) < min_per_class:
            print(f"Skipping model={m} (too few samples: real={n0}, fake={n1})")
            continue

        X_train = train_df[feat_cols].values
        y_train = train_df["label"].astype(int).values
        X_test  = test_df[feat_cols].values
        y_test  = test_df["label"].astype(int).values

        clf = make_svm_pipeline(use_pca=use_pca, n_components=n_components, C=C, gamma=gamma)
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)

        acc  = accuracy_score(y_test, pred)
        bacc = balanced_accuracy_score(y_test, pred)

        try:
            proba = clf.predict_proba(X_test)[:,1]
            auc = roc_auc_score(y_test, proba)
        except Exception:
            auc = np.nan

        results.append({
            "heldout_model": m,
            "n_test": len(test_df),
            "real_test": int(n0),
            "fake_test": int(n1),
            "acc": acc,
            "bacc": bacc,
            "auc": auc
        })

    res_df = pd.DataFrame(results).sort_values("bacc", ascending=False)
    print(f"\n=== Leave-one-model-out results: SVM{' + PCA' if use_pca else ''} ===")
    display(res_df)
    print("\nSummary (mean):")
    print(res_df[["acc","bacc","auc"]].mean(numeric_only=True))
    return res_df


# In[30]:


# Dataset 1
DATA_ROOT1 = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/Self-Synthesis (GAN Based)/Self-Synthesis (GAN Based)")
df_paths1 = collect_image_paths(DATA_ROOT1, max_per_class=200)
print(df_paths1.head(), df_paths1["model"].nunique(), len(df_paths1))

df_feats1 = compute_features(df_paths1)
print(df_feats1.shape)
df_feats1.head()


# In[42]:


# Dataset 2
DATA_ROOT2 = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/UniversalFakeDetect (DM Based)/UniversalFakeDetect (DM Based)")
df_paths2 = collect_image_paths(DATA_ROOT2, max_per_class=200)
print(df_paths2.head(), df_paths2["model"].nunique(), len(df_paths2))

df_feats2 = compute_features(df_paths2)
print(df_feats2.shape)
df_feats2.head()


# ## SVM Results

# ### Dataset 1: Random split + PCA vs no PCA

# In[9]:


# Dataset 1
run_random_split(df_feats1, use_pca=False)
run_random_split(df_feats1, use_pca=True, n_components=0.95)


# ### Dataset 1: Leave-one-model-out (universal test)

# In[10]:


res1 = run_leave_one_model_out(df_feats1, use_pca=False, min_per_class=50)
res1_pca = run_leave_one_model_out(df_feats1, use_pca=True, n_components=0.95, min_per_class=50)


# ### Dataset 2: Random split + Leave-one-model-out

# In[11]:


# Dataset 2 random split (no PCA + PCA)
run_random_split(df_feats2, use_pca=False)
run_random_split(df_feats2, use_pca=True, n_components=0.95)

# Dataset 2 leave-one-model-out (no PCA + PCA)
res2 = run_leave_one_model_out(df_feats2, use_pca=False, min_per_class=50)
res2_pca = run_leave_one_model_out(df_feats2, use_pca=True, n_components=0.95, min_per_class=50)


# In[12]:


pipe = make_svm_pipeline(use_pca=True, n_components=0.95)
pipe.fit(df_feats2[get_feature_cols(df_feats2)], df_feats2["label"].astype(int))
print("PCA components:", pipe.named_steps["pca"].n_components_)


# ## CNN Pipeline

# In[43]:


import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T

class ImageDFDataset(Dataset):
    def __init__(self, df, img_size=224, train=True):
        self.df = df.reset_index(drop=True)
        if train:
            self.tf = T.Compose([
                T.Resize((img_size, img_size)),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
            ])
        else:
            self.tf = T.Compose([
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
            ])

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        p = self.df.loc[i, "path"]
        y = int(self.df.loc[i, "label"])
        img = Image.open(p).convert("RGB")
        x = self.tf(img)
        return x, y


# ### Dataset + DataLoader

# In[44]:


import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T

class ImageDFDataset(Dataset):
    def __init__(self, df, img_size=224, train=True):
        self.df = df.reset_index(drop=True)
        if train:
            self.tf = T.Compose([
                T.Resize((img_size, img_size)),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
            ])
        else:
            self.tf = T.Compose([
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
            ])

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        p = self.df.loc[i, "path"]
        y = int(self.df.loc[i, "label"])
        img = Image.open(p).convert("RGB")
        x = self.tf(img)
        return x, y


# ### ResNet18 binary classifier

# In[45]:


import torchvision.models as models
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"

def make_resnet18_binary():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 2)  # 2 classes: real/fake
    return model


# ### Training + evaluation loop

# In[32]:


from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

def train_one_epoch(model, loader, opt, loss_fn):
    model.train()
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return float(np.mean(losses))

@torch.no_grad()
def eval_model(model, loader):
    model.eval()
    ys, preds, probs = [], [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        p = torch.softmax(logits, dim=1)[:,1].cpu().numpy()
        pred = logits.argmax(dim=1).cpu().numpy()
        ys.extend(y.numpy().tolist())
        preds.extend(pred.tolist())
        probs.extend(p.tolist())
    acc = accuracy_score(ys, preds)
    bacc = balanced_accuracy_score(ys, preds)
    auc = roc_auc_score(ys, probs) if len(set(ys)) == 2 else np.nan
    return acc, bacc, auc

def run_cnn_random_split(df_paths, test_size=0.25, img_size=224, batch_size=32, epochs=3, lr=1e-4, seed=42):
    train_df, test_df = train_test_split(df_paths, test_size=test_size, random_state=seed, stratify=df_paths["label"])
    train_ds = ImageDFDataset(train_df, img_size=img_size, train=True)
    test_ds  = ImageDFDataset(test_df,  img_size=img_size, train=False)
    train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_ld  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    model = make_resnet18_binary().to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(1, epochs+1):
        loss = train_one_epoch(model, train_ld, opt, loss_fn)
        acc, bacc, auc = eval_model(model, test_ld)
        print(f"Epoch {ep}/{epochs} | loss={loss:.4f} | acc={acc:.4f} | bacc={bacc:.4f} | auc={auc:.4f}")

    return model


# ### Leave-one-model-out CNN

# This is the CNN equivalent of SVM leave-one-model-out:

# In[34]:


def run_cnn_leave_one_model_out(df_paths, img_size=224, batch_size=32, epochs=2, lr=1e-4, min_per_class=50):
    results = []
    for m in sorted(df_paths["model"].unique()):
        test_df = df_paths[df_paths["model"] == m].copy()
        train_df = df_paths[df_paths["model"] != m].copy()

        n0 = (test_df["label"] == 0).sum()
        n1 = (test_df["label"] == 1).sum()
        if min(n0, n1) < min_per_class:
            print(f"Skipping {m} (real={n0}, fake={n1})")
            continue

        train_ds = ImageDFDataset(train_df, img_size=img_size, train=True)
        test_ds  = ImageDFDataset(test_df,  img_size=img_size, train=False)
        train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        test_ld  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

        model = make_resnet18_binary().to(device)
        opt = optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()

        for ep in range(epochs):
            train_one_epoch(model, train_ld, opt, loss_fn)

        acc, bacc, auc = eval_model(model, test_ld)
        print(f"Held-out {m}: acc={acc:.3f}, bacc={bacc:.3f}, auc={auc:.3f}")
        results.append({"heldout_model": m, "acc": acc, "bacc": bacc, "auc": auc, "n_test": len(test_df)})

    return pd.DataFrame(results).sort_values("bacc", ascending=False)


# ### Dataset 1 + Dataset 2

# In[18]:


# Random split CNN
_ = run_cnn_random_split(df_paths1, epochs=3)
_ = run_cnn_random_split(df_paths2, epochs=3)

# Leave-one-model-out CNN
cnn_res1 = run_cnn_leave_one_model_out(df_paths1, epochs=2)
cnn_res2 = run_cnn_leave_one_model_out(df_paths2, epochs=2)
display(cnn_res1)
display(cnn_res2)


# # ResNet50 Deliverable

# ## Imports + Reducibility

# In[57]:


import os, random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from torchvision import models, transforms
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

import matplotlib.pyplot as plt

def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_all(42)

device = "cuda" if torch.cuda.is_available() else "cpu"
device


# ## Dataset + DataLoaders

# In[58]:


import torch

def collate_keep_meta(batch):
    """
    batch is a list of items returned by Dataset.__getitem__.
    We stack tensors + labels, and keep meta as a plain Python list.
    """
    xs, ys, metas = zip(*batch)
    xs = torch.stack(xs, dim=0)
    ys = torch.tensor(ys, dtype=torch.long)
    metas = list(metas)
    return xs, ys, metas


# In[36]:


class ImageDFDataset(Dataset):
    def __init__(self, df, img_size=224, augment=False):
        self.df = df.reset_index(drop=True)

        # ResNet expects ImageNet-style normalization
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]

        if augment:
            self.tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path  = row["path"]
        label = int(row["label"])
        model = row["model"]
    
        path_str = str(path)
    
        img = Image.open(path_str).convert("RGB")
        x = self.tf(img)
        y = torch.tensor(label, dtype=torch.long)
    
        meta = {"model": model}   
        # meta = {"model": model, "path": path_str}
        return x, y, meta

def make_loaders(train_df, test_df, img_size=224, batch_size=32):
    train_ds = ImageDFDataset(train_df, img_size=img_size, augment=True)
    test_ds  = ImageDFDataset(test_df,  img_size=img_size, augment=False)

    train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, collate_fn=collate_keep_meta)
    test_ld  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_keep_meta)
    return train_ld, test_ld


# ## Build ResNet18 / ResNet50 + training/evaluation loops

# In[37]:


def build_resnet(backbone="resnet18", pretrained=True):
    if backbone == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        feat_dim = 512
    elif backbone == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        feat_dim = 2048
    else:
        raise ValueError("backbone must be resnet18 or resnet50")

    m.fc = nn.Linear(feat_dim, 2)
    return m, feat_dim

def train_one_epoch(model, loader, opt, loss_fn):
    model.train()
    losses = []
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else np.nan

@torch.no_grad()
def eval_model(model, loader):
    model.eval()
    ys, preds, probs = [], [], []
    for x, y, _ in loader:
        x = x.to(device)
        logits = model(x)
        p = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        pred = torch.argmax(logits, dim=1).detach().cpu().numpy()

        ys.append(y.numpy())
        preds.append(pred)
        probs.append(p)

    y_true = np.concatenate(ys)
    y_pred = np.concatenate(preds)
    y_prob = np.concatenate(probs)

    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except:
        auc = np.nan
    return acc, bacc, auc


# ## Random 75/25 split experiment (ResNet18/50)

# In[38]:


def run_cnn_random_split(df_paths, backbone="resnet18", img_size=224, batch_size=32,
                         test_size=0.25, epochs=3, lr=1e-4, seed=42):
    seed_all(seed)

    # stratify by label only for random split
    train_df, test_df = train_test_split(
        df_paths, test_size=test_size, random_state=seed, stratify=df_paths["label"]
    )

    train_ld, test_ld = make_loaders(train_df, test_df, img_size=img_size, batch_size=batch_size)

    model, _ = build_resnet(backbone=backbone, pretrained=True)
    model = model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    print(f"\n=== {backbone} | Random split {int((1-test_size)*100)}/{int(test_size*100)} ===")
    for ep in range(1, epochs+1):
        loss = train_one_epoch(model, train_ld, opt, loss_fn)
        acc, bacc, auc = eval_model(model, test_ld)
        print(f"Epoch {ep}/{epochs} | loss={loss:.4f} | acc={acc:.4f} | bacc={bacc:.4f} | auc={auc:.4f}")

    return model, {"acc": acc, "bacc": bacc, "auc": auc, "train_n": len(train_df), "test_n": len(test_df)}


# ## LOMO experiment (leave one generator/model out)

# In[39]:


def run_cnn_leave_one_model_out(df_paths, backbone="resnet18", img_size=224, batch_size=32,
                                epochs=2, lr=1e-4, seed=42, min_per_class=50):
    seed_all(seed)
    results = []

    print(f"\n=== {backbone} | LOMO (held-out generator) ===")

    for m in sorted(df_paths["model"].unique()):
        test_df = df_paths[df_paths["model"] == m].copy()
        train_df = df_paths[df_paths["model"] != m].copy()

        n0 = (test_df["label"] == 0).sum()
        n1 = (test_df["label"] == 1).sum()
        if min(n0, n1) < min_per_class:
            print(f"Skipping {m}: too few test samples (real={n0}, fake={n1})")
            continue

        train_ld, test_ld = make_loaders(train_df, test_df, img_size=img_size, batch_size=batch_size)

        model, _ = build_resnet(backbone=backbone, pretrained=True)
        model = model.to(device)

        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()

        for _ in range(epochs):
            _ = train_one_epoch(model, train_ld, opt, loss_fn)

        acc, bacc, auc = eval_model(model, test_ld)
        print(f"Held-out {m}: acc={acc:.3f}, bacc={bacc:.3f}, auc={auc:.3f}")

        results.append({"heldout_model": m, "acc": acc, "bacc": bacc, "auc": auc, "n_test": len(test_df)})

    res = pd.DataFrame(results).sort_values("bacc", ascending=False)
    print("\nLOMO summary (mean/std):")
    print(res[["acc","bacc","auc"]].agg(["mean","std"]))
    return res


# ## Embeddings (before vs. after fine-tune) + t-SNE

# ### Extract embeddings

# In[40]:


from torchvision import transforms

def make_transforms(img_size=224):
    """
    Standard ImageNet normalization transforms for ResNet backbones.
    Returns a torchvision transform that converts PIL -> Tensor -> normalized.
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


# In[41]:


@torch.no_grad()
def extract_embeddings(model, df_paths, img_size=224, batch_size=64):
    ds = ImageDFDataset(df_paths, img_size=img_size, augment=False)
    ld = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0,
                    collate_fn=collate_keep_meta)

    model.eval()
    embs, ys, models_list = [], [], []

    for x, y, meta in ld:
        x = x.to(device)
        z = model(x)
        embs.append(z.cpu().numpy())
        ys.append(y.numpy())
        models_list.extend([m["model"] for m in meta])  # meta is list[dict]

    E = np.vstack(embs)
    Y = np.concatenate(ys)
    M = np.array(models_list)
    return E, Y, M


# ### t-SNE helper + plotting

# In[42]:


def tsne_2d(E, seed=42, perplexity=30):
    X = StandardScaler().fit_transform(E)
    Z = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed
    ).fit_transform(X)
    return Z

def plot_tsne(Z, Y, title):
    plt.figure(figsize=(7,6))
    plt.scatter(Z[Y==0,0], Z[Y==0,1], s=10, alpha=0.7, label="real")
    plt.scatter(Z[Y==1,0], Z[Y==1,1], s=10, alpha=0.7, label="fake")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ### Aggregated + per-model t-SNE (before and after)

# In[43]:


def run_tsne_before_after(df_paths, backbone="resnet18",
                          finetuned_model=None,  # pass trained model
                          img_size=224, sample_per_model=200, seed=42, perplexity=30):
    seed_all(seed)

    df = df_paths.copy()
    df = (df.groupby(["model","label"], group_keys=False)
            .apply(lambda x: x.sample(n=min(len(x), sample_per_model), random_state=seed))
         ).reset_index(drop=True)

    # BEFORE: pretrained
    pre_model, _ = build_resnet(backbone=backbone, pretrained=True)
    pre_model = pre_model.to(device).eval()

    E0, Y0, M0 = extract_embeddings(pre_model, df, img_size=img_size)
    Z0 = tsne_2d(E0, seed=seed, perplexity=perplexity)
    plot_tsne(Z0, Y0, title=f"{backbone} BEFORE fine-tune (aggregated)")

    # AFTER: fine-tuned
    if finetuned_model is None:
        print("No finetuned_model provided; skipping AFTER plots.")
        return

    finetuned_model = finetuned_model.to(device).eval()
    E1, Y1, M1 = extract_embeddings(finetuned_model, df, img_size=img_size)
    Z1 = tsne_2d(E1, seed=seed, perplexity=perplexity)
    plot_tsne(Z1, Y1, title=f"{backbone} AFTER fine-tune (aggregated)")

    # Per-model plots
    for gen in sorted(df["model"].unique()):
        idx0 = (M0 == gen)
        if idx0.sum() >= 20:
            plot_tsne(Z0[idx0], Y0[idx0], title=f"{backbone} BEFORE | {gen}")

        idx1 = (M1 == gen)
        if idx1.sum() >= 20:
            plot_tsne(Z1[idx1], Y1[idx1], title=f"{backbone} AFTER | {gen}")


# ## Run everything for Dataset 1 + Dataset 2 (ResNet18 + ResNet50)

# In[41]:


# ---- Dataset 1 ----
# ResNet18
m18_d1, rand18_d1 = run_cnn_random_split(df_paths1, backbone="resnet18", epochs=3, test_size=0.25)
lomo18_d1 = run_cnn_leave_one_model_out(df_paths1, backbone="resnet18", epochs=2)

# ResNet50
m50_d1, rand50_d1 = run_cnn_random_split(df_paths1, backbone="resnet50", epochs=3, test_size=0.25)
lomo50_d1 = run_cnn_leave_one_model_out(df_paths1, backbone="resnet50", epochs=2)

# t-SNE before vs after (aggregated + per-model)
run_tsne_before_after(df_paths1, backbone="resnet18", finetuned_model=m18_d1, sample_per_model=150, perplexity=30)
run_tsne_before_after(df_paths1, backbone="resnet50", finetuned_model=m50_d1, sample_per_model=150, perplexity=30)


# ---- Dataset 2 ----
# ResNet18
m18_d2, rand18_d2 = run_cnn_random_split(df_paths2, backbone="resnet18", epochs=3, test_size=0.25)
lomo18_d2 = run_cnn_leave_one_model_out(df_paths2, backbone="resnet18", epochs=2)

# ResNet50
m50_d2, rand50_d2 = run_cnn_random_split(df_paths2, backbone="resnet50", epochs=3, test_size=0.25)
lomo50_d2 = run_cnn_leave_one_model_out(df_paths2, backbone="resnet50", epochs=2)

# t-SNE before vs after
run_tsne_before_after(df_paths2, backbone="resnet18", finetuned_model=m18_d2, sample_per_model=150, perplexity=30)
run_tsne_before_after(df_paths2, backbone="resnet50", finetuned_model=m50_d2, sample_per_model=150, perplexity=30)


# In[51]:


# Finishing Dataset 1
# t-SNE before vs after (aggregated + per-model)
run_tsne_before_after(df_paths1, backbone="resnet18", finetuned_model=m18_d1, sample_per_model=150, perplexity=30)
run_tsne_before_after(df_paths1, backbone="resnet50", finetuned_model=m50_d1, sample_per_model=150, perplexity=30)


# In[52]:


# ---- Dataset 2 ----
# ResNet18
m18_d2, rand18_d2 = run_cnn_random_split(df_paths2, backbone="resnet18", epochs=3, test_size=0.25)
lomo18_d2 = run_cnn_leave_one_model_out(df_paths2, backbone="resnet18", epochs=2)

# ResNet50
m50_d2, rand50_d2 = run_cnn_random_split(df_paths2, backbone="resnet50", epochs=3, test_size=0.25)
lomo50_d2 = run_cnn_leave_one_model_out(df_paths2, backbone="resnet50", epochs=2)

# t-SNE before vs after
run_tsne_before_after(df_paths2, backbone="resnet18", finetuned_model=m18_d2, sample_per_model=150, perplexity=30)
run_tsne_before_after(df_paths2, backbone="resnet50", finetuned_model=m50_d2, sample_per_model=150, perplexity=30)


# In[53]:


print("test")


# # Deliverable 

# In[58]:


import numpy as np
import umap
import matplotlib.pyplot as plt

def umap_2d(E, seed=42, n_neighbors=15, min_dist=0.1, metric="euclidean"):
    reducer = umap.UMAP(
        n_components=2,
        random_state=seed,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric
    )
    return reducer.fit_transform(E)

def plot_2d(Z, y, title="", alpha=0.65):
    y = np.asarray(y).astype(int)
    plt.figure(figsize=(7,6))
    plt.scatter(Z[y==0,0], Z[y==0,1], s=12, alpha=alpha, label="Real")
    plt.scatter(Z[y==1,0], Z[y==1,1], s=12, alpha=alpha, label="Fake")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


# In[59]:


import pandas as pd

def sample_balanced(df_paths, n_per_label_per_model=150, seed=42):
    df = df_paths.copy()
    return (df.groupby(["model","label"], group_keys=False)
              .apply(lambda g: g.sample(n=min(len(g), n_per_label_per_model), random_state=seed))
              .reset_index(drop=True))


# In[25]:


def run_umap_before_after(df_paths, backbone, finetuned_model,
                          n_per_label_per_model=150, img_size=224,
                          seed=42, n_neighbors=15, min_dist=0.1):
    # 1) sample from FULL df_paths (same as before)
    df_s = sample_balanced(df_paths, n_per_label_per_model=n_per_label_per_model, seed=seed)

    # 2) BEFORE: pretrained model embeddings
    pre_model, _ = build_resnet(backbone=backbone, pretrained=True)
    pre_model = pre_model.to(device).eval()

    E0, Y0, _ = extract_embeddings(pre_model, df_s, img_size=img_size)
    Z0 = umap_2d(E0, seed=seed, n_neighbors=n_neighbors, min_dist=min_dist)
    plot_2d(Z0, Y0, title=f"{backbone} BEFORE fine-tune (UMAP aggregated)")

    # 3) AFTER: finetuned model embeddings (your trained model)
    ft_model = finetuned_model.to(device).eval()
    E1, Y1, _ = extract_embeddings(ft_model, df_s, img_size=img_size)
    Z1 = umap_2d(E1, seed=seed, n_neighbors=n_neighbors, min_dist=min_dist)
    plot_2d(Z1, Y1, title=f"{backbone} AFTER fine-tune (UMAP aggregated)")


# In[64]:


# ---- Dataset 1 ----
# ResNet18
m18_d1, rand18_d1 = run_cnn_random_split(df_paths1, backbone="resnet18", epochs=3, test_size=0.25)

# ResNet50
m50_d1, rand50_d1 = run_cnn_random_split(df_paths1, backbone="resnet50", epochs=3, test_size=0.25)

# ---- Dataset 2 ----
# ResNet18
m18_d2, rand18_d2 = run_cnn_random_split(df_paths2, backbone="resnet18", epochs=3, test_size=0.25)

# ResNet50
m50_d2, rand50_d2 = run_cnn_random_split(df_paths2, backbone="resnet50", epochs=3, test_size=0.25)


# In[65]:


# Dataset 1
run_umap_before_after(df_paths1, backbone="resnet18", finetuned_model=m18_d1)
run_umap_before_after(df_paths1, backbone="resnet50", finetuned_model=m50_d1)

# Dataset 2
run_umap_before_after(df_paths2, backbone="resnet18", finetuned_model=m18_d2)
run_umap_before_after(df_paths2, backbone="resnet50", finetuned_model=m50_d2)


# # Next Deliverable 3/25

# In[49]:


import os
from pathlib import Path
import numpy as np
import pandas as pd

import torch
from torch.utils.data import DataLoader


# In[50]:


from pathlib import Path
DATA_ROOT_NB = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/WildNanoBanana")


# In[51]:


WILD_ROOT = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/WildNanoBanana")
REAL_DIR = WILD_ROOT / "0_real"
FAKE_DIR = WILD_ROOT / "1_fake"


# ## Build df_paths_nb

# In[52]:


def list_images(folder: Path, exts=(".jpg", ".jpeg", ".png", ".webp")):
    files = []
    for ext in exts:
        files += list(folder.rglob(f"*{ext}"))
        files += list(folder.rglob(f"*{ext.upper()}"))
    return sorted(set(files))

real_imgs = list_images(REAL_DIR)
fake_imgs = list_images(FAKE_DIR)

print("Real images:", len(real_imgs))
print("Fake images:", len(fake_imgs))

df_paths_nb = pd.DataFrame({
    "path": [str(p) for p in real_imgs] + [str(p) for p in fake_imgs],
    "label": [0]*len(real_imgs) + [1]*len(fake_imgs),
    "model": [WILD_MODEL_NAME]*(len(real_imgs) + len(fake_imgs))
})

df_paths_nb.head(), df_paths_nb["label"].value_counts()


# In[24]:


def balance_df(df, seed=42):
    rng = np.random.default_rng(seed)
    n = min((df["label"]==0).sum(), (df["label"]==1).sum())
    out = pd.concat([
        df[df["label"]==0].sample(n=n, random_state=seed),
        df[df["label"]==1].sample(n=n, random_state=seed),
    ]).sample(frac=1, random_state=seed).reset_index(drop=True)
    return out

df_paths_nb = balance_df(df_paths_nb, seed=42)
print("Balanced counts:\n", df_paths_nb["label"].value_counts())
print("Total:", len(df_paths_nb))


# ## Quick evaluation helper (accuracy/balanced acc/AUC) for OUT-OF-LAB

# In[21]:


from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

@torch.no_grad()
def eval_finetuned_classifier(model, df_paths, img_size=224, batch_size=64):
    """
    Uses your ImageDFDataset + collate_keep_meta pipeline.
    Assumes model returns logits of shape [B,2] for (real,fake).
    """
    model.eval()

    # uses your existing dataset + collate fn
    ds = ImageDFDataset(df_paths, img_size=img_size, augment=False)
    ld = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    ys = []
    probs = []
    preds = []

    for x, y, meta in ld:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)                 # [B,2]
        p = torch.softmax(logits, dim=1)[:, 1]  # P(fake)
        pred = torch.argmax(logits, dim=1)

        ys.append(y.cpu().numpy())
        probs.append(p.cpu().numpy())
        preds.append(pred.cpu().numpy())

    y_true = np.concatenate(ys)
    y_prob = np.concatenate(probs)
    y_pred = np.concatenate(preds)

    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = np.nan

    return {"acc": acc, "bacc": bacc, "auc": auc, "n": len(y_true)}


# ## Run OUT-OF-LAB evaluation on Nano Banana (trained on D1 vs. D2)

# In[22]:


results = []

# Trained on Dataset 1 (GAN-based)
r = eval_finetuned_classifier(m18_d1.to(device), df_paths_nb, img_size=224)
results.append({"trained_on": "Dataset1", "backbone": "resnet18", **r})

r = eval_finetuned_classifier(m50_d1.to(device), df_paths_nb, img_size=224)
results.append({"trained_on": "Dataset1", "backbone": "resnet50", **r})

# Trained on Dataset 2 (diffusion-based)
r = eval_finetuned_classifier(m18_d2.to(device), df_paths_nb, img_size=224)
results.append({"trained_on": "Dataset2", "backbone": "resnet18", **r})

r = eval_finetuned_classifier(m50_d2.to(device), df_paths_nb, img_size=224)
results.append({"trained_on": "Dataset2", "backbone": "resnet50", **r})

res_df = pd.DataFrame(results).sort_values(["trained_on","backbone"])
res_df


# In[12]:


# if want clean deliverable table
res_df_pivot = res_df.pivot(index="trained_on", columns="backbone", values=["acc","bacc","auc"])
res_df_pivot


# ## Run UMAP aggregated plots (before vs after) on Nano Banana

# In[26]:


# using models trained on dataset 1
print("\nUMAP on Nano Banana using Dataset 1 fine-tuned models")
run_umap_before_after(df_paths_nb, backbone="resnet18", finetuned_model=m18_d1, n_per_label_per_model=200, seed=42)
run_umap_before_after(df_paths_nb, backbone="resnet50", finetuned_model=m50_d1, n_per_label_per_model=200, seed=42)


# In[27]:


# using models trained on dataset 2
print("\nUMAP on Nano Banana using Dataset 2 fine-tuned models")
run_umap_before_after(df_paths_nb, backbone="resnet18", finetuned_model=m18_d2, n_per_label_per_model=200, seed=42)
run_umap_before_after(df_paths_nb, backbone="resnet50", finetuned_model=m50_d2, n_per_label_per_model=200, seed=42)


# In[ ]:


import os
from pathlib import Path
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_DIR = Path("./checkpoints")     # <-- change if needed
CKPT_DIR.mkdir(exist_ok=True)

# -------------------------
# 1) Helpers: save/load
# -------------------------
def ckpt_path(tag: str):
    return CKPT_DIR / f"{tag}.pth"

def save_model(model, tag: str):
    p = ckpt_path(tag)
    torch.save({"state_dict": model.state_dict()}, p)
    print("Saved:", p)

def load_model_weights(model, tag: str, strict=True):
    p = ckpt_path(tag)
    if not p.exists():
        print(f"[load] missing: {p}")
        return False
    ckpt = torch.load(p, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"], strict=strict)
    print("Loaded:", p)
    return True

# -------------------------
# 2) Build base model (existing function)
#    MUST exist in your notebook already:
#      build_resnet(backbone="resnet18"/"resnet50", pretrained=True) -> (model, feat_dim)
#      run_cnn_random_split(df_paths, backbone=..., epochs=..., test_size=...) -> (trained_model, metrics_dict)
#      eval_finetuned_classifier(model, df_paths, img_size=224) -> dict(acc=..., bacc=..., auc=...)
#      run_umap_before_after(df_paths, backbone=..., finetuned_model=..., n_per_label_per_model=..., ...)
# -------------------------

# -------------------------
# 3) Ensure have the four models needed for deliverable
#    Tags: m18_d1, m50_d1, m18_d2, m50_d2
# -------------------------
def get_or_train(tag, df_paths, backbone, epochs=3, test_size=0.25):
    # build same architecture
    model, _ = build_resnet(backbone=backbone, pretrained=True)
    model = model.to(device)

    # try load
    if load_model_weights(model, tag):
        model.eval()
        return model

    # otherwise train + save
    print(f"[train] {tag} not found, training now...")
    model_trained, _ = run_cnn_random_split(df_paths, backbone=backbone, epochs=epochs, test_size=test_size)
    save_model(model_trained, tag)
    model_trained.eval()
    return model_trained

# --- Dataset 1 (GAN-based) ---
m18_d1 = get_or_train("m18_d1", df_paths1, backbone="resnet18", epochs=3, test_size=0.25)
m50_d1 = get_or_train("m50_d1", df_paths1, backbone="resnet50", epochs=3, test_size=0.25)

# --- Dataset 2 (diffusion-based) ---
m18_d2 = get_or_train("m18_d2", df_paths2, backbone="resnet18", epochs=3, test_size=0.25)
m50_d2 = get_or_train("m50_d2", df_paths2, backbone="resnet50", epochs=3, test_size=0.25)

print("Models ready:", [k for k in ["m18_d1","m50_d1","m18_d2","m50_d2"]])

# -------------------------
# 4) Out-of-lab evaluation on Nano Banana
# -------------------------
import pandas as pd

results = []
xs
for trained_on, models in [
    ("Dataset1", [("resnet18", m18_d1), ("resnet50", m50_d1)]),
    ("Dataset2", [("resnet18", m18_d2), ("resnet50", m50_d2)]),
]:
    for backbone, model in models:
        r = eval_finetuned_classifier(model.to(device), df_paths_nb, img_size=224)
        results.append({"trained_on": trained_on, "backbone": backbone, **r})

res_df = pd.DataFrame(results).sort_values(["trained_on","backbone"])
display(res_df)

# clean pivot table for deliverable
res_df_pivot = res_df.pivot(index="trained_on", columns="backbone", values=["acc","bacc","auc"])
display(res_df_pivot)

# -------------------------
# 5) UMAP aggregated plots on Nano Banana (BEFORE vs AFTER)
# -------------------------
print("\nUMAP on Nano Banana using Dataset 1 fine-tuned models")
run_umap_before_after(df_paths_nb, backbone="resnet18", finetuned_model=m18_d1, n_per_label_per_model=200, seed=42)
run_umap_before_after(df_paths_nb, backbone="resnet50", finetuned_model=m50_d1, n_per_label_per_model=200, seed=42)

print("\nUMAP on Nano Banana using Dataset 2 fine-tuned models")
run_umap_before_after(df_paths_nb, backbone="resnet18", finetuned_model=m18_d2, n_per_label_per_model=200, seed=42)
run_umap_before_after(df_paths_nb, backbone="resnet50", finetuned_model=m50_d2, n_per_label_per_model=200, seed=42)


# In[ ]:


import os, glob
print("checkpoints:", glob.glob("checkpoints/*"))
print("pngs:", glob.glob("*.png")[:10])
print("csvs:", glob.glob("*.csv")[:10])


# # Before Easter Break Deliverable

# ## Imports

# In[15]:


import os, random
from pathlib import Path
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights

from PIL import Image
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

import umap


# ## Build dataframe (Nanobanana fake + pooled real)

# In[78]:


WILD_ROOT = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/WildNanoBanana")
NANO_DIR = WILD_ROOT / "1_fake"     # folder of fake images
REAL_DIRS = REAL_DIR = WILD_ROOT / "0_real"


# In[79]:


def list_images(folder: Path):
   exts = {".jpg",".jpeg",".png",".webp"}
   return [p for p in folder.rglob("*") if p.suffix.lower() in exts]

rows = []

# NanoBanana fakes
for p in list_images(NANO_DIR):
   rows.append({"path": str(p), "label": 1, "model": "nanobanana"})

if isinstance(REAL_DIRS, (Path, str)):
   REAL_DIRS = [Path(REAL_DIRS)]

# Real pool (keep source name as model for future LOMO)
for rd in REAL_DIRS:
   source = rd.parent.name  # or rd.name; pick something stable
   for p in list_images(rd):
       rows.append({"path": str(p), "label": 0, "model": f"real_{source}"})

df = pd.DataFrame(rows)
df.head(), df["label"].value_counts(), df["model"].value_counts().head()


# In[80]:


def balance_df(df, seed=42):
    rng = np.random.default_rng(seed)
    n = min((df["label"]==0).sum(), (df["label"]==1).sum())
    out = pd.concat([
        df[df["label"]==0].sample(n=n, random_state=seed),
        df[df["label"]==1].sample(n=n, random_state=seed),
    ]).sample(frac=1, random_state=seed).reset_index(drop=True)
    return out

df = balance_df(df, seed=42)
print("Balanced counts:\n", df["label"].value_counts())
print("Total:", len(df))


# ## 80/20 split (stratified)

# In[81]:


train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["label"]
)
len(train_df), len(test_df), train_df["label"].mean(), test_df["label"].mean()


# ## Dataset + transforms

# Add optional “robustness” transform later (jpeg/resize) if you want.

# In[82]:


IMNET_MEAN = [0.485, 0.456, 0.406]
IMNET_STD  = [0.229, 0.224, 0.225]

def make_tf(img_size=224, augment=False):
    t = [transforms.Resize((img_size, img_size))]
    if augment:
        t += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
        ]
    t += [transforms.ToTensor(), transforms.Normalize(IMNET_MEAN, IMNET_STD)]
    return transforms.Compose(t)

class ImgDF(Dataset):
    def __init__(self, df, tf):
        self.df = df.reset_index(drop=True)
        self.tf = tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = Image.open(r["path"]).convert("RGB")
        x = self.tf(x)
        y = int(r["label"])
        m = r["model"]
        return x, y, m

def make_loader(df, tf, bs=64, shuffle=False):
    ds = ImgDF(df, tf)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=0)


# ## Build ResNet50 embedding model (before fine-tune)

# Using the penultimate layer (2048-D) as the embedding

# In[83]:


def build_resnet50_embedder(pretrained=True):
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = resnet50(weights=weights)
    # Replace classifier with identity so forward() returns embedding
    m.fc = nn.Identity()
    return m

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pre_model = build_resnet50_embedder(pretrained=True).to(device).eval()


# ## Extract embeddings function

# In[84]:


@torch.no_grad()
def extract_embeddings(model, df, img_size=224, bs=64):
    ld = make_loader(df, make_tf(img_size, augment=False), bs=bs, shuffle=False)
    E, Y, M = [], [], []
    model.eval()
    for x, y, m in ld:
        x = x.to(device)
        e = model(x).cpu().numpy()
        E.append(e)
        Y.extend(list(y))
        M.extend(list(m))
    E = np.vstack(E)
    Y = np.array(Y)
    M = np.array(M)
    return E, Y, M


# ## Fine-tune ResNet50 classifier head (train on 80%)

# For fine-tuning, easiest is to train a 2-class head on top of the embedding model.

# In[85]:


class ResNet50Binary(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = build_resnet50_embedder(pretrained=pretrained)
        self.head = nn.Linear(2048, 2)
    def forward(self, x):
        e = self.backbone(x)
        return self.head(e)

def train_finetune(train_df, test_df, img_size=224, epochs=3, lr=1e-4, bs=64):
    model = ResNet50Binary(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    train_ld = make_loader(train_df, make_tf(img_size, augment=True), bs=bs, shuffle=True)
    test_ld  = make_loader(test_df,  make_tf(img_size, augment=False), bs=bs, shuffle=False)

    for ep in range(1, epochs+1):
        model.train()
        losses=[]
        for x, y, _ in train_ld:
            x = x.to(device)
            y = torch.tensor(y, dtype=torch.long).to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            losses.append(loss.item())

        # quick eval
        model.eval()
        preds, ys = [], []
        with torch.no_grad():
            for x, y, _ in test_ld:
                x = x.to(device)
                logits = model(x)
                preds.extend(logits.argmax(1).cpu().numpy())
                ys.extend(list(y))
        acc = accuracy_score(ys, preds)
        bacc = balanced_accuracy_score(ys, preds)
        print(f"Epoch {ep}/{epochs} | loss={np.mean(losses):.4f} | acc={acc:.4f} | bacc={bacc:.4f}")

    # return the finetuned backbone embedder (after training)
    finetuned_embedder = model.backbone.to(device).eval()
    return finetuned_embedder


# In[86]:


# Running it
ft_model = train_finetune(train_df, test_df, epochs=3, lr=1e-4)


# ## UMAP plots: train before/after + test before/after (aggregated)

# Fit UMAP on train embeddings only, then transform test.

# In[52]:


def plot_umap(Z, Y, title):
    plt.figure(figsize=(6,5))
    plt.scatter(Z[Y==0,0], Z[Y==0,1], s=8, alpha=0.6, label="Real")
    plt.scatter(Z[Y==1,0], Z[Y==1,1], s=8, alpha=0.6, label="Fake")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

# BEFORE
Etr0, Ytr, _ = extract_embeddings(pre_model, train_df)
Ete0, Yte, _ = extract_embeddings(pre_model, test_df)

reducer0 = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
Ztr0 = reducer0.fit_transform(Etr0)
Zte0 = reducer0.transform(Ete0)

plot_umap(Ztr0, Ytr, "TRAIN — ResNet50 BEFORE fine-tune (UMAP)")
plot_umap(Zte0, Yte, "TEST — ResNet50 BEFORE fine-tune (UMAP)")

# AFTER
Etr1, _, _ = extract_embeddings(ft_model, train_df)
Ete1, _, _ = extract_embeddings(ft_model, test_df)

reducer1 = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
Ztr1 = reducer1.fit_transform(Etr1)
Zte1 = reducer1.transform(Ete1)

plot_umap(Ztr1, Ytr, "TRAIN — ResNet50 AFTER fine-tune (UMAP)")
plot_umap(Zte1, Yte, "TEST — ResNet50 AFTER fine-tune (UMAP)")


# ## KNN accuracy on embeddings (before vs after)

# In[ ]:


def knn_eval(Etr, Ytr, Ete, Yte, k=5, name=""):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(Etr, Ytr)
    pred = knn.predict(Ete)
    acc = accuracy_score(Yte, pred)
    bacc = balanced_accuracy_score(Yte, pred)
    cm = confusion_matrix(Yte, pred)
    print(f"\n{name} | KNN(k={k}) acc={acc:.4f}, bacc={bacc:.4f}")
    print(cm)
    return acc, bacc

_ = knn_eval(Etr0, Ytr, Ete0, Yte, k=5, name="BEFORE fine-tune")
_ = knn_eval(Etr1, Ytr, Ete1, Yte, k=5, name="AFTER fine-tune")


# ## LOMO UMAP + KNN (by “model”)

# This holds out each model domain, trains KNN on embeddings from all other models.

# In[53]:


def lomo_knn_umap(df_all, embed_model, k=5, seed=42,
                 n_neighbors=15, min_dist=0.1, metric="euclidean",
                 plot=True):
    """
    Leave-One-Model-Out (LOMO) evaluation using embeddings + KNN + UMAP.

    - For each held-out 'model' group:
        Train set = all other models
        Test set  = held-out model
    - Computes embeddings for train/test
    - Runs KNN on embeddings -> acc + balanced acc
    - Fits UMAP on train embeddings, transforms test embeddings
    - Plots test UMAP (optional)
    - Returns a results dataframe sorted by bacc (or acc fallback)

    Safe against:
      - held-out group with only one class
      - empty results (no valid held-out groups)
    """
    results = []

    # Basic sanity checks
    if "model" not in df_all.columns or "label" not in df_all.columns:
        raise ValueError("df_all must contain columns: 'model' and 'label'.")

    models = sorted(df_all["model"].dropna().unique())
    print(f"LOMO: {len(models)} held-out groups")

    for held in models:
        train = df_all[df_all["model"] != held]
        test  = df_all[df_all["model"] == held]

        # Need both classes in test to compute a meaningful KNN accuracy/bacc
        if test["label"].nunique() < 2:
            print(f"Skipping held_out={held} (test has only one class)")
            continue

        # (Optional) also ensure train has both classes
        if train["label"].nunique() < 2:
            print(f"Skipping held_out={held} (train has only one class)")
            continue

        # Embeddings
        Etr, Ytr, _ = extract_embeddings(embed_model, train)
        Ete, Yte, _ = extract_embeddings(embed_model, test)

        # KNN evaluation
        acc, bacc = knn_eval(Etr, Ytr, Ete, Yte, k=k, name=f"LOMO held-out={held}")

        # UMAP fit on train, transform test
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=metric,
            random_state=seed,
        )
        reducer.fit(Etr)
        Zte = reducer.transform(Ete)

        if plot:
            plot_umap(Zte, Yte, f"LOMO TEST UMAP — held-out={held}")

        results.append({
            "held_out": held,
            "acc": float(acc),
            "bacc": float(bacc),
            "n_test": int(len(test)),
            "n_test_real": int((test["label"] == 0).sum()),
            "n_test_fake": int((test["label"] == 1).sum()),
        })

    res = pd.DataFrame(results)

    # ✅ Prevent KeyError when results is empty
    if res.empty:
        print("No LOMO results were produced. This usually means every held-out group had only one class.")
        return res

    # ✅ Robust sorting (prefers bacc, falls back to acc)
    sort_col = "bacc" if "bacc" in res.columns else "acc"
    return res.sort_values(sort_col, ascending=False).reset_index(drop=True)


# In[ ]:


lomo_before = lomo_knn_umap(df, pre_model, k=5)
lomo_after  = lomo_knn_umap(df, ft_model, k=5)

lomo_before, lomo_after


# ## Checking if duplication/data leakage

# In[105]:


len(set(train_df["path"]).intersection(set(test_df["path"])))


# In[106]:


from pathlib import Path
import hashlib
import pandas as pd

def sha256_file(p: str, chunk=1024*1024):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def exact_duplicate_report(df):
    df = df.copy()
    df["sha256"] = df["path"].map(sha256_file)
    # duplicates across entire dataset
    dup = df[df.duplicated("sha256", keep=False)].sort_values("sha256")
    # duplicates that cross labels (most concerning)
    cross = (dup.groupby("sha256")["label"].nunique() > 1)
    cross = cross[cross].index
    dup_cross = dup[dup["sha256"].isin(cross)]
    return dup, dup_cross

dup_all, dup_cross = exact_duplicate_report(df)  # df must have columns: path,label,model
print("Total exact-duplicate files:", dup_all["sha256"].nunique())
print("Exact-duplicates crossing labels:", dup_cross["sha256"].nunique())
dup_cross.head()


# # Add JPEG recompression + resize to BOTH real and fake, then rerun TEST-UMAP + TEST-kNN

# In[54]:


import io
from PIL import Image
from torchvision import transforms

class JPEGRecompress:
    def __init__(self, quality=75):
        self.quality = quality
    def __call__(self, img: Image.Image):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

def make_tf(img_size=224, augment=False, jpeg_quality=75):
    # ImageNet normalization (ResNet expects this)
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    base = [
        transforms.Resize((img_size, img_size)),
        JPEGRecompress(quality=jpeg_quality),   # << key addition
    ]

    if augment:
        base += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
        ]

    base += [
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]
    return transforms.Compose(base)


# ## Run everything again

# In[55]:


@torch.no_grad()
def extract_embeddings(model, df, img_size=224, bs=64):
    ld = make_loader(df, make_tf(img_size, augment=False), bs=bs, shuffle=False)
    E, Y, M = [], [], []
    model.eval()
    for x, y, m in ld:
        x = x.to(device)
        e = model(x).cpu().numpy()
        E.append(e)
        Y.extend(list(y))
        M.extend(list(m))
    E = np.vstack(E)
    Y = np.array(Y)
    M = np.array(M)
    return E, Y, M

class ImgDF(Dataset):
    def __init__(self, df, tf):
        self.df = df.reset_index(drop=True)
        self.tf = tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = Image.open(r["path"]).convert("RGB")
        x = self.tf(x)
        y = int(r["label"])
        m = r["model"]
        return x, y, m


# In[ ]:


# BEFORE fine-tune embeddings (with recompression now)
Etr0, Ytr, _ = extract_embeddings(pre_model, train_df, img_size=224)
Ete0, Yte, _ = extract_embeddings(pre_model, test_df,  img_size=224)


# In[ ]:


# Fit UMAP on train, transform test, plot (run)
import umap

reducer0 = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
Ztr0 = reducer0.fit_transform(Etr0)
Zte0 = reducer0.transform(Ete0)

plot_umap(Ztr0, Ytr, "TRAIN — ResNet50 BEFORE fine-tune (UMAP, JPEG-recompress)")
plot_umap(Zte0, Yte, "TEST  — ResNet50 BEFORE fine-tune (UMAP, JPEG-recompress)")


# In[ ]:


# kNN on embeddings (run)
_ = knn_eval(Etr0, Ytr, Ete0, Yte, k=5, name="BEFORE fine-tune (JPEG-recompress)")


# In[ ]:


# Repeat for fine-tuned model (AFTER)
# AFTER fine-tune embeddings (with recompression now)
Etr1, _, _ = extract_embeddings(ft_model, train_df, img_size=224)
Ete1, _, _ = extract_embeddings(ft_model, test_df,  img_size=224)

reducer1 = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
Ztr1 = reducer1.fit_transform(Etr1)
Zte1 = reducer1.transform(Ete1)

plot_umap(Ztr1, Ytr, "TRAIN — ResNet50 AFTER fine-tune (UMAP, JPEG-recompress)")
plot_umap(Zte1, Yte, "TEST  — ResNet50 AFTER fine-tune (UMAP, JPEG-recompress)")

_ = knn_eval(Etr1, Ytr, Ete1, Yte, k=5, name="AFTER fine-tune (JPEG-recompress)")


# # LOMO Part (part of pre-spring break deliverable still)

# In[87]:


from pathlib import Path
import pandas as pd
import numpy as np

def list_images(folder: Path):
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    return [p for p in folder.rglob("*") if p.suffix.lower() in exts]

# ---- UPDATE THESE PATHS ----
DALLE_DIR = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/dalle3/1_fake")
MJ_DIR    = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/GenImage/Midjourney/imagenet_midjourney/train/ai")
NB_DIR    = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/WildNanoBanana/1_fake")

# REAL_DIRS should be a list of Paths (example):
# REAL_DIRS = [Path(".../real_source1"), Path(".../real_source2"), ...]
REAL_DIRS = [Path(p) for p in REAL_DIRS]   # only if REAL_DIRS currently contains strings

# Build df for each source
df_real  = pd.concat([make_df(rd, 0, f"real_{rd.name}") for rd in REAL_DIRS], ignore_index=True)

df_dalle = make_df(DALLE_DIR, 1, "dalle3")
df_mj    = make_df(MJ_DIR,    1, "midjourney")
df_nb    = make_df(NB_DIR,    1, "nanobanana")

df_all = pd.concat([df_real, df_dalle, df_mj, df_nb], ignore_index=True)

print(df_all["model"].value_counts())
print(df_all["label"].value_counts())
df_all.head()


# In[88]:


def cap_per_model(df, cap=500, seed=42):
    rng = np.random.default_rng(seed)
    out = []
    for m, g in df.groupby("model"):
        if len(g) > cap:
            idx = rng.choice(len(g), size=cap, replace=False)
            out.append(g.iloc[idx])
        else:
            out.append(g)
    return pd.concat(out, ignore_index=True)

df_all = cap_per_model(df_all, cap=2000)  # adjust
print(df_all["model"].value_counts())


# ## Choose which generators holding out

# In[89]:


HELD_OUTS = ["nanobanana", "dalle3", "midjourney"]


# ## LOMO Split Builder (held-out fake generator)

# In[90]:


import pandas as pd
import numpy as np
import umap

def build_lomo_splits(df_all, held_out, real_model_name="real", real_split=0.8, seed=42):
    """
    df_all columns: path, label (0 real / 1 fake), model (fake generator name or 'real')
    held_out: one of the fake generator names (e.g., 'dalle3')
    """
    df_all = df_all.copy()

    # real pool
    df_real = df_all[df_all["label"] == 0]

    # fake pool
    df_fake_test  = df_all[(df_all["label"] == 1) & (df_all["model"] == held_out)]
    df_fake_train = df_all[(df_all["label"] == 1) & (df_all["model"] != held_out)]

    if len(df_fake_test) == 0:
        raise ValueError(f"No fake samples found for held_out='{held_out}'. Check df_all['model'] values.")

    # split real so train/test both include real
    df_real = df_real.sample(frac=1, random_state=seed).reset_index(drop=True)
    cut = int(real_split * len(df_real))
    df_real_train, df_real_test = df_real.iloc[:cut], df_real.iloc[cut:]

    train_df = pd.concat([df_real_train, df_fake_train], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    test_df  = pd.concat([df_real_test,  df_fake_test],  ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)

    return train_df, test_df


# ## UMAP Plotting Helper

# In[91]:


import matplotlib.pyplot as plt

def plot_umap(Z, Y, title):
    Y = np.asarray(Y).astype(int)
    plt.figure(figsize=(6,5))
    plt.scatter(Z[Y==0,0], Z[Y==0,1], s=8, alpha=0.6, label="Real")
    plt.scatter(Z[Y==1,0], Z[Y==1,1], s=8, alpha=0.6, label="Fake")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ## LOMO runner: before vs. after fine-tune

# In[92]:


def lomo_umap_knn(df_all, held_outs, embed_model, img_size=224, bs=64,
                 k=5, seed=42, n_neighbors=15, min_dist=0.1, tag=""):
    """
    Runs LOMO (held-out generator) evaluation using:
      - embeddings from embed_model
      - UMAP fit on TRAIN embeddings, transform TEST embeddings
      - KNN train->test accuracy on embeddings

    Returns a DataFrame with acc/bacc per held-out generator.
    """
    rows = []
    for held in held_outs:
        train_df, test_df = build_lomo_splits(df_all, held_out=held, seed=seed)

        # embeddings
        Etr, Ytr, _ = extract_embeddings(embed_model, train_df, img_size=img_size, bs=bs)
        Ete, Yte, _ = extract_embeddings(embed_model, test_df,  img_size=img_size, bs=bs)

        # UMAP fit on train, transform test
        reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=seed)
        Ztr = reducer.fit_transform(Etr)
        Zte = reducer.transform(Ete)

        plot_umap(Ztr, Ytr, f"{tag} TRAIN UMAP — held-out={held}")
        plot_umap(Zte, Yte, f"{tag} TEST  UMAP — held-out={held}")

        # KNN on embeddings
        acc, bacc = knn_eval(Etr, Ytr, Ete, Yte, k=k, name=f"{tag} held-out={held}")

        rows.append({
            "held_out": held,
            "acc": float(acc),
            "bacc": float(bacc),
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
            "n_test_fake": int((test_df["label"]==1).sum()),
            "n_test_real": int((test_df["label"]==0).sum()),
        })

    return pd.DataFrame(rows).sort_values("bacc", ascending=False).reset_index(drop=True)


# In[93]:


def knn_eval(Etr, Ytr, Ete, Yte, k=5, name=""):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(Etr, Ytr)
    pred = knn.predict(Ete)
    acc = accuracy_score(Yte, pred)
    bacc = balanced_accuracy_score(Yte, pred)
    cm = confusion_matrix(Yte, pred)
    print(f"\n{name} | KNN(k={k}) acc={acc:.4f}, bacc={bacc:.4f}")
    print(cm)
    return acc, bacc


# In[94]:


# to remove truncated images
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # allows loading some partially-truncated images

class ImgDF(Dataset):
    def __init__(self, df, tf):
        self.df = df.reset_index(drop=True)
        self.tf = tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        path = r["path"]
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
            x = self.tf(im)
            y = int(r["label"])
            m = r["model"]
            return x, y, m
        except Exception:
            # return None so collate can drop it
            return None

def collate_drop_none(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    xs, ys, ms = zip(*batch)
    return torch.stack(xs, 0), torch.tensor(ys), list(ms)

def make_loader(df, tf, bs=64, shuffle=False):
    ds = ImgDF(df, tf)
    return DataLoader(
        ds,
        batch_size=bs,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_drop_none
    )

@torch.no_grad()
def extract_embeddings(model, df, img_size=224, bs=64):
    ld = make_loader(df, make_tf(img_size, augment=False), bs=bs, shuffle=False)
    E, Y, M = [], [], []
    model.eval()

    for batch in ld:
        if batch is None:
            continue
        x, y, m = batch
        x = x.to(device)
        e = model(x).cpu().numpy()
        E.append(e)
        Y.extend(list(y.numpy()))
        M.extend(list(m))

    E = np.vstack(E) if len(E) else np.zeros((0, 512))  # 512 is typical; adjust if yours differs
    Y = np.array(Y)
    M = np.array(M)
    return E, Y, M


# In[76]:


# BEFORE fine-tune (pretrained embeddings)
lomo_before = lomo_umap_knn(
    df_all, HELD_OUTS, embed_model=pre_model,
    img_size=224, bs=64, k=5, seed=42,
    n_neighbors=15, min_dist=0.1, tag="BEFORE"
)

# AFTER fine-tune (fine-tuned embeddings)
lomo_after = lomo_umap_knn(
    df_all, HELD_OUTS, embed_model=ft_model,
    img_size=224, bs=64, k=5, seed=42,
    n_neighbors=15, min_dist=0.1, tag="AFTER"
)

display(lomo_before)
display(lomo_after)


# In[95]:


# AFTER fine-tune (fine-tuned embeddings)
lomo_after = lomo_umap_knn(
    df_all, HELD_OUTS, embed_model=ft_model,
    img_size=224, bs=64, k=5, seed=42,
    n_neighbors=15, min_dist=0.1, tag="AFTER"
)

display(lomo_after)


# In[96]:


cmp = (lomo_before.merge(lomo_after, on="held_out", suffixes=("_before","_after"))
       [["held_out","acc_before","bacc_before","acc_after","bacc_after","n_test_before"]]
      )
cmp["bacc_delta"] = cmp["bacc_after"] - cmp["bacc_before"]
cmp.sort_values("bacc_delta", ascending=False)


# # Maybe Deliverable April 15th

# ## 1) Set up and pair images

# In[39]:


import pandas as pd

pd.set_option("display.max_colwidth", None)   # show full strings
pd.set_option("display.width", 200)           # wider display (optional)
pd.set_option("display.max_columns", None)    # show all columns (optional)


# In[40]:


from pathlib import Path
import pandas as pd
import re

# --- PATHS (adjust if needed) ---
BASE = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/news-images-v1")
ORIG_DIR = BASE
CHATGPT_DIR = BASE / "chatgpt"
COPILOT_DIR = BASE / "copilot-edited"

EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def list_images_sorted(folder: Path):
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS]
    return sorted(files, key=lambda p: p.name.lower())

def uuid_from_name(name: str):
    # grabs UUID at the start of filename (before first underscore)
    # e.g. "<uuid>.jpg" or "<uuid>_chatgpt.jpg"
    m = re.match(r"^([0-9a-fA-F-]{36})", name)
    return m.group(1).lower() if m else None

def copilot_idx_from_name(name: str):
    # e.g. "1_edited1.png" -> 1
    m = re.match(r"^(\d+)_", name)
    return int(m.group(1)) if m else None

# ---- 1) ORIGINALS + CHATGPT paired by UUID ----
orig_files = list_images_sorted(ORIG_DIR)
chat_files = list_images_sorted(CHATGPT_DIR)

orig_map = {uuid_from_name(p.name): p for p in orig_files if uuid_from_name(p.name)}
chat_map = {uuid_from_name(p.name): p for p in chat_files if uuid_from_name(p.name)}

common_uuids = sorted(set(orig_map.keys()) & set(chat_map.keys()))

# take the first 9 UUIDs that are actually present in BOTH
uuids_9 = common_uuids[:9]

# ---- 2) COPILOT paired by numeric prefix (1..9 only) ----
cop_files = list_images_sorted(COPILOT_DIR)

cop_pairs = []
for p in cop_files:
    idx = copilot_idx_from_name(p.name)
    if idx is not None and 1 <= idx <= 9:
        cop_pairs.append((idx, p))

# sort numerically, then take exactly 1..9 if they exist
cop_pairs = sorted(cop_pairs, key=lambda t: t[0])
cop_map = {idx: p for idx, p in cop_pairs}

# sanity: ensure we have 1..9
missing_idxs = [i for i in range(1, 10) if i not in cop_map]
if missing_idxs:
    print("Missing Copilot indices:", missing_idxs)

# ---- 3) Build final 9 triplets ----
rows = []
for i, u in enumerate(uuids_9, start=1):
    rows.append({
        "idx": i,
        "uuid": u,
        "orig_path": str(orig_map[u]),
        "chatgpt_path": str(chat_map[u]),
        "copilot_path": str(cop_map[i])  # copilot matched by numeric idx 1..9
    })

pairs_df = pd.DataFrame(rows)

print("pairs_df shape:", pairs_df.shape)
pairs_df
# ----------------------------
# 8) Dataset + transforms (for ResNet)
# ----------------------------
def make_tf(img_size=224, augment=False):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    if augment:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

class ImgDF(Dataset):
    def __init__(self, df, tf):
        self.df = df.reset_index(drop=True)
        self.tf = tf
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(str(r["path"])).convert("RGB")
        x = self.tf(img)
        y = int(r["label"])
        m = r["model"]
        return x, y, m

def make_loader(df, tf, bs=16, shuffle=False):
    ds = ImgDF(df, tf)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=0)

# ----------------------------
# 9) Build ResNet50 (pretrained) for embeddings + fine-tuning
# ----------------------------
def build_resnet50(pretrained=True):
    w = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=w)
    model.fc = nn.Identity()  # so forward() returns embeddings (2048-dim)
    return model.to(device)

pre_model = build_resnet50(pretrained=True).eval()
print("ResNet50 ready; embedding dim should be 2048.")


# In[41]:


# show the exact filenames used
pairs_df.assign(
    orig_name=pairs_df["orig_path"].apply(lambda s: Path(s).name),
    chatgpt_name=pairs_df["chatgpt_path"].apply(lambda s: Path(s).name),
    copilot_name=pairs_df["copilot_path"].apply(lambda s: Path(s).name),
)[["idx","uuid","orig_name","chatgpt_name","copilot_name"]]


# In[42]:


# confirm copilot indices are 1..9 and not 10
pairs_df["copilot_path"].apply(lambda s: int(re.match(r"^(\d+)_", Path(s).name).group(1))).tolist()


# ## 2) Resnet50 embeddings + similarity

# In[43]:


# ----------------------------
# 10) Embedding extraction
# ----------------------------
import umap
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score

@torch.no_grad()
def extract_embeddings(model, df, img_size=224, bs=32):
    ld = make_loader(df, make_tf(img_size, augment=False), bs=bs, shuffle=False)
    E, Y, M = [], [], []
    model.eval()
    for x, y, m in ld:
        x = x.to(device)
        e = model(x).detach().cpu().numpy()
        E.append(e)
        Y.extend(list(y))
        M.extend(list(m))
    E = np.vstack(E)
    Y = np.array(Y, dtype=int)
    M = np.array(M)
    return E, Y, M

def fit_umap(E, seed=42, n_neighbors=15, min_dist=0.1):
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="cosine",
        random_state=seed
    )
    Z = reducer.fit_transform(E)
    return reducer, Z

def transform_umap(reducer, E):
    return reducer.transform(E)

import matplotlib.pyplot as plt

def plot_umap(Z, labels, title, alpha=0.75):
    plt.figure(figsize=(6,5))
    labels = np.array(labels)
    for lab in sorted(np.unique(labels)):
        idx = labels == lab
        plt.scatter(Z[idx,0], Z[idx,1], s=14, alpha=alpha, label=str(lab))
    plt.title(title)
    plt.xlabel("U1"); plt.ylabel("U2")
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_umap_by_source(Z, df_subset, title, alpha=0.75):
    # df_subset must align 1:1 with rows of Z
    plt.figure(figsize=(6,5))
    for src in ["orig", "chatgpt", "copilot"]:
        mask = (df_subset["model"].values == src)
        if mask.sum() == 0:
            continue
        plt.scatter(Z[mask,0], Z[mask,1], s=14, alpha=alpha, label=src)
    plt.title(title)
    plt.xlabel("U1"); plt.ylabel("U2")
    plt.legend()
    plt.tight_layout()
    plt.show()

def knn_eval(Etr, Ytr, Ete, Yte, k=5, name="KNN"):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(Etr, Ytr)
    pred = knn.predict(Ete)
    acc = accuracy_score(Yte, pred)
    bacc = balanced_accuracy_score(Yte, pred)
    print(f"{name}: acc={acc:.3f}  bacc={bacc:.3f}  (k={k})")
    return acc, bacc

# ----------------------------
# 11) Build TRAIN/TEST split based on pairs (so edits & orig stay aligned)
# ----------------------------
from sklearn.model_selection import train_test_split

pairs_ok = pairs_ok.reset_index(drop=True)

train_pairs, test_pairs = train_test_split(
    pairs_ok,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

def build_df_from_pairs(pairs_df):
    df_orig = pd.DataFrame({"path": pairs_df["orig_path"], "label": 0, "model": "orig"})
    df_chat = pd.DataFrame({"path": pairs_df["chatgpt_path"], "label": 1, "model": "chatgpt"})
    df_copi = pd.DataFrame({"path": pairs_df["copilot_path"], "label": 1, "model": "copilot"})
    return pd.concat([df_orig, df_chat, df_copi], ignore_index=True)

df_train = build_df_from_pairs(train_pairs)
df_test  = build_df_from_pairs(test_pairs)

print("Train counts:\n", df_train["model"].value_counts(), "\n")
print("Test counts:\n", df_test["model"].value_counts(), "\n")

# ----------------------------
# 12) BEFORE fine-tuning: UMAP + KNN on TRAIN and TEST
# ----------------------------
# Embeddings
Etr0, Ytr0, Mtr0 = extract_embeddings(pre_model, df_train, img_size=224, bs=32)
Ete0, Yte0, Mte0 = extract_embeddings(pre_model, df_test,  img_size=224, bs=32)

# UMAP fit on TRAIN, transform TEST
reducer0, Ztr0 = fit_umap(Etr0, seed=42, n_neighbors=15, min_dist=0.1)
Zte0 = transform_umap(reducer0, Ete0)

# Plot (labels: real=0 vs fake=1)
plot_umap(Ztr0, Ytr0, "TRAIN UMAP — BEFORE fine-tune (label)")
plot_umap(Zte0, Yte0, "TEST UMAP — BEFORE fine-tune (label)")

# Optional: color by source (orig/chatgpt/copilot) instead of label
plot_umap_by_source(Ztr0, df_train, "TRAIN UMAP — BEFORE fine-tune (source)")
plot_umap_by_source(Zte0, df_test,  "TEST UMAP — BEFORE fine-tune (source)")

# KNN accuracy
_ = knn_eval(Etr0, Ytr0, Ete0, Yte0, k=5, name="KNN on embeddings BEFORE")

# ----------------------------
# 13) Fine-tune ResNet50 classifier on TRAIN
#     (We’ll use a ResNet50 with FC for binary classification)
# ----------------------------
def build_resnet50_classifier(pretrained=True):
    w = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=w)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model.to(device)

def train_one_epoch(model, loader, opt, loss_fn):
    model.train()
    losses = []
    for x, y, _ in loader:
        x = x.to(device)
        y = torch.tensor(y, dtype=torch.long, device=device)
        opt.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return float(np.mean(losses))

@torch.no_grad()
def eval_clf(model, loader):
    model.eval()
    ys, ps, probs = [], [], []
    for x, y, _ in loader:
        x = x.to(device)
        out = model(x).detach().cpu()
        pred = out.argmax(dim=1).numpy()
        ys.extend(list(y))
        ps.extend(list(pred))
    ys = np.array(ys, dtype=int)
    ps = np.array(ps, dtype=int)
    acc = accuracy_score(ys, ps)
    bacc = balanced_accuracy_score(ys, ps)
    return acc, bacc

train_ld = make_loader(df_train, make_tf(224, augment=True), bs=16, shuffle=True)
test_ld  = make_loader(df_test,  make_tf(224, augment=False), bs=16, shuffle=False)

ft_clf = build_resnet50_classifier(pretrained=True)
opt = torch.optim.AdamW(ft_clf.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()

EPOCHS = 3
for ep in range(1, EPOCHS+1):
    loss = train_one_epoch(ft_clf, train_ld, opt, loss_fn)
    acc_tr, bacc_tr = eval_clf(ft_clf, train_ld)
    acc_te, bacc_te = eval_clf(ft_clf, test_ld)
    print(f"Epoch {ep}/{EPOCHS} | loss={loss:.4f} | train acc={acc_tr:.3f} bacc={bacc_tr:.3f} | test acc={acc_te:.3f} bacc={bacc_te:.3f}")

# ----------------------------
# 14) AFTER fine-tuning: use embeddings from the fine-tuned backbone
#     Convert classifier to embedding extractor by replacing fc with Identity
# ----------------------------
ft_embed = ft_clf
ft_embed.fc = nn.Identity()
ft_embed = ft_embed.to(device).eval()

Etr1, Ytr1, Mtr1 = extract_embeddings(ft_embed, df_train, img_size=224, bs=32)
Ete1, Yte1, Mte1 = extract_embeddings(ft_embed, df_test,  img_size=224, bs=32)

reducer1, Ztr1 = fit_umap(Etr1, seed=42, n_neighbors=15, min_dist=0.1)
Zte1 = transform_umap(reducer1, Ete1)

plot_umap(Ztr1, Ytr1, "TRAIN UMAP — AFTER fine-tune (label)")
plot_umap(Zte1, Yte1, "TEST UMAP — AFTER fine-tune (label)")

plot_umap_by_source(Ztr1, df_train, "TRAIN UMAP — AFTER fine-tune (source)")
plot_umap_by_source(Zte1, df_test,  "TEST UMAP — AFTER fine-tune (source)")

_ = knn_eval(Etr1, Ytr1, Ete1, Yte1, k=5, name="KNN on embeddings AFTER")


# ## Check

# In[47]:


import re
from pathlib import Path
import pandas as pd

BASE = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/news-images-v1")
ORIG_DIR = BASE
CHATGPT_DIR = BASE / "chatgpt"
COPILOT_DIR = BASE / "copilot-edited"

# --- helpers ---
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def list_images_sorted(folder: Path):
    # only real image files (and ignore weird system files)
    paths = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    return sorted(paths, key=lambda p: p.name.lower())

uuid_re = re.compile(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", re.I)
def extract_uuid(name: str):
    m = uuid_re.search(name)
    return m.group(1).lower() if m else None

# Copilot numeric prefix: grabs leading integer at start of filename
copilot_num_re = re.compile(r"^(\d+)_edited1", re.I)

def copilot_prefix_num(path: Path):
    m = copilot_num_re.match(path.name)
    return int(m.group(1)) if m else None

# --- 1) ORIG files (by uuid) ---
orig_paths = list_images_sorted(ORIG_DIR)
orig_map = {}
for p in orig_paths:
    u = extract_uuid(p.name)
    if u:
        orig_map[u] = p

# --- 2) ChatGPT files (by uuid) ---
chat_paths = list_images_sorted(CHATGPT_DIR)
chat_map = {}
for p in chat_paths:
    u = extract_uuid(p.name)
    if u:
        chat_map[u] = p

# --- 3) Copilot files (by numeric prefix 1..9) ---
# allow ".png" and also the weird "1_edited1png" case (no dot)
copilot_candidates = [p for p in COPILOT_DIR.iterdir() if p.is_file()]
# keep only things that look like 1_edited1*
copilot_candidates = [p for p in copilot_candidates if copilot_num_re.match(p.name)]
# numeric sort
copilot_candidates = sorted(copilot_candidates, key=copilot_prefix_num)

# build map {1: path, 2:path, ...}
copilot_map = {copilot_prefix_num(p): p for p in copilot_candidates if copilot_prefix_num(p) is not None}

# --- 4) Build pairs ---
# You said this uuid is missing in ChatGPT; skip it
SKIP_UUIDS = {"344483a2-13f5-41b2-b3fe-be2842220355"}

rows = []
missing = []

# We want the first 9 valid UUIDs (excluding skip + missing in chat)
valid_uuids = [u for u in orig_map.keys() if u not in SKIP_UUIDS and u in chat_map]
valid_uuids = sorted(valid_uuids)  # stable; order doesn’t matter as long as consistent
valid_uuids = valid_uuids[:9]

for i, u in enumerate(valid_uuids, start=1):  # i = 1..9
    cop = copilot_map.get(i)
    if cop is None:
        missing.append(("copilot_missing", i))
        continue

    rows.append({
        "idx": i,
        "uuid": u,
        "orig_path": str(orig_map[u]),
        "chatgpt_path": str(chat_map[u]),
        "copilot_path": str(cop),
    })

pairs_df = pd.DataFrame(rows)

print("pairs_df shape:", pairs_df.shape)
if missing:
    print("MISSING:", missing)

# super quick sanity print
for r in pairs_df.itertuples(index=False):
    print(r.idx, Path(r.orig_path).name, "|", Path(r.chatgpt_path).name, "|", Path(r.copilot_path).name)

pairs_df


# In[48]:


pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", 200)
pairs_df


# In[49]:


import numpy as np
import torch
from torchvision import models
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"

# Use pretrained ResNet50 as an embedding extractor
resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
resnet.fc = torch.nn.Identity()
resnet = resnet.to(device).eval()

# Use same transform you used elsewhere (IMPORTANT)
from torchvision import transforms

tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

@torch.no_grad()
def embed_one(path):
    img = Image.open(path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)
    e = resnet(x).cpu().numpy().reshape(-1)
    return e

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def l2(a, b):
    return float(np.linalg.norm(a - b))

# compute embeddings for all 3 versions
emb = {}
for _, r in pairs_df.iterrows():
    u = r["uuid"]
    emb[(u, "orig")] = embed_one(r["orig_path"])
    emb[(u, "chatgpt")] = embed_one(r["chatgpt_path"])
    emb[(u, "copilot")] = embed_one(r["copilot_path"])

rows = []
uuids = pairs_df["uuid"].tolist()

for u in uuids:
    e0 = emb[(u, "orig")]
    ec = emb[(u, "chatgpt")]
    ep = emb[(u, "copilot")]

    rows.append({
        "uuid": u,
        "cos_orig_chatgpt": cosine(e0, ec),
        "l2_orig_chatgpt": l2(e0, ec),
        "cos_orig_copilot": cosine(e0, ep),
        "l2_orig_copilot": l2(e0, ep),
    })

sim_df = pd.DataFrame(rows)

# sanity: compare to NON-matching (orig vs other chatgpt)
nonmatch_cos = []
for i, u in enumerate(uuids):
    u2 = uuids[(i+1) % len(uuids)]
    nonmatch_cos.append(cosine(emb[(u, "orig")], emb[(u2, "chatgpt")]))
sim_df["cos_orig_chatgpt_nonmatch"] = nonmatch_cos

display(sim_df)
print("\nSummary:")
print(sim_df[["cos_orig_chatgpt","cos_orig_copilot","cos_orig_chatgpt_nonmatch"]].describe())


# # Last Deliverable!

# In[1]:


import os
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

import umap
import matplotlib.pyplot as plt


# ## Build paired dataframe

# In[28]:


# paths
PAIRS_CSV  = "/.../news-images-v2-run/edits_openai/pairs_openai.csv"
IMG_DIR    = "/.../news-images-v2/images"
OPENAI_DIR = "/.../news-images-v2-run/edits_openai"


# In[29]:


from pathlib import Path
import pandas as pd
import numpy as np

ROOT_REAL   = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/news-images-v2/images")

OPENAI_DIR  = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/news-images-v2-run/edits_openai")
GEMINI_DIR  = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/news-images-v2-run/edits_gemini")

OPENAI_PAIRS = OPENAI_DIR / "pairs_openai.csv"
GEMINI_PAIRS = GEMINI_DIR / "pairs_gemini.csv"

print("real images dir exists:", ROOT_REAL.exists())
print("openai pairs exists:", OPENAI_PAIRS.exists(), OPENAI_PAIRS)
print("gemini pairs exists:", GEMINI_PAIRS.exists(), GEMINI_PAIRS)


# In[31]:


# load + build paired dataframe
def load_pairs(pairs_csv: Path, ai_dir: Path, source_name: str) -> pd.DataFrame:
    df = pd.read_csv(pairs_csv)

    # expected columns from your scripts
    needed = {"name_of_real_file", "name_of_ai_generated_file", "title", "source"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{pairs_csv} missing columns: {missing}")

    df = df.dropna(subset=["name_of_real_file", "name_of_ai_generated_file"]).copy()
    df["real_file"] = df["name_of_real_file"].astype(str)
    df["ai_file"]   = df["name_of_ai_generated_file"].astype(str)

    df["real_path"] = df["real_file"].map(lambda x: str(ROOT_REAL / x))
    df["ai_path"]   = df["ai_file"].map(lambda x: str(ai_dir / x))

    # keep only existing
    df = df[df["real_path"].map(lambda p: Path(p).exists()) &
            df["ai_path"].map(lambda p: Path(p).exists())].copy()

    # normalize source label
    df["source"] = source_name
    return df[["real_file", "real_path", "ai_file", "ai_path", "title", "source"]].reset_index(drop=True)

dfs = []
if OPENAI_PAIRS.exists():
    dfs.append(load_pairs(OPENAI_PAIRS, OPENAI_DIR, "openai"))
if GEMINI_PAIRS.exists():
    dfs.append(load_pairs(GEMINI_PAIRS, GEMINI_DIR, "gemini"))

pairs_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
print("pairs_df rows:", len(pairs_df))
pairs_df.head()


# In[32]:


# train/test split by base real filename (prevents leakage)
from sklearn.model_selection import train_test_split

if len(pairs_df) == 0:
    raise ValueError("No paired rows found. Check your paths and pairs CSVs.")

# split by unique real_file so the same image doesn't appear in both sets
unique_files = pairs_df["real_file"].drop_duplicates()
train_files, test_files = train_test_split(unique_files, test_size=0.2, random_state=42)

train_pairs = pairs_df[pairs_df["real_file"].isin(train_files)].reset_index(drop=True)
test_pairs  = pairs_df[pairs_df["real_file"].isin(test_files)].reset_index(drop=True)

print("train pairs:", len(train_pairs), "| test pairs:", len(test_pairs))
print("sources in train:", train_pairs["source"].value_counts().to_dict())
print("sources in test :", test_pairs["source"].value_counts().to_dict())


# ## ResNet50 embeddings + UMAP

# In[33]:


import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
import torchvision.models as models

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

# ResNet50 as embedding extractor (remove final classifier)
weights = models.ResNet50_Weights.DEFAULT
resnet = models.resnet50(weights=weights)
resnet.fc = torch.nn.Identity()
resnet = resnet.to(device).eval()

# Use weights' official preprocess (avoids mean/std KeyError and mismatches)
tf = weights.transforms()

class PathDS(Dataset):
    def __init__(self, paths, tfm):
        self.paths = list(paths)
        self.tfm = tfm
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        p = self.paths[i]
        img = Image.open(p).convert("RGB")
        return self.tfm(img), p

@torch.no_grad()
def embed_paths(paths, bs=32):
    dl = DataLoader(PathDS(paths, tf), batch_size=bs, shuffle=False, num_workers=0)
    embs, out_paths = [], []
    for x, p in dl:
        x = x.to(device)
        e = resnet(x).detach().cpu().numpy()
        embs.append(e)
        out_paths.extend(list(p))
    return np.vstack(embs), np.array(out_paths)


# In[34]:


def plot_umap(Z, labels, title, label_names=("Real", "Edited")):
    plt.figure(figsize=(7,6))
    plt.scatter(Z[labels==0,0], Z[labels==0,1], s=12, alpha=0.7, label=label_names[0])
    plt.scatter(Z[labels==1,0], Z[labels==1,1], s=12, alpha=0.7, label=label_names[1])
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_umap_by_source(Z, sources, title):
    plt.figure(figsize=(7,6))
    for src in sorted(set(sources)):
        m = (sources == src)
        plt.scatter(Z[m,0], Z[m,1], s=12, alpha=0.7, label=str(src))
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


E_resnet, Y_all, S_all = extract_resnet_embeddings(df_all, bs=32)
print("ResNet embeddings:", E_resnet.shape)

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
Z_resnet = reducer.fit_transform(E_resnet)


# In[35]:


# build real vs. edited rows for UMAP/KNN
def make_resnet_df(pairs: pd.DataFrame) -> pd.DataFrame:
    real = pairs[["real_path", "real_file", "source"]].copy()
    real["path"] = real["real_path"]
    real["label"] = 0
    real["kind"] = "real"

    fake = pairs[["ai_path", "real_file", "source"]].copy()
    fake["path"] = fake["ai_path"]
    fake["label"] = 1
    fake["kind"] = "edited"

    df = pd.concat([real[["path","label","source","real_file","kind"]],
                    fake[["path","label","source","real_file","kind"]]], ignore_index=True)
    return df

train_df = make_resnet_df(train_pairs)
test_df  = make_resnet_df(test_pairs)

print(train_df["label"].value_counts().to_dict(), "train rows")
print(test_df["label"].value_counts().to_dict(), "test rows")
train_df.head()


# In[36]:


# UMAP plots + quick KNN on embeddings
import umap
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score

def plot_umap(Z, y, title):
    plt.figure(figsize=(6,5))
    plt.scatter(Z[y==0,0], Z[y==0,1], s=10, alpha=0.7, label="Real")
    plt.scatter(Z[y==1,0], Z[y==1,1], s=10, alpha=0.7, label="Edited")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

def knn_eval(Etr, ytr, Ete, yte, k=5):
    clf = KNeighborsClassifier(n_neighbors=k)
    clf.fit(Etr, ytr)
    pred = clf.predict(Ete)
    return accuracy_score(yte, pred), balanced_accuracy_score(yte, pred)

# embeddings
Etr, _ = embed_paths(train_df["path"].tolist(), bs=32)
Ete, _ = embed_paths(test_df["path"].tolist(),  bs=32)
ytr = train_df["label"].to_numpy()
yte = test_df["label"].to_numpy()

# UMAP: fit on train, transform test
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
Ztr = reducer.fit_transform(Etr)
Zte = reducer.transform(Ete)

plot_umap(Ztr, ytr, "ResNet50 embeddings — TRAIN (UMAP)")
plot_umap(Zte, yte, "ResNet50 embeddings — TEST (UMAP)")

acc, bacc = knn_eval(Etr, ytr, Ete, yte, k=5)
print(f"ResNet50 embeddings KNN(k=5) TEST: acc={acc:.3f}, bacc={bacc:.3f}")


# In[24]:


plot_umap(Z_resnet, Y_all, "UMAP — ResNet50 embeddings (Frozen) | Real vs Edited")
plot_umap_by_source(Z_resnet, S_all, "UMAP — ResNet50 embeddings (Frozen) | by source")


# ## Pairwise cosine similarity (ResNet) between each real and its edit

# # Low-level frequency features + UMAP

# In[39]:


import sys
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

# -----------------------
# 1) Point to your AIDE repo
# -----------------------
AIDE_REPO = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Code/AIDE")
assert AIDE_REPO.exists(), f"AIDE_REPO not found: {AIDE_REPO}"


# In[41]:


# Load AIDE DCT model
spec_dct = importlib.util.spec_from_file_location("aide_dct", str(AIDE_REPO / "data" / "dct.py"))
aide_dct = importlib.util.module_from_spec(spec_dct)
spec_dct.loader.exec_module(aide_dct)

DCT_base_Rec_Module = aide_dct.DCT_base_Rec_Module  # <-- fixes your NameError


# In[42]:


# Load AIDE SRM kernels
spec_srm = importlib.util.spec_from_file_location("aide_srm", str(AIDE_REPO / "models" / "srm_filter_kernel.py"))
aide_srm = importlib.util.module_from_spec(spec_srm)
spec_srm.loader.exec_module(aide_srm)

all_normalized_hpf_list = aide_srm.all_normalized_hpf_list

kernels_3 = [k for k in all_normalized_hpf_list if k.shape[0] == 3]
kernels_5 = [k for k in all_normalized_hpf_list if k.shape[0] == 5]


# In[44]:


# Image loader
_tf_256 = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),  # [0,1]
])

def load_rgb_tensor(path: str, size: int = 256) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    if size != 256:
        tf = T.Compose([T.Resize((size, size)), T.ToTensor()])
        return tf(img)
    return _tf_256(img)

def summarize_tensor(x: torch.Tensor):
    x = x.float()
    return {
        "mean": float(x.mean().item()),
        "std": float(x.std().item()),
        "abs_mean": float(x.abs().mean().item()),
        "energy": float((x * x).mean().item()),
    }


# In[45]:


# DCT features (AIDE-style)
dct_mod = DCT_base_Rec_Module()
dct_mod.eval()

@torch.no_grad()
def extract_aide_dct_stats(x_rgb: torch.Tensor):
    x_minmin, x_maxmax, x_minmin1, x_maxmax1 = dct_mod(x_rgb)

    out = {}
    for name, t in [
        ("dct_minmin", x_minmin),
        ("dct_maxmax", x_maxmax),
        ("dct_minmin1", x_minmin1),
        ("dct_maxmax1", x_maxmax1),
    ]:
        stats = summarize_tensor(t)
        for k, v in stats.items():
            out[f"{name}_{k}"] = v
    return out


# In[46]:


# SRM features (AIDE)

def rgb_to_gray(x_rgb: torch.Tensor):
    r, g, b = x_rgb[0], x_rgb[1], x_rgb[2]
    return (0.2989*r + 0.5870*g + 0.1140*b).unsqueeze(0)  # [1,H,W]

def apply_kernels(gray: torch.Tensor, kernel_list):
    device = gray.device
    responses = []
    for k in kernel_list:
        w = torch.tensor(k, dtype=torch.float32, device=device).view(1, 1, k.shape[0], k.shape[1])
        pad = k.shape[0] // 2
        y = F.conv2d(gray.unsqueeze(0), w, padding=pad)  # [1,1,H,W]
        responses.append(y.squeeze(0))  # [1,H,W]
    return torch.cat(responses, dim=0)  # [K,H,W]

@torch.no_grad()

def extract_aide_srm_stats(x_rgb: torch.Tensor):
    gray = rgb_to_gray(x_rgb)  # [1,H,W]
    r3 = apply_kernels(gray, kernels_3)
    r5 = apply_kernels(gray, kernels_5)
    rall = torch.cat([r3, r5], dim=0)

    out = {}
    out["srm_all_abs_mean"] = float(rall.abs().mean().item())
    out["srm_all_std"] = float(rall.std().item())
    out["srm_all_energy"] = float((rall*rall).mean().item())

    out["srm_3x3_abs_mean"] = float(r3.abs().mean().item())
    out["srm_3x3_std"] = float(r3.std().item())
    out["srm_3x3_energy"] = float((r3*r3).mean().item())

    out["srm_5x5_abs_mean"] = float(r5.abs().mean().item())
    out["srm_5x5_std"] = float(r5.std().item())
    out["srm_5x5_energy"] = float((r5*r5).mean().item())

    per_kernel_energy = (rall*rall).mean(dim=(1,2))
    out["srm_kernel_energy_mean"] = float(per_kernel_energy.mean().item())
    out["srm_kernel_energy_std"] = float(per_kernel_energy.std().item())
    return out


# In[47]:


# Compute AIDE feature table for a df w columns: path, label, model
@torch.no_grad()
def compute_aide_features(df_paths: pd.DataFrame, img_size: int = 256, max_print_errors: int = 10):
    feats = []
    err_count = 0
    for _, row in df_paths.iterrows():
        p = row["path"]
        try:
            x = load_rgb_tensor(p, size=img_size)
            rec = {"path": p, "label": int(row["label"]), "model": row["model"]}
            rec.update(extract_aide_dct_stats(x))
            rec.update(extract_aide_srm_stats(x))
            feats.append(rec)
        except Exception as e:
            err_count += 1
            if err_count <= max_print_errors:
                print("skip:", p, "err:", e)
            continue
    return pd.DataFrame(feats)

print("✅ AIDE low-level feature pipeline loaded. DCT_base_Rec_Module is defined.")
print("SRM kernels:", len(all_normalized_hpf_list), "| 3x3:", len(kernels_3), "| 5x5:", len(kernels_5))


# In[49]:


import pandas as pd
from pathlib import Path

# --------- set these ----------
PAIRS_CSV = "/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/news-images-v2-run/edits_openai/pairs_openai.csv"
IMG_DIR   = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/news-images-v2/images")
AI_DIR    = Path("/Users/allyssapanganiban/Downloads/Villanova 2025-26/Research/Datasets/news-images-v2-run/edits_openai")  # change to edits_gemini if needed

# --------- load & build paths ----------
pairs = pd.read_csv(PAIRS_CSV)

pairs["real_path"] = pairs["name_of_real_file"].apply(lambda x: str(IMG_DIR / str(x)))
pairs["ai_path"]   = pairs["name_of_ai_generated_file"].apply(lambda x: str(AI_DIR / str(x)))

# keep only valid rows
pairs = pairs[
    pairs["real_path"].apply(lambda p: Path(p).exists()) &
    pairs["ai_path"].apply(lambda p: Path(p).exists())
].copy()

print("Pairs kept:", len(pairs))

# --------- build df_paths for AIDE ----------
df_real = pd.DataFrame({
    "path": pairs["real_path"].tolist(),
    "label": 0,
    "model": "real"
})

df_fake = pd.DataFrame({
    "path": pairs["ai_path"].tolist(),
    "label": 1,
    "model": "edited_openai"   # or "edited_gemini"
})

df_paths = pd.concat([df_real, df_fake], ignore_index=True)

print(df_paths["label"].value_counts())
print(df_paths["model"].value_counts())
df_paths.head()



df_aide = compute_aide_features(df_paths, img_size=256)
df_aide.shape, df_aide["label"].value_counts(), df_aide["model"].value_counts()


# ## UMAP for AIDE low-level features (real vs edited)

# In[50]:


import numpy as np
import pandas as pd
import umap
import matplotlib.pyplot as plt

# 1) choose numeric feature columns (drop metadata)
meta_cols = {"path", "label", "model"}
feat_cols = [c for c in df_aide.columns if c not in meta_cols and pd.api.types.is_numeric_dtype(df_aide[c])]

print("num feature cols:", len(feat_cols))
display(df_aide[feat_cols].describe().T.head())

# 2) build matrix + simple cleanup
X = df_aide[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
y = df_aide["label"].values
m = df_aide["model"].astype(str).values

# 3) UMAP -> 2D
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
Z = reducer.fit_transform(X)

# 4) plot: color by label
plt.figure(figsize=(7,6))
plt.scatter(Z[y==0,0], Z[y==0,1], s=10, alpha=0.6, label="Real (label=0)")
plt.scatter(Z[y==1,0], Z[y==1,1], s=10, alpha=0.6, label="Edited (label=1)")
plt.title("UMAP on AIDE low-level features (Real vs Edited)")
plt.xlabel("U1"); plt.ylabel("U2")
plt.legend()
plt.tight_layout()
plt.show()


# In[51]:


## UMAP colored by source/model
import matplotlib.pyplot as plt

plt.figure(figsize=(7,6))
for name in sorted(set(m)):
    mask = (m == name)
    plt.scatter(Z[mask,0], Z[mask,1], s=10, alpha=0.6, label=name)

plt.title("UMAP on AIDE features (colored by source/model)")
plt.xlabel("U1"); plt.ylabel("U2")
plt.legend(markerscale=2, bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.show()


# ## Deliverable-friendly summary text

# In[ ]:


print("\n=== Summary ===")
print(f"Pairs used (OpenAI + Gemini combined): {len(pairs_all)}")
print("ResNet (frozen) cosine similarity: mean =", float(np.mean(cos)))
print("Interpretation guide:")
print("- If UMAP (ResNet) overlaps heavily + cosine similarity is high → edits preserve semantics.")
print("- If UMAP (FFT) separates more → edits introduce consistent low-level frequency shifts.")

