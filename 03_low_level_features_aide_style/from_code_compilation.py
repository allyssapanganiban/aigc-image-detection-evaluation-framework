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


# stratified sampling
SAMPLES_PER_CLASS_PER_MODEL2 = 200 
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

# per model
for model_name, sub in df_feats2.groupby("model"):
    # log1p just for the DCT ratio 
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
    use_log = (feat == "dct_high_low_ratio")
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

    kids = [p for p in data_root.iterdir() if p.is_dir()]
    if len(kids) == 1 and (kids[0] / "0_real").exists() is False:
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

dct_mod = DCT_base_Rec_Module() 
dct_mod.eval()

def summarize_tensor(x):
    x = x.float()
    return {
        "mean": float(x.mean().item()),
        "std": float(x.std().item()),
        "abs_mean": float(x.abs().mean().item()),
        "energy": float((x * x).mean().item()),
    }

@torch.no_grad()
def extract_aide_dct_stats(x_rgb):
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
    r, g, b = x_rgb[0], x_rgb[1], x_rgb[2]
    return (0.2989*r + 0.5870*g + 0.1140*b).unsqueeze(0) 

def build_kernel_bank(kernel_list, device="cpu"):
    weights = []
    sizes = []
    for k in kernel_list:
        k = torch.tensor(k, dtype=torch.float32, device=device)
        weights.append(k.unsqueeze(0).unsqueeze(0)) 
        sizes.append(k.shape[-1])
    W = torch.cat(weights, dim=0) 
    return W, sizes

kernels_3 = [k for k in all_normalized_hpf_list if k.shape[0] == 3]
kernels_5 = [k for k in all_normalized_hpf_list if k.shape[0] == 5]

def apply_kernels(gray, kernel_list):
    device = gray.device
    responses = []
    for k in kernel_list:
        w = torch.tensor(k, dtype=torch.float32, device=device).view(1,1,k.shape[0],k.shape[1])
        pad = k.shape[0] // 2
        y = F.conv2d(gray.unsqueeze(0), w, padding=pad) 
        responses.append(y.squeeze(0)) 
    return torch.cat(responses, dim=0)  

@torch.no_grad()
def extract_aide_srm_stats(x_rgb):
    gray = rgb_to_gray(x_rgb) 

    r3 = apply_kernels(gray, kernels_3) 
    r5 = apply_kernels(gray, kernels_5)
    rall = torch.cat([r3, r5], dim=0) 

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
# ---- controls that can be tweaked ----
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


# ---- controls that can be tweaked ----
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

            # log1p histogram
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
# To restrict to AIDE-only features explicitly (optional):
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

feat_cols1 = [c for c in AIDE_FEATURES if c in df_aide1.columns]
feat_cols2 = [c for c in AIDE_FEATURES if c in df_aide2.columns]

cohens1 = compute_cohens_all(df_aide1, feature_cols=feat_cols1, min_n=20)
cohens2 = compute_cohens_all(df_aide2, feature_cols=feat_cols2, min_n=20)

print("Dataset 1: cohen rows =", len(cohens1), "| models =", df_aide1["model"].nunique(), "| feats =", len(feat_cols1))
print("Dataset 2: cohen rows =", len(cohens2), "| models =", df_aide2["model"].nunique(), "| feats =", len(feat_cols2))

# ----------------------------
# Outputs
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

# (optional) Save to CSV so can be inspected/sorted in Excel
cohens1.to_csv("cohens_dataset1_all_features.csv", index=False)
cohens2.to_csv("cohens_dataset2_all_features.csv", index=False)
print("Saved CSVs: cohens_dataset1_all_features.csv, cohens_dataset2_all_features.csv")


# In[ ]:





