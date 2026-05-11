# # Last Deliverable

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

    # expected columns from scripts
    needed = {"name_of_real_file", "name_of_ai_generated_file", "title", "source"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{pairs_csv} missing columns: {missing}")

    df = df.dropna(subset=["name_of_real_file", "name_of_ai_generated_file"]).copy()
    df["real_file"] = df["name_of_real_file"].astype(str)
    df["ai_file"]   = df["name_of_ai_generated_file"].astype(str)

    df["real_path"] = df["real_file"].map(lambda x: str(ROOT_REAL / x))
    df["ai_path"]   = df["ai_file"].map(lambda x: str(ai_dir / x))

    df = df[df["real_path"].map(lambda p: Path(p).exists()) &
            df["ai_path"].map(lambda p: Path(p).exists())].copy()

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


# train/test split by base real filename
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

# ResNet50 as embedding extractor 
weights = models.ResNet50_Weights.DEFAULT
resnet = models.resnet50(weights=weights)
resnet.fc = torch.nn.Identity()
resnet = resnet.to(device).eval()

# Use weights' official preprocess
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
# 1) Point to AIDE repo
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
    return (0.2989*r + 0.5870*g + 0.1140*b).unsqueeze(0) =

def apply_kernels(gray: torch.Tensor, kernel_list):
    device = gray.device
    responses = []
    for k in kernel_list:
        w = torch.tensor(k, dtype=torch.float32, device=device).view(1, 1, k.shape[0], k.shape[1])
        pad = k.shape[0] // 2
        y = F.conv2d(gray.unsqueeze(0), w, padding=pad)  
        responses.append(y.squeeze(0))  
    return torch.cat(responses, dim=0) 

@torch.no_grad()

def extract_aide_srm_stats(x_rgb: torch.Tensor):
    gray = rgb_to_gray(x_rgb) 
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

print("AIDE low-level feature pipeline loaded. DCT_base_Rec_Module is defined.")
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

# 1) choose numeric feature columns 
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

