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
# A) Random split evaluation (quick check)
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

# Universal test: hold out each GAN model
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

    weight = torch.stack([k.unsqueeze(0) for k in ks], dim=0) 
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
    x = gray_1xHxW.unsqueeze(0) 
    r3 = _srm_3x3(x).squeeze(0)  
    r5 = _srm_5x5(x).squeeze(0)  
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
        t = torch.tensor(gray, dtype=torch.float32).unsqueeze(0) 
        r_all, r3, r5 = srm_apply_all(t)

        srm_all_abs, srm_all_std, srm_all_eng = bank_stats(r_all)
        srm_3_abs,  srm_3_std,  srm_3_eng  = bank_stats(r3)
        srm_5_abs,  srm_5_std,  srm_5_eng  = bank_stats(r5)

        kernel_energy = (r_all**2).mean(dim=(1,2)) 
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


