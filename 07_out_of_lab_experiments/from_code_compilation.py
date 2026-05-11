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
    Uses ImageDFDataset + collate_keep_meta pipeline.
    Assumes model returns logits of shape [B,2] for (real,fake).
    """
    model.eval()

    ds = ImageDFDataset(df_paths, img_size=img_size, augment=False)
    ld = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    ys = []
    probs = []
    preds = []

    for x, y, meta in ld:
        x = x.to(device)
        y = y.to(device)

        logits = model(x) 
        p = torch.softmax(logits, dim=1)[:, 1]  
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


# deliverable table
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
CKPT_DIR = Path("./checkpoints") 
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
#    MUST exist in notebook already:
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


# # Deliverable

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

# Add optional “robustness” transform later (jpeg/resize)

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

    if res.empty:
        print("No LOMO results were produced. This usually means every held-out group had only one class.")
        return res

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

dup_all, dup_cross = exact_duplicate_report(df) 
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
    # ImageNet normalization 
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    base = [
        transforms.Resize((img_size, img_size)),
        JPEGRecompress(quality=jpeg_quality), 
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
# AFTER fine-tune embeddings (with recompression)
Etr1, _, _ = extract_embeddings(ft_model, train_df, img_size=224)
Ete1, _, _ = extract_embeddings(ft_model, test_df,  img_size=224)

reducer1 = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
Ztr1 = reducer1.fit_transform(Etr1)
Zte1 = reducer1.transform(Ete1)

plot_umap(Ztr1, Ytr, "TRAIN — ResNet50 AFTER fine-tune (UMAP, JPEG-recompress)")
plot_umap(Zte1, Yte, "TEST  — ResNet50 AFTER fine-tune (UMAP, JPEG-recompress)")

_ = knn_eval(Etr1, Ytr, Ete1, Yte, k=5, name="AFTER fine-tune (JPEG-recompress)")


# # LOMO Part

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

REAL_DIRS = [Path(p) for p in REAL_DIRS]  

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
ImageFile.LOAD_TRUNCATED_IMAGES = True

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

    E = np.vstack(E) if len(E) else np.zeros((0, 512))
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


