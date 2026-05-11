# # Deliverable April 15th

# ## 1) Set up and pair images

# In[39]:


import pandas as pd

pd.set_option("display.max_colwidth", None) 
pd.set_option("display.width", 200)      
pd.set_option("display.max_columns", None)  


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
    m = re.match(r"^([0-9a-fA-F-]{36})", name)
    return m.group(1).lower() if m else None

def copilot_idx_from_name(name: str):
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
        "copilot_path": str(cop_map[i]) 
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
    model.fc = nn.Identity() 
    return model.to(device)

pre_model = build_resnet50(pretrained=True).eval()
print("ResNet50 ready; embedding dim should be 2048.")


# In[41]:


pairs_df.assign(
    orig_name=pairs_df["orig_path"].apply(lambda s: Path(s).name),
    chatgpt_name=pairs_df["chatgpt_path"].apply(lambda s: Path(s).name),
    copilot_name=pairs_df["copilot_path"].apply(lambda s: Path(s).name),
)[["idx","uuid","orig_name","chatgpt_name","copilot_name"]]


# In[42]:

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
# 11) Build TRAIN/TEST split based on pairs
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
#     (Using a ResNet50 with FC for binary classification)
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
    paths = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    return sorted(paths, key=lambda p: p.name.lower())

uuid_re = re.compile(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", re.I)
def extract_uuid(name: str):
    m = uuid_re.search(name)
    return m.group(1).lower() if m else None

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
copilot_candidates = [p for p in COPILOT_DIR.iterdir() if p.is_file()]
copilot_candidates = [p for p in copilot_candidates if copilot_num_re.match(p.name)]
copilot_candidates = sorted(copilot_candidates, key=copilot_prefix_num)

copilot_map = {copilot_prefix_num(p): p for p in copilot_candidates if copilot_prefix_num(p) is not None}

# --- 4) Build pairs ---
# Uuid is missing in ChatGPT; skip it
SKIP_UUIDS = {"344483a2-13f5-41b2-b3fe-be2842220355"}

rows = []
missing = []

# want the first 9 valid UUIDs
valid_uuids = [u for u in orig_map.keys() if u not in SKIP_UUIDS and u in chat_map]
valid_uuids = sorted(valid_uuids) 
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

# Use same transform used elsewhere (IMPORTANT)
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


