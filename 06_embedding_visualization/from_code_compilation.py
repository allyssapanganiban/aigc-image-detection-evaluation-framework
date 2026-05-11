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
        models_list.extend([m["model"] for m in meta])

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
    # 1) sample from FULL df_paths
    df_s = sample_balanced(df_paths, n_per_label_per_model=n_per_label_per_model, seed=seed)

    # 2) BEFORE: pretrained model embeddings
    pre_model, _ = build_resnet(backbone=backbone, pretrained=True)
    pre_model = pre_model.to(device).eval()

    E0, Y0, _ = extract_embeddings(pre_model, df_s, img_size=img_size)
    Z0 = umap_2d(E0, seed=seed, n_neighbors=n_neighbors, min_dist=min_dist)
    plot_2d(Z0, Y0, title=f"{backbone} BEFORE fine-tune (UMAP aggregated)")

    # 3) AFTER: finetuned model embeddings (trained model)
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


