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


