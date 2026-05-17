from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
import shap
from collections import Counter
from data_loader import load_windows
from model_cnn import BeamCNN
from config import (
    CONT_FEATURES, CAT_FEATURES,
    EPOCHS, BATCH_SIZE, LR, TRAIN_FRAC, TopN
)

def acc_top1(logits, targets):
    preds = torch.argmax(logits, dim=1)
    return (preds == targets).float().mean().item()


def acc_topk(logits, targets, k=3):
    topk = torch.topk(logits, k=k, dim=1).indices
    return topk.eq(targets.view(-1, 1)).any(dim=1).float().mean().item()


# SHAP Analysis
def run_shap(model, Xc_tr, Xcat_tr, Xc_te, Xcat_te):
    model.eval()
    n_cont = Xc_tr.shape[-1]
    T      = Xc_tr.shape[1]
    all_features = CONT_FEATURES + CAT_FEATURES

    X_train_flat = np.concatenate([Xc_tr, Xcat_tr.astype(np.float32)], 
                                  axis=-1)[:, -1, :]
    X_test_flat  = np.concatenate([Xc_te, Xcat_te.astype(np.float32)], 
                                  axis=-1)[:, -1, :]

    def predict_fn(X):
        X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(1).repeat(1, T, 1)
        x_cont = X_tensor[:, :, :n_cont]
        x_cat  = X_tensor[:, :, n_cont:].long()
        with torch.no_grad():
            logits = model(x_cont, x_cat)
        return torch.softmax(logits, dim=1).max(dim=1).values.numpy()


    print("Running SHAP")
    explainer   = shap.KernelExplainer(predict_fn, 
                                       shap.kmeans(X_train_flat, 50))
    shap_values = explainer.shap_values(X_test_flat[:100],
                                        nsamples=200)

    shap_per_feat = np.abs(shap_values).mean(axis=0)
    top_idx   = np.argsort(shap_per_feat)[::-1][:10]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(range(10), shap_per_feat[top_idx], color=['#2563EB' if i < n_cont else '#F59E0B' for i in top_idx])
    ax.set_yticks(range(10))
    ax.set_yticklabels([all_features[i] for i in top_idx], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Mean |SHAP value|')
    ax.set_title('Top 10 Feature Importances (SHAP)')
    plt.tight_layout()
    plt.savefig('shap_CNN_top10.png', dpi=150)
    plt.show()

    return shap_values, shap_per_feat, all_features

def make_loader(Xc, Xcat, y, shuffle):
    dataset = TensorDataset(
        torch.tensor(Xc, dtype=torch.float32),
        torch.tensor(Xcat, dtype=torch.long),
        torch.tensor(y, dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


def normalise_continuous(X_tr, X_va, X_te):
    flat = X_tr.reshape(-1, X_tr.shape[-1])
    mean = flat.mean(axis=0)
    std  = np.where(flat.std(axis=0) < 1e-6, 1.0, flat.std(axis=0))

    return (
        (X_tr - mean) / std,
        (X_va - mean) / std,
        (X_te - mean) / std,
    )

X_cont, X_cat, y_raw, cat_maps = load_windows()
y_raw = y_raw.astype(int)

beam_counts   = Counter(y_raw)
allowed_beams = [b for b, _ in beam_counts.most_common(TopN)]

mask = np.isin(y_raw, allowed_beams)
X_cont, X_cat, y_raw = X_cont[mask], X_cat[mask], y_raw[mask]

print(f"Samples after filtering: {len(y_raw)}")
print("Selected beams:", sorted(allowed_beams))

unique_beams = sorted(allowed_beams)
beam_to_idx  = {b: i for i, b in enumerate(unique_beams)}
y = np.array([beam_to_idx[b] for b in y_raw], dtype=np.int64)

print("Num classes:", len(unique_beams))

idx = np.arange(len(y))

idx_tr, idx_tmp = train_test_split(
    idx,
    test_size=1 - TRAIN_FRAC,
    stratify=y,
)

idx_va, idx_te = train_test_split(
    idx_tmp,
    test_size=0.5,
    stratify=y[idx_tmp],
)

Xc_tr, Xcat_tr, y_tr = X_cont[idx_tr], X_cat[idx_tr], y[idx_tr]
Xc_va, Xcat_va, y_va = X_cont[idx_va], X_cat[idx_va], y[idx_va]
Xc_te, Xcat_te, y_te = X_cont[idx_te], X_cat[idx_te], y[idx_te]

print(f"Train {len(y_tr)} | Val {len(y_va)} | Test {len(y_te)}")

Xc_tr, Xc_va, Xc_te = normalise_continuous(Xc_tr, Xc_va, Xc_te)

cat_cardinalities = [
    max(cat_maps.get(c, {}).values(), default=0) + 1
    for c in CAT_FEATURES
]

model = BeamCNN(
    num_cont=len(CONT_FEATURES),
    num_cat=len(CAT_FEATURES),
    cat_cardinalities=cat_cardinalities,
    emb_dim=6,
    num_classes=len(unique_beams),
)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=LR, weight_decay=1e-3
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=5
)

train_dl = make_loader(Xc_tr, Xcat_tr, y_tr, shuffle=True)
val_dl   = make_loader(Xc_va, Xcat_va, y_va, shuffle=False)
test_dl  = make_loader(Xc_te, Xcat_te, y_te, shuffle=False)

best_val_loss = float("inf")
patience      = 10
no_improve    = 0

for epoch in range(EPOCHS):
    model.train()
    tr_loss = tr_acc1 = tr_acc3 = 0.0

    for xcont, xcat, yb in train_dl:
        optimizer.zero_grad()
        logits = model(xcont, xcat)
        loss   = F.cross_entropy(logits, yb)
        loss.backward()
        optimizer.step()

        tr_loss += loss.item()
        tr_acc1 += acc_top1(logits, yb)
        tr_acc3 += acc_topk(logits, yb)

    tr_loss /= len(train_dl)
    tr_acc1 /= len(train_dl)
    tr_acc3 /= len(train_dl)

    model.eval()
    va_loss = va_acc1 = va_acc3 = 0.0

    with torch.no_grad():
        for xcont, xcat, yb in val_dl:
            logits = model(xcont, xcat)
            loss   = F.cross_entropy(logits, yb)

            va_loss += loss.item()
            va_acc1 += acc_top1(logits, yb)
            va_acc3 += acc_topk(logits, yb)

    va_loss /= len(val_dl)
    va_acc1 /= len(val_dl)
    va_acc3 /= len(val_dl)

    scheduler.step(va_loss)

    if va_loss < best_val_loss:
        best_val_loss = va_loss
        torch.save(
            {
                "epoch": epoch + 1,
                "val_loss": va_loss,
                "model_state": model.state_dict(),
            },
            "best_cnn.pt"
        )

    print(
        f"Epoch {epoch+1:02d} | "
        f"Train {tr_loss:.4f} Acc {tr_acc1:.3f} Top3 {tr_acc3:.3f} | "
        f"Val {va_loss:.4f} Acc {va_acc1:.3f} Top3 {va_acc3:.3f}"
    )

checkpoint = torch.load("best_cnn.pt")
model.load_state_dict(checkpoint["model_state"])
model.eval()

te_loss = te_acc1 = te_acc3 = 0.0

with torch.no_grad():
    for xcont, xcat, yb in test_dl:
        logits = model(xcont, xcat)
        loss   = F.cross_entropy(logits, yb)

        te_loss += loss.item()
        te_acc1 += acc_top1(logits, yb)
        te_acc3 += acc_topk(logits, yb)

te_loss /= len(test_dl)
te_acc1 /= len(test_dl)
te_acc3 /= len(test_dl)

print(f"\nTest | Loss {te_loss:.4f} Acc {te_acc1:.3f} Top3 {te_acc3:.3f}")

# SHAP Analysis
model.load_state_dict(torch.load('best_cnn.pt')
                      ['model_state'])
model.eval()

run_shap(model, Xc_tr, Xcat_tr, Xc_te, Xcat_te)


