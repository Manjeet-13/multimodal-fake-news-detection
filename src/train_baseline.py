"""Step 3: Train the fusion baseline (image feats + text feats -> MLP -> real/fake).
Run:  python src/train_baseline.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)

FEAT = "data/features"
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)


def load(split):
    img = np.load(os.path.join(FEAT, f"{split}_img.npy"))
    txt = np.load(os.path.join(FEAT, f"{split}_txt.npy"))
    y = np.load(os.path.join(FEAT, f"{split}_y.npy"))
    x = np.concatenate([img, txt], axis=1)
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


Xtr, ytr = load("train")
Xva, yva = load("val")
Xte, yte = load("test")


class Fusion(nn.Module):
    def __init__(self, d_in, n_cls=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_cls),
        )

    def forward(self, x):
        return self.net(x)


model = Fusion(Xtr.shape[1]).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
loss_fn = nn.CrossEntropyLoss()
BS, EPOCHS = 64, 20


@torch.no_grad()
def predict(X):
    model.eval()
    return model(X.to(device)).argmax(1).cpu().numpy()


best_f1 = 0
for ep in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(Xtr))
    total = 0
    for i in range(0, len(Xtr), BS):
        idx = perm[i:i + BS]
        xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)

    val_f1 = f1_score(yva.numpy(), predict(Xva), average="macro")
    print(f"epoch {ep+1:02d} | loss {total/len(Xtr):.4f} | val macro-F1 {val_f1:.4f}")
    if val_f1 > best_f1:
        best_f1 = val_f1
        torch.save(model.state_dict(), "baseline_best.pt")

# final test with the best checkpoint
model.load_state_dict(torch.load("baseline_best.pt"))
pred = predict(Xte)
print("\n=== TEST RESULTS (save these numbers!) ===")
print("Accuracy:", round(accuracy_score(yte.numpy(), pred), 4))
print("Macro-F1:", round(f1_score(yte.numpy(), pred, average="macro"), 4))
print(classification_report(yte.numpy(), pred, digits=4))

ConfusionMatrixDisplay.from_predictions(yte.numpy(), pred)
plt.title("Baseline: CLIP + RoBERTa fusion")
plt.savefig("baseline_confusion_matrix.png", dpi=150, bbox_inches="tight")
print("Saved baseline_confusion_matrix.png")
