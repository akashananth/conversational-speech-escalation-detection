"""
train_transformer.py — Transformer Escalation Detection Model
Trains a Transformer encoder on 10-turn acoustic sequences.
Results are compared directly against BiLSTM (train_lstm.py).

Same data, same splits, same evaluation — fair comparison.

Input:
  sequences/X_sequences.npy
  sequences/y_labels.npy
  sequences/meta.csv

Output:
  models/best_transformer.pt
  results/transformer_fold_results.csv
  results/transformer_confusion_matrix.png
  results/transformer_training_curves.png
  results/model_comparison.csv        ← BiLSTM vs Transformer side by side
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import math
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (f1_score, accuracy_score, roc_auc_score,
                             confusion_matrix, classification_report)
import matplotlib.pyplot as plt
import os, warnings, random
warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ── CONFIG ────────────────────────────────────────────────────────────────
SEQ_DIR    = "sequences"
MODEL_DIR  = "models"
RESULT_DIR = "results"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

INPUT_SIZE  = 24
D_MODEL     = 64       # transformer embedding dimension
N_HEADS     = 4        # attention heads (D_MODEL must be divisible by N_HEADS)
N_LAYERS    = 2        # transformer encoder layers
DIM_FF      = 128      # feedforward dimension inside transformer
DROPOUT     = 0.3
BATCH_SIZE  = 64
EPOCHS      = 30
LR          = 0.001
N_FOLDS     = 5
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {DEVICE}")
print(f"PyTorch: {torch.__version__}")

# ── LOAD DATA ─────────────────────────────────────────────────────────────
print("\nLoading sequences...")
X     = np.load(os.path.join(SEQ_DIR, "X_sequences.npy"))
y     = np.load(os.path.join(SEQ_DIR, "y_labels.npy"))
meta  = pd.read_csv(os.path.join(SEQ_DIR, "meta.csv"))
groups = meta["conversation"].values

print(f"X shape: {X.shape} | Labels: {np.bincount(y)}")

n_neg = np.sum(y == 0); n_pos = np.sum(y == 1)
pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32).to(DEVICE)
print(f"Class weight (escalating): {pos_weight.item():.2f}")

# ── DATASET ───────────────────────────────────────────────────────────────
class EscalationDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

# ── TRANSFORMER MODEL ─────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    """
    Adds position information to the input so the Transformer
    knows the ORDER of turns (turn 1 vs turn 10 matters).
    Without this, a Transformer treats all turns as a bag.
    """
    def __init__(self, d_model, max_len=50, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe = pe.unsqueeze(0)               # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class EscalationTransformer(nn.Module):
    """
    Transformer encoder for escalation trajectory detection.
    Input:  (batch, 10 turns, 24 features)
    Output: (batch,) — escalation probability (logit)

    Key difference from BiLSTM:
    - Attention mechanism looks at ALL turns simultaneously
    - Can capture non-local patterns (e.g. turn 1 vs turn 9)
    - BiLSTM processes sequentially (left to right + right to left)
    """
    def __init__(self, input_size, d_model, n_heads, n_layers, dim_ff, dropout):
        super().__init__()

        # Project raw 24 features into d_model dimensions
        self.input_proj = nn.Linear(input_size, d_model)

        # Positional encoding — tells the model which turn is which
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model    = d_model,
            nhead      = n_heads,
            dim_feedforward = dim_ff,
            dropout    = dropout,
            batch_first = True         # (batch, seq, features) format
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.fc1     = nn.Linear(d_model, 32)
        self.relu    = nn.ReLU()
        self.fc2     = nn.Linear(32, 1)

    def forward(self, x):
        # x: (batch, 10, 24)
        x = self.input_proj(x)         # (batch, 10, d_model)
        x = self.pos_enc(x)            # add positional info
        x = self.transformer(x)        # (batch, 10, d_model)
        # Mean pooling across all turns (uses full sequence, not just last)
        x = x.mean(dim=1)             # (batch, d_model)
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)               # (batch, 1)
        return x.squeeze(1)           # (batch,)

# ── TRAIN / EVAL FUNCTIONS ────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X_b)
        loss   = criterion(logits, y_b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader):
    model.eval()
    probs_all, labels_all = [], []
    with torch.no_grad():
        for X_b, y_b in loader:
            p = torch.sigmoid(model(X_b.to(DEVICE))).cpu().numpy()
            probs_all.extend(p)
            labels_all.extend(y_b.numpy())
    probs_all  = np.array(probs_all)
    labels_all = np.array(labels_all)
    preds      = (probs_all >= 0.5).astype(int)
    return {
        "f1":       f1_score(labels_all, preds, zero_division=0),
        "accuracy": accuracy_score(labels_all, preds),
        "auc":      roc_auc_score(labels_all, probs_all),
        "preds":    preds,
        "labels":   labels_all,
        "probs":    probs_all,
    }

# ── CROSS-VALIDATION ──────────────────────────────────────────────────────
print(f"\nStarting {N_FOLDS}-fold cross-validation — Transformer...")
print("="*55)

gkf  = GroupKFold(n_splits=N_FOLDS)
fold_results = []
best_overall_f1 = 0
best_overall_weights = None
all_val_labels, all_val_preds, all_val_probs = [], [], []
train_loss_history, val_f1_history = [], []

for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
    print(f"\nFold {fold+1}/{N_FOLDS}")
    print(f"  Train: {len(train_idx)} | Val: {len(val_idx)}")

    X_train, X_val = X[train_idx], X[val_idx]
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
    X_val   = scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)

    train_dl = DataLoader(EscalationDataset(X_train, y[train_idx]),
                          batch_size=BATCH_SIZE, shuffle=True)
    val_dl   = DataLoader(EscalationDataset(X_val, y[val_idx]),
                          batch_size=BATCH_SIZE, shuffle=False)

    model     = EscalationTransformer(INPUT_SIZE, D_MODEL, N_HEADS, N_LAYERS, DIM_FF, DROPOUT).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    best_f1, best_weights = 0, None
    fold_losses, fold_f1s = [], []

    for epoch in range(EPOCHS):
        loss = train_one_epoch(model, train_dl, optimizer, criterion)
        m    = evaluate(model, val_dl)
        scheduler.step(1 - m["f1"])
        fold_losses.append(loss)
        fold_f1s.append(m["f1"])

        if m["f1"] > best_f1:
            best_f1      = m["f1"]
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:02d} | Loss: {loss:.4f} | "
                  f"F1: {m['f1']:.4f} | AUC: {m['auc']:.4f}")

    model.load_state_dict(best_weights)
    m = evaluate(model, val_dl)

    if m["f1"] > best_overall_f1:
        best_overall_f1 = m["f1"]
        best_overall_weights = {
            k: v.clone()
            for k, v in model.state_dict().items()
        }

    # Save the scaler corresponding to the best model
    best_scaler = scaler

    fold_results.append({"fold": fold+1, "f1": m["f1"],
                         "accuracy": m["accuracy"], "auc": m["auc"]})
    all_val_labels.extend(m["labels"])
    all_val_preds.extend(m["preds"])
    all_val_probs.extend(m["probs"])
    train_loss_history.append(fold_losses)
    val_f1_history.append(fold_f1s)

    print(f"  Best F1: {m['f1']:.4f} | AUC: {m['auc']:.4f} | Acc: {m['accuracy']:.4f}")

# ── RESULTS ───────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("TRANSFORMER CROSS-VALIDATION RESULTS")
print("="*55)

results_df = pd.DataFrame(fold_results)
print(results_df.to_string(index=False))
print(f"\nMean F1:       {results_df['f1'].mean():.4f} ± {results_df['f1'].std():.4f}")
print(f"Mean AUC:      {results_df['auc'].mean():.4f} ± {results_df['auc'].std():.4f}")
print(f"Mean Accuracy: {results_df['accuracy'].mean():.4f} ± {results_df['accuracy'].std():.4f}")

print("\nOverall Classification Report:")
print(classification_report(all_val_labels, all_val_preds,
                            target_names=["Non-escalating","Escalating"]))

results_df.to_csv(os.path.join(RESULT_DIR, "transformer_fold_results.csv"), index=False)
prediction_df = pd.DataFrame({
    "true_label": all_val_labels,
    "predicted": all_val_preds,
    "probability": all_val_probs
})

prediction_df.to_csv(
    os.path.join(RESULT_DIR, "transformer_predictions.csv"),
    index=False
)
torch.save(best_overall_weights, os.path.join(MODEL_DIR, "best_transformer.pt"))

joblib.dump(
    best_scaler,
    os.path.join(MODEL_DIR, "transformer_scaler.pkl")
)
# ── MODEL COMPARISON ──────────────────────────────────────────────────────
bilstm_results_path = os.path.join(RESULT_DIR, "fold_results.csv")
if os.path.exists(bilstm_results_path):
    bilstm_df = pd.read_csv(bilstm_results_path)
    comparison = pd.DataFrame({
        "Model":    ["BiLSTM", "Transformer"],
        "Mean F1":  [bilstm_df["f1"].mean(),  results_df["f1"].mean()],
        "Std F1":   [bilstm_df["f1"].std(),   results_df["f1"].std()],
        "Mean AUC": [bilstm_df["auc"].mean(), results_df["auc"].mean()],
        "Std AUC":  [bilstm_df["auc"].std(),  results_df["auc"].std()],
        "Mean Acc": [bilstm_df["accuracy"].mean(), results_df["accuracy"].mean()],
    }).round(4)

    print("\n" + "="*55)
    print("MODEL COMPARISON — BiLSTM vs Transformer")
    print("="*55)
    print(comparison.to_string(index=False))

    winner_f1  = "BiLSTM" if bilstm_df["f1"].mean() > results_df["f1"].mean() else "Transformer"
    winner_auc = "BiLSTM" if bilstm_df["auc"].mean() > results_df["auc"].mean() else "Transformer"
    print(f"\nBetter F1:  {winner_f1}")
    print(f"Better AUC: {winner_auc}")

    comparison.to_csv(os.path.join(RESULT_DIR, "model_comparison.csv"), index=False)

    # Comparison bar chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    models = ["BiLSTM", "Transformer"]
    f1s  = [bilstm_df["f1"].mean(),  results_df["f1"].mean()]
    aucs = [bilstm_df["auc"].mean(), results_df["auc"].mean()]
    f1_err  = [bilstm_df["f1"].std(),  results_df["f1"].std()]
    auc_err = [bilstm_df["auc"].std(), results_df["auc"].std()]

    colors = ["#1F4E79", "#1D9E75"]
    ax1.bar(models, f1s, yerr=f1_err, color=colors, capsize=6,
            edgecolor="white", width=0.5)
    ax1.set_title("Mean F1 Score (± std)", fontweight="bold")
    ax1.set_ylabel("F1 Score"); ax1.set_ylim(0, 1); ax1.grid(axis="y", alpha=0.3)
    for i, (v, e) in enumerate(zip(f1s, f1_err)):
        ax1.text(i, v + e + 0.02, f"{v:.3f}", ha="center", fontweight="bold")

    ax2.bar(models, aucs, yerr=auc_err, color=colors, capsize=6,
            edgecolor="white", width=0.5)
    ax2.set_title("Mean AUC-ROC (± std)", fontweight="bold")
    ax2.set_ylabel("AUC"); ax2.set_ylim(0, 1); ax2.grid(axis="y", alpha=0.3)
    for i, (v, e) in enumerate(zip(aucs, auc_err)):
        ax2.text(i, v + e + 0.02, f"{v:.3f}", ha="center", fontweight="bold")

    plt.suptitle("BiLSTM vs Transformer — Escalation Detection", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, "model_comparison.png"), dpi=150)
    plt.close()
    print("Saved: results/model_comparison.png")

# ── PLOTS ─────────────────────────────────────────────────────────────────
cm = confusion_matrix(all_val_labels, all_val_preds)
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Greens")
plt.colorbar(im, ax=ax)
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["Non-escalating","Escalating"], fontsize=11)
ax.set_yticklabels(["Non-escalating","Escalating"], fontsize=11)
ax.set_xlabel("Predicted", fontsize=12); ax.set_ylabel("True", fontsize=12)
ax.set_title("Transformer Confusion Matrix — All Folds", fontsize=13, fontweight="bold")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i,j]), ha="center", va="center", fontsize=16,
                fontweight="bold", color="white" if cm[i,j] > cm.max()/2 else "black")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "transformer_confusion_matrix.png"), dpi=150)
plt.close()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
for i, l in enumerate(train_loss_history):
    ax1.plot(l, alpha=0.7, label=f"Fold {i+1}")
ax1.set_title("Training Loss per Fold", fontweight="bold")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("BCE Loss")
ax1.legend(fontsize=8); ax1.grid(alpha=0.3)
for i, f in enumerate(val_f1_history):
    ax2.plot(f, alpha=0.7, label=f"Fold {i+1}")
ax2.set_title("Validation F1 per Fold", fontweight="bold")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("F1 Score")
ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
plt.suptitle("Transformer Training Curves — Escalation Detection", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "transformer_training_curves.png"), dpi=150)
plt.close()

print("\n Transformer training complete.")
print("   Saved: models/best_transformer.pt")
print("   Saved: results/model_comparison.png")
print("   Next step: run ablation_study.py to test feature importance")