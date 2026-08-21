"""
train_lstm.py — BiLSTM Escalation Detection Model
Trains a Bidirectional LSTM on 10-turn acoustic sequences
to detect operator escalation patterns.

Input:
  sequences/X_sequences.npy  — (6022, 10, 24)
  sequences/y_labels.npy     — (6022,)
  sequences/meta.csv         — conversation metadata

Output:
  models/best_bilstm.pt      — best model weights
  results/training_results.csv
  results/confusion_matrix.png
  results/training_curves.png
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (f1_score, accuracy_score, roc_auc_score,
                             confusion_matrix, classification_report)
import matplotlib.pyplot as plt
import os, warnings
warnings.filterwarnings("ignore")
import random

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ── CONFIG ────────────────────────────────────────────────────────────────
SEQ_DIR     = "sequences"
MODEL_DIR   = "models"
RESULT_DIR  = "results"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# Model hyperparameters
INPUT_SIZE   = 24      # features per turn
HIDDEN_SIZE  = 128     # LSTM hidden units
NUM_LAYERS   = 2       # stacked LSTM layers
DROPOUT      = 0.3
BATCH_SIZE   = 64
EPOCHS       = 30
LR           = 0.001
N_FOLDS      = 5       # speaker-independent cross-validation
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {DEVICE}")
print(f"PyTorch version: {torch.__version__}")

# ── LOAD DATA ─────────────────────────────────────────────────────────────
print("\nLoading sequences...")
X = np.load(os.path.join(SEQ_DIR, "X_sequences.npy"))  # (6022, 10, 24)
y = np.load(os.path.join(SEQ_DIR, "y_labels.npy"))     # (6022,)
meta = pd.read_csv(os.path.join(SEQ_DIR, "meta.csv"))

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"Class distribution: {np.bincount(y)}  (0=non-escalating, 1=escalating)")

# Groups for GroupKFold — keep same conversation together
# This ensures no conversation appears in both train and validation
groups = meta["conversation"].values

# ── CLASS WEIGHTS (handle imbalance) ─────────────────────────────────────
n_neg = np.sum(y == 0)
n_pos = np.sum(y == 1)
pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32).to(DEVICE)
print(f"\nClass weight for escalating: {pos_weight.item():.2f}")

# ── DATASET ───────────────────────────────────────────────────────────────
class EscalationDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ── MODEL ─────────────────────────────────────────────────────────────────
class BiLSTM(nn.Module):
    """
    Bidirectional LSTM for escalation trajectory detection.
    Input:  (batch, 10 turns, 24 features)
    Output: (batch, 1) — escalation probability
    """
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super(BiLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            bidirectional = True,       # ← key: reads sequence forwards AND backwards
            dropout = dropout if num_layers > 1 else 0
        )

        # After BiLSTM: hidden_size * 2 (forward + backward)
        self.dropout    = nn.Dropout(dropout)
        self.fc1        = nn.Linear(hidden_size * 2, 64)
        self.relu       = nn.ReLU()
        self.fc2        = nn.Linear(64, 1)

    def forward(self, x):
        # x: (batch, seq_len=10, input_size=24)
        lstm_out, _  = self.lstm(x)
        # lstm_out: (batch, 10, hidden_size*2)
        # Take last time step — captures the full trajectory
        last_step    = lstm_out[:, -1, :]
        out          = self.dropout(last_step)
        out          = self.relu(self.fc1(out))
        out          = self.dropout(out)
        out          = self.fc2(out)           # (batch, 1)
        return out.squeeze(1)                  # (batch,)

# ── TRAINING LOOP ─────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # prevent exploding gradients
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE)
            probs   = torch.sigmoid(model(X_batch)).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(y_batch.numpy())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)
    preds      = (all_probs >= 0.5).astype(int)

    return {
        "f1":       f1_score(all_labels, preds, zero_division=0),
        "accuracy": accuracy_score(all_labels, preds),
        "auc":      roc_auc_score(all_labels, all_probs),
        "preds":    preds,
        "labels":   all_labels,
        "probs":    all_probs,
    }



# ── CROSS-VALIDATION ──────────────────────────────────────────────────────
print(f"\nStarting {N_FOLDS}-fold speaker-independent cross-validation...")
print("="*55)

gkf     = GroupKFold(n_splits=N_FOLDS)
fold_results = []
best_overall_f1 = 0
best_overall_weights = None

all_val_labels, all_val_preds, all_val_probs = [], [], []
train_loss_history = []
val_f1_history     = []

for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
    print(f"\nFold {fold+1}/{N_FOLDS}")
    print(f"  Train: {len(train_idx)} windows | Val: {len(val_idx)} windows")

    # Datasets and loaders
    # ---------- Standardize using TRAIN fold only ----------

    X_train = X[train_idx]
    X_val   = X[val_idx]

    # Flatten (samples × time, features)
    X_train_flat = X_train.reshape(-1, X_train.shape[-1])
    X_val_flat   = X_val.reshape(-1, X_val.shape[-1])

    scaler = StandardScaler()
    X_train_flat = scaler.fit_transform(X_train_flat)
    X_val_flat   = scaler.transform(X_val_flat)

    # Restore sequence shape
    X_train = X_train_flat.reshape(X_train.shape)
    X_val   = X_val_flat.reshape(X_val.shape)

    train_ds = EscalationDataset(X_train, y[train_idx])
    val_ds   = EscalationDataset(X_val, y[val_idx])


    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    # Model, loss, optimiser
    model     = BiLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    best_f1      = 0
    best_weights = None
    fold_train_losses = []
    fold_val_f1s      = []

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch(model, train_dl, optimizer, criterion)
        val_metrics = evaluate(model, val_dl)
        scheduler.step(1 - val_metrics["f1"])

        fold_train_losses.append(train_loss)
        fold_val_f1s.append(val_metrics["f1"])

        # Save best weights for this fold
        if val_metrics["f1"] > best_f1:
            best_f1      = val_metrics["f1"]
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:02d} | Loss: {train_loss:.4f} | "
                  f"F1: {val_metrics['f1']:.4f} | AUC: {val_metrics['auc']:.4f}")

    # Evaluate best model on validation
    model.load_state_dict(best_weights)
    val_metrics = evaluate(model, val_dl)
    if val_metrics["f1"] > best_overall_f1:
        best_overall_f1 = val_metrics["f1"]
        best_overall_weights = {
            k: v.clone()
            for k, v in model.state_dict().items()
        }
    fold_results.append({
        "fold":     fold + 1,
        "f1":       val_metrics["f1"],
        "accuracy": val_metrics["accuracy"],
        "auc":      val_metrics["auc"],
    })

    all_val_labels.extend(val_metrics["labels"])
    all_val_preds.extend(val_metrics["preds"])
    all_val_probs.extend(val_metrics["probs"])
    train_loss_history.append(fold_train_losses)
    val_f1_history.append(fold_val_f1s)

    print(f"  Best F1: {val_metrics['f1']:.4f} | AUC: {val_metrics['auc']:.4f} | Acc: {val_metrics['accuracy']:.4f}")

    

# ── RESULTS ───────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("CROSS-VALIDATION RESULTS")
print("="*55)

results_df = pd.DataFrame(fold_results)
print(results_df.to_string(index=False))
print(f"\nMean F1:       {results_df['f1'].mean():.4f} ± {results_df['f1'].std():.4f}")
print(f"Mean AUC:      {results_df['auc'].mean():.4f} ± {results_df['auc'].std():.4f}")
print(f"Mean Accuracy: {results_df['accuracy'].mean():.4f} ± {results_df['accuracy'].std():.4f}")

# Overall classification report
print("\nOverall Classification Report:")
print(classification_report(all_val_labels, all_val_preds,
                            target_names=["Non-escalating","Escalating"]))

results_df.to_csv(os.path.join(RESULT_DIR, "fold_results.csv"), index=False)

# ── PLOT: Confusion Matrix ────────────────────────────────────────────────
cm = confusion_matrix(all_val_labels, all_val_preds)
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues")
plt.colorbar(im, ax=ax)
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["Non-escalating","Escalating"], fontsize=11)
ax.set_yticklabels(["Non-escalating","Escalating"], fontsize=11)
ax.set_xlabel("Predicted", fontsize=12); ax.set_ylabel("True", fontsize=12)
ax.set_title("Confusion Matrix — All Folds Combined", fontsize=13, fontweight="bold")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                fontsize=16, fontweight="bold",
                color="white" if cm[i,j] > cm.max()/2 else "black")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()
print("\nSaved: results/confusion_matrix.png")

# ── PLOT: Training Curves ─────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

for fold_i, losses in enumerate(train_loss_history):
    ax1.plot(losses, alpha=0.7, label=f"Fold {fold_i+1}")
ax1.set_title("Training Loss per Fold", fontsize=12, fontweight="bold")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("BCE Loss")
ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

for fold_i, f1s in enumerate(val_f1_history):
    ax2.plot(f1s, alpha=0.7, label=f"Fold {fold_i+1}")
ax2.set_title("Validation F1 per Fold", fontsize=12, fontweight="bold")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("F1 Score")
ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

plt.suptitle("BiLSTM Training Curves — Escalation Detection", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "training_curves.png"), dpi=150)
plt.close()
print("Saved: results/training_curves.png")
torch.save(
    best_overall_weights,
    os.path.join(MODEL_DIR, "best_bilstm.pt")
)
print("\n Training complete.")
print(f"   Best model saved: models/best_bilstm.pt")
print(f"   Next step: run train_transformer.py to compare architectures")

# ---------------------------------------------------------
# Save predictions for McNemar test and Error Analysis
# ---------------------------------------------------------

predictions_df = pd.DataFrame({
    "TrueLabel": all_val_labels,
    "Prediction": all_val_preds,
    "Probability": all_val_probs
})

predictions_df.to_csv(
    os.path.join(RESULT_DIR, "bilstm_predictions.csv"),
    index=False
)

print("Saved: results/bilstm_predictions.csv")