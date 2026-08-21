"""
ablation_study.py — Feature Ablation Study
Tests four feature configurations to prove each group adds value.

Configurations:
  A — MFCCs only (13 features)         ← pure standard baseline
  B — Standard acoustic (21 features)  ← MFCCs + pitch + energy + ZCR + rate
  C — Psychoacoustic only (3 features) ← loudness + roughness only
  D — Full hybrid (24 features)        ← your complete pipeline

Uses Transformer (best model) with identical hyperparameters.
Same 5-fold GroupKFold splits for fair comparison.

Output:
  results/ablation_results.csv
  results/ablation_comparison.png     ← bar chart for thesis
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import math
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
import matplotlib.pyplot as plt
import os, warnings, random
warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

SEQ_DIR    = "sequences"
RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

BATCH_SIZE = 64
EPOCHS     = 50
LR         = 0.001
N_FOLDS    = 5
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}\n")

# ── LOAD ──────────────────────────────────────────────────────────────────
X    = np.load(os.path.join(SEQ_DIR, "X_sequences.npy"))  # (6022, 10, 24)
y    = np.load(os.path.join(SEQ_DIR, "y_labels.npy"))
meta = pd.read_csv(os.path.join(SEQ_DIR, "meta.csv"))
groups = meta["conversation"].values

# Feature column order (same as build_sequences.py)
ALL_FEATURES = [
    "mfcc_1","mfcc_2","mfcc_3","mfcc_4","mfcc_5","mfcc_6","mfcc_7",
    "mfcc_8","mfcc_9","mfcc_10","mfcc_11","mfcc_12","mfcc_13",  # 0-12
    "pitch_mean","pitch_std","pitch_cv",                          # 13-15
    "energy_mean","energy_std",                                   # 16-17
    "zcr_mean","speech_rate","duration_s",                        # 18-20
    "loudness_mean","loudness_std","roughness_mean",              # 21-23
]

# ── ABLATION CONFIGURATIONS ───────────────────────────────────────────────
CONFIGS = {
    "A — MFCCs only": list(range(0, 13)),
    "B — Standard acoustic": list(range(0, 21)),
    "C — Psychoacoustic only": list(range(21, 24)),
    "D — Full hybrid (yours)": list(range(0, 24)),
}

n_neg = np.sum(y == 0); n_pos = np.sum(y == 1)
pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32).to(DEVICE)

# ── DATASET ───────────────────────────────────────────────────────────────
class EscalationDataset(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]

# ── POSITIONAL ENCODING ───────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=50, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])

# ── TRANSFORMER ───────────────────────────────────────────────────────────
class AblationTransformer(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        d_model = max(16, (input_size // 4) * 4)  # ensure divisible by 4
        if d_model < 16: d_model = 16
        self.proj    = nn.Linear(input_size, 64)
        self.pos_enc = PositionalEncoding(64, dropout=0.1)
        enc_layer    = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128,
            dropout=0.3, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.dropout = nn.Dropout(0.3)
        self.fc1     = nn.Linear(64, 32)
        self.relu    = nn.ReLU()
        self.fc2     = nn.Linear(32, 1)

    def forward(self, x):
        x = self.proj(x)
        x = self.pos_enc(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x.squeeze(1)

def run_config(X_subset, config_name):
    gkf   = GroupKFold(n_splits=N_FOLDS)
    f1s, aucs, recs = [], [], []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_subset, y, groups)):
        X_tr, X_va = X_subset[tr_idx], X_subset[va_idx]
        sc   = StandardScaler()
        X_tr = sc.fit_transform(X_tr.reshape(-1, X_tr.shape[-1])).reshape(X_tr.shape)
        X_va = sc.transform(X_va.reshape(-1, X_va.shape[-1])).reshape(X_va.shape)

        tr_dl = DataLoader(EscalationDataset(X_tr, y[tr_idx]), BATCH_SIZE, shuffle=True)
        va_dl = DataLoader(EscalationDataset(X_va, y[va_idx]), BATCH_SIZE, shuffle=False)

        model     = AblationTransformer(X_subset.shape[-1]).to(DEVICE)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

        best_f1 = 0
        best_w = None

        patience = 5
        counter = 0

        for epoch in range(EPOCHS):
            model.train()
            for Xb, yb in tr_dl:
                Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(Xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            # validate
            model.eval()
            probs, labs = [], []
            with torch.no_grad():
                for Xb, yb in va_dl:
                    p = torch.sigmoid(model(Xb.to(DEVICE))).cpu().numpy()
                    probs.extend(p); labs.extend(yb.numpy())
            probs = np.array(probs); labs = np.array(labs)
            preds = (probs >= 0.5).astype(int)
            vf1 = f1_score(labs, preds, zero_division=0)
            scheduler.step(1 - vf1)
            if vf1 > best_f1:
                best_f1 = vf1
                best_w = {k: v.clone() for k, v in model.state_dict().items()}
                counter = 0
            else:
                counter += 1

            if counter >= patience:
                print(f"    Early stopping at epoch {epoch+1}")
                break

        model.load_state_dict(best_w)
        model.eval()
        probs, labs = [], []
        with torch.no_grad():
            for Xb, yb in va_dl:
                p = torch.sigmoid(model(Xb.to(DEVICE))).cpu().numpy()
                probs.extend(p); labs.extend(yb.numpy())
        probs = np.array(probs); labs = np.array(labs)
        preds = (probs >= 0.5).astype(int)

        from sklearn.metrics import recall_score
        f1s.append(f1_score(labs, preds, zero_division=0))
        aucs.append(roc_auc_score(labs, probs))
        recs.append(recall_score(labs, preds, pos_label=1, zero_division=0))

        print(f"  Fold {fold+1}: F1={f1s[-1]:.4f}  AUC={aucs[-1]:.4f}  Recall={recs[-1]:.4f}")

    return {
        "config":      config_name,
        "n_features":  X_subset.shape[-1],
        "mean_f1":     np.mean(f1s),
        "std_f1":      np.std(f1s),
        "mean_auc":    np.mean(aucs),
        "std_auc":     np.std(aucs),
        "mean_recall": np.mean(recs),
    }

# ── RUN ALL CONFIGS ───────────────────────────────────────────────────────
all_results = []
for name, feat_idx in CONFIGS.items():
    print(f"\n{'='*55}")
    print(f"Config: {name}  ({len(feat_idx)} features)")
    print(f"{'='*55}")
    print("\nFeatures used:")
    for idx in feat_idx:
        print("   ", ALL_FEATURES[idx])
    X_sub = X[:, :, feat_idx]
    res   = run_config(X_sub, name)
    all_results.append(res)
    print(f"  → Mean F1={res['mean_f1']:.4f}  AUC={res['mean_auc']:.4f}  Recall={res['mean_recall']:.4f}")

# ── SAVE RESULTS ──────────────────────────────────────────────────────────
results_df = pd.DataFrame(all_results)
results_df.to_csv(os.path.join(RESULT_DIR, "ablation_results.csv"), index=False)

print("\n" + "="*55)
print("ABLATION STUDY RESULTS")
print("="*55)
print(results_df[["config","n_features","mean_f1","std_f1","mean_auc","mean_recall"]].to_string(index=False))

# ── PLOT ──────────────────────────────────────────────────────────────────
configs  = [r["config"].split("—")[0].strip() for r in all_results]
f1_means = [r["mean_f1"]  for r in all_results]
f1_stds  = [r["std_f1"]   for r in all_results]
auc_means= [r["mean_auc"] for r in all_results]
rec_means= [r["mean_recall"] for r in all_results]

colors = ["#888888", "#185FA5", "#EF9F27", "#1D9E75"]
x      = np.arange(len(configs))
w      = 0.25

fig, ax = plt.subplots(figsize=(13, 6))
bars1 = ax.bar(x - w, f1_means,  w, yerr=f1_stds, label="F1",      color=[c+"CC" for c in colors], capsize=5)
bars2 = ax.bar(x,     auc_means, w,                label="AUC",     color=colors, capsize=5)
bars3 = ax.bar(x + w, rec_means, w,                label="Recall",  color=[c+"88" for c in colors], capsize=5)

for bar in list(bars1) + list(bars2) + list(bars3):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.01, f"{h:.3f}",
            ha="center", va="bottom", fontsize=8, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(configs, fontsize=11)
ax.set_ylabel("Score", fontsize=12)
ax.set_ylim(0, 1.0)
ax.set_title("Ablation Study — Feature Configuration Comparison\n(Transformer, 5-fold CV)",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=10); ax.grid(axis="y", alpha=0.3)
ax.axvline(2.5, color="black", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "ablation_comparison.png"), dpi=150)
plt.close()
print("\nSaved: results/ablation_comparison.png")

# ── KEY FINDINGS ──────────────────────────────────────────────────────────
print("\n" + "="*55)
print("KEY FINDINGS FOR THESIS")
print("="*55)
full = next(r for r in all_results if "Full" in r["config"])
mfcc = next(r for r in all_results if "MFCC" in r["config"])
std  = next(r for r in all_results if "Standard" in r["config"])
psyc = next(r for r in all_results if "Psycho" in r["config"])

print(f"Adding psychoacoustic to standard: F1 {std['mean_f1']:.4f} → {full['mean_f1']:.4f} "
      f"(+{(full['mean_f1']-std['mean_f1']):.4f})")
print(f"Adding standard to MFCCs only:     F1 {mfcc['mean_f1']:.4f} → {std['mean_f1']:.4f} "
      f"(+{(std['mean_f1']-mfcc['mean_f1']):.4f})")
print(f"Psychoacoustic alone:              F1 {psyc['mean_f1']:.4f} AUC {psyc['mean_auc']:.4f}")
print(f"\nFull hybrid vs MFCCs only:  +{(full['mean_f1']-mfcc['mean_f1']):.4f} F1  "
      f"+{(full['mean_auc']-mfcc['mean_auc']):.4f} AUC")
print("\nAblation complete. Next: run llm_interpretation.py")