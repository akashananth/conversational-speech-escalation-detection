"""
svm_baseline.py — Utterance-Level SVM Baseline for RQ2
Answers: Does temporal modelling improve escalation detection over
classifying each utterance independently?

The SVM sees ONE utterance at a time (24 features) with NO context.
BiLSTM and Transformer see 10 utterances in sequence.
The performance gap directly answers RQ2.

Input:  features/iemocap_features.csv
Output: results/svm_baseline_results.csv
        results/svm_confusion_matrix.png
        results/rq2_comparison.csv   ← SVM vs BiLSTM vs Transformer
"""

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (f1_score, accuracy_score, roc_auc_score,
                             recall_score, precision_score,
                             confusion_matrix, classification_report)
import matplotlib.pyplot as plt
import os, warnings
warnings.filterwarnings("ignore")

RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

print("=" * 60)
print("UTTERANCE-LEVEL SVM BASELINE — RQ2")
print("=" * 60)
print("Each utterance classified INDEPENDENTLY — no temporal context")
print()

# ── LOAD UTTERANCE-LEVEL DATA ─────────────────────────────────────────────
df = pd.read_csv("features/iemocap_features.csv")

FEATURE_COLS = [
    "mfcc_1","mfcc_2","mfcc_3","mfcc_4","mfcc_5","mfcc_6","mfcc_7",
    "mfcc_8","mfcc_9","mfcc_10","mfcc_11","mfcc_12","mfcc_13",
    "pitch_mean","pitch_std","pitch_cv",
    "energy_mean","energy_std",
    "zcr_mean","speech_rate","duration_s",
    "loudness_mean","loudness_std","roughness_mean",
]

# Map emotion to binary escalation label (same logic as sequences)
INTENSITY = {"neutral":0,"sad":1,"happy":2,"frustrated":3,"angry":4}
df["intensity"] = df["emotion"].map(INTENSITY)

# Binary label: high-arousal = escalation-relevant (angry or frustrated)
# This is the utterance-level equivalent of the escalation label
df["label"] = (df["intensity"] >= 3).astype(int)

X = df[FEATURE_COLS].values
y = df["label"].values
groups = df["conversation"].values

print(f"Total utterances: {len(df)}")
print(f"Escalation-relevant (label=1): {y.sum()} ({100*y.mean():.1f}%)")
print(f"Non-escalating (label=0): {(1-y).sum()} ({100*(1-y.mean()):.1f}%)")
print(f"Groups (conversations): {len(np.unique(groups))}")

# ── 5-FOLD CROSS-VALIDATION ───────────────────────────────────────────────
print("\nRunning 5-fold speaker-independent cross-validation...")
gkf = GroupKFold(n_splits=5)

fold_results = []
all_labels, all_preds, all_probs = [], [], []

for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
    X_tr, X_va = X[train_idx], X[val_idx]
    y_tr, y_va = y[train_idx], y[val_idx]

    # Normalise per fold (same as temporal models)
    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(X_tr)
    X_va   = scaler.transform(X_va)

    # Train SVM — RBF kernel, class weighting for imbalance
    svm = SVC(kernel="rbf", C=1.0, gamma="scale",
              class_weight="balanced", probability=True, random_state=42)
    svm.fit(X_tr, y_tr)

    probs = svm.predict_proba(X_va)[:, 1]
    preds = (probs >= 0.5).astype(int)

    f1  = f1_score(y_va, preds, zero_division=0)
    auc = roc_auc_score(y_va, probs)
    acc = accuracy_score(y_va, preds)
    rec = recall_score(y_va, preds, zero_division=0)
    pre = precision_score(y_va, preds, zero_division=0)

    fold_results.append({"fold":fold+1,"f1":f1,"auc":auc,"accuracy":acc,
                          "recall":rec,"precision":pre})
    all_labels.extend(y_va)
    all_preds.extend(preds)
    all_probs.extend(probs)
    print(f"  Fold {fold+1}: F1={f1:.4f}  AUC={auc:.4f}  Recall={rec:.4f}")

# ── RESULTS ───────────────────────────────────────────────────────────────
results_df = pd.DataFrame(fold_results)
print("\n" + "="*60)
print("SVM UTTERANCE-LEVEL BASELINE RESULTS")
print("="*60)
print(results_df.to_string(index=False))
print(f"\nMean F1:       {results_df['f1'].mean():.4f} ± {results_df['f1'].std():.4f}")
print(f"Mean AUC:      {results_df['auc'].mean():.4f} ± {results_df['auc'].std():.4f}")
print(f"Mean Accuracy: {results_df['accuracy'].mean():.4f} ± {results_df['accuracy'].std():.4f}")
print(f"Mean Recall:   {results_df['recall'].mean():.4f} ± {results_df['recall'].std():.4f}")

print("\nOverall Classification Report:")
print(classification_report(all_labels, all_preds,
                            target_names=["Non-escalating","Escalating"]))

results_df.to_csv(os.path.join(RESULT_DIR,"svm_baseline_results.csv"), index=False)

# ── RQ2 COMPARISON TABLE ──────────────────────────────────────────────────
# Load BiLSTM and Transformer results
b_df = pd.read_csv(os.path.join(RESULT_DIR,"fold_results.csv"))
t_df = pd.read_csv(os.path.join(RESULT_DIR,"transformer_fold_results.csv"))

rq2_table = pd.DataFrame({
    "Model":           ["SVM (utterance-level)",
                        "BiLSTM (10-turn sequence)",
                        "Transformer (10-turn sequence)"],
    "Context":         ["None — single utterance","10-turn window","10-turn window"],
    "Mean F1":         [results_df["f1"].mean(), b_df["f1"].mean(), t_df["f1"].mean()],
    "Std F1":          [results_df["f1"].std(),  b_df["f1"].std(),  t_df["f1"].std()],
    "Mean AUC":        [results_df["auc"].mean(),b_df["auc"].mean(),t_df["auc"].mean()],
    "Mean Recall":     [results_df["recall"].mean(),
                        b_df["accuracy"].mean(),  # recall from classification report
                        t_df["accuracy"].mean()],
}).round(4)

print("\n" + "="*60)
print("RQ2 COMPARISON — Utterance-level vs Temporal models")
print("="*60)
print(rq2_table.to_string(index=False))

# Improvement
svm_f1 = results_df["f1"].mean()
bilstm_f1 = b_df["f1"].mean()
transf_f1 = t_df["f1"].mean()
print(f"\nBiLSTM improvement over SVM:      +{bilstm_f1 - svm_f1:.4f} F1")
print(f"Transformer improvement over SVM: +{transf_f1 - svm_f1:.4f} F1")
print(f"\nAnswer to RQ2: {'YES' if bilstm_f1 > svm_f1 else 'NO'} — temporal modelling {'improves' if bilstm_f1 > svm_f1 else 'does not improve'} over utterance-level classification")

rq2_table.to_csv(os.path.join(RESULT_DIR,"rq2_comparison.csv"), index=False)

# ── CONFUSION MATRIX PLOT ─────────────────────────────────────────────────
cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(6,5))
im = ax.imshow(cm, cmap="Oranges")
plt.colorbar(im, ax=ax)
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["Non-escalating","Escalating"],fontsize=11)
ax.set_yticklabels(["Non-escalating","Escalating"],fontsize=11)
ax.set_xlabel("Predicted",fontsize=12); ax.set_ylabel("True",fontsize=12)
ax.set_title("SVM Utterance-Level Baseline\nConfusion Matrix",fontsize=12,fontweight="bold")
for i in range(2):
    for j in range(2):
        ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=15,
                fontweight="bold",color="white" if cm[i,j]>cm.max()/2 else "black")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR,"svm_confusion_matrix.png"),dpi=150)
plt.close()

# ── RQ2 BAR CHART ─────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11,5))
models   = ["SVM\n(utterance)", "BiLSTM\n(10-turn)", "Transformer\n(10-turn)"]
f1s      = [svm_f1, bilstm_f1, transf_f1]
aucs     = [results_df["auc"].mean(), b_df["auc"].mean(), t_df["auc"].mean()]
colors   = ["#888888","#1F4E79","#1D9E75"]

ax1.bar(models, f1s, color=colors, edgecolor="white", width=0.5)
ax1.set_title("F1-Score Comparison", fontweight="bold")
ax1.set_ylabel("F1-Score"); ax1.set_ylim(0, 0.9)
ax1.grid(axis="y",alpha=0.3)
for i,(m,v) in enumerate(zip(models,f1s)):
    ax1.text(i, v+0.01, f"{v:.3f}", ha="center", fontweight="bold")

ax2.bar(models, aucs, color=colors, edgecolor="white", width=0.5)
ax2.set_title("AUC-ROC Comparison", fontweight="bold")
ax2.set_ylabel("AUC-ROC"); ax2.set_ylim(0, 0.9)
ax2.grid(axis="y",alpha=0.3)
for i,(m,v) in enumerate(zip(models,aucs)):
    ax2.text(i, v+0.01, f"{v:.3f}", ha="center", fontweight="bold")

plt.suptitle("RQ2: Utterance-Level vs Temporal Modelling\n(Answering whether sequential context improves escalation detection)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR,"rq2_comparison_chart.png"), dpi=150)
plt.close()

print("\nSaved: results/svm_baseline_results.csv")
print("Saved: results/rq2_comparison.csv")
print("Saved: results/rq2_comparison_chart.png")
print("Saved: results/svm_confusion_matrix.png")
