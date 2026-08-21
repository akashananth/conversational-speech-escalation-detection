"""
eda.py — Exploratory Data Analysis on iemocap_features.csv
Produces plots showing how features differ across emotions.
Run this before any modelling to verify your features carry signal.

Output: saves plots to eda_plots/ folder
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

# ── CONFIG ────────────────────────────────────────────────────────────────
CSV_PATH   = "features/iemocap_features.csv"
PLOT_DIR   = "eda_plots"
os.makedirs(PLOT_DIR, exist_ok=True)

EMOTION_COLORS = {
    "angry":      "#E24B4A",
    "frustrated": "#EF9F27",
    "happy":      "#1D9E75",
    "neutral":    "#888888",
    "sad":        "#185FA5",
}

# ── LOAD ──────────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)

print(f"Total utterances   : {len(df)}")
print(f"Total columns      : {len(df.columns)}")
print(f"Sessions           : {df['session'].nunique()}")
print(f"Conversations      : {df['conversation'].nunique()}")
print(f"Speakers           : {df['speaker'].nunique()}")
print(f"Emotion classes    : {df['emotion'].nunique()}")

print("\nEmotion Distribution:")
print(df["emotion"].value_counts())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

emotions   = sorted(df["emotion"].unique())
feat_cols  = [c for c in df.columns if c not in
              ["utterance_id","session","conversation","speaker",
               "turn_idx","emotion","valence","activation","dominance"]]

# ── PLOT 1: Feature means per emotion (overview bar chart) ────────────────
key_features = ["pitch_mean", "pitch_cv", "energy_mean",
                "loudness_mean", "roughness_mean", "bark_mean",
                "speech_rate", "zcr_mean"]

fig, axes = plt.subplots(2, 4, figsize=(16, 7))
fig.suptitle("Key Feature Means by Emotion", fontsize=14, fontweight="bold", y=1.01)
axes = axes.flatten()

for idx, feat in enumerate(key_features):
    means = [df[df["emotion"] == e][feat].mean() for e in emotions]
    colors = [EMOTION_COLORS[e] for e in emotions]
    axes[idx].bar(emotions, means, color=colors, edgecolor="white", linewidth=0.5)
    axes[idx].set_title(feat.replace("_", " ").title(), fontsize=11, fontweight="bold")
    axes[idx].set_ylabel("Mean value", fontsize=9)
    axes[idx].tick_params(axis='x', rotation=30, labelsize=8)
    axes[idx].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/01_feature_means_by_emotion.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 01_feature_means_by_emotion.png")

# ── PLOT 2: Box plots for escalation-relevant features ────────────────────
escalation_feats = ["pitch_cv", "loudness_mean", "roughness_mean", "energy_mean"]

fig, axes = plt.subplots(1, 4, figsize=(16, 5))
fig.suptitle("Escalation-Relevant Features by Emotion (Box Plots)", fontsize=13, fontweight="bold")

for idx, feat in enumerate(escalation_feats):
    data_by_emotion = [df[df["emotion"] == e][feat].values for e in emotions]
    bp = axes[idx].boxplot(data_by_emotion, patch_artist=True, notch=False,
                           showfliers=False, labels=emotions)
    for patch, e in zip(bp["boxes"], emotions):
        patch.set_facecolor(EMOTION_COLORS[e])
        patch.set_alpha(0.7)
    axes[idx].set_title(feat.replace("_", " ").title(), fontsize=11, fontweight="bold")
    axes[idx].tick_params(axis='x', rotation=30, labelsize=8)
    axes[idx].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/02_boxplots_escalation_features.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 02_boxplots_escalation_features.png")

# ── PLOT 3: Emotion distribution ──────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
counts = df["emotion"].value_counts()
bars   = ax.bar(counts.index, counts.values,
                color=[EMOTION_COLORS[e] for e in counts.index],
                edgecolor="white", linewidth=0.5)
for bar, count in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
            str(count), ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_title("Emotion Class Distribution", fontsize=13, fontweight="bold")
ax.set_xlabel("Emotion", fontsize=11)
ax.set_ylabel("Number of utterances", fontsize=11)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/03_emotion_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 03_emotion_distribution.png")

# ── PLOT 3B: VAD Distributions ─────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(15,5))

for ax, feature in zip(
    axes,
    ["valence","activation","dominance"]
):
    ax.hist(df[feature], bins=25)
    ax.set_title(feature.title())

plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/03b_vad_distribution.png", dpi=150)
plt.close()

print("Saved: 03b_vad_distribution.png")

# Speaker Distribution

plt.figure(figsize=(5,4))

df["speaker"].value_counts().plot(
    kind="bar"
)

plt.title("Speaker Distribution")
plt.ylabel("Utterances")

plt.tight_layout()

plt.savefig(
    f"{PLOT_DIR}/03c_speaker_distribution.png",
    dpi=150
)

plt.close()

# ── PLOT 4: Pitch CV by session and emotion ───────────────────────────────
fig, axes = plt.subplots(1, 5, figsize=(18, 5), sharey=True)
fig.suptitle("Pitch Coefficient of Variation by Session (Escalation Key Feature)", fontsize=12, fontweight="bold")

for idx, session in enumerate(sorted(df["session"].unique())):
    sess_df = df[df["session"] == session]
    data    = [sess_df[sess_df["emotion"] == e]["pitch_cv"].values for e in emotions]
    bp      = axes[idx].boxplot(data, patch_artist=True, notch=False,
                                showfliers=False, labels=emotions)
    for patch, e in zip(bp["boxes"], emotions):
        patch.set_facecolor(EMOTION_COLORS[e])
        patch.set_alpha(0.7)
    axes[idx].set_title(session, fontsize=10, fontweight="bold")
    axes[idx].tick_params(axis='x', rotation=40, labelsize=7)
    axes[idx].grid(axis='y', alpha=0.3)
    if idx == 0:
        axes[idx].set_ylabel("Pitch CV", fontsize=10)

plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/04_pitch_cv_by_session.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 04_pitch_cv_by_session.png")

# ── PLOT 5: Correlation heatmap of key features ───────────────────────────
fig, ax = plt.subplots(figsize=(10, 8))
corr_feats = ["pitch_mean","pitch_cv","energy_mean","loudness_mean",
              "roughness_mean","bark_mean","speech_rate","zcr_mean",
              "mfcc_1","mfcc_2","mfcc_3"]
corr = df[corr_feats].corr()

im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_feats)))
ax.set_yticks(range(len(corr_feats)))
ax.set_xticklabels([f.replace("_"," ") for f in corr_feats], rotation=45, ha="right", fontsize=9)
ax.set_yticklabels([f.replace("_"," ") for f in corr_feats], fontsize=9)
plt.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")

for i in range(len(corr_feats)):
    for j in range(len(corr_feats)):
        ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center", va="center",
                fontsize=7, color="white" if abs(corr.values[i,j]) > 0.6 else "black")

plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/05_feature_correlation.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 05_feature_correlation.png")

# ── TEXT SUMMARY ──────────────────────────────────────────────────────────
print("\n" + "="*55)
print("SUMMARY — Key findings from your data")
print("="*55)

for feat in ["pitch_cv", "loudness_mean", "roughness_mean", "energy_mean"]:
    print(f"\n{feat.upper()}:")
    for e in emotions:
        m = df[df["emotion"]==e][feat].mean()
        print(f"  {e:<12}: {m:.4f}")


print("\nFeature Statistics")

print(
    df[
        [
            "pitch_mean",
            "pitch_cv",
            "energy_mean",
            "loudness_mean",
            "roughness_mean",
            "bark_mean"
        ]
    ].describe()
)
print("\nAll EDA plots saved to eda_plots/ folder")
print("Next step: run build_sequences.py to create 10-turn windows")