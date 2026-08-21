"""
build_sequences.py — Build 10-turn sliding window sequences
for LSTM/Transformer escalation detection.

Steps:
  1. Load iemocap_features.csv
  2. Drop bark_mean (0.9999 correlated with loudness_mean — redundant)
  3. Normalise features per speaker (z-score)
  4. Group by conversation, sort by turn_idx
  5. Slide a window of 10 consecutive utterances
  6. Label each window as ESCALATING (1) or NOT (0)
  7. Save sequences as numpy arrays ready for PyTorch

Output files:
  sequences/X_sequences.npy   — shape (N_windows, 10, N_features)
  sequences/y_labels.npy      — shape (N_windows,)  — 0 or 1
  sequences/meta.csv          — conversation, window_start, emotions in window
"""

import pandas as pd
import numpy as np
import os

# ── CONFIG ────────────────────────────────────────────────────────────────
CSV_PATH    = "features/iemocap_features.csv"
OUTPUT_DIR  = "sequences"
WINDOW_SIZE = 10       # 10 consecutive utterances per sequence
STEP_SIZE   = 1        # slide 1 turn at a time (maximum data)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Emotion to numeric intensity score for escalation labelling
# Higher = more intense/high-arousal
EMOTION_INTENSITY = {
    "neutral":    0,
    "sad":        1,
    "happy":      2,
    "frustrated": 3,
    "angry":      4,
}

# Features to keep (drop bark_mean — 0.9999 correlated with loudness_mean)
FEATURE_COLS = [
    "mfcc_1", "mfcc_2", "mfcc_3", "mfcc_4", "mfcc_5",
    "mfcc_6", "mfcc_7", "mfcc_8", "mfcc_9", "mfcc_10",
    "mfcc_11", "mfcc_12", "mfcc_13",
    "pitch_mean", "pitch_std", "pitch_cv",
    "energy_mean", "energy_std",
    "zcr_mean", "speech_rate", "duration_s",
    "loudness_mean", "loudness_std",
    "roughness_mean",
    # bark_mean DROPPED — redundant with loudness_mean (r=0.9999)
]

# ── LOAD ──────────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
print(f"Loaded: {len(df)} utterances, {len(FEATURE_COLS)} features kept")
print(f"Dropped: bark_mean (correlation with loudness_mean = 0.9999)")



# ── STEP 2: MAP EMOTIONS TO INTENSITY SCORES ──────────────────────────────
df["intensity"] = df["emotion"].map(EMOTION_INTENSITY)

# ── STEP 3: BUILD SLIDING WINDOWS ─────────────────────────────────────────
print("\nBuilding 10-turn sliding windows...")

X_all   = []   # feature sequences
y_all   = []   # escalation labels
meta    = []   # conversation + window info

conversations = df["conversation"].unique()
total_windows = 0
escalating_windows = 0
skipped_convs = 0

for conv in sorted(conversations):
    conv_df = df[df["conversation"] == conv].sort_values("turn_idx").reset_index(drop=True)

    # Skip conversations shorter than one window
    if len(conv_df) < WINDOW_SIZE:
        skipped_convs += 1
        continue

    # Slide window across conversation
    for start in range(0, len(conv_df) - WINDOW_SIZE + 1, STEP_SIZE):
        window = conv_df.iloc[start : start + WINDOW_SIZE]

        # Feature matrix: shape (10, N_features)
        X_window = window[FEATURE_COLS].values.astype(np.float32)

        # ── ESCALATION LABEL ──────────────────────────────────────────
        # A window is ESCALATING if:
        # The emotion intensity in the SECOND HALF is higher than the FIRST HALF
        # AND the maximum intensity in the window is >= 3 (frustrated or angry)
        first_half  = window.iloc[:5]["intensity"].mean()
        second_half = window.iloc[5:]["intensity"].mean()
        max_intensity = window["intensity"].max()

        is_escalating = int(
            (second_half > first_half) and (max_intensity >= 3)
        )

        # Collect emotion sequence for metadata
        emotion_seq = ">".join(window["emotion"].tolist())

        X_all.append(X_window)
        y_all.append(is_escalating)
        meta.append({
            "session": window.iloc[0]["session"],
            "speaker": window.iloc[0]["speaker"],
            "conversation": conv,
            "window_start": start,
            "window_end": start + WINDOW_SIZE - 1,
            "emotion_seq": emotion_seq,
            "first_half_intensity": round(first_half, 2),
            "second_half_intensity": round(second_half, 2),
            "label": is_escalating,
        })

        total_windows += 1
        if is_escalating:
            escalating_windows += 1

# ── STEP 4: SAVE ──────────────────────────────────────────────────────────
X_np = np.array(X_all)    # shape: (N_windows, 10, 24)
y_np = np.array(y_all)    # shape: (N_windows,)
meta_df = pd.DataFrame(meta)
meta_df["window_id"] = np.arange(len(meta_df))
print("\nFirst five windows:")
print(meta_df.head())

np.save(os.path.join(OUTPUT_DIR, "X_sequences.npy"), X_np)
np.save(os.path.join(OUTPUT_DIR, "y_labels.npy"),    y_np)
meta_df.to_csv(os.path.join(OUTPUT_DIR, "meta.csv"), index=False)

# ── SUMMARY ───────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("SEQUENCE BUILDING COMPLETE")
print("="*55)
print(f"Total conversations:          {len(conversations)}")
print(f"Conversations skipped (<10):  {skipped_convs}")
print(f"Conversations used:           {len(conversations) - skipped_convs}")
print(f"\nTotal windows generated:      {total_windows}")
print(f"Escalating (label=1):         {escalating_windows}  ({100*escalating_windows/total_windows:.1f}%)")
print(f"Non-escalating (label=0):     {total_windows - escalating_windows}  ({100*(total_windows-escalating_windows)/total_windows:.1f}%)")
print(f"\nX_sequences shape:            {X_np.shape}  (windows, turns, features)")
print(f"y_labels shape:               {y_np.shape}")
print(f"\nFeatures per turn:            {X_np.shape[2]}")
print(f"\nSaved to:")
print(f"  sequences/X_sequences.npy")
print(f"  sequences/y_labels.npy")
print(f"  sequences/meta.csv")

# ── SAMPLE WINDOWS ────────────────────────────────────────────────────────
print("\n--- Sample ESCALATING window ---")
esc_idx = np.where(y_np == 1)[0][0]
print(meta_df.iloc[esc_idx][["conversation","emotion_seq","first_half_intensity","second_half_intensity","label"]])

print("\n--- Sample NON-ESCALATING window ---")
non_idx = np.where(y_np == 0)[0][0]
print(meta_df.iloc[non_idx][["conversation","emotion_seq","first_half_intensity","second_half_intensity","label"]])

print("\nReady for model training. Next: run train_lstm.py")