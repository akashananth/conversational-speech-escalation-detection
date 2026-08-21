"""
build_features.py  —  Full IEMOCAP Feature Extraction Pipeline
Loops all 5 sessions, all conversations, all utterances.
Reads emotion labels from annotation files.
Saves one row per utterance with all features + metadata to CSV.

Output columns:
  utterance_id, session, conversation, speaker, turn_idx,
  emotion, valence, activation, dominance,
  [13 mfcc_means], pitch_mean, pitch_std, pitch_cv,
  energy_mean, energy_std, zcr_mean, speech_rate, duration_s,
  loudness_mean, loudness_std, bark_mean, roughness_mean
"""

import os
import re
import numpy as np
import pandas as pd
import librosa
from mosqito.sq_metrics import loudness_zwtv

# ── CONFIG ────────────────────────────────────────────────────────────────
IEMOCAP_ROOT = r"data/IEMOCAP_full_release_withoutVideos/IEMOCAP_full_release"
OUTPUT_CSV   = "features/iemocap_features.csv"
SR_STD       = 16000   # standard acoustic features
SR_PSYCHO    = 48000   # psychoacoustic features (MoSQITo requirement)

# Emotions to keep (map merged categories)
KEEP_EMOTIONS = {"ang": "angry", "hap": "happy", "exc": "happy",
                 "sad": "sad",   "neu": "neutral", "fru": "frustrated"}

os.makedirs("features", exist_ok=True)

# ── HELPERS ───────────────────────────────────────────────────────────────

def parse_label_file(label_path):
    """
    Parse IEMOCAP EmoEvaluation .txt file.
    Returns dict: {utterance_id: {emotion, valence, activation, dominance}}
    """
    labels = {}
    with open(label_path, "r") as f:
        for line in f:
            # Lines starting with [ contain utterance info
            if not line.startswith("["):
                continue
            # Format: [start - end] Ses01F_impro01_F000 emotion [v, a, d]
            parts = line.strip().split("\t")
            if len(parts) < 4:
                continue
            utt_id  = parts[1].strip()
            emotion = parts[2].strip().lower()
            # Parse VAD scores
            vad_str = parts[3].strip().strip("[]")
            try:
                vad = [float(x.strip()) for x in vad_str.split(",")]
                valence, activation, dominance = vad[0], vad[1], vad[2]
            except Exception:
                valence, activation, dominance = 0.0, 0.0, 0.0

            if emotion in KEEP_EMOTIONS:
                labels[utt_id] = {
                    "emotion":    KEEP_EMOTIONS[emotion],
                    "valence":    valence,
                    "activation": activation,
                    "dominance":  dominance,
                }
    return labels


def extract_standard(audio_path):
    """Standard acoustic features at 16kHz."""
    audio, sr = librosa.load(audio_path, sr=SR_STD)
    duration  = len(audio) / sr

    # MFCCs
    mfcc      = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    mfcc_means = np.mean(mfcc, axis=1)

    # Pitch
    f0, voiced_flag, _ = librosa.pyin(audio, fmin=75, fmax=400, sr=sr)
    voiced_f0  = f0[voiced_flag] if voiced_flag is not None else np.array([])
    pitch_mean = float(np.nanmean(voiced_f0)) if len(voiced_f0) > 0 else 0.0
    pitch_std  = float(np.nanstd(voiced_f0))  if len(voiced_f0) > 0 else 0.0
    pitch_cv   = float(pitch_std / pitch_mean) if pitch_mean > 0 else 0.0

    # Energy
    rms        = librosa.feature.rms(y=audio)[0]
    energy_mean = float(np.mean(rms))
    energy_std  = float(np.std(rms))

    # ZCR
    zcr_mean   = float(np.mean(librosa.feature.zero_crossing_rate(y=audio)[0]))

    # Speech rate proxy
    threshold  = 0.5 * np.max(rms) if np.max(rms) > 0 else 1e-6
    peaks      = np.sum(np.diff((rms > threshold).astype(int)) > 0)
    speech_rate = float(peaks / duration) if duration > 0 else 0.0

    feats = {**{f"mfcc_{i+1}": float(mfcc_means[i]) for i in range(13)},
             "pitch_mean": pitch_mean, "pitch_std": pitch_std, "pitch_cv": pitch_cv,
             "energy_mean": energy_mean, "energy_std": energy_std,
             "zcr_mean": zcr_mean, "speech_rate": speech_rate,
             "duration_s": float(duration)}
    return feats


def extract_psychoacoustic(audio_path):
    """Psychoacoustic features at 48kHz (MoSQITo requirement)."""
    audio, sr = librosa.load(audio_path, sr=SR_PSYCHO)

    try:
        N, N_specific, _, _ = loudness_zwtv(audio, sr)
        loudness_mean = float(np.mean(N))
        loudness_std  = float(np.std(N))
        bark_mean     = float(np.mean(N_specific))
    except Exception as e:
        print(f"    [Loudness error] {e}")
        loudness_mean, loudness_std, bark_mean = 0.0, 0.0, 0.0

    roughness_mean = 0.0
    try:
        from mosqito.sq_metrics import roughness_dw
        R, _, _, _ = roughness_dw(audio, sr)
        roughness_mean = float(np.mean(R))
    except Exception:
        pass  # roughness silently skipped if unavailable

    return {"loudness_mean": loudness_mean, "loudness_std": loudness_std,
            "bark_mean": bark_mean, "roughness_mean": roughness_mean}


# ── MAIN PIPELINE ─────────────────────────────────────────────────────────

def run():
    all_rows = []
    sessions = [f"Session{i}" for i in range(1, 6)]

    for session in sessions:
        print(f"\n{'='*60}")
        print(f"Starting {session}")
        print(f"{'='*60}")

        session_path = os.path.join(IEMOCAP_ROOT, session)
        wav_root = os.path.join(session_path, "sentences", "wav")
        label_root = os.path.join(session_path, "dialog", "EmoEvaluation")

        if not os.path.exists(wav_root):
            print(f"[Skip] {wav_root} not found")
            continue

        session_start_count = len(all_rows)

        # Loop through conversations
        for conv_name in sorted(os.listdir(wav_root)):
            conv_path = os.path.join(wav_root, conv_name)
            label_file = os.path.join(label_root, conv_name + ".txt")

            if not os.path.isdir(conv_path):
                continue

            labels = {}
            if os.path.exists(label_file):
                labels = parse_label_file(label_file)

            wav_files = sorted([
                f for f in os.listdir(conv_path)
                if f.endswith(".wav")
            ])

            for turn_idx, wav_file in enumerate(wav_files):

                utt_id = wav_file.replace(".wav", "")
                wav_path = os.path.join(conv_path, wav_file)

                if utt_id not in labels:
                    continue

                label_info = labels[utt_id]
                speaker = "F" if "_F" in utt_id else "M"

                try:
                    std_feats = extract_standard(wav_path)
                    psycho_feats = extract_psychoacoustic(wav_path)

                except Exception as e:
                    print(f"[Error] {utt_id}: {e}")
                    continue

                row = {
                    "utterance_id": utt_id,
                    "session": session,
                    "conversation": conv_name,
                    "speaker": speaker,
                    "turn_idx": turn_idx,
                    **label_info,
                    **std_feats,
                    **psycho_feats,
                }

                all_rows.append(row)

                # Save checkpoint every 100 utterances
                if len(all_rows) % 100 == 0:
                    pd.DataFrame(all_rows).to_csv(
                        OUTPUT_CSV,
                        index=False
                    )

                    print(
                        f"[Checkpoint] Saved {len(all_rows)} utterances"
                    )

        # Session summary
        session_count = len(all_rows) - session_start_count

        print(f"\n[{session}] Completed")
        print(f"Utterances processed: {session_count}")

        pd.DataFrame(all_rows).to_csv(
            OUTPUT_CSV,
            index=False
        )

        print(f"[Session Save] {session} saved")

    if not all_rows:
        print("[Error] No rows collected.")
        return

    df = pd.DataFrame(all_rows)

    df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    print(f"Total utterances: {len(df)}")
    print("\nEmotion distribution:")
    print(df["emotion"].value_counts())

if __name__ == "__main__":
    run()
