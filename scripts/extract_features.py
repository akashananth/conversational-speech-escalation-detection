"""
extract_features.py  —  Standard acoustic features (16kHz)
Extracts: MFCCs (13), Pitch (F0), Energy (RMS), ZCR, Speech Rate
per utterance from a single WAV file.
"""

import librosa
import numpy as np

def extract_standard_features(audio_path, sr=16000):
    """
    Extract standard acoustic features from one WAV file.
    Returns a dict of scalar values (mean/std per feature).
    """
    audio, sr = librosa.load(audio_path, sr=sr)
    duration = len(audio) / sr  # seconds

    # ── MFCCs (13 coefficients) ──────────────────────────────────────────
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    mfcc_means = np.mean(mfcc, axis=1)   # shape: (13,)
    mfcc_stds  = np.std(mfcc, axis=1)    # shape: (13,)

    # ── Pitch (F0) ───────────────────────────────────────────────────────
    # fmin/fmax appropriate for human speech
    f0, voiced_flag, _ = librosa.pyin(audio, fmin=75, fmax=400, sr=sr)
    voiced_f0 = f0[voiced_flag]          # keep only voiced frames
    pitch_mean = np.nanmean(voiced_f0) if len(voiced_f0) > 0 else 0.0
    pitch_std  = np.nanstd(voiced_f0)  if len(voiced_f0) > 0 else 0.0
    # Coefficient of variation — key for escalation threshold
    pitch_cv   = (pitch_std / pitch_mean) if pitch_mean > 0 else 0.0

    # ── Energy (RMS) ─────────────────────────────────────────────────────
    rms = librosa.feature.rms(y=audio)[0]
    energy_mean = np.mean(rms)
    energy_std  = np.std(rms)

    # ── Zero Crossing Rate ───────────────────────────────────────────────
    zcr = librosa.feature.zero_crossing_rate(y=audio)[0]
    zcr_mean = np.mean(zcr)

    # ── Speech Rate (approx: syllable-like energy peaks per second) ──────
    # Simple proxy: number of RMS peaks above 50% of max / duration
    threshold = 0.5 * np.max(rms)
    peaks = np.sum(np.diff((rms > threshold).astype(int)) > 0)
    speech_rate = peaks / duration if duration > 0 else 0.0

    features = {
        # 13 MFCC means
        **{f"mfcc_{i+1}_mean": mfcc_means[i] for i in range(13)},
        # Pitch
        "pitch_mean": pitch_mean,
        "pitch_std":  pitch_std,
        "pitch_cv":   pitch_cv,       # ← escalation threshold uses this
        # Energy
        "energy_mean": energy_mean,
        "energy_std":  energy_std,
        # ZCR
        "zcr_mean":    zcr_mean,
        # Speech rate
        "speech_rate": speech_rate,
        # Duration
        "duration_s":  duration,
    }

    return features


# ── Quick test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    audio_path = r"data/IEMOCAP_full_release_withoutVideos/IEMOCAP_full_release/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav"

    feats = extract_standard_features(audio_path)

    print("=" * 50)
    print("Standard Acoustic Features — Single File")
    print("=" * 50)
    for k, v in feats.items():
        print(f"  {k:<20}: {v:.4f}")
