"""
extract_psychoacoustic.py  —  Psychoacoustic features (48kHz required)
Extracts: Loudness (LUFS), Roughness (asper), Bark-scale mean
per utterance from a single WAV file.
NOTE: MoSQITo requires sr=48000. Do NOT use this sr for MFCC/pitch.
"""

import librosa
import numpy as np
from mosqito.sq_metrics import loudness_zwtv

def extract_psychoacoustic_features(audio_path, sr=48000):
    """
    Extract psychoacoustic features from one WAV file.
    MUST use sr=48000 — MoSQITo requirement.
    Returns a dict of scalar values.
    """
    # Load at 48kHz — required by MoSQITo
    audio, sr = librosa.load(audio_path, sr=sr)

    # ── Loudness (ITU-R BS.1770 / Zwicker) ───────────────────────────────
    # N        = loudness over time (sone)
    # N_specific = loudness per Bark band over time
    # bark_axis  = Bark frequency axis
    # time_axis  = time axis
    N, N_specific, bark_axis, time_axis = loudness_zwtv(audio, sr)

    loudness_mean = float(np.mean(N))
    loudness_std  = float(np.std(N))

    # ── Bark-scale mean (psychoacoustic frequency representation) ─────────
    # N_specific shape: (bark_bands, time_frames)
    # Mean across time for each Bark band, then overall mean
    bark_mean = float(np.mean(N_specific))

    # ── Roughness (Plomp-Levelt model via MoSQITo) ────────────────────────
    roughness_mean = 0.0
    roughness_std  = 0.0
    try:
        from mosqito.sq_metrics import roughness_dw
        R, R_specific, bark_axis_r, time_axis_r = roughness_dw(audio, sr)
        roughness_mean = float(np.mean(R))
        roughness_std  = float(np.std(R))
    except Exception as e:
        print(f"  [Warning] Roughness extraction failed: {e}")
        print("  Using roughness_mean=0.0 — check MoSQITo version.")

    features = {
        "loudness_mean":   loudness_mean,
        "loudness_std":    loudness_std,
        "bark_mean":       bark_mean,
        "roughness_mean":  roughness_mean,
        "roughness_std":   roughness_std,
    }

    return features


# ── Quick test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    audio_path = r"data/IEMOCAP_full_release_withoutVideos/IEMOCAP_full_release/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav"

    feats = extract_psychoacoustic_features(audio_path)

    print("=" * 50)
    print("Psychoacoustic Features — Single File")
    print("=" * 50)
    for k, v in feats.items():
        print(f"  {k:<20}: {v:.4f}")
