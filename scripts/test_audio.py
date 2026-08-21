import librosa
import os

# Audio file path
audio_path = r"data/IEMOCAP_full_release_withoutVideos/IEMOCAP_full_release/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav"

# Load audio
audio, sr = librosa.load(audio_path, sr=16000)

print("="*40)
print("Audio loaded successfully")
print("="*40)

print("Sample rate:", sr)
print("Audio length:", len(audio))

print("\nFirst 10 waveform values:")
print(audio[:10])