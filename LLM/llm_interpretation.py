"""
llm_interpretation.py — LLM Interpretation Layer
Novel Contribution 3: Converts detected escalation patterns into
plain-language supervisor alerts using Llama 3 via Ollama (free).

SETUP FIRST:
  1. Download Ollama: https://ollama.com
  2. Run in terminal: ollama pull llama3
  3. Start server:    ollama serve
  4. Then run:        python llm_interpretation.py

Input:
  sequences/meta.csv           — window metadata
  sequences/X_sequences.npy   — feature sequences
  sequences/y_labels.npy      — true labels
  results/transformer_predictions.csv  — model predictions

Output:
  results/llm_explanations.csv      — all generated explanations
  results/llm_evaluation.csv        — human evaluation template
  results/llm_examples.txt          — readable examples for thesis
"""

import numpy as np
import pandas as pd
import requests
import json
import os
import time

# ── CONFIG ────────────────────────────────────────────────────────────────
# ------------------------------------------------------------------
# Project directories (independent of current working directory)
# ------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

SEQ_DIR = os.path.join(PROJECT_DIR, "sequences")
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3"          # free via Ollama
N_EXAMPLES = 50                # number of windows to explain
SLEEP_SEC  = 0.5               # pause between API calls

os.makedirs(RESULT_DIR, exist_ok=True)

# Feature names in order (matches build_sequences.py)
FEATURE_NAMES = [
    "mfcc_1","mfcc_2","mfcc_3","mfcc_4","mfcc_5","mfcc_6","mfcc_7",
    "mfcc_8","mfcc_9","mfcc_10","mfcc_11","mfcc_12","mfcc_13",
    "pitch_mean","pitch_std","pitch_cv",
    "energy_mean","energy_std",
    "zcr_mean","speech_rate","duration_s",
    "loudness_mean","loudness_std","roughness_mean",
]

# ── LOAD DATA ─────────────────────────────────────────────────────────────
print("Loading data...")
X    = np.load(os.path.join(SEQ_DIR, "X_sequences.npy"))
y    = np.load(os.path.join(SEQ_DIR, "y_labels.npy"))
meta = pd.read_csv(os.path.join(SEQ_DIR, "meta.csv"))

# Load model predictions
pred_path = os.path.join(RESULT_DIR, "transformer_predictions.csv")
if os.path.exists(pred_path):
    preds_df = pd.read_csv(pred_path)
    predicted = preds_df["predicted_label"].values
    probs     = preds_df["probability"].values
    print(f"Loaded {len(predicted)} predictions from Transformer")
else:
    # Fall back to true labels if predictions not available
    predicted = y.copy()
    probs     = y.astype(float)
    print("No predictions file found — using true labels")

# ── CHECK OLLAMA ──────────────────────────────────────────────────────────
def check_ollama():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        return r.status_code == 200
    except:
        return False

if not check_ollama():
    print("\n" + "="*55)
    print("ERROR: Ollama is not running.")
    print("="*55)
    print("To fix:")
    print("  1. Download Ollama from https://ollama.com")
    print("  2. Open a new terminal and run: ollama serve")
    print("  3. In another terminal run:    ollama pull llama3")
    print("  4. Then re-run this script")
    print("\nFalling back to RULE-BASED explanations for now...")
    USE_LLM = False
else:
    print(f"Ollama running. Using model: {MODEL_NAME}")
    USE_LLM = True

# ── FEATURE SUMMARY ───────────────────────────────────────────────────────
def summarise_window(X_window, emotion_seq, first_intensity, second_intensity):
    """
    Convert raw feature array + metadata into structured text
    that the LLM can reason about.
    """
    # Compute trajectory statistics
    pitch_cv_vals   = X_window[:, FEATURE_NAMES.index("pitch_cv")]
    loudness_vals   = X_window[:, FEATURE_NAMES.index("loudness_mean")]
    energy_vals     = X_window[:, FEATURE_NAMES.index("energy_mean")]
    roughness_vals  = X_window[:, FEATURE_NAMES.index("roughness_mean")]
    speech_rate_vals= X_window[:, FEATURE_NAMES.index("speech_rate")]

    # First vs second half trends
    def trend(vals):
        h1, h2 = vals[:5].mean(), vals[5:].mean()
        diff = h2 - h1
        if diff > 0.1:   return "rising"
        elif diff < -0.1: return "falling"
        else:             return "stable"

    return {
        "emotion_sequence":     emotion_seq,
        "first_half_intensity": round(float(first_intensity), 2),
        "second_half_intensity":round(float(second_intensity), 2),
        "pitch_cv_trend":       trend(pitch_cv_vals),
        "pitch_cv_mean":        round(float(pitch_cv_vals.mean()), 3),
        "loudness_trend":       trend(loudness_vals),
        "loudness_mean":        round(float(loudness_vals.mean()), 3),
        "energy_trend":         trend(energy_vals),
        "roughness_trend":      trend(roughness_vals),
        "speech_rate_trend":    trend(speech_rate_vals),
    }

# ── PROMPT BUILDER ────────────────────────────────────────────────────────
SYSTEM_PROMPT = """
You are an AI assistant helping explain predictions from a trained Transformer model for a Master's thesis on speech-based escalation detection.

The user will always provide all required acoustic evidence.

Your task is to explain the model prediction.

Rules:
- Use ONLY the supplied evidence.
- Never ask for additional information.
- Never request acoustic evidence.
- Never invent feature values or trends.
- If a feature is marked rising, describe it as rising.
- If a feature is marked stable, describe it as stable.
- If a feature is marked falling, describe it as falling.
- Do not mention features that are not listed.
- Write exactly 2–3 sentences.
- Write for a non-technical control-room supervisor.
"""

def build_prompt(summary, is_escalating, confidence):
    emotions = summary["emotion_sequence"].replace(">", " → ")
    status = "ESCALATING" if is_escalating else "NON-ESCALATING"

    prompt = f"""
    Prediction:
    {status}

    Confidence:
    {confidence:.0%}

    Acoustic evidence

    Emotion sequence:
    {emotions}

    Emotional intensity:
    First half = {summary['first_half_intensity']}/4
    Second half = {summary['second_half_intensity']}/4

    Pitch variability:
    {summary['pitch_cv_trend']}

    Perceived loudness:
    {summary['loudness_trend']}

    Vocal energy:
    {summary['energy_trend']}

    Vocal roughness:
    {summary['roughness_trend']}

    Speech rate:
    {summary['speech_rate_trend']}

    Explain why the Transformer predicted {status}.

    Do not repeat the input.
    Do not ask for more information.
    Respond with only the explanation.
    """

# ── LLM CALL ─────────────────────────────────────────────────────────────
def call_llm(prompt):
    """Call Ollama Llama3 API."""
    payload = {
        "model":  MODEL_NAME,
        "prompt": f"<|system|>\n{SYSTEM_PROMPT}\n<|user|>\n{prompt}\n<|assistant|>",
        "stream": False,
        "options": {
                "temperature": 0.2,
                "num_predict": 120,
                "stop": [
                    "User:",
                    "Assistant:",
                    "Human:"
                ]
        }
    }
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=60)
        if r.status_code == 200:
            return r.json().get("response", "").strip()
        else:
            return f"[API error {r.status_code}]"
    except Exception as e:
        return f"[Connection error: {e}]"

# ── RULE-BASED FALLBACK ───────────────────────────────────────────────────
def rule_based_explanation(summary, is_escalating):
    """Used when Ollama is not available."""
    emotions = summary["emotion_sequence"].replace(">", " → ")
    i1, i2  = summary["first_half_intensity"], summary["second_half_intensity"]

    if is_escalating:
        return (
            f"Operator vocal patterns indicate escalating stress across this 10-turn window. "
            f"Emotional intensity increased from {i1}/4 to {i2}/4, with {summary['pitch_cv_trend']} "
            f"pitch variability and {summary['loudness_trend']} perceived loudness "
            f"({summary['loudness_mean']:.1f} sone). "
            f"The pattern [{emotions}] is consistent with rising operational pressure. "
            f"Supervisor awareness is recommended."
        )
    else:
        return (
            f"Operator vocal patterns remain within normal bounds across this 10-turn window. "
            f"Emotional intensity was stable ({i1}/4 to {i2}/4), "
            f"with {summary['pitch_cv_trend']} pitch variability and "
            f"{summary['loudness_trend']} loudness levels. "
            f"No escalation risk detected at this time."
        )

# ── SAMPLE SELECTION ──────────────────────────────────────────────────────
# Select balanced sample: 25 escalating (TP + FP) + 25 non-escalating
esc_idx     = np.where((y == 1) & (predicted == 1))[0]  # true positives
non_esc_idx = np.where((y == 0) & (predicted == 0))[0]  # true negatives
fp_idx      = np.where((y == 0) & (predicted == 1))[0]  # false positives
fn_idx      = np.where((y == 1) & (predicted == 0))[0]  # false negatives

np.random.seed(42)
selected_esc     = np.random.choice(esc_idx,     min(15, len(esc_idx)),     replace=False)
selected_non     = np.random.choice(non_esc_idx, min(20, len(non_esc_idx)), replace=False)
selected_fp      = np.random.choice(fp_idx,      min(8,  len(fp_idx)),      replace=False)
selected_fn      = np.random.choice(fn_idx,      min(7,  len(fn_idx)),      replace=False)

all_selected = np.concatenate([selected_esc, selected_non, selected_fp, selected_fn])
print(f"\nGenerating explanations for {len(all_selected)} windows...")
print(f"  True positives (escalating, correctly detected): {len(selected_esc)}")
print(f"  True negatives (calm, correctly passed):         {len(selected_non)}")
print(f"  False positives (calm, flagged as escalating):   {len(selected_fp)}")
print(f"  False negatives (escalating, missed):            {len(selected_fn)}")

# ── GENERATE EXPLANATIONS ─────────────────────────────────────────────────
rows = []
examples_text = []

for i, idx in enumerate(all_selected):
    row_meta = meta.iloc[idx]
    X_window = X[idx]
    true_label = int(y[idx])
    pred_label = int(predicted[idx])
    confidence = float(probs[idx]) if pred_label == 1 else 1 - float(probs[idx])

    summary = summarise_window(
        X_window,
        str(row_meta["emotion_seq"]),
        float(row_meta["first_half_intensity"]),
        float(row_meta["second_half_intensity"])
    )

    # Generate explanation
    if USE_LLM:
        prompt      = build_prompt(summary, bool(pred_label), confidence)
        explanation = call_llm(prompt)
        if (
            "please provide" in explanation.lower()
            or "acoustic evidence" in explanation.lower()
            or "i'm ready" in explanation.lower()
        ):
            explanation = rule_based_explanation(summary, bool(pred_label))
        time.sleep(SLEEP_SEC)
    else:
        explanation = rule_based_explanation(summary, bool(pred_label))

    # Classify window type
    if true_label == 1 and pred_label == 1:   window_type = "True Positive"
    elif true_label == 0 and pred_label == 0: window_type = "True Negative"
    elif true_label == 0 and pred_label == 1: window_type = "False Positive"
    else:                                      window_type = "False Negative"

    rows.append({
        "window_idx":        idx,
        "conversation":      row_meta["conversation"],
        "emotion_seq":       row_meta["emotion_seq"],
        "true_label":        true_label,
        "predicted_label":   pred_label,
        "confidence":        round(confidence, 4),
        "window_type":       window_type,
        "first_intensity":   row_meta["first_half_intensity"],
        "second_intensity":  row_meta["second_half_intensity"],
        "pitch_cv_trend":    summary["pitch_cv_trend"],
        "loudness_trend":    summary["loudness_trend"],
        "explanation":       explanation,
        "method":            "llama3" if USE_LLM else "rule_based",
    })

    # Print progress
    if (i + 1) % 10 == 0:
        print(f"  Generated {i+1}/{len(all_selected)} explanations")

# ── SAVE RESULTS ──────────────────────────────────────────────────────────
results_df = pd.DataFrame(rows)
results_df.to_csv(os.path.join(RESULT_DIR, "llm_explanations.csv"), index=False)
print(f"\nSaved {len(results_df)} explanations to results/llm_explanations.csv")

# ── HUMAN EVALUATION TEMPLATE ─────────────────────────────────────────────
# Randomly select 20 for human raters to score
eval_sample = results_df.sample(min(20, len(results_df)), random_state=42)
eval_df = eval_sample[["window_idx","window_type","emotion_seq","explanation"]].copy()
eval_df["rater_faithfulness"]  = ""   # 1-5: does the text match the acoustic pattern?
eval_df["rater_clarity"]       = ""   # 1-5: is it understandable to a non-expert?
eval_df["rater_usefulness"]    = ""   # 1-5: would a supervisor act on this?
eval_df["rater_comments"]      = ""
excel_path = os.path.join(RESULT_DIR, "llm_evaluation_template.xlsx")

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    eval_df.to_excel(writer, index=False, sheet_name="Evaluation")

    worksheet = writer.sheets["Evaluation"]

    # Wrap explanation column
    from openpyxl.styles import Alignment

    for row in worksheet.iter_rows():
        row[3].alignment = Alignment(wrap_text=True)

    worksheet.column_dimensions["A"].width = 12
    worksheet.column_dimensions["B"].width = 18
    worksheet.column_dimensions["C"].width = 50
    worksheet.column_dimensions["D"].width = 80
    worksheet.column_dimensions["E"].width = 15
    worksheet.column_dimensions["F"].width = 15
    worksheet.column_dimensions["G"].width = 15
    worksheet.column_dimensions["H"].width = 35

print(f"Saved human evaluation template: {excel_path}")
print("  → Send this to two raters. They fill in the score columns (1-5).")

# ── READABLE EXAMPLES ─────────────────────────────────────────────────────
with open(
    os.path.join(RESULT_DIR, "llm_examples.txt"),
    "w",
    encoding="utf-8"
) as f:
    f.write("LLM INTERPRETATION LAYER — EXAMPLE OUTPUTS\n")
    f.write("="*60 + "\n\n")

    for wtype in ["True Positive", "True Negative", "False Positive", "False Negative"]:
        subset = results_df[results_df["window_type"] == wtype]
        if len(subset) == 0:
            continue
        example = subset.iloc[0]
        f.write(f"EXAMPLE: {wtype}\n")
        f.write("-"*40 + "\n")
        f.write(f"Conversation:    {example['conversation']}\n")
        f.write(f"Emotion sequence:{example['emotion_seq']}\n")
        f.write(f"Intensity:       {example['first_intensity']} → {example['second_intensity']}\n")
        f.write(f"True label:      {'ESCALATING' if example['true_label'] else 'NOT ESCALATING'}\n")
        f.write(f"Predicted:       {'ESCALATING' if example['predicted_label'] else 'NOT ESCALATING'}\n")
        f.write(f"Confidence:      {example['confidence']:.0%}\n")
        f.write(f"\nGenerated explanation:\n{example['explanation']}\n")
        f.write("\n" + "="*60 + "\n\n")

print(f"Saved readable examples: results/llm_examples.txt")

# ── SUMMARY ───────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("LLM INTERPRETATION LAYER COMPLETE")
print("="*55)
print(f"Total explanations generated: {len(results_df)}")
print(f"Method used: {'Llama 3 via Ollama' if USE_LLM else 'Rule-based fallback'}")
print(f"\nBreakdown:")
print(results_df["window_type"].value_counts().to_string())
print(f"\nNext steps:")
print("  1. Open results/llm_evaluation_template.csv")
print("  2. Send to 2 human raters to score faithfulness/clarity/usefulness (1-5)")
print("  3. Run: python compute_krippendorff.py to get inter-rater agreement")
print("  4. Run: python cross_domain_validation.py for ATCOSIM evaluation")