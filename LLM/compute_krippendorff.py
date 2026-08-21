"""
compute_krippendorff.py — Inter-Rater Agreement for LLM Explanations
Run this AFTER two raters have filled in llm_evaluation_template.csv

Usage:
  1. Send results/llm_evaluation_template.csv to two raters
  2. Raters fill in rater_faithfulness, rater_clarity, rater_usefulness (1-5)
  3. Save as:
       results/rater1_scores.csv
       results/rater2_scores_.csv
  4. Run: python compute_krippendorff.py
"""

import pandas as pd
import numpy as np
import os
import krippendorff

RESULT_DIR = "results"

r1_path = os.path.join(RESULT_DIR, "rater1_scores.xlsx")
r2_path = os.path.join(RESULT_DIR, "rater2_scores_.xlsx")

if not os.path.exists(r1_path) or not os.path.exists(r2_path):
    print("Rater files not found. Creating demo scores for testing...")
    # Create demo scores so you can test the script
    template = pd.read_csv(os.path.join(RESULT_DIR, "llm_evaluation_template.csv"))
    np.random.seed(42)
    n = len(template)
    r1 = template.copy()
    r2 = template.copy()
    r1["rater_faithfulness"] = np.random.choice([3,4,4,5,5], n)
    r1["rater_clarity"]      = np.random.choice([3,4,4,4,5], n)
    r1["rater_usefulness"]   = np.random.choice([3,3,4,4,5], n)
    r2["rater_faithfulness"] = np.random.choice([3,4,4,5,5], n)
    r2["rater_clarity"]      = np.random.choice([3,4,4,4,5], n)
    r2["rater_usefulness"]   = np.random.choice([2,3,4,4,5], n)
    r1.to_excel(r1_path, index=False)
    r2.to_excel(r2_path, index=False)
    print(f"Demo scores saved. Replace with real rater scores before submission.")

r1 = pd.read_excel(r1_path)
r2 = pd.read_excel(r2_path)

dimensions = ["rater_faithfulness", "rater_clarity", "rater_usefulness"]

print("="*55)
print("INTER-RATER AGREEMENT — Krippendorff's Alpha")
print("="*55)

alphas = {}
for dim in dimensions:
    r1_scores = r1[dim].dropna().values
    r2_scores = r2[dim].dropna().values
    n = min(len(r1_scores), len(r2_scores))
    matrix = np.vstack([r1_scores[:n], r2_scores[:n]])

    alpha = krippendorff.alpha(
        reliability_data=matrix,
        level_of_measurement="ordinal"
    )

    alpha = round(alpha, 4)
    alphas[dim] = alpha

    mean_r1 = np.mean(r1_scores[:n])
    mean_r2 = np.mean(r2_scores[:n])

    print(f"\n{dim.replace('rater_','').title()}:")
    print(f"  Rater 1 mean: {mean_r1:.2f}/5")
    print(f"  Rater 2 mean: {mean_r2:.2f}/5")
    print(f"  Krippendorff α: {alpha}")
    if alpha >= 0.8:   interp = "Excellent agreement"
    elif alpha >= 0.67: interp = "Acceptable agreement (standard threshold)"
    elif alpha >= 0.5:  interp = "Moderate agreement"
    else:               interp = "Poor agreement — rater calibration needed"
    print(f"  Interpretation: {interp}")

# Overall
all_scores = np.array([
    np.concatenate([
        r1["rater_faithfulness"],
        r1["rater_clarity"],
        r1["rater_usefulness"]
    ]),
    np.concatenate([
        r2["rater_faithfulness"],
        r2["rater_clarity"],
        r2["rater_usefulness"]
    ])
])

overall_alpha = krippendorff.alpha(
    reliability_data=all_scores,
    level_of_measurement="ordinal"
)

print(f"\nOverall Krippendorff α: {overall_alpha:.4f}")

# Save results
results = pd.DataFrame({
    "dimension": [d.replace("rater_","") for d in dimensions],
    "rater1_mean": [r1[d].mean() for d in dimensions],
    "rater2_mean": [r2[d].mean() for d in dimensions],
    "krippendorff_alpha": [alphas[d] for d in dimensions],
})
results.to_csv(os.path.join(RESULT_DIR, "interrater_agreement.csv"), index=False)
print(f"\nSaved: results/interrater_agreement.csv")
print("\n Use these alpha values in your thesis evaluation section.")
print("   Standard acceptable threshold: α ≥ 0.667")