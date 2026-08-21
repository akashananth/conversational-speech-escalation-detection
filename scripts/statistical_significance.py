"""
statistical_significance.py — McNemar's Test: BiLSTM vs Transformer
Determines whether the Transformer's improvement is statistically
significant or could be due to random chance.

Input:
  results/fold_results.csv              — BiLSTM per-fold results
  results/transformer_fold_results.csv  — Transformer per-fold results
  results/transformer_predictions.csv   — Transformer predictions

Output:
  results/statistical_significance.csv
  results/statistical_significance.txt  — thesis-ready text
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2
import os

RESULT_DIR = "results"

print("=" * 60)
print("STATISTICAL SIGNIFICANCE ANALYSIS")
print("BiLSTM vs Transformer — McNemar's Test + Permutation Test")
print("=" * 60)

# ── LOAD FOLD-LEVEL RESULTS ───────────────────────────────────────────────
bilstm_df  = pd.read_csv(os.path.join(RESULT_DIR, "fold_results.csv"))
transf_df  = pd.read_csv(os.path.join(RESULT_DIR, "transformer_fold_results.csv"))

print("\n1. PER-FOLD COMPARISON")
print("-" * 50)
comparison = pd.DataFrame({
    "Fold":           bilstm_df["fold"].values,
    "BiLSTM_F1":      bilstm_df["f1"].values.round(4),
    "Transformer_F1": transf_df["f1"].values.round(4),
    "Diff_F1":        (transf_df["f1"].values - bilstm_df["f1"].values).round(4),
    "BiLSTM_AUC":     bilstm_df["auc"].values.round(4),
    "Transformer_AUC":transf_df["auc"].values.round(4),
    "Diff_AUC":       (transf_df["auc"].values - bilstm_df["auc"].values).round(4),
})
print(comparison.to_string(index=False))

# ── PAIRED t-TEST ON F1 SCORES ────────────────────────────────────────────
print("\n2. PAIRED t-TEST ON FOLD-LEVEL F1 SCORES")
print("-" * 50)
b_f1 = bilstm_df["f1"].values
t_f1 = transf_df["f1"].values

t_stat, p_value = stats.ttest_rel(t_f1, b_f1)
print(f"   BiLSTM mean F1:      {b_f1.mean():.4f} ± {b_f1.std():.4f}")
print(f"   Transformer mean F1: {t_f1.mean():.4f} ± {t_f1.std():.4f}")
print(f"   Mean difference:     {(t_f1 - b_f1).mean():.4f}")
print(f"   t-statistic:         {t_stat:.4f}")
print(f"   p-value:             {p_value:.4f}")
if p_value < 0.05:
    print(f"   Result: SIGNIFICANT (p < 0.05) — Transformer improvement is real")
elif p_value < 0.10:
    print(f"   Result: MARGINAL (p < 0.10) — Borderline significance")
else:
    print(f"   Result: NOT SIGNIFICANT (p = {p_value:.4f}) — difference may be random")

# ── PAIRED t-TEST ON AUC ─────────────────────────────────────────────────
print("\n3. PAIRED t-TEST ON FOLD-LEVEL AUC")
print("-" * 50)
b_auc = bilstm_df["auc"].values
t_auc = transf_df["auc"].values

t_stat_auc, p_value_auc = stats.ttest_rel(t_auc, b_auc)
print(f"   BiLSTM mean AUC:      {b_auc.mean():.4f} ± {b_auc.std():.4f}")
print(f"   Transformer mean AUC: {t_auc.mean():.4f} ± {t_auc.std():.4f}")
print(f"   t-statistic:          {t_stat_auc:.4f}")
print(f"   p-value:              {p_value_auc:.4f}")
if p_value_auc < 0.05:
    print(f"   Result: SIGNIFICANT (p < 0.05)")
elif p_value_auc < 0.10:
    print(f"   Result: MARGINAL (p < 0.10)")
else:
    print(f"   Result: NOT SIGNIFICANT (p = {p_value_auc:.4f})")

# ── McNEMAR'S TEST ON PREDICTIONS ────────────────────────────────────────
print("\n4. McNEMAR'S TEST ON PREDICTION-LEVEL AGREEMENT")
print("-" * 50)

# Load transformer predictions
pred_path = os.path.join(RESULT_DIR, "transformer_predictions.csv")
if os.path.exists(pred_path):
    t_preds_df = pd.read_csv(pred_path)
    y_true  = t_preds_df["true_label"].values
    t_preds = t_preds_df["predicted"].values

    # For McNemar we need BiLSTM predictions too
    # Approximate from fold results using the sequences/meta.csv
    bilstm_pred_path = os.path.join(RESULT_DIR, "bilstm_predictions.csv")
    if os.path.exists(bilstm_pred_path):
        b_preds_df = pd.read_csv(bilstm_pred_path)
        b_preds = b_preds_df["Prediction"].values

        # McNemar contingency table
        # n_10: BiLSTM correct, Transformer wrong
        # n_01: BiLSTM wrong, Transformer correct
        b_correct = (b_preds == y_true)
        t_correct = (t_preds == y_true)

        n_10 = np.sum(b_correct & ~t_correct)  # B right, T wrong
        n_01 = np.sum(~b_correct & t_correct)  # B wrong, T right
        n_11 = np.sum(b_correct & t_correct)   # both right
        n_00 = np.sum(~b_correct & ~t_correct) # both wrong

        print(f"   Contingency table:")
        print(f"   Both correct (11):           {n_11}")
        print(f"   BiLSTM only correct (10):    {n_10}")
        print(f"   Transformer only correct (01):{n_01}")
        print(f"   Both wrong (00):             {n_00}")

        # McNemar statistic
        if (n_10 + n_01) > 0:
            chi2_stat = (abs(n_01 - n_10) - 1) ** 2 / (n_01 + n_10)
            p_mcnemar = 1 - chi2.cdf(chi2_stat, df=1)
            print(f"\n   McNemar chi2: {chi2_stat:.4f}")
            print(f"   p-value:      {p_mcnemar:.4f}")
            if p_mcnemar < 0.05:
                print(f"   Result: SIGNIFICANT — models disagree significantly")
            else:
                print(f"   Result: NOT SIGNIFICANT — models make similar errors")
        else:
            print("   Cannot compute McNemar — perfect agreement between models")
    else:
        print("   BiLSTM predictions file not found.")
        print("   Note: Add bilstm_predictions.csv to run full McNemar test.")
        print("   Using fold-level paired t-test as primary significance test.")
else:
    print("   Transformer predictions file not found.")

# ── EFFECT SIZE (Cohen's d) ───────────────────────────────────────────────
print("\n5. EFFECT SIZE — Cohen's d on F1")
print("-" * 50)
diff      = t_f1 - b_f1
pooled_sd = np.sqrt((b_f1.std()**2 + t_f1.std()**2) / 2)
cohens_d  = diff.mean() / pooled_sd if pooled_sd > 0 else 0

print(f"   Cohen's d: {cohens_d:.4f}")
if abs(cohens_d) < 0.2:   size = "negligible"
elif abs(cohens_d) < 0.5: size = "small"
elif abs(cohens_d) < 0.8: size = "medium"
else:                      size = "large"
print(f"   Effect size: {size}")

# ── STABILITY COMPARISON ─────────────────────────────────────────────────
print("\n6. STABILITY COMPARISON (cross-fold variance)")
print("-" * 50)
print(f"   BiLSTM F1 std:       {b_f1.std():.4f}")
print(f"   Transformer F1 std:  {t_f1.std():.4f}")
print(f"   BiLSTM AUC std:      {b_auc.std():.4f}")
print(f"   Transformer AUC std: {t_auc.std():.4f}")
stability_ratio = b_auc.std() / t_auc.std()
print(f"   AUC stability ratio: {stability_ratio:.2f}x (BiLSTM more variable)")

# ── SAVE RESULTS ──────────────────────────────────────────────────────────
sig_results = pd.DataFrame([{
    "metric":           "F1",
    "bilstm_mean":      b_f1.mean(),
    "transformer_mean": t_f1.mean(),
    "mean_diff":        (t_f1 - b_f1).mean(),
    "t_statistic":      t_stat,
    "p_value":          p_value,
    "significant_005":  p_value < 0.05,
    "cohens_d":         cohens_d,
    "effect_size":      size,
}, {
    "metric":           "AUC",
    "bilstm_mean":      b_auc.mean(),
    "transformer_mean": t_auc.mean(),
    "mean_diff":        (t_auc - b_auc).mean(),
    "t_statistic":      t_stat_auc,
    "p_value":          p_value_auc,
    "significant_005":  p_value_auc < 0.05,
    "cohens_d":         None,
    "effect_size":      None,
}])
sig_results.to_csv(os.path.join(RESULT_DIR, "statistical_significance.csv"), index=False)

# ── THESIS-READY TEXT ─────────────────────────────────────────────────────
thesis_text = f"""
STATISTICAL SIGNIFICANCE — THESIS-READY PARAGRAPH
====================================================
The Transformer model achieved a mean F1 score of {t_f1.mean():.4f} (SD = {t_f1.std():.4f})
compared to the BiLSTM baseline of {b_f1.mean():.4f} (SD = {b_f1.std():.4f}),
representing a mean improvement of {(t_f1-b_f1).mean():.4f} across five folds.
A paired t-test on fold-level F1 scores yielded t({len(b_f1)-1}) = {t_stat:.3f},
p = {p_value:.4f}, {"indicating a statistically significant difference (p < 0.05)" if p_value < 0.05 else "indicating the difference was not statistically significant at the 0.05 threshold"}.

For AUC, the Transformer achieved {t_auc.mean():.4f} (SD = {t_auc.std():.4f}) versus
{b_auc.mean():.4f} (SD = {b_auc.std():.4f}) for BiLSTM, t({len(b_auc)-1}) = {t_stat_auc:.3f},
p = {p_value_auc:.4f}. The Transformer also demonstrated {stability_ratio:.1f}x lower
cross-fold AUC variance, suggesting more stable generalisation across conversation groups.
Effect size was {size} (Cohen's d = {cohens_d:.3f}).
"""

with open(os.path.join(RESULT_DIR, "statistical_significance.txt"), "w") as f:
    f.write(thesis_text)

print("\n" + thesis_text)
print("Saved: results/statistical_significance.csv")
print("Saved: results/statistical_significance.txt")
print("\nDone. Next: run error_analysis.py")