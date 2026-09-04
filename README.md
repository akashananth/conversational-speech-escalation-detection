# conversational-speech-escalation-detection
# Hybrid Acoustic–Psychoacoustic Temporal Modelling for Escalation Detection in Control Room Speech

---

## What This Project Does

This project builds a system that detects when operator conversations in safety-critical environments (such as energy control rooms) are escalating toward a stressful or high-pressure state. Rather than analysing single utterances in isolation, the system models speech as a sequence of ten consecutive conversational turns and looks for directional patterns in vocal features that indicate rising tension.

The pipeline combines two types of speech features:
- **Standard acoustic features** — MFCCs, pitch, energy, zero crossing rate, speech rate
- **Psychoacoustic features** — perceived loudness (ITU-R BS.1770), auditory roughness (Plomp–Levelt), Bark-scale energy distribution

Two deep learning architectures are trained and compared: a Bidirectional LSTM and a Transformer encoder. An utterance-level SVM provides a non-temporal baseline. A locally deployed Llama 3 model then converts any detected escalation pattern into a plain-language explanation for a shift supervisor.

---

## Project Structure

```
conversational-speech-escalation-detection/
├── scripts/
│   ├── extract_features.py         # Standard acoustic features (16kHz)
│   ├── extract_psychoacoustic.py   # Psychoacoustic features (48kHz)
│   ├── build_features.py           # Full IEMOCAP feature extraction pipeline
│   ├── build_sequence.py           # 10-turn sliding window sequence builder
│   ├── eda.py                      # Exploratory data analysis and plots
│   ├── train_lstm.py               # Bidirectional LSTM model training
│   ├── train_transformer.py        # Transformer encoder model training
│   ├── ablation_study.py           # Feature ablation study (4 configurations)
│   ├── SVM_Baseline.py             # Utterance-level SVM baseline (RQ2)
│   ├── error_analysis.py           # Error analysis and false positive/negative study
│   └── statistical_significance.py # McNemar's test and paired t-test
├── LLM/
│   ├── llm_interpretation.py       # LLM explanation layer (Ollama + Llama 3)
│   └── compute_krippendorff.py     # Inter-rater agreement (Krippendorff's alpha)
├── eda_plots/                      # EDA visualisations (feature distributions etc.)
├── results/                        # Model outputs, confusion matrices, plots
└── README.md
```

> **Note:** Large data files are excluded from the repository (`.gitignore`).
> This includes `features/`, `sequences/`, `models/` and all `.npy`, `.pt`, `.csv`, `.pkl` files.
> You will generate these locally by running the scripts in order.

---

## Dependencies

Python 3.9 or higher is recommended. Install all dependencies with:

```bash
pip install -r requirements.txt
```

If you do not have a `requirements.txt`, install the packages manually:

```bash
pip install numpy pandas torch scikit-learn matplotlib librosa mosqito parselmouth scipy joblib
```

### Package details

| Package | Version tested | Purpose |
|---|---|---|
| `numpy` | 1.24+ | Array operations |
| `pandas` | 2.0+ | Data loading and processing |
| `torch` (PyTorch) | 2.0+ | BiLSTM and Transformer models |
| `scikit-learn` | 1.3+ | SVM, cross-validation, metrics |
| `matplotlib` | 3.7+ | Plots and visualisations |
| `librosa` | 0.10+ | Standard acoustic feature extraction (16kHz) |
| `mosqito` | 1.0+ | Psychoacoustic feature extraction (48kHz) |
| `parselmouth` | 0.4+ | Praat wrapper for voice quality features |
| `scipy` | 1.10+ | Statistical significance tests |
| `joblib` | 1.3+ | Saving/loading scalers |

### LLM layer (optional — for explanation generation only)

The LLM interpretation layer uses **Llama 3** running locally via **Ollama**. This is completely free and requires no API key.

1. Download Ollama from [https://ollama.com](https://ollama.com)
2. Open a terminal and run:
   ```bash
   ollama pull llama3
   ollama serve
   ```
3. Leave Ollama running in the background, then run `llm_interpretation.py`

---

## Dataset

This project uses the **IEMOCAP** (Interactive Emotional Dyadic Motion Capture) dataset.

- **Source:** University of Southern California SAIL lab
- **Access:** Request access at [https://sail.usc.edu/iemocap/](https://sail.usc.edu/iemocap/) or download via Kaggle
- **Licence:** Research use only — do not redistribute

Once downloaded, place the dataset at:
```
data/IEMOCAP_full_release_withoutVideos/IEMOCAP_full_release/
```

The folder structure should look like:
```
data/
└── IEMOCAP_full_release_withoutVideos/
    └── IEMOCAP_full_release/
        ├── Session1/
        │   ├── sentences/wav/
        │   └── dialog/EmoEvaluation/
        ├── Session2/
        ├── Session3/
        ├── Session4/
        └── Session5/
```

---

## How to Run — Step by Step

Run the scripts in this exact order. Each step depends on the output of the previous one.

### Step 1 — Extract Features

```bash
python scripts/build_features.py
```

Loops through all five IEMOCAP sessions, extracts 24 acoustic and psychoacoustic features per utterance, reads emotion annotations, and saves everything to a single CSV file.

**Output:** `features/iemocap_features.csv` (~7,380 rows, 34 columns)

**Note:** This takes 20–40 minutes on CPU because each audio file is loaded twice — once at 16kHz for standard features and once at 48kHz for MoSQITo psychoacoustic features.

---

### Step 2 — Exploratory Data Analysis (optional but recommended)

```bash
python scripts/eda.py
```

Generates seven plots showing feature distributions by emotion, correlation matrix, pitch CV by session, and emotion class distribution. Run this to verify the feature extraction worked correctly before training.

**Output:** `eda_plots/` folder with seven PNG files

---

### Step 3 — Build Sequences

```bash
python scripts/build_sequence.py
```

Groups utterances by conversation, sorts by turn index, applies z-score normalisation per speaker, and slides a 10-turn window across each conversation. Labels each window as escalating or non-escalating.

**Output:**
- `sequences/X_sequences.npy` — shape (6022, 10, 24)
- `sequences/y_labels.npy` — shape (6022,)
- `sequences/meta.csv` — metadata per window

---

### Step 4 — Train BiLSTM

```bash
python scripts/train_lstm.py
```

Trains the Bidirectional LSTM model using speaker-independent 5-fold GroupKFold cross-validation. Saves the best model weights and produces training curves and a confusion matrix.

**Output:** `models/best_bilstm.pt`, `results/confusion_matrix.png`, `results/training_curves.png`

---

### Step 5 — Train Transformer

```bash
python scripts/train_transformer.py
```

Trains the Transformer encoder on the same data and folds as the BiLSTM for a fair comparison. Automatically generates a side-by-side comparison chart if BiLSTM results are already saved.

**Output:** `models/best_transformer.pt`, `results/model_comparison.png`

---

### Step 6 — Run SVM Baseline (RQ2)

```bash
python scripts/SVM_Baseline.py
```

Trains an utterance-level SVM with RBF kernel. Unlike the temporal models, the SVM classifies each utterance independently with no surrounding conversational context. This provides the non-temporal baseline needed to answer Research Question 2.

**Output:** `results/svm_baseline_results.csv`, `results/rq2_comparison_chart.png`

---

### Step 7 — Ablation Study

```bash
python scripts/ablation_study.py
```

Runs four feature configuration experiments using the Transformer model:
- A: MFCCs only (13 features)
- B: Standard acoustic (21 features)
- C: Psychoacoustic only (3 features)
- D: Full hybrid (24 features)

**Output:** `results/ablation_results.csv`, `results/ablation_comparison.png`

---

### Step 8 — Statistical Significance

```bash
python scripts/statistical_significance.py
```

Runs a paired t-test and McNemar's test comparing BiLSTM and Transformer predictions. Outputs a thesis-ready paragraph with exact statistics.

**Output:** `results/statistical_significance.txt`

---

### Step 9 — Error Analysis

```bash
python scripts/error_analysis.py
```

Analyses false positives and false negatives from the Transformer model. Identifies which emotion categories and conversation groups produce the most errors.

**Output:** `results/error_analysis.csv`, `results/error_analysis_plots/`

---

### Step 10 — LLM Interpretation Layer (requires Ollama)

```bash
python LLM/llm_interpretation.py
```

Generates plain-language explanations for detected escalation windows using Llama 3. Produces a human evaluation template for inter-rater agreement scoring.

**Output:** `results/llm_explanations.csv`, `results/llm_evaluation_template.csv`

---

### Step 11 — Krippendorff's Alpha

```bash
python LLM/compute_krippendorff.py
```

After two human raters have scored the LLM explanations, run this script to compute inter-rater agreement across faithfulness, clarity, and usefulness dimensions.

**Requires:** `results/rater1_scores.xlsx` and `results/rater2_scores_.xlsx`

---

## Key Results

| Model | Context | Mean F1 | Mean AUC | Recall (Escalating) |
|---|---|---|---|---|
| SVM | Utterance-level | 0.601 | 0.746 | 0.585 |
| BiLSTM | 10-turn sequence | 0.565 | 0.760 | 0.670 |
| Transformer | 10-turn sequence | 0.576 | 0.776 | 0.780 |

The Transformer improvement over BiLSTM was statistically significant: paired t-test F1 p = 0.044, McNemar's test p < 0.001.

LLM explanation evaluation: overall Krippendorff's alpha = 0.709 (acceptable), Faithfulness alpha = 0.861 (excellent).

---

## Hardware and Runtime

All experiments were developed and run on CPU. A GPU is not required but will significantly speed up training.

| Script | Estimated CPU runtime |
|---|---|
| `build_features.py` | 20–40 minutes |
| `build_sequence.py` | 2–3 minutes |
| `train_lstm.py` | 15–25 minutes |
| `train_transformer.py` | 15–25 minutes |
| `ablation_study.py` | 45–60 minutes |
| `SVM_Baseline.py` | 2–5 minutes |

On Google Colab free tier (T4 GPU), training scripts complete in 2–5 minutes each.

---

## Citation

If you use this code or build on this work, please cite:

```
Ananth, A. (2026). Hybrid Acoustic–Psychoacoustic Temporal Modelling for Escalation
Detection in Control Room Speech with LLM Interpretation [MSc thesis].
SRH University Heidelberg.
```

---

## Licence

This repository is shared for academic purposes. The code is available for research and educational use. The IEMOCAP dataset is subject to its own licence terms — please refer to the USC SAIL lab for access conditions.
