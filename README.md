# Bot-or-Not: Social Media Bot Detection System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green.svg)](https://xgboost.readthedocs.io/)

> A multilingual (EN/FR) bot detection system for the **Bot-or-Not Challenge**, combining a 147-feature stacking ensemble with rule-based post-processing to achieve high-precision bot identification.

---

## Table of Contents

- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Main Pipeline — `max.py`](#main-pipeline--maxpy)
  - [Feature Engineering (147 Features)](#feature-engineering-147-features)
  - [Model Architecture](#model-architecture)
  - [Threshold Optimization](#threshold-optimization)
  - [Rule-Based Post-Processing](#rule-based-post-processing)
- [Supplementary Detection — `add_engagement_bots.py`](#supplementary-detection--add_engagement_botspy)
  - [Engagement Farming Rules](#engagement-farming-rules)
  - [Hex / Encoding Anomaly Rules](#hex--encoding-anomaly-rules)
- [Datasets](#datasets)
- [Project Structure](#project-structure)
- [Scoring](#scoring)
- [Contributors](#contributors)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Dataset (JSON)                            │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  max.py — Main Detection Pipeline                           │
│                                                             │
│  ┌───────────────┐   ┌────────────────┐   ┌──────────────┐ │
│  │ 147 Features  │──▶│ Stacking       │──▶│ Threshold    │ │
│  │ (6 layers)    │   │ Ensemble       │   │ Optimization │ │
│  └───────────────┘   │ XGB+LGB+CB     │   └──────┬───────┘ │
│                      │ → LogRegCV     │          │         │
│                      └────────────────┘          │         │
│                                                  ▼         │
│                                        ┌─────────────────┐ │
│                                        │ Rule-Based      │ │
│                                        │ Post-Processing │ │
│                                        │ (R1, R4)        │ │
│                                        └────────┬────────┘ │
└─────────────────────────────────────────────────┼──────────┘
                                                  │
                                   detections.{lang}.txt
                                                  │
                                                  ▼
┌─────────────────────────────────────────────────────────────┐
│  add_engagement_bots.py — Supplementary Scan                │
│                                                             │
│  ┌──────────────────┐  ┌───────────────┐  ┌──────────────┐ │
│  │ Engagement       │  │ Hex Encoding  │  │ JSON Format  │ │
│  │ Farming (R-EF)   │  │ Leak (R-HEX)  │  │ Leak (R-JSON)│ │
│  └──────────────────┘  └───────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────────┘
                       │
                       ▼
              Final Detection List
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run main detection pipeline
python max.py

# 3. Run supplementary detection (dry run)
python add_engagement_bots.py
```

---

## Main Pipeline — `max.py`

A multi-layer bot detection pipeline that extracts **147 features**, classifies users with a **Stacking Ensemble** model, and applies rule-based post-processing to rescue missed bots.

### Feature Engineering (147 Features)

| Layer | Feature Group | Count | Description |
|:-----:|---------------|:-----:|-------------|
| 1 | **User Profile** | ~15 | Username, bio, location and other profile signals |
| 1 | **Posting Behavior** | ~20 | Posting frequency, intervals, hour entropy, burst detection |
| 1 | **Content** | ~20 | Text length, vocabulary, hashtags, URLs, duplicate ratio |
| 1 | **Advanced Temporal** | ~20 | Time DNA, inter-arrival distribution fitting, session analysis, second-level periodicity |
| 1 | **Text Stylometry** | ~14 | N-gram repetition, Jaccard similarity, Zipf deviation, compression ratio |
| 1 | **Mention Network** | ~5 | Mention entropy, in-dataset ratio, concentration, reciprocity |
| 2 | **Sentence Embeddings** | ~5 | `paraphrase-multilingual-MiniLM-L12-v2` embedding similarity stats |
| 2 | **Perplexity** | ~7 | GPT-2 (EN) / BLOOM-560m (FR) language model perplexity |
| 2 | **Topic Coherence** | ~8 | Sequential coherence, topic diversity, topic switch rate |
| 2 | **Sentiment Analysis** | ~9 | Multilingual sentiment polarity, volatility, extremity |
| 3 | **Cross-user Similarity** | ~4 | Inter-user embedding similarity |
| 3 | **HDBSCAN Clustering** | ~8 | Embedding + temporal pattern clustering |

### Model Architecture

**Stacking Ensemble (2-layer):**

```
Layer 1 (Base Models):
  ├── XGBoost       ─┐
  ├── LightGBM      ─┼──▶  Out-of-Fold Predictions
  └── CatBoost      ─┘
                      │
Layer 2 (Meta-Learner):
  └── LogisticRegressionCV  ──▶  Final Probability
```

- **Custom asymmetric loss** — `W_POS=5.0, W_NEG=2.0` encoding competition scoring directly into the gradient
- **Hyperparameter optimization** — Optuna (TPE sampler, 200 trials, 3-fold stratified CV)

### Threshold Optimization

Two-pass grid search over the competition objective:

| Pass | Range | Step |
|------|-------|------|
| Coarse | 0.05 → 0.96 | 0.05 |
| Fine | best ± 0.08 | 0.002 |

**Objective:** `Score = +4 × TP − 1 × FN − 2 × FP`

### Rule-Based Post-Processing

Re-examines users predicted as "human" by the model to rescue missed bots:

| Rule | Trigger | Target |
|------|---------|--------|
| **R1** | `question_ratio ≥ 0.8` + `consecutive_streak ≥ 0.6` | "Confused persona" bots — nearly all posts are questions |
| **R4** | `max_same_timestamp ≥ 4` | Batch-posting bots — 4+ posts at the exact same second |

---

## Supplementary Detection — `add_engagement_bots.py`

Scans detection results from `max.py` and catches bots the main model may miss using regex-based rules.

### Engagement Farming Rules

| Rule | Condition | Description |
|------|-----------|-------------|
| **R-EF1** | `sol_count ≥ 4` | High-frequency solicitation (4+ posts with "like and retweet", etc.) |
| **R-EF2** | `sol_count ≥ 2` + `sol_ratio ≥ 10%` | Moderate solicitation with significant ratio |
| **R-EF3** | `bio_match` + `sol_count ≥ 1` | Bio contains "follow back" + any solicitation post |
| **R-EF4** | `bio_match` + `total ≤ 12` | Bio contains "follow back" + low activity |
| **R-EF5** | `max_repeat ≥ 3` + `sol_count ≥ 1` | Repetitive template + solicitation |

Supports both **English** and **French** solicitation pattern matching.

### Hex / Encoding Anomaly Rules

| Rule | Condition | Description |
|------|-----------|-------------|
| **R-HEX1** | `hex_accent_posts ≥ 2` or `hex_accent_hits ≥ 3` | Hex accent leaks — e.g. `cine9ma` = cinéma |
| **R-HEX2** | `hex_emoji_posts ≥ 2` | Raw hex emoji codes — e.g. `01f627a0` |
| **R-JSON** | `json_leak_posts ≥ 1` | JSON array format leak — e.g. `['text']` |

**False-positive safeguards:**
- Only digit-containing hex codes are matched (`e9`, `e8`, `c3`, etc.); purely alphabetic codes (`ea`, `ee`) are excluded to avoid matching common English words
- `COMMON_HEX_WORDS` filter excludes words like `decade`, `beefed`, `facade`
- Pure numeric strings (dates, large numbers) are automatically excluded

---

## Datasets

| Dataset | Language | Split |
|---------|----------|-------|
| 30 | English | Practice (CV) |
| 31 | French | Practice (CV) |
| 32 | English | Practice (CV) |
| 33 | French | Practice (CV) |
| 34 | English | **Evaluation** |
| 35 | French | **Evaluation** |

---

## Project Structure

```
Bot-or-Not/
├── max.py                          # Main detection pipeline (147 features + stacking)
├── add_engagement_bots.py          # Supplementary regex-based detection
├── bot_detector.ipynb              # Exploratory notebook
├── requirements.txt                # Python dependencies
├── .gitignore
├── dataset.bots.*.txt              # Ground truth bot labels (practice sets)
├── dataset.posts&users.*.json      # Raw dataset files
├── saved_hyperparams/              # Saved Optuna hyperparameters
├── saved_hyperparams_max/          # Best hyperparameters for max.py
└── runs/                           # Pipeline output (logs, detections, summaries)
    └── <run_name>/
        ├── <run_name>.log
        ├── <run_name>_summary.json
        ├── hyperparams/
        ├── Bot_killer_RX.detections.en.txt
        ├── Bot_killer_RX.detections.fr.txt
        └── Bot_killer_RX.detections.all.txt
```

---

## Scoring

The competition uses an asymmetric scoring function:

| Outcome | Points |
|---------|--------|
| True Positive (correctly flagged bot) | **+4** |
| False Negative (missed bot) | **−1** |
| False Positive (human flagged as bot) | **−2** |

This scoring heavily rewards **recall** while still penalizing false positives, reflecting the real-world cost of letting bots through vs. occasionally blocking a real user.

---

## Contributors

- **Rui Xu** — Feature engineering, model architecture, pipeline development
- **Max** — Stacking ensemble, hyperparameter tuning, threshold optimization
