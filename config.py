#!/usr/bin/env python
# coding: utf-8
"""
Centralized configuration for the Bot-or-Not detection pipeline.

All tunable parameters, file paths, and scoring weights are defined here
so that max.py and add_engagement_bots.py can share a single source of truth.
"""

import os

# ============================================================
# Paths
# ============================================================
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_IDS_PRACTICE = [30, 31, 32, 33]
DATASET_IDS_EVAL = [34, 35]

PRACTICE_DATASETS = {
    ds_id: {
        "json": os.path.join(PROJECT_DIR, f"dataset.posts&users.{ds_id}.json"),
        "bots": os.path.join(PROJECT_DIR, f"dataset.bots.{ds_id}.txt"),
    }
    for ds_id in DATASET_IDS_PRACTICE
}

EVAL_DATASETS = {
    ds_id: {
        "json": os.path.join(PROJECT_DIR, f"dataset.posts&users.{ds_id}.json"),
    }
    for ds_id in DATASET_IDS_EVAL
}

LANG_MAP = {30: "en", 31: "fr", 32: "en", 33: "fr", 34: "en", 35: "fr"}

# ============================================================
# Competition Scoring
# ============================================================
SCORE_TP = 4    # Reward for correctly identifying a bot
SCORE_FN = -1   # Penalty for missing a bot
SCORE_FP = -2   # Penalty for flagging a human as bot

# ============================================================
# Model Hyperparameters (defaults — Optuna overrides these)
# ============================================================
STACKING = {
    "n_folds": 3,
    "optuna_trials": 200,
    "loss_w_pos": 5.0,
    "loss_w_neg": 2.0,
}

# Threshold search grid
THRESHOLD = {
    "coarse_start": 0.05,
    "coarse_end": 0.96,
    "coarse_step": 0.05,
    "fine_margin": 0.08,
    "fine_step": 0.002,
}

# ============================================================
# Post-Processing Rules
# ============================================================
RULES = {
    "R1_question_ratio": 0.8,
    "R1_consecutive_streak": 0.6,
    "R4_max_same_timestamp": 4,
}

# ============================================================
# NLP Models
# ============================================================
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
PERPLEXITY_MODELS = {
    "en": "gpt2",
    "fr": "bigscience/bloom-560m",
}
