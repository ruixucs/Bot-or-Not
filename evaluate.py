#!/usr/bin/env python
# coding: utf-8
"""
Evaluation utility for the Bot-or-Not Challenge.

Computes competition score (+4 TP, -1 FN, -2 FP) and standard
classification metrics given detection outputs and ground truth labels.

Usage:
    python evaluate.py --detections runs/<run>/Bot_killer_RX.detections.en.txt \
                       --ground-truth dataset.bots.30.txt \
                       --dataset dataset.posts\&users.30.json
"""

import argparse
import json
import sys
from pathlib import Path


# Competition scoring weights
W_TP = 4   # Correctly identified bot
W_FN = -1  # Missed bot
W_FP = -2  # Human falsely flagged as bot


def load_ids(filepath: str) -> set:
    """Load a file with one user ID per line."""
    path = Path(filepath)
    if not path.exists():
        print(f"Error: file not found — {filepath}", file=sys.stderr)
        sys.exit(1)
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def load_all_user_ids(dataset_path: str) -> set:
    """Extract the full set of user IDs from a dataset JSON file."""
    path = Path(dataset_path)
    if not path.exists():
        print(f"Error: dataset not found — {dataset_path}", file=sys.stderr)
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {u["id"] for u in data["users"]}


def compute_score(predicted_bots: set, true_bots: set, all_users: set):
    """
    Compute competition score and standard metrics.

    Returns a dict with:
        tp, fp, fn, tn, score, precision, recall, f1, accuracy
    """
    tp = len(predicted_bots & true_bots)
    fp = len(predicted_bots - true_bots)
    fn = len(true_bots - predicted_bots)
    tn = len(all_users - predicted_bots - true_bots)

    score = W_TP * tp + W_FN * fn + W_FP * fp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(all_users) if len(all_users) > 0 else 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "score": score,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def print_report(metrics: dict, detections_file: str, gt_file: str):
    """Pretty-print evaluation report."""
    print()
    print("=" * 55)
    print("  Bot-or-Not — Evaluation Report")
    print("=" * 55)
    print(f"  Detections : {detections_file}")
    print(f"  Ground Truth: {gt_file}")
    print("-" * 55)
    print(f"  True Positives  (TP): {metrics['tp']:>5d}   (+4 each)")
    print(f"  False Positives (FP): {metrics['fp']:>5d}   (-2 each)")
    print(f"  False Negatives (FN): {metrics['fn']:>5d}   (-1 each)")
    print(f"  True Negatives  (TN): {metrics['tn']:>5d}")
    print("-" * 55)
    print(f"  Competition Score : {metrics['score']:>5d}")
    print(f"  Precision         : {metrics['precision']:.4f}")
    print(f"  Recall            : {metrics['recall']:.4f}")
    print(f"  F1 Score          : {metrics['f1']:.4f}")
    print(f"  Accuracy          : {metrics['accuracy']:.4f}")
    print("=" * 55)
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Bot-or-Not detection results against ground truth."
    )
    parser.add_argument(
        "--detections", "-d", required=True,
        help="Path to detections file (one user ID per line)"
    )
    parser.add_argument(
        "--ground-truth", "-g", required=True,
        help="Path to ground truth bot IDs file"
    )
    parser.add_argument(
        "--dataset", "-D", required=True,
        help="Path to dataset JSON (to get full user list)"
    )
    args = parser.parse_args()

    predicted_bots = load_ids(args.detections)
    true_bots = load_ids(args.ground_truth)
    all_users = load_all_user_ids(args.dataset)

    # Sanity checks
    unknown_preds = predicted_bots - all_users
    if unknown_preds:
        print(f"Warning: {len(unknown_preds)} predicted IDs not in dataset", file=sys.stderr)

    unknown_gt = true_bots - all_users
    if unknown_gt:
        print(f"Warning: {len(unknown_gt)} ground-truth IDs not in dataset", file=sys.stderr)

    metrics = compute_score(predicted_bots, true_bots, all_users)
    print_report(metrics, args.detections, args.ground_truth)

    return 0 if metrics["score"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
