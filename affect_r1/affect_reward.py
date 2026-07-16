"""Reward functions used by the MER-R1 dual-objective training recipe."""

import os
import re
import sys
from types import SimpleNamespace

import numpy as np


# AffectGPT's wheel utilities expect a module-level ``config`` object.
if "config" not in sys.modules:
    cfg = SimpleNamespace()
    current_dir = os.path.dirname(os.path.abspath(__file__))
    cfg.EMOTION_WHEEL_ROOT = os.path.join(current_dir, "emotion_wheel")
    sys.modules["config"] = cfg

try:
    from affect_r1.merbench.affectgpt_local.wheel_metrics import _map_label, _normalize_words
except ImportError:
    from merbench.affectgpt_local.wheel_metrics import _map_label, _normalize_words


def extract_answer(text):
    """Extract the final emotion list from an ``<answer>`` block."""
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def calculate_precision_recall(preds, gts):
    """Return set-based precision and recall."""
    if not preds or not gts:
        return 0.0, 0.0

    pred_set = set(preds)
    gt_set = set(gts)
    intersection = len(pred_set & gt_set)
    if intersection == 0:
        return 0.0, 0.0
    return intersection / len(pred_set), intersection / len(gt_set)


def _compute_emotion_wheel_scores(completions, ground_truths):
    """Compute precision and recall averaged across the five emotion wheels."""
    if len(completions) > len(ground_truths) and ground_truths:
        repeat_factor = len(completions) // len(ground_truths)
        ground_truths = [gt for gt in ground_truths for _ in range(repeat_factor)]

    metrics = [f"case3_wheel{i}_level1" for i in range(1, 6)]
    results = []
    for completion, gt_raw_list in zip(completions, ground_truths):
        pred_text = extract_answer(completion[0]["content"])
        pred_raw_list = [word.strip() for word in pred_text.split(",")]
        precision_scores = []
        recall_scores = []

        for metric in metrics:
            gt_mapped = [
                mapped
                for label in _normalize_words(gt_raw_list)
                if (mapped := _map_label(label, metric))
            ]
            pred_mapped = [
                mapped
                for label in _normalize_words(pred_raw_list)
                if (mapped := _map_label(label, metric))
            ]
            precision, recall = calculate_precision_recall(pred_mapped, gt_mapped)
            precision_scores.append(precision)
            recall_scores.append(recall)

        results.append(
            {
                "precision": float(np.mean(precision_scores)),
                "recall": float(np.mean(recall_scores)),
            }
        )
    return results


def emotion_precision_reward(completions, **kwargs):
    """Reward the mean emotion-wheel precision."""
    scores = _compute_emotion_wheel_scores(completions, kwargs.get("openset", []))
    return [score["precision"] for score in scores]


def emotion_recall_reward(completions, **kwargs):
    """Reward the mean emotion-wheel recall."""
    scores = _compute_emotion_wheel_scores(completions, kwargs.get("openset", []))
    return [score["recall"] for score in scores]


def format_reward(completions, **kwargs):
    """Require ``<think>...</think><answer>...</answer>`` output."""
    pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"
    contents = [completion[0]["content"] for completion in completions]
    return [1.0 if re.match(pattern, content, re.DOTALL) else 0.0 for content in contents]
