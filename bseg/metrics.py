"""Pixel-level binary segmentation metrics accumulated over a whole split.

Counts are summed over every pixel of the split before the ratios are taken (dataset-level
IoU), the convention of the WHU, Massachusetts and Inria benchmarks. Pixels marked IGNORE
(tile padding) are excluded.
"""
import torch

from bseg.imio import IGNORE


class BinaryConfusion:
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    @torch.no_grad()
    def update(self, pred, target):
        """pred, target: integer tensors of equal shape, pred in {0,1}, target in {0,1,IGNORE}."""
        valid = target != IGNORE
        p, t = pred[valid].bool(), target[valid].bool()
        self.tp += int((p & t).sum())
        self.fp += int((p & ~t).sum())
        self.fn += int((~p & t).sum())
        self.tn += int((~p & ~t).sum())

    def merge(self, other):
        self.tp += other.tp; self.fp += other.fp; self.fn += other.fn; self.tn += other.tn

    def compute(self):
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        eps = 1e-12
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        return {
            "iou": tp / (tp + fp + fn + eps),
            "f1": 2 * tp / (2 * tp + fp + fn + eps),
            "precision": precision,
            "recall": recall,
            "oa": (tp + tn) / (tp + fp + fn + tn + eps),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }
