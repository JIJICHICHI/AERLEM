"""AERLEM joint training objective."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from torch import nn


def pair_margin(logits: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    parts = []
    for gold, other in ((2, 3), (3, 2)):
        mask = labels == gold
        if mask.any():
            parts.append(F.relu(margin - logits[mask, gold] + logits[mask, other]).mean())
    return torch.stack(parts).mean() if parts else logits.sum() * 0


def ah_margin(logits: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    mask = labels == 2
    return (F.relu(margin - logits[mask, 2] + logits[mask, 3]).mean()
            if mask.any() else logits.sum() * 0)


def aa_ranking(
    logits: torch.Tensor, labels: torch.Tensor, margin: float, hard_fraction: float
) -> torch.Tensor:
    positive, negative = logits[labels == 3, 3], logits[labels != 3, 3]
    if not positive.numel() or not negative.numel():
        return logits.sum() * 0
    if hard_fraction < 1:
        k = max(1, math.ceil(negative.numel() * hard_fraction))
        negative = torch.topk(negative, k).values
    return F.relu(margin - positive[:, None] + negative[None, :]).mean()


class AERLEMLoss(nn.Module):
    def __init__(
        self,
        class_weights=(1.0, 1.0, 3.0, 1.0),
        content_weight: float = 1.0,
        expression_weight: float = 1.0,
        joint_weight: float = 1.0,
        pair_margin_weight: float = 0.2,
        pair_margin_value: float = 0.75,
        ah_margin_weight: float = 0.2,
        ah_margin_value: float = 0.75,
        aa_ranking_weight: float = 0.1,
        aa_ranking_margin: float = 0.5,
        hard_negative_fraction: float = 0.5,
    ) -> None:
        super().__init__()
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        self.weights = (content_weight, expression_weight, joint_weight,
                        pair_margin_weight, ah_margin_weight, aa_ranking_weight)
        self.margins = (pair_margin_value, ah_margin_value, aa_ranking_margin)
        self.hard_fraction = hard_negative_fraction

    def forward(self, outputs: dict[str, torch.Tensor], labels: torch.Tensor):
        creator = (labels >= 2).long()
        editor = ((labels == 1) | (labels == 3)).long()
        lc = F.cross_entropy(outputs["content_logits"], creator)
        le = F.cross_entropy(outputs["expression_logits"], editor)
        lj = F.cross_entropy(outputs["four_way_logits"], labels,
                             weight=self.class_weights.to(outputs["four_way_logits"]))
        lp = pair_margin(outputs["four_way_logits"], labels, self.margins[0])
        lah = ah_margin(outputs["four_way_logits"], labels, self.margins[1])
        laa = aa_ranking(outputs["four_way_logits"], labels, self.margins[2], self.hard_fraction)
        terms = (lc, le, lj, lp, lah, laa)
        total = sum(weight * term for weight, term in zip(self.weights, terms))
        return total, dict(zip(("content_ce", "expression_ce", "four_way_ce",
                                "ah_aa_margin", "ah_margin", "aa_ranking"), terms))
