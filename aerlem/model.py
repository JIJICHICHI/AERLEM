"""Complete AERLEM architecture without experimental or ablation branches."""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel

from .evidence import AdaptiveEvidenceRouter


class AERLEM(nn.Module):
    LABELS = ("HH", "HA", "AH", "AA")

    def __init__(
        self,
        model_name: str,
        evidence_dims: Mapping[str, int],
        *,
        content_feature_dim: int = 128,
        expression_feature_dim: int = 64,
        expert_dim: int = 128,
        router_hidden: int = 128,
        joint_hidden: int = 256,
        local_hidden: int = 128,
        local_window_size: int = 64,
        local_scale_init: float = 0.01,
        dropout: float = 0.1,
        content_encoder: nn.Module | None = None,
        expression_encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.content_encoder = content_encoder or AutoModel.from_pretrained(model_name)
        self.expression_encoder = expression_encoder or AutoModel.from_pretrained(model_name)
        hidden = int(self.content_encoder.config.hidden_size)
        if int(self.expression_encoder.config.hidden_size) != hidden:
            raise ValueError("Content and expression encoders must have equal hidden sizes")
        self.hidden_size = hidden
        self.local_window_size = int(local_window_size)
        self.dropout = nn.Dropout(dropout)
        self.evidence_router = AdaptiveEvidenceRouter(
            evidence_dims, hidden, expert_dim, router_hidden,
            content_feature_dim, expression_feature_dim, dropout,
        )
        content_dim = hidden + content_feature_dim
        expression_dim = hidden + expression_feature_dim
        self.content_head = nn.Linear(content_dim, 2)
        self.expression_head = nn.Linear(expression_dim, 2)
        self.local_projector = nn.Sequential(
            nn.LayerNorm(hidden * 6), nn.Linear(hidden * 6, local_hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(local_hidden, expression_dim),
        )
        nn.init.zeros_(self.local_projector[-1].weight)
        nn.init.zeros_(self.local_projector[-1].bias)
        self.local_scale = nn.Parameter(torch.tensor(float(local_scale_init)))
        def projector(width: int) -> nn.Sequential:
            return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, joint_hidden),
                                 nn.GELU(), nn.Dropout(dropout))
        self.content_joint_projector = projector(content_dim)
        self.expression_joint_projector = projector(expression_dim)
        self.gate = nn.Linear(hidden + 4, joint_hidden)
        self.classifier = nn.Linear(hidden + joint_hidden + 4, 4)

    @staticmethod
    def _window_statistics(
        hidden: torch.Tensor, attention_mask: torch.Tensor, window_size: int
    ) -> torch.Tensor:
        batch, length, width = hidden.shape
        positions = torch.arange(length, device=hidden.device).unsqueeze(0)
        lengths = attention_mask.sum(1)
        body_mask = (positions >= 1) & (positions < (lengths - 1).unsqueeze(1))
        body_hidden, body_mask = hidden[:, 1:], body_mask[:, 1:]
        pad = (-body_hidden.shape[1]) % window_size
        if pad:
            body_hidden = F.pad(body_hidden, (0, 0, 0, pad))
            body_mask = F.pad(body_mask, (0, pad), value=False)
        windows = body_hidden.reshape(batch, -1, window_size, width)
        masks = body_mask.reshape(batch, -1, window_size)
        counts = masks.sum(2)
        means = (windows * masks.unsqueeze(-1)).sum(2) / counts.clamp_min(1).unsqueeze(-1)
        valid = counts > 0
        empty = ~valid.any(1)
        if empty.any():
            valid = valid.clone(); means = means.clone()
            valid[empty, 0] = True; means[empty, 0] = 0
        n = valid.sum(1).clamp_min(1).unsqueeze(-1)
        mean = (means * valid.unsqueeze(-1)).sum(1) / n
        variance = (((means - mean.unsqueeze(1)) ** 2) * valid.unsqueeze(-1)).sum(1) / n
        std = (variance.clamp_min(0) + 1e-6).sqrt()
        maximum = means.masked_fill(~valid.unsqueeze(-1), torch.finfo(means.dtype).min).max(1).values
        quantiles = []
        lengths = valid.sum(1)
        for q in (0.1, 0.5, 0.9):
            value = torch.empty_like(mean)
            for count in lengths.unique().tolist():
                rows = lengths == count
                value[rows] = torch.quantile(means[rows, :int(count)].float(), q, dim=1).to(means.dtype)
            quantiles.append(value)
        return torch.cat([mean, std, maximum, *quantiles], dim=-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        evidence_features: Mapping[str, torch.Tensor],
        evidence_availability: torch.Tensor | None = None,
        *,
        residual_progress: float = 1.0,
        router_temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        content_hidden = self.content_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        expression_hidden = self.expression_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        content_cls = self.dropout(content_hidden[:, 0])
        expression_cls = self.dropout(expression_hidden[:, 0])
        routed = self.evidence_router(evidence_features, content_cls, expression_cls,
                                      evidence_availability, router_temperature)
        content_repr = torch.cat([content_cls, routed["content_evidence"]], -1)
        expression_base = torch.cat([expression_cls, routed["expression_evidence"]], -1)
        local_stats = self._window_statistics(expression_hidden, attention_mask, self.local_window_size)
        local_update = self.local_scale * self.local_projector(local_stats)
        expression_repr = expression_base + float(residual_progress) * local_update
        content_logits = self.content_head(content_repr)
        expression_logits = self.expression_head(expression_repr)
        joint_cls = 0.5 * (content_cls + expression_cls)
        content_joint = self.content_joint_projector(content_repr)
        expression_joint = self.expression_joint_projector(expression_repr)
        gate_input = torch.cat([joint_cls, content_logits, expression_logits], -1)
        gate = torch.sigmoid(self.gate(gate_input))
        fused = gate * content_joint + (1.0 - gate) * expression_joint
        four_way_logits = self.classifier(torch.cat(
            [joint_cls, fused, content_logits, expression_logits], -1
        ))
        return {
            "content_logits": content_logits, "expression_logits": expression_logits,
            "four_way_logits": four_way_logits, "gate": gate,
            "pi_c": routed["pi_c"], "pi_e": routed["pi_e"],
            "local_scale": self.local_scale, "local_update_norm": local_update.float().norm(dim=-1),
        }
