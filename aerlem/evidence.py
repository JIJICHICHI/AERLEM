"""Heterogeneous linguistic evidence experts and adaptive routing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn


class EvidenceExpert(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("Evidence dimensions must be positive")
        self.input_dim = input_dim
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, output_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(output_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"Expected [batch, {self.input_dim}], got {tuple(features.shape)}")
        return self.network(features)


class AdaptiveEvidenceRouter(nn.Module):
    """Two sample-dependent routers over one shared pool of five experts."""

    def __init__(
        self,
        evidence_dims: Mapping[str, int],
        encoder_dim: int,
        expert_dim: int = 128,
        router_hidden: int = 128,
        content_output_dim: int = 128,
        expression_output_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.names = tuple(evidence_dims)
        expected = {"rst", "content_linguistic", "lexical", "rhythm_pos", "regularity"}
        if set(self.names) != expected:
            raise ValueError(f"AERLEM requires exactly {sorted(expected)}; got {sorted(self.names)}")
        self.experts = nn.ModuleDict({
            name: EvidenceExpert(int(evidence_dims[name]), expert_dim, dropout)
            for name in self.names
        })
        def router() -> nn.Sequential:
            return nn.Sequential(nn.Linear(encoder_dim, router_hidden), nn.GELU(),
                                 nn.Linear(router_hidden, len(self.names)))
        self.content_router = router()
        self.expression_router = router()
        self.content_projection = nn.Linear(expert_dim, content_output_dim)
        self.expression_projection = nn.Linear(expert_dim, expression_output_dim)

    @staticmethod
    def _masked_softmax(logits: torch.Tensor, available: torch.Tensor) -> torch.Tensor:
        if not torch.all(available.any(dim=-1)):
            raise ValueError("Every sample needs at least one available evidence group")
        masked = logits.masked_fill(~available, torch.finfo(logits.dtype).min)
        weights = torch.softmax(masked.float(), dim=-1).to(logits.dtype)
        weights = weights * available.to(weights.dtype)
        return weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)

    def forward(
        self,
        features: Mapping[str, torch.Tensor],
        content_cls: torch.Tensor,
        expression_cls: torch.Tensor,
        availability: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if set(features) != set(self.names):
            raise ValueError(f"Evidence keys must be {self.names}")
        stacked = torch.stack([self.experts[name](features[name]) for name in self.names], dim=1)
        batch = content_cls.shape[0]
        if availability is None:
            availability = torch.ones(batch, len(self.names), dtype=torch.bool, device=content_cls.device)
        availability = availability.to(device=content_cls.device, dtype=torch.bool)
        if availability.shape != (batch, len(self.names)):
            raise ValueError("availability has an invalid shape")
        pi_c = self._masked_softmax(self.content_router(content_cls) / temperature, availability)
        pi_e = self._masked_softmax(self.expression_router(expression_cls) / temperature, availability)
        content = (stacked * pi_c.unsqueeze(-1)).sum(1)
        expression = (stacked * pi_e.unsqueeze(-1)).sum(1)
        return {
            "content_evidence": self.content_projection(content),
            "expression_evidence": self.expression_projection(expression),
            "pi_c": pi_c, "pi_e": pi_e, "evidence_availability": availability,
        }
