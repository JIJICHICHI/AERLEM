from types import SimpleNamespace

import torch
from torch import nn

from aerlem import AERLEM, AERLEMLoss


class TinyEncoder(nn.Module):
    def __init__(self, hidden_size=12):
        super().__init__(); self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embedding = nn.Embedding(64, hidden_size)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def test_complete_model_forward_and_backward():
    dims = {"rst": 7, "content_linguistic": 5, "lexical": 3, "rhythm_pos": 4, "regularity": 2}
    model = AERLEM("unused", dims, content_encoder=TinyEncoder(), expression_encoder=TinyEncoder(),
                   content_feature_dim=6, expression_feature_dim=4, expert_dim=8,
                   router_hidden=7, joint_hidden=9, local_hidden=8, local_window_size=4)
    ids = torch.randint(0, 64, (4, 14)); mask = torch.ones_like(ids)
    availability = torch.ones(4, 5, dtype=torch.bool); availability[0, 3] = False
    evidence = {name: torch.randn(4, width) for name, width in dims.items()}
    outputs = model(ids, mask, evidence, availability, residual_progress=0.5, router_temperature=1.5)
    assert outputs["four_way_logits"].shape == (4, 4)
    assert torch.allclose(outputs["pi_c"].sum(1), torch.ones(4), atol=1e-6)
    assert outputs["pi_c"][0, 3].item() == 0
    loss, terms = AERLEMLoss()(outputs, torch.tensor([0, 1, 2, 3]))
    assert set(terms) == {"content_ce", "expression_ce", "four_way_ce", "ah_aa_margin", "ah_margin", "aa_ranking"}
    loss.backward()
    assert model.classifier.weight.grad is not None


def test_window_statistics_shape_and_finiteness():
    hidden = torch.randn(2, 10, 6)
    mask = torch.tensor([[1] * 10, [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]])
    stats = AERLEM._window_statistics(hidden, mask, 4)
    assert stats.shape == (2, 36)
    assert torch.isfinite(stats).all()
