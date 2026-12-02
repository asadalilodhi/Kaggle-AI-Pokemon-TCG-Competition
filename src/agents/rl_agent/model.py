"""Action-masked Q-network over (state, option) pairs."""
from __future__ import annotations

import torch
import torch.nn as nn

from .features import OPTION_DIM, STATE_DIM


class MaskedDQN(nn.Module):
    """Scores legal options only; illegal moves are never evaluated.

    `state`:   [batch, STATE_DIM]
    `options`: [total legal options, OPTION_DIM]
    `owner`:   [total legal options], the batch row each option belongs to
    Equivalent to masking a padded action tensor with -inf, without the padding.
    """

    def __init__(self, hidden: int = 192):
        super().__init__()
        self.state_in = nn.Linear(STATE_DIM, hidden)
        self.option_in = nn.Linear(OPTION_DIM, hidden, bias=False)
        self.mid = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, state: torch.Tensor, options: torch.Tensor, owner: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.state_in(state)[owner] + self.option_in(options))
        return self.out(torch.relu(self.mid(h))).squeeze(-1)

    def export(self) -> dict:
        """Weights as numpy arrays for torch-free inference."""
        return {k.replace(".", "_"): v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()}
