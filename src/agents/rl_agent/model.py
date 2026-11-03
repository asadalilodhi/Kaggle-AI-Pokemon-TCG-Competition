"""Deep Q-Network / Policy Network with invalid action masking (Member 3)."""
from __future__ import annotations

import torch
import torch.nn as nn


class MaskedDQN(nn.Module):
    """Feedforward network with invalid action masking.

    Inputs:
        state_tensor: [batch_size, state_dim]
        action_mask: [batch_size, max_actions] (1 for legal, 0 for illegal)
    """

    def __init__(self, state_dim: int = 15, max_actions: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.max_actions = max_actions

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, max_actions),
        )

    def forward(self, state: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Compute Q-values or logits with invalid action masking."""
        raw_values = self.net(state)

        if mask is not None:
            # Set illegal actions to a very large negative value
            masked_values = torch.where(mask > 0.5, raw_values, torch.tensor(-1e9, device=raw_values.device))
            return masked_values

        return raw_values

