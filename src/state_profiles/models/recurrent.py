from __future__ import annotations


import numpy as np

import torch


from torch import nn


from state_profiles.protocol import BASE_STATE, INPUT_DIM, StateConfig


class ArtificialRNN(nn.Module):
    def __init__(self, model_family: str, hidden_size: int):
        super().__init__()
        self.model_family = model_family
        self.hidden_size = hidden_size
        if model_family == "vanilla_rnn":
            self.rnn = nn.RNN(INPUT_DIM, hidden_size, batch_first=True, nonlinearity="tanh")
        elif model_family == "gru":
            self.rnn = nn.GRU(INPUT_DIM, hidden_size, batch_first=True)
        elif model_family == "lstm":
            self.rnn = nn.LSTM(INPUT_DIM, hidden_size, batch_first=True)
        else:
            raise ValueError(model_family)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, state: StateConfig = BASE_STATE, return_hidden: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, _ = self.rnn(x)
        hidden = hidden * state.update_gain * state.memory_decay
        if state.hidden_noise_sigma > 0:
            hidden = hidden + torch.randn_like(hidden) * state.hidden_noise_sigma
        logits = self.out(hidden).squeeze(-1) / max(state.tau, 1e-4)
        return logits, hidden if return_hidden else torch.empty(0)

    def recurrence_matrix(self) -> np.ndarray:
        hh = self.rnn.weight_hh_l0.detach().cpu().numpy()
        h = self.hidden_size
        return hh[:h, :]


def masked_bce(prob: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    eps = 1e-6
    nll = -(y * torch.log(prob.clamp(eps, 1 - eps)) + (1 - y) * torch.log((1 - prob).clamp(eps, 1 - eps)))
    return (nll * mask).sum() / mask.sum().clamp_min(1.0)
