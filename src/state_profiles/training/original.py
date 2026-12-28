from __future__ import annotations


import numpy as np

import torch


from state_profiles.protocol import LR, MODEL_FAMILIES, SEQ_LEN, TRAIN_BATCHES, TRAIN_BATCH_SIZE, TRAIN_EPOCHS
from state_profiles.tasks.battery import mixed_batch
from state_profiles.models.recurrent import ArtificialRNN, masked_bce


def train_agent(model_family: str, hidden_size: int, seed: int) -> tuple[ArtificialRNN, float]:
    torch.manual_seed(seed + hidden_size + 37 * MODEL_FAMILIES.index(model_family))
    rng = np.random.default_rng(seed + hidden_size)
    model = ArtificialRNN(model_family, hidden_size)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    losses: list[float] = []
    model.train()
    for _ in range(TRAIN_EPOCHS):
        for _ in range(TRAIN_BATCHES):
            x, y, mask, _, _ = mixed_batch(TRAIN_BATCH_SIZE, SEQ_LEN, rng)
            logits, _ = model(x)
            loss = masked_bce(torch.sigmoid(logits), y, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
    return model, float(np.mean(losses[-TRAIN_BATCHES:]))
