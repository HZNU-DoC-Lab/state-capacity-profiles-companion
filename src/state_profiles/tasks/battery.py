from __future__ import annotations

import math


import numpy as np

import torch


from state_profiles.protocol import INPUT_DIM, TASKS

def task_batch(task: str, batch_size: int, seq_len: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    x = np.zeros((batch_size, seq_len, INPUT_DIM), dtype=np.float32)
    y = np.zeros((batch_size, seq_len), dtype=np.float32)
    mask = np.ones((batch_size, seq_len), dtype=np.float32)
    load = np.zeros(batch_size, dtype=np.int64)
    if task == "nback":
        tokens = rng.integers(0, 6, size=(batch_size, seq_len))
        loads = rng.choice(np.array([1, 2, 3]), size=batch_size)
        for b in range(batch_size):
            n_back = int(loads[b])
            load[b] = n_back
            for t in range(seq_len):
                x[b, t, tokens[b, t]] = 1.0
                x[b, t, 12] = n_back / 3.0
                if t < n_back:
                    mask[b, t] = 0
                else:
                    y[b, t] = float(tokens[b, t] == tokens[b, t - n_back])
    elif task == "go_nogo":
        delay = 2
        cue = rng.integers(0, 3, size=(batch_size, seq_len))
        is_go = rng.random(size=(batch_size, seq_len)) < 0.5
        fatigue = np.linspace(0, 1, seq_len, dtype=np.float32)
        for b in range(batch_size):
            load[b] = delay
            for t in range(seq_len):
                if t < delay:
                    stim = rng.integers(0, 3)
                    mask[b, t] = 0
                elif is_go[b, t]:
                    stim = cue[b, t - delay]
                    y[b, t] = 1.0
                else:
                    stim = rng.choice([c for c in range(3) if c != cue[b, t - delay]])
                    y[b, t] = 0.0
                x[b, t, stim] = 1.0
                x[b, t, 9 + cue[b, t]] = 1.0
                x[b, t, 13] = fatigue[t]
    elif task == "context_xor":
        bit_a = rng.integers(0, 2, size=(batch_size, seq_len))
        bit_b = rng.integers(0, 2, size=(batch_size, seq_len))
        context = rng.integers(0, 2, size=(batch_size, 1))
        delay = 3
        for b in range(batch_size):
            load[b] = delay
            for t in range(seq_len):
                x[b, t, 6 + bit_a[b, t]] = 1.0
                x[b, t, 8 + bit_b[b, t]] = 1.0
                x[b, t, 14] = context[b, 0]
                x[b, t, 15] = delay / 4.0
                if t < delay:
                    mask[b, t] = 0.0
                else:
                    xor = bit_a[b, t - delay] ^ bit_b[b, t]
                    y[b, t] = float(xor if context[b, 0] else 1 - xor)
    else:
        raise ValueError(task)
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask), load


def mixed_batch(batch_size: int, seq_len: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str], np.ndarray]:
    per = math.ceil(batch_size / len(TASKS))
    xs, ys, masks, tasks, loads = [], [], [], [], []
    for task in TASKS:
        x, y, mask, load = task_batch(task, per, seq_len, rng)
        xs.append(x)
        ys.append(y)
        masks.append(mask)
        tasks.extend([task] * per)
        loads.extend(load.tolist())
    return torch.cat(xs)[:batch_size], torch.cat(ys)[:batch_size], torch.cat(masks)[:batch_size], tasks[:batch_size], np.asarray(loads[:batch_size])
