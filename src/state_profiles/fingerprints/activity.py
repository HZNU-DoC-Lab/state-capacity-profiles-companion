from __future__ import annotations


from typing import Any

import numpy as np

import torch


from sklearn.linear_model import LogisticRegression


from state_profiles.protocol import EVAL_BATCHES, EVAL_BATCH_SIZE, SEQ_LEN, StateConfig, TASKS
from state_profiles.tasks.battery import mixed_batch
from state_profiles.models.recurrent import ArtificialRNN
from state_profiles.interventions.output import apply_lapse


def slope(pairs: list[tuple[int | float, float]]) -> float:
    if len(pairs) < 3:
        return np.nan
    x = np.asarray([p[0] for p in pairs], dtype=float)
    y = np.asarray([p[1] for p in pairs], dtype=float)
    x = (x - x.min()) / max(x.max() - x.min(), 1.0)
    return float(np.polyfit(x, y, 1)[0])


def dynamics_features(model: ArtificialRNN, hidden: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    centered = hidden - hidden.mean(axis=0, keepdims=True)
    cov = np.atleast_2d(np.cov(centered.T)) if centered.shape[0] > 1 else np.zeros((hidden.shape[1], hidden.shape[1]))
    eig = np.linalg.eigvalsh(cov).clip(min=0)
    participation = float((eig.sum() ** 2) / np.sum(eig**2)) if np.sum(eig**2) > 0 else 0.0
    matrix = model.recurrence_matrix()
    singular = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.sum(singular > max(singular.max(initial=0.0) * 1e-3, 1e-8)))
    try:
        spectral = float(np.max(np.abs(np.linalg.eigvals(matrix))))
    except np.linalg.LinAlgError:
        spectral = np.nan
    decoder = np.nan
    if hidden.shape[0] > 50 and len(np.unique(labels)) == 2:
        try:
            idx = np.random.default_rng(17).choice(hidden.shape[0], min(2000, hidden.shape[0]), replace=False)
            split = int(len(idx) * 0.7)
            clf = LogisticRegression(max_iter=200, solver="liblinear").fit(hidden[idx[:split]], labels[idx[:split]])
            decoder = float(clf.score(hidden[idx[split:]], labels[idx[split:]]))
        except Exception:
            decoder = np.nan
    return {
        "participation_ratio": participation,
        "trajectory_radius": float(np.sqrt(np.mean(np.sum(centered**2, axis=1)))),
        "mean_hidden_abs": float(np.mean(np.abs(hidden))),
        "hidden_variability": float(np.mean(np.std(hidden, axis=0))),
        "recurrent_rank_dyn": rank,
        "spectral_radius": spectral,
        "local_memory_timescale": float(-1 / np.log(min(max(spectral, 1e-6), 0.999999))) if spectral > 0 else np.nan,
        "latent_decoder_accuracy": decoder,
    }


def evaluate(model: ArtificialRNN, model_family: str, hidden_size: int, seed: int, state: StateConfig, agent_id: str) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 1000)
    model.eval()
    probs, ys, masks, hiddens, tasks, loads = [], [], [], [], [], []
    with torch.no_grad():
        for _ in range(EVAL_BATCHES):
            x, y, mask, task_names, load = mixed_batch(EVAL_BATCH_SIZE, SEQ_LEN, rng)
            logits, hidden = model(x, state=state, return_hidden=True)
            prob = apply_lapse(torch.sigmoid(logits), state.lapse)
            probs.append(prob.cpu().numpy())
            ys.append(y.cpu().numpy())
            masks.append(mask.cpu().numpy())
            hiddens.append(hidden.cpu().numpy())
            tasks.extend(task_names)
            loads.extend(load.tolist())
    prob = np.concatenate(probs)
    y = np.concatenate(ys)
    mask = np.concatenate(masks).astype(bool)
    hidden = np.concatenate(hiddens)
    valid_prob, valid_y = prob[mask], y[mask]
    pred = (valid_prob >= 0.5).astype(float)
    eps = 1e-6
    nll = -(valid_y * np.log(np.clip(valid_prob, eps, 1 - eps)) + (1 - valid_y) * np.log(np.clip(1 - valid_prob, eps, 1 - eps)))
    entropy = -(valid_prob * np.log2(np.clip(valid_prob, eps, 1 - eps)) + (1 - valid_prob) * np.log2(np.clip(1 - valid_prob, eps, 1 - eps)))
    confident = np.abs(valid_prob - 0.5) >= 0.35
    errors = (pred != valid_y).astype(float)
    time_acc, time_ent, time_resp = [], [], []
    for t in range(prob.shape[1]):
        tm = mask[:, t]
        if tm.any():
            pp, yy = prob[:, t][tm], y[:, t][tm]
            time_acc.append((t, float(np.mean((pp >= 0.5) == yy))))
            ee = -(pp * np.log2(np.clip(pp, eps, 1 - eps)) + (1 - pp) * np.log2(np.clip(1 - pp, eps, 1 - eps)))
            time_ent.append((t, float(np.mean(ee))))
            time_resp.append((t, float(np.mean(pp >= 0.5))))
    adj = mask[:, 1:] & mask[:, :-1]
    error_seq = ((prob >= 0.5) != y).astype(float)
    if adj.any():
        prev_e = error_seq[:, :-1][adj]
        next_e = error_seq[:, 1:][adj]
        err_trans = float(np.mean((prev_e == 1) & (next_e == 1)))
        err_auto = float(np.corrcoef(prev_e, next_e)[0, 1]) if np.std(prev_e) > 0 and np.std(next_e) > 0 else np.nan
        step_norm = np.linalg.norm(np.diff(hidden, axis=1), axis=2)[adj]
    else:
        err_trans = err_auto = np.nan
        step_norm = np.asarray([np.nan])
    flat_task = np.repeat(np.asarray(tasks), SEQ_LEN)[mask.reshape(-1)]
    flat_load = np.repeat(np.asarray(loads), SEQ_LEN)[mask.reshape(-1)]
    flat_prob = prob.reshape(-1)[mask.reshape(-1)]
    flat_y = y.reshape(-1)[mask.reshape(-1)]
    by_task: dict[str, float] = {}
    for task in TASKS:
        tm = flat_task == task
        by_task[f"accuracy_{task}"] = float(np.mean((flat_prob[tm] >= 0.5) == flat_y[tm])) if tm.any() else np.nan
    load_pairs = []
    nback = flat_task == "nback"
    for load in sorted(set(flat_load[nback].tolist())):
        lm = nback & (flat_load == load)
        if lm.any():
            load_pairs.append((load, float(np.mean((flat_prob[lm] >= 0.5) == flat_y[lm]))))
    flat_hidden = hidden[mask]
    dyn = dynamics_features(model, flat_hidden, flat_y)
    row = {
        "agent_id": agent_id,
        "model_family": model_family,
        "hidden_size": hidden_size,
        "seed": seed,
        "state_name": state.name,
        "tau": state.tau,
        "lapse": state.lapse,
        "hidden_noise_sigma": state.hidden_noise_sigma,
        "update_gain": state.update_gain,
        "memory_decay": state.memory_decay,
        "state_severity": float(abs(np.log(state.tau)) + state.lapse + state.hidden_noise_sigma + (1 - state.update_gain) + (1 - state.memory_decay)),
        "capacity_level": float(np.log2(hidden_size)),
        "mean_accuracy": float(np.mean(pred == valid_y)),
        "negative_log_likelihood": float(np.mean(nll)),
        "brier_score": float(np.mean((valid_prob - valid_y) ** 2)),
        "response_rate": float(np.mean(pred)),
        "response_entropy": float(np.mean(entropy)),
        "lapse_proxy": float(np.mean(errors[confident])) if confident.any() else np.nan,
        "time_accuracy_slope": slope(time_acc),
        "early_late_accuracy_delta": float(np.mean((prob[:, -12:][mask[:, -12:]] >= 0.5) == y[:, -12:][mask[:, -12:]]) - np.mean((prob[:, :12][mask[:, :12]] >= 0.5) == y[:, :12][mask[:, :12]])),
        "entropy_time_slope": slope(time_ent),
        "response_time_slope": slope(time_resp),
        "probability_volatility": float(np.mean(np.abs(np.diff(prob, axis=1)[adj]))) if adj.any() else np.nan,
        "confidence_volatility": float(np.std(np.abs(valid_prob - 0.5))),
        "error_transition_rate": err_trans,
        "error_lag1_autocorrelation": err_auto,
        "sequential_dependence": np.nan,
        "nback_load_accuracy_slope": slope(load_pairs),
        "n_eval_events": int(len(valid_y)),
        "mean_hidden_step_norm": float(np.nanmean(step_norm)),
        "sd_hidden_step_norm": float(np.nanstd(step_norm)),
    }
    row.update(by_task)
    row.update(dyn)
    return row
