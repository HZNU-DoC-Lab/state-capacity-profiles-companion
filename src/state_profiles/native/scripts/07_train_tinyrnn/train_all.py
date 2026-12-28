from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn


HIDDEN_SIZES = [1, 2, 3, 4, 6, 8]
SPLIT_STRATEGIES = ["participant_level", "session_blocked", "odd_even_miniblock"]
SEQ_LEN = 64
EPOCHS = 24
BATCH_SIZE = 64
LR = 3e-3
RNG_SEED = 20260529


@dataclass
class SplitData:
    name: str
    train_df: pd.DataFrame
    val_df: pd.DataFrame


class HumanGRU(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_dim, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.gru(x)
        return self.out(hidden).squeeze(-1)


def nll_from_prob(prob: np.ndarray, y: np.ndarray) -> np.ndarray:
    eps = 1e-6
    return -(y * np.log(np.clip(prob, eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - prob, eps, 1 - eps)))


def build_sequences(df: pd.DataFrame, feature_cols: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, pd.DataFrame]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    group_cols = ["dataset", "subject", "session_id", "task"]
    for group_key, group in df.groupby(group_cols, dropna=False, sort=True):
        group = group.sort_values(["timestamp", "trial_index"]).reset_index(drop=True)
        for start in range(0, len(group), SEQ_LEN):
            chunk = group.iloc[start : start + SEQ_LEN]
            x = np.zeros((SEQ_LEN, len(feature_cols)), dtype=np.float32)
            y = np.zeros(SEQ_LEN, dtype=np.float32)
            mask = np.zeros(SEQ_LEN, dtype=np.float32)
            n = len(chunk)
            x[:n] = chunk[feature_cols].to_numpy(dtype=np.float32)
            y[:n] = chunk["correct_numeric"].to_numpy(dtype=np.float32)
            mask[:n] = 1.0
            xs.append(x)
            ys.append(y)
            masks.append(mask)
            for offset, (_, row) in enumerate(chunk.iterrows()):
                meta_rows.append(
                    {
                        "sequence_index": len(xs) - 1,
                        "sequence_offset": offset,
                        "dataset": row["dataset"],
                        "subject": row["subject"],
                        "participant_id": row["participant_id"],
                        "session": row["session_id"],
                        "task": row["task"],
                        "trial_index": row["trial_index"],
                        "correct": row["correct_numeric"],
                        "rt": row["rt"],
                    }
                )

    return (
        torch.tensor(np.stack(xs), dtype=torch.float32),
        torch.tensor(np.stack(ys), dtype=torch.float32),
        torch.tensor(np.stack(masks), dtype=torch.float32),
        pd.DataFrame(meta_rows),
    )


def train_model(
    split_name: str,
    hidden_size: int,
    train_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    val_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    input_dim: int,
) -> tuple[HumanGRU, dict[str, Any], np.ndarray]:
    torch.manual_seed(RNG_SEED + hidden_size)
    model = HumanGRU(input_dim=input_dim, hidden_size=hidden_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    x_train, y_train, mask_train = train_tensors
    x_val, y_val, mask_val = val_tensors

    pos = float((y_train * mask_train).sum())
    neg = float(((1 - y_train) * mask_train).sum())
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)

    rng = np.random.default_rng(RNG_SEED + hidden_size + len(split_name))
    history = []
    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(x_train.shape[0])
        epoch_losses = []
        for start in range(0, len(order), BATCH_SIZE):
            idx = torch.tensor(order[start : start + BATCH_SIZE], dtype=torch.long)
            logits = model(x_train[idx])
            loss_raw = criterion(logits, y_train[idx])
            loss = (loss_raw * mask_train[idx]).sum() / mask_train[idx].sum().clamp_min(1.0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        history.append(float(np.mean(epoch_losses)))

    model.eval()
    with torch.no_grad():
        val_logits = model(x_val)
        val_prob = torch.sigmoid(val_logits).cpu().numpy()
        train_logits = model(x_train)
        train_prob = torch.sigmoid(train_logits).cpu().numpy()

    val_mask_np = mask_val.cpu().numpy().astype(bool)
    train_mask_np = mask_train.cpu().numpy().astype(bool)
    val_y_np = y_val.cpu().numpy()
    train_y_np = y_train.cpu().numpy()
    val_prob_flat = val_prob[val_mask_np]
    val_y_flat = val_y_np[val_mask_np]
    train_prob_flat = train_prob[train_mask_np]
    train_y_flat = train_y_np[train_mask_np]

    metrics = {
        "split_strategy": split_name,
        "hidden_size": hidden_size,
        "n_train_events": int(train_mask_np.sum()),
        "n_val_events": int(val_mask_np.sum()),
        "train_nll": float(nll_from_prob(train_prob_flat, train_y_flat).mean()),
        "val_nll": float(nll_from_prob(val_prob_flat, val_y_flat).mean()),
        "train_accuracy": float(((train_prob_flat >= 0.5) == train_y_flat).mean()),
        "val_accuracy": float(((val_prob_flat >= 0.5) == val_y_flat).mean()),
        "final_training_loss": float(history[-1]),
        "epochs": EPOCHS,
    }
    return model, metrics, val_prob


def flatten_predictions(val_meta: pd.DataFrame, val_prob: np.ndarray, hidden_size: int, split_name: str) -> pd.DataFrame:
    rows = []
    for _, row in val_meta.iterrows():
        prob = float(val_prob[int(row["sequence_index"]), int(row["sequence_offset"])])
        y = float(row["correct"])
        rows.append(
            {
                **row.to_dict(),
                "split_strategy": split_name,
                "hidden_size": hidden_size,
                "predicted_correct_probability": prob,
                "event_nll": float(nll_from_prob(np.array([prob]), np.array([y]))[0]),
                "predicted_correct": bool(prob >= 0.5),
            }
        )
    return pd.DataFrame(rows)


def subject_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, hidden, participant), group in predictions.groupby(["split_strategy", "hidden_size", "participant_id"]):
        y = group["correct"].to_numpy(dtype=float)
        prob = group["predicted_correct_probability"].to_numpy(dtype=float)
        rows.append(
            {
                "split_strategy": split,
                "hidden_size": hidden,
                "participant_id": participant,
                "dataset": ",".join(sorted(group["dataset"].astype(str).unique())),
                "subject": ",".join(sorted(group["subject"].astype(str).unique())),
                "n_val_events": int(len(group)),
                "val_nll": float(nll_from_prob(prob, y).mean()),
                "val_accuracy": float(((prob >= 0.5) == y).mean()),
            }
        )
    return pd.DataFrame(rows)


def build_model_selection(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = subject_metrics(predictions)
    primary = metrics[metrics["split_strategy"] == "odd_even_miniblock"].copy()
    selections = []
    for participant, group in primary.groupby("participant_id"):
        ranked = group.sort_values(["val_nll", "hidden_size"]).reset_index(drop=True)
        best = ranked.iloc[0].to_dict()
        margin = float(ranked.iloc[1]["val_nll"] - ranked.iloc[0]["val_nll"]) if len(ranked) > 1 else np.nan
        best.update(
            {
                "selected_hidden_size": int(best["hidden_size"]),
                "selection_rule": "lowest odd_even_miniblock validation NLL",
                "nll_margin_to_next_best": margin,
            }
        )
        selections.append(best)
    selection_df = pd.DataFrame(selections)
    return selection_df, metrics


def zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    std = values.std(ddof=0)
    if std == 0 or np.isnan(std):
        return values * 0.0
    return (values - values.mean()) / std


def build_capacity_coordinates(
    selection_df: pd.DataFrame,
    trainable: pd.DataFrame,
    subject_validation: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    multidim_rows = []
    coord = np.log2(selection_df["selected_hidden_size"].astype(float))
    z = (coord - coord.mean()) / (coord.std(ddof=0) if coord.std(ddof=0) > 0 else 1.0)
    for (_, row), coordinate, zcoord in zip(selection_df.iterrows(), coord, z):
        participant_events = trainable[trainable["participant_id"] == row["participant_id"]]
        validation = subject_validation[
            (subject_validation["participant_id"] == row["participant_id"])
            & (subject_validation["split_strategy"] == "odd_even_miniblock")
        ].copy()
        validation["log2_hidden"] = np.log2(validation["hidden_size"].astype(float))
        if len(validation) >= 3:
            nll_complexity_slope = robust_slope(validation["log2_hidden"].to_numpy(float), -validation["val_nll"].to_numpy(float))
            low = validation[validation["hidden_size"].isin([1, 2, 3])]["val_nll"].min()
            high = validation[validation["hidden_size"].isin([6, 8])]["val_nll"].min()
            high_capacity_nll_advantage = float(low - high) if not (np.isnan(low) or np.isnan(high)) else np.nan
        else:
            nll_complexity_slope = np.nan
            high_capacity_nll_advantage = np.nan
        task_accuracy = participant_events.groupby("task")["correct_numeric"].mean()
        cross_task_consistency = float(1.0 - task_accuracy.std(ddof=0)) if len(task_accuracy) > 1 else np.nan
        nback = participant_events[participant_events["task"] == "nback"]
        if len(nback) and nback["load_level"].nunique() > 1:
            load_robustness = robust_slope(nback["load_level"].to_numpy(float), nback["correct_numeric"].to_numpy(float))
        else:
            load_robustness = np.nan
        selection_confidence = float(row["nll_margin_to_next_best"])
        rows.append(
            {
                "participant_id": row["participant_id"],
                "dataset": row["dataset"],
                "subject": row["subject"],
                "selected_hidden_size": int(row["selected_hidden_size"]),
                "capacity_coordinate_log2_hidden": float(coordinate),
                "capacity_coordinate_z": float(zcoord),
                "selection_val_nll": float(row["val_nll"]),
                "selection_val_accuracy": float(row["val_accuracy"]),
                "nll_margin_to_next_best": selection_confidence,
                "n_training_eligible_events": int(len(participant_events)),
                "n_sessions": int(participant_events["session_id"].nunique()),
                "n_tasks": int(participant_events["task"].nunique()),
                "ann_gate_context": "capacity_interpretable_state_exploratory_ann_gate_failed",
            }
        )
        multidim_rows.append(
            {
                "participant_id": row["participant_id"],
                "dataset": row["dataset"],
                "subject": row["subject"],
                "selected_hidden_size": int(row["selected_hidden_size"]),
                "capacity_hidden_size_axis": float(coordinate),
                "capacity_hidden_size_axis_z": float(zcoord),
                "capacity_selection_confidence": selection_confidence,
                "capacity_complexity_preference_axis": nll_complexity_slope,
                "capacity_high_capacity_nll_advantage": high_capacity_nll_advantage,
                "capacity_load_robustness_axis": load_robustness,
                "capacity_cross_task_consistency_axis": cross_task_consistency,
                "capacity_information_quality": "high" if selection_confidence > 0.02 else "low_margin",
                "capacity_claim_status": "multidimensional_capacity_proxy_ann_capacity_partial_support",
            }
        )
    multidim = pd.DataFrame(multidim_rows)
    axis_cols = [
        "capacity_hidden_size_axis_z",
        "capacity_selection_confidence",
        "capacity_complexity_preference_axis",
        "capacity_high_capacity_nll_advantage",
        "capacity_load_robustness_axis",
        "capacity_cross_task_consistency_axis",
    ]
    for col in axis_cols:
        multidim[f"{col}_z"] = zscore(multidim[col])
    multidim["capacity_multidimensional_summary_z"] = multidim[[f"{col}_z" for col in axis_cols]].mean(axis=1, skipna=True)
    return pd.DataFrame(rows), multidim


def logit(value: float) -> float:
    value = min(max(value, 1e-4), 1 - 1e-4)
    return float(math.log(value / (1 - value)))


def robust_slope(x: np.ndarray, y: np.ndarray) -> float:
    valid = ~(np.isnan(x) | np.isnan(y))
    if valid.sum() < 3 or np.nanstd(x[valid]) == 0:
        return np.nan
    x_valid = x[valid]
    y_valid = y[valid]
    x_valid = (x_valid - x_valid.min()) / max(x_valid.max() - x_valid.min(), 1e-9)
    return float(np.polyfit(x_valid, y_valid, 1)[0])
