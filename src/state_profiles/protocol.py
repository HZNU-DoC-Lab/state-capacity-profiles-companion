from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn


ANALYSIS_ID = "nhb_02_architecture_perturbation_gates"
SCRIPT_NAME = "scripts/nhb_revision/02_architecture_perturbation_gates.py"
MODEL_FAMILIES = ["vanilla_rnn", "gru", "lstm"]
SEEDS = [11, 23, 37]
TASKS = ["nback", "go_nogo", "context_xor"]
HIDDEN_SIZES = [1, 2, 3, 4, 6, 8]
SEQ_LEN = 36
INPUT_DIM = 16
TRAIN_EPOCHS = 10
TRAIN_BATCHES = 5
TRAIN_BATCH_SIZE = 128
EVAL_BATCHES = 8
EVAL_BATCH_SIZE = 128
LR = 3e-3
N_PERMUTATIONS = 300
RNG_SEED = 20260611


@dataclass(frozen=True)
class StateConfig:
    name: str
    tau: float = 1.0
    lapse: float = 0.0
    hidden_noise_sigma: float = 0.0
    update_gain: float = 1.0
    memory_decay: float = 1.0


STATE_CONFIGS = [
    StateConfig("state_tau_mild", tau=1.4),
    StateConfig("state_tau_strong", tau=2.4),
    StateConfig("state_lapse_mild", lapse=0.06),
    StateConfig("state_lapse_strong", lapse=0.16),
    StateConfig("state_noise_mild", hidden_noise_sigma=0.06),
    StateConfig("state_noise_strong", hidden_noise_sigma=0.16),
    StateConfig("state_gain_mild", update_gain=0.75),
    StateConfig("state_gain_strong", update_gain=0.45),
    StateConfig("state_decay_mild", memory_decay=0.82),
    StateConfig("state_decay_strong", memory_decay=0.55),
    StateConfig("state_combined_mild", tau=1.4, lapse=0.04, hidden_noise_sigma=0.04, update_gain=0.8, memory_decay=0.85),
    StateConfig("state_combined_strong", tau=2.2, lapse=0.12, hidden_noise_sigma=0.12, update_gain=0.55, memory_decay=0.6),
]
BASE_STATE = StateConfig("baseline")


BASE_FEATURES = [
    "brier_score", "response_rate", "response_entropy", "lapse_proxy",
    "time_accuracy_slope", "early_late_accuracy_delta", "entropy_time_slope",
    "response_time_slope", "probability_volatility", "confidence_volatility",
    "error_transition_rate", "error_lag1_autocorrelation", "nback_load_accuracy_slope",
    "accuracy_nback", "accuracy_go_nogo", "accuracy_context_xor", "participation_ratio",
    "trajectory_radius", "mean_hidden_abs", "hidden_variability", "mean_hidden_step_norm",
    "sd_hidden_step_norm", "recurrent_rank_dyn", "spectral_radius", "local_memory_timescale",
    "latent_decoder_accuracy",
]
CONFOUNDS = ["mean_accuracy", "negative_log_likelihood"]



def validate_protocol(config):
    # Closed published designs. Configuration drift requires a separate version.
    expected=dict(architectures=MODEL_FAMILIES,seeds=SEEDS,legacy_widths=HIDDEN_SIZES,
        tasks=TASKS,batch=TRAIN_BATCH_SIZE,length=SEQ_LEN,input_dim=INPUT_DIM,lr=LR,
        paired_permutations=N_PERMUTATIONS,native_width32_stop=TRAIN_EPOCHS*TRAIN_BATCHES)
    for key,value in expected.items():
        if config.get(key)!=value:raise ValueError('Protocol mismatch: '+key)
    import hashlib,json
    if hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()!='2757224e9fb93ea3e9cc2ae7fa213687914e77b8e1bbc629ab43cc01a472feb9':
        raise ValueError('Unversioned change to the protocol')
