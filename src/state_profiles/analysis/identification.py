from __future__ import annotations


from typing import Any

import numpy as np
import pandas as pd

from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


from state_profiles.protocol import ANALYSIS_ID, BASE_FEATURES, CONFOUNDS, MODEL_FAMILIES, N_PERMUTATIONS, RNG_SEED, SCRIPT_NAME, TASKS


def residualize(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = df.copy()
    conf = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(df[CONFOUNDS]), columns=CONFOUNDS)
    for col in features:
        y = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        ok = np.isfinite(y)
        res = np.full_like(y, np.nan)
        if ok.sum() >= 3:
            lr = LinearRegression().fit(conf.loc[ok], y[ok])
            res[ok] = y[ok] - lr.predict(conf.loc[ok])
        out[col] = res
    return out


def X_frame(df: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    x = (df[BASE_FEATURES] if feature_set == "raw_fingerprint" else residualize(df, BASE_FEATURES)[BASE_FEATURES]).copy()
    for col in x.columns:
        if x[col].isna().all():
            x[col] = 0.0
    return x


def clf_pipe() -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, solver="liblinear", random_state=RNG_SEED))])


def reg_pipe() -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))])


def match_pairs(agents: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arch, seed), g in agents.groupby(["model_family", "seed"]):
        states = g[g.perturbation_class == "state"].copy()
        caps = g[g.perturbation_class == "capacity"].copy()
        for _, s in states.iterrows():
            caps["delta"] = (caps["mean_accuracy"] - s["mean_accuracy"]).abs()
            c = caps.sort_values("delta").iloc[0]
            if c["delta"] <= 0.20:
                match_id = f"{arch}_s{seed}_m{len(rows)}"
                rows.append({**s.to_dict(), "match_id": match_id, "label": 1, "label_name": "state"})
                rows.append({**c.to_dict(), "match_id": match_id, "label": 0, "label_name": "capacity"})
    return pd.DataFrame(rows)


def grouped_score(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    y_pred = np.zeros_like(y)
    y_prob = np.zeros(len(y), dtype=float)
    splitter = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    for tr, te in splitter.split(X, y, groups):
        model = clf_pipe().fit(X.iloc[tr], y[tr])
        y_pred[te] = model.predict(X.iloc[te])
        y_prob[te] = model.predict_proba(X.iloc[te])[:, 1]
    return {"balanced_accuracy": float(balanced_accuracy_score(y, y_pred)), "auc": float(roc_auc_score(y, y_prob)), "pred": y_pred, "prob": y_prob}


def run_gates(matched: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(RNG_SEED)
    rows, nulls = [], []
    scopes = [("overall", matched), *[(task, matched.copy()) for task in TASKS]]
    for arch in MODEL_FAMILIES:
        arch_df = matched[matched.model_family == arch]
        for scope_name, _ in scopes:
            task_df = arch_df if scope_name == "overall" else arch_df.dropna(subset=[f"accuracy_{scope_name}"])
            if len(task_df) < 20:
                continue
            for fs in ["raw_fingerprint", "residualized_fingerprint"]:
                X = X_frame(task_df, fs)
                y = task_df.label.to_numpy(int)
                groups = task_df.match_id.to_numpy()
                obs = grouped_score(X, y, groups)
                null = []
                for p in range(N_PERMUTATIONS):
                    yp = y.copy()
                    for group in np.unique(groups):
                        idx = np.where(groups == group)[0]
                        if len(idx) == 2 and rng.random() < 0.5:
                            yp[idx] = yp[idx[::-1]]
                    score = grouped_score(X, yp, groups)["balanced_accuracy"]
                    null.append(score)
                    nulls.append({"analysis_id": ANALYSIS_ID, "script_name": SCRIPT_NAME, "model_family": arch, "feature_set": fs, "task_family": scope_name, "target_axis": "state_vs_capacity", "permutation_index": p + 1, "metric": "balanced_accuracy", "metric_value": score})
                p95 = float(np.quantile(null, 0.95))
                perm_p = float((np.sum(np.asarray(null) >= obs["balanced_accuracy"]) + 1) / (len(null) + 1))
                rows.append({"analysis_id": ANALYSIS_ID, "script_name": SCRIPT_NAME, "model_family": arch, "feature_set": fs, "task_family": scope_name, "n_rows": len(task_df), "n_groups": task_df.match_id.nunique(), "balanced_accuracy": obs["balanced_accuracy"], "auc": obs["auc"], "permutation_p": perm_p, "null_95th_percentile": p95, "effect_over_null_ratio": obs["balanced_accuracy"] / max(p95, 1e-9), "control_status": "control_passed" if perm_p < 0.05 else "control_failed", "claim_strength": "strong" if obs["balanced_accuracy"] > 0.75 and perm_p < 0.05 else "negative", "interpretation": "True architecture-specific artificial perturbation family gate."})
    return pd.DataFrame(rows), pd.DataFrame(nulls)


def leave_one_arch(matched: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fs in ["raw_fingerprint", "residualized_fingerprint"]:
        for heldout in MODEL_FAMILIES:
            train = matched[matched.model_family != heldout]
            test = matched[matched.model_family == heldout]
            if len(test) < 10:
                continue
            model = clf_pipe().fit(X_frame(train, fs), train.label.to_numpy(int))
            y = test.label.to_numpy(int)
            prob = model.predict_proba(X_frame(test, fs))[:, 1]
            pred = (prob >= 0.5).astype(int)
            ba = float(balanced_accuracy_score(y, pred))
            auc = float(roc_auc_score(y, prob))
            rows.append({"analysis_id": ANALYSIS_ID, "script_name": SCRIPT_NAME, "heldout_model_family": heldout, "feature_set": fs, "task_family": "overall", "n_train": len(train), "n_test": len(test), "balanced_accuracy": ba, "auc": auc, "decision_rule_pass": ba > 0.70, "claim_strength": "strong" if ba > 0.70 else "negative", "interpretation": "True held-out architecture evaluation."})
    return pd.DataFrame(rows)


def hybrid_recovery(agents: pd.DataFrame) -> pd.DataFrame:
    rows = []
    hybrids = agents[agents.perturbation_class == "hybrid"].copy()
    for arch, df in hybrids.groupby("model_family"):
        for fs in ["raw_fingerprint", "residualized_fingerprint"]:
            for analysis_type, target in [("hybrid_state_axis", "state_severity"), ("hybrid_capacity_axis", "capacity_level")]:
                data = df.dropna(subset=[target])
                X = X_frame(data, fs)
                y = data[target].to_numpy(float)
                groups = data.seed.to_numpy()
                pred = np.zeros(len(data))
                splitter = GroupKFold(n_splits=min(3, len(np.unique(groups))))
                for tr, te in splitter.split(X, y, groups):
                    model = reg_pipe().fit(X.iloc[tr], y[tr])
                    pred[te] = model.predict(X.iloc[te])
                rho, p = stats.spearmanr(pred, y)
                rows.append({"analysis_id": ANALYSIS_ID, "script_name": SCRIPT_NAME, "model_family": arch, "analysis_type": analysis_type, "feature_set": fs, "target_axis": target, "n_hybrid_agents": len(data), "spearman_rho": rho, "bootstrap_ci_low": "", "bootstrap_ci_high": "", "nominal_p_value": p, "pass_gate": bool(np.isfinite(rho) and abs(rho) > 0.40 and p < 0.05), "claim_strength": "strong" if np.isfinite(rho) and abs(rho) > 0.40 and p < 0.05 else "failed_gate", "interpretation": "True architecture-specific hybrid scalar recovery."})
    return pd.DataFrame(rows)
