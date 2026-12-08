"""Seeded model wrappers with the recovered hyperparameters.

LightGBM, XGBoost, and CatBoost are imported lazily so the scaffold's structure
and self-checks work on a machine without the OpenMP runtime.  On macOS the
LightGBM/XGBoost imports require ``libomp`` (``brew install libomp``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


@dataclass
class TrainedModel:
    model: Any
    selected_rounds: int
    family: str


def _base_lgb_params(params: dict[str, Any], seed: int, threads: int) -> dict[str, Any]:
    out = {
        key: value
        for key, value in params.items()
        if key not in {"weighted", "scale_pos_weight", "num_threads", "seed"}
    }
    out["seed"] = int(seed)
    out["num_threads"] = int(threads)
    out["verbosity"] = int(out.get("verbosity", -1))
    return out


def train_lightgbm(
    X_train: pd.DataFrame | np.ndarray,
    y_train: np.ndarray,
    X_val: pd.DataFrame | np.ndarray | None,
    y_val: np.ndarray | None,
    params: dict[str, Any],
    rounds: int,
    early_stopping: int = 0,
    categorical: list[str] | None = None,
    sample_weight: np.ndarray | None = None,
) -> TrainedModel:
    """Train LightGBM with fixed rounds and optional validation early stopping."""
    import lightgbm as lgb

    categorical = categorical or []
    train_set = lgb.Dataset(
        X_train,
        label=y_train,
        weight=sample_weight,
        categorical_feature=categorical,
        free_raw_data=False,
    )
    valid_sets = None
    callbacks = [lgb.log_evaluation(0)]
    if X_val is not None and y_val is not None and early_stopping > 0:
        valid_sets = [
            lgb.Dataset(
                X_val,
                label=y_val,
                reference=train_set,
                categorical_feature=categorical,
                free_raw_data=False,
            )
        ]
        callbacks.append(lgb.early_stopping(early_stopping, verbose=False))
    model = lgb.train(
        params,
        train_set,
        num_boost_round=int(rounds),
        valid_sets=valid_sets,
        callbacks=callbacks,
    )
    selected = int(getattr(model, "best_iteration", 0) or rounds)
    return TrainedModel(model=model, selected_rounds=selected, family="lightgbm")


def predict_lightgbm(
    model: Any, X: pd.DataFrame | np.ndarray, best_iteration: bool = True
) -> np.ndarray:
    iteration = int(getattr(model, "best_iteration", 0) or 0)
    if best_iteration and iteration > 0:
        return np.asarray(model.predict(X, num_iteration=iteration), dtype=float)
    return np.asarray(model.predict(X), dtype=float)


def fit_lightgbm_params(
    config: dict[str, Any], section: str, y_train: np.ndarray, weighted: bool
) -> dict[str, Any]:
    params = dict(config["models"][section])
    resolved = _base_lgb_params(
        params,
        seed=int(config["models"].get("seed", 42)),
        threads=int(config["models"].get("num_threads", -1)),
    )
    if weighted:
        pos = int(np.asarray(y_train, dtype=np.int8).sum())
        neg = len(y_train) - pos
        resolved["scale_pos_weight"] = neg / max(pos, 1)
    return resolved


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame | None,
    y_val: np.ndarray | None,
    params: dict[str, Any],
    rounds: int,
    early_stopping: int = 0,
    weighted: bool = False,
    seed: int = 42,
    threads: int = -1,
) -> TrainedModel:
    """Recovered XGBoost configuration, not part of the final blend."""
    import xgboost as xgb

    out = {
        key: value
        for key, value in params.items()
        if key not in {"weighted", "scale_pos_weight", "nthread", "seed"}
    }
    out["seed"] = int(seed)
    out["nthread"] = int(threads)
    if weighted:
        pos = int(y_train.sum())
        neg = len(y_train) - pos
        out["scale_pos_weight"] = neg / max(pos, 1)

    dtrain = xgb.DMatrix(X_train, label=y_train)
    evals = []
    kwargs: dict[str, Any] = {}
    if X_val is not None and y_val is not None and early_stopping > 0:
        evals = [(xgb.DMatrix(X_val, label=y_val), "validation")]
        kwargs["early_stopping_rounds"] = int(early_stopping)
    model = xgb.train(
        out,
        dtrain,
        num_boost_round=int(rounds),
        evals=evals,
        verbose_eval=False,
        **kwargs,
    )
    best = int(getattr(model, "best_iteration", rounds - 1) + 1)
    return TrainedModel(model=model, selected_rounds=best, family="xgboost")


def predict_xgboost(model: Any, X: pd.DataFrame) -> np.ndarray:
    import xgboost as xgb

    best = int(getattr(model, "best_iteration", 0) + 1)
    return np.asarray(
        model.predict(xgb.DMatrix(X), iteration_range=(0, best)), dtype=float
    )


def train_catboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame | None,
    y_val: np.ndarray | None,
    params: dict[str, Any],
    iterations: int,
    early_stopping: int = 0,
    categorical: list[str] | None = None,
    seed: int = 42,
) -> TrainedModel:
    """Recovered CatBoost configuration; run artifacts were not preserved."""
    from catboost import CatBoostClassifier, Pool

    categorical = categorical or []
    cat_indices = [X_train.columns.get_loc(col) for col in categorical]
    model = CatBoostClassifier(
        iterations=int(iterations),
        learning_rate=float(params["learning_rate"]),
        depth=int(params["depth"]),
        l2_leaf_reg=float(params["l2_leaf_reg"]),
        loss_function=str(params["loss_function"]),
        eval_metric=str(params["eval_metric"]),
        random_seed=int(seed),
        random_strength=float(params["random_strength"]),
        bootstrap_type=str(params["bootstrap_type"]),
        subsample=float(params["subsample"]),
        thread_count=int(params.get("thread_count", -1)),
        allow_writing_files=bool(params.get("allow_writing_files", False)),
        verbose=int(params.get("verbose", 0)),
    )
    train_pool = Pool(X_train, y_train, cat_features=cat_indices)
    if X_val is not None and y_val is not None and early_stopping > 0:
        val_pool = Pool(X_val, y_val, cat_features=cat_indices)
        model.fit(
            train_pool,
            eval_set=val_pool,
            early_stopping_rounds=int(early_stopping),
            use_best_model=True,
        )
        selected = int(model.get_best_iteration() + 1)
    else:
        model.fit(train_pool)
        selected = int(iterations)
    return TrainedModel(model=model, selected_rounds=selected, family="catboost")


def predict_catboost(model: Any, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)


def train_domain_adapted(
    X_source: pd.DataFrame,
    y_source: np.ndarray,
    X_target: pd.DataFrame,
    config: dict[str, Any],
    categorical: list[str],
) -> tuple[dict[float, TrainedModel], np.ndarray, dict[str, float]]:
    """Recovered transductive domain reweighting.

    A classifier separates source from target features.  Source rows are
    reweighted by source odds times the source/target size correction, clipped,
    normalized to mean one, then raised to ``alpha`` and passed to the fraud
    model.  Target labels are never used.
    """
    import lightgbm as lgb

    domain_cfg = dict(config["models"]["domain"])
    seed = int(config["models"].get("seed", 42))
    threads = int(config["models"].get("num_threads", -1))
    clip_low = float(domain_cfg.get("clip_low", 0.20))
    clip_high = float(domain_cfg.get("clip_high", 5.00))

    x_domain = pd.concat([X_source, X_target], ignore_index=True)
    y_domain = np.r_[
        np.zeros(len(X_source), dtype=np.int8),
        np.ones(len(X_target), dtype=np.int8),
    ]
    domain_params = {
        key: value
        for key, value in domain_cfg.items()
        if key
        not in {
            "clip_low",
            "clip_high",
            "alphas",
            "objective",
            "metric",
        }
    }
    domain_params["objective"] = "binary"
    domain_params["metric"] = "auc"
    domain_params["seed"] = seed
    domain_params["num_threads"] = threads
    domain_params["verbosity"] = int(domain_params.get("verbosity", -1))
    domain_model = lgb.train(
        domain_params,
        lgb.Dataset(
            x_domain,
            label=y_domain,
            categorical_feature=categorical,
            free_raw_data=False,
        ),
        num_boost_round=int(config["models"]["final_rounds"]["domain_classifier"]),
    )

    domain_prob = domain_model.predict(x_domain)
    source_prob = np.clip(domain_model.predict(X_source), 1e-5, 1 - 1e-5)
    target_prob = np.clip(domain_model.predict(X_target), 1e-5, 1 - 1e-5)
    prior_correction = len(X_source) / max(len(X_target), 1)
    raw_weights = (source_prob / (1 - source_prob)) * prior_correction
    clipped = np.clip(raw_weights, clip_low, clip_high)
    weights = clipped / max(float(np.mean(clipped)), 1e-12)

    fraud_params = _base_lgb_params(
        config["models"]["base"], seed=seed, threads=threads
    )
    models: dict[float, TrainedModel] = {}
    for alpha in domain_cfg.get("alphas", [0.75, 1.0]):
        if float(alpha) == 0:
            sample_weight = None
        else:
            sample_weight = np.power(weights, float(alpha))
            sample_weight = sample_weight / max(float(np.mean(sample_weight)), 1e-12)
        model = train_lightgbm(
            X_source,
            y_source,
            None,
            None,
            fraud_params,
            rounds=int(config["models"]["final_rounds"]["domain_fraud"]),
            early_stopping=0,
            categorical=categorical,
            sample_weight=sample_weight,
        )
        models[float(alpha)] = model

    info = {
        "domain_auc_train_pool": float(roc_auc_score(y_domain, domain_prob)),
        "source_domain_prob_mean": float(np.mean(source_prob)),
        "target_domain_prob_mean": float(np.mean(target_prob)),
        "weight_min": float(np.min(weights)),
        "weight_p50": float(np.quantile(weights, 0.50)),
        "weight_max": float(np.max(weights)),
    }
    return models, weights, info
