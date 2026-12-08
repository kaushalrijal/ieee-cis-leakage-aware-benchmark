"""End-to-end reconstruction runner and deterministic self-check.

Examples
--------
    python -m src.run_pipeline --config configs/experiment.yaml --selfcheck
    python -m src.run_pipeline --config configs/experiment.yaml --max-rows 5000
    python -m src.run_pipeline --config configs/experiment.yaml --delays 0,7,14,30

The full dataset is 590,540 rows; the holdout is physically label-masked.  The
holdout labels are used only after the validation policy (blend weights,
threshold, amount alpha, calibration) has been frozen.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from . import blend_search, bootstrap, entities, evaluate, features, models, split

VIEW_COMPONENT = {
    "base": "base",
    "row": "graph_row",
    "static_graph": "static_graph",
    "temporal_graph": "graph_temporal",
}


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("config must be a mapping")
    return config


def set_seeds(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))


def _resolve(config: dict[str, Any], config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path).resolve()
    root = path.parent.parent
    data_dir = os.environ.get("IEEE_CIS_DATA_DIR", config["data"]["data_dir"])
    if data_dir:
        candidate = Path(data_dir).expanduser()
        if not candidate.is_absolute():
            candidate = (root / candidate).resolve()
        config["data"]["data_dir"] = str(candidate)
    output_dir = Path(config["project"].get("output_dir", "artifacts")).expanduser()
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    config["project"]["output_dir"] = str(output_dir.resolve())
    return config


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, pd.DataFrame):
        return _jsonable(value.to_dict(orient="records"))
    if isinstance(value, pd.Series):
        return _jsonable(value.to_dict())
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _training_rounds(config: dict[str, Any], view: str, stage: str) -> int:
    key = "base" if view == "base" else "graph"
    if stage == "validation":
        training = config["models"].get("training_rounds", {})
        if key in training:
            return int(training[key])
    return int(config["models"]["final_rounds"][key])


def _train_view(
    matrices: features.ViewMatrices,
    view: str,
    config: dict[str, Any],
    stage: str,
) -> tuple[models.TrainedModel, np.ndarray]:
    if len(matrices.y_train) == 0:
        raise ValueError(
            f"no mature training rows for view={view}, delay={matrices.label_delay_days}; "
            "use a longer training window or a shorter label delay"
        )
    section = "base" if view == "base" else "graph"
    weighted = bool(config["models"][section].get("weighted", False))
    params = models.fit_lightgbm_params(config, section, matrices.y_train, weighted)
    rounds = _training_rounds(config, view, stage)
    early = 0
    if stage == "validation":
        early = int(config["models"]["early_stopping"].get(section, 0))
        if matrices.y_eval is None or len(np.unique(matrices.y_eval)) < 2:
            early = 0
    native_categorical = bool(
        config["features"].get(
            "native_categorical", config["models"].get("native_categorical", False)
        )
    )
    trained = models.train_lightgbm(
        matrices.X_train,
        matrices.y_train,
        matrices.X_eval if early else None,
        matrices.y_eval if early else None,
        params,
        rounds=rounds,
        early_stopping=early,
        categorical=matrices.categorical if native_categorical else [],
    )
    scores = models.predict_lightgbm(
        trained.model, matrices.X_eval, best_iteration=(early > 0)
    )
    return trained, scores


def _component_name(alpha: float) -> str:
    return f"domain{int(round(float(alpha) * 100)):03d}"


def _stage_one(
    config: dict[str, Any], bundle: split.SplitBundle, delay: int
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    enabled = set(config["models"].get("enabled", []))
    view_summaries: dict[str, Any] = {}
    val_scores: dict[str, np.ndarray] = {}
    selected_rounds: dict[str, int] = {}
    base_matrices = None

    for view in config["features"]["views"]:
        if view not in enabled:
            continue
        matrices = features.build_view_matrices(
            bundle.train, bundle.validation, view, config, delay
        )
        view_summaries[view] = matrices.summary()
        if view == "base":
            base_matrices = matrices
        trained, scores = _train_view(matrices, view, config, "validation")
        component = VIEW_COMPONENT[view]
        val_scores[component] = scores
        selected_rounds[component] = int(trained.selected_rounds)

    domain_info: dict[str, Any] = {}
    if "domain" in enabled:
        if base_matrices is None:
            raise RuntimeError("domain adaptation requires the base view")
        domain_categorical = (
            base_matrices.categorical
            if bool(
                config["features"].get(
                    "native_categorical",
                    config["models"].get("native_categorical", False),
                )
            )
            else []
        )
        domain_models, _, domain_info = models.train_domain_adapted(
            base_matrices.X_train,
            base_matrices.y_train,
            base_matrices.X_eval,
            config,
            domain_categorical,
        )
        for alpha, trained in domain_models.items():
            val_scores[_component_name(alpha)] = models.predict_lightgbm(
                trained.model, base_matrices.X_eval, best_iteration=False
            )
            selected_rounds[_component_name(alpha)] = int(trained.selected_rounds)

    missing = [
        name
        for name in ("base", "graph_row", "graph_temporal", "domain075")
        if name not in val_scores
    ]
    if missing:
        raise RuntimeError(f"missing required blend components on validation: {missing}")

    val_frame = bundle.validation[
        ["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]
    ].copy()
    for name, scores in val_scores.items():
        val_frame[name] = scores
    return val_frame, view_summaries, {
        "selected_rounds": selected_rounds,
        "domain": domain_info,
    }


def _stage_two(
    config: dict[str, Any],
    bundle: split.SplitBundle,
    delay: int,
    stage_one_rounds: dict[str, int],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    train_all = (
        pd.concat([bundle.train, bundle.validation], ignore_index=True)
        .sort_values(["TransactionDT", "TransactionID"], kind="mergesort")
        .reset_index(drop=True)
    )
    holdout = bundle.holdout
    enabled = set(config["models"].get("enabled", []))
    holdout_scores: dict[str, np.ndarray] = {}
    view_summaries: dict[str, Any] = {}
    final_rounds: dict[str, int] = {}
    base_matrices = None

    for view in config["features"]["views"]:
        if view not in enabled:
            continue
        matrices = features.build_view_matrices(train_all, holdout, view, config, delay)
        view_summaries[view] = matrices.summary()
        if view == "base":
            base_matrices = matrices
        trained, scores = _train_view(matrices, view, config, "final")
        component = VIEW_COMPONENT[view]
        holdout_scores[component] = scores
        final_rounds[component] = int(trained.selected_rounds)

    domain_info: dict[str, Any] = {}
    if "domain" in enabled:
        if base_matrices is None:
            raise RuntimeError("domain adaptation requires the base view")
        domain_categorical = (
            base_matrices.categorical
            if bool(
                config["features"].get(
                    "native_categorical",
                    config["models"].get("native_categorical", False),
                )
            )
            else []
        )
        domain_models, _, domain_info = models.train_domain_adapted(
            base_matrices.X_train,
            base_matrices.y_train,
            base_matrices.X_eval,
            config,
            domain_categorical,
        )
        for alpha, trained in domain_models.items():
            holdout_scores[_component_name(alpha)] = models.predict_lightgbm(
                trained.model, base_matrices.X_eval, best_iteration=False
            )
            final_rounds[_component_name(alpha)] = int(trained.selected_rounds)

    missing = [
        name
        for name in ("base", "graph_row", "graph_temporal", "domain075")
        if name not in holdout_scores
    ]
    if missing:
        raise RuntimeError(f"missing required blend components on holdout: {missing}")

    holdout_frame = bundle.holdout[
        ["TransactionID", "TransactionDT", "TransactionAmt"]
    ].copy()
    for name, scores in holdout_scores.items():
        holdout_frame[name] = scores
    return holdout_frame, view_summaries, {
        "final_rounds": final_rounds,
        "stage_one_selected_rounds": stage_one_rounds,
        "domain": domain_info,
    }


def _policy_metrics(
    truth: pd.DataFrame,
    scores: np.ndarray,
    budget: float,
    convention: str,
    review_cost: float,
    selected: np.ndarray,
    label: str,
) -> dict[str, Any]:
    y = truth["isFraud"].to_numpy(dtype=np.int8)
    amounts = truth["TransactionAmt"].to_numpy(dtype=float)
    out = evaluate.metrics_from_indices(
        y,
        amounts,
        selected,
        scores=scores,
        review_cost=review_cost,
        budget=budget,
        convention=convention,
    )
    out["policy"] = label
    return out


def _run_delay(
    config: dict[str, Any],
    bundle: split.SplitBundle,
    delay: int,
    skip_bootstrap: bool,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame] | None]:
    print(f"\n=== label_delay_days={delay} ===", flush=True)
    budget = float(config["budget"]["rate"])
    convention = str(config["budget"]["convention"])
    review_cost = float(config["budget"]["review_cost"])

    val_frame, val_views, stage_one_meta = _stage_one(config, bundle, delay)
    candidates = blend_search.search_candidates(
        val_frame, budget=budget, convention=convention, review_cost=review_cost
    )
    winner = blend_search.select_winner(
        candidates, metric=str(config["blend"]["selection_metric"])
    )
    winner_weights = winner["weights"]
    print(
        f"validation winner: {winner['selector']} weights={winner_weights} "
        f"net={winner['val_net_savings']:.3f}",
        flush=True,
    )

    alpha, amount_curve = blend_search.amount_alpha_curve(
        val_frame,
        winner_weights,
        alphas=[float(v) for v in config["amount"]["alphas"]],
        budget=float(config["amount"]["budget"]),
        convention=str(config["amount"]["convention"]),
        review_cost=review_cost,
    )
    winner_val_score = blend_search.blend_score(val_frame, winner_weights)
    frozen_threshold = evaluate.freeze_threshold(
        winner_val_score, budget=budget, convention=convention
    )

    holdout_frame, holdout_views, stage_two_meta = _stage_two(
        config, bundle, delay, stage_one_meta["selected_rounds"]
    )
    truth = bundle.holdout_truth.copy().reset_index(drop=True)
    keyed_holdout = entities.add_graph_keys(bundle.holdout.copy())
    truth["full_card"] = keyed_holdout["full_card"].to_numpy()
    if not np.array_equal(
        truth["TransactionID"].to_numpy(),
        holdout_frame["TransactionID"].to_numpy(),
    ):
        raise AssertionError("holdout truth and score rows are misaligned")

    y = truth["isFraud"].to_numpy(dtype=np.int8)
    amounts = truth["TransactionAmt"].to_numpy(dtype=float)
    dt = truth["TransactionDT"].to_numpy(dtype=np.int64)
    txn = truth["TransactionID"].to_numpy(dtype=np.int64)

    winner_score = blend_search.blend_score(holdout_frame, winner_weights)
    baseline_weights = blend_search.get_weights("current")
    challenge_weights = blend_search.get_weights("challenge_best")
    baseline_score = blend_search.blend_score(holdout_frame, baseline_weights)
    challenge_score = blend_search.blend_score(holdout_frame, challenge_weights)

    k = evaluate.budget_count(len(holdout_frame), budget, convention)
    policies: dict[str, Any] = {}
    policies["winner_top_k"] = _policy_metrics(
        truth,
        winner_score,
        budget,
        convention,
        review_cost,
        evaluate.top_k_indices(winner_score, k, dt=dt, txn=txn),
        "winner_top_k",
    )
    policies["baseline_top_k"] = _policy_metrics(
        truth,
        baseline_score,
        budget,
        convention,
        review_cost,
        evaluate.top_k_indices(baseline_score, k, dt=dt, txn=txn),
        "baseline_top_k",
    )
    policies["challenge_top_k"] = _policy_metrics(
        truth,
        challenge_score,
        budget,
        convention,
        review_cost,
        evaluate.top_k_indices(challenge_score, k, dt=dt, txn=txn),
        "challenge_top_k",
    )
    eq_score = blend_search.equal_weight_scores(holdout_frame)
    policies["equal_weight_top_k"] = _policy_metrics(
        truth,
        eq_score,
        budget,
        convention,
        review_cost,
        evaluate.top_k_indices(eq_score, k, dt=dt, txn=txn),
        "equal_weight_top_k",
    )
    policies["amt_heuristic_top_k"] = _policy_metrics(
        truth,
        amounts,
        budget,
        convention,
        review_cost,
        evaluate.top_k_indices(amounts, k, dt=dt, txn=txn),
        "amt_heuristic_top_k",
    )
    for comp in blend_search.COMPONENTS:
        if comp in holdout_frame.columns:
            comp_score = holdout_frame[comp].to_numpy(dtype=float)
            policies[f"standalone_{comp}"] = _policy_metrics(
                truth,
                comp_score,
                budget,
                convention,
                review_cost,
                evaluate.top_k_indices(comp_score, k, dt=dt, txn=txn),
                f"standalone_{comp}",
            )

    frozen = evaluate.threshold_metrics(
        y, winner_score, amounts, frozen_threshold, review_cost=review_cost
    )
    frozen["policy"] = "winner_frozen_validation_threshold"
    policies["winner_frozen_validation_threshold"] = frozen

    daily_selected = evaluate.daily_quota_indices(
        dt,
        winner_score,
        budget=budget,
        convention=str(config["budget"]["daily_quota_convention"]),
    )
    policies["winner_daily_quota"] = _policy_metrics(
        truth,
        winner_score,
        budget,
        convention,
        review_cost,
        daily_selected,
        "winner_daily_quota",
    )

    mature_selected = evaluate.rolling_mature_budget_indices(
        dt,
        winner_score,
        budget=budget,
        label_delay_days=delay,
        convention=str(config["budget"]["daily_quota_convention"]),
        min_mature_rows=int(config["budget"]["min_mature_rows"]),
    )
    policies["winner_rolling_mature_budget"] = _policy_metrics(
        truth,
        winner_score,
        budget,
        convention,
        review_cost,
        mature_selected,
        "winner_rolling_mature_budget",
    )

    expected_policy = config.get("policy", {}).get("expected_benefit", {})
    if expected_policy.get("enabled", True):
        calibrator = evaluate.fit_isotonic(
            val_frame["isFraud"].to_numpy(dtype=np.int8), winner_val_score
        )
        expected_selected, benefit = evaluate.expected_benefit_indices(
            winner_score,
            amounts,
            calibrator,
            review_cost=review_cost,
            budget=budget,
            convention=convention,
            dt=dt,
            txn=txn,
            require_positive=bool(expected_policy.get("require_positive_benefit", False)),
        )
        benefit_metrics = _policy_metrics(
            truth,
            winner_score,
            budget,
            convention,
            review_cost,
            expected_selected,
            "winner_expected_benefit",
        )
        benefit_metrics["positive_benefit_share"] = float(np.mean(benefit > 0))
        policies["winner_expected_benefit"] = benefit_metrics

    amount_budget = float(config["amount"]["budget"])
    amount_k = evaluate.budget_count(
        len(holdout_frame), amount_budget, str(config["amount"]["convention"])
    )
    amount_score = winner_score * np.power(np.maximum(amounts, 0.0), alpha)
    amount_selected = evaluate.top_k_indices(amount_score, amount_k, dt=dt, txn=txn)
    amount_metrics = evaluate.metrics_from_indices(
        y,
        amounts,
        amount_selected,
        scores=amount_score,
        review_cost=review_cost,
        budget=amount_budget,
        convention=str(config["amount"]["convention"]),
    )
    amount_metrics["policy"] = "winner_amount_5pct"
    amount_metrics["amount_alpha"] = float(alpha)
    policies["winner_amount_5pct"] = amount_metrics

    winner_top_k_idx = evaluate.top_k_indices(winner_score, k, dt=dt, txn=txn)
    sensitivity = evaluate.net_savings_sensitivity(
        y,
        amounts,
        winner_top_k_idx,
        costs=[float(v) for v in config["policy"]["net_savings_costs"]],
    )
    all_alert_sensitivity = evaluate.all_alert_cost_sensitivity(
        y,
        amounts,
        winner_top_k_idx,
        costs=[5.0, 15.0, 25.0, 50.0],
        recovery_rates=[float(v) for v in config["policy"].get("recovery_rates", [0.50, 0.75, 1.00])],
    )
    dense_curves = evaluate.dense_budget_curve(
        y, winner_score, amounts, convention=convention, review_cost=review_cost, dt=dt, txn=txn, policy_name="winner_top_k"
    ) + evaluate.dense_budget_curve(
        y, amount_score, amounts, convention=str(config["amount"]["convention"]), review_cost=review_cost, dt=dt, txn=txn, policy_name="winner_amount_alpha"
    )
    grid_audit = blend_search.grid_stability_audit(
        candidates, holdout_frame, y, amounts, winner_weights, budget=budget, convention=convention, review_cost=review_cost
    )

    bootstrap_results = None
    if not skip_bootstrap and int(config["bootstrap"]["B"]) > 0:
        bootstrap_results = bootstrap.bootstrap_intervals(
            truth,
            {"selected": winner_score, "baseline": baseline_score},
            budget=budget,
            B=int(config["bootstrap"]["B"]),
            seed=int(config["bootstrap"]["seed"]),
            cluster_column=str(config["bootstrap"]["cluster_column"]),
            day_seconds=int(config["bootstrap"]["day_seconds"]),
            convention=convention,
            review_cost=review_cost,
        )

    result = {
        "label_delay_days": int(delay),
        "data_audit": bundle.audit,
        "feature_views": {"validation": val_views, "holdout": holdout_views},
        "stage_one": stage_one_meta,
        "stage_two": stage_two_meta,
        "blend": {
            "winner": winner["selector"],
            "weights": winner_weights,
            "selection_metric": config["blend"]["selection_metric"],
            "candidates": int(len(candidates)),
            "top_validation_rows": candidates.sort_values(
                "val_net_savings", ascending=False
            )
            .head(10)
            .to_dict(orient="records"),
        },
        "amount": {
            "alpha_selected_on_validation": float(alpha),
            "budget": amount_budget,
            "curve": amount_curve.to_dict(orient="records"),
            "holdout": amount_metrics,
        },
        "frozen_threshold": float(frozen_threshold),
        "policies": policies,
        "net_savings_sensitivity": sensitivity,
        "all_alert_cost_sensitivity": all_alert_sensitivity,
        "dense_budget_curve": dense_curves,
        "grid_stability_audit": grid_audit,
        "bootstrap": (
            bootstrap.bootstrap_summary_json(bootstrap_results)
            if bootstrap_results is not None
            else None
        ),
        "caveats": [
            "Scaffold scores are retrained models, not the recovered score exports; "
            "headline manuscript numbers are not expected bit-for-bit.",
            "The recovered delayed-label benchmark froze models; delay > 0 here retrains "
            "on matured labels as a revision extension.",
            "Expected-benefit ranking and cluster/day bootstrap are revision additions.",
            "The domain-adaptation component is transductive: it uses unlabeled target-window features.",
            "Alert conventions differ: frontier round=2,657; global/daily ceil=2,658/2,672.",
        ],
    }
    holdout_scores = holdout_frame.copy()
    holdout_scores["winner_score"] = winner_score
    holdout_scores["baseline_score"] = baseline_score
    holdout_scores["challenge_score"] = challenge_score
    holdout_scores["winner_selected_top_k"] = np.isin(
        np.arange(len(holdout_scores)),
        evaluate.top_k_indices(winner_score, k, dt=dt, txn=txn),
    ).astype(np.int8)
    return result, candidates, holdout_scores, bootstrap_results


def _write_outputs(
    output_dir: Path,
    result: dict[str, Any],
    candidates: pd.DataFrame,
    holdout_scores: pd.DataFrame,
    bootstrap_results: dict[str, pd.DataFrame] | None,
    save_candidates: bool,
    save_scores: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_candidates:
        candidates.to_csv(output_dir / "blend_candidates.csv", index=False)
    if save_scores:
        holdout_scores.to_csv(output_dir / "holdout_scores.csv", index=False)
    if bootstrap_results is not None:
        frames = []
        for scheme, frame in bootstrap_results.items():
            frames.append(frame)
        pd.concat(frames, ignore_index=True).to_csv(
            output_dir / "bootstrap.csv", index=False
        )
    if result.get("all_alert_cost_sensitivity"):
        pd.DataFrame(result["all_alert_cost_sensitivity"]).to_csv(
            output_dir / "cost_sensitivity_gamma.csv", index=False
        )
    if result.get("dense_budget_curve"):
        pd.DataFrame(result["dense_budget_curve"]).to_csv(
            output_dir / "dense_budget_curve.csv", index=False
        )
    if result.get("grid_stability_audit"):
        (output_dir / "grid_stability_audit.json").write_text(
            json.dumps(_jsonable(result["grid_stability_audit"]), indent=2) + "\n"
        )
    (output_dir / "metrics.json").write_text(
        json.dumps(_jsonable(result), indent=2) + "\n"
    )
    (output_dir / "report.md").write_text(_render_report(result))


def _render_report(result: dict[str, Any]) -> str:
    lines = [
        f"# Reconstruction run: label delay {result['label_delay_days']} days",
        "",
        "The holdout was label-masked.  The blend, threshold, amount alpha, and "
        "calibration were frozen on validation before holdout scoring.",
        "",
        f"- Validation winner: `{result['blend']['winner']}`",
        f"- Weights: `{json.dumps(result['blend']['weights'], sort_keys=True)}`",
        f"- Recovered grid candidates: `{result['blend']['candidates']}`",
        f"- Frozen validation threshold: `{result['frozen_threshold']:.8f}`",
        f"- Amount alpha (5% budget): `{result['amount']['alpha_selected_on_validation']}`",
        "",
        "## Holdout policies",
        "",
        "| Policy | Alerts | Precision | Recall | F1 | Captured amount | Net savings |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in result["policies"].items():
        lines.append(
            f"| {name} | {row['alerts']} | {row['precision']:.6f} | "
            f"{row['recall']:.6f} | {row['f1']:.6f} | "
            f"{row['captured_amount_rate']:.4%} | {row['net_savings']:.3f} |"
        )
    lines += [
        "",
        "## Net-savings sensitivity",
        "",
        "| Review cost | TP | FP | Captured fraud amount | Net savings |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for cost, row in result["net_savings_sensitivity"].items():
        lines.append(
            f"| {cost} | {row['tp']} | {row['fp']} | "
            f"{row['captured_fraud_amount']:.3f} | {row['net_savings']:.3f} |"
        )
    lines += [
        "",
        "## Caveats",
        "",
        *[f"- {caveat}" for caveat in result["caveats"]],
        "",
    ]
    return "\n".join(lines)


def run_selfcheck(config: dict[str, Any]) -> None:
    """Exercises contracts without the dataset or LightGBM imports."""
    count = blend_search.assert_candidate_count()
    print(f"candidate grid: {count}")

    rng = np.random.default_rng(7)
    n = 120
    frame = pd.DataFrame(
        {
            "TransactionID": np.arange(1, n + 1),
            "TransactionDT": np.arange(n, dtype=np.int64) * 86_400,
            "TransactionAmt": np.exp(rng.normal(4.0, 0.8, n)).round(2),
            "isFraud": rng.integers(0, 2, n, dtype=np.int8),
            "card1": rng.integers(1, 9, n),
            "card2": rng.integers(100, 110, n),
            "card3": rng.integers(150, 160, n),
            "card4": rng.choice(["visa", "mastercard"], n),
            "card5": rng.integers(200, 210, n),
            "card6": rng.choice(["credit", "debit"], n),
            "ProductCD": rng.choice(["W", "C", "R"], n),
            "addr1": rng.integers(1, 6, n),
            "addr2": rng.integers(1, 4, n),
            "P_emaildomain": rng.choice(["a.com", "b.com", None], n),
            "R_emaildomain": rng.choice(["a.com", "c.com", None], n),
            "DeviceInfo": rng.choice(["ios", "mac", "windows"], n),
            "id_31": rng.choice(["safari", "chrome"], n),
            "id_01": rng.normal(size=n),
            "id_30": rng.choice(["iOS", "MacOS", None], n),
            "id_33": rng.choice(["1024x768", "1920x1080"], n),
            "DeviceType": rng.choice(["desktop", "mobile"], n),
        }
    )
    train, val, holdout = split.chronological_split(frame)
    assert (len(train), len(val), len(holdout)) == (84, 18, 18)
    masked, truth = split.mask_holdout_labels(holdout)
    assert "isFraud" not in masked.columns
    assert "isFraud" in truth.columns

    for delay in (0, 7):
        for view in ("base", "row", "static_graph", "temporal_graph"):
            matrices = features.build_view_matrices(train, val, view, config, delay)
            assert matrices.X_eval.shape[1] == len(matrices.feature_names)
            assert "isFraud" not in matrices.X_eval.columns
            assert matrices.X_train.shape[0] == len(matrices.y_train)
            holdout_matrices = features.build_view_matrices(
                train, masked, view, config, delay
            )
            assert holdout_matrices.y_eval is None
            assert "isFraud" not in holdout_matrices.X_eval.columns
    delayed = features.build_view_matrices(train, val, "base", config, 7)
    assert delayed.dropped_train_rows > 0
    print("split/entity/feature contracts: ok")

    val_scores = rng.random(len(val))
    y_val = val["isFraud"].to_numpy(dtype=np.int8)
    assert evaluate.budget_count(len(val), 0.03, "round") == 1
    threshold = evaluate.freeze_threshold(val_scores, 0.03, "round")
    assert np.isfinite(threshold)
    daily = evaluate.daily_quota_indices(
        val["TransactionDT"].to_numpy(), val_scores, 0.03, "ceil"
    )
    assert len(daily) >= 1
    calibrator = evaluate.fit_isotonic(y_val, val_scores)
    expected, benefit = evaluate.expected_benefit_indices(
        val_scores,
        val["TransactionAmt"].to_numpy(),
        calibrator,
        review_cost=5.0,
        budget=0.03,
        dt=val["TransactionDT"].to_numpy(),
        txn=val["TransactionID"].to_numpy(),
    )
    assert len(expected) == 1 and len(benefit) == len(val)
    print("evaluation policies: ok")

    val_blend = pd.DataFrame(
        {
            "TransactionID": val["TransactionID"].to_numpy(),
            "TransactionDT": val["TransactionDT"].to_numpy(),
            "TransactionAmt": val["TransactionAmt"].to_numpy(),
            "isFraud": y_val,
        }
    )
    for name in blend_search.COMPONENTS:
        val_blend[name] = rng.random(len(val))
    table = blend_search.search_candidates(val_blend)
    assert len(table) == 4279
    winner = blend_search.select_winner(table)
    assert winner["selector"]
    alpha, curve = blend_search.amount_alpha_curve(
        val_blend, winner["weights"], [0.0, 0.5, 1.0], budget=0.05
    )
    assert 0.0 <= alpha <= 1.0
    print("blend search: ok")

    truth = truth.copy().reset_index(drop=True)
    # Use real graph keys so the entity bootstrap has several clusters.
    keyed = entities.add_graph_keys(holdout.copy())
    truth["full_card"] = keyed["full_card"].to_numpy()
    scores_a = rng.random(len(truth))
    scores_b = rng.random(len(truth))
    results = bootstrap.bootstrap_intervals(
        truth,
        {"selected": scores_a, "baseline": scores_b},
        budget=0.03,
        B=10,
        seed=11,
    )
    assert set(results) == {"entity_cluster", "day_block"}
    assert not results["entity_cluster"].empty
    assert any(results["entity_cluster"]["metric"] == "delta_roc_auc")
    assert len(evaluate.all_alert_cost_sensitivity(truth["isFraud"].to_numpy(), truth["TransactionAmt"].to_numpy(), np.array([0]))) == 12
    assert len(evaluate.dense_budget_curve(truth["isFraud"].to_numpy(), scores_a, truth["TransactionAmt"].to_numpy())) == 50
    eq = blend_search.equal_weight_scores(val_blend)
    assert len(eq) == len(val_blend)
    ga = blend_search.grid_stability_audit(table, val_blend, y_val, val["TransactionAmt"].to_numpy(), winner["weights"])
    assert "spearman_net_savings" in ga
    print("bootstrap & revision audits: ok")
    print("SELFCHECK OK")


def run(config: dict[str, Any], args: argparse.Namespace) -> None:
    data_cfg = {**config["data"], **config["split"]}
    max_rows = int(args.max_rows if args.max_rows is not None else config["project"].get("max_rows", 0) or 0)
    bundle = split.prepare_data(
        data_cfg,
        max_rows=max_rows,
        data_dir=args.data_dir or config["data"]["data_dir"],
    )
    if args.data_dir:
        config["data"]["data_dir"] = str(args.data_dir)
    print(json.dumps(_jsonable(bundle.audit), indent=2), flush=True)

    delays = (
        [int(v) for v in args.delays.split(",") if v.strip()]
        if args.delays
        else [int(config["features"]["label_delay_days"])]
    )
    output_root = Path(args.output_dir or config["project"]["output_dir"])
    reporting = config.get("reporting", {})
    for delay in delays:
        result, candidates, scores, bootstrap_results = _run_delay(
            config, bundle, delay, skip_bootstrap=args.skip_bootstrap
        )
        out_dir = output_root / f"delay_{delay}"
        _write_outputs(
            out_dir,
            result,
            candidates,
            scores,
            bootstrap_results,
            save_candidates=bool(reporting.get("save_candidate_table", True)),
            save_scores=bool(reporting.get("save_scores", True)),
        )
        print(f"wrote {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--delays", default=None)
    parser.add_argument("--skip-bootstrap", action="store_true")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()

    config = _resolve(load_config(args.config), args.config)
    set_seeds(int(config["project"].get("seed", 42)))
    if args.selfcheck:
        run_selfcheck(config)
        return
    run(config, args)


if __name__ == "__main__":
    main()
