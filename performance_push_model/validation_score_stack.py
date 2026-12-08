#!/usr/bin/env python3
"""Validation-only score stacking probe.

Reads existing temporal validation/final score exports, selects a compact
stacking/rank blend on the validation window only, then evaluates once on the
future final 15%.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tmp" / "performance_push_model"
BUDGET = 0.03


@dataclass(frozen=True)
class Source:
    name: str
    val: str
    final: str


SOURCES = [
    Source(
        "base_lgb_1200",
        "tmp/adaptive_threshold_experiments/full_results_strong_unweighted_seed7/val_scores.csv",
        "tmp/adaptive_threshold_experiments/temporal_trainval_final_1200/test_scores.csv",
    ),
    Source(
        "graph_row_1200",
        "tmp/graph_entity_experiments/full_results_70_15_15_round1000_row_temporal_val_export/row_val_scores.csv",
        "tmp/graph_entity_experiments/graph_trainval_final_1200/row_test_scores.csv",
    ),
    Source(
        "graph_temporal_1200",
        "tmp/graph_entity_experiments/full_results_70_15_15_round1000_row_temporal_val_export/temporal_graph_val_scores.csv",
        "tmp/graph_entity_experiments/graph_trainval_final_1200/temporal_graph_test_scores.csv",
    ),
    Source(
        "graph_row_seed7_800",
        "tmp/graph_entity_experiments/full_results_70_15_15_row_seed7_800/row_val_scores.csv",
        "tmp/graph_entity_experiments/graph_trainval_final_row_seed7_800/row_test_scores.csv",
    ),
    Source(
        "xgb_unweighted_600",
        "tmp/adaptive_threshold_experiments/xgboost_temporal_600/validation_xgb_unweighted_scores.csv",
        "tmp/adaptive_threshold_experiments/xgboost_temporal_600/final_xgb_unweighted_scores.csv",
    ),
    Source(
        "domain_alpha_000",
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/validation_domain_alpha_0.00_scores.csv",
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/final_domain_alpha_0.00_scores.csv",
    ),
    Source(
        "domain_alpha_075",
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/validation_domain_alpha_0.75_scores.csv",
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/final_domain_alpha_0.75_scores.csv",
    ),
    Source(
        "domain_alpha_100",
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/validation_domain_alpha_1.00_scores.csv",
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/final_domain_alpha_1.00_scores.csv",
    ),
]


def load_frame(path: str) -> pd.DataFrame:
    cols = ["TransactionID", "TransactionDT", "TransactionAmt", "isFraud", "score"]
    return pd.read_csv(ROOT / path, usecols=cols).sort_values("TransactionID").reset_index(drop=True)


def add_source(base: pd.DataFrame | None, source: Source, split: str) -> pd.DataFrame:
    frame = load_frame(source.val if split == "val" else source.final)
    if base is None:
        return frame.rename(columns={"score": source.name})
    if not base[["TransactionID", "isFraud"]].equals(frame[["TransactionID", "isFraud"]]):
        raise SystemExit(f"{source.name} {split} does not align by TransactionID/isFraud")
    return base.assign(**{source.name: frame["score"].to_numpy()})


def load_matrix(split: str) -> pd.DataFrame:
    out = None
    for source in SOURCES:
        out = add_source(out, source, split)
    assert out is not None
    return out


def top_budget_metrics(y: np.ndarray, scores: np.ndarray, amounts: np.ndarray) -> dict:
    k = ceil(len(scores) * BUDGET)
    order = np.argsort(scores, kind="mergesort")[::-1]
    pred = np.zeros(len(scores), dtype=bool)
    pred[order[:k]] = True
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    threshold = float(scores[order[k - 1]])
    captured = float(amounts[pred & (y == 1)].sum() / max(amounts[y == 1].sum(), 1e-12))
    return {
        "threshold": threshold,
        "alerts": int(k),
        "alert_rate": float(k / len(scores)),
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "captured_amount_rate": captured,
    }


def score_metrics(frame: pd.DataFrame, scores: np.ndarray) -> dict:
    y = frame["isFraud"].to_numpy(dtype=np.int8)
    amounts = frame["TransactionAmt"].to_numpy(dtype=float)
    return {
        **top_budget_metrics(y, scores, amounts),
        "auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "brier": float(brier_score_loss(y, np.clip(scores, 0.0, 1.0))),
    }


def percentile_rank(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average", pct=True).to_numpy(dtype=float)


def current_linear(frame: pd.DataFrame) -> np.ndarray:
    return (
        0.125 * frame["base_lgb_1200"].to_numpy()
        + 0.425 * frame["graph_row_1200"].to_numpy()
        + 0.450 * frame["graph_temporal_1200"].to_numpy()
    )


def current_rank(frame: pd.DataFrame) -> np.ndarray:
    return (
        0.125 * percentile_rank(frame["base_lgb_1200"].to_numpy())
        + 0.425 * percentile_rank(frame["graph_row_1200"].to_numpy())
        + 0.450 * percentile_rank(frame["graph_temporal_1200"].to_numpy())
    )


def model_matrix(frame: pd.DataFrame, names: list[str], rank: bool) -> np.ndarray:
    cols = [percentile_rank(frame[name].to_numpy()) if rank else frame[name].to_numpy() for name in names]
    return np.column_stack(cols)


def compact_table(frame: pd.DataFrame, columns: list[str]) -> str:
    lines = [", ".join(columns)]
    for row in frame[columns].itertuples(index=False, name=None):
        lines.append(", ".join(str(value) for value in row))
    return "\n".join(lines)


def add_candidate(candidates: list[dict], name: str, val_scores: np.ndarray, final_scores: np.ndarray) -> None:
    candidates.append({"name": name, "val_scores": val_scores, "final_scores": final_scores})


def build_candidates(val: pd.DataFrame, final: pd.DataFrame) -> list[dict]:
    names = [source.name for source in SOURCES]
    candidates: list[dict] = []
    add_candidate(candidates, "current_linear", current_linear(val), current_linear(final))
    add_candidate(candidates, "current_rank", current_rank(val), current_rank(final))
    add_candidate(candidates, "mean_raw_all", val[names].mean(axis=1).to_numpy(), final[names].mean(axis=1).to_numpy())
    add_candidate(
        candidates,
        "mean_rank_all",
        model_matrix(val, names, rank=True).mean(axis=1),
        model_matrix(final, names, rank=True).mean(axis=1),
    )

    for extra in names[3:]:
        for alpha in np.arange(0.05, 0.51, 0.05):
            add_candidate(
                candidates,
                f"current_plus_{extra}_raw_a{alpha:.2f}",
                (1 - alpha) * current_linear(val) + alpha * val[extra].to_numpy(),
                (1 - alpha) * current_linear(final) + alpha * final[extra].to_numpy(),
            )
            add_candidate(
                candidates,
                f"current_plus_{extra}_rank_a{alpha:.2f}",
                (1 - alpha) * current_rank(val) + alpha * percentile_rank(val[extra].to_numpy()),
                (1 - alpha) * current_rank(final) + alpha * percentile_rank(final[extra].to_numpy()),
            )

    y = val["isFraud"].to_numpy(dtype=np.int8)
    for rank in (False, True):
        suffix = "rank" if rank else "raw"
        x_val = model_matrix(val, names, rank=rank)
        x_final = model_matrix(final, names, rank=rank)
        for balanced in (False, True):
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced" if balanced else None,
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=7,
                ),
            )
            clf.fit(x_val, y)
            name = f"logreg_{suffix}" + ("_balanced" if balanced else "")
            add_candidate(candidates, name, clf.predict_proba(x_val)[:, 1], clf.predict_proba(x_final)[:, 1])
    return candidates


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    val = load_matrix("val")
    final = load_matrix("final")
    inventory = [
        {
            "name": source.name,
            "validation_path": source.val,
            "final_path": source.final,
        }
        for source in SOURCES
    ]
    pd.DataFrame(inventory).to_csv(OUT / "source_inventory.csv", index=False)

    rows = []
    candidates = build_candidates(val, final)
    for candidate in candidates:
        row = {
            "name": candidate["name"],
            **{f"val_{k}": v for k, v in score_metrics(val, candidate["val_scores"]).items()},
        }
        rows.append(row)
    selection = pd.DataFrame(rows).sort_values(
        ["val_f1", "val_pr_auc", "val_captured_amount_rate"], ascending=False
    )
    selected_name = str(selection.iloc[0]["name"])
    selected = next(candidate for candidate in candidates if candidate["name"] == selected_name)

    final_rows = []
    for candidate in candidates:
        if candidate["name"] in {selected_name, "current_linear"}:
            final_rows.append(
                {
                    "name": candidate["name"],
                    **{f"final_{k}": v for k, v in score_metrics(final, candidate["final_scores"]).items()},
                }
            )
    final_eval = pd.DataFrame(final_rows).sort_values("name")

    selection.to_csv(OUT / "validation_selection.csv", index=False)
    final_eval.to_csv(OUT / "final_evaluation.csv", index=False)
    final[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].assign(
        selected_score=selected["final_scores"],
        current_linear_score=current_linear(final),
    ).to_csv(OUT / "selected_final_scores.csv", index=False)

    summary = {
        "selection_rule": "highest validation F1 at fixed 3% alert budget; tie-break by validation PR-AUC then captured amount; final labels used only once for selected/current comparison",
        "budget": BUDGET,
        "validation_rows": int(len(val)),
        "final_rows": int(len(final)),
        "sources": inventory,
        "selected": selection.iloc[0].to_dict(),
        "final_evaluation": final_eval.to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / "report.md").write_text(
        "# Validation Score Stack\n\n"
        f"Selection rule: {summary['selection_rule']}.\n\n"
        f"Selected: `{selected_name}`.\n\n"
        "Final evaluation:\n\n```text\n"
        + compact_table(
            final_eval,
            ["name", "final_f1", "final_pr_auc", "final_precision", "final_recall", "final_alerts"],
        )
        + "\n```\n\nTop validation candidates:\n\n```text\n"
        + compact_table(selection.head(10), ["name", "val_f1", "val_pr_auc", "val_precision", "val_recall"])
        + "\n```"
        + "\n"
    )
    print(json.dumps({"selected": selected_name, "final": summary["final_evaluation"]}, indent=2))


if __name__ == "__main__":
    main()
