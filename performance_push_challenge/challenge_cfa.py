#!/usr/bin/env python3
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tmp" / "performance_push_challenge"
BUDGET = 0.03

SOURCES = {
    "base": (
        "tmp/adaptive_threshold_experiments/full_results_strong_unweighted_seed7/val_scores.csv",
        "tmp/adaptive_threshold_experiments/temporal_trainval_final_1200/test_scores.csv",
    ),
    "graph_row": (
        "tmp/graph_entity_experiments/full_results_70_15_15_round1000_row_temporal_val_export/row_val_scores.csv",
        "tmp/graph_entity_experiments/graph_trainval_final_1200/row_test_scores.csv",
    ),
    "graph_temporal": (
        "tmp/graph_entity_experiments/full_results_70_15_15_round1000_row_temporal_val_export/temporal_graph_val_scores.csv",
        "tmp/graph_entity_experiments/graph_trainval_final_1200/temporal_graph_test_scores.csv",
    ),
    "row_seed7": (
        "tmp/graph_entity_experiments/full_results_70_15_15_row_seed7_800/row_val_scores.csv",
        "tmp/graph_entity_experiments/graph_trainval_final_row_seed7_800/row_test_scores.csv",
    ),
    "xgb": (
        "tmp/adaptive_threshold_experiments/xgboost_temporal_600/validation_xgb_unweighted_scores.csv",
        "tmp/adaptive_threshold_experiments/xgboost_temporal_600/final_xgb_unweighted_scores.csv",
    ),
    "domain075": (
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/validation_domain_alpha_0.75_scores.csv",
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/final_domain_alpha_0.75_scores.csv",
    ),
    "domain100": (
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/validation_domain_alpha_1.00_scores.csv",
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/final_domain_alpha_1.00_scores.csv",
    ),
}

CFA = {"roc_auc": 0.9405, "pr_auc": 0.6699, "f1": 0.6373}


def load_split(which):
    base = None
    for name, (val_path, final_path) in SOURCES.items():
        path = ROOT / (val_path if which == "val" else final_path)
        df = pd.read_csv(path, usecols=["TransactionID", "TransactionAmt", "isFraud", "score"])
        df = df.sort_values("TransactionID").reset_index(drop=True)
        if base is None:
            base = df.rename(columns={"score": name})
        else:
            assert base[["TransactionID", "isFraud"]].equals(df[["TransactionID", "isFraud"]])
            base[name] = df["score"].to_numpy()
    return base


def ranks(x):
    return pd.DataFrame(x).rank(method="average", pct=True).to_numpy()


def metric(df, scores, budget=BUDGET):
    y = df["isFraud"].to_numpy(dtype=np.int8)
    k = round(len(y) * budget)
    order = np.argsort(scores, kind="mergesort")[::-1]
    picked = order[:k]
    tp = int(y[picked].sum())
    fp = int(k - tp)
    fn = int(y.sum() - tp)
    precision = tp / k
    recall = tp / int(y.sum())
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "tp": tp,
        "fp": fp,
        "alerts": k,
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
    }


def weights():
    names = list(SOURCES)
    current = {"base": 0.125, "graph_row": 0.425, "graph_temporal": 0.45}
    yield "current", np.array([current.get(n, 0.0) for n in names])
    for extra in ("domain075", "domain100", "row_seed7", "xgb"):
        for alpha in np.arange(0.05, 0.51, 0.05):
            w = np.array([current.get(n, 0.0) * (1 - alpha) for n in names])
            w[names.index(extra)] += alpha
            yield f"current_plus_{extra}_{alpha:.2f}", w
    # ponytail: coarse simplexes only; tighten step if this table is the paper's main optimization result.
    for a in range(11):
        for b in range(11 - a):
            for c in range(11 - a - b):
                d = 10 - a - b - c
                w = np.zeros(len(names))
                for name, units in zip(("base", "graph_row", "graph_temporal", "domain075"), (a, b, c, d)):
                    w[names.index(name)] = units / 10
                yield f"simplex_bgtd_{a}_{b}_{c}_{d}", w


def row(name, selector, mode, w, val_m, final_m):
    out = {
        "selector": selector,
        "mode": mode,
        "selected_by": name,
        "weights": json.dumps({n: float(w[i]) for i, n in enumerate(SOURCES)}, sort_keys=True),
    }
    out.update({f"val_{k}": v for k, v in val_m.items()})
    out.update({f"final_{k}": v for k, v in final_m.items()})
    out["beats_cfa_roc_auc"] = final_m["roc_auc"] > CFA["roc_auc"]
    out["beats_cfa_pr_auc"] = final_m["pr_auc"] > CFA["pr_auc"]
    out["beats_cfa_f1"] = final_m["f1"] > CFA["f1"]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    val = load_split("val")
    final = load_split("final")
    names = list(SOURCES)
    xv = val[names].to_numpy()
    xf = final[names].to_numpy()
    matrices = [("raw", xv, xf), ("rank", ranks(xv), ranks(xf))]

    candidates = []
    for selector, w in weights():
        for mode, mv, mf in matrices:
            sv = mv @ w
            sf = mf @ w
            candidates.append((selector, mode, w, metric(val, sv), metric(final, sf)))

    picks = []
    for key in ("f1", "pr_auc", "roc_auc", "precision", "recall"):
        selector, mode, w, val_m, final_m = max(candidates, key=lambda x: x[3][key])
        picks.append(row(key, selector, mode, w, val_m, final_m))
    current = next(c for c in candidates if c[0] == "current" and c[1] == "raw")
    picks.append(row("baseline_current", current[0], current[1], current[2], current[3], current[4]))

    with (OUT / "challenge_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(picks[0]))
        writer.writeheader()
        writer.writerows(picks)
    (OUT / "summary.json").write_text(json.dumps({"competitor_cfa": CFA, "picks": picks}, indent=2) + "\n")

    lines = [
        "# CFA Challenge Sweep",
        "",
        "All selectors chosen on validation metrics only; final labels used only for one-shot reporting.",
        "",
        "|selected_by|selector|mode|final_roc_auc|final_pr_auc|final_precision|final_recall|final_f1|beats CFA?|",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in picks:
        beats = ",".join(k.replace("beats_cfa_", "") for k, v in r.items() if k.startswith("beats_cfa_") and v)
        lines.append(
            f"|{r['selected_by']}|{r['selector']}|{r['mode']}|{r['final_roc_auc']:.6f}|{r['final_pr_auc']:.6f}|"
            f"{r['final_precision']:.6f}|{r['final_recall']:.6f}|{r['final_f1']:.6f}|{beats or '-'}|"
        )
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print((OUT / "report.md").read_text())


if __name__ == "__main__":
    main()
