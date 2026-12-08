# Adaptive Threshold Experiment Summary

Branch: `new`

## Local Data Constraint

No labeled local validation/test data was found. `src/data/bootstrap_data.csv`
has 1,000 transformed rows and no `isFraud` label. These experiments measure
policy mechanics and alert-rate sensitivity only, not precision/recall/AUC.

## Experiments Run

- `policy_stress_test.py`: pure-stdlib stress test of the current risk/threshold rule.
- `psi_stress_test.py`: pure-stdlib PSI edge-case check.
- `score_bootstrap_alert_rates.py`: scores local bootstrap rows with `fraud_model_SMOTE.joblib`.
- `streaming_policy_sweep.py`: simulates rolling alert rates every 100 rows.

## Results

Current policy:

```text
risk_score = prediction_score + 0.20 * drift_score + 0.005 * shap_strength
threshold = adaptive_threshold(drift_score, shap_strength)
is_fraud = risk_score > threshold
```

On `bootstrap_data.csv`, drift was `1.097832`. That adds about `0.2196` to every
risk score before SHAP. The current policy flags every row:

```text
current_risk_shap,0,100.00,1000
current_risk_shap,5,100.00,1000
current_risk_shap,11,100.00,1000
current_risk_shap,21,100.00,1000
```

Static and drift-only alert rates on the same rows:

```text
static 0.500 -> 3.50%
static 0.100 -> 9.10%
static 0.080 -> 10.20%
drift-only threshold 0.060 -> 11.80%
```

Streaming sweep over 100-row increments:

```text
static 0.08: 10.20% to 13.00%
drift-only: 11.80% to 15.00%
top-10%-budget threshold: exactly 10.00%
```

PSI edge case:

```text
same -> 0.0
shift -> 7.597102
constant -> duplicate bin edges
```

The project PSI implementation should guard duplicate percentile breakpoints.

## Recommendation

Drop `risk_score` from the decision path. It double-counts drift/SHAP and can
turn low model probabilities into fraud alerts.

Use one of these defensible policies:

1. Drift-only threshold:
   - `0.08` normally
   - `0.07` when PSI drift > `0.10`
   - `0.06` when PSI drift > `0.25`

2. Alert-budget threshold:
   - threshold is the rolling score quantile required to review top `k%`
   - best paper angle if framed as review-capacity control

For the paper, the stronger angle is not "custom risk score"; it is
drift-aware or capacity-aware thresholding evaluated over time.
