#!/usr/bin/env python3
"""Stress-test the current adaptive threshold policy without project imports."""


def current_threshold(drift_score: float, shap_strength: float) -> float:
    threshold = 0.08
    if drift_score > 0.10:
        threshold -= 0.01
    if drift_score > 0.25:
        threshold -= 0.02
    if shap_strength > 10:
        threshold -= 0.01
    if shap_strength > 20:
        threshold -= 0.02
    return max(threshold, 0.03)


def current_risk(prediction_score: float, drift_score: float, shap_strength: float) -> float:
    return prediction_score + 0.20 * drift_score + 0.005 * shap_strength


def drift_only_threshold(drift_score: float) -> float:
    if drift_score > 0.25:
        return 0.06
    if drift_score > 0.10:
        return 0.07
    return 0.08


def main() -> None:
    predictions = [0.01, 0.02, 0.05, 0.08, 0.10, 0.20]
    drifts = [0.00, 0.05, 0.11, 0.26]
    shaps = [0, 5, 11, 21]

    print("Cases where current policy flags fraud but drift-only policy would not:")
    print("pred,drift,shap,current_risk,current_threshold,drift_only_threshold")
    count = 0
    for pred in predictions:
        for drift in drifts:
            for shap in shaps:
                risk = current_risk(pred, drift, shap)
                cur_t = current_threshold(drift, shap)
                conservative_t = drift_only_threshold(drift)
                current_flag = risk > cur_t
                drift_only_flag = pred > conservative_t
                if current_flag and not drift_only_flag:
                    count += 1
                    print(f"{pred:.2f},{drift:.2f},{shap:.0f},{risk:.3f},{cur_t:.3f},{conservative_t:.3f}")
    print(f"\nextra_flags={count}")


if __name__ == "__main__":
    main()
