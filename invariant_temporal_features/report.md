# Invariant Temporal Feature Selection Probe

Core project code was untouched. Feature selection used only the first 85% chronological rows.

## Method

- Pre-final rows were split into 5 equal chronological environments.
- Each feature got per-window signed label correlation, PSI against window 1, and a stability score:
  `mean_abs_corr * sign_consistency / (1 + corr_std + mean_psi)`.
- The reduced model trained on the top 180 stable features from the first 85%.
- The final 15% labels were used only for the final metric.

## Final 15% result

- AUC: 0.892437
- PR-AUC: 0.523370
- Fixed 3% F1: 0.531963
- Precision/recall: 0.574492/0.495297
- Alerts: 2658 (3.0006%)
- Baseline fixed 3% F1: 0.643206
- Delta: -0.111243

## Stable families

- V: selected=144, mean_score=0.091113, mean_psi=0.0551
- id: selected=12, mean_score=0.060777, mean_psi=0.2565
- card: selected=8, mean_score=0.065919, mean_psi=0.0775
- addr: selected=3, mean_score=0.076055, mean_psi=0.1416
- M: selected=3, mean_score=0.064987, mean_psi=0.1740
- D: selected=3, mean_score=0.063725, mean_psi=0.0224
- C: selected=3, mean_score=0.059823, mean_psi=0.0745
- Device: selected=2, mean_score=0.076602, mean_psi=1.0801
- target_encoding: selected=1, mean_score=0.261461, mean_psi=0.3807
- R_email: selected=1, mean_score=0.052417, mean_psi=1.1242
- Product: selected=0, mean_score=0.081123, mean_psi=0.3065
- freq: selected=0, mean_score=0.025856, mean_psi=0.0475

## Verdict

Not publishable as a performance novelty yet: the stable-feature model did not beat the current validation-selected ensemble at the same fixed 3% alert budget. It is useful as an ablation/reporting lens for drift robustness, not as the headline method.
