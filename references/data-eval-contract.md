# Data and Evaluation Contract

## Split Policies

- within-subject: split by trials per subject.
- LOSO: leave one subject out as test.
- cross-session: train and test across sessions.

Keep split generation deterministic and save manifests.

## Leakage Guardrails

- Never normalize with val/test statistics.
- Never tune hyperparameters on test split.
- Never compute feature selection over full dataset before split.

## Label/Target Rules

- Classification target shape is typically (B,) or (B, K).
- Regression target shape is (B,) or (B, D).
- Multi-task should return a dict of targets with explicit keys.

## Metric Rules

- Classification:
  - primary: accuracy, macro_f1
  - optional: roc_auc_ovr
- Regression:
  - primary: mae, mse, r2
- Multi-task: report per-head metrics and weighted aggregate.

## Subject-level Reporting

Always provide per-subject metrics, then aggregate with mean and confidence interval when required.
