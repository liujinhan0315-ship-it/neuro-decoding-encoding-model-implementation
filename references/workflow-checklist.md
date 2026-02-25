# Workflow Checklist

## 1. Scope Lock

- Define task type: classification/regression/multi-label/multi-task.
- Define protocol: within-subject / LOSO / cross-session.
- Define tensor schema before model coding.

## 2. Data Contract

- Input shapes:
  - temporal: (B, C, T)
  - multi-window: (B, W, C, T)
  - time-frequency: (B, C, F, T)
  - graph: (B, N, N) or (B, N, F)+adj
- Fit all train-time statistics on train split only.
- Prevent window leakage across train/val/test.

## 3. Implementation Contract

- Keep modules independent (dataset/model/loss/metrics).
- Write shape assertions at major boundaries.
- Keep training and eval entrypoints CLI-driven.

## 4. Reproducibility Contract

- Set random seeds (python/numpy/torch).
- Persist split indices.
- Save best checkpoint and final checkpoint.
- Dump config snapshot per run.

## 5. Stability Contract

- Detect NaN/Inf in data, activations, loss, and gradients.
- Run tiny overfit test before long training.
- Use bisection debugging: data -> forward -> loss -> backward.

## 6. Reporting Contract

- Classification: Acc, Macro-F1, optional AUC.
- Regression: MAE, MSE, R2.
- Export subject-level summary table.
- Save learning curves and confusion matrix when applicable.
