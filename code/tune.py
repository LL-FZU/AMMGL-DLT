"""The old search reused outer test folds. Keep a clear migration message."""

if __name__ == "__main__":
    raise SystemExit(
        "Optuna tuning retired. Use train_gcn.py for fixed evaluation or "
        "sensitivity_analysis.py for validation-only diagnostics."
    )
