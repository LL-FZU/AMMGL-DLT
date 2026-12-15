"""Direct concatenation ablation with the same folds as the full model."""
from train_gcn import main

if __name__ == "__main__":
    main(default_model="concat")
