"""Print the saved evaluation table. Training is ``python train.py``."""

from pathlib import Path

import pandas as pd

from environment.settings import PROJECT_ROOT
from evaluation.compare_models import summary_table


def main() -> None:
    path = PROJECT_ROOT / "results" / "metrics.csv"
    if not path.is_file():
        raise SystemExit(f"No results yet. Run: python train.py\nMissing {path}")
    frame = pd.read_csv(path)
    print(summary_table(frame).to_string(index=False))


if __name__ == "__main__":
    main()
