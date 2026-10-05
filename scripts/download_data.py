"""Download the Home Credit competition archive with explicit credential checks."""

from __future__ import annotations

import os
from pathlib import Path


def main() -> None:
    if not os.environ.get("KAGGLE_USERNAME") or not os.environ.get("KAGGLE_KEY"):
        raise SystemExit(
            "Kaggle credentials missing. Set KAGGLE_USERNAME and KAGGLE_KEY, "
            "or configure ~/.kaggle/kaggle.json, then rerun this command."
        )
    from kaggle.api.kaggle_api_extended import KaggleApi

    destination = Path("data/raw/home-credit-default-risk")
    destination.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    api.competition_download_files(
        "home-credit-default-risk", path=str(destination), unzip=True
    )


if __name__ == "__main__":
    main()
