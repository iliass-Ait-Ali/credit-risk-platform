"""Determinism helpers."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and hash randomisation.

    Note: this does not make LightGBM/XGBoost bit-identical across differing
    thread counts; that limitation is recorded in ``KNOWN_LIMITATIONS.md``.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
