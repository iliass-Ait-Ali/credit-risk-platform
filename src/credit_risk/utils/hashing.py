"""Content digests used for artefact provenance."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

_CHUNK = 1 << 20


def file_digest(path: Path | str, algorithm: str = "sha256") -> str:
    """Return the hex digest of a file, streamed in 1 MiB chunks."""
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frame_digest(frame: pd.DataFrame, algorithm: str = "sha256") -> str:
    """Return a digest of a DataFrame's values and column order.

    Stable across processes for a fixed pandas version; used to detect silent
    changes to a split or a feature matrix.
    """
    digest = hashlib.new(algorithm)
    digest.update("|".join(map(str, frame.columns)).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    return digest.hexdigest()
