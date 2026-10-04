"""Structured, UTF-8 safe logging.

The V0 audit failed on Windows because ``cp1252`` could not encode emoji
written to stdout. The platform therefore forces UTF-8 on its stream handler
and keeps log records ASCII-safe.
"""

from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_configured = False


def _configure_root() -> None:
    global _configured
    if _configured:
        return
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt="%Y-%m-%dT%H:%M:%S"))
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    root = logging.getLogger("credit_risk")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    root.propagate = False
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger under the ``credit_risk`` root."""
    _configure_root()
    suffix = name.removeprefix("credit_risk.")
    return logging.getLogger(f"credit_risk.{suffix}" if suffix else "credit_risk")
