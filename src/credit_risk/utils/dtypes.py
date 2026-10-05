"""dtype predicates that behave the same on pandas 2 and pandas 3."""

from __future__ import annotations

import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype


def is_text_dtype(series: pd.Series) -> bool:
    """True for object, string and categorical columns.

    pandas 3 infers ``str`` rather than ``object`` for text, so ``dtype == object``
    silently stops matching categorical columns.
    """
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return True
    return is_object_dtype(dtype) or is_string_dtype(dtype)
