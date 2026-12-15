"""Freddie Mac Credit Risk Transfer (CRT) loan-level data: parsing and profiling.

The CRT release is **not** the Single-Family Loan-Level Dataset the feasibility note
originally assumed: one pipe-delimited file per deal per monthly reporting period, 90
columns, no header row.

No official column dictionary was available when this module was written. Every column
name here is therefore *inferred from the data* and carries an explicit confidence level
and the evidence for it (see :mod:`credit_risk.freddie.crt`); nothing labelled ``LOW``
should be used for modelling until it is checked against Freddie Mac's own layout.

Licensing: loan-level records stay local (``data/freddie/interim`` is git-ignored). Only
aggregates with small cells suppressed are written to ``reports/``.
"""
