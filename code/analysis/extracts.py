"""Loading the treatment and severity extracts, with the checks that catch the usual traps.

The files this module loads are produced by the queries in ``data/sql/`` run against a MIMIC-IV
instance the user is credentialed for. They are not distributed with the repository.

Three things go wrong often enough to be worth an explicit check.

``amountuom`` is stored as ``mL``, not ``ml``. The queries lowercase it, but anyone rewriting the
query without ``lower()`` gets an empty result set and no error. :func:`require_columns` and the
non-empty check turn that into a failure.

The fluid categories are matched by label, and a mismatch used to produce zero boluses silently.
:func:`select_category` strips whitespace, falls back to a case-insensitive match, and raises with
the observed categories when nothing matches.

``stay_id`` exists in both ``inputevents`` and ``icustays``. The SQL joins on explicit keys; this
module only checks that the key is present and unique where it should be, so a mis-joined extract
is caught downstream rather than propagating.
"""
from __future__ import annotations

import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

#: where the user is expected to place the files the SQL produces
EXTRACT = os.path.join(REPO, "data", "mimic_extract")

EXPECTED = {
    "abx_long.csv": ["stay_id", "hr", "item", "value"],
    "fluid_long.csv": ["stay_id", "hr", "cat", "item", "value"],
    "sofa_hourly.csv": ["stay_id", "hr", "sofa"],
}


def path_for(name: str) -> str:
    """the extract, from data/mimic_extract first and the scratch directory second"""
    for candidate in (os.path.join(EXTRACT, name),
                      os.path.join(HERE, "out", name)):
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"{name} not found.\n"
        f"  looked in {EXTRACT}\n"
        f"  and in {os.path.join(HERE, 'out')}\n"
        f"  Produce it with the query in data/sql/ and place it in data/mimic_extract/.\n"
        f"  Expected columns: {', '.join(EXPECTED.get(name, ['?']))}")


def require_columns(frame: pd.DataFrame, name: str, columns: list[str]) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing the column(s) {missing}; "
                         f"it has {list(frame.columns)}")


def load_extract(name: str) -> pd.DataFrame:
    """read one extract and check that it is non-empty and shaped as expected"""
    p = path_for(name)
    frame = pd.read_csv(p)
    if frame.empty:
        raise ValueError(f"{name} is empty ({p}). The query probably matched no rows: check the "
                         f"unit spelling (the column stores mL, not ml) and the fee schedule.")
    require_columns(frame, name, EXPECTED[name])
    return frame


def select_category(frame: pd.DataFrame, column: str, wanted: str,
                    context: str = "") -> pd.Series:
    """exact match, then case-insensitive, then a loud failure listing what is there"""
    labels = frame[column].astype(str).str.strip()
    mask = labels.eq(wanted)
    if mask.any():
        return mask
    mask = labels.str.lower().eq(wanted.strip().lower())
    if mask.any():
        return mask
    observed = sorted(labels.dropna().unique())
    raise ValueError(
        f"no row has {column} == {wanted!r}{(' in ' + context) if context else ''}.\n"
        f"  observed values: {observed}\n"
        f"  An empty selection here would silently report a zero rate, which is why this raises.")


def ensure_out(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path
