"""Helpers for bookmaker odds.

Decimal odds of 2.50 mean a 1 unit stake returns 2.50 if it wins. The implied
probability is 1 / 2.50 = 40%. Bookmakers build in a margin, so the implied
probabilities of all outcomes add up to more than 100%. "De-vigging" rescales
them to 100% so they can be compared with model probabilities.
"""
import numpy as np
import pandas as pd

# For each market, bookmaker column sets in order of preference. The first set
# with a price for a given match is used. Pinnacle comes first because it is
# the sharpest book, so beating it is the honest test.
SOURCES = {
    "1x2": [("PSH", "PSD", "PSA"), ("AvgH", "AvgD", "AvgA"),
            ("BbAvH", "BbAvD", "BbAvA"), ("B365H", "B365D", "B365A")],
    "1x2_close": [("PSCH", "PSCD", "PSCA"), ("AvgCH", "AvgCD", "AvgCA"),
                  ("B365CH", "B365CD", "B365CA")],
    "ou25": [("P>2.5", "P<2.5"), ("Avg>2.5", "Avg<2.5"),
             ("BbAv>2.5", "BbAv<2.5"), ("B365>2.5", "B365<2.5")],
    "ou25_close": [("PC>2.5", "PC<2.5"), ("AvgC>2.5", "AvgC<2.5"),
                   ("B365C>2.5", "B365C<2.5")],
}
OUTCOMES = {"1x2": ["home", "draw", "away"], "ou25": ["over", "under"]}


def pick_odds(df: pd.DataFrame, market: str) -> pd.DataFrame:
    """Return one odds column per outcome, named o_<outcome>, same index as df."""
    names = OUTCOMES[market.replace("_close", "")]
    out = pd.DataFrame(np.nan, index=df.index, columns=[f"o_{n}" for n in names])
    for cols in SOURCES[market]:
        if not all(c in df.columns for c in cols):
            continue
        src = df[list(cols)].apply(pd.to_numeric, errors="coerce")
        ok = src.notna().all(axis=1) & out.isna().all(axis=1)
        out.loc[ok] = src.loc[ok].to_numpy()
    return out


def devig(odds: pd.DataFrame) -> pd.DataFrame:
    """Turn a row of decimal odds into fair probabilities that sum to 1."""
    inv = 1.0 / odds
    p = inv.div(inv.sum(axis=1), axis=0)
    p.columns = [c.replace("o_", "mkt_") for c in odds.columns]
    return p
