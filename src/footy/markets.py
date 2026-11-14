"""Turn a scoreline probability grid into betting-market probabilities.

`m` is the matrix from TeamStrengthPoisson.score_matrix: m[i, j] is the
probability the home side gets i and the away side gets j (goals or corners).
"""
import numpy as np


def match_odds(m) -> dict:
    """Home win / draw / away win."""
    return {"home": float(np.tril(m, -1).sum()),
            "draw": float(np.trace(m)),
            "away": float(np.triu(m, 1).sum())}


def total_over(m, line: float) -> float:
    """P(home + away > line), e.g. line=2.5 goals or 9.5 corners."""
    i, j = np.indices(m.shape)
    return float(m[(i + j) > line].sum())


def btts(m) -> float:
    """Both teams to score."""
    return float(m[1:, 1:].sum())


def expected(m):
    """Expected (home, away) counts."""
    k = np.arange(m.shape[0])
    return float(m.sum(axis=1) @ k), float(m.sum(axis=0) @ k)


def top_scores(m, n=5):
    """The n most likely exact scorelines as [("1-0", 0.11), ...]."""
    flat = np.argsort(m, axis=None)[::-1][:n]
    return [(f"{i}-{j}", float(m[i, j])) for i, j in zip(*np.unravel_index(flat, m.shape))]
