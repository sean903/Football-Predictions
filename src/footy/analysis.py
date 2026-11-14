"""Research toolkit: answer football questions with data, not opinions.

The workflow for any question ("does X help Y?"):
    1. Turn it into two groups to compare and one number to measure.
    2. Build the groups from the match data (helpers below).
    3. Run compare_groups() to get the size of the difference, a confidence
       interval and a p-value.
    4. Write up what was found, including sample size and what the data
       cannot tell you, in analyses/.
"""
import numpy as np
import pandas as pd


def season_table(matches: pd.DataFrame, division: str, season: int) -> pd.DataFrame:
    """Final league table for one season: P, W, D, L, GF, GA, GD, Pts, Pos."""
    d = matches[(matches["Div"] == division) & (matches["Season"] == season)]
    home = pd.DataFrame({"Team": d["HomeTeam"], "GF": d["FTHG"], "GA": d["FTAG"]})
    away = pd.DataFrame({"Team": d["AwayTeam"], "GF": d["FTAG"], "GA": d["FTHG"]})
    g = pd.concat([home, away])
    g["W"], g["D"], g["L"] = g["GF"] > g["GA"], g["GF"] == g["GA"], g["GF"] < g["GA"]
    t = g.groupby("Team").agg(P=("GF", "size"), W=("W", "sum"), D=("D", "sum"),
                              L=("L", "sum"), GF=("GF", "sum"), GA=("GA", "sum"))
    t["GD"] = t["GF"] - t["GA"]
    t["Pts"] = 3 * t["W"] + t["D"]
    t = t.sort_values(["Pts", "GD", "GF"], ascending=False)
    t["Pos"] = range(1, len(t) + 1)
    return t.astype(int)


def all_tables(matches, division) -> pd.DataFrame:
    """Every season's final table stacked, with Season and Team columns."""
    frames = []
    for s in sorted(matches.loc[matches["Div"] == division, "Season"].unique()):
        t = season_table(matches, division, s).reset_index()
        t.insert(0, "Season", s)
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def promoted_teams(matches, division="E0", relegation_spots=3) -> pd.DataFrame:
    """One row per promoted team per season with how the season went.

    A team is "promoted" if it is in the division this season but was not last
    season. The first season in the data is skipped (nothing to compare with).
    Only finished seasons are meaningful for Pos and `relegated`.
    """
    t = all_tables(matches, division)
    seasons = sorted(t["Season"].unique())
    out = []
    for prev, cur in zip(seasons, seasons[1:]):
        before = set(t.loc[t["Season"] == prev, "Team"])
        now = t[t["Season"] == cur]
        new = now[~now["Team"].isin(before)].copy()
        new["relegated"] = new["Pos"] > len(now) - relegation_spots
        out.append(new)
    return pd.concat(out, ignore_index=True)


def with_external(df, csv_path, on=("Season", "Team")) -> pd.DataFrame:
    """Join an outside dataset (e.g. transfer spend) onto a team-season table.
    The CSV needs Season and Team columns using the same team names as the
    match data."""
    return df.merge(pd.read_csv(csv_path), on=list(on), how="left")


def compare_groups(a, b, n_boot=10000, seed=0) -> dict:
    """Is the average of group `a` really different from group `b`?

    Returns the difference in means, a 95% bootstrap confidence interval and a
    permutation-test p-value (the chance of a gap this large if the grouping
    made no difference). With small samples the interval will be wide, and
    that width is the honest answer.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    rng = np.random.default_rng(seed)
    diff = a.mean() - b.mean()
    boot = (rng.choice(a, (n_boot, len(a))).mean(axis=1)
            - rng.choice(b, (n_boot, len(b))).mean(axis=1))
    pooled = np.concatenate([a, b])
    perm = np.array([(lambda s: s[:len(a)].mean() - s[len(a):].mean())(rng.permutation(pooled))
                     for _ in range(2000)])
    return {"n_a": len(a), "n_b": len(b), "mean_a": round(a.mean(), 3),
            "mean_b": round(b.mean(), 3), "difference": round(diff, 3),
            "ci95": (round(np.percentile(boot, 2.5), 3), round(np.percentile(boot, 97.5), 3)),
            "p_value": round(float((np.abs(perm) >= abs(diff)).mean()), 4)}
