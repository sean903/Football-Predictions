"""Fake league in football-data.co.uk format, with known team strengths, so
tests can check the pipeline without downloading anything."""
import numpy as np
import pandas as pd
from scipy.stats import poisson


def make_league(n_teams=20, seasons=(2018, 2019, 2020, 2021, 2022), seed=1, div="E0"):
    rng = np.random.default_rng(seed)
    teams = [f"Team{i:02d}" for i in range(n_teams)]
    att = dict(zip(teams, np.linspace(0.4, -0.4, n_teams)))
    dfn = dict(zip(teams, np.linspace(0.3, -0.3, n_teams)))
    rows = []
    k = np.arange(11)
    for s in seasons:
        dates = pd.date_range(f"{s}-08-10", f"{s + 1}-05-20", periods=n_teams * (n_teams - 1))
        fixtures = [(h, a) for h in teams for a in teams if h != a]
        rng.shuffle(fixtures)
        for d, (h, a) in zip(dates, fixtures):
            lh = np.exp(0.1 + 0.25 + att[h] - dfn[a])
            la = np.exp(0.1 + att[a] - dfn[h])
            hg, ag = rng.poisson(lh), rng.poisson(la)
            m = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la))
            p = np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])
            p = p / p.sum()
            i, j = np.indices(m.shape)
            po = m[(i + j) > 2.5].sum()
            noise = rng.normal(1, 0.03, 5)           # bookmaker is good, not perfect
            rows.append({
                "Div": div, "Date": d.strftime("%d/%m/%Y"), "HomeTeam": h, "AwayTeam": a,
                "FTHG": hg, "FTAG": ag, "FTR": "H" if hg > ag else "A" if ag > hg else "D",
                "HC": rng.poisson(5.5 * np.exp(att[h] / 2)), "AC": rng.poisson(4.5 * np.exp(att[a] / 2)),
                "PSH": 0.97 / p[0] * noise[0], "PSD": 0.97 / p[1] * noise[1], "PSA": 0.97 / p[2] * noise[2],
                "PSCH": 0.97 / p[0], "PSCD": 0.97 / p[1], "PSCA": 0.97 / p[2],
                "P>2.5": 0.97 / po * noise[3], "P<2.5": 0.97 / (1 - po) * noise[4],
            })
    return pd.DataFrame(rows), att, dfn


def write_csvs(raw_dir, **kw):
    df, att, dfn = make_league(**kw)
    df["_d"] = pd.to_datetime(df["Date"], dayfirst=True)
    for s in sorted({d.year if d.month >= 7 else d.year - 1 for d in df["_d"]}):
        mask = df["_d"].between(f"{s}-07-01", f"{s + 1}-06-30")
        code = f"{s % 100:02d}{(s + 1) % 100:02d}"
        df[mask].drop(columns="_d").to_csv(f"{raw_dir}/{df['Div'].iloc[0]}_{code}.csv", index=False)
    return att, dfn
