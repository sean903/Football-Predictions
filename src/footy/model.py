"""The prediction model: team-strength Poisson (Dixon-Coles style).

THE IDEA IN PLAIN ENGLISH
Every team gets two ratings: attack (how many it tends to score) and defence
(how few it tends to concede). 0 is league average. For a match we compute

    expected home goals = exp(base + home_advantage + attack[home] - defence[away])
    expected away goals = exp(base +                  attack[away] - defence[home])

and assume the actual goals scatter around those expectations following a
Poisson distribution. That gives a probability for every scoreline (0-0, 1-0,
2-1, ...), and every market (win/draw/win, over/under, both teams to score)
is just a sum over that grid of scorelines.

THREE REFINEMENTS
1. Time decay: recent matches count more. A match `half_life_days` old gets
   half the weight of one played today.
2. Shrinkage ("ridge"): ratings are pulled toward a prior so that three good
   games do not make a team look like champions. Newly promoted teams start
   from `new_team_prior` (below average) instead of 0.
3. Dixon-Coles correction ("rho"): plain Poisson gets 0-0, 1-0, 0-1 and 1-1
   slightly wrong in real football. One extra parameter fixes those four.

The same class models corners: pass home_col="HC", away_col="AC" and turn the
Dixon-Coles correction off. Corners are more spread out than Poisson assumes,
so treat corner totals probabilities as a first approximation.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson


class TeamStrengthPoisson:
    def __init__(self, home_col="FTHG", away_col="FTAG", half_life_days=365,
                 ridge=1.0, new_team_prior=-0.25, dixon_coles=True, max_count=10):
        self.home_col, self.away_col = home_col, away_col
        self.half_life_days = half_life_days
        self.ridge = ridge
        self.new_team_prior = new_team_prior
        self.dixon_coles = dixon_coles
        self.max_count = max_count          # scoreline grid goes 0..max_count

    # ------------------------------------------------------------------ fit
    def fit(self, matches: pd.DataFrame, as_of=None):
        """Estimate ratings from `matches`. Only pass matches played BEFORE
        the ones you want to predict, otherwise the backtest is cheating."""
        df = matches.dropna(subset=[self.home_col, self.away_col])
        as_of = pd.Timestamp(as_of) if as_of is not None else df["Date"].max()
        age = (as_of - df["Date"]).dt.days.to_numpy().clip(min=0)
        w = 0.5 ** (age / self.half_life_days)           # time-decay weights

        teams = sorted(set(df["HomeTeam"]) | set(df["AwayTeam"]))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        h = df["HomeTeam"].map(idx).to_numpy()
        a = df["AwayTeam"].map(idx).to_numpy()
        yh = df[self.home_col].to_numpy(float)
        ya = df[self.away_col].to_numpy(float)

        # Prior: 0 for established teams, new_team_prior for teams that first
        # appear well after the training window starts (i.e. promoted sides).
        first = pd.concat([df.groupby("HomeTeam")["Date"].min(),
                           df.groupby("AwayTeam")["Date"].min()]).groupby(level=0).min()
        cutoff = df["Date"].min() + pd.Timedelta(days=180)
        prior = np.array([self.new_team_prior if first[t] > cutoff else 0.0 for t in teams])

        def nll(theta):
            base, home, att, dfn = theta[0], theta[1], theta[2:2 + n], theta[2 + n:]
            lh = np.exp(base + home + att[h] - dfn[a])
            la = np.exp(base + att[a] - dfn[h])
            loss = np.sum(w * (lh - yh * np.log(lh) + la - ya * np.log(la)))
            loss += self.ridge * (np.sum((att - prior) ** 2) + np.sum((dfn - prior) ** 2))
            gh, ga = w * (lh - yh), w * (la - ya)          # gradient wrt each log-rate
            g = np.empty_like(theta)
            g[0] = gh.sum() + ga.sum()
            g[1] = gh.sum()
            g[2:2 + n] = (np.bincount(h, gh, n) + np.bincount(a, ga, n)
                          + 2 * self.ridge * (att - prior))
            g[2 + n:] = (-np.bincount(a, gh, n) - np.bincount(h, ga, n)
                         + 2 * self.ridge * (dfn - prior))
            return loss, g

        x0 = np.zeros(2 + 2 * n)
        x0[0] = np.log(max((yh.mean() + ya.mean()) / 2, 0.1))
        res = minimize(nll, x0, jac=True, method="L-BFGS-B")
        self.base_, self.home_adv_ = res.x[0], res.x[1]
        self.attack_ = dict(zip(teams, res.x[2:2 + n]))
        self.defence_ = dict(zip(teams, res.x[2 + n:]))

        # Dixon-Coles rho, fitted in a second step with the ratings held fixed.
        self.rho_ = 0.0
        if self.dixon_coles:
            lh = np.exp(self.base_ + self.home_adv_ + res.x[2:2 + n][h] - res.x[2 + n:][a])
            la = np.exp(self.base_ + res.x[2:2 + n][a] - res.x[2 + n:][h])

            def neg(rho):
                tau = np.ones_like(lh)
                tau = np.where((yh == 0) & (ya == 0), 1 - lh * la * rho, tau)
                tau = np.where((yh == 0) & (ya == 1), 1 + lh * rho, tau)
                tau = np.where((yh == 1) & (ya == 0), 1 + la * rho, tau)
                tau = np.where((yh == 1) & (ya == 1), 1 - rho, tau)
                return -np.sum(w * np.log(np.clip(tau, 1e-9, None)))

            self.rho_ = minimize_scalar(neg, bounds=(-0.2, 0.2), method="bounded").x
        return self

    # -------------------------------------------------------------- predict
    def rates(self, home: str, away: str):
        """Expected (home, away) counts for one fixture."""
        p = self.new_team_prior   # used for teams the model has never seen
        lh = np.exp(self.base_ + self.home_adv_
                    + self.attack_.get(home, p) - self.defence_.get(away, p))
        la = np.exp(self.base_ + self.attack_.get(away, p) - self.defence_.get(home, p))
        return lh, la

    def score_matrix(self, home: str, away: str) -> np.ndarray:
        """M[i, j] = probability home gets i and away gets j. Sums to 1."""
        lh, la = self.rates(home, away)
        k = np.arange(self.max_count + 1)
        m = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la))
        if self.dixon_coles and self.rho_:
            r = self.rho_
            m[0, 0] *= 1 - lh * la * r
            m[0, 1] *= 1 + lh * r
            m[1, 0] *= 1 + la * r
            m[1, 1] *= 1 - r
        return m / m.sum()

    def ratings(self) -> pd.DataFrame:
        """Table of team ratings, best overall first. Useful for sanity checks."""
        t = pd.DataFrame({"attack": self.attack_, "defence": self.defence_})
        t["overall"] = t["attack"] + t["defence"]
        return t.sort_values("overall", ascending=False).round(3)


def goals_model(cfg) -> TeamStrengthPoisson:
    m = cfg["model"]
    return TeamStrengthPoisson("FTHG", "FTAG", m["half_life_days"], m["ridge"],
                               m["new_team_prior"], dixon_coles=True, max_count=10)


def corners_model(cfg) -> TeamStrengthPoisson:
    m = cfg["model"]
    return TeamStrengthPoisson("HC", "AC", m["half_life_days"], m["ridge"],
                               m["new_team_prior"] / 2, dixon_coles=False, max_count=25)
