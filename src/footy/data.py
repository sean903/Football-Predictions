"""Historical match data from football-data.co.uk.

One CSV per division per season. Each row is a match with the final score,
match stats (shots, corners, cards) and bookmaker odds. Column guide:

    FTHG / FTAG   full-time home / away goals
    FTR           full-time result: H, D or A
    HC / AC       home / away corners
    HS / AS       shots,  HST / AST  shots on target
    PSH PSD PSA   Pinnacle odds for home / draw / away (PSC* = closing odds)
    AvgH ...      market average odds,  B365H ...  Bet365 odds
    P>2.5 P<2.5   Pinnacle over / under 2.5 goals

Full notes: https://www.football-data.co.uk/notes.txt
"""
from datetime import date
from pathlib import Path

import pandas as pd
import requests

URL = "https://www.football-data.co.uk/mmz4281/{code}/{div}.csv"


def season_code(start_year: int) -> str:
    """2005 -> '0506' (the 2005/06 season)."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def download(divisions, first_season, last_season, raw_dir, force=False):
    """Download every division/season CSV into raw_dir.

    Finished seasons are skipped if already on disk. The current season is
    always re-downloaded because it gains new matches every week.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    today = date.today()
    current = today.year if today.month >= 7 else today.year - 1
    saved = []
    for year in range(first_season, min(last_season, current) + 1):
        for div in divisions:
            path = raw_dir / f"{div}_{season_code(year)}.csv"
            if path.exists() and year < current and not force:
                continue
            r = requests.get(URL.format(code=season_code(year), div=div), timeout=30)
            if r.status_code != 200 or len(r.content) < 200:
                print(f"skip {div} {season_code(year)} (HTTP {r.status_code})")
                continue
            path.write_bytes(r.content)
            saved.append(path.name)
    return saved


def load_matches(raw_dir, divisions=None) -> pd.DataFrame:
    """Read every CSV in raw_dir into one tidy DataFrame, oldest match first.

    Adds a `Season` column (the starting year, e.g. 2005 for 2005/06).
    """
    frames = []
    for path in sorted(Path(raw_dir).glob("*.csv")):
        div, code = path.stem.split("_")
        if divisions and div not in divisions:
            continue
        df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
        df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
        df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
        # Older files use dd/mm/yy, newer ones dd/mm/yyyy.
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
        yy = int(code[:2])
        df["Season"] = 2000 + yy if yy < 90 else 1900 + yy
        df["Div"] = div
        frames.append(df)
    if not frames:
        raise FileNotFoundError(
            f"No CSVs in {raw_dir}. Run `python -m footy download` first."
        )
    out = pd.concat(frames, ignore_index=True)
    for col in ["FTHG", "FTAG", "HC", "AC"]:
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.sort_values(["Date", "Div", "HomeTeam"]).reset_index(drop=True)
