"""
Phase 13 - Betting-market data: game lines and player prop lines (from ESPN's public API).

Why would a points model want betting lines?
    A sportsbook's line is the crowd's best pre-game guess, and it already includes things
    our box scores cannot see: late injury news, coaching plans, matchups.
      * GAME LINES (every game, 2021-22 to now): the over/under (how many points both teams
        will score together) and the point spread (how much the home team should win by).
        Together they give each team's "implied points", the best single measure of how much
        scoring to expect, and of blowout risk (starters sit in blowouts).
        -> used as FEATURES (src/features.py, version 3).
      * PLAYER PROP LINES (this season only; ESPN keeps them for past games): the book's number
        for "over/under 18.5 points" for one player. It is the toughest public benchmark there
        is for a points prediction.
        -> used only to GRADE SwishAI (src/review.py), never as a feature.

This is a measuring stick, not betting advice. SwishAI never suggests a bet.

Everything is a PRE-GAME number, so there is no leakage: the lines are set before tip-off.
(We store the closing line, the last one before tip-off. A pick made the day before would
have seen a slightly older line; the difference is usually half a point or less.)

Files written:
    data/raw/odds_<season>.parquet       game lines for a finished season
    data/raw/current/odds.parquet        game lines for this season so far + upcoming games
    data/raw/current/props.parquet       player prop lines for this season
    data/raw/current/espn_athletes.json  ESPN athlete id -> name (a cache)

Run:
    .venv\\Scripts\\python.exe -m src.fetch_odds --history     (one time, ~20-40 minutes)
    .venv\\Scripts\\python.exe -m src.fetch_odds               (this season; the daily loop calls this)
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.config import CURRENT_DIR, RAW_DIR, SEASONS

SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
HEADERS = {"User-Agent": "Mozilla/5.0 (SwishAI hobby project)"}
DRAFTKINGS = "100"                                  # the sportsbook ESPN shows player props for

# ESPN writes a few team abbreviations differently from the NBA's own site.
ESPN_TO_NBA = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS"}

# The player props we keep, and the box-score stat each one is about.
PROP_TYPES = {"Total Points": "PTS", "Total Rebounds": "REB", "Total Assists": "AST",
              "Total 3-Point Field Goals": "FG3M", "Total Points, Rebounds, and Assists": "PRA"}


def get(url, tries=3):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30) as r:
                return json.load(r)
        except Exception:
            if attempt == tries - 1:
                return None
            time.sleep(2 * (attempt + 1))


def nba_abbr(espn_abbr):
    return ESPN_TO_NBA.get(espn_abbr, espn_abbr)


# =============================================================================
# Which games were on which day (ESPN's ids)
# =============================================================================
def events_on(day):
    """ESPN games on one date (YYYY-MM-DD, US Eastern), with any lines the scoreboard shows."""
    data = get(f"{SITE}/scoreboard?dates={day.replace('-', '')}") or {}
    out = []
    for e in data.get("events", []):
        comp = e["competitions"][0]
        teams = {c["homeAway"]: nba_abbr(c["team"]["abbreviation"]) for c in comp["competitors"]}
        odds = (comp.get("odds") or [{}])[0]
        out.append({"ESPN_ID": e["id"], "GAME_DATE": day, "HOME": teams.get("home"), "AWAY": teams.get("away"),
                    "season_type": e.get("season", {}).get("type"),
                    "sb_total": odds.get("overUnder"), "sb_spread": odds.get("spread")})
    return out


def game_lines(espn_id):
    """
    Closing over/under and spread for one game: the MEDIAN over all sportsbooks ESPN lists
    (in-game "Live Odds" are skipped: they change during the game, so they are not pre-game).
    Spread is from the HOME team's side: -5.5 means the home team is favored by 5.5.
    """
    data = get(f"{CORE}/events/{espn_id}/competitions/{espn_id}/odds?limit=50") or {}
    totals, spreads = [], []
    for item in data.get("items", []):
        if "live" in item.get("provider", {}).get("name", "").lower():
            continue
        if item.get("overUnder"):
            totals.append(item["overUnder"])
        if item.get("spread") is not None:
            spreads.append(item["spread"])
    return {"ESPN_ID": espn_id, "TOTAL_LINE": np.median(totals) if totals else np.nan,
            "SPREAD_HOME": np.median(spreads) if spreads else np.nan, "n_books": len(totals)}


def lines_for_days(days, workers=6):
    with ThreadPoolExecutor(workers) as pool:
        events = [e for day in pool.map(events_on, days) for e in day]
    events = pd.DataFrame(events)
    if events.empty:
        return events
    events = events[events["season_type"].isin([2, None]) | events["season_type"].isna()]    # 2 = regular season
    with ThreadPoolExecutor(workers) as pool:
        lines = pd.DataFrame(list(pool.map(game_lines, events["ESPN_ID"])))
    out = events.merge(lines, on="ESPN_ID", how="left")
    # Upcoming games: the core endpoint may be empty, but the scoreboard shows the current line.
    out["TOTAL_LINE"] = out["TOTAL_LINE"].fillna(pd.to_numeric(out["sb_total"], errors="coerce"))
    out["SPREAD_HOME"] = out["SPREAD_HOME"].fillna(pd.to_numeric(out["sb_spread"], errors="coerce"))
    return out.drop(columns=["sb_total", "sb_spread", "season_type"])


def attach_game_ids(lines, games):
    """games: GAME_ID, GAME_DATE, HOME, AWAY (NBA ids). Matches on date + teams, allowing a 1-day shift."""
    lines = lines.copy()
    lines["GAME_DATE"] = pd.to_datetime(lines["GAME_DATE"])
    games = games.copy()
    games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
    out = lines.merge(games, on=["GAME_DATE", "HOME", "AWAY"], how="left")
    for shift in [-1, 1]:                                         # rare: ESPN and NBA disagree on the date
        miss = out["GAME_ID"].isna()
        if not miss.any():
            break
        g = games.assign(GAME_DATE=games["GAME_DATE"] - pd.Timedelta(days=shift))
        fix = out.loc[miss].drop(columns="GAME_ID").merge(g, on=["GAME_DATE", "HOME", "AWAY"], how="left")
        out.loc[miss, "GAME_ID"] = fix["GAME_ID"].to_numpy()
    return out.dropna(subset=["GAME_ID"]).drop_duplicates("GAME_ID")


def games_from_team_logs(team_logs):
    home = team_logs[team_logs["MATCHUP"].str.contains("vs.")]
    return pd.DataFrame({"GAME_ID": home["GAME_ID"], "GAME_DATE": home["GAME_DATE"],
                         "HOME": home["TEAM_ABBREVIATION"], "AWAY": home["MATCHUP"].str.split().str[-1]})


def fetch_history(seasons=SEASONS):
    for season in seasons:
        out_file = RAW_DIR / f"odds_{season}.parquet"
        if out_file.exists():
            print(f"{season}: already downloaded")
            continue
        team = pd.read_parquet(RAW_DIR / f"team_logs_{season}.parquet")
        days = sorted(pd.to_datetime(team["GAME_DATE"]).dt.strftime("%Y-%m-%d").unique())
        start = time.time()
        lines = attach_game_ids(lines_for_days(days), games_from_team_logs(team))
        lines.to_parquet(out_file, index=False)
        n_games = team["GAME_ID"].nunique()
        print(f"{season}: lines for {lines['TOTAL_LINE'].notna().sum()} of {n_games} games "
              f"({time.time() - start:.0f}s)")


# =============================================================================
# This season: game lines (incl. upcoming games) and player props
# =============================================================================
def athlete_names(ids, cache_file=CURRENT_DIR / "espn_athletes.json"):
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    todo = [i for i in set(ids) if i not in cache]

    def one(i):
        data = get(f"{CORE}/athletes/{i}") or {}
        return i, data.get("displayName")

    with ThreadPoolExecutor(6) as pool:
        for i, name in pool.map(one, todo):
            if name:
                cache[i] = name
    cache_file.write_text(json.dumps(cache), encoding="utf-8")
    return cache


def props_for_event(espn_id):
    data = get(f"{CORE}/events/{espn_id}/competitions/{espn_id}/odds/{DRAFTKINGS}/propBets?limit=1000") or {}
    rows = []
    for item in data.get("items", []):
        stat = PROP_TYPES.get(item.get("type", {}).get("name"))
        line = (item.get("current") or {}).get("target", {}).get("value")
        if stat and line is not None:
            rows.append({"ESPN_ID": espn_id, "athlete_id": item["athlete"]["$ref"].split("/athletes/")[1].split("?")[0],
                         "stat": stat, "line": float(line),
                         "open_line": (item.get("open") or {}).get("target", {}).get("value"),
                         "updated": item.get("lastUpdated")})
    # Each line is listed twice (the over and the under side); keep one row per player and stat.
    return rows


def fetch_current_odds(schedule, player_logs, days_ahead=1):
    """
    Lines for every finished game this season plus the next `days_ahead` game days.
    Re-downloads only the days that are recent or not yet saved (older lines don't change).
    """
    from src.daily import norm_name                          # same name matching as the injury report
    odds_file, props_file = CURRENT_DIR / "odds.parquet", CURRENT_DIR / "props.parquet"
    sched = schedule[schedule["gameId"].str.startswith("002")].copy()
    sched["GAME_DATE"] = pd.to_datetime(sched["gameDateEst"]).dt.strftime("%Y-%m-%d")
    today = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    played = sorted(sched.loc[sched["GAME_DATE"] <= today, "GAME_DATE"].unique())
    ahead = sorted(sched.loc[sched["GAME_DATE"] > today, "GAME_DATE"].unique())[:days_ahead]

    old_lines = pd.read_parquet(odds_file) if odds_file.exists() else pd.DataFrame()
    old_props = pd.read_parquet(props_file) if props_file.exists() else pd.DataFrame()
    have_days = set(old_lines["GAME_DATE"].dt.strftime("%Y-%m-%d")) if len(old_lines) else set()
    recent = played[-2:]                                         # last two days: lines may have closed since
    days = sorted(set(d for d in played if d not in have_days) | set(recent) | set(ahead))
    if not days:
        return
    games = pd.DataFrame({"GAME_ID": sched["gameId"], "GAME_DATE": sched["GAME_DATE"],
                          "HOME": sched["homeTeam_teamTricode"], "AWAY": sched["awayTeam_teamTricode"]})
    lines = attach_game_ids(lines_for_days(days), games)
    if len(old_lines):
        lines = pd.concat([old_lines[~old_lines["GAME_ID"].isin(lines["GAME_ID"])], lines], ignore_index=True)
    lines.sort_values("GAME_DATE").to_parquet(odds_file, index=False)

    # ---- player props for those days ------------------------------------------------
    new_ids = lines.loc[lines["GAME_DATE"].dt.strftime("%Y-%m-%d").isin(days), "ESPN_ID"].tolist()
    with ThreadPoolExecutor(6) as pool:
        props = pd.DataFrame([r for rows in pool.map(props_for_event, new_ids) for r in rows])
    if props.empty:
        return
    props = props.drop_duplicates(["ESPN_ID", "athlete_id", "stat"])
    names = athlete_names(props["athlete_id"])
    props["PLAYER_NAME_ESPN"] = props["athlete_id"].map(names)
    props = props.merge(lines[["ESPN_ID", "GAME_ID", "GAME_DATE", "HOME", "AWAY"]], on="ESPN_ID", how="inner")
    # Match ESPN names to NBA player ids: same normalised name, on one of the two teams.
    roster = player_logs.sort_values("GAME_DATE").drop_duplicates("PLAYER_ID", keep="last")
    roster = roster.assign(key=roster["PLAYER_NAME"].map(norm_name))[["key", "PLAYER_ID", "PLAYER_NAME"]]
    roster = roster.drop_duplicates("key", keep=False)                           # ambiguous names: skip
    props["key"] = props["PLAYER_NAME_ESPN"].fillna("").map(norm_name)
    props = props.merge(roster, on="key", how="left").drop(columns="key")
    if len(old_props):
        props = pd.concat([old_props[~old_props["ESPN_ID"].isin(props["ESPN_ID"])], props], ignore_index=True)
    props.to_parquet(props_file, index=False)


def load_game_lines(include_current=True):
    files = sorted(RAW_DIR.glob("odds_*.parquet"))
    if include_current and (CURRENT_DIR / "odds.parquet").exists():
        files.append(CURRENT_DIR / "odds.parquet")
    if not files:
        return None
    lines = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return lines[["GAME_ID", "TOTAL_LINE", "SPREAD_HOME"]].drop_duplicates("GAME_ID", keep="last")


def main():
    ap = argparse.ArgumentParser(description="Download betting lines from ESPN")
    ap.add_argument("--history", action="store_true", help="game lines for the five finished seasons")
    args = ap.parse_args()
    if args.history:
        fetch_history()
    else:
        sched = pd.read_parquet(CURRENT_DIR / "schedule.parquet")
        logs = pd.read_parquet(CURRENT_DIR / "player_logs.parquet")
        start = time.time()
        fetch_current_odds(sched, logs)
        print(f"done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
