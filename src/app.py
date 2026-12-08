"""
Phase 12 - The SwishAI app: double-click it, and it does the daily loop for you.

What happens when you open it:
    1. A small web server starts on your own computer (http://127.0.0.1:8765, nobody
       else can reach it) and opens the app in its own window (Microsoft Edge "app mode").
    2. In the background it runs the daily loop (src/daily.py), the same one the
       scheduled task runs:  download -> grade yesterday -> learn -> predict the next game day.
    3. The window shows:
         * the predictions for every player expected to play on the next game day,
         * how yesterday's predictions did, and what SwishAI learned from them,
         * a chat bar: type a player's name ("lebron", "wemby", "how many will Curry score?")
           and you get his prediction.
    4. When you close the window, the server notices (the page stops checking in) and quits.

Chat bar: where does the number come from?
    * If the player plays on the next game day, you get the OFFICIAL pick: the one saved in
      tracking/predictions.csv before tip-off, and graded after the game.
    * Otherwise you get a PREVIEW of his team's next game, built the same way, but not saved
      (it is too early: injuries and rotations can change before that game).

Run by hand:   .venv\\Scripts\\python.exe -m src.app            (opens the window)
               .venv\\Scripts\\python.exe -m src.app --no-browser   (server only, for testing)
"""
import argparse
import difflib
import json
import math
import socket
import subprocess
import sys
import threading
import time
import traceback
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from src import daily, review
from src.config import CURRENT_DIR, CURRENT_SEASON, PROJECT_ROOT, TRACK_DIR

PORT = 8765
PAGE = Path(__file__).with_name("app.html")
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
IDLE_EXIT = 90            # seconds without a check-in from the window before the server quits

# Words people type around a name ("how many points will lebron score tomorrow?")
FILLER = {"how", "many", "much", "points", "point", "pts", "will", "does", "do", "is", "what", "whats", "s",
          "score", "scores", "get", "gets", "tomorrow", "tonight", "today", "next", "game", "predict", "prediction",
          "for", "the", "of", "about", "me", "show", "give", "please", "can", "you", "a", "his", "her", "on", "in"}
NICKNAMES = {"wemby": "victor wembanyama", "sga": "shai gilgeousalexander", "kd": "kevin durant",
             "ad": "anthony davis", "bron": "lebron james", "giannis": "giannis antetokounmpo",
             "luka": "luka doncic", "jokic": "nikola jokic", "joker": "nikola jokic", "steph": "stephen curry",
             "cp3": "chris paul", "ant": "anthony edwards", "dame": "damian lillard", "pg": "paul george",
             "jt": "jayson tatum", "kat": "karlanthony towns", "spida": "donovan mitchell", "tyrese": "tyrese maxey"}


# =============================================================================
# Background work: the daily run, and the data the chat bar needs
# =============================================================================
class Engine:
    def __init__(self):
        self.status = {"state": "idle", "message": "Starting ...", "started": None, "finished": None, "log": []}
        self.last_ping = time.time()
        self.heavy = threading.Lock()          # one feature build at a time
        self.data = None                       # (player, team, ages, sched), loaded once per daily run
        self.model = None
        self.previews = {}                     # (player_id, game_id) -> answer, so repeats are instant

    # ---- the daily loop ---------------------------------------------------------
    def run_daily(self):
        self.status.update(state="running", message="Downloading last night's games and updating predictions ...",
                           started=time.strftime("%H:%M:%S"))
        log_start = daily.LOG_FILE.stat().st_size if daily.LOG_FILE.exists() else 0
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run([sys.executable, "-m", "src.daily"], cwd=PROJECT_ROOT, creationflags=flags,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=40 * 60)
            # The scheduled task may have been running at the same moment: wait for it to finish.
            for _ in range(600):
                if not daily.LOCK_FILE.exists():
                    break
                self.status["message"] = "The scheduled SwishAI run is busy; waiting for it to finish ..."
                time.sleep(1)
            lines = self.read_log(log_start)
            failed = any("FAILED" in x or "giving up" in x for x in lines)
            self.status.update(state="error" if failed else "done", log=lines[-12:],
                               message="The update had a problem (details below); showing the last saved predictions."
                               if failed else "Up to date.", finished=time.strftime("%H:%M:%S"))
        except Exception as error:
            self.status.update(state="error", message=f"The update could not run: {error}", finished=time.strftime("%H:%M:%S"))
        self.data, self.previews = None, {}           # new games downloaded: reload on the next question
        threading.Thread(target=self.warm_up, daemon=True).start()

    @staticmethod
    def read_log(start):
        if not daily.LOG_FILE.exists():
            return []
        with open(daily.LOG_FILE, "rb") as f:
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
        return [line for line in text.splitlines() if line.strip()]

    def warm_up(self):
        """Load the data and the model now, so the first chat answer is quick."""
        try:
            self.get_data()
            self.get_model()
        except Exception:
            pass

    def get_data(self):
        if self.data is None:
            player, team, ages = daily.load_all()
            sched = pd.read_parquet(CURRENT_DIR / "schedule.parquet")
            sched = sched[sched["gameId"].str.startswith("002")].copy()
            sched["date"] = pd.to_datetime(sched["gameDateEst"]).dt.strftime("%Y-%m-%d")
            sched["tip"] = pd.to_datetime(sched["gameDateTimeUTC"], utc=True)
            sched = sched.rename(columns={"homeTeam_teamTricode": "home", "awayTeam_teamTricode": "away"})
            self.data = (player, team, ages, sched)
        return self.data

    def get_model(self):
        if self.model is None:
            self.model = daily.load_model()
        return self.model


ENGINE = Engine()


# =============================================================================
# Reading the saved record
# =============================================================================
def clean(obj):
    """Make numpy / pandas values safe for JSON (NaN becomes null)."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(obj) else round(float(obj), 2)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def pick_fields(df):
    out = pd.DataFrame({
        "player": df["PLAYER_NAME"], "player_id": df["PLAYER_ID"], "team": df["TEAM_ABBREVIATION"],
        "opp": df["OPPONENT"], "home": df["HOME"], "date": df["GAME_DATE"], "pred": df["p_blend"],
        "low": df["q10"], "high": df["q90"], "minutes": df["exp_min"], "season_avg": df["PTS_SEASON"]})
    for col in ["PTS", "MIN", "status", "source"]:
        if col in df:
            out[col.lower()] = df[col]
    return out.to_dict("records")


def other_stats(r):
    """Rebounds / assists / threes / PRA for one prediction row (Phase 13), if the stats models ran."""
    out = {}
    for t in ["reb", "ast", "fg3m", "pra"]:
        if f"p_{t}" in r and pd.notna(r[f"p_{t}"]):
            out[t] = {"pred": r[f"p_{t}"], "low": r[f"{t}_lo"], "high": r[f"{t}_hi"]}
    return out


def overview():
    """Everything the main screen shows."""
    preds = daily.load_predictions()
    state = daily.load_state()
    pending = preds[(preds["status"] == "pending") & (preds["source"] == "live")]
    next_day = pending["GAME_DATE"].min() if len(pending) else None
    upcoming = pending[pending["GAME_DATE"] == next_day].sort_values("p_blend", ascending=False)

    graded = preds[preds["status"] == "graded"]
    result = {"next_day": next_day, "picks": pick_fields(upcoming), "games": [], "yesterday": None,
              "season": None, "learned": [], "model_version": state.get("model_version"),
              "policy_reason": state.get("policy_reason", ""), "status": ENGINE.status}
    for (team, opp, home), _ in upcoming.groupby(["TEAM_ABBREVIATION", "OPPONENT", "HOME"]):
        if home == 1:
            result["games"].append({"home": team, "away": opp})

    if len(graded):
        last = graded["GAME_DATE"].max()
        night = review.decompose(graded[graded["GAME_DATE"] == last])
        night["reason"] = [review.main_cause(r) for _, r in night.iterrows()]
        worst = night.reindex(night["miss"].abs().sort_values(ascending=False).index).head(6)
        top = night.sort_values("p_blend", ascending=False).head(8)
        season_mae = (graded["p_blend"] - graded["PTS"]).abs().mean()
        night_mae = night["miss"].abs().mean()
        inside = ((night["PTS"] >= night["q10"]) & (night["PTS"] <= night["q90"])).mean()
        within5 = (night["miss"].abs() <= 5).mean()
        result["yesterday"] = {
            "date": last, "n": len(night), "mae": night_mae, "inside": inside, "within5": within5,
            "bias": (night["p_blend"] - night["PTS"]).mean(),
            "top": [{**p, "miss": m} for p, m in zip(pick_fields(top), top["miss"])],
            "worst": [{**p, "miss": m, "reason": r} for p, m, r in zip(pick_fields(worst), worst["miss"], worst["reason"])]}
        result["season"] = {"n": len(graded), "days": graded["GAME_DATE"].nunique(), "mae": season_mae,
                            "baseline_mae": (graded["p_baseline"] - graded["PTS"]).abs().mean()}
        result["learned"] = lessons(graded, night, state)
    return clean(result)


def lessons(graded, night, state):
    """Plain-language notes on what the last graded night taught us."""
    notes = []
    season_mae = (graded["p_blend"] - graded["PTS"]).abs().mean()
    night_mae = night["miss"].abs().mean()
    better = "better" if night_mae < season_mae else "worse"
    notes.append(f"Last graded night ({night['GAME_DATE'].iloc[0]}): missed by {night_mae:.2f} points on average, "
                 f"{better} than the season average of {season_mae:.2f}.")
    parts = night[["part_minutes", "part_volume", "part_shooting"]].abs().mean()
    names = {"part_minutes": "minutes (players played more or less than expected)",
             "part_volume": "shot volume (more or fewer shots than expected)",
             "part_shooting": "shooting luck (shots went in more or less than usual)"}
    notes.append(f"Biggest source of error that night: {names[parts.idxmax()]}.")
    for tier, label in [(0, "bench players"), (1, "mid scorers"), (2, "stars")]:
        g = night[review.tier_of(night["PTS_SEASON"]) == tier]
        if len(g) >= 5:
            b = (g["p_blend"] - g["PTS"]).mean()
            if abs(b) >= 2:
                notes.append(f"We guessed {label} too {'high' if b > 0 else 'low'} by {abs(b):.1f} points on average. "
                             "One night is mostly luck; the review only acts on a pattern that lasts.")
    if daily.DECISIONS_FILE.exists():
        dec = pd.read_csv(daily.DECISIONS_FILE)
        recent = dec[dec["date"] >= str((pd.Timestamp.now() - pd.Timedelta(days=2)).date())]
        for _, d in recent.iterrows():
            notes.append(f"Change made on {d['date']} ({d['action']}): {d['change']}")
    if state.get("policy_reason"):
        notes.append("Blend weights: " + state["policy_reason"])
    return notes


# =============================================================================
# The chat bar: find a player, then give his prediction
# =============================================================================
def match_players(query, pool):
    """pool: DataFrame with PLAYER_ID, PLAYER_NAME. Returns the best matches (a list of rows)."""
    q = daily.norm_name(query.replace("-", "").replace("'", ""))
    if q in NICKNAMES:
        q = NICKNAMES[q]
    tokens = [t for t in q.split() if t not in FILLER]
    for i, t in enumerate(tokens):
        tokens[i] = NICKNAMES.get(t, t)
    tokens = " ".join(tokens).split()
    if not tokens:
        return []
    pool = pool.copy()
    pool["norm"] = pool["PLAYER_NAME"].map(lambda n: daily.norm_name(n.replace("-", "").replace("'", "")))
    full = " ".join(tokens)
    exact = pool[pool["norm"] == full]
    if len(exact):
        return exact.to_dict("records")

    def score(norm):
        words = norm.split()
        s = 0.0
        for t in tokens:
            best = 0.0
            for w in words:
                if t == w:
                    best = max(best, 1.0)
                elif len(t) >= 3 and w.startswith(t):
                    best = max(best, 0.8)
                else:
                    r = difflib.SequenceMatcher(None, t, w).ratio()
                    if r >= 0.8:
                        best = max(best, r * 0.9)
            s += best
        return s / len(tokens)

    pool["score"] = pool["norm"].map(score)
    best = pool["score"].max()
    if best < 0.7:                          # last try: the whole query against whole names (typos)
        close = difflib.get_close_matches(full, pool["norm"].tolist(), n=4, cutoff=0.6)
        return pool[pool["norm"].isin(close)].to_dict("records")
    return pool[pool["score"] >= best - 0.05].sort_values("score", ascending=False).head(6).to_dict("records")


def player_history(preds, player_id):
    mine = preds[(preds["PLAYER_ID"] == player_id) & (preds["status"] == "graded")].sort_values("GAME_DATE")
    last = mine.tail(5)
    hist = [{"date": r.GAME_DATE, "opp": r.OPPONENT, "pred": r.p_blend, "actual": r.PTS} for r in last.itertuples()]
    mae = (mine["p_blend"] - mine["PTS"]).abs().mean() if len(mine) else None
    return hist, mae, len(mine)


def answer(query):
    query = (query or "").strip()
    if not query:
        return {"kind": "help"}
    preds = daily.load_predictions()
    preds["PLAYER_ID"] = preds["PLAYER_ID"].astype(int)
    with ENGINE.heavy:
        player, team, ages, sched = ENGINE.get_data()
    cur = player[(player["SEASON"] == CURRENT_SEASON) & (player["MIN"] > 0)]
    pool = cur.sort_values("GAME_DATE").drop_duplicates("PLAYER_ID", keep="last")[["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION"]]
    found = match_players(query, pool)
    if not found:
        return {"kind": "not_found", "query": query}
    if len(found) > 1:
        return {"kind": "choose", "query": query,
                "options": [{"name": f["PLAYER_NAME"], "team": f["TEAM_ABBREVIATION"]} for f in found]}
    me = found[0]
    pid, name, team_abbr = int(me["PLAYER_ID"]), me["PLAYER_NAME"], me["TEAM_ABBREVIATION"]
    last5 = cur[cur["PLAYER_ID"] == pid].sort_values("GAME_DATE").tail(5)
    base = {"player": name, "team": team_abbr, "last5": last5["PTS"].tolist()[::-1],
            "last5_opp": [m.split()[-1] for m in last5["MATCHUP"]][::-1]}
    base["history"], base["player_mae"], base["n_graded"] = player_history(preds, pid)

    # 1. an official pick for the next game day?
    official = preds[(preds["PLAYER_ID"] == pid) & (preds["status"] == "pending") & (preds["source"] == "live")]
    if len(official):
        r = official.sort_values("GAME_DATE").iloc[0]
        return clean({**base, "kind": "official", "date": r["GAME_DATE"], "opp": r["OPPONENT"], "home": r["HOME"],
                      "pred": r["p_blend"], "low": r["q10"], "high": r["q90"], "minutes": r["exp_min"],
                      "season_avg": r["PTS_SEASON"], "predicted_at": r["predicted_at"], "stats": other_stats(r)})

    # 2. otherwise a preview of his team's next game
    now = pd.Timestamp.now(tz="UTC")
    nxt = sched[(sched["gameStatus"] == 1) & (sched["tip"] > now)
                & ((sched["home"] == team_abbr) | (sched["away"] == team_abbr))
                & sched["home"].notna() & sched["away"].notna()].sort_values("tip")     # skip "opponent TBD" games
    if nxt.empty:
        return clean({**base, "kind": "no_game"})
    game = nxt.head(1)
    key = (pid, game["gameId"].iloc[0])
    if key not in ENGINE.previews:
        ENGINE.previews[key] = preview(pid, name, team_abbr, game)
    return clean({**base, **ENGINE.previews[key]})


def preview(pid, name, team_abbr, game):
    """Predict one player's next game the same way the daily loop does, without saving it."""
    with ENGINE.heavy:
        player, team, ages, sched = ENGINE.get_data()
        model = ENGINE.get_model()
        injured = daily.fetch_injuries()
        extra_p, extra_t, _ = daily.placeholder_rows(player, team, game, injured)
        note = None
        if pid not in set(extra_p["PLAYER_ID"]):                 # not expected to play: predict anyway, say why
            listed_out = injured is not None and injured.get(daily.norm_name(name)) in daily.INJURY_OUT
            note = ("He is listed as OUT on the injury report, so he probably won't play. "
                    if listed_out else "He missed his team's recent games, so he may not play. ") + \
                   "This number assumes he does."
            row = extra_p[extra_p["TEAM_ABBREVIATION"] == team_abbr].head(1).copy()
            if row.empty:
                row = extra_p.head(1).copy()
                row["TEAM_ABBREVIATION"] = team_abbr
            row["PLAYER_ID"], row["PLAYER_NAME"] = pid, name
            extra_p = pd.concat([extra_p, row], ignore_index=True)
        feats = daily.build_features(pd.concat([player, extra_p], ignore_index=True),
                                     pd.concat([team, extra_t], ignore_index=True), ages)
        rows = feats[(feats["GAME_ID"] == game["gameId"].iloc[0]) & (feats["PLAYER_ID"] == pid)]
        if rows.empty:
            return {"kind": "no_game"}
        state = daily.load_state()
        if not hasattr(ENGINE, "stats_model"):
            ENGINE.stats_model = daily.load_stats_model()
        p = daily.predict_rows(model, rows, state, "live", time.strftime("%Y-%m-%d %H:%M"),
                               stats_model=ENGINE.stats_model).iloc[0]
        cdf = np.cumsum(model.components["sim"].pmf(rows, n_sims=4000)[0])
    chances = {str(t): float(1 - cdf[t - 1]) for t in (10, 15, 20, 25, 30) if t - 1 < len(cdf)}
    return {"kind": "preview", "date": p["GAME_DATE"], "opp": p["OPPONENT"], "home": p["HOME"], "pred": p["p_blend"],
            "low": p["q10"], "high": p["q90"], "minutes": p["exp_min"], "season_avg": p["PTS_SEASON"],
            "chances": chances, "note": note, "stats": other_stats(p)}


# =============================================================================
# The web server
# =============================================================================
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):                     # keep the console quiet
        pass

    def send(self, body, kind="application/json", code=200):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        ENGINE.last_ping = time.time()
        try:
            if url.path in ("/", "/index.html"):
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/overview":
                self.send(overview())
            elif url.path == "/api/status":
                self.send(ENGINE.status)
            elif url.path == "/api/ask":
                self.send(answer(parse_qs(url.query).get("q", [""])[0]))
            elif url.path == "/api/refresh":
                if ENGINE.status["state"] != "running":
                    threading.Thread(target=ENGINE.run_daily, daemon=True).start()
                self.send({"ok": True})
            else:
                self.send({"error": "not found"}, code=404)
        except Exception as error:
            daily.log("app error:\n" + traceback.format_exc())
            self.send({"kind": "error", "error": str(error)}, code=500)


def port_in_use():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def open_window():
    url = f"http://127.0.0.1:{PORT}/"
    if EDGE.exists():
        subprocess.Popen([str(EDGE), f"--app={url}", "--window-size=1400,900"])
    else:
        webbrowser.open(url)


def main():
    ap = argparse.ArgumentParser(description="SwishAI app")
    ap.add_argument("--no-browser", action="store_true", help="start the server without opening a window")
    ap.add_argument("--no-update", action="store_true", help="skip the daily run (just show saved predictions)")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    if port_in_use():                                  # already open: just show the window again
        if not args.no_browser:
            open_window()
        return
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if args.no_update:
        ENGINE.status.update(state="done", message="Showing saved predictions (update skipped).")
        threading.Thread(target=ENGINE.warm_up, daemon=True).start()
    else:
        threading.Thread(target=ENGINE.run_daily, daemon=True).start()
    if not args.no_browser:
        open_window()

    # Quit once the window has been closed for a while (and no update is half-way through).
    while True:
        time.sleep(5)
        if time.time() - ENGINE.last_ping > IDLE_EXIT and ENGINE.status["state"] != "running":
            server.shutdown()
            return


if __name__ == "__main__":
    main()
