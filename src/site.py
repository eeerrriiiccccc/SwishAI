"""
Phase 13 - The public results page: one HTML file that anyone can open.

It shows what SwishAI predicts for the next game day, how last night went, how accurate it
has been all season (against a simple average and against the sportsbook line), and what the
project taught me. It is rebuilt by every daily run, from tracking/predictions.csv.

    site/index.html     the page (self-contained: data, styles and the chart are all inside)

Publishing (GitHub Pages) is OFF until you switch it on: set "publish_site": true in
tracking/state.json. Then each daily run copies the page to the repository's `gh-pages`
branch and pushes it, and GitHub serves it at https://<user>.github.io/SwishAI/.

Run by hand:
    .venv\\Scripts\\python.exe -m src.site               (build site/index.html)
    .venv\\Scripts\\python.exe -m src.site --publish     (build and push to gh-pages)
"""
import argparse
import html
import json
import shutil
import subprocess

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, TRACK_DIR

SITE_DIR = PROJECT_ROOT / "site"
PAGES_DIR = PROJECT_ROOT / ".gh-pages"            # a second checkout of the gh-pages branch (git worktree)
REPO_URL = "https://github.com/eeerrriiiccccc/SwishAI"


def _num(x, digits=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), digits)


def build_data(preds, state):
    g = preds[preds["status"] == "graded"].copy()
    g["err"] = (g["p_blend_static"] - g["PTS"]).abs()
    g["err_base"] = (g["p_baseline"] - g["PTS"]).abs()
    data = {"updated": pd.Timestamp.now().strftime("%B %d, %Y, %I:%M %p").replace(" 0", " "),
            "repo": REPO_URL}

    # ---- headline numbers ----------------------------------------------------------
    inside = ((g["PTS"] >= g["q10"]) & (g["PTS"] <= g["q90"])).mean()
    b = g[g["prop_close"].notna()]
    data["kpi"] = {
        "graded": int(len(g)), "days": int(g["GAME_DATE"].nunique()),
        "mae": _num(g["err"].mean(), 2), "mae_base": _num(g["err_base"].mean(), 2),
        "better": _num(100 * (1 - g["err"].mean() / g["err_base"].mean()), 1),
        "inside": _num(100 * inside, 0),
        "line_games": int(len(b)),
        "mae_line_ours": _num((b["p_blend_static"] - b["PTS"]).abs().mean(), 2) if len(b) else None,
        "mae_line_book": _num((b["prop_close"] - b["PTS"]).abs().mean(), 2) if len(b) else None,
    }

    # ---- accuracy over time: 7-game-day rolling MAE ----------------------------------
    daily = g.groupby("GAME_DATE").agg(n=("err", "size"), e=("err", "sum"), eb=("err_base", "sum")).reset_index()
    roll = daily[["n", "e", "eb"]].rolling(7, min_periods=3).sum()
    daily["ours"], daily["base"] = roll["e"] / roll["n"], roll["eb"] / roll["n"]
    daily = daily.dropna(subset=["ours"])
    data["trend"] = [{"date": d, "ours": _num(o, 3), "base": _num(bb, 3), "n": int(n)}
                     for d, o, bb, n in zip(daily["GAME_DATE"], daily["ours"], daily["base"], roll.loc[daily.index, "n"])]

    # ---- next game day ---------------------------------------------------------------
    pend = preds[(preds["status"] == "pending") & (preds["source"] == "live")]
    if len(pend):
        day = pend["GAME_DATE"].min()
        pend = pend[pend["GAME_DATE"] == day].sort_values("p_blend", ascending=False).head(30)
        data["next_day"] = day
        data["picks"] = [{"player": r.PLAYER_NAME, "team": r.TEAM_ABBREVIATION, "opp": r.OPPONENT, "home": int(r.HOME),
                          "pts": _num(r.p_blend), "lo": int(r.q10), "hi": int(r.q90),
                          "reb": _num(getattr(r, "p_reb", np.nan)), "ast": _num(getattr(r, "p_ast", np.nan)),
                          "fg3m": _num(getattr(r, "p_fg3m", np.nan))} for r in pend.itertuples()]

    # ---- last graded night --------------------------------------------------------------
    last = g["GAME_DATE"].max()
    night = g[g["GAME_DATE"] == last]
    data["last_day"] = last
    data["last_mae"] = _num(night["err"].mean(), 2)
    data["last_inside"] = _num(100 * ((night["PTS"] >= night["q10"]) & (night["PTS"] <= night["q90"])).mean(), 0)
    data["last"] = [{"player": r.PLAYER_NAME, "team": r.TEAM_ABBREVIATION, "opp": r.OPPONENT,
                     "pts": _num(r.p_blend), "lo": int(r.q10), "hi": int(r.q90), "actual": int(r.PTS)}
                    for r in night.sort_values("p_blend", ascending=False).head(12).itertuples()]
    return data


LESSONS = [
    ("Leakage is the real enemy.",
     "Same-game stats (minutes, shots) predict points almost perfectly, but aren't known before tip-off. "
     "Every input uses only earlier games, and an automated test scrambles the future to prove it."),
    ("Most of the error is luck.",
     "Splitting each miss into minutes, shot volume and shooting shows that even perfect knowledge of minutes "
     "and shot count would leave about 2.6 points of error: hot and cold shooting nights nobody can predict."),
    ("Very different models agree to within 0.01 points.",
     "Linear regression + LightGBM, a neural-net ensemble and a Monte Carlo simulation all land within a "
     "hundredth of a point of each other. When different models agree that closely, the inputs are the limit, not the model."),
    ("Retraining mid-season did nothing.",
     "A fair test (train without last week, score last week) showed no gain: this season's games were 3% of the "
     "training data. A change only goes live if it beats the old way by more than its uncertainty."),
    ("The betting market's game lines added nothing.",
     "Five seasons of over/unders and spreads, as inputs, changed the error by less than its uncertainty. "
     "Our own pace, ratings and 'who is missing' inputs already knew it."),
    ("The sportsbook still wins, narrowly.",
     "On the same players, the closing points line misses by about 2% less than SwishAI. "
     "It is set minutes before tip-off, with late news; SwishAI's picks are made earlier. "
     "This is a measuring stick, not betting advice."),
]


def render(data):
    lessons = "".join(f"<li><b>{html.escape(a)}</b> {html.escape(b)}</li>" for a, b in LESSONS)
    return PAGE.replace("/*DATA*/null", json.dumps(data)).replace("<!--LESSONS-->", lessons)


def build():
    from src.daily import load_predictions, load_state
    preds = load_predictions()
    if (preds["status"] == "graded").sum() == 0:
        return None
    SITE_DIR.mkdir(exist_ok=True)
    out = SITE_DIR / "index.html"
    out.write_text(render(build_data(preds, load_state())), encoding="utf-8")
    return out


def git(*args, cwd=PROJECT_ROOT):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def publish():
    """Copy the page to the gh-pages branch (its own folder, .gh-pages/) and push it."""
    if not PAGES_DIR.exists():
        branches = git("branch", "--list", "gh-pages")
        if branches:
            git("worktree", "add", str(PAGES_DIR), "gh-pages")
        else:
            git("worktree", "add", "--orphan", "-b", "gh-pages", str(PAGES_DIR))
    shutil.copy(SITE_DIR / "index.html", PAGES_DIR / "index.html")
    (PAGES_DIR / ".nojekyll").write_text("")
    git("add", "index.html", ".nojekyll", cwd=PAGES_DIR)
    if not git("status", "--porcelain", cwd=PAGES_DIR):
        return "no change"
    git("commit", "-m", f"Results page {pd.Timestamp.now():%Y-%m-%d %H:%M}", cwd=PAGES_DIR)
    git("push", "-u", "origin", "gh-pages", cwd=PAGES_DIR)
    return "pushed"


def main():
    ap = argparse.ArgumentParser(description="Build (and optionally publish) the SwishAI results page")
    ap.add_argument("--publish", action="store_true", help="push the page to the gh-pages branch")
    args = ap.parse_args()
    out = build()
    print(f"built {out}")
    if args.publish:
        print(publish())


# =============================================================================
# The page. Colors and marks follow one validated palette (blue = SwishAI, orange = the
# simple average; both pass the color-blindness checks), with light and dark versions.
# =============================================================================
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SwishAI: live NBA points forecasts, graded every night</title>
<meta name="description" content="A machine-learning model predicts every NBA player's points before tip-off, then grades itself in public.">
<style>
:root {
  color-scheme: light;
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink-2: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --s1: #257de0; --s2: #f47230; --good: #006c10;
  --font: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
@media (prefers-color-scheme: dark) {
  :root { color-scheme: dark; --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c;
          --grid: #303030; --axis: #474747; --s1: #338ced; --s2: #e76624; --good: #53c556; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 15px/1.55 var(--font); }
main { max-width: 980px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 30px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 19px; margin: 40px 0 4px; }
.sub { color: var(--ink-2); }
.card { background: var(--surface); border: 1px solid var(--grid); border-radius: 10px; padding: 18px 20px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-top: 22px; }
.tile .label { color: var(--ink-2); font-size: 13px; }
.tile .value { font-size: 28px; font-weight: 600; font-variant-numeric: tabular-nums; margin: 2px 0; }
.tile .note { color: var(--ink-2); font-size: 13px; }
.up { color: var(--good); font-weight: 600; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 14px; }
th { text-align: left; color: var(--ink-2); font-weight: 500; border-bottom: 1px solid var(--axis); padding: 6px 8px; }
td { padding: 6px 8px; border-bottom: 1px solid var(--grid); }
td.n, th.n { text-align: right; }
.scroll { overflow-x: auto; }
.legend { display: flex; gap: 18px; color: var(--ink-2); font-size: 13px; margin: 8px 0 4px; }
.key { display: inline-block; width: 16px; height: 2px; vertical-align: middle; margin-right: 6px; border-radius: 1px; }
#chart { position: relative; }
#chart svg { display: block; width: 100%; height: auto; }
.tip { position: absolute; pointer-events: none; background: var(--surface); border: 1px solid var(--axis);
       border-radius: 8px; padding: 8px 10px; font-size: 13px; box-shadow: 0 4px 14px #0002; display: none; white-space: nowrap; }
.tip .row { display: flex; align-items: center; gap: 6px; }
.dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
details { margin-top: 10px; color: var(--ink-2); font-size: 14px; }
ol.lessons { padding-left: 20px; } ol.lessons li { margin: 10px 0; }
footer { margin-top: 48px; color: var(--ink-2); font-size: 13px; }
a { color: var(--s1); }
.hit { color: var(--good); font-weight: 600; }
</style>
</head>
<body>
<main>
  <h1>SwishAI</h1>
  <div class="sub">A machine-learning model predicts how many points every NBA player will score, before tip-off,
    then grades itself in public. Updated <span id="updated"></span>.</div>

  <div class="tiles" id="tiles"></div>

  <h2>Accuracy over the season</h2>
  <div class="sub">Average points missed per player, over the last 7 game days (lower is better).</div>
  <div class="card" style="margin-top:10px">
    <div class="legend"><span><span class="key" style="background:var(--s1)"></span>SwishAI</span>
      <span><span class="key" style="background:var(--s2)"></span>Simple weighted average (no machine learning)</span></div>
    <div id="chart"><div class="tip" id="tip"></div></div>
    <details><summary>Show as a table</summary><div class="scroll" id="trendTable"></div></details>
  </div>

  <h2 id="nextTitle">Next game day</h2>
  <div class="sub">Top expected scorers. The range holds 80% of outcomes: one game in five lands outside it, by design.</div>
  <div class="card scroll" style="margin-top:10px" id="picks"></div>

  <h2 id="lastTitle">Last night</h2>
  <div class="sub" id="lastSub"></div>
  <div class="card scroll" style="margin-top:10px" id="last"></div>

  <h2>What this project taught me</h2>
  <ol class="lessons"><!--LESSONS--></ol>

  <footer>Built from scratch in Python (NumPy, LightGBM, PyTorch): 131,000 player-games from five seasons,
    68 pre-game inputs. Code, methods and the full daily report: <a id="repo"></a>.
    Forecasts for interest only; not betting advice.</footer>
</main>
<script>
const D = /*DATA*/null;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const f1 = x => x == null ? "–" : x.toFixed(1);
const day = d => new Date(d + "T12:00:00").toLocaleDateString("en-US", {weekday: "long", month: "long", day: "numeric"});
const short = d => new Date(d + "T12:00:00").toLocaleDateString("en-US", {month: "short", day: "numeric"});

$("updated").textContent = D.updated;
$("repo").textContent = D.repo.replace("https://", ""); $("repo").href = D.repo;

// ---- stat tiles ----
const k = D.kpi, tiles = [
  ["Predictions graded", k.graded.toLocaleString(), `over ${k.days} game days this season`],
  ["Average miss", `${k.mae} pts`, `<span class="up">${k.better}% better</span> than a simple average (${k.mae_base})`],
  ["80% ranges", `${k.inside}%`, "of real scores landed inside (80% is honest)"],
];
if (k.mae_line_book != null)
  tiles.push(["Average miss vs the sportsbook", `${k.mae_line_ours} <span style="font-size:15px;color:var(--ink-2);font-weight:500">vs ${k.mae_line_book}</span>`,
              `SwishAI vs the closing points line, on ${k.line_games.toLocaleString()} player-games that had one. The line wins, narrowly`]);
$("tiles").innerHTML = tiles.map(([l, v, n]) =>
  `<div class="card tile"><div class="label">${l}</div><div class="value">${v}</div><div class="note">${n}</div></div>`).join("");

// ---- line chart with hover ----
(function chart() {
  const T = D.trend; if (!T.length) return;
  const W = 900, H = 300, m = {l: 44, r: 92, t: 14, b: 30};
  const vals = T.flatMap(t => [t.ours, t.base]);
  let lo = Math.floor(Math.min(...vals) * 4) / 4 - 0.25, hi = Math.ceil(Math.max(...vals) * 4) / 4 + 0.25;
  const x = i => m.l + (T.length === 1 ? 0 : i * (W - m.l - m.r) / (T.length - 1));
  const y = v => m.t + (hi - v) * (H - m.t - m.b) / (hi - lo);
  const step = (hi - lo) > 2 ? 0.5 : 0.25;
  let g = "";
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step)
    g += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)" stroke-width="1"/>` +
         `<text x="${m.l - 8}" y="${y(v) + 4}" text-anchor="end" font-size="12" fill="var(--ink-2)">${v.toFixed(2)}</text>`;
  const every = Math.max(1, Math.ceil(T.length / 7));
  // date ticks: evenly spaced, plus the last day (unless it would crowd the previous tick)
  T.forEach((t, i) => { if ((i % every === 0 && T.length - 1 - i >= every * 0.6) || i === T.length - 1)
    g += `<text x="${x(i)}" y="${H - 8}" text-anchor="middle" font-size="12" fill="var(--ink-2)">${short(t.date)}</text>`; });
  const path = key => T.map((t, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(t[key]).toFixed(1)}`).join("");
  const n = T.length - 1, end = T[n];
  // direct labels at the line ends, pushed apart only if they would overlap
  let ya = y(end.ours), yb = y(end.base);
  if (Math.abs(ya - yb) < 16) { const mid = (ya + yb) / 2, s = ya < yb ? -8 : 8; ya = mid + s; yb = mid - s; }
  const svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Rolling average miss: SwishAI vs a simple average">
    ${g}<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}" stroke="var(--axis)" stroke-width="1"/>
    <path d="${path("base")}" fill="none" stroke="var(--s2)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
    <path d="${path("ours")}" fill="none" stroke="var(--s1)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
    <circle cx="${x(n)}" cy="${y(end.base)}" r="4" fill="var(--s2)" stroke="var(--surface)" stroke-width="2"/>
    <circle cx="${x(n)}" cy="${y(end.ours)}" r="4" fill="var(--s1)" stroke="var(--surface)" stroke-width="2"/>
    <text x="${x(n) + 10}" y="${ya + 4}" font-size="12" fill="var(--ink)">SwishAI ${end.ours.toFixed(2)}</text>
    <text x="${x(n) + 10}" y="${yb + 4}" font-size="12" fill="var(--ink-2)">Average ${end.base.toFixed(2)}</text>
    <g id="hover" style="display:none"><line id="hx" y1="${m.t}" y2="${H - m.b}" stroke="var(--axis)" stroke-width="1"/>
      <circle id="h1" r="4" fill="var(--s1)" stroke="var(--surface)" stroke-width="2"/>
      <circle id="h2" r="4" fill="var(--s2)" stroke="var(--surface)" stroke-width="2"/></g>
    <rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent" id="hitbox"/>
  </svg>`;
  $("chart").insertAdjacentHTML("beforeend", svg);
  const svgEl = $("chart").querySelector("svg"), tip = $("tip");
  function show(evt) {
    const r = svgEl.getBoundingClientRect(), px = (evt.clientX - r.left) * W / r.width;
    const i = Math.max(0, Math.min(n, Math.round((px - m.l) / ((W - m.l - m.r) / Math.max(1, n)))));
    const t = T[i];
    $("hover").style.display = "";
    $("hx").setAttribute("x1", x(i)); $("hx").setAttribute("x2", x(i));
    $("h1").setAttribute("cx", x(i)); $("h1").setAttribute("cy", y(t.ours));
    $("h2").setAttribute("cx", x(i)); $("h2").setAttribute("cy", y(t.base));
    tip.innerHTML = `<b>7 game days to ${short(t.date)}</b> <span style="color:var(--ink-2)">(${t.n} players)</span>
      <div class="row"><span class="dot" style="background:var(--s1)"></span>SwishAI <b>${t.ours.toFixed(2)}</b></div>
      <div class="row"><span class="dot" style="background:var(--s2)"></span>Simple average <b>${t.base.toFixed(2)}</b></div>`;
    tip.style.display = "block";
    const left = x(i) * r.width / W;
    tip.style.left = Math.min(left + 12, r.width - tip.offsetWidth - 4) + "px";
    tip.style.top = (y(Math.max(t.ours, t.base)) * r.height / H - tip.offsetHeight - 8 + 4) + "px";
  }
  $("hitbox").addEventListener("mousemove", show);
  $("hitbox").addEventListener("mouseleave", () => { $("hover").style.display = "none"; tip.style.display = "none"; });
  $("trendTable").innerHTML = `<table><tr><th>7 game days to</th><th class="n">Players</th><th class="n">SwishAI</th><th class="n">Simple average</th></tr>` +
    T.map(t => `<tr><td>${short(t.date)}</td><td class="n">${t.n}</td><td class="n">${t.ours.toFixed(2)}</td><td class="n">${t.base.toFixed(2)}</td></tr>`).join("") + `</table>`;
})();

// ---- next game day ----
if (D.picks && D.picks.length) {
  $("nextTitle").textContent = "Next game day: " + day(D.next_day);
  const hasStats = D.picks.some(p => p.reb != null);
  $("picks").innerHTML = `<table><tr><th>Player</th><th>Game</th><th class="n">Points</th><th class="n">80% range</th>` +
    (hasStats ? `<th class="n">Rebounds</th><th class="n">Assists</th><th class="n">Threes</th>` : "") + `</tr>` +
    D.picks.map(p => `<tr><td>${esc(p.player)}</td><td>${esc(p.team)} ${p.home ? "vs" : "@"} ${esc(p.opp)}</td>
      <td class="n"><b>${f1(p.pts)}</b></td><td class="n">${p.lo}–${p.hi}</td>` +
      (hasStats ? `<td class="n">${f1(p.reb)}</td><td class="n">${f1(p.ast)}</td><td class="n">${f1(p.fg3m)}</td>` : "") + `</tr>`).join("") + `</table>`;
} else {
  $("picks").innerHTML = `<div class="sub">No games scheduled yet.</div>`;
}

// ---- last night ----
$("lastTitle").textContent = "Last graded night: " + day(D.last_day);
$("lastSub").textContent = `Average miss ${D.last_mae} points; ${D.last_inside}% of scores landed inside the 80% range. Top expected scorers:`;
$("last").innerHTML = `<table><tr><th>Player</th><th>Game</th><th class="n">Predicted</th><th class="n">80% range</th><th class="n">Actual</th></tr>` +
  D.last.map(p => `<tr><td>${esc(p.player)}</td><td>${esc(p.team)} v ${esc(p.opp)}</td><td class="n">${f1(p.pts)}</td>
    <td class="n">${p.lo}–${p.hi}</td><td class="n">${p.actual}${p.actual >= p.lo && p.actual <= p.hi ? ' <span class="hit" title="inside the range">✓</span>' : ""}</td></tr>`).join("") + `</table>`;
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
