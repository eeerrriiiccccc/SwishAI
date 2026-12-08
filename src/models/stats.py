"""
Phase 13 - More than points: rebounds, assists, threes made, and points + rebounds + assists.

The points model took twelve phases. For the other stats we reuse the best single design
from Phase 7, the HYBRID (linear regression for the straight-line part, LightGBM trees for
the "it depends" part, trained on absolute error so it aims at the typical game), with:
    * the same 73 pre-game inputs as the points model (minutes, role, teammates out, pace,
      the betting market...), plus
    * each stat's own history: last 5 / 10 / 30 games, season average, a weighted average,
      and offensive / defensive rebounds and assists per minute (src/features.py, STAT_FEATURES).

RANGES (80%): the model is trained on the older seasons and its misses are collected on the
newest training season (which it did not see). Misses are grouped by the size of the
prediction (a 2-rebound guard and a 12-rebound center miss in different ways), and the 10th
and 90th percentile miss of each group become the range. Checked on the validation season.

Run:
    .venv\\Scripts\\python.exe -m src.models.stats           (validation, 2024-25)
    .venv\\Scripts\\python.exe -m src.models.stats --test    (ONE-TIME score on the locked 2025-26 season)
    .venv\\Scripts\\python.exe -m src.models.stats --final   (train on all five seasons and save the model)
"""
import argparse
import pickle
import warnings

import numpy as np
import pandas as pd

from src.config import MODELS_DIR, RESULTS_DIR
from src.evaluate import get_split, load_data
from src.features import FEATURES, STAT_FEATURES
from src.models.trees import LightGBM

STATS_FILE = MODELS_DIR / "swishai_stats.pkl"
TARGETS = {"REB": "rebounds", "AST": "assists", "FG3M": "threes made", "PRA": "points + rebounds + assists"}
# The no-ML bar to beat: a weighted recent average of the same stat.
BASELINE = {"REB": "REB_EWM10", "AST": "AST_EWM10", "FG3M": "FG3M_EWM10", "PRA": None}
N_BINS = 10


def add_pra(df):
    """PRA (points + rebounds + assists): a popular combined stat. Its own target and baseline."""
    if "PRA" not in df:
        df = df.assign(PRA=df["PTS"] + df["REB"] + df["AST"])
    return df.assign(PRA_EWM10=df["PTS_EWM10"] + df["REB_EWM10"] + df["AST_EWM10"])


class StatModel:
    def __init__(self, target, features=None):
        self.target = target
        self.features = list(features or FEATURES) + STAT_FEATURES + (["PRA_EWM10"] if target == "PRA" else [])

    def _hybrid(self):
        return LightGBM("regression_l1", hybrid=True, features=self.features, target=self.target)

    def fit(self, train):
        train = add_pra(train)
        newest = sorted(train["SEASON"].unique())[-1]
        inner_train, inner_valid = train[train["SEASON"] != newest], train[train["SEASON"] == newest]
        # Misses on a season the model did not train on, grouped by prediction size.
        probe = self._hybrid().fit(inner_train)
        pred = probe.predict(inner_valid)
        self.edges = np.quantile(pred, np.linspace(0, 1, N_BINS + 1)[1:-1])
        miss = inner_valid[self.target].to_numpy(float) - pred
        group = np.digitize(pred, self.edges)
        self.miss_q = {g: np.quantile(miss[group == g], [0.10, 0.90]) for g in range(N_BINS)}
        # Threes made are tiny whole numbers (mostly 0, 1, 2), too lumpy for "prediction + miss".
        # For them each group stores the real values' own 10th / 90th percentile, rounded OUTWARD
        # ("lower" / "higher"), so the range holds AT LEAST 80% of games.
        y = inner_valid[self.target].to_numpy(float)
        self.value_q = {g: (np.quantile(y[group == g], 0.10, method="lower"),
                            np.quantile(y[group == g], 0.90, method="higher")) for g in range(N_BINS)}
        self.model = self._hybrid().fit(train)
        return self

    def predict(self, df):
        return np.clip(self.model.predict(add_pra(df)), 0, None)

    def interval(self, df, pred=None):
        """
        80% range: (low, high), whole numbers, never below 0, both ends included.
        Stats are whole numbers, so rounding matters: a real value y is at least pred + q10
        exactly when y >= ceil(pred + q10), and at most pred + q90 exactly when
        y <= floor(pred + q90). Rounding the other way would make the range too wide.
        """
        pred = self.predict(df) if pred is None else pred
        group = np.digitize(pred, self.edges)
        if self.target == "FG3M":
            v = np.array([self.value_q[g] for g in group])
            return v[:, 0], v[:, 1]
        q = np.array([self.miss_q[g] for g in group])
        low = np.clip(np.ceil(pred + q[:, 0]), 0, None)
        return low, np.maximum(np.floor(pred + q[:, 1]), low)


class StatSet:
    """All four stat models together (saved as one file)."""

    def __init__(self, features=None):
        self.models = {t: StatModel(t, features) for t in TARGETS}

    def fit(self, train):
        for t, m in self.models.items():
            print(f"  training the {TARGETS[t]} model ...")
            m.fit(train)
        return self

    def predict(self, df):
        """{'REB': (pred, low, high), ...}"""
        out = {}
        for t, m in self.models.items():
            p = m.predict(df)
            out[t] = (p, *m.interval(df, p))
        return out


def score_table(model, rows, label):
    rows = add_pra(rows)
    preds = model.predict(rows)
    out = []
    for t, (p, lo, hi) in preds.items():
        y = rows[t].to_numpy(float)
        base = rows[BASELINE[t] or "PRA_EWM10"].fillna(rows[t].mean()).to_numpy(float)
        out.append({"split": label, "stat": TARGETS[t], "games": len(y), "MAE model": np.abs(p - y).mean(),
                    "MAE weighted avg": np.abs(base - y).mean(),
                    "gain": 1 - np.abs(p - y).mean() / np.abs(base - y).mean(),
                    "80% range held": ((y >= lo) & (y <= hi)).mean(), "beaten": (y > p).mean() + 0.5 * (y == p).mean()})
    return pd.DataFrame(out)


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="one-time score on the locked 2025-26 season")
    ap.add_argument("--final", action="store_true", help="train on all five seasons and save")
    args = ap.parse_args()
    df = load_data()
    pd.set_option("display.width", 200)

    if args.final:
        # Import the class by its full name, so the saved file says "src.models.stats.StatSet"
        # (not "__main__.StatSet", which other programs could not load).
        from src.models.stats import StatSet as SavedStatSet
        model = SavedStatSet().fit(df)
        with open(STATS_FILE, "wb") as f:
            pickle.dump(model, f)
        print(f"saved {STATS_FILE}")
        return

    split = "test" if args.test else "valid"
    train, evaluation = get_split(df, split)
    if args.test:
        print("NOTE: scoring on the TEST season - only once, for the final number.")
    table = score_table(StatSet().fit(train), evaluation, "2025-26 test" if args.test else "2024-25 validation")
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / f"stats_{split}.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
