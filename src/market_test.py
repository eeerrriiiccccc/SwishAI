"""
Phase 13 - Does the betting market's game line make SwishAI better? (version 2 vs version 3)

Version 3 adds 5 inputs from the sportsbooks' game lines (src/features.py, add_market_features):
the over/under, the spread, blowout risk, the points the market expects his team to score, and
how that compares with our own team ratings.

Same fair procedure as version 2 (README, Phase 11):
    CHECK 1  learn from 2021-24, score 2024-25 (the validation season)
    CHECK 2  learn from all five finished seasons, score this season's games so far
             (2026-27: no model has ever trained on them)
The locked 2025-26 test season is NOT used: its one-time score stays the version 1 number.
A difference only counts if it is bigger than its uncertainty (paired standard error).

Run (takes ~20-30 minutes; it trains the full blend four times):
    .venv\\Scripts\\python.exe -m src.market_test
"""
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from src.config import CURRENT_SEASON, MODELS_DIR, RESULTS_DIR
from src.evaluate import MIN_GAMES, get_split, load_data
from src.features import FEATURE_SETS, build_features
from src.models.blend import BLEND_WEIGHTS, Blend
from src.predict import load_all
from src.review import paired

CANDIDATE_FILE = MODELS_DIR / "swishai_blend_v3_candidate.pkl"


def component_preds(model, df):
    out = {k: m.predict(df) for k, m in model.components.items()}
    out["blend"] = sum(BLEND_WEIGHTS[k] * out[k] for k in BLEND_WEIGHTS)
    return out


def compare(name, y, preds, tier, blowout):
    rows = []
    for part in ["hybrid", "nn", "sim", "blend"]:
        e2, e3 = preds["v2"][part] - y, preds["v3"][part] - y
        diff, se = paired(e3, e2)
        row = {"check": name, "model": part, "games": len(y), "MAE v2": np.abs(e2).mean(), "MAE v3": np.abs(e3).mean(),
               "change": diff, "SE": se}
        if part == "blend":
            for t, label in enumerate(["bench", "mid", "star"]):
                m = tier == t
                row[f"change {label}"] = paired(e3[m], e2[m])[0]
            row["change blowout risk"] = paired(e3[blowout], e2[blowout])[0]
        rows.append(row)
    return rows


def main():
    warnings.filterwarnings("ignore")
    start = time.time()
    df = load_data()
    results = []

    # ---- CHECK 1: validation season ----------------------------------------------------
    train, valid = get_split(df, "valid")
    preds = {}
    for version in ["v2", "v3"]:
        print(f"[check 1] training {version} on 2021-24 ... ({time.time() - start:.0f}s)")
        preds[version] = component_preds(Blend(BLEND_WEIGHTS, FEATURE_SETS[version]).fit(train), valid)
    y = valid["PTS"].to_numpy(float)
    tier = np.digitize(valid["PTS_SEASON"].fillna(0), [10, 20])
    blowout = (valid["ABS_NET_RTG_GAP"] >= 10).to_numpy()
    results += compare("2024-25 validation", y, preds, tier, blowout)

    # ---- CHECK 2: this season, never trained on -------------------------------------------
    player, team, ages = load_all()
    feats = build_features(player, team, ages)
    cur = feats[(feats["SEASON"] == CURRENT_SEASON) & (feats["GAMES_PLAYED_BEFORE"] >= MIN_GAMES)].reset_index(drop=True)
    preds = {}
    for version in ["v2", "v3"]:
        print(f"[check 2] training {version} on all five seasons ... ({time.time() - start:.0f}s)")
        model = Blend(BLEND_WEIGHTS, FEATURE_SETS[version]).fit(df)
        preds[version] = component_preds(model, cur)
        if version == "v3":
            with open(CANDIDATE_FILE, "wb") as f:
                pickle.dump(model, f)
    y = cur["PTS"].to_numpy(float)
    tier = np.digitize(cur["PTS_SEASON"].fillna(0), [10, 20])
    blowout = (cur["ABS_NET_RTG_GAP"] >= 10).to_numpy()
    results += compare(f"{CURRENT_SEASON} so far (unseen)", y, preds, tier, blowout)

    table = pd.DataFrame(results)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "market_test.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nchange = MAE v3 - MAE v2 (negative = version 3 is better); SE = its uncertainty")
    print(table.round(4).to_string(index=False))
    print(f"\nv3 candidate saved to {CANDIDATE_FILE} ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
