# SwishAI daily report

Updated 2026-12-05 17:00. This file is rewritten automatically by `python -m src.daily`.

## Where things stand

- **6,924 predictions graded** over 44 game days this season (2,568 made live before tip-off, the rest filled in afterwards from pre-game data).
- **Blend error this season: 4.38 points per game** (simple weighted average: 4.76; last season's locked test: 4.42).
- **Blend in use: static**, weights hybrid 0.50 / neural nets 0.40 / simulation 0.10; offset +0.00; bench / mid / star offsets +0.00 / +0.00 / +0.00.
- **46 predictions waiting** for games on 2026-12-05.

## Last graded night: 2026-12-04

38 players graded. Blend missed by **5.27** points on average; 79% of scores landed inside the 80% range.

**Top expected scorers**

| Player | Game | Predicted | 80% range | Actual | Miss |
| --- | --- | --- | --- | --- | --- |
| Victor Wembanyama | SAS v DAL | 27.8 | 17-41 | 40 | +12.2 |
| Tyrese Maxey | PHI v ATL | 24.9 | 16-37 | 15 | -9.9 |
| Joel Embiid | PHI v ATL | 23.6 | 14-35 | 24 | +0.4 |
| Cooper Flagg | DAL v SAS | 23.3 | 14-35 | 38 | +14.7 |
| Jalen Johnson | ATL v PHI | 20.8 | 12-31 | 23 | +2.2 |
| Kyrie Irving | DAL v SAS | 18.9 | 10-30 | 16 | -2.9 |
| Nickeil Alexander-Walker | ATL v PHI | 18.7 | 10-29 | 21 | +2.3 |
| LeBron James | PHI v ATL | 18.0 | 10-28 | 28 | +10.0 |

**Biggest misses, and the main reason for each**

| Player | Predicted | Actual | Hybrid | Neural | Sim | Main reason |
| --- | --- | --- | --- | --- | --- | --- |
| Daniel Gafford | 7.3 | 32 | 7.1 | 7.6 | 7 | shot volume: 21 shots, expected 5 (+16.5 pts) |
| Dylan Harper | 15.7 | 31 | 15.8 | 15.6 | 16 | shot volume: 23 shots, expected 13 (+8.2 pts) |
| Cooper Flagg | 23.3 | 38 | 23.5 | 23.0 | 24 | minutes: played 41, expected 32 (+6.7 pts) |
| Victor Wembanyama | 27.8 | 40 | 27.7 | 27.8 | 28 | shooting: 1.50 pts per shot, usually 1.26 (+6.3 pts) |
| Anfernee Simons | 11.0 | 0 | 11.0 | 11.1 | 11 | shooting: 0.00 pts per shot, usually 1.15 (-4.6 pts) |
| LeBron James | 18.0 | 28 | 18.1 | 17.9 | 18 | shooting: 1.62 pts per shot, usually 1.19 (+7.3 pts) |

## Which model is doing better or worse?

MAE = average points missed (lower is better). Bias = average of prediction minus actual. Beaten = how often the player scored more than predicted. The ML models aim for the typical (median) game, so Beaten near 50% is the sign of a fair model; a slightly negative Bias is normal, because rare huge nights pull the average up. 'vs blend' compares each model with the fixed blend on the same games; the verdict only says better or worse when the gap is bigger than its uncertainty (+/-).

**Season to date (6,924 games)**

| Model | MAE | Bias | Beaten | vs blend | +/- | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Simple weighted average (no ML) | 4.760 | +0.70 | 41% | +0.375 | 0.045 | worse than the blend |
| Ridge regression | 4.467 | +0.07 | 45% | +0.082 | 0.018 | worse than the blend |
| Hybrid: linear + LightGBM | 4.388 | -0.44 | 49% | +0.003 | 0.006 | no real difference yet |
| Neural network ensemble | 4.391 | -0.54 | 49% | +0.006 | 0.008 | no real difference yet |
| Simulation median | 4.413 | -0.54 | 50% | +0.028 | 0.014 | worse than the blend |
| Blend, fixed 0.5 / 0.4 / 0.1 | 4.385 | -0.49 | 49% | +0.000 | 0.000 | the reference |

**Last 7 game days (945 games)**

| Model | MAE | Bias | Beaten | vs blend | +/- | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Simple weighted average (no ML) | 4.659 | +0.00 | 44% | +0.139 | 0.100 | worse than the blend |
| Ridge regression | 4.534 | -0.43 | 49% | +0.014 | 0.045 | no real difference yet |
| Hybrid: linear + LightGBM | 4.524 | -0.92 | 52% | +0.004 | 0.015 | no real difference yet |
| Neural network ensemble | 4.530 | -1.03 | 52% | +0.010 | 0.020 | no real difference yet |
| Simulation median | 4.520 | -1.00 | 53% | -0.001 | 0.035 | no real difference yet |
| Blend, fixed 0.5 / 0.4 / 0.1 | 4.520 | -0.97 | 53% | +0.000 | 0.000 | the reference |

**Live picks only (2,568 games predicted before tip-off):** official SwishAI number 4.443 MAE, fixed blend 4.440 MAE.

## Should the blend weights change?

Replaying 6,342 predictions day by day, the best adaptive option changed the error by -0.0015 points per game (uncertainty +/-0.0022). That is not a clear win, so the fixed weights stay. No change is made without evidence.

| policy | MAE | vs fixed | SE |
| --- | --- | --- | --- |
| Fixed weights 0.5/0.4/0.1 | 4.3632 | +0.0000 | 0.0000 |
| Adaptive weights | 4.3634 | +0.0001 | 0.0004 |
| Adaptive weights + one bias fix | 4.3618 | -0.0015 | 0.0022 |
| Adaptive weights + bias fix per tier | 4.3620 | -0.0012 | 0.0016 |
| Adaptive, NO shrinkage (for comparison) | 4.3634 | +0.0002 | 0.0043 |

Weights the adaptive method currently suggests: hybrid 0.55 / neural nets 0.40 / simulation 0.05, one offset -0.04, or per tier (bench / mid / star) -0.06 / +0.01 / +0.04. An option is only used if the table above shows it winning clearly.

## Why are we off? The error budget

Every miss is split into three parts that add up exactly: he played more or fewer **minutes** than expected, he took more or fewer **shots** per minute, or his shots **went in** more or less than usual.

| Part of the miss | Average size (points) |
| --- | --- |
| Minutes | 1.79 |
| Shot volume | 2.58 |
| Shooting (mostly luck) | 2.59 |

| If we knew... | MAE |
| --- | --- |
| only what we know now | 4.38 |
| + his exact minutes | 3.68 |
| + how many shots he took | 2.59 |

Reading: knowing exact minutes would cut the error from 4.38 to 3.68. Even knowing minutes AND shot count, 2.59 points of error remain: that is shooting luck, which no pre-game model can remove. So the realistic gains are in predicting minutes and role.

## Blind spots: groups where we lean the same way

A fair prediction is beaten half the time. 'Beaten' shows how often players in each group scored more than the models predicted (before any automatic correction). A group is flagged only when that is far from 50% beyond chance (z of 3 or more) AND the typical gap is at least 0.4 points. Lean = typical prediction minus actual (negative = too low). The last three columns show the typical miss from each part.

| Group | Games | MAE | Beaten | Lean | z | minutes | volume | shooting | Flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3+ days of rest | 1159 | 3.91 | 44% | +0.50 | -3.9 | +0.09 | -0.32 | +0.00 | YES |
| Returning after missing 3+ team games | 231 | 3.14 | 42% | +0.50 | -2.3 | +0.18 | -0.41 | +0.00 |  |
| No teammates out | 951 | 4.28 | 46% | +0.39 | -2.3 | -0.08 | -0.29 | +0.14 |  |
| Mid scorers (10-20 ppg) | 2218 | 5.05 | 48% | +0.28 | -1.8 | -0.37 | -0.14 | +0.37 |  |
| Opponent missing 15+ ppg | 3578 | 4.41 | 49% | +0.18 | -1.7 | -0.15 | -0.29 | +0.04 |  |
| Home games | 3456 | 4.40 | 49% | +0.20 | -1.5 | -0.16 | -0.18 | +0.00 |  |
| Second night of a back-to-back | 996 | 4.69 | 52% | -0.43 | +1.5 | -0.36 | -0.54 | +0.17 |  |
| Bench players (<10 ppg) | 3934 | 3.66 | 49% | +0.13 | -1.5 | -0.00 | -0.41 | +0.01 |  |
| Away games | 3468 | 4.37 | 49% | +0.12 | -1.4 | -0.13 | -0.47 | +0.27 |  |
| Veterans (33 or older) | 636 | 4.37 | 48% | +0.27 | -1.1 | -0.05 | -0.54 | +0.14 |  |

## Did we guess the lineups right? (live picks)

- Players we expected to play: 2,953. Did not play: 385 (13%).
- Players who played but we did not expect: 183.
- Wrong lineup guesses hurt twice: that player's own prediction, and his teammates' (their 'teammates out' input was wrong).

## Actions and reasoning

**Done automatically this run**

- No change this run. The blend policy from the last review stays in place (see 'Should the blend weights change?' above).

**Recommended (waiting for your go-ahead)**

- **Do not retrain yet.** *Why:* only 6,924 new games since the last training (threshold 20,000). On 2026-11-25 a retrain on about 4,500 new games was tested fairly and gave no gain (they are only ~3% of the training data), so it was rolled back.
- **3+ days of rest**: predictions run too HIGH. Players beat our number 44% of the time over 1159 games (50% is fair), typical gap 0.50 points, mostly through **volume**. Most off: hybrid model; least off: sim. Version 2 added 'player extra rest', which separates the team's days off from games he sat out. If the lean stays, the next idea is the reason for the absence from the injury report.
- **Biggest lever overall: minutes.** *Why:* perfect minutes knowledge would be worth 0.70 points of MAE, far more than any model swap (the models differ by about 0.01). Better injury, lineup and blowout information is where accuracy can still be won.

## Next predictions: 2026-12-05

46 players across 2 games. Top 25 shown; all are in `tracking/predictions.csv`.

Lineups assume: played his team's last game, and not listed as out on the injury report. Left out as injured: Jrue Holiday.

| Player | Game | Predicted | 80% range | Exp. minutes | Teammates out (ppg) |
| --- | --- | --- | --- | --- | --- |
| Deni Avdija | POR v MEM | 23.8 | 14-35 | 32 | 48 |
| Jayson Tatum | BOS @ DET | 23.1 | 13-34 | 32 | 3 |
| Ty Jerome | MEM @ POR | 19.9 | 10-30 | 28 | 4 |
| Ja Morant | POR v MEM | 17.7 | 10-29 | 28 | 48 |
| Paul George | BOS @ DET | 16.0 | 8-26 | 29 | 3 |
| Cedric Coward | MEM @ POR | 15.6 | 8-26 | 28 | 4 |
| Scoot Henderson | POR v MEM | 15.0 | 7-24 | 31 | 48 |
| Toumani Camara | POR v MEM | 13.8 | 7-23 | 33 | 48 |
| Daniss Jenkins | DET v BOS | 13.0 | 6-22 | 29 | 2 |
| Donovan Clingan | POR v MEM | 12.9 | 6-21 | 31 | 48 |
| Isaiah Joe | DET v BOS | 12.0 | 5-21 | 25 | 2 |
| Payton Pritchard | BOS @ DET | 11.5 | 5-20 | 26 | 3 |
| Duncan Robinson | DET v BOS | 11.4 | 5-21 | 26 | 2 |
| Derrick White | BOS @ DET | 11.4 | 5-20 | 28 | 3 |
| Cam Spencer | MEM @ POR | 11.1 | 5-20 | 25 | 4 |
| Paul Reed | DET v BOS | 10.0 | 4-17 | 24 | 2 |
| John Collins | DET v BOS | 10.0 | 4-17 | 24 | 2 |
| Jaylen Wells | MEM @ POR | 9.7 | 4-18 | 25 | 4 |
| Ausar Thompson | DET v BOS | 9.6 | 4-16 | 27 | 2 |
| Neemias Queta | BOS @ DET | 9.4 | 4-16 | 24 | 3 |
| Sidy Cissoko | POR v MEM | 8.5 | 3-16 | 29 | 48 |
| Kevin Huerter | DET v BOS | 8.5 | 3-15 | 25 | 2 |
| Taylor Hendricks | MEM @ POR | 8.0 | 2-16 | 22 | 4 |
| Isaiah Stewart | MEM @ POR | 7.8 | 2-15 | 17 | 4 |
| Zach Edey | MEM @ POR | 6.7 | 2-14 | 18 | 4 |
