# SwishAI daily report

Updated 2026-12-08 00:58. This file is rewritten automatically by `python -m src.daily`.

## Where things stand

- **7,211 predictions graded** over 47 game days this season (2,831 made live before tip-off, the rest filled in afterwards from pre-game data).
- **Blend error this season: 4.39 points per game** (simple weighted average: 4.75; last season's locked test: 4.42).
- **Blend in use: static**, weights hybrid 0.50 / neural nets 0.40 / simulation 0.10; offset +0.00; bench / mid / star offsets +0.00 / +0.00 / +0.00.
- **46 predictions waiting** for games on 2026-12-08.

## Last graded night: 2026-12-07

92 players graded. Blend missed by **5.05** points on average; 80% of scores landed inside the 80% range.

**Top expected scorers**

| Player | Game | Predicted | 80% range | Actual | Miss |
| --- | --- | --- | --- | --- | --- |
| Pascal Siakam | IND v MIA | 23.4 | 15-35 | 22 | -1.4 |
| Scottie Barnes | TOR v CHA | 22.7 | 14-35 | 54 | +31.3 |
| Julius Randle | BKN v CHI | 21.3 | 12-32 | 24 | +2.7 |
| Stephen Curry | GSW v NOP | 20.6 | 10-32 | 47 | +26.4 |
| Zion Williamson | NOP v GSW | 20.2 | 12-31 | 29 | +8.8 |
| Michael Porter Jr. | BKN v CHI | 20.2 | 11-31 | 21 | +0.8 |
| Yaxel Lendeborg | GSW v NOP | 19.2 | 11-29 | 8 | -11.2 |
| Bam Adebayo | MIA v IND | 18.9 | 11-29 | 20 | +1.1 |

**Biggest misses, and the main reason for each**

| Player | Predicted | Actual | Hybrid | Neural | Sim | Main reason |
| --- | --- | --- | --- | --- | --- | --- |
| Scottie Barnes | 22.7 | 54 | 22.2 | 23.1 | 24 | shot volume: 42 shots, expected 20 (+20.2 pts) |
| Stephen Curry | 20.6 | 47 | 20.5 | 20.8 | 20 | shooting: 1.82 pts per shot, usually 1.27 (+14.1 pts) |
| Tyrese Haliburton | 16.9 | 33 | 17.6 | 16.0 | 17 | shooting: 1.92 pts per shot, usually 1.26 (+11.4 pts) |
| Danny Wolf | 7.8 | 22 | 7.9 | 7.5 | 8 | shooting: 1.83 pts per shot, usually 1.11 (+8.6 pts) |
| Andrew Nembhard | 16.5 | 5 | 16.5 | 16.6 | 16 | shot volume: 4 shots, expected 14 (-9.2 pts) |
| Yaxel Lendeborg | 19.2 | 8 | 19.3 | 19.0 | 19 | shooting: 0.54 pts per shot, usually 1.15 (-8.9 pts) |

## Which model is doing better or worse?

MAE = average points missed (lower is better). Bias = average of prediction minus actual. Beaten = how often the player scored more than predicted. The ML models aim for the typical (median) game, so Beaten near 50% is the sign of a fair model; a slightly negative Bias is normal, because rare huge nights pull the average up. 'vs blend' compares each model with the fixed blend on the same games; the verdict only says better or worse when the gap is bigger than its uncertainty (+/-).

**Season to date (7,211 games)**

| Model | MAE | Bias | Beaten | vs blend | +/- | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Simple weighted average (no ML) | 4.753 | +0.70 | 41% | +0.367 | 0.044 | worse than the blend |
| Ridge regression | 4.467 | +0.06 | 45% | +0.081 | 0.018 | worse than the blend |
| Hybrid: linear + LightGBM | 4.389 | -0.45 | 49% | +0.003 | 0.006 | no real difference yet |
| Neural network ensemble | 4.392 | -0.55 | 49% | +0.006 | 0.008 | no real difference yet |
| Simulation median | 4.413 | -0.55 | 50% | +0.027 | 0.014 | worse than the blend |
| Blend, fixed 0.5 / 0.4 / 0.1 | 4.386 | -0.50 | 49% | +0.000 | 0.000 | the reference |

**Last 7 game days (775 games)**

| Model | MAE | Bias | Beaten | vs blend | +/- | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Simple weighted average (no ML) | 4.700 | +0.30 | 42% | +0.181 | 0.112 | worse than the blend |
| Ridge regression | 4.552 | -0.27 | 47% | +0.033 | 0.049 | no real difference yet |
| Hybrid: linear + LightGBM | 4.523 | -0.75 | 49% | +0.004 | 0.017 | no real difference yet |
| Neural network ensemble | 4.526 | -0.86 | 51% | +0.007 | 0.022 | no real difference yet |
| Simulation median | 4.524 | -0.85 | 52% | +0.005 | 0.038 | no real difference yet |
| Blend, fixed 0.5 / 0.4 / 0.1 | 4.519 | -0.80 | 50% | +0.000 | 0.000 | the reference |

**Live picks only (2,831 games predicted before tip-off):** official SwishAI number 4.439 MAE, fixed blend 4.436 MAE.

## How good are the probabilities?

A point guess is only half the forecast. The simulation also gives a whole distribution: ranges, and chances like P(over 18.5). These are honest only if, for example, 25% of players score below the 25th-percentile number. (Scores are whole numbers, so a tie with the number counts as half.)

**Calibration of the percentiles** (4,380 games):

| Percentile | Should be below | Really below |
| --- | --- | --- |
| 5% | 5% | 9.4% |
| 10% | 10% | 14.0% |
| 25% | 25% | 27.7% |
| 50% | 50% | 50.9% |
| 75% | 75% | 74.3% |
| 90% | 90% | 89.3% |
| 95% | 95% | 93.9% |

The 80% range (10th to 90th percentile, ends included) held 83.3% of real scores.

## SwishAI vs the sportsbook line

The toughest public benchmark: a sportsbook's points line for each player (DraftKings, via ESPN). It is set by people with money at stake and moves with late news, so it already knows about injuries and lineups. Here the line is treated as a point prediction, exactly like SwishAI's number. This is a measuring stick only; SwishAI does not give betting advice.

| Predictor | Games | MAE | Bias |
| --- | --- | --- | --- |
| SwishAI blend | 4792 | 4.995 | -0.61 |
| Sportsbook closing line | 4792 | 4.876 | -0.18 |

SwishAI minus line: +0.119 points of MAE (+/- 0.023); SwishAI was closer in 48% of games. The line is the closing line, set minutes before tip-off, while SwishAI's live picks are made earlier, so this comparison favors the line.
Live picks only (1,971 games): SwishAI 4.973 vs line 4.853.

**Are SwishAI's chances of beating the line honest?** (2,821 games with a line)

| SwishAI's P(over the line) | Games | Said | Happened |
| --- | --- | --- | --- |
| (-0.001, 0.3] | 200 | 25% | 44% |
| (0.3, 0.4] | 472 | 36% | 46% |
| (0.4, 0.5] | 983 | 45% | 50% |
| (0.5, 0.6] | 811 | 55% | 45% |
| (0.6, 0.7] | 284 | 64% | 50% |
| (0.7, 1.0] | 71 | 76% | 58% |

Brier score 0.2594 (lower is better; always saying 48% would score 0.2496). Honest chances have 'Said' close to 'Happened' in every row.

## Rebounds, assists, threes and PRA

Separate models (src/models/stats.py), same pre-game inputs plus each stat's own history. On the locked 2025-26 season they beat a weighted recent average by 4.6% to 6.1%. Games graded before 2026-12-08 were filled in afterwards from pre-game inputs.

| Stat | Games | SwishAI MAE | 80% range held | SwishAI vs sportsbook line (MAE) |
| --- | --- | --- | --- | --- |
| Rebounds | 7211 | 1.80 | 80% | 2.02 vs 2.02 (4,460 games) |
| Assists | 7211 | 1.29 | 80% | 1.64 vs 1.64 (3,533 games) |
| Threes made | 7211 | 0.85 | 92% | 1.12 vs 1.16 (3,859 games) |
| Points + rebounds + assists | 7211 | 5.68 | 80% | 6.45 vs 6.32 (3,769 games) |

Threes made are mostly 0, 1 or 2, so their range is rounded outward and holds more than 80%.

## Should the blend weights change?

Replaying 6,629 predictions day by day, the best adaptive option changed the error by -0.0014 points per game (uncertainty +/-0.0021). That is not a clear win, so the fixed weights stay. No change is made without evidence.

| policy | MAE | vs fixed | SE |
| --- | --- | --- | --- |
| Fixed weights 0.5/0.4/0.1 | 4.3654 | +0.0000 | 0.0000 |
| Adaptive weights | 4.3656 | +0.0002 | 0.0004 |
| Adaptive weights + one bias fix | 4.3640 | -0.0014 | 0.0021 |
| Adaptive weights + bias fix per tier | 4.3641 | -0.0013 | 0.0015 |
| Adaptive, NO shrinkage (for comparison) | 4.3655 | +0.0001 | 0.0041 |

Weights the adaptive method currently suggests: hybrid 0.55 / neural nets 0.40 / simulation 0.05, one offset -0.04, or per tier (bench / mid / star) -0.08 / +0.01 / +0.04. An option is only used if the table above shows it winning clearly.

## Why are we off? The error budget

Every miss is split into three parts that add up exactly: he played more or fewer **minutes** than expected, he took more or fewer **shots** per minute, or his shots **went in** more or less than usual.

| Part of the miss | Average size (points) |
| --- | --- |
| Minutes | 1.79 |
| Shot volume | 2.58 |
| Shooting (mostly luck) | 2.59 |

| If we knew... | MAE |
| --- | --- |
| only what we know now | 4.39 |
| + his exact minutes | 3.68 |
| + how many shots he took | 2.59 |

Reading: knowing exact minutes would cut the error from 4.39 to 3.68. Even knowing minutes AND shot count, 2.59 points of error remain: that is shooting luck, which no pre-game model can remove. So the realistic gains are in predicting minutes and role.

## Blind spots: groups where we lean the same way

A fair prediction is beaten half the time. 'Beaten' shows how often players in each group scored more than the models predicted (before any automatic correction). A group is flagged only when that is far from 50% beyond chance (z of 3 or more) AND the typical gap is at least 0.4 points. Lean = typical prediction minus actual (negative = too low). The last three columns show the typical miss from each part.

| Group | Games | MAE | Beaten | Lean | z | minutes | volume | shooting | Flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3+ days of rest | 1379 | 4.01 | 45% | +0.46 | -3.9 | +0.10 | -0.34 | +0.01 | YES |
| No teammates out | 974 | 4.27 | 47% | +0.37 | -2.1 | -0.08 | -0.30 | +0.11 |  |
| Returning after missing 3+ team games | 248 | 3.27 | 44% | +0.36 | -1.9 | +0.18 | -0.43 | +0.00 |  |
| Opponent missing 15+ ppg | 3680 | 4.41 | 49% | +0.18 | -1.7 | -0.15 | -0.28 | +0.04 |  |
| Bench players (<10 ppg) | 4096 | 3.66 | 49% | +0.15 | -1.7 | +0.01 | -0.42 | +0.02 |  |
| Home games | 3596 | 4.42 | 49% | +0.22 | -1.7 | -0.16 | -0.19 | +0.01 |  |
| Mid scorers (10-20 ppg) | 2318 | 5.06 | 48% | +0.26 | -1.7 | -0.38 | -0.10 | +0.36 |  |
| Second night of a back-to-back | 996 | 4.69 | 52% | -0.43 | +1.5 | -0.36 | -0.54 | +0.17 |  |
| Away games | 3615 | 4.36 | 49% | +0.11 | -1.4 | -0.13 | -0.47 | +0.26 |  |
| Veterans (33 or older) | 657 | 4.40 | 47% | +0.28 | -1.3 | -0.05 | -0.54 | +0.18 |  |

## Did we guess the lineups right? (live picks)

- Players we expected to play: 3,244. Did not play: 413 (13%).
- Players who played but we did not expect: 207.
- Wrong lineup guesses hurt twice: that player's own prediction, and his teammates' (their 'teammates out' input was wrong).

## Game-day refresh: does a later pick help?

Picks are remade every 3 hours, and every hour in the last 5 hours before the first tip-off (injury news and lineups come out on game day). Different rows are different games, so compare with care; the second table compares the SAME player-games.

| Pick made before tip-off | Picks | Did not play | MAE |
| --- | --- | --- | --- |
| under 1 hour | 667 | 11.5% | 4.296 |
| 1-3 hours | 808 | 12.1% | 4.446 |
| 3-6 hours | 219 | 13.2% | 4.610 |
| 6-12 hours | 327 | 14.7% | 4.678 |
| 12+ hours | 1223 | 13.2% | 4.412 |


## Actions and reasoning

**Done automatically this run**

- No change this run. The blend policy from the last review stays in place (see 'Should the blend weights change?' above).

**Recommended (waiting for your go-ahead)**

- **Do not retrain yet.** *Why:* only 7,211 new games since the last training (threshold 20,000). On 2026-11-25 a retrain on about 4,500 new games was tested fairly and gave no gain (they are only ~3% of the training data), so it was rolled back.
- **3+ days of rest**: predictions run too HIGH. Players beat our number 45% of the time over 1379 games (50% is fair), typical gap 0.46 points, mostly through **volume**. Most off: hybrid model; least off: sim. Version 2 added 'player extra rest', which separates the team's days off from games he sat out. If the lean stays, the next idea is the reason for the absence from the injury report.
- **Biggest lever overall: minutes.** *Why:* perfect minutes knowledge would be worth 0.70 points of MAE, far more than any model swap (the models differ by about 0.01). Better injury, lineup and blowout information is where accuracy can still be won.

## Next predictions: 2026-12-08

46 players across 2 games. Top 25 shown; all are in `tracking/predictions.csv`.

Lineups assume: played his team's last game, and not listed as out on the injury report. Left out as injured: Luguentz Dort.

| Player | Game | Predicted | 80% range | Exp. minutes | Teammates out (ppg) |
| --- | --- | --- | --- | --- | --- |
| Victor Wembanyama | SAS @ MEM | 27.2 | 16-40 | 29 | 4 |
| Jayson Tatum | BOS @ ATL | 24.9 | 14-35 | 34 | 3 |
| Jalen Johnson | ATL v BOS | 19.4 | 11-30 | 34 | 16 |
| Ty Jerome | MEM v SAS | 19.1 | 10-30 | 27 | 0 |
| Nickeil Alexander-Walker | ATL v BOS | 17.9 | 9-29 | 32 | 16 |
| Paul George | BOS @ ATL | 17.1 | 8-27 | 30 | 3 |
| Dylan Harper | SAS @ MEM | 16.4 | 8-26 | 29 | 4 |
| Stephon Castle | SAS @ MEM | 15.7 | 8-26 | 29 | 4 |
| Cedric Coward | MEM v SAS | 14.3 | 7-24 | 27 | 0 |
| Payton Pritchard | BOS @ ATL | 13.1 | 6-22 | 28 | 3 |
| Onyeka Okongwu | ATL v BOS | 12.3 | 5-19 | 30 | 16 |
| Derrick White | BOS @ ATL | 11.9 | 5-20 | 28 | 3 |
| Cam Spencer | MEM v SAS | 11.7 | 5-21 | 26 | 0 |
| Aaron Wiggins | ATL v BOS | 11.6 | 5-20 | 25 | 16 |
| De'Aaron Fox | SAS @ MEM | 11.4 | 5-20 | 27 | 4 |
| Devin Vassell | SAS @ MEM | 10.2 | 4-18 | 28 | 4 |
| Dyson Daniels | ATL v BOS | 10.0 | 4-16 | 33 | 16 |
| Jaylen Wells | MEM v SAS | 9.8 | 3-18 | 24 | 0 |
| Neemias Queta | BOS @ ATL | 9.8 | 4-16 | 23 | 3 |
| Isaiah Stewart | MEM v SAS | 8.4 | 2-16 | 18 | 0 |
| Julian Champagnie | SAS @ MEM | 8.0 | 2-15 | 25 | 4 |
| Zach Edey | MEM v SAS | 7.5 | 2-14 | 19 | 0 |
| Corey Kispert | ATL v BOS | 7.4 | 2-15 | 17 | 16 |
| Keldon Johnson | SAS @ MEM | 7.4 | 2-13 | 20 | 4 |
| Taylor Hendricks | MEM v SAS | 7.2 | 2-14 | 20 | 0 |
