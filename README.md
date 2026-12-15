# What the Combine Misses About Pass Rushers

Wanted to see if how D linemen move at the Combine says anything about how they move, and win, in real NFL games. Mostly looked at burst, the first 2 seconds of a pass rush.

The whole thing runs start to finish in 1 notebook on Kaggle. Check it [here](https://www.kaggle.com/code/sheenocon/what-the-combine-misses-about-pass-rushers).

## What I found

![Speed curves](figures/fig1_speed_curves.png)

The pass rush drill looks like a real rush for maybe 0.5 seconds, then it's just a sprint with nobody blocking. 2 reps is way too few to measure burst anyway, rep 1 and rep 2 barely agree (0.39 to 0.67 reliability) while a season of game snaps sits at 0.98.

Take out size, alignment, and listed position and pass rush drill burst has basically no link to game burst. Not a noise thing either, the noise ceiling was 0.62 to 0.81. Four bag, run the hoop, wave, and body control do a little better.

## 2SOE

So I made a game metric instead, 2SOE (Two Second Speed Over Expected). Speed over the first 2 seconds of a rush minus what a LightGBM model expects given the situation. Down, distance, score, clock, formation, coverage, alignment, listed position, that kind of stuff, 13 features.

Trained out of fold with GroupKFold by player so nobody sets their own expectation. Error goes from 0.640 to 0.594 yd/s vs just averaging by alignment. Each player's average then gets shrunk toward 0 for small samples, k came out to 20.5 snaps.

It tracks with pressure, Spearman 0.33 for EDGE and 0.30 for interior. Settles after about 5 games.

## Trying to break it

Maybe guys are fast because they're already winning, so

- dropped unblocked plays, 0.34
- only used speed from plays with no pressure, 0.26
- only the first second, 0.23
- speed and pressure from totally separate plays, 0.24 in 1 direction and 0.08 in the other

Real but modest, probably 0.15 to 0.25.

Also split seasons in half. First half pressure alone explains 6.3% of second half pressure, adding NGS get-off gets 10.9%, adding 2SOE gets 13.9%, both 15.7%.

## Charts

| | |
|---|---|
| ![Reliability](figures/fig2_reliability.png) | ![Drill carryover](figures/fig3_drill_carryover.png) |
| ![2SOE vs pressure](figures/fig4_2soe_vs_pressure.png) | ![Stability](figures/fig5_stability.png) |
| ![Early season](figures/fig6_early_season.png) | |

## How burst is measured

Same way in drills and games. Clock starts when the player first hits 1 yd/s, interpolated between the 10 Hz frames, then 5 features off that. My version of get-off lines up with the NGS one at 0.65 per snap and 0.72 per player.

Every comparison is partial Spearman with weight, alignment, and listed position taken out, because size and role explain like 63% of get-off by themselves and standing OLBs accelerate way harder (3.7 vs 2.7 yd/s² for DEs). Reliability is rep 1 vs rep 2 in drills and odd vs even snaps in games, Spearman-Brown corrected.

## Stuff that didn't work

Throwing raw Combine tracking features into a role and weight model made it worse, R² dropped from 0.63 to 0.51 for get-off and 0.36 to 0.22 for pressure. That's what pushed me toward looking at reliability instead.

First 2SOE leaderboard was almost all OLBs too, fixed by adding listed position to the model.

## 2025 leaders

100+ blocked pass rush snaps

| rank | player | team | pos | class | pick | snaps | 2SOE | pressure % |
|---|---|---|---|---|---|---|---|---|
| 1 | Will Anderson | HOU | DE | 2023 | 3 | 426 | 0.26 | 18.8 |
| 2 | Jordan Burch | ARI | OLB | 2025 | 78 | 230 | 0.24 | 9.1 |
| 3 | Jack Sawyer | PIT | OLB | 2025 | 123 | 169 | 0.16 | 7.1 |
| 4 | Tyleik Williams | DET | DT | 2025 | 28 | 185 | 0.16 | 7.6 |
| 5 | Warren Brinson | GB | DT | 2025 | 198 | 193 | 0.13 | 7.3 |
| 6 | Tonka Hemingway | LV | DT | 2025 | 135 | 131 | 0.13 | 6.1 |
| 7 | Byron Murphy | SEA | DT | 2024 | 16 | 468 | 0.12 | 10.5 |
| 8 | Maason Smith | JAX | DT | 2024 | 48 | 155 | 0.12 | 2.6 |
| 9 | Isaiah McGuire | CLE | DE | 2023 | 126 | 214 | 0.11 | 10.7 |
| 10 | Braden Fiske | LAR | DE | 2024 | 39 | 382 | 0.11 | 11.8 |

All 58 are in `figures/table1_leaderboard_2025.csv`.

## Limits

- small samples, 79 rushers and 92 rusher seasons
- no per play stance so listed position stands in for it
- blockers aren't tracked so 2SOE can't account for them yet
- lots of tests, kept the nulls in

## Data and running it

Combine and game tracking at 10 Hz, 2023 to 2025, about 2.3 GB. 118 DL, 755 drill reps, 2.4M frames around the snap, 31,420 pass rush snaps from 895 games. It's the NFL Big Data Bowl 2027 dataset on Kaggle so I can't put it here, grab it with

```
kaggle competitions download -c nfl-big-data-bowl-2027 -p data/nfl-big-data-bowl-2027
```

then unzip, `pip install -r requirements.txt`, and run the notebooks in order.

`src/bowl.py` has the shared code. Notebooks 01 to 07 go EDA, drill features, game burst, stress tests, 2SOE, then figures. `kaggle/` is the standalone version and `writeup/writeup.md` is a longer writeup.

Runs on CPU in under 8 GB of RAM since polars lazy scans only pull the players and time windows it needs. Seeds are fixed so reruns match.

## Stack

Python, polars, NumPy, SciPy, scikit-learn, LightGBM, matplotlib, Jupyter
