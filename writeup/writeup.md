# What the Combine Misses About Pass Rushers

Combine tracking vs NFL tracking, defensive linemen only.

## Summary

- First half second of a Combine pass rush rep looks basically the same as an NFL pass rush. After that the drill turns into a sprint, games turn into blockers.
- Two reps of the pass rush drill is not enough to measure burst. Rep 1 and rep 2 barely agree (reliability 0.39 to 0.67 depending on the measure). Same measures in games, 0.98.
- Once you take out size, alignment, and position, pass rush drill burst has no link to burst in games. Four bag, run the hoop, wave, and body control show a small one.
- We made a game metric, **2SOE** (Two Second Speed Over Expected). How fast a rusher moves in the first two seconds compared to what the situation would predict. Usable after about five games, and it helps predict second half pressure even after first half pressure and NGS get-off.

## Background

Every pass rush evaluation starts with burst. The Combine tracks every drill at 10 Hz now, so we wanted to know if that tracking says anything about how a guy moves in real games, and whether that movement turns into pressure. We stuck to defensive linemen since the organizers suggested going deep on one position group.

Data:

- 118 DL from the 2023, 2024, and 2025 Combines, 755 tracked reps over six DL drills
- 31,064 NFL pass rush snaps from those same players, 895 games. Pass rush snap here means a pass play where the player has an NGS get-off time. The 280 unblocked pressures are dropped
- pressure = the play has an NGS time to pressure
- most of the comparisons use the 79 rushers with 100+ snaps (42 EDGE, 37 interior)

Burst is measured the same way in drills and games. Clock starts when the player first hits 1 yd/s, interpolated between frames so it isn't stuck on 0.1 s steps. From there we take five numbers. Time from 1 to 2.5 yd/s, speed 0.5 s in, top acceleration in the first second, average speed over the first second, average speed over the first two seconds. Quick check on the game side, our snap to 1 yd/s time vs NGS get-off is Spearman 0.65 per snap and 0.72 per player, so it's measuring the right thing.

Size and role matter a lot here. Role and weight alone explain 63% of the differences between players in NGS get-off. So every comparison below takes out weight, alignment (EDGE or interior), and listed position. Listed position is in there because guys listed as OLB mostly rush standing up, and they hit 3.7 yd/s² in the first second vs 2.7 for DEs.

## Finding 1, drill and game match for about half a second

![Speed curves](../outputs/figures/fig1_speed_curves.png)

*Figure 1. Median speed after first reaching 1 yd/s. Bands are the middle 50%.*

Pass rush drill and real NFL rushes are almost the same curve early on, and then they split. Nobody blocks you in the drill, so players keep accelerating, over 6 yd/s by 2.5 s. In games EDGE rushers top out around 4 yd/s at one second, interior guys under 3, because that's when the blockers get there.

Run the hoop lands in between. You have to bend and hold speed through a turn, which is a lot closer to what a rush looks like after contact.

## Finding 2, two reps can't measure burst

![Reliability](../outputs/figures/fig2_reliability.png)

*Figure 2. Reliability of each burst measure. Drill is 2 reps, Spearman Brown adjusted. Games is odd vs even snaps.*

Most prospects run the pass rush drill twice. Time from 1 to 2.5 yd/s has a reliability of 0.39 across those two reps. Over a season of game snaps it's 0.98. Average speed over two seconds holds up better in the drill (0.67) but still nowhere near games. So the trait teams care about most is measured with too few reps to really pin down any single player.

## Finding 3, the pass rush drill doesn't carry over

![Drill carryover](../outputs/figures/fig3_drill_carryover.png)

*Figure 3. Partial Spearman correlation between each drill measure and the same measure in games, after taking out weight, alignment, and listed OLB. * p < 0.05.*

Raw, pass rush drill burst does line up with game burst a bit (Spearman 0.17 to 0.32). That's all size though. Big interior guys are slower in both places. Take out weight, alignment, and position and every pass rush drill measure is within 0.07 of zero.

And it's not just noise covering up a real link. With the reliabilities above, a perfect link would still show up somewhere around 0.62 to 0.81. We see about zero.

Four bag, run the hoop, wave, and body control are different, positive on 19 of their 20 cells (roughly +0.08 to +0.26). Only 2 of the 30 cells get under p < 0.05, so don't lean on any one number. Across whole drills though, the ones that make a lineman change direction carry over better than the one where he runs in a straight line. Run and club is mixed.

## Finding 4, 2SOE

If the Combine can't measure burst well, games can. 2SOE is how we measure it fairly.

1. per snap, average speed over the first two seconds after reaching 1 yd/s
2. expected speed from a LightGBM model on the situation. Alignment, listed position, down, distance, field position, score, clock, quarter, formation, receiver alignment, coverage, season. Folds grouped by player so nobody helps set their own expectation. Error goes from 0.64 to 0.59 yd/s vs just using the alignment average
3. speed minus expected, averaged per player, shrunk toward zero for small samples (20 snaps keeps about half the raw score)

![2SOE vs pressure](../outputs/figures/fig4_2soe_vs_pressure.png)

*Figure 4. 2SOE vs pressure rate on blocked rushes, rushers with 100+ snaps.*

Rushers who beat their expected speed get more pressure. Clear for EDGE (Spearman 0.33, p = 0.03), about the same size for interior but borderline (0.30, p = 0.07).

Obvious worry, maybe they're fast *because* they're already winning. So we stress tested the raw speed vs pressure link, with weight, alignment, position, and NGS get-off all taken out:

- dropping unblocked plays, no change (0.34)
- speed only from plays with no pressure, still 0.26 (p = 0.02)
- first second only, before most contact, 0.23 (p = 0.04)
- speed and pressure from completely separate plays, 0.24 one way and 0.08 the other

So it's real but modest, probably somewhere around 0.15 to 0.25. And it's on top of get-off, not a repeat of it.

### week to week

![Stability](../outputs/figures/fig5_stability.png)

*Figure 5. Agreement between two separate samples of each rusher's snaps (about 14 pass rush snaps per game).*

Settles quickly. Two separate samples of a rusher's snaps agree at 0.58 after three games, 0.69 after five, 0.85 after twelve. About a month into the season the number means something.

![Early season](../outputs/figures/fig6_early_season.png)

*Figure 6. Out of sample R² for second half pressure rate, 92 rusher seasons, folds grouped by player.*

Split each season in half. First half pressure alone explains 6% of second half pressure. Add first half 2SOE and it's 14%, a little more than adding NGS get-off (11%). Both together, 16%. Small numbers because pressure is noisy, but 2SOE has information the pressure counts don't.

**Table 1. 2025 2SOE leaders (100+ blocked pass rush snaps)**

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

Will Anderson at the top passes the eye test. More interesting are Jordan Burch, Jack Sawyer, and Warren Brinson. Day two and day three picks, moving faster than their situations predict, pressure rates still pretty average. Those are the ones we'd keep an eye on to see if the pressure shows up.

## What to do with this

Scouts. Don't read much into pass rush drill burst by itself, with two reps it's mostly size and noise. Bend and change of direction drills (four bag, run the hoop, wave) deserve a bit more weight for movement, the carryover is small but it's consistent.

Coaching and pro personnel. Track 2SOE weekly. After about five games it separates rushers who are winning the first two seconds from the ones who aren't, before pressure totals catch up. Use it with NGS get-off, they measure different things and predict best together.

The league. More reps. Four pass rush drill reps instead of two would take reliability from about 0.39 to 0.56 for burst and 0.67 to 0.80 for two second speed (Spearman Brown). Also maybe a drill with contact or a reaction cue after the first step, since that's the part of the rush that decides games.

## Limits

- small samples. 79 rushers with enough snaps, 92 rusher seasons for the time split. Single correlations around 0.2 to 0.3 have wide intervals, so we went with patterns that repeat across measures and tests
- no per play stance in the data, listed position stands in for it. Guys who switch between standing up and hand in the dirt get misjudged a little
- only players in the Combine tracking set are tracked in games, so no blocker. 2SOE can't tell yet if a rusher beat a good block or just got a weak one
- lots of tests. Every drill and measure is reported, nulls included

Code is all in the attached Kaggle notebook. Data loading, burst measures, the 2SOE model, stress tests, every figure.
