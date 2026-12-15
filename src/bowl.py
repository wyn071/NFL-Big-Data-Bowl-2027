from pathlib import Path

import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, rankdata

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "nfl-big-data-bowl-2027"
OUT = ROOT / "outputs"
NA = ["NA", ""]

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ROLE_COLORS = {"EDGE": BLUE, "INTERIOR": ORANGE}
DL_DRILLS = [
    "PASS_RUSH_DRILL",
    "RUN_THE_HOOP_DRILL",
    "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION",
    "FOUR_BAG_AGILITY_DRILL",
    "RUN_AND_CLUB_DRILL",
    "BODY_CONTROL_DRILL",
]


def style():
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(30)
    pl.Config.set_tbl_width_chars(200)
    pl.Config.set_fmt_str_lengths(45)
    plt.rcParams.update({
        "figure.dpi": 110, "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "lines.linewidth": 2, "legend.frameon": False, "font.size": 10,
    })


def small(name):
    return pl.read_csv(DATA / f"{name}.csv", null_values=NA, infer_schema_length=10000)


def dl_players():
    return (
        small("combine_results").filter(pl.col("combine_position") == "DL")
        .join(small("players"), on=["nfl_id", "draft_year"])
        .join(small("player_career_successes"), on="nfl_id")
    )


def dl_rush_snaps(ids):
    pp = (
        pl.scan_csv(DATA / "player_play.csv", null_values=NA, infer_schema_length=50000)
        .filter(pl.col("nfl_id").is_in(ids))
        .collect()
    )
    role = (
        pp.filter(pl.col("lined_up_position").is_in(["EDGE", "INTERIOR_LINE"]))
        .group_by("nfl_id").agg(pl.col("lined_up_position").mode().first().alias("role"))
        .with_columns(pl.col("role").replace({"INTERIOR_LINE": "INTERIOR"}))
    )
    rush = pp.filter(pl.col("pass_result").is_not_null() & pl.col("player_get_off").is_not_null()).with_columns(
        pl.col("time_to_pressure").is_not_null().alias("pressure"),
        (pl.col("sack").fill_null(0) > 0).alias("got_sack"),
    )
    return rush, role


def dl_nfl(ids):
    rush, role = dl_rush_snaps(ids)
    return (
        rush.group_by("nfl_id").agg(
            pl.len().alias("rush_snaps"),
            pl.col("player_get_off").median().alias("getoff_med"),
            pl.col("pressure").mean().alias("pressure_rate"),
            pl.col("got_sack").mean().alias("sack_rate"),
        )
        .join(role, on="nfl_id", how="left")
    )


def drill_frames(drills, ids):
    keys = ["nfl_id", "event_id", "drill_name", "attempt"]
    return (
        pl.scan_csv(DATA / "combine_tracking.csv", null_values=NA)
        .filter(pl.col("drill_name").is_in(drills), pl.col("entity_type") == "PLAYER", pl.col("nfl_id").is_in(ids))
        .collect()
        .with_columns(pl.col("time").str.to_datetime())
        .sort([*keys, "time"])
        .with_columns(((pl.col("time") - pl.col("time").first()).dt.total_milliseconds() / 1000).over(keys).alias("t"))
    )


def snap_windows(ids, before=0.5, after=2.0):
    keys = ["game_id", "play_id", "nfl_id"]
    parts = []
    for yr in (2023, 2024, 2025):
        gt = (
            pl.scan_csv(DATA / f"game_tracking_{yr}.csv", null_values=NA)
            .filter(pl.col("nfl_id").is_in(ids))
            .with_columns(pl.col("time").str.to_datetime())
        )
        snap = gt.filter(pl.col("event") == "ball_snap").group_by(keys).agg(pl.col("time").min().alias("snap_time"))
        parts.append(
            gt.join(snap, on=keys)
            .with_columns(((pl.col("time") - pl.col("snap_time")).dt.total_milliseconds() / 1000).alias("ts"))
            .filter(pl.col("ts").is_between(-before, after))
            .select(*keys, "ts", "x", "y", "s", "a", "event")
            .sort([*keys, "ts"])
            .collect(engine="streaming")
        )
    return pl.concat(parts)


def cross_time(t, s, thr):
    above = np.nonzero(s >= thr)[0]
    if len(above) == 0 or above[0] == 0:
        return np.nan
    i = above[0]
    return t[i - 1] + (thr - s[i - 1]) / (s[i] - s[i - 1]) * (t[i] - t[i - 1])


SHORT = {
    "PASS_RUSH_DRILL": "rush",
    "RUN_THE_HOOP_DRILL": "hoop",
    "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION": "wave",
    "FOUR_BAG_AGILITY_DRILL": "bag4",
    "RUN_AND_CLUB_DRILL": "club",
    "BODY_CONTROL_DRILL": "body",
}


def window_mean(t, s, a, b):
    m = (t >= a) & (t <= b)
    return s[m].mean() if m.sum() >= 3 and t.max() >= b - 0.05 else np.nan


def burst_features(t, s, a, start=None):
    if start is not None:
        keep = t >= start
        t, s, a = t[keep], s[keep], a[keep]
    on = cross_time(t, s, 1.0)
    if np.isnan(on):
        return None
    tt = t - on
    first = (tt >= 0) & (tt <= 1) & (a <= 15)
    return {
        "onset": on,
        "burst": cross_time(tt, s, 2.5),
        "v05": np.interp(0.5, tt, s) if tt.max() >= 0.5 else np.nan,
        "a1": a[first].max() if first.any() else np.nan,
        "v1": window_mean(tt, s, 0, 1),
        "v2": window_mean(tt, s, 0, 2),
    }


def drill_reps(ids, drills=DL_DRILLS):
    keys = ["nfl_id", "event_id", "drill_name", "attempt"]
    rows = []
    for k, g in drill_frames(drills, ids).group_by(keys):
        f = burst_features(g["t"].to_numpy(), g["s"].to_numpy(), g["a"].to_numpy())
        if f is not None:
            rows.append({"nfl_id": k[0], "drill": SHORT[k[2]], "event_id": k[1], "attempt": k[3], **f})
    return pl.DataFrame(rows).fill_nan(None).sort(["nfl_id", "drill", "event_id", "attempt"])


def game_plays(ids):
    keys = ["game_id", "play_id", "nfl_id"]
    rush, role = dl_rush_snaps(ids)
    win = snap_windows(ids, before=0.5, after=3.0).join(rush.select(*keys), on=keys)
    rows = []
    for k, g in win.group_by(keys):
        f = burst_features(g["ts"].to_numpy(), g["s"].to_numpy(), g["a"].to_numpy(), start=0.0)
        if f is not None:
            rows.append(dict(zip(keys, k)) | {"react": f.pop("onset")} | f)
    info = rush.select(*keys, "player_get_off", "pressure", "time_to_pressure", "unblocked_pressure", "got_sack")
    return (
        pl.DataFrame(rows)
        .fill_nan(None)
        .join(info, on=keys)
        .join(role, on="nfl_id", how="left")
        .join(small("games").select("game_id", "season"), on="game_id")
        .sort(keys)
    )


def partial_spearman(x, y, z):
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = np.column_stack([np.ones(len(x)), *[rankdata(np.asarray(c, float)) for c in z]])
    rx, ry = rankdata(x), rankdata(y)
    ex = rx - z @ np.linalg.lstsq(z, rx, rcond=None)[0]
    ey = ry - z @ np.linalg.lstsq(z, ry, rcond=None)[0]
    return pearsonr(ex, ey)


CTX_NUM = ["down", "yards_to_go", "quarter", "clock_s", "to_endzone", "def_lead", "season"]
CTX_CAT = ["lined_up_position", "nfl_position", "offense_formation", "receiver_alignment", "team_coverage_man_zone", "team_coverage_type"]


def play_context(ids):
    keys = ["game_id", "play_id", "nfl_id"]
    return (
        pl.scan_csv(DATA / "player_play.csv", null_values=NA, infer_schema_length=50000)
        .filter(pl.col("nfl_id").is_in(ids))
        .select(*keys, "team_abbr", "possession_team", "down", "yards_to_go", "quarter", "game_clock", "yardline_side",
                "yardline_number", "pre_snap_home_score", "pre_snap_visitor_score", "offense_formation",
                "receiver_alignment", "team_coverage_man_zone", "team_coverage_type", "lined_up_position")
        .collect()
        .join(small("games").select("game_id", "week", "home_team_abbr"), on="game_id")
        .with_columns(
            pl.when(pl.col("yardline_side").is_null()).then(50)
            .when(pl.col("yardline_side") == pl.col("possession_team")).then(100 - pl.col("yardline_number"))
            .otherwise(pl.col("yardline_number")).alias("to_endzone"),
            pl.when(pl.col("team_abbr") == pl.col("home_team_abbr"))
            .then(pl.col("pre_snap_home_score") - pl.col("pre_snap_visitor_score"))
            .otherwise(pl.col("pre_snap_visitor_score") - pl.col("pre_snap_home_score")).alias("def_lead"),
            (pl.col("game_clock").str.split(":").list.get(0).cast(pl.Int32) * 60
             + pl.col("game_clock").str.split(":").list.get(1).cast(pl.Int32)).alias("clock_s"),
        )
    )


def rush_plays_2soe(dl):
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    keys = ["game_id", "play_id", "nfl_id"]
    ids = dl["nfl_id"].to_list()
    plays = (
        game_plays(ids)
        .join(play_context(ids), on=keys, how="left")
        .join(dl.select("nfl_id", "display_name", "nfl_position", "combine_weight", "draft_year", "draft_overall_pick"), on="nfl_id")
        .with_columns((pl.col("unblocked_pressure") == True).fill_null(False).alias("unblocked"))
        .filter(~pl.col("unblocked"), pl.col("v2").is_not_null())
    )
    X = plays.select(CTX_NUM + CTX_CAT).with_columns(
        [pl.col(c).cast(pl.Categorical).to_physical().cast(pl.Int32) for c in CTX_CAT]
    ).to_pandas()
    for c in CTX_CAT:
        X[c] = X[c].astype("category")
    y = plays["v2"].to_numpy()
    xv2 = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=5).split(X, y, plays["nfl_id"].to_numpy()):
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
        m.fit(X.iloc[tr], y[tr])
        xv2[va] = m.predict(X.iloc[va])
    return plays.with_columns(pl.Series("xv2", xv2)).with_columns((pl.col("v2") - pl.col("xv2")).alias("soe"))


def shrink_table(df, by):
    g = df.group_by(by).agg(pl.len().alias("snaps"), pl.col("soe").mean().alias("raw"), pl.col("soe").var().alias("var"))
    within = g.select((pl.col("var") * (pl.col("snaps") - 1)).sum() / (pl.col("snaps") - 1).sum()).item()
    between = max(g.select(pl.col("raw").var()).item() - within / g["snaps"].mean(), 1e-6)
    k = within / between
    return g.with_columns((pl.col("raw") * pl.col("snaps") / (pl.col("snaps") + k)).alias("soe2")).drop("var"), k
