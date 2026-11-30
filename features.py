"""Feature building for the Wizards labeling model (2025-26, Basketball Reference)."""
import numpy as np, pandas as pd
from pathlib import Path

DATA = Path(__file__).parent / "data"

# Style features used by k-means: HOW a player plays, not how well.
STYLE = ["pos_est", "usg", "ast_pct", "three_rate", "ft_rate", "rim_share", "mid_share",
         "ast_fg2", "ast_fg3", "dunk_share", "corner_share", "orb_pct", "drb_pct", "blk_pct", "stl_pct"]
STYLE_LABELS = {
    "pos_est": "Position (1=PG, 5=C)", "usg": "Usage %", "ast_pct": "Assist %", "three_rate": "3PA rate",
    "ft_rate": "FT rate", "rim_share": "Shots at rim (0-3 ft)", "mid_share": "Mid-range share",
    "ast_fg2": "% of 2s assisted", "ast_fg3": "% of 3s assisted", "dunk_share": "Dunk share",
    "corner_share": "Corner-3 share", "orb_pct": "Off. rebound %", "drb_pct": "Def. rebound %",
    "blk_pct": "Block %", "stl_pct": "Steal %"}

RENAME = {"name_display": "name", "games": "g", "games_started": "gs", "mp": "mp",
          "fga_per_minute_36": "fga36", "fg3a_per_minute_36": "fg3a36", "fta_per_minute_36": "fta36",
          "orb_per_minute_36": "orb36", "drb_per_minute_36": "drb36", "ast_per_minute_36": "ast36",
          "stl_per_minute_36": "stl36", "blk_per_minute_36": "blk36", "tov_per_minute_36": "tov36",
          "pf_per_minute_36": "pf36", "pts_per_minute_36": "pts36", "fg3_pct": "fg3_pct", "ft_pct": "ft_pct",
          "ts_pct": "ts", "orb_pct": "orb_pct", "drb_pct": "drb_pct", "ast_pct": "ast_pct", "stl_pct": "stl_pct",
          "blk_pct": "blk_pct", "tov_pct": "tov_pct", "usg_pct": "usg", "obpm": "obpm", "dbpm": "dbpm",
          "bpm": "bpm", "avg_dist": "avg_dist", "pct_fga_00_03": "rim_share", "pct_fga_03_10": "short_share",
          "pct_fga_10_16": "mid1", "pct_fga_16_xx": "mid2", "pct_ast_fg2": "ast_fg2", "pct_ast_fg3": "ast_fg3",
          "pct_fga_dunk": "dunk_share", "pct_fg3a_corner3": "corner_share", "plus_minus_on": "on100",
          "plus_minus_net": "onoff100"}


def finish(df):
    df = df.rename(columns=RENAME)
    for k in range(1, 6):
        df[f"pct_{k}"] = pd.to_numeric(df[f"pct_{k}"], errors="coerce").fillna(0)
    tot = df[[f"pct_{k}" for k in range(1, 6)]].sum(1).replace(0, np.nan)
    # BBRef baseline label from the team brief: weighted average of position %
    df["pos_est"] = sum(k * df[f"pct_{k}"] for k in range(1, 6)) / tot
    df["three_rate"] = df.fg3a36 / df.fga36
    df["ft_rate"] = df.fta36 / df.fga36
    df["mid_share"] = df.mid1.fillna(0) + df.mid2.fillna(0)
    for c in ["ast_fg2", "ast_fg3", "corner_share", "fg3_pct", "ft_pct", "dunk_share", "rim_share"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # players who barely shoot threes: assisted-3 and corner share are undefined -> league-typical values
    low3 = df.fg3a36 < 0.8
    df.loc[low3 | df.ast_fg3.isna(), "ast_fg3"] = 0.9
    df.loc[low3 | df.corner_share.isna(), "corner_share"] = 0.25
    df.loc[df.fg3a36 < 1.5, "fg3_pct"] = df.loc[df.fg3a36 < 1.5, "fg3_pct"].fillna(0.25).clip(upper=0.33)
    df["ft_pct"] = df.ft_pct.fillna(0.7)
    return df


def league():
    L = pd.read_csv(DATA / "league_players.csv")
    L = L.rename(columns={"team_name_abbr": "team"})
    return finish(L)


def wizards():
    pm = pd.read_csv(DATA / "was_per_minute_stats.csv")
    adv = pd.read_csv(DATA / "was_advanced.csv").drop(columns=["name_display"])
    sh = pd.read_csv(DATA / "was_shooting.csv").drop(columns=["name_display"])
    pbp = pd.read_csv(DATA / "was_pbp_stats.csv").drop(columns=["name_display"])
    ro = pd.read_csv(DATA / "was_roster.csv")[["id", "number", "height", "weight", "years_experience"]]
    W = pm.merge(adv, on="id").merge(sh, on="id").merge(pbp, on="id").merge(ro, on="id", how="left")
    W["team"] = "WAS"
    return finish(W)


def teams():
    a = pd.read_csv(DATA / "team_adv.csv"); s = pd.read_csv(DATA / "team_shoot.csv")
    p = pd.read_csv(DATA / "team_per100.csv"); o = pd.read_csv(DATA / "opp_per100.csv")
    os_ = pd.read_csv(DATA / "opp_shoot.csv")
    for d in (a, s, p, o, os_):
        d["team"] = d.team.str.replace("*", "", regex=False).str.strip()
    T = a.merge(s, on="team").merge(p, on="team").merge(o, on="team").merge(os_, on="team")
    return T
