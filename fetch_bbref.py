"""
Pull the Basketball Reference tables the model uses into ./data/  (same CSV layout pipeline.py reads)

    pip install requests beautifulsoup4 pandas scikit-learn scipy
    python fetch_bbref.py --season 2026 --team WAS      # 2026 = the 2025-26 season
    python pipeline.py

Waits 4 s between requests (BBRef blocks clients that go faster than ~20 requests a minute).
Change --season 2027 to run on 2026-27 once enough games are played.
"""
import argparse, time, re
from pathlib import Path
import pandas as pd, requests
from bs4 import BeautifulSoup, Comment

B = "https://www.basketball-reference.com"
DATA = Path(__file__).parent / "data"; DATA.mkdir(exist_ok=True)
H = {"User-Agent": "Mozilla/5.0 (Aggie Sports Analytics research)"}

PM = ["name_display", "age", "team_name_abbr", "pos", "games", "games_started", "mp", "fga_per_minute_36", "fg3a_per_minute_36",
      "fta_per_minute_36", "orb_per_minute_36", "drb_per_minute_36", "ast_per_minute_36", "stl_per_minute_36", "blk_per_minute_36",
      "tov_per_minute_36", "pf_per_minute_36", "pts_per_minute_36", "fg3_pct", "ft_pct"]
ADV = ["ts_pct", "fg3a_per_fga_pct", "fta_per_fga_pct", "orb_pct", "drb_pct", "ast_pct", "stl_pct", "blk_pct", "tov_pct", "usg_pct",
       "obpm", "dbpm", "bpm", "ws_per_48"]
SH = ["avg_dist", "pct_fga_00_03", "pct_fga_03_10", "pct_fga_10_16", "pct_fga_16_xx", "pct_ast_fg2", "pct_ast_fg3", "pct_fga_dunk", "pct_fg3a_corner3"]
PBP = ["pct_1", "pct_2", "pct_3", "pct_4", "pct_5", "plus_minus_on", "plus_minus_net", "drawn_shooting", "tov_bad_pass", "tov_lost_ball"]


def soup(path):
    r = requests.get(B + path, headers=H, timeout=30); r.raise_for_status(); time.sleep(4)
    s = BeautifulSoup(r.text, "html.parser")
    for c in s.find_all(string=lambda t: isinstance(t, Comment) and "<table" in t):   # BBRef hides some tables in comments
        c.replace_with(BeautifulSoup(c, "html.parser"))
    return s


def rows(s, tid, cols):
    t = s.find("table", id=tid)
    if t is None: raise SystemExit(f"table {tid} not found - BBRef may have changed its layout")
    out = []
    for tr in t.select("tbody tr"):
        if "thead" in (tr.get("class") or []): continue
        nc = tr.find(attrs={"data-stat": re.compile("^(name_display|player|team)$")})
        a = nc.find("a") if nc else None
        pid = nc.get("data-append-csv") if nc and nc.get("data-append-csv") else (a["href"].split("/")[-1].replace(".html", "") if a else "")
        get = lambda k: (tr.find(attrs={"data-stat": k}).get_text(strip=True).replace(",", "") if tr.find(attrs={"data-stat": k}) else "")
        out.append([pid] + [get(k) for k in cols])
    return out


def league(season, min_mp=500):
    L, TEAMS, hdr = {}, {}, ["id"]
    spec = [(f"/leagues/NBA_{season}_per_minute.html", "per_minute_stats", PM), (f"/leagues/NBA_{season}_advanced.html", "advanced", ["team_name_abbr"] + ADV),
            (f"/leagues/NBA_{season}_shooting.html", "shooting", ["team_name_abbr"] + SH), (f"/leagues/NBA_{season}_play-by-play.html", "pbp_stats", ["team_name_abbr"] + PBP)]
    for k, (u, tid, cols) in enumerate(spec):
        rs = rows(soup(u), tid, cols); hdr += cols if k == 0 else cols[1:]; seen = set()
        for r in rs:
            pid = r[0]
            if not pid: continue
            team = r[3] if k == 0 else r[1]
            if k == 0 and not team.endswith("TM"): TEAMS.setdefault(pid, []).append(team)
            if pid in seen: continue          # first row = season total (2TM/3TM row for traded players)
            seen.add(pid)
            if k == 0: L[pid] = r[1:]
            elif pid in L: L[pid] += r[2:]
        print(u, len(rs), "rows")
    df = pd.DataFrame([[i] + v for i, v in L.items()], columns=hdr)
    df["teams"] = df.id.map(lambda i: "|".join(TEAMS.get(i, [])))
    df = df[pd.to_numeric(df.mp, errors="coerce") >= min_mp]
    df.to_csv(DATA / "league_players.csv", index=False); print("league_players", len(df))


def team_tables(season):
    s = soup(f"/leagues/NBA_{season}.html")
    spec = {"team_adv": ("advanced-team", ["team", "pace", "off_rtg", "def_rtg", "net_rtg", "fg3a_per_fga_pct", "fta_per_fga_pct", "ts_pct", "efg_pct", "tov_pct", "orb_pct", "opp_efg_pct", "opp_tov_pct", "drb_pct", "opp_ft_rate", "wins", "losses"]),
            "team_shoot": ("shooting-team", ["team", "avg_dist", "pct_fga_00_03", "pct_fga_03_10", "pct_fga_16_xx", "pct_fga_fg3a", "pct_ast_fg2", "pct_ast_fg3", "pct_fga_dunk", "pct_fg3a_corner"]),
            "team_per100": ("per_poss-team", ["team", "fg3a", "fta", "orb", "drb", "ast", "stl", "blk", "tov", "pts"]),
            "opp_per100": ("per_poss-opponent", ["team", "opp_fg3a", "opp_fta", "opp_orb", "opp_ast", "opp_stl", "opp_blk", "opp_tov", "opp_pts"]),
            "opp_shoot": ("shooting-opponent", ["team", "opp_avg_dist", "opp_pct_fga_00_03", "opp_pct_fga_fg3a", "opp_pct_fga_dunk"])}
    for name, (tid, cols) in spec.items():
        rs = [r[1:] for r in rows(s, tid, cols)]
        pd.DataFrame(rs, columns=cols).to_csv(DATA / f"{name}.csv", index=False); print(name, len(rs))


def team_splits(season, team):
    s = soup(f"/teams/{team}/{season}.html")
    spec = {"per_minute_stats": ["name_display", "age", "pos", "games", "games_started", "mp"] + PM[7:],
            "advanced": ["name_display"] + ADV, "shooting": ["name_display"] + SH, "pbp_stats": ["name_display"] + PBP,
            "roster": ["player", "number", "pos", "height", "weight", "birth_date", "years_experience"]}
    for tid, cols in spec.items():
        rs = rows(s, tid, cols)
        pd.DataFrame(rs, columns=["id"] + cols).to_csv(DATA / f"was_{tid}.csv", index=False); print(team, tid, len(rs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--season", default="2026"); ap.add_argument("--team", default="WAS")
    a = ap.parse_args()
    league(a.season); team_tables(a.season); team_splits(a.season, a.team)
