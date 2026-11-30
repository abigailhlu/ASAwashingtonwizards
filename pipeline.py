"""
Washington Wizards 2025-26 labeling + lineup model
Aggie Sports Analytics - Wizards project

Run:  python pipeline.py        (reads ./data/*.csv from Basketball Reference, writes ./out/)

1. Player labels: k-means on 15 z-scored style stats. k is chosen from 6-8 by silhouette +
   bootstrap stability. Run twice: league-wide pool (379 players, 500+ min) and Wizards-only pool.
2. Label ratings: fuzzy c-means memberships from the k-means centroids (m=2) -> fit % per label,
   primary/secondary role in the team's shared-table format (role_2 only if p2 >= 0.25).
3. Skill ratings: hand-built composites (0-100 league percentiles) used for lineups.
4. Opponent styles: k-means on 30 team style profiles (k chosen 4-5 by silhouette).
5. Lineup model: ridge regression of team net rating on minutes-weighted skill profile (LOO CV),
   blended with basketball priors, then hard-coded situation and opponent-style multipliers and
   fit penalties. Positions 1-5 inside a lineup come from Hungarian assignment on BBRef position %.
"""
import json, itertools
import numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from features import league, wizards, teams, STYLE, STYLE_LABELS

OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
SEED = 0
MIN_WAS_MIN = 300          # Wizards players used for the Wizards-only pool and lineup tester
POS_WEIGHT = 1.6           # position estimate counts a bit more than each other style stat

# --------------------------------------------------------------------------------------------
# 1. Labels
# --------------------------------------------------------------------------------------------
L = league()
W = wizards()
W = W[W.mp >= 100].copy()
wvec = np.ones(len(STYLE)); wvec[STYLE.index("pos_est")] = POS_WEIGHT
scaler = StandardScaler().fit(L[STYLE])
XL = scaler.transform(L[STYLE]) * wvec
XW = scaler.transform(W[STYLE].fillna(L[STYLE].median())) * wvec


def choose_k(X, ks=(6, 7, 8), boots=20):
    rng = np.random.default_rng(SEED); rows = []
    for k in ks:
        km = KMeans(k, n_init=50, random_state=SEED).fit(X)
        ari = []
        for b in range(boots):
            idx = rng.choice(len(X), len(X), replace=True)
            ari.append(adjusted_rand_score(km.labels_, KMeans(k, n_init=10, random_state=b).fit(X[idx]).predict(X)))
        rows.append(dict(k=k, silhouette=round(float(silhouette_score(X, km.labels_)), 3), stability=round(float(np.mean(ari)), 3)))
    df = pd.DataFrame(rows); df["score"] = df.silhouette / df.silhouette.max() + df.stability / df.stability.max()
    return int(df.sort_values("score").k.iloc[-1]), df


K, kdiag = choose_k(XL)
km = KMeans(K, n_init=200, random_state=SEED).fit(XL)
cent = km.cluster_centers_


def label_name(c):
    """Name a centroid (league z-space, weighted) with the team's/Zain's vocabulary."""
    z = dict(zip(STYLE, c / wvec))
    if z["rim_share"] > 1.2 and z["three_rate"] < -1: return "Center"
    if z["pos_est"] > 0.7: return "Big"
    if z["usg"] > 1.0 and z["mid_share"] > 0.8: return "Shot Creator"
    if z["ast_pct"] > 0.9 and z["pos_est"] < -0.7: return "Lead Guard"
    if z["three_rate"] > 0.5: return "Shooting Wing"
    if z["stl_pct"] > 0.4 or z["corner_share"] > 0.6: return "Defensive Forward"
    return "Utility Wing"


NAMES = [label_name(c) for c in cent]
assert len(set(NAMES)) == K, NAMES
DESC = {
    "Lead Guard": "Runs the offense. High assist % and usage, takes unassisted shots, smallest players on the floor. Zain's point guard / combo guard bucket - assist % breaks the PG vs SG tie.",
    "Shot Creator": "Primary scorer who creates his own looks. Highest usage, lots of mid-range and free throws, few assisted shots. Forward-sized hubs (Durant, Ingram, Jokić) land here.",
    "Shooting Wing": "Floor spacer. Highest 3PA rate, most of his makes are assisted, low usage. Zain's 'wing = shooting bucket'.",
    "Defensive Forward": "Wing/forward who defends and attacks inside: high steal %, corner threes, cuts to the rim. The 3-and-D / slasher forward.",
    "Big": "Modern 4/5 who can play either spot: rebounds and blocks shots but also handles, passes or stretches the floor.",
    "Center": "Traditional rim-running anchor: most shots at the rim and dunks, top offensive rebounding and rim protection, almost no threes.",
    "Utility Wing": "Low-usage connector wing without one standout trait.",
}
ORDER = ["Lead Guard", "Shot Creator", "Shooting Wing", "Defensive Forward", "Big", "Center", "Utility Wing"]
order = sorted(range(K), key=lambda i: ORDER.index(NAMES[i]))
remap = {old: new for new, old in enumerate(order)}
cent = cent[order]; NAMES = [NAMES[i] for i in order]


def memberships(X, C, m=1.5):
    d = np.sqrt(((X[:, None, :] - C[None]) ** 2).sum(-1)) + 1e-9
    inv = d ** (-2 / (m - 1))
    return inv / inv.sum(1, keepdims=True)


UL = memberships(XL, cent)
UW_league = memberships(XW, cent)

# Wizards-only pool: cluster Wizards players (300+ WAS min) among themselves, same K for comparability,
# then name each Wizards cluster by Hungarian matching to the league centroids.
rot = W.mp >= MIN_WAS_MIN
XWr = XW[rot.values]
kmw = KMeans(K, n_init=200, random_state=SEED).fit(XWr)
cost = ((kmw.cluster_centers_[:, None] - cent[None]) ** 2).sum(-1)
ri, ci = linear_sum_assignment(cost)
wmap = dict(zip(ri, ci))
centW = np.zeros_like(cent)
for r, c in wmap.items(): centW[c] = kmw.cluster_centers_[r]
UW_local = memberships(XW, centW)
sil_w = float(silhouette_score(XWr, kmw.labels_))

# --------------------------------------------------------------------------------------------
# 2. Skill ratings (hand-built composites -> league percentiles 0-100)
# --------------------------------------------------------------------------------------------
LG3 = 0.355


def raw_skills(d):
    att3 = d.fg3a36 * d.mp / 36
    fg3s = (d.fg3_pct.fillna(LG3) * att3 + LG3 * 150) / (att3 + 150)       # shrunk 3P%
    bpm_s = d.bpm * d.mp / (d.mp + 400)                                     # shrunk BPM
    return pd.DataFrame({
        "creation": d.usg + 25 * (1 - d.ast_fg2.fillna(0.5)),
        "playmaking": d.ast_pct - 0.6 * d.tov_pct,
        "shooting": 2.2 * d.fg3a36 + 60 * (fg3s - LG3) + 8 * (d.ft_pct - 0.75),
        "rim_pressure": 40 * d.rim_share.fillna(0.3) + 10 * d.ft_rate + 60 * (d.ts - 0.57),
        "rebounding": d.orb_pct + 0.6 * d.drb_pct,
        "rim_protection": 2.0 * d.blk_pct + 0.25 * d.drb_pct,
        "perimeter_d": 2.0 * d.stl_pct + 0.7 * d.dbpm - 1.2 * (d.blk_pct.clip(upper=4)),
        "ball_security": -d.tov_pct,
        "impact": bpm_s,
    }, index=d.index)


SK = ["creation", "playmaking", "shooting", "rim_pressure", "rebounding", "rim_protection", "perimeter_d", "ball_security", "impact"]
SK_LABEL = {"creation": "Shot creation", "playmaking": "Playmaking", "shooting": "Shooting", "rim_pressure": "Rim pressure",
            "rebounding": "Rebounding", "rim_protection": "Rim protection", "perimeter_d": "Perimeter D",
            "ball_security": "Ball security", "impact": "Impact (BPM)"}
RL, RW = raw_skills(L), raw_skills(W)


def pct_vs_league(v, ref):
    s = np.sort(ref.values)
    return np.round(100 * np.searchsorted(s, v.values, side="right") / len(s)).clip(1, 99)


PL = pd.DataFrame({k: pct_vs_league(RL[k], RL[k]) for k in SK}, index=L.index)
PW = pd.DataFrame({k: pct_vs_league(RW[k], RL[k]) for k in SK}, index=W.index)

# --------------------------------------------------------------------------------------------
# 3. Opponent styles: k-means on team style profiles
# --------------------------------------------------------------------------------------------
T = teams()
TF = {"pace": "Pace", "fg3a_per_fga_pct": "3PA rate", "pct_fga_00_03": "Rim attempt share", "fta_per_fga_pct": "FT rate",
      "orb_pct": "Off. rebound %", "tov_pct": "Own turnover %", "opp_tov_pct": "Turnovers forced %", "pct_ast_fg2": "Assisted 2s",
      "blk": "Blocks /100", "def_rtg": "Def. rating (lower=better)"}
TX = StandardScaler().fit_transform(T[list(TF)])
best = None
for k in (4, 5):
    kmt = KMeans(k, n_init=200, random_state=SEED).fit(TX)
    s = silhouette_score(TX, kmt.labels_)
    if best is None or s > best[1]: best = (k, s, kmt)
KT, sil_t, kmt = best
TC = pd.DataFrame(kmt.cluster_centers_, columns=list(TF))


def team_style_name(z):
    tags = []
    if z["fg3a_per_fga_pct"] > 0.6: tags.append("3-point heavy")
    if z["pct_fga_00_03"] > 0.6 or z["orb_pct"] > 0.6: tags.append("physical / paint")
    if z["pace"] > 0.6: tags.append("up-tempo")
    if z["opp_tov_pct"] > 0.6: tags.append("turnover-forcing")
    if z["def_rtg"] < -0.6: tags.append("elite defense")
    if z["def_rtg"] > 0.6: tags.append("leaky defense")
    if z["pace"] < -0.6: tags.append("slow, half-court")
    return tags


OPP = []
used = set()
for c in range(KT):
    z = TC.iloc[c]; tags = team_style_name(z)
    if z["orb_pct"] > 1.2 and z["blk"] > 1.2: nm = "Big & physical"
    elif z["pace"] < -0.9 and z["fg3a_per_fga_pct"] > 0.5: nm = "Slow half-court shooting"
    elif z["fg3a_per_fga_pct"] > 0.5 and z["def_rtg"] > 0.5: nm = "3-point volume, leaky D"
    elif z["def_rtg"] > 0.5: nm = "Offense-first, leaky D"
    elif z["pct_fga_00_03"] > 0.4 and z["def_rtg"] < 0: nm = "Downhill & defensive"
    else: nm = "Balanced half-court"
    while nm in used: nm += " II"
    used.add(nm)
    OPP.append(dict(id=c, name=nm, tags=tags, z={k: round(float(z[k]), 2) for k in TF},
                    teams=sorted(T.team[kmt.labels_ == c].tolist())))

# --------------------------------------------------------------------------------------------
# 4. Lineup model
# --------------------------------------------------------------------------------------------
LF = ["talent", "creation", "playmaking", "shooting", "rim_pressure", "rebounding", "rim_protection", "perimeter_d", "ball_security", "size"]
LF_LABEL = {"talent": "Talent (sum of shrunk BPM)", "size": "Size (avg position)", **SK_LABEL}


def lineup_feats(P, R, pos):
    """P: 5x9 percentile skills, R: raw shrunk BPM (5,), pos: position estimates (5,). Returns dict."""
    f = {"talent": float(R.sum())}
    for k in ["creation", "playmaking"]:          # you need one or two of these, not five
        s = np.sort(P[k])[::-1]; f[k] = float(0.6 * s[0] + 0.3 * s[1] + 0.1 * s[2])
    for k in ["shooting", "rim_pressure", "rebounding", "perimeter_d", "ball_security"]:
        f[k] = float(np.mean(P[k]))
    s = np.sort(P["rim_protection"])[::-1]; f["rim_protection"] = float(0.7 * s[0] + 0.3 * s[1])
    f["size"] = float(np.mean(pos))
    return f


# Team-level training rows: minutes-weighted average player profile (traded players split across teams).
abbr = {"Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BRK", "Charlotte Hornets": "CHO", "Chicago Bulls": "CHI",
        "Cleveland Cavaliers": "CLE", "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
        "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND", "Los Angeles Clippers": "LAC",
        "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM", "Miami Heat": "MIA", "Milwaukee Bucks": "MIL",
        "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NOP", "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC",
        "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI", "Phoenix Suns": "PHO", "Portland Trail Blazers": "POR",
        "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS", "Toronto Raptors": "TOR", "Utah Jazz": "UTA", "Washington Wizards": "WAS"}
T["abbr"] = T.team.map(abbr)
rows = []
for _, t in T.iterrows():
    mask = L.teams.fillna("").str.split("|").apply(lambda x: t.abbr in x)
    sub = L[mask]; wts = sub.mp / sub.teams.str.count(r"\|").add(1)
    wn = wts / wts.sum()
    prof = {k: float((PL.loc[sub.index, k] * wn).sum()) for k in SK if k != "impact"}
    prof["talent"] = float(5 * (RL.loc[sub.index, "impact"] * wn).sum())
    prof["size"] = float((sub.pos_est * wn).sum())
    rows.append(prof)
TT = pd.DataFrame(rows)[LF]
y = T.net_rtg.astype(float).values
fs = StandardScaler().fit(TT)
Xt = fs.transform(TT)
ridge = Ridge(alpha=8.0)
pred = cross_val_predict(ridge, Xt, y, cv=LeaveOneOut())
loo_r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
ridge.fit(Xt, y)
learned = dict(zip(LF, ridge.coef_ / fs.scale_))      # net-rating points per raw unit

# Basketball priors (net-rating points per raw unit) - keeps 30-team noise from flipping signs.
PRIOR = {"talent": 1.0, "creation": 0.05, "playmaking": 0.05, "shooting": 0.07, "rim_pressure": 0.04, "rebounding": 0.05,
         "rim_protection": 0.05, "perimeter_d": 0.05, "ball_security": 0.03, "size": 0.0}
BLEND = 0.5
BASE_W = {k: BLEND * learned[k] + (1 - BLEND) * PRIOR[k] for k in LF}
for k in LF:          # sign guard: a skill can't hurt you
    if k != "size": BASE_W[k] = max(BASE_W[k], 0.01 if k != "talent" else 0.5)
FEAT_MEAN = dict(zip(LF, fs.mean_))

SITUATIONS = {
    "start": dict(name="Starters / opening", note="Balanced: the base model weights.", m={}),
    "bench": dict(name="Second unit", note="Bench minutes (max 1 regular starter): needs its own creator and ball handler; energy on defense and the glass.",
                  m={"creation": 2.5, "playmaking": 2.5, "talent": 0.7, "ball_security": 1.5, "rebounding": 1.4, "perimeter_d": 1.3}),
    "clutch": dict(name="Closing / clutch", note="Last 5 min of a close game: shot creation, shooting/FT and no turnovers.",
                   m={"talent": 1.2, "creation": 2.6, "shooting": 2.2, "ball_security": 2.4, "playmaking": 1.5, "size": 0.4, "rebounding": 0.8}),
    "protect": dict(name="Protect a lead", note="Up late: defense, rebounding, rim protection, ball security. Spacing matters less.",
                    m={"talent": 0.8, "perimeter_d": 3.0, "rim_protection": 2.6, "rebounding": 2.4, "ball_security": 2.4, "shooting": 0.5, "creation": 0.5}),
    "chase": dict(name="Chase / comeback", note="Down late: 3-point volume, creation, forcing turnovers. Size and boards matter less.",
                  m={"talent": 0.8, "shooting": 3.0, "creation": 2.2, "perimeter_d": 1.8, "rebounding": 0.5, "rim_protection": 0.4, "size": -0.5}),
}


def opp_mult(z):
    """Opponent-style multipliers derived from the opponent cluster centroid (z-scores)."""
    c = lambda v: float(np.clip(1 + 0.3 * v, 0.6, 1.6))
    return {"perimeter_d": c(z["fg3a_per_fga_pct"] + 0.5 * z["pace"]),
            "rim_protection": c(z["pct_fga_00_03"]), "rebounding": c(z["orb_pct"]),
            "size": c(0.5 * z["pct_fga_00_03"] + 0.5 * z["orb_pct"]),
            "ball_security": c(z["opp_tov_pct"]), "playmaking": c(0.7 * z["opp_tov_pct"]),
            "creation": c(-z["def_rtg"]), "shooting": c(-0.7 * z["def_rtg"] + 0.3 * z["pace"])}


for o in OPP: o["mult"] = {k: round(v, 2) for k, v in opp_mult(o["z"]).items()}
OPP_ALL = [{"id": -1, "name": "League average", "tags": [], "mult": {}, "teams": []}] + OPP


def assign_positions(pcts, ast):
    """Hungarian: 5 players -> slots 1..5. cost = minutes share NOT at slot; assist % breaks PG/SG ties."""
    C = np.zeros((5, 5))
    for i in range(5):
        for s in range(5):
            C[i, s] = 1 - pcts[i][s] / 100
        C[i, 0] -= 0.004 * ast[i]; C[i, 1] += 0.004 * ast[i] * 0.5
    r, c = linear_sum_assignment(C)
    slot = np.empty(5, int); slot[r] = c
    mismatch = float(sum(max(0, 1 - pcts[i][slot[i]] / 100 - 0.5) for i in range(5)))
    return slot, mismatch


def fit_penalty(P, pos, mismatch):
    pen, notes = 0.0, []
    if P["playmaking"].max() < 60: pen += 2.0; notes.append("No real ball handler (-2.0)")
    shooters = int((P["shooting"] >= 55).sum())
    if shooters < 2: pen += 1.5 * (2 - shooters); notes.append(f"Only {shooters} floor spacer(s) (-{1.5 * (2 - shooters):.1f})")
    if P["rim_protection"].max() < 60 and pos.max() < 4.2: pen += 1.5; notes.append("No rim protector (-1.5)")
    if pos.mean() > 3.9: pen += 1.0; notes.append("Very big lineup: spacing/pace risk (-1.0)")
    heavy = int((P["creation"] >= 80).sum())
    if heavy > 2: pen += 1.2 * (heavy - 2); notes.append(f"{heavy} high-usage players, one ball (-{1.2 * (heavy - 2):.1f})")
    if mismatch > 0: pen += 2.5 * mismatch; notes.append(f"Players out of their usual spots (-{2.5 * mismatch:.1f})")
    return pen, notes


def score_lineup(f, sit, opp):
    m = dict(SITUATIONS[sit]["m"])
    for k, v in opp.get("mult", {}).items(): m[k] = m.get(k, 1.0) * v
    contrib = {k: BASE_W[k] * (f[k] - FEAT_MEAN[k]) * m.get(k, 1.0) for k in LF}
    return float(ridge.intercept_ + sum(contrib.values())), contrib


# --------------------------------------------------------------------------------------------
# 5. Wizards lineup search
# --------------------------------------------------------------------------------------------
WR = W[rot].copy()
WR_idx = list(WR.index)
pcts = {i: [W.loc[i, f"pct_{k}"] for k in range(1, 6)] for i in WR_idx}
combos = list(itertools.combinations(WR_idx, 5))
cache = {}
for cmb in combos:
    P = PW.loc[list(cmb)]; pos = W.loc[list(cmb), "pos_est"].values
    f = lineup_feats(P, RW.loc[list(cmb), "impact"].values, pos)
    slot, mm = assign_positions([pcts[i] for i in cmb], W.loc[list(cmb), "ast_pct"].values)
    pen, notes = fit_penalty(P, pos, mm)
    cache[cmb] = (f, slot, pen, notes, pos.mean())

AGE = dict(zip(W.index, W.age))
PRESETS = {   # each preset = best-scoring lineup that meets the rule and isn't already used by an earlier preset
    "best": ("Best overall", lambda c, f, pos: True),
    "big": ("Big lineup", lambda c, f, pos: pos >= 3.4),
    "quick": ("Quick defensive forwards", lambda c, f, pos: sum(LBL_W[i] == "Defensive Forward" for i in c) >= 2 and pos <= 3.2),
    "shooting": ("Five-out shooting", lambda c, f, pos: f["shooting"] >= 58 and pos <= 3.4),
    "small": ("Small ball", lambda c, f, pos: pos <= 2.75),
    "young": ("Young core (avg age 21 or under)", lambda c, f, pos: np.mean([AGE[i] for i in c]) <= 21),
}
LBL_W = {i: NAMES[int(np.argmax(UW_league[list(W.index).index(i)]))] for i in W.index}

STARTERS = set(W[rot].sort_values("gs", ascending=False).index[:5])   # most games started
best_lineups = {}
for s in SITUATIONS:
    for o in OPP_ALL:
        sc = []
        for cmb, (f, slot, pen, notes, pm) in cache.items():
            if s == "bench" and len(STARTERS.intersection(cmb)) > 1: continue   # second unit: at most 1 starter
            v, _ = score_lineup(f, s, o); sc.append((v - pen, cmb))
        sc.sort(reverse=True)
        out = {}; usedc = set()
        for pk, (pname, cond) in PRESETS.items():
            for v, cmb in sc:
                f, slot, pen, notes, pm = cache[cmb]
                if cmb not in usedc and cond(cmb, f, pm):
                    out[pk] = dict(ids=[W.loc[i, "id"] for i in cmb], score=round(v, 1)); usedc.add(cmb); break
        out["top"] = [dict(ids=[W.loc[i, "id"] for i in cmb], score=round(v, 1)) for v, cmb in sc[:5]]
        best_lineups[f"{s}|{o['id']}"] = out

# Best label combinations: score multisets of 5 labels using the median league member of each label
lab_profile = {}
for j, nm in enumerate(NAMES):
    mem = UL.argmax(1) == j
    lab_profile[nm] = dict(P={k: float(PL[mem][k].median()) for k in SK}, R=float(RL[mem].impact.median()),
                           pos=float(L[mem].pos_est.median()), pcts=[float(L[mem][f"pct_{k}"].median()) for k in range(1, 6)],
                           ast=float(L[mem].ast_pct.median()))
best_labels = {}
for s in SITUATIONS:
    for o in OPP_ALL:
        res = []
        for ms in itertools.combinations_with_replacement(NAMES, 5):
            P = pd.DataFrame([lab_profile[n]["P"] for n in ms]); pos = np.array([lab_profile[n]["pos"] for n in ms])
            f = lineup_feats(P, np.zeros(5), pos); f["talent"] = FEAT_MEAN["talent"]   # fit only: talent held at league average
            slot, mm = assign_positions([lab_profile[n]["pcts"] for n in ms], [lab_profile[n]["ast"] for n in ms])
            pen, _ = fit_penalty(P, pos, mm)
            v, _ = score_lineup(f, s, o); res.append((round(v - pen, 2), ms))
        res.sort(reverse=True)
        best_labels[f"{s}|{o['id']}"] = [dict(labels=list(ms), score=sc) for sc, ms in res[:3]]

# --------------------------------------------------------------------------------------------
# 6. Exports
# --------------------------------------------------------------------------------------------
def role_cols(U):
    o = np.argsort(-U, 1); p1 = U[np.arange(len(U)), o[:, 0]]; p2 = U[np.arange(len(U)), o[:, 1]]
    return o[:, 0], p1, o[:, 1], p2


def shared_table(df, U, pool):
    a, p1, b, p2 = role_cols(U)
    return pd.DataFrame({"player_id_bbref": df.id.values, "player_name": df.name.values, "season": "2025-26",
                         "minutes": df.mp.astype(int).values, "role_1": [NAMES[i] for i in a], "p1": p1.round(2),
                         "role_2": [NAMES[j] if q >= 0.25 else "" for j, q in zip(b, p2)],
                         "p2": [round(q, 2) if q >= 0.25 else "" for q in p2], "bbref_position_label": df.pos_est.round(2).values,
                         "pool": pool, "model_version": "v2-kmeans"})


tab = pd.concat([shared_table(L, UL, "league"), shared_table(W, UW_league, "wizards-on-league-model"),
                 shared_table(W, UW_local, "wizards-only-model")])
tab.to_csv(OUT / "player_labels_2025_26.csv", index=False)


def r(x, n=1):
    return None if pd.isna(x) else round(float(x), n)


wiz = []
for j, i in enumerate(W.index):
    d = W.loc[i]
    wiz.append(dict(id=d.id, name=d["name"], num=None if pd.isna(d.number) else str(d.number).replace(".0", ""), pos=d.pos, age=int(d.age),
                    ht=d.height, wt=None if pd.isna(d.weight) else int(d.weight), g=int(d.g), gs=int(d.gs), mp=int(d.mp),
                    start_rate=round(d.gs / (d.g + 5), 2), rot=bool(d.mp >= MIN_WAS_MIN), pos_est=r(d.pos_est, 2),
                    pcts=[int(d[f"pct_{k}"]) for k in range(1, 6)],
                    U_league=[round(float(u), 3) for u in UW_league[j]], U_local=[round(float(u), 3) for u in UW_local[j]],
                    skills={k: int(PW.loc[i, k]) for k in SK}, impact_raw=round(float(RW.loc[i, "impact"]), 2),
                    style={k: r(d[k], 3) for k in STYLE},
                    box=dict(pts36=r(d.pts36), ast36=r(d.ast36), trb36=r(d.orb36 + d.drb36), stl36=r(d.stl36), blk36=r(d.blk36),
                             ts=r(d.ts, 3), fg3=r(d.fg3_pct, 3), fg3a36=r(d.fg3a36), usg=r(d.usg), bpm=r(d.bpm), obpm=r(d.obpm),
                             dbpm=r(d.dbpm), on100=r(d.on100), onoff=r(d.onoff100), ast_pct=r(d.ast_pct))))

lg = []
for j, i in enumerate(L.index):
    d = L.loc[i]
    lg.append(dict(id=d.id, n=d["name"], t=d.team, tm=d.teams, mp=int(d.mp), U=[round(float(u), 2) for u in UL[j]],
                   pos=r(d.pos_est, 2), bpm=r(d.bpm), x=None, y=None))
# 2-D map of the style space (PCA) for the label explorer
from sklearn.decomposition import PCA
pca = PCA(2, random_state=SEED).fit(XL)
pl, pw = pca.transform(XL), pca.transform(XW)
for j, p in enumerate(lg): p["x"], p["y"] = round(float(pl[j, 0]), 2), round(float(pl[j, 1]), 2)
for j, p in enumerate(wiz): p["x"], p["y"] = round(float(pw[j, 0]), 2), round(float(pw[j, 1]), 2)

labels = []
for j, nm in enumerate(NAMES):
    mem = UL.argmax(1) == j
    top = L[mem].assign(u=UL[mem, j]).sort_values("u", ascending=False)
    labels.append(dict(name=nm, desc=DESC[nm], n=int(mem.sum()),
                       centroid={k: round(float(v), 2) for k, v in zip(STYLE, cent[j] / wvec)},
                       centroid_local={k: round(float(v), 2) for k, v in zip(STYLE, centW[j] / wvec)},
                       archetypes=top.name.head(8).tolist(), skills=lab_profile[nm]["P"]))

MODEL = dict(
    meta=dict(season="2025-26", source="Basketball Reference (per 36, advanced, shooting, play-by-play, team pages)",
              league_pool=f"{len(L)} players with 500+ minutes", wizards_record="17-65, net rating -11.8",
              k=K, k_diag=kdiag.to_dict("records"), sil_wizards=round(sil_w, 3), team_k=KT, team_sil=round(float(sil_t), 3),
              ridge_loo_r2=round(float(loo_r2), 3), ridge_alpha=8.0, blend=BLEND, min_was_min=MIN_WAS_MIN,
              wiz_pred_net=round(float(ridge.predict(fs.transform(TT.iloc[[int(np.where(T.abbr == 'WAS')[0][0])]]))[0]), 1)),
    style=STYLE, style_labels=STYLE_LABELS, pos_weight=POS_WEIGHT,
    scaler_mean=scaler.mean_.round(4).tolist(), scaler_scale=scaler.scale_.round(4).tolist(),
    labels=labels, wizards=wiz, league=lg,
    skills=SK, skill_labels=SK_LABEL, lineup_feats=LF, lineup_labels=LF_LABEL,
    base_w={k: round(float(v), 4) for k, v in BASE_W.items()}, learned_w={k: round(float(v), 4) for k, v in learned.items()},
    prior_w=PRIOR, feat_mean={k: round(float(v), 3) for k, v in FEAT_MEAN.items()}, intercept=round(float(ridge.intercept_), 3),
    situations=SITUATIONS, opponents=OPP_ALL, team_features=TF,
    teams=[dict(team=t, abbr=a, opp=int(c), net=float(n)) for t, a, c, n in zip(T.team, T.abbr, kmt.labels_, T.net_rtg)],
    best_lineups=best_lineups, starters=[W.loc[i, "id"] for i in STARTERS], best_labels=best_labels, presets={k: v[0] for k, v in PRESETS.items()},
)
# --------------------------------------------------------------------------------------------
# 7. League players, team rosters, team style profiles (depth boards + matchups)
# --------------------------------------------------------------------------------------------
LZ = pd.read_csv(Path(__file__).parent / "data" / "league_zones.csv").drop_duplicates("id").set_index("id")
TR = pd.read_csv(Path(__file__).parent / "data" / "league_team_rows.csv")
LP = {}
for j, i in enumerate(L.index):
    d = L.loc[i]; z = LZ.loc[d.id] if d.id in LZ.index else None
    zf = lambda c: None if z is None or pd.isna(z[c]) else round(float(z[c]), 3)
    LP[d.id] = dict(n=d["name"], age=int(d.age), pos=d.pos, pe=r(d.pos_est, 2), pcts=[int(d[f"pct_{k}"]) for k in range(1, 6)],
                    U=[round(float(u), 2) for u in UL[j]], sk=[int(PL.loc[i, k]) for k in SK], imp=round(float(RL.loc[i, "impact"]), 2),
                    ast=r(d.ast_pct), bpm=r(d.bpm), usg=r(d.usg), ts=r(d.ts, 3), pts=r(d.pts36),
                    zone=dict(f=[r(d.rim_share, 3), r(d.short_share, 3), r(d.mid1, 3), r(d.mid2, 3), r(d.three_rate, 3)],
                              p=[zf("fg_00_03"), zf("fg_03_10"), zf("fg_10_16"), zf("fg_16_3p"), zf("fg_3p")], c3=r(d.corner_share, 3)))
SLOTN = {"PG": 0, "SG": 1, "SF": 2, "PF": 3, "C": 4, "G": 1, "F": 3}
rosters = {}
for _, t in TR.iterrows():
    if t.team == "WAS": continue
    rosters.setdefault(t.team, []).append(dict(id=t.id, n=t["name"], pos=t.pos, g=int(t.g), gs=int(t.gs), mp=int(t.mp),
                                               slot=SLOTN.get(str(t.pos).split("-")[0], 2), m=t.id in LP))
for k in rosters: rosters[k].sort(key=lambda x: -x["mp"])
# league-average zone FG% for shot-chart comparisons
LJ = L.set_index("id").join(LZ.drop(columns=["team"]), how="inner"); fga = LJ.fga36 * LJ.mp / 36
lgz = {}
for c, sh in [("fg_00_03", LJ.rim_share), ("fg_03_10", LJ.short_share), ("fg_10_16", LJ.mid1), ("fg_16_3p", LJ.mid2), ("fg_3p", LJ.three_rate), ("fg_corner3", LJ.three_rate * LJ.corner_share)]:
    w = (fga * sh.fillna(0)); ok = LJ[c].notna() & (w > 0)
    lgz[c] = round(float(np.average(LJ[c][ok], weights=w[ok])), 3)
TZ = pd.DataFrame(TX, columns=list(TF))
team_z = {a: {k: round(float(TZ.iloc[ix][k]), 2) for k in TF} for ix, a in enumerate(T.abbr)}
team_mult = {a: {k: round(v, 2) for k, v in opp_mult(team_z[a]).items()} for a in team_z}
MODEL.update(league_players=LP, rosters=rosters, team_z=team_z, team_mult=team_mult, league_zone_fg=lgz,
             team_info={a: dict(name=n, net=float(nr), w=int(w), l=int(l), opp=int(c)) for a, n, nr, w, l, c in zip(T.abbr, T.team, T.net_rtg, T.wins, T.losses, kmt.labels_)})
(OUT / "model.json").write_text(json.dumps(MODEL, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

# console summary
print("k diagnostics\n", kdiag.to_string(index=False), "\n-> K =", K, NAMES)
print("Wizards-only silhouette", round(sil_w, 3))
print("Team styles k =", KT, "sil", round(float(sil_t), 3))
for o in OPP: print("  ", o["name"], o["tags"], o["teams"])
print("Ridge LOO R2", round(float(loo_r2), 3), "| learned:", {k: round(v, 3) for k, v in learned.items()})
print("Wizards predicted net", MODEL["meta"]["wiz_pred_net"], "actual -11.8")
names = dict(zip(W.id, W.name))
for key in ["start|-1", "clutch|-1", "protect|-1", "chase|-1", "bench|-1"]:
    b = best_lineups[key]
    print(key, "best:", [names[i] for i in b["best"]["ids"]], b["best"]["score"])
for _, x in tab[tab.pool == "wizards-on-league-model"].iterrows():
    print(f"  {x.player_name:20s} {x.minutes:5d}  {x.role_1:18s} {x.p1:.2f}  {x.role_2:18s} {x.p2}")
print("best labels start|-1", best_labels["start|-1"])
