# Wizards lineup lab: labeling + lineup model (2025-26)

Aggie Sports Analytics, Washington Wizards project.

## Files
| File | What it does |
|---|---|
| `fetch_bbref.py` | Pulls the Basketball Reference tables into `data/` (league per-36, advanced, shooting, play-by-play; team + opponent tables; Wizards splits + roster). 4 s between requests. |
| `features.py` | Builds the 15 style features, including the BBRef baseline position label (weighted PG=1 ... C=5). |
| `pipeline.py` | The model. Writes `out/model.json` (used by the web app) and `out/player_labels_2025_26.csv`. |
| `app/` | The web app (`index.html`, `engine.js` = lineup scoring in JS, `model.json`). `app/parity.js` checks JS against Python. |
| `data/` | The 2025-26 tables pulled Nov 30, 2026 (379 league players with 500+ min, 30 teams, 26 Wizards). |

Run: `pip install pandas numpy scikit-learn scipy requests beautifulsoup4`, then `python fetch_bbref.py --season 2026` (optional; data is included) and `python pipeline.py`.
For 2026-27 use `--season 2027`. `fetch_bbref.py` was tested on sample HTML, not against the live site from here, so check the row counts it prints.

## Method
1. **Labels (k-means).** 15 z-scored style stats: position estimate (x1.6 weight), usage, assist %, 3PA rate, FT rate, rim share, mid-range share, % of 2s and 3s assisted, dunk share, corner-3 share, ORB %, DRB %, BLK %, STL %. k is chosen from 6-8 by silhouette + bootstrap stability (ARI over 20 resamples): k=6 wins (0.176 / 0.60).
   Labels: **Lead Guard, Shot Creator, Shooting Wing, Defensive Forward, Big, Center**, named after Zain's suggested buckets (point/combo guard, wing, forward, big, center).
2. **Two pools.** League model (all 379 players) and Wizards-only model (19 Wizards with 300+ min, same k, clusters matched to league labels with the Hungarian algorithm). Wizards are labelled from their Wizards-only stats.
3. **Label ratings.** Fuzzy c-means membership (m=1.5) from the centroids = fit %. role_2 only if p2 >= 0.25 (the team's shared-table rule).
4. **Skills.** 9 hand-built composites as league percentiles: creation, playmaking, shooting (3P% shrunk toward league average over 150 attempts), rim pressure, rebounding, rim protection, perimeter D, ball security, impact (BPM x min/(min+400)).
5. **Opponent styles.** k-means on 10 team style stats, k=5 by silhouette (0.13, loose).
6. **Lineup score.** 10 lineup features; ridge regression of team net rating on minutes-weighted team profiles (LOO R2 0.91, mostly from talent; predicts WAS -11.6 vs actual -11.8), blended 50/50 with priors. Situation multipliers (start, second unit, clutch, protect lead, chase) and opponent multipliers from the opponent cluster centre, plus fit penalties. Positions 1-5 come from Hungarian assignment on BBRef position %, with assist % breaking PG/SG ties.
7. **Search.** All 11,628 five-man combinations of the 19-man rotation, per situation x opponent; presets = best lineup meeting each style rule (big, quick defensive forwards, five-out, small ball, young core). The second unit allows at most 1 regular starter.

## New in v3
- **Shot charts** for all 23 Wizards (9,227 shot locations from BBRef shooting pages, `data/was_shots.json`): filter to Wizards games vs full season, 4th quarter + OT, or clutch (4th/OT, last 5 min, within 5). The zone table compares FG% with the league average weighted by attempts. Coordinates: dot centre = marker + 6 px, rim at (250, 64), 9.7 px per ft (calibrated: 99.97% of shots fall on the right side of the 3-point line).
- **Depth board** for any team: spots 1-5, players stacked by minutes at that spot (team minutes × BBRef position share), start rate = GS/(G+5), plus roster balance by label vs the league.
- **Matchup**: pick any opponent and situation. Their default five = most games started. The Wizards five comes from the lab or the "best five vs this team" search. The engine scores both fives with team-specific opponent multipliers; the margin is the difference. Spot-by-spot edges pair players by Hungarian slot: offense (shooting, creation, rim pressure) vs defense (perimeter D at 1-3, rim protection + boards at 4-5), in percentile points. Click any opponent for a scouting card (labels, skills, shot zones).
- New data: `data/league_team_rows.csv` (per-team minutes), `data/league_zones.csv` (zone FG%).

## Limits
Box score + play-by-play only (no tracking, matchup or play-type data), so defensive roles come from STL/BLK/REB/DBPM. BBRef no longer serves 5-man lineup tables, so lineup scores are model estimates, not observed results. Player IDs are BBRef IDs; join to NBA.com IDs before writing to the shared table.
