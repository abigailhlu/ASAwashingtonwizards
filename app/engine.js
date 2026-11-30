// Lineup engine - mirrors pipeline.py (lineup_feats, assign_positions, fit_penalty, score_lineup)
const Engine = (M) => {
  const PERMS = [];
  (function perm(a, l) { if (!a.length) { PERMS.push(l); return; } a.forEach((x, i) => perm(a.filter((_, j) => j !== i), l.concat(x))); })([0, 1, 2, 3, 4], []);
  const byId = Object.fromEntries(M.wizards.map(p => [p.id, p]));
  const top3 = (arr, w) => { const s = [...arr].sort((a, b) => b - a); return w.reduce((t, x, i) => t + x * s[i], 0); };
  const mean = a => a.reduce((t, x) => t + x, 0) / a.length;
  function assign(ps) {
    let best = null;
    for (const pm of PERMS) {
      let c = 0;
      for (let i = 0; i < 5; i++) {
        const s = pm[i], p = ps[i], a = p.box.ast_pct || 0;
        c += 1 - p.pcts[s] / 100 + (s === 0 ? -0.004 * a : s === 1 ? 0.002 * a : 0);
      }
      if (!best || c < best.c - 1e-12) best = { c, pm };
    }
    const slot = best.pm;
    const mm = ps.reduce((t, p, i) => t + Math.max(0, 1 - p.pcts[slot[i]] / 100 - 0.5), 0);
    return { slot, mm };
  }
  const SK = M.skills;
  const LPC = {};
  function lp(id) {   // league player -> same shape as a Wizards player
    if (LPC[id]) return LPC[id];
    const d = M.league_players[id]; if (!d) return null;
    return LPC[id] = { id, name: d.n, age: d.age, pos: d.pos, pos_est: d.pe, pcts: d.pcts, U_league: d.U, U_local: d.U,
      skills: Object.fromEntries(SK.map((k, i) => [k, d.sk[i]])), impact_raw: d.imp, box: { ast_pct: d.ast, bpm: d.bpm, usg: d.usg, ts: d.ts, pts36: d.pts }, zone: d.zone, league: true };
  }
  function analyse(ids) {
    const ps = ids.map(i => typeof i === "string" ? (byId[i] || lp(i)) : i); const S = k => ps.map(p => p.skills[k]); const pos = ps.map(p => p.pos_est);
    const f = { talent: ps.reduce((t, p) => t + p.impact_raw, 0) };
    f.creation = top3(S("creation"), [0.6, 0.3, 0.1]); f.playmaking = top3(S("playmaking"), [0.6, 0.3, 0.1]);
    for (const k of ["shooting", "rim_pressure", "rebounding", "perimeter_d", "ball_security"]) f[k] = mean(S(k));
    f.rim_protection = top3(S("rim_protection"), [0.7, 0.3]); f.size = mean(pos);
    const { slot, mm } = assign(ps);
    let pen = 0; const notes = [];
    if (Math.max(...S("playmaking")) < 60) { pen += 2; notes.push(["No real ball handler", -2]); }
    const sh = S("shooting").filter(x => x >= 55).length;
    if (sh < 2) { pen += 1.5 * (2 - sh); notes.push([`Only ${sh} floor spacer${sh === 1 ? "" : "s"}`, -1.5 * (2 - sh)]); }
    if (Math.max(...S("rim_protection")) < 60 && Math.max(...pos) < 4.2) { pen += 1.5; notes.push(["No rim protector", -1.5]); }
    if (f.size > 3.9) { pen += 1; notes.push(["Very big: spacing and pace risk", -1]); }
    const heavy = S("creation").filter(x => x >= 80).length;
    if (heavy > 2) { pen += 1.2 * (heavy - 2); notes.push([`${heavy} high-usage players, one ball`, -1.2 * (heavy - 2)]); }
    if (mm > 0) { pen += 2.5 * mm; notes.push(["Players out of their usual spots", -2.5 * mm]); }
    return { ids, ps, f, slot, mm, pen, notes, young: ps.filter(p => p.age <= 21).length, avgAge: mean(ps.map(p => p.age)) };
  }
  function mult(sit, opp) {
    const m = { ...M.situations[sit].m };
    for (const [k, v] of Object.entries(opp.mult || {})) m[k] = (m[k] ?? 1) * v;
    return m;
  }
  function score(a, sit, opp, dev = 0) {
    const m = mult(sit, opp); const contrib = {};
    let v = M.intercept;
    for (const k of M.lineup_feats) { contrib[k] = M.base_w[k] * (a.f[k] - M.feat_mean[k]) * (m[k] ?? 1); v += contrib[k]; }
    const devB = dev * a.young;
    return { total: v - a.pen + devB, base: v, contrib, devB };
  }
  const rot = M.wizards.filter(p => p.rot).map(p => p.id);
  let combos = null;
  function allCombos() {
    if (combos) return combos; combos = [];
    const n = rot.length;
    for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) for (let c = b + 1; c < n; c++) for (let d = c + 1; d < n; d++) for (let e = d + 1; e < n; e++)
      combos.push(analyse([rot[a], rot[b], rot[c], rot[d], rot[e]]));
    return combos;
  }
  const starters = new Set(M.starters);
  const lab = (p, U) => M.labels[U.indexOf(Math.max(...U))].name;
  const RULES = {
    best: () => true,
    big: a => a.f.size >= 3.4,
    quick: a => a.ps.filter(p => lab(p, p.U_league) === "Defensive Forward").length >= 2 && a.f.size <= 3.2,
    shooting: a => a.f.shooting >= 58 && a.f.size <= 3.4,
    small: a => a.f.size <= 2.75,
    young: a => a.avgAge <= 21,
  };
  function search(sit, opp, dev = 0) {
    const scored = allCombos().filter(a => sit !== "bench" || a.ids.filter(i => starters.has(i)).length <= 1)
      .map(a => ({ a, s: score(a, sit, opp, dev) })).sort((x, y) => y.s.total - x.s.total);
    const used = new Set(), out = {};
    for (const [k, rule] of Object.entries(RULES)) {
      const hit = scored.find(x => !used.has(x.a.ids.join()) && rule(x.a));
      if (hit) { out[k] = hit; used.add(hit.a.ids.join()); }
    }
    out.top = scored.slice(0, 5); out.all = scored.map(x => x.s.total);
    return out;
  }
  // head-to-head: Wizards five vs an opponent five
  function matchup(wIds, oIds, sit, abbr, dev = 0) {
    const a = analyse(wIds), b = analyse(oIds);
    const sa = score(a, sit, { mult: M.team_mult[abbr] || {} }, dev), sb = score(b, sit, { mult: M.team_mult.WAS || {} }, 0);
    const bySlot = x => { const o = []; x.ps.forEach((p, i) => o[x.slot[i]] = p); return o; };
    const W = bySlot(a), O = bySlot(b);
    const off = (p, s) => (p.skills.shooting + p.skills.creation + p.skills.rim_pressure) / 3;
    const def = (p, s) => s >= 3 ? (p.skills.rim_protection + p.skills.rebounding) / 2 : p.skills.perimeter_d;
    const spots = [0, 1, 2, 3, 4].map(s => ({ s, w: W[s], o: O[s], ourO: off(W[s], s) - def(O[s], s), theirO: off(O[s], s) - def(W[s], s),
      size: W[s].pos_est - O[s].pos_est, imp: W[s].impact_raw - O[s].impact_raw }));
    return { a, b, sa, sb, margin: (sa.total - sa.devB) - sb.total + sa.devB, spots };
  }
  return { analyse, score, search, matchup, byId, rot, RULES, lp };
};
if (typeof module !== "undefined") module.exports = Engine;
