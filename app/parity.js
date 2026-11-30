const M = require(process.argv[2] || "../out/model.json"); const E = require("./engine.js")(M);
let ok = 0, bad = 0, maxd = 0; const t0 = Date.now();
for (const sit of Object.keys(M.situations)) for (const o of M.opponents) {
  const js = E.search(sit, o, 0), py = M.best_lineups[`${sit}|${o.id}`];
  for (const k of Object.keys(py)) { if (k === "top") continue;
    const a = js[k], b = py[k];
    const same = a && a.a.ids.slice().sort().join() === b.ids.slice().sort().join();
    const d = a ? Math.abs(a.s.total - b.score) : 99; maxd = Math.max(maxd, same ? d : 0);
    if (same && d < 0.06) ok++; else { bad++; if (bad < 6) console.log("MISMATCH", sit, o.name, k, a && a.a.ids, a && a.s.total.toFixed(2), b.ids, b.score); }
  }
}
console.log("parity ok", ok, "bad", bad, "max score diff", maxd.toFixed(3), "ms", Date.now() - t0);
