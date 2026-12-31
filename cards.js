/* Draws the chart on each home page card from the data the tracker pages publish on this same site.
   "Since the meeting" changes use data/fomc.json and data/meetings/<meeting>.json (term premium and yield),
   or the tracker's own daily history (financial conditions, market rates). A card whose data cannot be read says so. */
(function () {
  "use strict";
  const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const get = u => fetch(u, { cache: "no-cache" }).then(r => { if (!r.ok) throw new Error(u + " " + r.status); return r; });
  const json = u => get(u).then(r => r.json());
  const page = u => get(u).then(r => r.text());
  const constData = html => JSON.parse(html.match(/const DATA\s*=\s*(\{.*?\});\s*\n/s)[1]);
  const cache = {};
  const once = (k, f) => cache[k] || (cache[k] = f());

  const has = v => typeof v === "number" && isFinite(v);
  const num = (v, d) => (v < 0 && +v.toFixed(d) !== 0 ? "−" : "") + Math.abs(v).toFixed(d);
  const signed = (v, d) => (+v.toFixed(d) > 0 ? "+" : "") + num(v, d);
  const day = s => MON[+s.slice(5, 7) - 1] + " " + +s.slice(8, 10);
  const quarter = s => s.slice(0, 4) + " Q" + (Math.floor((+s.slice(5, 7) - 1) / 3) + 1);
  const time = s => Date.UTC(+s.slice(0, 4), +s.slice(5, 7) - 1, +(s.slice(8, 10) || 1));
  const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");

  /* ---------- drawing ---------- */
  const tip = document.createElement("div");
  tip.className = "viz-tip"; tip.hidden = true; document.body.appendChild(tip);

  function head(value, note) { return `<div class="viz-head"><b>${value}</b><span>${note}</span></div>`; }
  function legend(items) {
    return `<div class="viz-legend">${items.map(i => `<span><i style="background:var(--${i.color})"></i>${esc(i.name)}</span>`).join("")}</div>`;
  }

  /* horizontal bars around a zero line: rows = [{name, value, total}] */
  function bars(rows, width, d, unit) {
    const narrow = width < 380, L = narrow ? 104 : 132, R = 6, rowH = 22, H = rows.length * rowH + 4, VW = 46;
    const lo = Math.min(0, ...rows.map(r => r.value)), hi = Math.max(0, ...rows.map(r => r.value));
    const span = hi - lo || 1;
    const x0 = L + (lo < 0 ? VW : 0), x1 = width - R - (hi > 0 ? VW : 0);
    const X = v => x0 + (v - lo) / span * (x1 - x0), zero = X(0);
    let s = `<svg width="${width}" height="${H}" role="img">`;
    rows.forEach((r, i) => {
      const y = 2 + i * rowH, a = Math.min(zero, X(r.value)), w = Math.max(Math.abs(X(r.value) - zero), 1.5);
      const fill = r.total ? "var(--ink-secondary)" : r.value >= 0 ? "var(--s-blue)" : "var(--s-orange)";
      if (i && rows[i - 1].total) s += `<line x1="0" x2="${width}" y1="${y - 1}" y2="${y - 1}" stroke="var(--rule)"/>`;
      s += `<text x="0" y="${y + 14}" class="viz-label${r.total ? " strong" : ""}">${esc(r.name)}</text>` +
        `<rect x="${a}" y="${y + 4}" width="${w}" height="13" rx="2" fill="${fill}"><title>${esc(r.name)}: ${signed(r.value, d)}${unit}</title></rect>` +
        `<text x="${r.value >= 0 ? a + w + 5 : a - 5}" y="${y + 14}" text-anchor="${r.value >= 0 ? "start" : "end"}" class="viz-label${r.total ? " strong" : ""}">${signed(r.value, d)}</text>`;
    });
    return s + `<line x1="${zero}" x2="${zero}" y1="0" y2="${H}" stroke="var(--ink-muted)"/></svg>`;
  }

  /* lines over time. opts: series [{name,color,pts:[[t,v]],dash}], recessions, ref {v,label}, xfmt, ticks, tipDate, d */
  function lines(el, o) {
    const width = Math.max(240, el.clientWidth), H = width < 380 ? 170 : 190, L = 30, R = 8, T = 8, B = 20;
    const all = o.series.flatMap(s => s.pts);
    const x0 = Math.min(...all.map(p => p[0])), x1 = Math.max(...all.map(p => p[0]));
    let lo = Math.min(0, ...all.map(p => p[1])), hi = Math.max(...all.map(p => p[1]), o.ref ? o.ref.v : -Infinity);
    if (o.zoom) { lo = Math.min(...all.map(p => p[1])); }
    const pad = (hi - lo) * 0.07 || 0.1; hi += pad; if (lo < 0 || o.zoom) lo -= pad;
    const X = t => L + (t - x0) / (x1 - x0) * (width - L - R), Y = v => T + (hi - v) / (hi - lo) * (H - T - B);
    const step = [0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50].find(s => (hi - lo) / s <= 5);
    let s = `<svg width="${width}" height="${H}" role="img">`;
    (o.recessions || []).forEach(([a, b]) => {
      const l = Math.max(X(time(a)), L), r = Math.min(X(time(b)), width - R);
      if (r > l) s += `<rect x="${l}" y="${T}" width="${Math.max(r - l, 2)}" height="${H - T - B}" fill="var(--ink-muted)" opacity="0.18"/>`;
    });
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
      const zero = Math.abs(v) < 1e-9;
      s += `<line x1="${L}" x2="${width - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(${zero ? "--ink-muted" : "--rule-soft"})"${zero ? ' stroke-width="1.4"' : ""}/>` +
        `<text x="${L - 5}" y="${Y(v) + 3.5}" text-anchor="end" class="viz-tick">${+v.toFixed(2)}</text>`;
    }
    o.ticks(x0, x1, width).forEach(([t, label]) => {
      const x = X(t), anchor = x > width - 20 ? "end" : x < L + 14 ? "start" : "middle";
      s += `<text x="${x}" y="${H - 5}" text-anchor="${anchor}" class="viz-tick">${label}</text>`;
    });
    if (o.ref) s += `<line x1="${L}" x2="${width - R}" y1="${Y(o.ref.v)}" y2="${Y(o.ref.v)}" stroke="var(--ink-muted)" stroke-dasharray="4 3"/>` +
      `<text x="${L + 4}" y="${Y(o.ref.v) - 4}" class="viz-tick halo">${o.ref.label}</text>`;
    o.series.forEach(q => {
      s += `<polyline fill="none" stroke="var(--${q.color})" stroke-width="1.8" stroke-linejoin="round"${q.dash ? ' stroke-dasharray="5 3"' : ""} points="${q.pts.map(p => X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join(" ")}"/>`;
      const [t, v] = q.pts[q.pts.length - 1];
      if (!q.dash) s += `<circle cx="${X(t)}" cy="${Y(v)}" r="3.2" fill="var(--${q.color})" stroke="var(--surface-card)" stroke-width="1.5"/>`;
    });
    s += `<line class="viz-cross" y1="${T}" y2="${H - B}" stroke="var(--ink-muted)" visibility="hidden"/></svg>`;
    el.innerHTML = s;
    const svg = el.firstChild, cross = svg.querySelector(".viz-cross");
    const dates = [...new Set(all.map(p => p[0]))].sort((a, b) => a - b);
    svg.addEventListener("pointermove", e => {
      const px = e.clientX - svg.getBoundingClientRect().left;
      const t = dates.reduce((a, b) => Math.abs(X(b) - px) < Math.abs(X(a) - px) ? b : a);
      cross.setAttribute("x1", X(t)); cross.setAttribute("x2", X(t)); cross.setAttribute("visibility", "visible");
      tip.innerHTML = `<b>${o.tipDate(t)}</b>` + o.series.map(q => {
        const p = q.pts.find(p => p[0] === t);
        return p ? `<div><i style="background:var(--${q.color})"></i>${esc(q.name)} ${num(p[1], o.d)}${o.unit || ""}</div>` : "";
      }).join("");
      tip.hidden = false;
      tip.style.left = Math.min(e.clientX + 12, window.innerWidth - tip.offsetWidth - 8) + "px";
      tip.style.top = (e.clientY + 12) + "px";
    });
    svg.addEventListener("pointerleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
  }

  const yearTicks = (x0, x1, width) => {
    const a = new Date(x0).getUTCFullYear(), b = new Date(x1).getUTCFullYear();
    const step = [1, 2, 5, 10, 20].find(s => (b - a) / s <= (width < 380 ? 4 : 7));
    const out = [];
    for (let y = Math.ceil(a / step) * step; y <= b; y += step) if (Date.UTC(y, 0, 1) >= x0) out.push([Date.UTC(y, 0, 1), y]);
    return out;
  };

  /* ---------- the last meeting ---------- */
  const meeting = () => once("meeting", async () => {
    const fomc = await json("data/fomc.json");
    const today = new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York" }).format(new Date());
    return fomc.meetings.filter(m => m.date <= today).map(m => m.date);
  });
  const recessions = () => once("rec", () => page("/equilibrium_rate/").then(constData));

  /* ---------- one function per card; each returns a function that (re)draws into el ---------- */
  const CARDS = {
    async yield() {
      const [past, summary] = await Promise.all([meeting(), json("/termprem/summary.json")]);
      const M = Object.fromEntries(summary.measures.map(m => [m.id, m]));
      const y = M.yield_10y, p = M.tp10_discounted_var;
      let base = null, date = null;
      for (let i = past.length - 1; i >= 0 && !base; i--) {
        try { const f = await json(`data/meetings/${past[i]}.json`); if (has(f.measures.yield_10y) && has(f.measures.tp10_discounted_var)) { base = f.measures; date = past[i]; } } catch (e) {}
      }
      if (!base) throw new Error("no meeting file");
      const dy = y.value - base.yield_10y, dp = p.value - base.tp10_discounted_var;
      const rows = [{ name: "10-year yield", value: dy, total: true }, { name: "Expected rates", value: dy - dp }, { name: "Term premium", value: dp }];
      return el => {
        el.innerHTML = head(num(y.value, 2) + "%", `10-year yield, ${day(y.data_through)} · term premium ${num(p.value, 2)}%`) +
          `<div class="viz-sub">Change since the ${day(date)} FOMC meeting, percentage points</div>` + bars(rows, el.clientWidth, 2, " point");
      };
    },

    async fci() {
      const [past, d] = await Promise.all([meeting(), json("/fcig/data.json")]);
      const last = d.daily[d.daily.length - 1], m = past[past.length - 1];
      const base = d.daily.filter(r => r[0] <= m).pop();
      const names = ["Fed funds rate", "10-year Treasury", "Mortgage rate", "BBB yield", "Stock market", "House prices", "Dollar"];
      const rows = [{ name: "FCI-G", value: last[1] - base[1], total: true }]
        .concat(names.map((n, i) => ({ name: n, value: last[i + 2] - base[i + 2] })));
      return el => {
        el.innerHTML = head(num(last[1], 2), `FCI-G, ${day(last[0])} · ${last[1] < 0 ? "supports" : "slows"} growth`) +
          `<div class="viz-sub">Change since the ${day(m)} meeting; positive is tighter</div>` + bars(rows, el.clientWidth, 2, "");
      };
    },

    async policy() {
      const [past, html] = await Promise.all([meeting(), page("/monetary_policy_surprises/")]);
      const node = new DOMParser().parseFromString(html, "text/html").getElementById("data-payload");
      const ois = JSON.parse(node.textContent).tab_expectations.ois;
      const dates = Object.keys(ois.curves).sort(), now = dates[dates.length - 1], m = past[past.length - 1];
      const then = dates.filter(d => d <= m).pop();
      /* both curves on calendar months: entry k is the rate k months after the month of the curve's date */
      const path = d => ois.curves[d].slice(0, 25).map((v, k) => [Date.UTC(+d.slice(0, 4), +d.slice(5, 7) - 1 + k, 1), v * ois.unit]).filter(p => has(p[1]));
      const a = path(now), b = path(then);
      const series = [{ name: day(now), color: "s-blue", pts: a }, { name: "At " + day(then) + " meeting", color: "ink-muted", pts: b, dash: true }];
      const label = t => MON[new Date(t).getUTCMonth()] + " " + new Date(t).getUTCFullYear();
      return el => {
        el.innerHTML = head(num(a[12][1], 2) + "%", "market rate one year ahead, from swaps") + legend(series) + '<div class="viz-plot"></div>';
        lines(el.querySelector(".viz-plot"), { series, zoom: true, d: 2, unit: "%", tipDate: label,
          ticks: (x0, x1) => { const out = []; for (let y = new Date(x0).getUTCFullYear(); y <= new Date(x1).getUTCFullYear() + 1; y++) for (const mo of [0, 6]) { const t = Date.UTC(y, mo, 1); if (t >= x0 && t <= x1) out.push([t, MON[mo] + " ’" + String(y).slice(2)]); } return out; } });
      };
    },

    async inflation() {
      const [d, summary] = await Promise.all([json("/inflation_forecast/data/nowcast.json"), json("/inflation_forecast/data/summary.json")]);
      const month = d.pce_months[0], name = MON[+month.slice(5, 7) - 1];
      /* core leaves out food and energy, so each remaining group's share of the core change is rescaled by core's spending share */
      const groups = d.components[month].groups.filter(g => g.group !== "Food" && g.group !== "Energy");
      const share = groups.reduce((s, g) => s + g.spend_share, 0) / 100;
      const parts = groups.map(g => ({ name: g.group, value: g.bp_headline / 100 / share }));
      const M = Object.fromEntries(summary.measures.map(m => [m.id + "|" + m.target_period, m]));
      const published = summary.measures.find(m => m.id === "core_pce_12m");
      const now12 = M["core_pce_12m_nowcast|" + month];
      const rows = [{ name: "Core PCE", value: parts.reduce((s, p) => s + p.value, 0), total: true }].concat(parts);
      return el => {
        el.innerHTML = head(num(now12.value, 1) + "%", `core PCE, 12 months to ${name}, nowcast · published to ${MON[+published.target_period.slice(5, 7) - 1]}: ${num(published.value, 1)}%`) +
          `<div class="viz-sub">The ${name} one-month change (not annualized), by source, percentage points</div>` + bars(rows, el.clientWidth, 2, " point");
      };
    },

    async gdp() {
      const text = await page("/gdpnow-replication/data/history.csv");
      const [header, ...body] = text.trim().split("\n").map(l => l.split(","));
      const all = body.map(r => Object.fromEntries(header.map((h, i) => [h, r[i]]))).sort((a, b) => a.asof < b.asof ? -1 : 1);
      const L = all[all.length - 1];
      const groups = [["Consumer spending", ["CTG", "CS"]], ["Business investment", ["FNE", "FNP", "FNS"]], ["Housing", ["FR"]],
        ["Government", ["GF", "GS"]], ["Net exports", ["XM", "XS", "MM", "MS"]], ["Inventories", ["V"]]];
      const rows = [{ name: "Real GDP", value: +L.nowcast, total: true }]
        .concat(groups.map(([n, k]) => ({ name: n, value: k.reduce((s, c) => s + +L["c_" + c], 0) })));
      const q = L.quarter.slice(0, 4) + " " + L.quarter.slice(4);
      return el => {
        el.innerHTML = head(num(+L.nowcast, 1) + "%", `${q} nowcast, annual rate · ${day(L.asof)}`) +
          `<div class="viz-sub">Contributions to growth, percentage points</div>` + bars(rows, el.clientWidth, 1, " point");
      };
    },

    async gaps() {
      const d = await once("ru", () => page("/resource_utilization/").then(constData));
      const rec = (await recessions()).recessions;
      const pts = k => d.dates.map((t, i) => [time(t), d[k][i]]).filter(p => has(p[1]) && p[0] >= Date.UTC(1985, 0, 1));
      const series = [{ name: "CBO", color: "ink-muted", pts: pts("cbo") }, { name: "Unobserved components", color: "s-blue", pts: pts("uc") },
        { name: "Production function", color: "s-orange", pts: pts("pf") }, { name: "Beveridge-Nelson", color: "s-aqua", pts: pts("bn") }];
      const v = series[1].pts[series[1].pts.length - 1];
      return el => {
        el.innerHTML = head(signed(v[1], 1) + "%", `output gap (unobserved components), ${quarter(d.as_of)}`) + legend(series) + '<div class="viz-plot"></div>';
        lines(el.querySelector(".viz-plot"), { series, recessions: rec, ticks: yearTicks, d: 1, unit: "%", tipDate: t => quarter(new Date(t).toISOString()) });
      };
    },

    async rstar() {
      const d = await recessions();
      const pts = k => d.dates.map((t, i) => [time(t), d[k][i]]).filter(p => has(p[1]) && p[0] >= Date.UTC(1985, 0, 1));
      const series = [{ name: "Unobserved components", color: "s-blue", pts: pts("domestic") },
        { name: "Holston-Laubach-Williams", color: "s-orange", pts: pts("lw") }, { name: "TIPS 5y5y", color: "s-aqua", pts: pts("tips") }];
      const v = series[0].pts[series[0].pts.length - 1];
      return el => {
        el.innerHTML = head(num(v[1], 1) + "%", `r*, unobserved components, ${quarter(new Date(v[0]).toISOString())}`) + legend(series) + '<div class="viz-plot"></div>';
        lines(el.querySelector(".viz-plot"), { series, recessions: d.recessions, ticks: yearTicks, d: 1, unit: "%", tipDate: t => quarter(new Date(t).toISOString()) });
      };
    },

    async risk() {
      const d = await once("ru", () => page("/resource_utilization/").then(constData));
      const rec = (await recessions()).recessions;
      const pts = d.risk_dates.map((t, i) => [time(t), d.risk_prob_nocredit_h4[i]]).filter(p => has(p[1]) && p[0] >= Date.UTC(1985, 0, 1)).map(p => [p[0], p[1] * 100]);
      const series = [{ name: "Probability", color: "s-blue", pts }];
      return el => {
        el.innerHTML = head(num(pts[pts.length - 1][1], 0) + "%", "chance of a sharp rise in unemployment within a year") + '<div class="viz-sub">Dashed line: the typical chance, 20%</div><div class="viz-plot"></div>';
        lines(el.querySelector(".viz-plot"), { series, recessions: rec, ticks: yearTicks, ref: { v: 20, label: "" }, d: 0, unit: "%", tipDate: t => quarter(new Date(t).toISOString()) });
      };
    }
  };

  const drawn = [];
  document.querySelectorAll("[data-card]").forEach(async el => {
    try {
      const draw = await CARDS[el.dataset.card]();
      draw(el); drawn.push([el, draw, el.clientWidth]);
    } catch (e) {
      el.innerHTML = '<div class="viz-sub">Chart unavailable just now. Open the tracker for the latest.</div>';
    }
  });
  let timer;
  window.addEventListener("resize", () => {
    clearTimeout(timer);
    timer = setTimeout(() => drawn.forEach(d => { if (d[0].clientWidth !== d[2]) { d[2] = d[0].clientWidth; d[1](d[0]); } }), 150);
  });
})();
