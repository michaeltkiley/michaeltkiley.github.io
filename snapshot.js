/* Fills the home page's "Since the last FOMC meeting" tables. Reads each tracker's published summary.json from this same site,
   data/fomc.json (meeting dates and FOMC projections) and data/meetings/<last meeting>.json (readings on the meeting day).
   Anything that cannot be read shows as a dash. */
(function () {
  "use strict";
  const SUMMARIES = ["/termprem/summary.json", "/fcig/summary.json", "/gdpnow-replication/data/summary.json",
    "/inflation_forecast/data/summary.json", "/resource_utilization/summary.json"];
  const EXPECTATIONS = "/monetary_policy_surprises/";
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

  const get = url => fetch(url, { cache: "no-cache" }).then(r => { if (!r.ok) throw new Error(url + " " + r.status); return r; });
  const json = url => get(url).then(r => r.json()).catch(() => null);

  const has = v => typeof v === "number" && isFinite(v);
  const fixed = (v, d) => (v < 0 && Number(v.toFixed(d)) !== 0 ? "−" : "") + Math.abs(v).toFixed(d);
  const pct = (v, d = 1) => has(v) ? fixed(v, d) + "%" : "—";
  const change = (now, then) => {
    if (!has(now) || !has(then)) return "—";
    const d = Number((now - then).toFixed(2));
    return (d > 0 ? "+" : "") + fixed(d, 2);
  };
  const month = p => p ? MONTHS[Number(p.slice(5, 7)) - 1] : "";
  const day = d => d ? MONTHS[Number(d.slice(5, 7)) - 1] + " " + Number(d.slice(8, 10)) : "";

  function set(id, text, note) {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text;
    if (note) {
      const small = document.createElement("small");
      small.textContent = note;
      el.appendChild(small);
    }
  }

  /* market-implied federal funds rate for December of `year`, now and at the close of `meeting`, from the data the
     expectations page embeds: history.ff_paths[date] = [first month, [rate for that month and each one after]] */
  async function expectedRate(year, meeting) {
    try {
      const html = await (await get(EXPECTATIONS)).text();
      const node = new DOMParser().parseFromString(html, "text/html").getElementById("data-payload");
      const history = JSON.parse(node.textContent).tab_expectations.history;
      const at = date => {
        const [start, rates] = history.ff_paths[date];
        const k = (year - Number(start.slice(0, 4))) * 12 + 12 - Number(start.slice(5, 7));
        return rates[k];
      };
      const latest = history.dates[history.dates.length - 1];
      const base = history.dates.filter(d => d <= meeting).pop();
      return { now: at(latest), then: base ? at(base) : null, date: latest };
    } catch (e) {
      return {};
    }
  }

  async function main() {
    const fomc = await json("data/fomc.json");
    if (!fomc) return;
    const today = new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York" }).format(new Date());
    const past = fomc.meetings.filter(m => m.date <= today);
    const last = past[past.length - 1];
    const next = fomc.meetings.find(m => m.date > today);
    const sep = fomc.projections, y = sep.this_year, ny = sep.next_year;
    set("meetings", "Last meeting " + last.label + (next ? " · Next " + next.label : ""));
    set("since-head", "Since " + day(last.date));
    set("this-note", "data against the FOMC’s " + sep.release_month + " projections");
    set("this-head", y + " estimate");
    set("next-year", String(ny));

    const [base, expected, ...files] = await Promise.all(
      [json("data/meetings/" + last.date + ".json"), expectedRate(ny, last.date), ...SUMMARIES.map(json)]);
    const m = {};
    files.forEach(f => f && f.measures.forEach(x => { m[x.id] = x; }));
    const then = (base && base.measures) || {};
    const value = id => m[id] ? m[id].value : null;
    const forYear = (id, target) => m[id] && m[id].target_period === target ? m[id].value : null;

    // markets
    set("exp-now", pct(expected.now, 2));
    set("exp-chg", change(expected.now, expected.then));
    set("exp-label", "Market-implied, end-" + ny);
    [["y10", "yield_10y"], ["tp", "tp10_discounted_var"]].forEach(([k, id]) => {
      set(k + "-now", pct(value(id), 2));
      set(k + "-chg", change(value(id), then[id]));
    });
    set("fci-now", has(value("fcig_3yr")) ? fixed(value("fcig_3yr"), 2) : "—");
    set("fci-chg", change(value("fcig_3yr"), then.fcig_3yr));
    const through = [["Yields", "yield_10y"], ["FCI-G", "fcig_3yr"]]
      .filter(([, id]) => m[id]).map(([label, id]) => label + " through " + day(m[id].data_through));
    if (expected.date) through.unshift("Rate expectations " + day(expected.date));
    set("markets-asof", through.join(" · "));

    // this year
    const lo = value("policy_rate_lower"), hi = value("policy_rate_upper");
    if (has(lo) && has(hi)) {
      // the range before the decision: as saved that evening (FRED dates a new range from the next day), unless fomc.json gives it
      const prev = last.previous_range ? last.previous_range[1] : then.policy_rate_upper;
      const moved = has(prev) ? (hi > prev ? "Raised " : hi < prev ? "Lowered " : "Unchanged ") + day(last.date) : "";
      set("ffr-latest", lo.toFixed(2) + "–" + pct(hi, 2), moved);
      set("ffr-est", pct((lo + hi) / 2), "Current midpoint");
    }
    set("ffr-sep", pct(sep.policy_rate[y]));

    const core = m.core_pce_12m;
    if (core) set("core-latest", pct(core.value), "12m to " + month(core.target_period) +
      (core.previous ? " · " + month(core.previous.period) + " " + fixed(core.previous.value, 1) : ""));
    set("core-est", pct(forYear("core_pce_q4q4_nowcast", y + "Q4")));
    set("core-sep", pct(sep.core_pce[y]));

    const gdp = m.gdp_published;
    if (gdp) set("gdp-latest", pct(gdp.value), "Q" + gdp.target_period.slice(-1) + ", annual rate");
    const growth = forYear("gdp_q4q4_nowcast", y + "Q4");
    set("gdp-est", pct(growth), has(growth) && has(then.gdp_q4q4_nowcast) ? fixed(then.gdp_q4q4_nowcast, 1) + " at meeting" : "");
    set("gdp-sep", pct(sep.gdp[y]));

    const u = m.unemployment_rate;
    if (u) set("u-latest", pct(u.value), month(u.target_period) +
      (u.previous ? " · " + month(u.previous.period) + " " + fixed(u.previous.value, 1) : ""));
    const uq = m.unemployment_rate_quarter;
    if (uq && uq.target_period === y + "Q4") set("u-est", pct(uq.value, 2), uq.months_in_quarter < 3 ? uq.months_in_quarter + " of 3 months" : "");
    set("u-sep", pct(sep.unemployment[y]));

    // next year
    set("ffr2-model", pct(expected.now, 2), "Market");
    set("ffr2-sep", pct(sep.policy_rate[ny]));
    const med = m.unrate_p50_1yr_nocredit;
    if (med) set("u2-model", pct(med.value), "Model median, " + med.target_period.slice(0, 4) + " Q" + med.target_period.slice(-1));
    set("u2-sep", pct(sep.unemployment[ny]));

    const risk = m.prob_sharp_rise_1yr_nocredit;
    if (risk) {
      const p = v => Math.round(100 * v) + "%";
      set("risk-now", p(risk.value));
      set("risk-note", (risk.previous ? "A year earlier: " + p(risk.previous.value) + " · " : "") + "typical: 20% · “sharp” is a rise of " +
        risk.threshold_pp.toFixed(2) + " point or more, a recession warning sign");
    }
    if (files.some(f => !f)) set("unavailable", "Some readings are temporarily unavailable; see the trackers below.");
  }
  main();
})();
