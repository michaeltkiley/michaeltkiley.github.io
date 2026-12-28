/* Fills the home page's "Since the last FOMC meeting" tables. "This year" and "next year" follow the calendar (New York time);
   for a month or two after New Year a line under the tables reports how the year just ended came out. Reads each tracker's
   published summary.json and the core PCE Phillips curve file from this same site,
   data/fomc.json (meeting dates and FOMC projections) and data/meetings/<last meeting>.json (readings on the meeting day).
   Anything that cannot be read shows as a dash. */
(function () {
  "use strict";
  const SUMMARIES = ["/termprem/summary.json", "/fcig/summary.json", "/gdpnow-replication/data/summary.json",
    "/inflation_forecast/data/summary.json", "/resource_utilization/summary.json"];
  const EXPECTATIONS = "/monetary_policy_surprises/";
  const CORE_PCE_MODELS = "/inflation_forecast/data/core_pce_pc.json";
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

  /* The market-implied rate for December of each year asked for, now and at the close of `meeting`, from the data the
     expectations page embeds. Fed funds futures where they reach that far (history.ff_paths[date] = [first month, [rate for that
     month and each one after]]); beyond them the swap curve (ois.curves[date] = [rate k months ahead, in ois.unit]). */
  async function expectedRates(years, meeting) {
    try {
      const html = await (await get(EXPECTATIONS)).text();
      const node = new DOMParser().parseFromString(html, "text/html").getElementById("data-payload");
      const tab = JSON.parse(node.textContent).tab_expectations;
      const ahead = (year, date) => (year - Number(date.slice(0, 4))) * 12 + 12 - Number(date.slice(5, 7));
      const sources = [
        { basis: "Futures: December average of effective rate", dates: tab.history.dates, at: (year, date) => {
          const [start, rates] = tab.history.ff_paths[date];
          return rates[ahead(year, start)];
        } },
        tab.ois && { basis: "Swaps: December, effective rate", dates: Object.keys(tab.ois.curves).sort(), at: (year, date) => {
          const v = tab.ois.curves[date][ahead(year, date)];
          return has(v) ? v * tab.ois.unit : undefined;
        } }
      ].filter(Boolean);
      return years.map(year => {
        for (const source of sources) {
          const latest = source.dates[source.dates.length - 1];
          const now = source.at(year, latest);
          if (!has(now)) continue;
          const base = source.dates.filter(d => d <= meeting).pop();
          return { now, then: base ? source.at(year, base) : null, date: latest, basis: source.basis };
        }
        return {};
      });
    } catch (e) {
      return years.map(() => ({}));
    }
  }

  async function main() {
    const fomc = await json("data/fomc.json");
    if (!fomc) return;
    const today = new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York" }).format(new Date());
    const past = fomc.meetings.filter(m => m.date <= today);
    const last = past[past.length - 1];
    const next = fomc.meetings.find(m => m.date > today);
    const sep = fomc.projections, y = Number(today.slice(0, 4)), ny = y + 1;
    const median = (table, year) => table && has(table[year]) ? table[year] : null;
    set("meetings", "Last meeting " + last.label + (next ? " · Next " + next.label : ""));
    set("since-head", "Since " + day(last.date));
    set("this-note", "data, markets and models against the FOMC’s " + sep.release_month + " projections");
    set("this-year", String(y));
    set("next-year", String(ny));

    const [base, rates, curves, ...files] = await Promise.all(
      [json("data/meetings/" + last.date + ".json"), expectedRates([y, ny], last.date), json(CORE_PCE_MODELS), ...SUMMARIES.map(json)]);
    const [thisRate, nextRate] = rates;
    const m = {}, all = {};
    files.forEach(f => f && f.measures.forEach(x => { m[x.id] = x; all[x.id + " " + x.target_period] = x; }));
    const then = (base && base.measures) || {};
    const value = id => m[id] ? m[id].value : null;
    const forQuarter = (id, target) => all[id + " " + target] ? all[id + " " + target].value : null;
    const q4 = year => year + "Q4";
    const models = year => curves && curves.years[year];
    // the past error quoted is for forecasts of the following year, so it goes only on those
    const test = curves && curves.backtest.find(b => b.horizon === "next year" && b.model === "average");
    const pastError = test ? "; past error about " + test.rmse.toFixed(1) + " point" : "";
    const method = v => "Average of 6 Phillips curves, " + v.low.toFixed(1) + "–" + v.high.toFixed(1);
    const quantile = "Median, quantile model excluding credit";

    // markets
    set("exp-now", pct(nextRate.now, 2));
    set("exp-chg", change(nextRate.now, nextRate.then));
    set("exp-label", "Market-implied, end-" + ny);
    [["y10", "yield_10y"], ["tp", "tp10_discounted_var"]].forEach(([k, id]) => {
      set(k + "-now", pct(value(id), 2));
      set(k + "-chg", change(value(id), then[id]));
    });
    set("fci-now", has(value("fcig_3yr")) ? fixed(value("fcig_3yr"), 2) : "—");
    set("fci-chg", change(value("fcig_3yr"), then.fcig_3yr));
    const through = [["Yields", "yield_10y"], ["FCI-G", "fcig_3yr"]]
      .filter(([, id]) => m[id]).map(([label, id]) => label + " through " + day(m[id].data_through));
    if (nextRate.date) through.unshift("Rate expectations " + day(nextRate.date));
    set("markets-asof", through.join(" · "));

    // this year
    const lo = value("policy_rate_lower"), hi = value("policy_rate_upper");
    if (has(lo) && has(hi)) {
      // the range before the decision: as saved that evening (FRED dates a new range from the next day), unless fomc.json gives it
      const prev = last.previous_range ? last.previous_range[1] : then.policy_rate_upper;
      const moved = has(prev) ? (hi > prev ? "Raised " : hi < prev ? "Lowered " : "Unchanged ") + day(last.date) : "";
      set("ffr-latest", lo.toFixed(2) + "–" + pct(hi, 2), moved);
    }
    set("ffr-est", pct(thisRate.now, 2), has(thisRate.now) ? thisRate.basis : "");
    set("ffr-sep", pct(median(sep.policy_rate, y)));

    const core = m.core_pce_12m;
    if (core) set("core-latest", pct(core.value), "12m to " + month(core.target_period) +
      (core.previous ? " · " + month(core.previous.period) + " " + fixed(core.previous.value, 1) : ""));
    // the monthly nowcast covers the year once it reaches December; until then, the Phillips curves
    const coreNowcast = forQuarter("core_pce_q4q4_nowcast", q4(y));
    if (has(coreNowcast)) set("core-est", pct(coreNowcast), "Nowcast");
    else if (models(y)) set("core-est", pct(models(y).average), method(models(y)));
    set("core-sep", pct(median(sep.core_pce, y)));

    const gdp = m.gdp_published;
    const quarterly = m.gdp_nowcast;
    if (gdp) set("gdp-latest", pct(gdp.value), "Q" + gdp.target_period.slice(-1) + ", annual rate" +
      (quarterly && quarterly.target_period > gdp.target_period ?
        " · Q" + quarterly.target_period.slice(-1) + " nowcast " + fixed(quarterly.value, 1) : ""));
    const growth = forQuarter("gdp_q4q4_nowcast", q4(y));
    if (has(growth)) set("gdp-est", pct(growth), has(then.gdp_q4q4_nowcast) && last.date.startsWith(String(y)) ?
      fixed(then.gdp_q4q4_nowcast, 1) + " at meeting" : "Nowcast");
    set("gdp-sep", pct(median(sep.gdp, y)));

    const u = m.unemployment_rate;
    if (u) set("u-latest", pct(u.value), month(u.target_period) +
      (u.previous ? " · " + month(u.previous.period) + " " + fixed(u.previous.value, 1) : ""));
    const uq = m.unemployment_rate_quarter;
    if (uq && uq.target_period === q4(y)) set("u-est", pct(uq.value, 2), uq.months_in_quarter < 3 ? "Actual, " + uq.months_in_quarter + " of 3 months" : "Actual");
    else if (m["unrate_p50_q4_" + y]) set("u-est", pct(value("unrate_p50_q4_" + y)), quantile);
    set("u-sep", pct(median(sep.unemployment, y)));

    // next year
    set("ffr2-model", pct(nextRate.now, 2), has(nextRate.now) ? nextRate.basis : "");
    set("ffr2-sep", pct(median(sep.policy_rate, ny)));
    if (models(ny)) set("core2-model", pct(models(ny).average), method(models(ny)) + pastError);
    set("core2-sep", pct(median(sep.core_pce, ny)));
    const ahead = m.unrate_p50_1yr_nocredit;
    const u2 = m["unrate_p50_q4_" + ny] || (ahead && ahead.target_period === q4(ny) ? ahead : null);
    if (u2) set("u2-model", pct(u2.value), quantile);
    set("u2-sep", pct(median(sep.unemployment, ny)));

    // the year just ended, until the March projections replace the ones made during it
    if (sep.released < y + "-03") {
      const p = y - 1;
      const outcome = (label, published, nowcast, table, partial = "nowcast") => {
        const known = has(published), v = known ? published : nowcast;
        if (!has(v) || !has(median(table, p))) return null;
        return label + " " + pct(v) + (known ? "" : " (" + partial + ")") + " vs " + pct(median(table, p));
      };
      const parts = [
        outcome("core PCE", forQuarter("core_pce_q4q4", q4(p)), forQuarter("core_pce_q4q4_nowcast", q4(p)), sep.core_pce),
        outcome("GDP", forQuarter("gdp_q4q4_published", q4(p)), forQuarter("gdp_q4q4_nowcast", q4(p)), sep.gdp),
        outcome("unemployment", forQuarter("unemployment_rate_q4", q4(p)), forQuarter("unemployment_rate_quarter", q4(p)), sep.unemployment, "so far")
      ].filter(Boolean);
      if (parts.length) {
        set("last-year", "How " + p + " came out, against the FOMC’s " + sep.release_month + " median: " + parts.join(" · "));
        document.getElementById("last-year").hidden = false;
      }
    }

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
