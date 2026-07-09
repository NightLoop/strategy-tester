/* strategy-tester report runtime: theme, tabs, uPlot charts. */
"use strict";

(function () {
  var DATA = JSON.parse(document.getElementById("report-data").textContent);
  var charts = []; // live uPlot instances with their rebuild closures

  /* ---------------------------------------------------------------- theme */
  var rootEl = document.documentElement;
  var saved = null;
  try { saved = localStorage.getItem("st-theme"); } catch (e) { /* file:// may block */ }
  if (saved === "light" || saved === "dark") rootEl.dataset.theme = saved;

  function effectiveTheme() {
    if (rootEl.dataset.theme) return rootEl.dataset.theme;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  document.getElementById("theme-toggle").addEventListener("click", function () {
    var next = effectiveTheme() === "dark" ? "light" : "dark";
    rootEl.dataset.theme = next;
    try { localStorage.setItem("st-theme", next); } catch (e) { /* ignore */ }
    rebuildAllCharts();
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", function () {
    if (!rootEl.dataset.theme) rebuildAllCharts();
  });

  function cssVar(name) {
    return getComputedStyle(rootEl).getPropertyValue(name).trim();
  }
  function seriesColor(slot) {
    return slot === "bench" ? cssVar("--bench") : cssVar("--s" + (slot + 1));
  }
  function hexToRgba(hex, alpha) {
    var m = /^#?([0-9a-f]{6})$/i.exec(hex.trim());
    if (!m) return hex;
    var n = parseInt(m[1], 16);
    return "rgba(" + (n >> 16) + "," + ((n >> 8) & 255) + "," + (n & 255) + "," + alpha + ")";
  }

  /* ----------------------------------------------------------------- tabs */
  document.querySelectorAll(".tabs").forEach(function (tabs) {
    tabs.querySelectorAll("button").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var scope = tabs.parentElement;
        tabs.querySelectorAll("button").forEach(function (b) { b.classList.toggle("active", b === btn); });
        scope.querySelectorAll(":scope > .tabpanel").forEach(function (p) {
          p.classList.toggle("active", p.dataset.tab === btn.dataset.tab);
        });
      });
    });
  });

  /* ------------------------------------------------------------- formatting */
  function fmtDate(ts, withTime) {
    var d = new Date(ts * 1000);
    var s = d.getUTCFullYear() + "-" + pad(d.getUTCMonth() + 1) + "-" + pad(d.getUTCDate());
    if (withTime) s += " " + pad(d.getUTCHours()) + ":" + pad(d.getUTCMinutes());
    return s;
  }
  function pad(n) { return (n < 10 ? "0" : "") + n; }
  function fmtEquity(v) {
    if (v == null || !isFinite(v)) return "—";
    if (Math.abs(v) >= 1000) return v.toLocaleString("en-US", { maximumFractionDigits: 0 });
    return v.toFixed(1);
  }
  function fmtPct(v) {
    if (v == null || !isFinite(v)) return "—";
    return v.toFixed(1) + "%";
  }

  /* ------------------------------------------------------------- plugins */
  function periodsPlugin(periods, withLabels) {
    function draw(u) {
      var ctx = u.ctx;
      var b = u.bbox;
      var dpr = window.devicePixelRatio || 1;
      var wash = cssVar("--wash");
      var line = cssVar("--baseline");
      var label = cssVar("--muted");
      ctx.save();
      ctx.beginPath();
      ctx.rect(b.left, b.top, b.width, b.height);
      ctx.clip();
      for (var i = 0; i < periods.length; i++) {
        var p = periods[i];
        var x0 = u.valToPos(p.startTs, "x", true);
        var x1 = u.valToPos(p.endTs, "x", true);
        x0 = Math.max(x0, b.left);
        x1 = Math.min(x1, b.left + b.width);
        if (x1 - x0 <= 0) continue;
        if (i % 2 === 1) {
          ctx.fillStyle = wash;
          ctx.fillRect(x0, b.top, x1 - x0, b.height);
        }
        if (i > 0 && x0 > b.left) {
          ctx.strokeStyle = line;
          ctx.lineWidth = 1 * dpr;
          ctx.beginPath();
          ctx.moveTo(x0, b.top);
          ctx.lineTo(x0, b.top + b.height);
          ctx.stroke();
        }
        if (withLabels && x1 - x0 > 60 * dpr) {
          ctx.fillStyle = label;
          ctx.font = 600 + " " + 10.5 * dpr + "px system-ui, sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          ctx.fillText(p.name.toUpperCase(), (x0 + x1) / 2, b.top + 6 * dpr);
        }
      }
      ctx.restore();
    }
    return { hooks: { drawClear: draw } };
  }

  function tooltipPlugin(cfg) {
    /* The chart mount is a `.chart` div with position:relative; the tooltip
       is appended there so absolute coords are relative to the mount. */
    var tt;
    function init(u) {
      tt = document.createElement("div");
      tt.className = "u-tooltip";
      u.root.parentElement.appendChild(tt);
    }
    function setCursor(u) {
      var idx = u.cursor.idx;
      if (idx == null || u.cursor.left < 0) { tt.style.display = "none"; return; }
      while (tt.firstChild) tt.removeChild(tt.firstChild);
      var dateEl = document.createElement("div");
      dateEl.className = "tt-date";
      dateEl.textContent = fmtDate(u.data[0][idx], cfg.withTime);
      tt.appendChild(dateEl);
      var any = false;
      for (var s = 1; s < u.series.length; s++) {
        if (!u.series[s].show) continue;
        var v = u.data[s][idx];
        if (v == null) continue;
        any = true;
        var row = document.createElement("div");
        row.className = "tt-row";
        var key = document.createElement("span");
        key.className = "tt-key";
        key.style.background = u.series[s].stroke();
        var name = document.createElement("span");
        name.className = "tt-name";
        name.textContent = u.series[s].label;
        var val = document.createElement("span");
        val.className = "tt-val";
        val.textContent = cfg.fmt(v);
        row.appendChild(key); row.appendChild(name); row.appendChild(val);
        tt.appendChild(row);
      }
      if (!any) { tt.style.display = "none"; return; }
      tt.style.display = "block";
      var wrap = u.root.parentElement;
      var overRect = u.over.getBoundingClientRect();
      var wrapRect = wrap.getBoundingClientRect();
      var baseX = overRect.left - wrapRect.left;
      var baseY = overRect.top - wrapRect.top;
      var x = baseX + u.cursor.left + 14;
      var y = baseY + Math.max(u.cursor.top - 10, 0);
      if (x + tt.offsetWidth > wrap.clientWidth - 4) {
        x = baseX + u.cursor.left - tt.offsetWidth - 14;
      }
      y = Math.min(y, wrap.clientHeight - tt.offsetHeight - 4);
      tt.style.left = Math.max(x, 0) + "px";
      tt.style.top = Math.max(y, 0) + "px";
    }
    return { hooks: { init: init, setCursor: setCursor } };
  }

  /* --------------------------------------------------------------- charts */
  function axisFont() { return "11px system-ui, sans-serif"; }

  function makeChart(mount, ds, kind, state) {
    var muted = cssVar("--muted");
    var grid = cssVar("--grid");
    var surface = cssVar("--surface");
    var isEq = kind === "eq";

    var series = [{}];
    ds.series.forEach(function (s, i) {
      var color = seriesColor(s.slot);
      series.push({
        label: s.label,
        stroke: color,
        width: 2,
        show: state.show[i],
        points: { show: false },
        fill: isEq ? undefined : hexToRgba(color, 0.10),
      });
    });

    var yScale = isEq && state.log
      ? { distr: 3, log: 10 }
      : {};

    var opts = {
      width: Math.max(mount.clientWidth, 280),
      height: isEq ? 400 : 240,
      tzDate: function (ts) { return uPlot.tzDate(new Date(ts * 1000), "Etc/UTC"); },
      series: series,
      scales: { x: { time: true }, y: yScale },
      legend: { show: false },
      padding: [14, 12, 0, 0],
      cursor: {
        y: false,
        points: {
          size: 8,
          width: 2,
          stroke: function () { return surface; },
          fill: function (u, sidx) { return u.series[sidx].stroke(); },
        },
      },
      axes: [
        {
          stroke: muted,
          font: axisFont(),
          grid: { show: false },
          ticks: { show: false },
        },
        {
          stroke: muted,
          font: axisFont(),
          size: 58,
          grid: { stroke: grid, width: 1 },
          ticks: { show: false },
          values: function (u, vals) {
            return vals.map(function (v) {
              if (v == null) return null; // unlabeled minor splits (log scale)
              return isEq ? fmtEquity(v) : fmtPct(v);
            });
          },
        },
      ],
      plugins: [
        periodsPlugin(ds.periods, isEq),
        tooltipPlugin({ fmt: isEq ? fmtEquity : fmtPct, withTime: ds.withTime }),
      ],
    };

    var data = [ds.x].concat(ds.series.map(function (s) { return isEq ? s.equity : s.dd; }));
    return new uPlot(opts, data, mount);
  }

  function buildLegend(el, ds, getChart, state) {
    while (el.firstChild) el.removeChild(el.firstChild);
    ds.series.forEach(function (s, i) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "key" + (state.show[i] ? "" : " off");
      btn.style.color = seriesColor(s.slot);
      var sw = document.createElement("span");
      sw.className = "swatch";
      var name = document.createElement("span");
      name.style.color = "var(--ink-2)";
      name.textContent = s.label + (s.bench ? " (benchmark)" : "");
      btn.appendChild(sw); btn.appendChild(name);
      btn.addEventListener("click", function () {
        state.show[i] = !state.show[i];
        btn.classList.toggle("off", !state.show[i]);
        getChart().forEach(function (u) { u.setSeries(i + 1, { show: state.show[i] }); });
      });
      el.appendChild(btn);
    });
  }

  function setupDataset(sectionEl, ds) {
    var state = { show: ds.series.map(function () { return true; }), log: false };
    var eqMount = sectionEl.querySelector(".chart-eq");
    var ddMount = sectionEl.querySelector(".chart-dd");
    var legendEl = sectionEl.querySelector(".legend");
    var logBtn = sectionEl.querySelector(".scale-toggle");

    var eq = makeChart(eqMount, ds, "eq", state);
    var dd = makeChart(ddMount, ds, "dd", state);
    var entry = {
      rebuild: function () {
        eq.destroy(); dd.destroy();
        eq = makeChart(eqMount, ds, "eq", state);
        dd = makeChart(ddMount, ds, "dd", state);
        buildLegend(legendEl, ds, function () { return [eq, dd]; }, state);
      },
      resize: function () {
        var w = Math.max(eqMount.clientWidth, 280);
        eq.setSize({ width: w, height: 400 });
        dd.setSize({ width: Math.max(ddMount.clientWidth, 280), height: 240 });
      },
    };
    charts.push(entry);

    buildLegend(legendEl, ds, function () { return [eq, dd]; }, state);
    logBtn.addEventListener("click", function () {
      state.log = !state.log;
      logBtn.textContent = state.log ? "Linear scale" : "Log scale";
      entry.rebuild();
    });
  }

  function rebuildAllCharts() {
    charts.forEach(function (c) { c.rebuild(); });
  }

  var resizeTimer = null;
  window.addEventListener("resize", function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () {
      charts.forEach(function (c) { c.resize(); });
    }, 120);
  });

  /* Colorize table swatches from the slot map (CSS vars stay theme-reactive). */
  var slotByLabel = {};
  DATA.datasets.forEach(function (ds) {
    ds.series.forEach(function (s) { slotByLabel[s.label] = s.slot; });
  });
  document.querySelectorAll(".swatch-cell[data-label]").forEach(function (el) {
    var slot = slotByLabel[el.dataset.label];
    if (slot === undefined) return;
    el.style.background = slot === "bench" ? "var(--bench)" : "var(--s" + (slot + 1) + ")";
  });

  DATA.datasets.forEach(function (ds, i) {
    var sectionEl = document.getElementById("dataset-" + i);
    if (sectionEl) setupDataset(sectionEl, ds);
  });
})();
