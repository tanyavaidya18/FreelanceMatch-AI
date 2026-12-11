/**
 * FreelanceMatch - admin charts (Phase 13).
 * Reads the JSON the server embedded in <script id="fm-chart-data"> (built from live database
 * aggregations in services/analytics_service.py) and draws it with Chart.js.
 * A chart whose values are all zero/missing - or when Chart.js could not be loaded - shows the
 * empty state instead. No data is generated or filled in here.
 */
(function () {
  "use strict";

  var dataElement = document.getElementById("fm-chart-data");
  if (!dataElement) return;

  var payload = {};
  try { payload = JSON.parse(dataElement.textContent || "{}"); } catch (e) { payload = {}; }

  var PALETTE = ["#6D5AE6", "#8B7CF6", "#22C55E", "#F59E0B", "#EF4444", "#06B6D4", "#10162B", "#6B7186"];

  function hasData(cfg) {
    return !!(cfg && cfg.datasets && cfg.datasets.some(function (d) {
      return d.data && d.data.some(function (v) { return v > 0; });
    }));
  }

  function showEmpty(box, message) {
    box.classList.add("is-empty");
    if (message) { var text = box.querySelector(".fm-chart-empty span"); if (text) text.textContent = message; }
  }

  document.querySelectorAll("canvas[data-chart]").forEach(function (canvas) {
    var box = canvas.closest(".fm-chart-box");
    var cfg = payload[canvas.dataset.chart];
    if (!box) return;
    if (!hasData(cfg)) { showEmpty(box); return; }
    if (typeof Chart === "undefined") { showEmpty(box, "Charts could not be loaded"); return; }

    var type = cfg.type || "bar";
    var circular = type === "doughnut" || type === "pie";
    var percent = cfg.format === "percent";

    var datasets = cfg.datasets.map(function (d, i) {
      var color = PALETTE[i % PALETTE.length];
      var out = { label: d.label, data: d.data };
      if (circular) { out.backgroundColor = PALETTE; out.borderWidth = 2; out.borderColor = "#fff"; }
      else if (type === "line") { out.borderColor = color; out.backgroundColor = color; out.tension = 0.3; out.pointRadius = 3; }
      else { out.backgroundColor = color; out.borderRadius = 4; }
      return out;
    });

    var options = {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: circular || datasets.length > 1, position: "bottom" } },
    };
    if (!circular) {
      var valueAxis = { beginAtZero: true, ticks: {} };
      if (percent) {
        valueAxis.max = 1;
        valueAxis.ticks.callback = function (v) { return Math.round(v * 100) + "%"; };
      } else {
        valueAxis.ticks.precision = 0;
      }
      options.indexAxis = cfg.horizontal ? "y" : "x";
      options.scales = cfg.horizontal ? { x: valueAxis } : { y: valueAxis };
      if (percent) {
        options.plugins.tooltip = { callbacks: { label: function (c) { return c.dataset.label + ": " + (c.parsed.y * 100).toFixed(1) + "%"; } } };
      }
    }

    new Chart(canvas, { type: type, data: { labels: cfg.labels, datasets: datasets }, options: options });
  });
})();
