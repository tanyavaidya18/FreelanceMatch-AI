/* Admin insights charts (Phase 24C): reads <script id="fm-chart-data"> built from live DB aggregations; draws with FM.chart. */
(function () {
  "use strict";
  var el = document.getElementById("fm-chart-data");
  if (!el) return;
  var payload = {};
  try { payload = JSON.parse(el.textContent || "{}"); } catch (e) { payload = {}; }
  var P = (window.FM && FM.palette) || ["#6D5AE6", "#3B82F6", "#22C55E", "#F59E0B", "#EC4899", "#14B8A6"];

  function any(values) { return (values || []).some(function (v) { return v !== null && v > 0; }); }
  function empty(canvas, msg) {
    var box = canvas.closest(".fm-chart-box"); if (!box) return;
    box.classList.add("is-empty");
    if (msg) { var s = box.querySelector(".fm-chart-empty span"); if (s) s.textContent = msg; }
  }
  function draw(key, type, datasets, labels, extra) {
    var canvas = document.getElementById("chart-" + key); if (!canvas) return;
    if (!any([].concat.apply([], datasets.map(function (d) { return d.data; })))) { empty(canvas); return; }
    if (!window.Chart || !window.FM || !FM.chart) { empty(canvas, "Charts could not be loaded"); return; }
    var circular = type === "doughnut";
    datasets = datasets.map(function (d, i) {
      var c = P[i % P.length], o = { label: d.label, data: d.data };
      if (circular) { o.backgroundColor = P; } else if (type === "line") { o.borderColor = c; o.backgroundColor = c; o.tension = 0.3; o.spanGaps = true; } else { o.backgroundColor = c; o.borderRadius = 4; }
      return o;
    });
    var opts = { plugins: { legend: { display: circular || datasets.length > 1, position: "bottom" } } };
    if (!circular) opts.scales = { y: { beginAtZero: true } };
    if (extra && extra.horizontal) opts.indexAxis = "y";
    FM.chart(canvas, { type: type, data: { labels: labels, datasets: datasets }, options: opts });
  }
  function one(key, type, label, extra) { var c = payload[key] || { labels: [], data: [] }; draw(key, type, [{ label: label, data: c.data }], c.labels, extra); }
  function multi(key, type) { var c = payload[key] || { labels: [], series: [] }; draw(key, type, c.series, c.labels); }

  var g = payload.growth || { labels: [], series: {} };
  draw("growth", "bar", Object.keys(g.series).map(function (k) { return { label: k, data: g.series[k] }; }), g.labels);
  one("applications", "doughnut", "Applications");
  one("projects", "doughnut", "Projects");
  one("platformSkills", "bar", "Projects", { horizontal: true });
  one("datasetSkills", "bar", "Postings in sample", { horizontal: true });
  multi("budgetPlatform", "line");
  one("chatDay", "line", "Answers");
  one("chatIntent", "bar", "Answers");
  multi("recs", "bar");
})();
