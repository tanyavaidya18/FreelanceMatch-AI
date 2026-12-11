(function () {
  "use strict";
  var el = document.getElementById("sgData"); if (!el) return;
  var d = {}; try { d = JSON.parse(el.textContent); } catch (e) { return; }
  var sel = document.getElementById("refSelect"), ref = document.getElementById("ref");
  if (sel && ref) sel.addEventListener("change", function () { if (sel.value) { ref.value = sel.value; document.getElementById("target").value = "project"; } });
  if (!window.FM || !FM.chart) return;
  var demand = d.demand || [];
  if (demand.length) {
    var top = demand.slice(0, 12);
    FM.chart("demandChart", { type: "bar", data: { labels: top.map(function (s) { return s.skill; }),
      datasets: [{ label: "% of sampled postings", data: top.map(function (s) { return s.percent; }), backgroundColor: FM.palette[0] }] },
      options: { indexAxis: "y", plugins: { legend: { display: false } } } });
    var have = {}; (d.user || []).forEach(function (s) { have[String(s).toLowerCase()] = 1; });
    var r = demand.slice(0, 8);
    FM.chart("radarChart", { type: "radar", data: { labels: r.map(function (s) { return s.skill; }),
      datasets: [{ label: "Market demand %", data: r.map(function (s) { return s.percent; }), borderColor: FM.palette[1], backgroundColor: "rgba(59,130,246,.15)" },
                 { label: "You have it", data: r.map(function (s) { return have[s.skill.toLowerCase()] ? s.percent : 0; }), borderColor: FM.palette[2], backgroundColor: "rgba(34,197,94,.2)" }] } });
  }
  if (d.gap && !d.gap.empty) {
    FM.chart("doughnutChart", { type: "doughnut", data: { labels: ["Matching", "Missing"],
      datasets: [{ data: [d.gap.matching.length, d.gap.missing.length], backgroundColor: [FM.palette[2], "#EF4444"] }] } });
  }
})();
