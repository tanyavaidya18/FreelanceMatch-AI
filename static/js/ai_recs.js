(function () {
  "use strict";
  // Lazy Chart.js bars: one chart per card, drawn the first time its <details> is opened.
  document.querySelectorAll("details.ai-why").forEach(function (d) {
    d.addEventListener("toggle", function () {
      if (!d.open || d.dataset.drawn || !window.FM || !FM.chart) return;
      var el = d.querySelector("script.ai-data"), canvas = d.querySelector("canvas");
      if (!el || !canvas) return;
      var data; try { data = JSON.parse(el.textContent); } catch (e) { return; }
      var labels = data.labels.slice(), points = data.points.slice();
      if (data.boost) { labels.push("Personalisation boost"); points.push(data.boost); }
      d.dataset.drawn = "1";
      FM.chart(canvas.id, { type: "bar",
        data: { labels: labels, datasets: [{ label: "Points contributed to the match %", data: points,
          backgroundColor: labels.map(function (_, i) { return FM.palette[i % FM.palette.length]; }) }] },
        options: { indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { beginAtZero: true, title: { display: true, text: "points (of 100)" } } } } });
    });
  });

  // Save / unsave (feeds the personalisation boost)
  var root = document.getElementById("aiRecs");
  if (!root || !root.dataset.saveUrl) return;
  document.querySelectorAll(".ai-save").forEach(function (btn) {
    btn.addEventListener("click", function () {
      btn.disabled = true;
      FM.api(root.dataset.saveUrl, { method: "POST", json: { kind: btn.dataset.kind, id: btn.dataset.id } })
        .then(function (res) {
          if (!res || !res.ok) { FM.toast((res && res.error) || "Could not save right now.", "danger"); return; }
          var on = !!(res && res.saved);
          btn.setAttribute("aria-pressed", on ? "true" : "false");
          btn.querySelector("span").textContent = on ? "Saved" : "Save";
          btn.querySelector("i").className = "fa-" + (on ? "solid" : "regular") + " fa-bookmark me-1";
          FM.toast(on ? "Saved. Similar items will rank slightly higher." : "Removed from saved.", "success");
        })
        .catch(function () { FM.toast("Could not save right now.", "danger"); })
        .then(function () { btn.disabled = false; });
    });
  });
})();
