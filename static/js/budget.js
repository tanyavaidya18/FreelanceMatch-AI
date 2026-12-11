(function () {
  "use strict";
  var form = document.getElementById("budgetForm"); if (!form) return;
  function $(id) { return document.getElementById(id); }
  function fmt(n, unit) {
    if (n === null || n === undefined) return "-";
    return Number(n).toLocaleString(undefined, { maximumFractionDigits: n < 100 ? 2 : 0 }) + " " + unit;
  }
  form.addEventListener("submit", function (e) {
    e.preventDefault();
    var btn = $("b_submit"); btn.disabled = true;
    FM.api("/budget/api/estimate", { method: "POST", json: {
      title: $("b_title").value, description: $("b_desc").value, skills: $("b_skills").value,
      project_type: $("b_type").value, category: $("b_category").value, country: $("b_country").value } })
    .then(function (r) {
      btn.disabled = false;
      if (!r.ok) { FM.toast(r.error || "Could not estimate.", "danger"); return; }
      var s = r.estimate, c = s.converted;
      $("b_empty").hidden = true; $("b_out").hidden = false;
      $("b_model").textContent = s.available ? "Model: " + s.model : "Baseline statistic (no trained model)";
      $("b_mid").textContent = fmt(s.mid, s.unit);
      $("b_range").textContent = "Likely range: " + fmt(s.low, "") + "to " + fmt(s.high, s.unit);
      $("b_conv").textContent = "About " + fmt(c.low, "") + "to " + fmt(c.high, c.unit) + " (mid " + fmt(c.mid, c.unit) + "). " + (c.rate_note || "");
      $("b_note").textContent = s.confidence_note;
      var ul = $("b_lims"); ul.textContent = "";
      s.limitations.forEach(function (t) { var li = document.createElement("li"); li.textContent = t; ul.appendChild(li); });
    }).catch(function () { btn.disabled = false; FM.toast("Network error.", "danger"); });
  });
})();
