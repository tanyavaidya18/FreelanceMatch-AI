/* Writing assistant page (Phase 19). Server text goes through textContent / .value only. */
(function () {
  var root = document.getElementById("asstRoot"); if (!root) return;
  var role = root.dataset.role, kind = root.dataset.first, variant = 0, last = null;
  var form = document.getElementById("asstForm"), out = document.getElementById("asstOut"), text = document.getElementById("asstText");
  var GROUPS = {
    proposal: ["target", "tone"], cover_letter: ["target", "tone"], improve_bio: ["current_bio", "tone"], improve_proposal: ["draft"],
    portfolio_desc: ["title", "details", "skills", "tone"], project_description: ["title", "details", "skills", "category", "budget", "tone"],
    requirements: ["title", "details", "skills", "category", "tone"], skills_list: ["title", "details", "skills"],
    improve_posting: ["draft"], interview_questions: ["title", "details", "skills", "tone"]
  };
  function $(id) { return document.getElementById(id); }
  function show(k) {
    kind = k; variant = 0;
    document.querySelectorAll("[data-kind]").forEach(function (b) { var on = b.dataset.kind === k; b.classList.toggle("active", on); b.setAttribute("aria-selected", on); });
    form.querySelectorAll("[data-group]").forEach(function (g) { g.hidden = GROUPS[k].indexOf(g.dataset.group) < 0; });
    syncTarget();
  }
  function syncTarget() {
    var t = $("f_target_type").value;
    form.querySelectorAll("[data-sub]").forEach(function (s) { s.hidden = s.dataset.sub !== t; });
  }
  function params() {
    var p = { kind: kind, variant: variant };
    new FormData(form).forEach(function (v, k) { p[k] = v; });
    return p;
  }
  function render(d) {
    last = d; $("asstEmpty").hidden = true; out.hidden = false;
    $("asstTitle").textContent = d.kind_label; $("asstOrigin").textContent = d.origin_label;
    text.value = d.text;
    var w = $("asstWarn"); w.hidden = !(d.warnings && d.warnings.length);
    w.textContent = ""; (d.warnings || []).forEach(function (x) { var p = document.createElement("div"); p.textContent = "Check: " + x; w.appendChild(p); });
    var tips = $("asstTips"); tips.textContent = "";
    (d.suggestions || []).forEach(function (x) { var li = document.createElement("li"); li.textContent = x; tips.appendChild(li); });
    $("asstNote").textContent = d.note || "";
    $("asstRegen").hidden = d.origin === "rules";
    $("asstUse").hidden = !(role === "FREELANCER" && (d.kind === "proposal" || d.kind === "cover_letter") && d.target && d.target.type === "project");
  }
  function generate() {
    var btn = $("asstGo"); btn.disabled = true;
    FM.api("/assistant/generate", { method: "POST", json: params() }).then(function (d) {
      if (!d.ok) { FM.toast(d._status === 429 ? "Please wait a moment before generating again." : d.error, "danger"); return; }
      render(d);
    }).then(function () { btn.disabled = false; });
  }
  function save(cb) {
    if (!last) return;
    FM.api("/assistant/save", { method: "POST", json: { kind: last.kind, text: text.value, origin: last.origin, tone: form.tone ? form.tone.value : "", target: last.target || {} } })
      .then(function (d) { if (!d.ok) { FM.toast(d.error, "danger"); return; } if (cb) cb(d.id); else { FM.toast("Saved.", "success"); loadSaved(); } });
  }
  function drawSaved(items) {
    var box = $("asstSaved"); box.textContent = "";
    if (!items.length) { var e = document.createElement("div"); e.className = "fm-empty"; e.textContent = "No saved drafts yet."; box.appendChild(e); return; }
    items.forEach(function (it) {
      var card = document.createElement("div"); card.className = "fm-card p-3 mb-2";
      var h = document.createElement("div"); h.className = "d-flex justify-content-between"; var t = document.createElement("strong"); t.textContent = it.kind_label + " — " + it.title;
      var del = document.createElement("button"); del.type = "button"; del.className = "btn btn-sm fm-btn-outline"; del.textContent = "Delete"; del.setAttribute("aria-label", "Delete saved " + it.title);
      del.onclick = function () { FM.api("/assistant/saved/" + it.id + "/delete", { method: "POST", json: {} }).then(loadSaved); };
      h.appendChild(t); h.appendChild(del); card.appendChild(h);
      var p = document.createElement("p"); p.className = "small text-muted mb-1"; p.textContent = it.text.slice(0, 220) + (it.text.length > 220 ? "..." : ""); card.appendChild(p);
      var load = document.createElement("button"); load.type = "button"; load.className = "btn btn-sm fm-btn-outline me-2"; load.textContent = "Open";
      load.onclick = function () { show(it.kind); render({ kind: it.kind, kind_label: it.kind_label, text: it.text, origin: it.origin, origin_label: "Saved draft", warnings: [], suggestions: [], target: it.target }); window.scrollTo(0, 0); };
      card.appendChild(load);
      if (role === "FREELANCER" && (it.kind === "proposal" || it.kind === "cover_letter") && it.target && it.target.type === "project" && it.target.id) {
        var a = document.createElement("a"); a.className = "btn btn-sm fm-btn"; a.textContent = "Use in application form";
        a.href = "/applications/apply/" + encodeURIComponent(it.target.id) + "?draft=" + encodeURIComponent(it.id); card.appendChild(a);
      }
      box.appendChild(card);
    });
  }
  function loadSaved() { FM.api("/assistant/saved").then(function (d) { if (d.ok) drawSaved(d.items); }); }

  document.querySelectorAll("[data-kind]").forEach(function (b) { b.addEventListener("click", function () { show(b.dataset.kind); }); });
  $("f_target_type").addEventListener("change", syncTarget);
  form.addEventListener("submit", function (e) { e.preventDefault(); variant = 0; generate(); });
  $("asstRegen").addEventListener("click", function () { variant += 1; generate(); });
  $("asstSave").addEventListener("click", function () { save(); });
  $("asstUse").addEventListener("click", function () {
    save(function (id) { location.href = "/applications/apply/" + encodeURIComponent(last.target.id) + "?draft=" + encodeURIComponent(id); });
  });
  try { drawSaved(JSON.parse($("asstSavedData").textContent)); } catch (e) { drawSaved([]); }
  show(kind);
})();
