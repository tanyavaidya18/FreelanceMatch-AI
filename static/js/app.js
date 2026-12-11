/* FreelanceMatch - Phase 24 UI layer. Progressive enhancement: pages work without JS; the server is the authority. */
(function () {
  "use strict";
  var FM = window.FM = window.FM || {};
  var root = document.documentElement;

  /* ---------- theme ---------- */
  function currentTheme() { return root.getAttribute("data-theme") === "dark" ? "dark" : "light"; }
  function applyTheme(theme) {
    root.setAttribute("data-theme", theme);
    try { localStorage.setItem("fm-theme", theme); } catch (e) {}
    document.querySelectorAll("#fmThemeToggle i, [data-fm-theme-toggle] i").forEach(function (i) {
      i.className = "fa-solid " + (theme === "dark" ? "fa-sun" : "fa-moon");
    });
    document.dispatchEvent(new CustomEvent("fm:theme", { detail: theme }));
  }
  FM.theme = currentTheme;

  /* ---------- toasts ---------- */
  FM.toast = function (message, kind, ms) {
    var wrap = document.getElementById("fmToasts");
    if (!wrap) return;
    var icons = { success: "fa-circle-check", danger: "fa-circle-exclamation", warning: "fa-triangle-exclamation", info: "fa-circle-info" };
    var el = document.createElement("div");
    el.className = "fm-toast fm-toast--" + (kind || "info");
    el.setAttribute("role", kind === "danger" ? "alert" : "status");
    var icon = document.createElement("i"); icon.className = "fa-solid " + (icons[kind] || icons.info); icon.setAttribute("aria-hidden", "true");
    var text = document.createElement("div"); text.textContent = message;          // textContent: never HTML
    var close = document.createElement("button"); close.type = "button"; close.className = "fm-toast-close"; close.setAttribute("aria-label", "Dismiss"); close.textContent = "×";
    close.onclick = function () { el.remove(); };
    el.appendChild(icon); el.appendChild(text); el.appendChild(close);
    wrap.appendChild(el);
    if (kind !== "danger") setTimeout(function () { el.remove(); }, ms || 6000);
  };

  /* ---------- CSRF-aware fetch for the JSON endpoints ---------- */
  FM.csrf = function () { var m = document.querySelector('meta[name="csrf-token"]'); return m ? m.content : ""; };
  FM.api = function (url, options) {
    options = options || {};
    var init = { method: options.method || "GET", credentials: "same-origin", headers: { "Accept": "application/json", "X-CSRF-Token": FM.csrf() } };
    if (options.json !== undefined) { init.headers["Content-Type"] = "application/json"; init.body = JSON.stringify(options.json); }
    if (options.form) { init.body = options.form; }
    return fetch(url, init).then(function (r) {
      return r.json().catch(function () { return { ok: false, error: "Unexpected response from the server." }; }).then(function (data) {
        data._status = r.status; return data;
      });
    });
  };

  /* ---------- charts: theme-aware Chart.js defaults ---------- */
  FM.charts = [];
  FM.palette = ["#6D5AE6", "#3B82F6", "#22C55E", "#F59E0B", "#EC4899", "#14B8A6", "#A78BFA", "#F97316"];
  function chartColors() {
    var dark = currentTheme() === "dark";
    return { text: dark ? "#9AA0BC" : "#666C83", grid: dark ? "rgba(255,255,255,.08)" : "rgba(16,22,43,.07)" };
  }
  FM.chart = function (canvasOrId, config) {
    if (!window.Chart) return null;
    var canvas = typeof canvasOrId === "string" ? document.getElementById(canvasOrId) : canvasOrId;
    if (!canvas) return null;
    var c = chartColors();
    Chart.defaults.color = c.text; Chart.defaults.font.family = "Inter, sans-serif"; Chart.defaults.borderColor = c.grid;
    config.options = config.options || {};
    config.options.responsive = true; config.options.maintainAspectRatio = false;
    var chart = new Chart(canvas, config);
    FM.charts.push(chart);
    return chart;
  };
  document.addEventListener("fm:theme", function () {
    if (!window.Chart) return;
    var c = chartColors();
    Chart.defaults.color = c.text; Chart.defaults.borderColor = c.grid;
    FM.charts.forEach(function (ch) {
      try {
        Object.keys(ch.options.scales || {}).forEach(function (k) {
          var s = ch.options.scales[k]; s.ticks = s.ticks || {}; s.grid = s.grid || {};
          s.ticks.color = c.text; s.grid.color = c.grid;
        });
        if (ch.options.plugins && ch.options.plugins.legend) { ch.options.plugins.legend.labels = ch.options.plugins.legend.labels || {}; ch.options.plugins.legend.labels.color = c.text; }
        ch.update();
      } catch (e) {}
    });
  });

  document.addEventListener("DOMContentLoaded", function () {
    applyTheme(currentTheme());

    var toggle = document.getElementById("fmThemeToggle");
    document.querySelectorAll("#fmThemeToggle, [data-fm-theme-toggle]").forEach(function (b) {
      b.addEventListener("click", function () { applyTheme(currentTheme() === "dark" ? "light" : "dark"); });
    });

    /* sidebar (mobile) */
    var body = document.body, sbToggle = document.getElementById("fmSidebarToggle");
    if (sbToggle) sbToggle.addEventListener("click", function () { body.classList.toggle("fm-sidebar-open"); sbToggle.setAttribute("aria-expanded", body.classList.contains("fm-sidebar-open")); });
    document.querySelectorAll("[data-fm-sidebar-close]").forEach(function (el) { el.addEventListener("click", function () { body.classList.remove("fm-sidebar-open"); }); });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") body.classList.remove("fm-sidebar-open"); });

    /* server flash messages -> toasts (the originals stay in the DOM, hidden, for no-JS and screen readers) */
    document.querySelectorAll(".fm-flash").forEach(function (f) {
      var kind = (f.className.match(/fm-flash--(\w+)/) || [])[1] || "info";
      var span = f.querySelector("span"); if (span) FM.toast(span.textContent.trim(), kind);
    });

    /* copy-to-clipboard buttons: <button data-copy-target="#id"> or data-copy="text" */
    document.addEventListener("click", function (e) {
      var b = e.target.closest && e.target.closest("[data-copy-target],[data-copy]");
      if (!b) return;
      var text = b.getAttribute("data-copy");
      if (text === null) { var t = document.querySelector(b.getAttribute("data-copy-target")); text = t ? (t.value !== undefined && t.tagName !== "DIV" ? t.value : t.innerText) : ""; }
      var done = function () { FM.toast("Copied to clipboard.", "success", 2500); };
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done, function () { FM.toast("Could not copy.", "danger"); });
      else { var ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select(); try { document.execCommand("copy"); done(); } catch (err) { FM.toast("Could not copy.", "danger"); } ta.remove(); }
    });

    /* reveal on scroll */
    var reveals = document.querySelectorAll(".fm-reveal");
    if ("IntersectionObserver" in window && reveals.length) {
      var io = new IntersectionObserver(function (entries) { entries.forEach(function (en) { if (en.isIntersecting) { en.target.classList.add("in"); io.unobserve(en.target); } }); }, { threshold: .12 });
      reveals.forEach(function (r) { io.observe(r); });
    } else reveals.forEach(function (r) { r.classList.add("in"); });

    /* skeleton -> content: elements with data-fm-skeleton are replaced when the page has loaded */
    document.querySelectorAll("[data-fm-skeleton]").forEach(function (s) { s.hidden = true; });
    document.querySelectorAll("[data-fm-content]").forEach(function (s) { s.hidden = false; });

    /* animated score rings: <div class="fm-score-ring" data-pct="72"> */
    document.querySelectorAll(".fm-score-ring[data-pct]").forEach(function (r) { r.style.setProperty("--pct", r.getAttribute("data-pct")); });

    /* notification dropdown (list loaded on open) */
    var bell = document.getElementById("fmBell");
    if (bell) bell.addEventListener("show.bs.dropdown", FM.loadNotifications);
  });

  FM.setBadge = function (key, count) {
    document.querySelectorAll('[data-badge="' + key + '"]').forEach(function (b) { b.textContent = count; b.hidden = !count; });
    if (key === "notifications") { var d = document.getElementById("fmBellCount"); if (d) { d.textContent = count; d.hidden = !count; } }
  };

  FM.loadNotifications = function () {
    var list = document.getElementById("fmNotifList"); if (!list) return;
    FM.api("/notifications/api/recent").then(function (data) {
      list.textContent = "";
      var items = (data && data.items) || [];
      if (!items.length) { var p = document.createElement("p"); p.className = "text-muted small p-3 mb-0"; p.textContent = "You're all caught up."; list.appendChild(p); }
      items.forEach(function (n) {
        var a = document.createElement("a"); a.className = "fm-notif-item" + (n.read ? "" : " unread"); a.href = n.link || "/notifications/";
        var t = document.createElement("div"); t.className = "fw-semibold small"; t.textContent = n.title;
        var b = document.createElement("div"); b.className = "text-muted small"; b.textContent = n.body || "";
        a.appendChild(t); a.appendChild(b); list.appendChild(a);
      });
      if (typeof data.unread === "number") FM.setBadge("notifications", data.unread);
    }).catch(function () { list.textContent = "Could not load notifications."; });
  };
})();
