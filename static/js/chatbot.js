/* Floating chatbot (Phase 17). All server text is rendered with textContent. */
(function () {
  var fab = document.getElementById("fmBotFab"), panel = document.getElementById("fmBotPanel");
  if (!fab || !panel) return;
  var body = document.getElementById("fmBotBody"), form = document.getElementById("fmBotForm"),
      input = document.getElementById("fmBotInput"), chips = document.getElementById("fmBotSuggest"),
      mode = document.getElementById("fmBotMode"), loaded = false, busy = false;

  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  function scroll() { body.scrollTop = body.scrollHeight; }
  function setMode(provider, label) {
    mode.textContent = provider && provider !== "none" ? "AI: " + (label || provider) + " (facts from database)" : "Local rules mode";
  }
  function addMsg(who, text) { var m = el("div", "fm-bot-msg " + who, text); body.appendChild(m); scroll(); return m; }
  function addCards(cards, notes) {
    if (cards && cards.length) {
      var wrap = el("div", "fm-bot-cards");
      cards.forEach(function (c) {
        var a = el(c.url ? "a" : "div", "fm-bot-card");
        if (c.url) a.href = c.url;
        var t = el("div", "t"); t.appendChild(el("span", null, c.title));
        t.appendChild(el("span", "kind", c.type + (c.score != null ? " · " + c.score + "%" : "")));
        a.appendChild(t); a.appendChild(el("div", "b", c.budget_text || ""));
        if (c.skills && c.skills.length) { var s = el("div", "s"); c.skills.forEach(function (k) { s.appendChild(el("span", null, k)); }); a.appendChild(s); }
        wrap.appendChild(a);
      });
      body.appendChild(wrap);
    }
    (notes || []).forEach(function (n) { body.appendChild(el("div", "fm-bot-note", n)); });
    scroll();
  }
  function setChips(list) {
    chips.textContent = "";
    (list || []).forEach(function (q) {
      var b = el("button", null, q); b.type = "button"; b.addEventListener("click", function () { send(q); }); chips.appendChild(b);
    });
  }
  function open() {
    panel.classList.add("open"); fab.setAttribute("aria-expanded", "true"); input.focus();
    if (loaded) return; loaded = true;
    FM.api("/chatbot/history").then(function (d) {
      if (!d.ok) { addMsg("bot", d.error || "The assistant is unavailable."); return; }
      setMode(d.provider, d.provider_label);
      if (!d.messages.length) addMsg("bot", "Hi! Ask me to find projects, explain a match or check your skill gaps.");
      d.messages.forEach(function (m) { addMsg(m.role === "user" ? "user" : "bot", m.text); });
      setChips(d.suggestions);
    });
  }
  function close() { panel.classList.remove("open"); fab.setAttribute("aria-expanded", "false"); fab.focus(); }
  function send(text) {
    text = (text || "").trim(); if (!text || busy) return;
    busy = true; addMsg("user", text); input.value = "";
    var typing = addMsg("bot typing", "Thinking...");
    var ctx = {}, m = location.pathname.match(/^\/projects\/([0-9a-f]{24})/); if (m) ctx.project_id = m[1];
    FM.api("/chatbot/message", { method: "POST", json: { message: text, context: ctx } }).then(function (d) {
      typing.remove();
      if (!d.ok) { addMsg("bot", d._status === 429 ? "You are sending messages too quickly. Please wait a moment." : (d.error || "Something went wrong.")); return; }
      addMsg("bot", d.text); addCards(d.cards, d.notes); setMode(d.provider, d.provider);
      if (d.mode === "rules" && d.error_kind && d.error_kind !== "no_provider" && d.error_kind !== "no_key") addCards([], ["The AI provider was unavailable; answered with local rules."]);
      setChips(d.suggestions);
    }).catch(function () { typing.remove(); addMsg("bot", "Network error. Please try again."); })
      .then(function () { busy = false; });
  }
  fab.addEventListener("click", function () { panel.classList.contains("open") ? close() : open(); });
  document.getElementById("fmBotClose").addEventListener("click", close);
  panel.addEventListener("keydown", function (e) { if (e.key === "Escape") close(); });
  document.getElementById("fmBotClear").addEventListener("click", function () {
    FM.api("/chatbot/clear", { method: "POST", json: {} }).then(function () { body.textContent = ""; addMsg("bot", "Conversation cleared."); });
  });
  form.addEventListener("submit", function (e) { e.preventDefault(); send(input.value); });
})();
