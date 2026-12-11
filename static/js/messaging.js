/* Messaging page (Phase 20). Uses window.FM.socket (created by realtime.js) when available and falls back to
   REST polling (/messages/<id>/history?after=<id>) when Socket.IO is blocked. All text is inserted with textContent. */
(function () {
  "use strict";
  var root = document.getElementById("fmChat");
  if (!root) return;
  var FM = window.FM || {};
  var conv = root.dataset.conv, me = root.dataset.me;
  var body = document.getElementById("fmMsgBody"), form = document.getElementById("fmMsgForm");
  var input = document.getElementById("fmMsgInput"), fileInput = document.getElementById("fmMsgFile");
  var typingEl = document.getElementById("fmTyping"), statusEl = document.getElementById("fmPartnerStatus");
  var dot = document.getElementById("fmPartnerDot"), older = document.getElementById("fmLoadOlder");
  var lastId = null, typingTimer = null, pollTimer = null, typingSent = false;

  function fmtTime(iso) {
    if (!iso) return ""; var d = new Date(iso); if (isNaN(d)) return "";
    return d.toLocaleString([], { hour: "2-digit", minute: "2-digit", day: "numeric", month: "short" });
  }
  function stamp(scope) {
    (scope || document).querySelectorAll("[data-time]").forEach(function (el) { el.textContent = fmtTime(el.dataset.time); });
  }
  function bubble(m) {
    var div = document.createElement("div");
    div.className = "fm-bubble " + (m.mine || m.sender_id === me ? "mine" : "theirs");
    div.dataset.msgId = m.id;
    if (m.body) { var s = document.createElement("span"); s.textContent = m.body; div.appendChild(s); }
    (m.attachments || []).forEach(function (a) {
      var l = document.createElement("a"); l.className = "d-block small fm-attach";
      l.href = a.url + "?download=1"; l.textContent = a.name; div.appendChild(l);
    });
    var t = document.createElement("time"); t.dataset.time = m.created_at; t.textContent = fmtTime(m.created_at);
    div.appendChild(t);
    return div;
  }
  function exists(id) { return body && body.querySelector('[data-msg-id="' + id + '"]'); }
  function append(m) {
    if (!body || exists(m.id)) return;
    var empty = document.getElementById("fmNoMsgs"); if (empty) empty.remove();
    var atBottom = body.scrollHeight - body.scrollTop - body.clientHeight < 80;
    body.appendChild(bubble(m)); lastId = m.id;
    if (atBottom || m.mine) body.scrollTop = body.scrollHeight;
  }
  function init() {
    stamp();
    if (!body) return;
    var all = body.querySelectorAll("[data-msg-id]");
    if (all.length) lastId = all[all.length - 1].dataset.msgId;
    body.scrollTop = body.scrollHeight;
  }
  function markRead() {
    if (!conv) return;
    if (FM.socket && FM.socket.connected) FM.socket.emit("mark_read", { conversation_id: conv });
    else if (FM.api) FM.api("/messages/" + conv + "/read", { method: "POST", json: {} }).catch(function () {});
  }
  function setPresence(online) {
    if (dot) dot.classList.toggle("on", !!online);
    if (statusEl && online !== undefined) statusEl.textContent = online ? "Online" : "Offline";
  }

  if (older) older.addEventListener("click", function () {
    var first = body.querySelector("[data-msg-id]"); if (!first) return;
    FM.api("/messages/" + conv + "/history?before=" + encodeURIComponent(first.dataset.msgId)).then(function (d) {
      var ref = first;
      (d.messages || []).forEach(function (m) { if (!exists(m.id)) body.insertBefore(bubble(m), ref); });
      if (!d.has_more) older.remove();
    }).catch(function () { FM.toast && FM.toast("Could not load older messages.", "danger"); });
  });

  function sendViaRest() {
    var fd = new FormData(form);
    return fetch(form.action, { method: "POST", body: fd, credentials: "same-origin",
      headers: { "Accept": "application/json", "X-CSRF-Token": FM.csrf ? FM.csrf() : "" } })
      .then(function (r) { return r.json().then(function (j) { return { ok: r.ok, j: j }; }); })
      .then(function (res) {
        if (!res.ok) throw new Error(res.j.error || "Could not send.");
        append(res.j.message);
      });
  }
  if (form) form.addEventListener("submit", function (e) {
    e.preventDefault();
    var text = input.value.trim(), hasFile = fileInput && fileInput.files.length;
    if (!text && !hasFile) return;
    var done = function () { input.value = ""; if (fileInput) fileInput.value = ""; var fn = document.getElementById("fmFileName"); if (fn) fn.textContent = ""; };
    var fail = function (err) { FM.toast && FM.toast(err.message || "Could not send the message.", "danger"); };
    if (FM.socket && FM.socket.connected && !hasFile) {
      FM.socket.emit("send_message", { conversation_id: conv, body: text, client_id: String(Date.now()) }, function (ack) {
        if (ack && ack.ok) { append(ack.message); done(); } else fail(new Error(ack && ack.error));
      });
    } else sendViaRest().then(done).catch(fail);
  });
  if (input) {
    input.addEventListener("keydown", function (e) { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });
    input.addEventListener("input", function () {
      if (!FM.socket || !FM.socket.connected) return;
      if (!typingSent) { FM.socket.emit("typing", { conversation_id: conv, typing: true }); typingSent = true; }
      clearTimeout(typingTimer);
      typingTimer = setTimeout(function () { FM.socket.emit("typing", { conversation_id: conv, typing: false }); typingSent = false; }, 2000);
    });
  }
  if (fileInput) fileInput.addEventListener("change", function () {
    var fn = document.getElementById("fmFileName"); if (fn) fn.textContent = fileInput.files.length ? fileInput.files[0].name : "";
  });

  function poll() {
    if (!conv || (FM.socket && FM.socket.connected)) return;
    var url = "/messages/" + conv + "/history" + (lastId ? "?after=" + encodeURIComponent(lastId) : "");
    FM.api(url).then(function (d) {
      (d.messages || []).forEach(append);
      if (d.presence) setPresence(d.presence.online);
      if ((d.messages || []).length) markRead();
    }).catch(function () {});
  }
  function connect() {
    var s = FM.socket;
    if (!s) { pollTimer = setInterval(poll, 5000); return; }
    function join() { if (conv) s.emit("join_conversation", { conversation_id: conv }, function (ack) { if (ack && ack.ok && ack.presence) setPresence(ack.presence.online); markRead(); }); }
    s.on("connect", join); if (s.connected) join();
    s.on("message", function (m) { if (m.conversation_id === conv) { append(Object.assign({}, m, { mine: false })); markRead(); } });
    s.on("typing", function (p) {
      if (p.conversation_id !== conv || !typingEl) return;
      typingEl.textContent = p.typing ? "Typing…" : "";
    });
    s.on("presence", function (p) { if (p.user_id === root.dataset.partner) setPresence(p.online); document.querySelectorAll('[data-presence-user="' + p.user_id + '"]').forEach(function (el) { el.classList.toggle("on", !!p.online); }); });
    s.on("conversation_updated", function (p) {
      var row = document.querySelector('[data-conv-row="' + p.conversation_id + '"]');
      if (row) { var pv = row.querySelector("[data-preview]"); if (pv) pv.textContent = p.preview; var b = row.querySelector("[data-unread]"); if (b && p.conversation_id !== conv) { b.textContent = (parseInt(b.textContent, 10) || 0) + 1; b.hidden = false; } }
    });
    pollTimer = setInterval(poll, 10000);            // safety net while the socket is down
  }
  init();
  if (document.readyState === "complete") connect(); else window.addEventListener("load", connect);
})();
