/* Kanban for the project workspace (Phase 22): drag and drop plus keyboard-accessible move buttons.
   Both call POST .../tasks/<id>/move with JSON {status} and the CSRF header; the server re-checks that the user is a
   participant. The board is only moved after the server says ok. Text is never inserted as HTML. */
(function () {
  "use strict";
  var board = document.getElementById("wsKanban");
  if (!board || board.dataset.active !== "true") return;
  var msg = document.getElementById("wsKanbanMsg");
  var csrf = function () { var m = document.querySelector('meta[name="csrf-token"]'); return m ? m.content : ""; };
  var dragged = null;

  function say(text, bad) { if (msg) { msg.textContent = text; msg.className = "small mt-2 " + (bad ? "text-danger" : "text-muted"); } }
  function recount() {
    board.querySelectorAll(".fm-kanban-col").forEach(function (col) {
      var n = col.querySelectorAll(".ws-card").length, c = col.querySelector("[data-count]"); if (c) c.textContent = n;
    });
  }
  function buttonsFor(card, status) {
    card.querySelectorAll(".ws-move").forEach(function (b) { b.hidden = b.dataset.to === status; });
  }
  function move(card, status) {
    if (!card || card.dataset.status === status) return;
    var url = board.dataset.moveUrl.replace("TASKID", encodeURIComponent(card.dataset.task));
    return fetch(url, { method: "POST", credentials: "same-origin",
      headers: { "Content-Type": "application/json", "Accept": "application/json", "X-CSRF-Token": csrf() },
      body: JSON.stringify({ status: status }) })
      .then(function (r) { return r.json().then(function (j) { return { ok: r.ok, j: j }; }); })
      .then(function (res) {
        if (!res.ok || !res.j.ok) throw new Error(res.j.error || "Could not move the task.");
        var col = board.querySelector('.fm-kanban-col[data-status="' + status + '"]');
        col.appendChild(card); card.dataset.status = status; buttonsFor(card, status); recount();
        say("Moved “" + card.querySelector("strong").textContent + "” to " + col.getAttribute("aria-label") + ".");
        var focus = card.querySelector(".ws-move:not([hidden])"); if (focus) focus.focus();
      })
      .catch(function (err) { say(err.message, true); if (window.FM && FM.toast) FM.toast(err.message, "danger"); });
  }

  board.addEventListener("click", function (e) {
    var b = e.target.closest(".ws-move"); if (!b) return;
    move(b.closest(".ws-card"), b.dataset.to);
  });
  board.addEventListener("dragstart", function (e) {
    var card = e.target.closest(".ws-card"); if (!card) return;
    dragged = card; card.classList.add("dragging");
    e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", card.dataset.task);
  });
  board.addEventListener("dragend", function () { if (dragged) dragged.classList.remove("dragging"); dragged = null; board.querySelectorAll(".drag-over").forEach(function (c) { c.classList.remove("drag-over"); }); });
  board.querySelectorAll(".fm-kanban-col").forEach(function (col) {
    col.addEventListener("dragover", function (e) { if (dragged) { e.preventDefault(); col.classList.add("drag-over"); } });
    col.addEventListener("dragleave", function () { col.classList.remove("drag-over"); });
    col.addEventListener("drop", function (e) { e.preventDefault(); col.classList.remove("drag-over"); if (dragged) move(dragged, col.dataset.status); });
  });
  board.querySelectorAll(".ws-card").forEach(function (c) { buttonsFor(c, c.dataset.status); });
})();
