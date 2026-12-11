/* Real-time layer shared by every signed-in page: connects Socket.IO once, joins the user's room, and updates
   the notification / message badges and toasts. The messaging page (static/js/messaging.js) reuses window.FM.socket. */
(function () {
  "use strict";
  var FM = window.FM = window.FM || {};
  function start() {
    if (typeof io === "undefined") return;                    // CDN blocked: the app still works (badges update on reload)
    var socket = FM.socket = io({ transports: ["websocket", "polling"], withCredentials: true, auth: { csrf: FM.csrf ? FM.csrf() : "" } });
    socket.on("notification", function (n) {
      if (FM.setBadge) FM.setBadge("notifications", n.unread || 0);
      if (FM.toast && n.title) FM.toast(n.title + (n.body ? " — " + n.body : ""), "info");
      document.dispatchEvent(new CustomEvent("fm:notification", { detail: n }));
    });
    socket.on("unread_messages", function (p) { if (FM.setBadge) FM.setBadge("messages", p.count || 0); });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
