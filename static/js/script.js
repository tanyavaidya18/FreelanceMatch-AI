/**
 * FreelanceMatch — global front-end JS
 * Only handles minor UI polish (navbar shadow on scroll). All real
 * validation and business logic happens server-side.
 */

document.addEventListener("DOMContentLoaded", () => {
  const navbar = document.querySelector(".fm-navbar");

  const updateNavbarShadow = () => {
    if (!navbar) return;
    if (window.scrollY > 8) {
      navbar.style.boxShadow = "0 6px 20px rgba(16, 22, 43, 0.06)";
    } else {
      navbar.style.boxShadow = "none";
    }
  };

  updateNavbarShadow();
  window.addEventListener("scroll", updateNavbarShadow);
});


/* =====================================================================
   PHASE 14 - UI helpers. Progressive enhancement only: every page still
   works without JavaScript, and the SERVER remains the authority for all
   validation and permissions.
   ===================================================================== */
(function () {
  "use strict";

  var overlay = document.getElementById("fmLoading");
  var overlayText = document.getElementById("fmLoadingText");

  function showLoading(message) {
    if (!overlay) return;
    if (overlayText && message) overlayText.textContent = message;
    overlay.hidden = false;
  }
  function hideLoading() { if (overlay) overlay.hidden = true; }

  // Coming back with the Back button must not leave a spinner or a half-submitted form behind.
  window.addEventListener("pageshow", function () {
    hideLoading();
    document.querySelectorAll("form[data-fm-submitting]").forEach(function (form) {
      delete form.dataset.fmSubmitting;
      form.querySelectorAll(".is-loading").forEach(function (el) { el.classList.remove("is-loading"); });
    });
  });

  // Slow pages (recommendations): show a loading state when such a link is clicked.
  document.addEventListener("click", function (event) {
    var link = event.target.closest && event.target.closest("a[data-fm-loading]");
    if (!link || event.defaultPrevented || event.button !== 0) return;
    if (event.metaKey || event.ctrlKey || event.shiftKey || link.target === "_blank") return;
    showLoading(link.getAttribute("data-fm-loading"));
  });

  // ---- inline form validation messages (browser rules: required, type, min/max, minlength...) ----
  function fieldError(field) {
    var holder = field.closest(".mb-3, .col-12, .col-md-4, .col-md-6, .col-sm-6, div") || field.parentElement;
    var message = holder.querySelector(":scope > .fm-field-error");
    if (!message) {
      message = document.createElement("div");
      message.className = "fm-field-error";
      message.setAttribute("role", "alert");
      field.insertAdjacentElement("afterend", message);
      if (field.parentElement && field.parentElement.classList.contains("fm-password-wrap")) {
        field.parentElement.insertAdjacentElement("afterend", message);
      }
    }
    return message;
  }
  function clearError(field) {
    field.classList.remove("is-invalid");
    var next = field.nextElementSibling || (field.parentElement && field.parentElement.nextElementSibling);
    if (next && next.classList && next.classList.contains("fm-field-error")) next.remove();
  }

  document.addEventListener("input", function (event) {
    if (event.target.classList && event.target.classList.contains("is-invalid")) clearError(event.target);
  });

  document.addEventListener("submit", function (event) {
    var form = event.target;
    if (!(form instanceof HTMLFormElement) || (form.method || "").toLowerCase() !== "post") return;

    // 1. show friendly messages instead of sending an obviously invalid form
    var firstInvalid = null;
    form.querySelectorAll("input, textarea, select").forEach(function (field) {
      if (field.type === "hidden" || field.disabled || field.checkValidity()) return;
      field.classList.add("is-invalid");
      fieldError(field).textContent = field.validationMessage;
      if (!firstInvalid) firstInvalid = field;
    });
    if (firstInvalid) {
      event.preventDefault();
      firstInvalid.focus();
      return;
    }

    // 2. ignore a second click while the first request is in flight
    if (form.dataset.fmSubmitting) { event.preventDefault(); return; }
    form.dataset.fmSubmitting = "1";
    // Do NOT disable the button: a disabled submit button would not send its name/value
    // (the application status buttons rely on that).
    var button = event.submitter || form.querySelector("button[type=submit]");
    if (button) button.classList.add("is-loading");
    if (form.hasAttribute("data-fm-loading")) showLoading(form.getAttribute("data-fm-loading"));
  });

  // Success messages disappear on their own; warnings and errors stay until closed.
  document.querySelectorAll(".fm-flash--success").forEach(function (flash) {
    setTimeout(function () { flash.remove(); }, 6000);
  });
})();
