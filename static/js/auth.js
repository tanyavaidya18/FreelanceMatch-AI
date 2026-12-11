/**
 * FreelanceMatch — Auth pages JS
 * Handles only the password visibility toggle. All real validation
 * happens server-side (utils/security.py) - this is a UX convenience only.
 */

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".fm-password-toggle").forEach((button) => {
    button.addEventListener("click", () => {
      const targetId = button.getAttribute("data-toggle-target");
      const input = document.getElementById(targetId);
      const icon = button.querySelector("i");
      if (!input) return;

      const showing = input.type === "text";
      input.type = showing ? "password" : "text";
      if (icon) {
        icon.classList.toggle("fa-eye", showing);
        icon.classList.toggle("fa-eye-slash", !showing);
      }
    });
  });
});
