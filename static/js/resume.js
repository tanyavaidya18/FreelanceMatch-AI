(function () {
  "use strict";
  var file = document.getElementById("resumeFile"), err = document.getElementById("resumeFileError");
  if (file) file.addEventListener("change", function () {
    var f = file.files[0]; if (!err) return; err.textContent = "";
    if (!f) return;
    if (!/\.(pdf|docx)$/i.test(f.name)) { err.textContent = "Only PDF or DOCX files are accepted."; file.value = ""; }
    else if (f.size > 5 * 1024 * 1024) { err.textContent = "The file is larger than 5 MB."; file.value = ""; }
  });
  function setAll(v) { document.querySelectorAll('#reviewForm input[name="skills"]:not(:disabled)').forEach(function (c) { c.checked = v; }); }
  var a = document.querySelector("[data-check-all]"), n = document.querySelector("[data-check-none]");
  if (a) a.addEventListener("click", function () { setAll(true); });
  if (n) n.addEventListener("click", function () { setAll(false); });
  document.querySelectorAll("form[data-confirm]").forEach(function (f) {
    f.addEventListener("submit", function (e) { if (!window.confirm(f.getAttribute("data-confirm"))) e.preventDefault(); });
  });
})();
