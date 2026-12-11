"""Static accessibility / safety checklist over the templates and stylesheet."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "templates").rglob("*.html")}


class TestUiChecklist(unittest.TestCase):
    def test_base_viewport_and_skip_link(self):
        self.assertIn('name="viewport"', TEMPLATES["base.html"])
        self.assertRegex(TEMPLATES["base.html"] + TEMPLATES["_navbar.html"], r"(?i)skip to")

    def test_no_safe_filter(self):
        self.assertEqual([n for n, t in TEMPLATES.items() if re.search(r"\|\s*safe\b", t)], [])

    def test_inputs_have_labels(self):
        bad = []
        for name, text in TEMPLATES.items():
            labelled = set(re.findall(r'<label[^>]*\sfor="([^"]+)"', text))
            wrapped = " ".join(re.findall(r"<label\b.*?</label>", text, re.S))
            for tag in re.findall(r"<(?:input|select|textarea)\b(?:\{\{.*?\}\}|\{%.*?%\}|[^>])*>", text, re.S):
                if re.search(r'type="(hidden|submit|button)"', tag) or "aria-label" in tag or tag in wrapped:
                    continue
                ident = re.search(r'\sid="([^"]+)"', tag)
                if not ident or ident.group(1) not in labelled:
                    bad.append(f"{name}: {tag[:90]}")
        self.assertEqual(bad, [])

    def test_icon_only_buttons_have_aria(self):
        bad = [f"{n}: {a[:80]}" for n, t in TEMPLATES.items()
               for a, body in re.findall(r"<button\b([^>]*)>(.*?)</button>", t, re.S)
               if re.fullmatch(r"\s*<i\b[^>]*></i>\s*", body) and "aria-label" not in a]
        self.assertEqual(bad, [])

    def test_dark_mode_tokens(self):
        css = (ROOT / "static/css/app.css").read_text(encoding="utf-8")
        self.assertRegex(css, r"data-(bs-)?theme")


if __name__ == "__main__":
    unittest.main()
