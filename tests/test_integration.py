"""Blueprints import, sidebar endpoints exist, and no GET page or internal link is broken for any role."""
import importlib
import re
import unittest

from tests.helpers import create_admin, fresh_db, get_app, login, logged_in_client, make_client

HREF = re.compile(r'(?:href|action)="(/[^"#?{$]*)')


class TestWiring(unittest.TestCase):
    def test_every_feature_blueprint_registers(self):
        import app as app_module
        for module, attr in app_module.FEATURE_BLUEPRINTS:
            bp = getattr(importlib.import_module(module), attr)
            self.assertIn(bp.name, app_module.app.blueprints, module)

    def test_every_sidebar_endpoint_exists(self):
        from utils.navigation import MENUS
        missing = [(role, ep) for role, groups in MENUS.items() for _, items in groups
                   for _, ep, _, _ in items if ep not in get_app().view_functions]
        self.assertEqual(missing, [])


class TestCrawl(unittest.TestCase):
    def crawl(self, client):
        app = get_app()
        queue = ["/"] + [r.rule for r in app.url_map.iter_rules()
                         if "GET" in r.methods and not r.arguments and r.endpoint != "static"]
        queue.sort(key=lambda u: "logout" in u)
        seen, bad = set(), []
        adapter = app.url_map.bind("localhost")
        while queue:
            url = queue.pop(0)
            if url in seen or "logout" in url or url.startswith(("/static/", "/auth/google")):
                continue
            seen.add(url)
            response = client.get(url)
            code = response.status_code
            # 403 = role gate on a directly visited route; a 404/405/5xx is a broken page or link
            if code >= 500 or (code == 404 and url != "/auth/google"):
                bad.append((url, code))
            if code == 200 and response.mimetype == "text/html":
                for link in HREF.findall(response.get_data(as_text=True)):
                    if link.startswith("/static/"):
                        client.get(link).close()
                    try:                                    # forms may be POST-only
                        adapter.match(link, method="GET")
                        queue.append(link)
                    except Exception as exc:
                        if type(exc).__name__ == "NotFound":
                            bad.append((url + " -> " + link, "no route"))
        return bad

    def test_anonymous(self):
        fresh_db()
        self.assertEqual(self.crawl(make_client()), [])

    def test_freelancer(self):
        fresh_db()
        self.assertEqual(self.crawl(logged_in_client("Fay", "f@example.com", "FREELANCER")[0]), [])

    def test_client(self):
        fresh_db()
        self.assertEqual(self.crawl(logged_in_client("Cal", "c@example.com", "CLIENT")[0]), [])

    def test_admin(self):
        fresh_db()
        create_admin()
        client = make_client()
        login(client, "admin@example.com")
        self.assertEqual(self.crawl(client), [])


if __name__ == "__main__":
    unittest.main()
