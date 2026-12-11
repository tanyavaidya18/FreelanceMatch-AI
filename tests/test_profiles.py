"""Phase 21 tests: profile validation, completion score, portfolio, photo, profile pages."""
import io
import unittest
from bson import ObjectId

from tests.helpers import fresh_db, logged_in_client
from services import profile_service as pf


class ProfileUnitTests(unittest.TestCase):
    def test_normalize_url(self):
        self.assertEqual(pf.normalize_url(""), "")
        self.assertEqual(pf.normalize_url("https://github.com/me", pf.GITHUB_DOMAINS), "https://github.com/me")
        for bad in ("http://github.com/x", "javascript:alert(1)", "https://evil.com/x", "https://u:p@github.com/x"):
            with self.assertRaises(ValueError):
                pf.normalize_url(bad, pf.GITHUB_DOMAINS)

    def test_extras_parsing_and_errors(self):
        from werkzeug.datastructures import MultiDict
        form = MultiDict({"profile_v2": "1", "headline": "Dev", "availability_status": "Busy",
                "github_url": "https://github.com/me", "linkedin_url": "https://example.com/in/me",
                "exp_title": "Dev", "exp_company": "Acme", "exp_start": "2020-01", "exp_end": "2019-01"})
        update, errors, _ = pf.parse_freelancer_extras(form)
        self.assertEqual(update["headline"], "Dev")
        self.assertTrue(any("LinkedIn" in e for e in errors))
        self.assertTrue(any("cannot end before" in e for e in errors))
        self.assertEqual(pf.parse_freelancer_extras({}), ({}, [], {}))

    def test_completion(self):
        self.assertEqual(pf.completion({})["percent"], 0)
        self.assertEqual(pf.completion({"headline": "x", "photo_file_id": 1})["percent"],
                         sum(i[2] for i in pf.COMPLETION_ITEMS if i[0] in ("headline", "photo")))
        self.assertEqual(sum(i[2] for i in pf.COMPLETION_ITEMS), 100)


class ProfilePageTests(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()
        self.fc, self.fid = logged_in_client("Frank Free", "frank@example.com", "FREELANCER", csrf=False)
        self.cc, self.cid = logged_in_client("Cara Client", "cara@example.com", "CLIENT", csrf=False)

    def test_pages_render_and_message_button(self):
        for c, u in ((self.fc, "/freelancer/profile"), (self.cc, "/client/profile")):
            self.assertEqual(c.get(u).status_code, 200)
        self.assertEqual(self.cc.get(f"/freelancers/{self.fid}").status_code, 200)

    def test_profile_save_with_extras(self):
        r = self.fc.post("/freelancer/profile", data={
            "profile_v2": "1", "headline": "Python dev", "skills": "python, flask", "bio": "b" * 60,
            "github_url": "https://github.com/me", "availability_status": "Available",
            "exp_title": "Dev", "exp_company": "Acme", "exp_start": "2020-01",
            "cert_name": "AWS", "cert_issuer": "Amazon"})
        self.assertIn(r.status_code, (200, 302))
        doc = self.db.freelancers.find_one({"user_id": ObjectId(self.fid)})
        self.assertEqual(doc.get("headline"), "Python dev")
        self.assertEqual(len(doc.get("experience") or []), 1)
        bad = self.fc.post("/freelancer/profile", data={"profile_v2": "1", "skills": "python",
                                                        "github_url": "https://evil.com/x"})
        self.assertNotEqual(self.db.freelancers.find_one({"user_id": ObjectId(self.fid)}).get("github_url"),
                            "https://evil.com/x")
        self.assertIn(bad.status_code, (200, 400))

    def test_portfolio_crud_and_ownership(self):
        self.assertEqual(self.fc.get("/portfolio/").status_code, 200)
        self.assertEqual(self.cc.get("/portfolio/").status_code, 403)
        r = self.fc.post("/portfolio/add", data={"title": "Shop", "description": "d", "skills": "python",
                                                 "project_url": "https://example.com/shop"})
        self.assertEqual(r.status_code, 302)
        item = self.db.portfolios.find_one({})
        self.assertEqual(item["user_id"], ObjectId(self.fid))
        self.assertEqual(self.fc.post("/portfolio/add", data={"title": "", "project_url": "ftp://x"}).status_code, 400)
        other, _ = logged_in_client("Fay", "fay@example.com", "FREELANCER", csrf=False)
        self.assertEqual(other.post(f"/portfolio/{item['_id']}/delete").status_code, 404)
        self.assertEqual(self.db.portfolios.count_documents({}), 1)
        self.assertEqual(self.fc.get(f"/freelancers/{self.fid}").status_code, 200)
        self.fc.post(f"/portfolio/{item['_id']}/delete")
        self.assertEqual(self.db.portfolios.count_documents({}), 0)

    def test_photo_upload_and_reject_non_image(self):
        png = (b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
               b"\x00\x00\x00\rIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfe\xa7\x9a\x9e\xa8\x00\x00\x00\x00IEND\xaeB`\x82")
        bad = self.fc.post("/portfolio/photo", data={"photo": (io.BytesIO(b"not an image"), "a.png")},
                           content_type="multipart/form-data")
        self.assertIsNone(self.db.freelancers.find_one({"user_id": ObjectId(self.fid)}).get("photo_file_id"))
        self.assertIn(bad.status_code, (302, 400))
        ok = self.fc.post("/portfolio/photo", data={"photo": (io.BytesIO(png), "a.png")},
                          content_type="multipart/form-data")
        self.assertIn(ok.status_code, (302, 200))


if __name__ == "__main__":
    unittest.main()
