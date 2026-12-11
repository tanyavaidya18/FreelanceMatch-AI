import io
import os
import tempfile
import unittest

from tests.helpers import (create_admin, fresh_db, logged_in_client, login, make_client, post_form, post_json, register)

import utils.db as dbm
from ml import resume_parser as rp

RESUME = """Jane Doe
jane.doe@example.com | +91 98765 43210 | linkedin.com/in/janedoe | github.com/janedoe

Summary
Backend developer with 3 years of experience.

Skills
Python, Flask, MongoDB, Docker, REST API, Git

Experience
Backend Developer, Acme Corp  Jan 2021 - Dec 2023
- Built Flask APIs serving 10000 users

Education
B.Tech in Computer Science, Example University 2016 - 2020

Projects
FreelanceMatch
Resume Analyzer

Certifications
AWS Certified Cloud Practitioner
"""


def make_pdf(text=RESUME):
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(40, 40, 560, 800), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def make_docx(text=RESUME):
    import docx
    d = docx.Document()
    for line in text.splitlines():
        d.add_paragraph(line)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


class ParserTests(unittest.TestCase):
    def test_pdf_and_docx_parse(self):
        for data, ext in ((make_pdf(), "pdf"), (make_docx(), "docx")):
            parsed = rp.parse_resume(rp.extract_text(data, ext))
            for skill in ("Python", "Flask", "MongoDB", "Docker"):
                self.assertIn(skill, parsed["skills"])
            self.assertEqual(parsed["contact"]["email"], "jane.doe@example.com")
            self.assertTrue(parsed["education"])
            self.assertGreaterEqual(parsed["experience"]["years"], 2.5)
            self.assertTrue(parsed["certifications"])
            self.assertEqual(len(parsed["projects"]), 2)

    def test_completeness_breakdown(self):
        c = rp.completeness(rp.parse_resume(RESUME))
        self.assertGreater(c["score"], 80)
        empty = rp.completeness(rp.parse_resume("hello world nothing useful here at all today"))
        self.assertLess(empty["score"], 10)
        self.assertTrue(empty["tips"])

    def test_unreadable(self):
        with self.assertRaises(rp.ResumeError):
            rp.extract_text(b"not a pdf", "pdf")


class ResumeRouteTests(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()
        self.tmp = tempfile.mkdtemp()
        app = make_client().application
        self._old = app.config.get("UPLOAD_ROOT")
        app.config["UPLOAD_ROOT"] = self.tmp
        self.client, self.uid = logged_in_client("Jane", "jane@example.com", "FREELANCER")

    def tearDown(self):
        make_client().application.config["UPLOAD_ROOT"] = self._old

    def upload(self, client=None, name="cv.pdf", data=None, **kw):
        client = client or self.client
        return post_form(client, "/resume/upload", {"resume": (io.BytesIO(data if data is not None else make_pdf()), name)},
                         content_type="multipart/form-data", **kw)

    def test_upload_preview_download(self):
        r = self.upload()
        self.assertEqual(r.status_code, 302)
        self.assertEqual(self.db.resumes.count_documents({}), 1)
        page = self.client.get("/resume/").get_data(as_text=True)
        self.assertIn("Completeness", page)
        self.assertIn("jane.doe@example.com", self.client.get("/resume/preview").get_data(as_text=True))
        row = self.db.resumes.find_one()
        self.assertEqual(self.client.get(f"/files/{row['file_id']}").status_code, 200)
        self.assertEqual(self.client.get("/resume/recommendations").status_code, 200)

    def test_docx_upload(self):
        self.upload(name="cv.docx", data=make_docx())
        self.assertEqual(self.db.resumes.count_documents({}), 1)

    def test_rejections(self):
        self.upload(name="cv.pdf", data=b"MZ fake executable" * 10)
        self.upload(name="cv.exe", data=make_pdf())
        self.upload(name="cv.png", data=make_pdf())
        big = make_pdf() + b" " * (6 * 1024 * 1024)
        self.upload(name="cv.pdf", data=big)
        self.upload(name="cv.docx", data=b"PK\x03\x04junk")
        self.assertEqual(self.db.resumes.count_documents({}), 0)
        self.assertEqual(self.db.files.count_documents({}), 0)

    def test_replace_deletes_old(self):
        self.upload()
        old = self.db.resumes.find_one()
        self.upload(name="new.pdf", data=make_pdf(RESUME + "\nKubernetes"))
        self.assertEqual(self.db.resumes.count_documents({}), 1)
        self.assertIsNone(self.db.files.find_one({"_id": old["file_id"]}))
        self.assertEqual(self.db.files.count_documents({}), 1)
        self.assertEqual(len(os.listdir(os.path.join(self.tmp, "resume"))), 1)

    def test_delete(self):
        self.upload()
        r = post_form(self.client, "/resume/delete")
        self.assertEqual(r.status_code, 302)
        self.assertEqual(self.db.resumes.count_documents({}), 0)
        self.assertEqual(self.db.files.count_documents({}), 0)
        self.assertEqual(os.listdir(os.path.join(self.tmp, "resume")), [])

    def test_review_merge_is_additive(self):
        self.db.freelancers.update_one({"user_id": __import__("bson").ObjectId(self.uid)},
                                       {"$set": {"skills": ["Python", "Figma"], "experience_years": 5}})
        self.upload()
        before = self.db.freelancers.find_one({"user_id": __import__("bson").ObjectId(self.uid)})
        r = post_form(self.client, "/resume/review", {"skills": ["Flask", "Python", "NotInResume"],
                                                       "extra_skills": "Technical Writing", "years": "3"})
        self.assertEqual(r.status_code, 302)
        after = self.db.freelancers.find_one({"user_id": before["user_id"]})
        self.assertEqual(after["skills"].count("Python"), 1)
        self.assertIn("Figma", after["skills"])
        self.assertIn("Flask", after["skills"])
        self.assertIn("Technical Writing", after["skills"])
        self.assertNotIn("NotInResume", after["skills"])
        self.assertNotIn("Docker", after["skills"])          # not ticked -> not added
        self.assertEqual(after["experience_years"], 5)       # never lowered
        post_form(self.client, "/resume/review", {"years": "7"})
        self.assertEqual(self.db.freelancers.find_one({"user_id": before["user_id"]})["experience_years"], 7)
        self.assertEqual(self.db.resumes.find_one()["status"], "REVIEWED")

    def test_compare(self):
        self.upload()
        r = post_form(self.client, "/resume/compare", {"source": "text",
                      "text": "We need a developer with Python, Flask, Docker and Kubernetes experience for APIs."})
        html = r.get_data(as_text=True)
        self.assertEqual(r.status_code, 200)
        self.assertIn("Kubernetes", html)
        self.assertIn("3 of 4", html)
        from bson import ObjectId
        pid = self.db.projects.insert_one({"title": "API job", "description": "build api", "status": "OPEN",
                                           "required_skills": ["Python", "Kubernetes"]}).inserted_id
        r = self.client.get(f"/resume/compare?project_id={pid}")
        self.assertIn("1 of 2", r.get_data(as_text=True))
        self.assertIn("API job", self.client.get("/resume/recommendations").get_data(as_text=True))

    def test_authorization(self):
        self.upload()
        client_user, _ = logged_in_client("Cli", "cli@example.com", "CLIENT")
        for url in ("/resume/", "/resume/preview", "/resume/review", "/resume/compare", "/resume/recommendations"):
            self.assertEqual(client_user.get(url).status_code, 403, url)
        self.assertEqual(self.upload(client=client_user).status_code, 403)
        other, _ = logged_in_client("Bob", "bob@example.com", "FREELANCER")
        self.assertNotIn("jane.doe@example.com", other.get("/resume/preview", follow_redirects=True).get_data(as_text=True))
        post_form(other, "/resume/delete")
        self.assertEqual(self.db.resumes.count_documents({}), 1)       # Bob cannot delete Jane's resume
        row = self.db.resumes.find_one()
        self.assertEqual(other.get(f"/files/{row['file_id']}").status_code, 403)
        create_admin()
        admin = make_client()
        login(admin, "admin@example.com")
        self.assertEqual(admin.get("/resume/preview").status_code, 403)
        anon = make_client()
        self.assertEqual(anon.get("/resume/").status_code, 302)

    def test_csrf(self):
        strict = make_client(csrf=True)
        login(strict, "jane@example.com")
        r = strict.post("/resume/delete")
        self.assertIn(r.status_code, (400, 403))
        r = strict.post("/resume/upload", data={"resume": (io.BytesIO(make_pdf()), "cv.pdf")}, content_type="multipart/form-data")
        self.assertIn(r.status_code, (400, 403))
        self.assertEqual(self.db.resumes.count_documents({}), 0)


if __name__ == "__main__":
    unittest.main()
