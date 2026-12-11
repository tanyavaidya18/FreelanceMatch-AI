"""Phase 21 tests: reviews (two-way, immutable, ratings) and the public client profile."""
import unittest
from bson import ObjectId

from tests._wsfix import setup_hired
from tests.helpers import login, make_client, register


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.db, self.cc, self.cid, self.fc, self.fid, self.pid, self.aid = setup_hired()
        self.url = f"/reviews/new/{self.pid}"

    def _complete(self):
        w = f"/workspace/{self.pid}"
        self.cc.post(w + "/complete")
        self.assertEqual(self.db.project_contracts.find_one({})["status"], "COMPLETED")

    def test_requires_completed_contract(self):
        self.assertEqual(self.fc.post(self.url, data={"rating": "5"}).status_code, 302)
        self.assertEqual(self.db.reviews.count_documents({}), 0)

    def test_two_way_unique_immutable_and_rating(self):
        self._complete()
        self.assertEqual(self.fc.get(self.url).status_code, 200)
        r = self.fc.post(self.url, data={"rating": "4", "comment": "Great <b>client</b>"})
        self.assertEqual(r.status_code, 302)
        r = self.cc.post(self.url, data={"rating": "5", "comment": "Excellent"})
        self.assertEqual(r.status_code, 302)
        self.assertEqual(self.db.reviews.count_documents({}), 2)
        # duplicate is refused and the stored review is unchanged
        self.fc.post(self.url, data={"rating": "1"})
        self.assertEqual(self.db.reviews.count_documents({"reviewer_id": ObjectId(self.fid)}), 1)
        self.assertEqual(self.db.reviews.find_one({"reviewer_id": ObjectId(self.fid)})["rating"], 4)
        fr = self.db.freelancers.find_one({"user_id": ObjectId(self.fid)})
        cl = self.db.clients.find_one({"user_id": ObjectId(self.cid)})
        self.assertEqual(fr.get("review_count"), 1)
        self.assertEqual(fr.get("rating"), 5)
        self.assertEqual(cl.get("review_count"), 1)
        self.assertEqual(self.db.notifications.count_documents({"type": "review"}), 2)
        self.assertEqual(self.cc.get("/reviews/").status_code, 200)
        page = self.cc.get(f"/clients/{self.cid}")
        self.assertEqual(page.status_code, 200)
        self.assertNotIn(b"<b>client</b>", self.fc.get(f"/clients/{self.cid}").data)

    def test_validation(self):
        self._complete()
        for bad in ("0", "6", "abc", "4.5", ""):
            self.fc.post(self.url, data={"rating": bad})
        self.fc.post(self.url, data={"rating": "3", "comment": "x" * 1001})
        self.assertEqual(self.db.reviews.count_documents({}), 0)

    def test_outsider_and_unknown(self):
        self._complete()
        out = make_client(csrf=False)
        register("Oscar", "o@example.com", "FREELANCER")
        login(out, "o@example.com")
        self.assertEqual(out.get(self.url).status_code, 403)
        self.assertEqual(out.post(self.url, data={"rating": "5"}).status_code, 403)
        self.assertEqual(out.get(f"/reviews/new/{ObjectId()}").status_code, 404)
        self.assertEqual(out.get(f"/clients/{ObjectId()}").status_code, 404)

    def test_service_rating_parse(self):
        from services.review_service import parse_rating
        self.assertEqual([parse_rating(x) for x in (1, "5", True, 5.5, 0, 6, None)], [1, 5, None, None, None, None, None])


if __name__ == "__main__":
    unittest.main()
