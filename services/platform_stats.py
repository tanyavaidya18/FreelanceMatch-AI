"""Real counts for the public landing page. Every number is read from the database; on any error the page just
omits the numbers (it never shows made-up figures)."""

import logging

from utils.db import get_db

logger = logging.getLogger(__name__)


def public_counts():
    try:
        db = get_db()
        counts = {
            "freelancers": db.users.count_documents({"role": "FREELANCER"}),
            "clients": db.users.count_documents({"role": "CLIENT"}),
            "open_projects": db.projects.count_documents({"status": "OPEN"}),
            "market_jobs": db.api_jobs.estimated_document_count(),
        }
        return counts if any(counts.values()) else None
    except Exception:
        logger.debug("Landing page counts unavailable", exc_info=True)
        return None
