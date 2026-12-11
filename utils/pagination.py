"""
Small pagination helper shared by projects/freelancers/jobs search routes.
Keeps the page-number math (and its edge cases) in one place.
"""

import math


def paginate(total, page, per_page=20):
    """
    Given a total result count and the requested page, return a dict with
    everything a template needs to render Previous/1/2/3/Next controls.
    Clamps page to a valid range instead of erroring on an out-of-range value.
    """
    total_pages = max(1, math.ceil(total / per_page)) if per_page else 1
    page = max(1, min(page, total_pages))

    return {
        "page": page,
        "per_page": per_page,
        "total": total,
        "total_pages": total_pages,
        "has_prev": page > 1,
        "has_next": page < total_pages,
        "prev_page": page - 1,
        "next_page": page + 1,
    }


def parse_page_arg(request_args, default=1):
    try:
        page = int(request_args.get("page", default))
    except (TypeError, ValueError):
        page = default
    return max(1, page)
