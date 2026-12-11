"""
Sidebar navigation (Phase 24). One place defines the menu for every role. An item whose endpoint is not registered
is skipped (so a disabled feature never produces a dead link).  Endpoint names are the contract between modules.
"""

from flask import request, session, url_for

# (label, endpoint, font-awesome icon, badge key or None)
_FREELANCER = [
    ("Overview", [("Dashboard", "freelancer.dashboard", "gauge", None),
                  ("My Profile", "freelancer.profile", "id-card", None),
                  ("Portfolio", "portfolio.manage", "images", None)]),
    ("Find work", [("AI Recommendations", "freelancer.recommended_projects", "wand-magic-sparkles", None),
                   ("Browse Projects", "projects.browse", "briefcase", None),
                   ("Upwork Jobs", "jobs.browse", "globe", None),
                   ("My Applications", "applications.mine", "paper-plane", None)]),
    ("AI tools", [("Resume Analyzer", "resume.index", "file-lines", None),
                  ("Skill Gap", "skillgap.index", "chart-simple", None),
                  ("Writing Assistant", "assistant.index", "pen-nib", None),
                  ("Budget Estimator", "budget.index", "coins", None)]),
    ("Work", [("Workspaces", "workspace.index", "diagram-project", None),
              ("Messages", "messaging.inbox", "comments", "messages"),
              ("Notifications", "notifications.center", "bell", "notifications"),
              ("Reviews", "reviews.mine", "star", None)]),
]
_CLIENT = [
    ("Overview", [("Dashboard", "client.dashboard", "gauge", None),
                  ("Company Profile", "client.profile", "building", None)]),
    ("Hiring", [("Post a Project", "client.create_project_route", "plus", None),
                ("My Projects", "client.my_projects", "list-check", None),
                ("Applications", "applications.received", "inbox", None),
                ("Browse Freelancers", "freelancers.browse", "magnifying-glass", None),
                ("Upwork Jobs", "jobs.browse", "globe", None)]),
    ("AI tools", [("Writing Assistant", "assistant.index", "pen-nib", None),
                  ("Budget Estimator", "budget.index", "coins", None)]),
    ("Work", [("Workspaces", "workspace.index", "diagram-project", None),
              ("Messages", "messaging.inbox", "comments", "messages"),
              ("Notifications", "notifications.center", "bell", "notifications"),
              ("Reviews", "reviews.mine", "star", None)]),
]
_ADMIN = [
    ("Platform", [("Dashboard", "admin.dashboard", "gauge", None),
                  ("Analytics", "admin.analytics_page", "chart-column", None),
                  ("Model Evaluation", "admin.evaluation_page", "flask-vial", None)]),
    ("Moderation", [("Flagged Jobs", "admin_ai.flagged", "flag", None),
                    ("Reported Users", "admin_ai.reports", "user-shield", None),
                    ("Audit Log", "admin_ai.audit", "clipboard-list", None),
                    ("Notifications", "notifications.center", "bell", "notifications")]),
]
MENUS = {"FREELANCER": _FREELANCER, "CLIENT": _CLIENT, "ADMIN": _ADMIN}


def build_menu(app, role):
    groups = []
    for title, items in MENUS.get(role, []):
        rendered = []
        for label, endpoint, icon, badge in items:
            if endpoint not in app.view_functions:
                continue
            url = url_for(endpoint)
            active = request.path == url or (len(url) > 1 and request.path.startswith(url.rstrip("/") + "/")
                                             and endpoint.split(".")[0] == (request.endpoint or "").split(".")[0])
            rendered.append({"label": label, "url": url, "icon": icon, "badge": badge, "active": active})
        if rendered:
            groups.append({"title": title, "items": rendered})
    return groups


def init_navigation(app):
    @app.context_processor
    def inject_navigation():
        role = session.get("role")
        if "user_id" not in session:
            return {"nav_groups": [], "badge_counts": {}}
        counts = {"notifications": 0, "messages": 0}
        try:
            from services.notification_service import unread_count
            counts["notifications"] = unread_count(session["user_id"])
            if "messaging.inbox" in app.view_functions:
                from services.messaging_service import unread_total
                counts["messages"] = unread_total(session["user_id"])
        except Exception:                                  # the menu must render even if a count fails
            pass
        return {"nav_groups": build_menu(app, role), "badge_counts": counts,
                "has_endpoint": lambda name: name in app.view_functions}
