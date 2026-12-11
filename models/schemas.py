"""
Collection schema reference for FreelanceMatch.
Documentation + optional JSON Schema validators. No data is inserted here.
"""

COLLECTION_NAMES = [
    "users", "freelancers", "clients", "projects", "applications",
    "recommendations", "saved_projects", "saved_freelancers", "api_jobs",
    "evaluation_reports",      # Phase 13: append-only model-evaluation reports
]

# Phases 15-24. Created by utils/migrate.py (idempotent, additive; never drops or rewrites existing data).
NEW_COLLECTION_NAMES = [
    "resumes", "messages", "conversations", "notifications", "portfolios", "reviews", "milestones", "tasks",
    "project_contracts", "user_activity", "skill_gap_reports", "chatbot_history", "flagged_jobs", "audit_logs",
    "files", "auth_tokens", "user_blocks", "user_reports", "embedding_cache",
]
ALL_COLLECTION_NAMES = COLLECTION_NAMES + NEW_COLLECTION_NAMES

USER_ROLES = ["CLIENT", "FREELANCER", "ADMIN"]
# WITHDRAWN added in Phase 12 (a freelancer can withdraw their own application).
APPLICATION_STATUSES = ["PENDING", "SHORTLISTED", "ACCEPTED", "REJECTED", "WITHDRAWN"]
# Phase 22 adds UNDER_REVIEW / COMPLETED / CANCELLED. CLOSED is kept: Phases 5-14 use it ("no longer accepting applications").
PROJECT_STATUSES = ["OPEN", "IN_PROGRESS", "UNDER_REVIEW", "COMPLETED", "CANCELLED", "CLOSED"]
CONTRACT_STATUSES = ["IN_PROGRESS", "UNDER_REVIEW", "COMPLETED", "CANCELLED"]
MILESTONE_STATUSES = ["PENDING", "IN_PROGRESS", "SUBMITTED", "APPROVED", "REVISION_REQUIRED"]
TASK_STATUSES = ["TODO", "IN_PROGRESS", "DONE"]
FLAG_STATUSES = ["PENDING_REVIEW", "CONFIRMED_SUSPICIOUS", "DISMISSED"]
REPORT_STATUSES = ["OPEN", "REVIEWED", "DISMISSED", "ACTION_TAKEN"]
BUDGET_TYPES = ["FIXED", "HOURLY"]
EXPERIENCE_LEVELS = ["ENTRY", "INTERMEDIATE", "EXPERT"]

USERS_VALIDATOR = {
    "$jsonSchema": {
        "bsonType": "object",
        "required": ["name", "email", "password_hash", "role", "created_at"],
        "properties": {
            "name": {"bsonType": "string"},
            "email": {"bsonType": "string"},
            "password_hash": {"bsonType": "string"},
            "role": {"enum": USER_ROLES},
            "created_at": {"bsonType": "date"},
            "updated_at": {"bsonType": ["date", "null"]},
        },
    }
}

PROJECTS_VALIDATOR = {
    "$jsonSchema": {
        "bsonType": "object",
        "required": ["title", "description", "status", "created_at"],
        "properties": {
            "title": {"bsonType": "string"},
            "description": {"bsonType": "string"},
            "budget_type": {"enum": BUDGET_TYPES + [None]},
            "status": {"enum": PROJECT_STATUSES},
            "created_at": {"bsonType": "date"},
            "updated_at": {"bsonType": ["date", "null"]},
        },
    }
}

APPLICATIONS_VALIDATOR = {
    "$jsonSchema": {
        "bsonType": "object",
        "required": ["project_id", "freelancer_id", "status", "applied_at"],
        "properties": {
            "status": {"enum": APPLICATION_STATUSES},
            "applied_at": {"bsonType": "date"},
            "created_at": {"bsonType": "date"},
            "updated_at": {"bsonType": ["date", "null"]},
        },
    }
}

def _validator(required, properties):
    return {"$jsonSchema": {"bsonType": "object", "required": required, "properties": properties}}


_DATE = {"bsonType": "date"}
_OID = {"bsonType": "objectId"}
_STR = {"bsonType": "string"}

# Validators for the new collections: required fields and types only (moderate level: existing rows are never
# rejected retroactively). Application code remains the main validator.
NEW_VALIDATORS = {
    "resumes": _validator(["user_id", "file_id", "uploaded_at"],
                          {"user_id": _OID, "file_id": _OID, "uploaded_at": _DATE,
                           "status": {"enum": ["UPLOADED", "REVIEWED", "APPLIED"]}}),
    "messages": _validator(["conversation_id", "sender_id", "created_at"],
                           {"conversation_id": _OID, "sender_id": _OID, "body": _STR, "created_at": _DATE}),
    "conversations": _validator(["participants", "created_at"],
                                {"participants": {"bsonType": "array"}, "created_at": _DATE}),
    "notifications": _validator(["user_id", "type", "read", "created_at"],
                                {"user_id": _OID, "type": _STR, "read": {"bsonType": "bool"}, "created_at": _DATE}),
    "portfolios": _validator(["user_id", "title", "created_at"], {"user_id": _OID, "title": _STR, "created_at": _DATE}),
    "reviews": _validator(["project_id", "reviewer_id", "reviewee_id", "rating", "created_at"],
                          {"project_id": _OID, "reviewer_id": _OID, "reviewee_id": _OID,
                           "rating": {"bsonType": ["int", "long", "double"], "minimum": 1, "maximum": 5},
                           "created_at": _DATE}),
    "milestones": _validator(["project_id", "title", "status", "created_at"],
                             {"project_id": _OID, "title": _STR, "status": {"enum": MILESTONE_STATUSES},
                              "created_at": _DATE}),
    "tasks": _validator(["project_id", "title", "status", "created_at"],
                        {"project_id": _OID, "title": _STR, "status": {"enum": TASK_STATUSES}, "created_at": _DATE}),
    "project_contracts": _validator(["project_id", "client_id", "freelancer_id", "status", "created_at"],
                                    {"project_id": _OID, "client_id": _OID, "freelancer_id": _OID,
                                     "status": {"enum": CONTRACT_STATUSES}, "created_at": _DATE}),
    "user_activity": _validator(["action", "created_at"], {"action": _STR, "created_at": _DATE}),
    "skill_gap_reports": _validator(["user_id", "created_at"], {"user_id": _OID, "created_at": _DATE}),
    "chatbot_history": _validator(["user_id", "role", "created_at"],
                                  {"user_id": _OID, "role": {"enum": ["user", "assistant"]}, "created_at": _DATE}),
    "flagged_jobs": _validator(["source", "risk_score", "status", "created_at"],
                               {"source": {"enum": ["project", "api_job"]},
                                "risk_score": {"bsonType": ["int", "long", "double"], "minimum": 0, "maximum": 100},
                                "status": {"enum": FLAG_STATUSES}, "created_at": _DATE}),
    "audit_logs": _validator(["action", "created_at"], {"action": _STR, "created_at": _DATE}),
    "files": _validator(["owner_id", "kind", "stored_name", "created_at"],
                        {"owner_id": _OID, "kind": _STR, "stored_name": _STR, "created_at": _DATE}),
    "auth_tokens": _validator(["user_id", "kind", "expires_at", "created_at"],
                              {"user_id": _OID, "kind": {"enum": ["verify_email", "reset_password", "login_otp"]},
                               "expires_at": _DATE, "created_at": _DATE}),
    "user_blocks": _validator(["blocker_id", "blocked_id", "created_at"],
                              {"blocker_id": _OID, "blocked_id": _OID, "created_at": _DATE}),
    "user_reports": _validator(["reporter_id", "reported_id", "reason", "status", "created_at"],
                               {"reporter_id": _OID, "reported_id": _OID, "reason": _STR,
                                "status": {"enum": REPORT_STATUSES}, "created_at": _DATE}),
    "embedding_cache": _validator(["entity_type", "entity_id", "text_hash", "created_at"],
                                  {"entity_type": _STR, "entity_id": _STR, "text_hash": _STR, "created_at": _DATE}),
}

# (collection, keys, options) - created by utils/migrate.py with create_index (idempotent).
NEW_INDEXES = [
    ("resumes", [("user_id", 1), ("uploaded_at", -1)], {"name": "resumes_user"}),
    ("messages", [("conversation_id", 1), ("created_at", 1)], {"name": "messages_conv_time"}),
    ("messages", [("sender_id", 1)], {"name": "messages_sender"}),
    ("conversations", [("participants", 1), ("updated_at", -1)], {"name": "conv_participants"}),
    ("conversations", [("participant_key", 1)], {"name": "conv_pair_key"}),
    ("notifications", [("user_id", 1), ("read", 1), ("created_at", -1)], {"name": "notif_user_read"}),
    ("portfolios", [("user_id", 1), ("created_at", -1)], {"name": "portfolio_user"}),
    ("reviews", [("project_id", 1), ("reviewer_id", 1)], {"name": "uniq_review_per_reviewer", "unique": True}),
    ("reviews", [("reviewee_id", 1), ("created_at", -1)], {"name": "reviews_reviewee"}),
    ("milestones", [("project_id", 1), ("order", 1)], {"name": "milestones_project"}),
    ("tasks", [("project_id", 1), ("status", 1)], {"name": "tasks_project_status"}),
    ("tasks", [("assignee_id", 1)], {"name": "tasks_assignee"}),
    ("project_contracts", [("project_id", 1)], {"name": "uniq_contract_project", "unique": True}),
    ("project_contracts", [("client_id", 1), ("status", 1)], {"name": "contracts_client"}),
    ("project_contracts", [("freelancer_id", 1), ("status", 1)], {"name": "contracts_freelancer"}),
    ("user_activity", [("project_id", 1), ("created_at", -1)], {"name": "activity_project"}),
    ("user_activity", [("action", 1), ("created_at", -1)], {"name": "activity_action"}),
    ("user_activity", [("user_id", 1), ("created_at", -1)], {"name": "activity_user"}),
    ("skill_gap_reports", [("user_id", 1), ("created_at", -1)], {"name": "gap_user"}),
    ("chatbot_history", [("user_id", 1), ("created_at", -1)], {"name": "chat_user"}),
    ("flagged_jobs", [("status", 1), ("risk_score", -1)], {"name": "flags_status"}),
    ("flagged_jobs", [("source", 1), ("ref_id", 1)], {"name": "uniq_flag_ref", "unique": True}),
    ("audit_logs", [("created_at", -1)], {"name": "audit_time"}),
    ("audit_logs", [("actor_id", 1), ("created_at", -1)], {"name": "audit_actor"}),
    ("files", [("owner_id", 1), ("kind", 1)], {"name": "files_owner"}),
    ("auth_tokens", [("user_id", 1), ("kind", 1)], {"name": "tokens_user_kind"}),
    ("auth_tokens", [("expires_at", 1)], {"name": "tokens_ttl", "expireAfterSeconds": 86400}),
    ("user_blocks", [("blocker_id", 1), ("blocked_id", 1)], {"name": "uniq_block", "unique": True}),
    ("user_reports", [("status", 1), ("created_at", -1)], {"name": "reports_status"}),
    ("embedding_cache", [("entity_type", 1), ("entity_id", 1), ("backend", 1)], {"name": "uniq_embedding", "unique": True}),
    ("users", [("google_sub", 1)], {"name": "users_google_sub", "sparse": True}),
    ("freelancers", [("user_id", 1)], {"name": "freelancers_user_id_lookup"}),
    ("projects", [("status", 1), ("created_at", -1)], {"name": "projects_status_created"}),
    ("applications", [("freelancer_id", 1), ("status", 1)], {"name": "applications_freelancer_status"}),
]

VALIDATORS = {
    "users": USERS_VALIDATOR,
    "projects": PROJECTS_VALIDATOR,
    "applications": APPLICATIONS_VALIDATOR,
}
