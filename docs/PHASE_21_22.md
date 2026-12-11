# Phases 21-22: profiles, portfolio, reviews, project workspace

## Phase 21
- **Profiles** (`services/profile_service.py`): freelancer fields `headline`, `availability_status` (Available/Busy/Unavailable),
  `github_url`/`linkedin_url` (https only, domain checked), `website_url`, structured `experience`, `education`,
  `certifications` (user-entered, shown with an "unverified" note), `photo_file_id`. The extra fields are parsed only when the form
  carries the `profile_v2` marker. Clients get a photo and extra fields. Completion % is a documented weighted checklist
  (`COMPLETION_ITEMS`, weights sum to 100). Resume link and Message button appear only if `resume.index` / `messaging.start` exist.
- **Portfolio** (`/portfolio`, `portfolio.manage`): up to 20 items per freelancer, up to 4 images each (uploads kind via `save_upload`),
  edit/delete restricted to the owner; profile photo at `/portfolio/photo`.
- **Reviews** (`/reviews/`, `/reviews/new/<project_id>`, public `/clients/<user_id>`): two-way, only the two parties of a COMPLETED
  contract, one per (project, reviewer), integer 1-5, comment <= 1000 chars, no self-review, immutable. Reviewee `rating` (mean, 2 dp)
  and `review_count` are recomputed; notification type `review`.

## Phase 22
- Accepting an application (atomic conditional update kept) idempotently creates a `project_contracts` document and sets the project
  to IN_PROGRESS; freelancer gets a `hired` notification; the client is notified of new applications and the freelancer of
  shortlist/reject/accept (type `application`).
- Collections: `project_contracts`, `milestones`, `tasks`; activity timeline reads `user_activity`.
- Routes under `/workspace` (`workspace.index`, `.detail`, `.agreement`, `.milestone_*`, `.task_*`, `.task_move` (JSON, CSRF header), `.complete`, `.cancel`).
  Only the contract's client and freelancer (plus read-only admins) may open them: others 403, unknown project 404, child ids must belong to the project.
- Rules: freelancer must confirm the agreement before starting/submitting. Milestones: freelancer PENDING/IN_PROGRESS/REVISION_REQUIRED
  -> IN_PROGRESS/SUBMITTED (note, optional upload kind `submission`); client SUBMITTED -> APPROVED/REVISION_REQUIRED (feedback).
  Tasks TODO/IN_PROGRESS/DONE (drag and drop plus keyboard buttons in `static/js/workspace.js`).
- Project status: OPEN -> IN_PROGRESS -> UNDER_REVIEW (all milestones approved) -> COMPLETED (client confirms; increments
  `freelancers.completed_projects` and `clients.total_projects` once) or CANCELLED (either party, reason required, before completion).
- Progress %: see `workspace_service.progress_percent` (milestone/task based; 100 when completed).

## Limitations
No payments or escrow; certifications are not verified; no real-time sync of the board (reload to see the other party's moves).

## Tests
`python -m unittest tests.test_profiles tests.test_reviews tests.test_workspace`
