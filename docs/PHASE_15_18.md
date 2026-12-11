# Phase 15 (AI Resume Analyzer) and Phase 18 (Skill Gap Analysis)

## Phase 15 - Resume Analyzer (`/resume`, blueprint `resume_bp`, endpoint `resume.index`)
FREELANCER only; every query filters by the session user (admins and clients get 403 on these routes).
- Upload PDF/DOCX (`utils.uploads`, kind `resume`: extension whitelist, magic-number check, size limit `MAX_UPLOAD_MB`, random private file name). Text via PyMuPDF / python-docx (`ml/resume_parser.py`). Scanned/image-only PDFs are rejected (no OCR).
- Rule-based extraction: contact, skills (project skill dictionary), education, experience (date ranges / stated years), certifications, projects. spaCy organisation hints are used only if `spacy` + `en_core_web_sm` are installed; otherwise ignored.
- Completeness score: 100 points (contact 15, skills 25, education 15, experience 20, projects 15, certifications 10) with per-part breakdown and tips.
- Missing skills = most demanded skills (real postings) absent from the resume. Job matches: platform projects by skill overlap; dataset jobs by TF-IDF (skipped with a notice if the model is not trained).
- Compare (`/resume/compare`): platform project, dataset job id or pasted text. compatibility = 70% skills + 30% keyword overlap.
- Review-before-update (`/resume/review`): ticked/edited skills are merged additively into `freelancers.skills`; `experience_years` can only increase.
- Preview (`/resume/preview`), download via `/files/<id>`, replace (old file and row deleted), delete (file + row).
- Routes: `/` `/upload` `/review` `/preview` `/delete` `/recommendations` `/compare`. Collection: `resumes` (one per user; stores extracted text).

## Phase 18 - Skill Gap (`/skills`, blueprint `skillgap_bp`, endpoint `skillgap.index`)
- `analyze_gap(user_skills, required_skills)`: canonical matching (dictionary aliases plus extras such as Node ~ Node.js). Example: [Python, Flask, MongoDB] vs [Python, Flask, Docker, AWS] -> matching [Python, Flask], missing [Docker, AWS], 50%.
- `demand_stats()`: bounded sample (3000 docs, `$sample`) of `ml_processed_jobs`, then `api_jobs` (read-only, 1500 max), then platform projects; 10-minute in-memory cache.
- Target: platform project, dataset job id or manual list. Career-interest roadmaps (curated, not learned), learning resources limited to allow-listed official docs, otherwise labelled categories. Chart.js radar/bar/doughnut. Job-readiness formula displayed: 60% target match + 25% market coverage (top 15 skills) + 15% profile completeness, missing parts re-scaled.
- Reports saved in `skill_gap_reports` (`/skills/save`, `/skills/reports`, `/skills/reports/<id>`, delete); recomputed server-side on save.

## Env vars
None new (uses `UPLOAD_ROOT`, `MAX_UPLOAD_MB`).

## Limitations
Dictionary-based skill detection misses unknown skills; no OCR; date-range experience is approximate; demand figures are from a sample and a cached snapshot; career paths and the readiness weights are design choices, not validated against hiring outcomes; the resume text is stored in the database for preview.
