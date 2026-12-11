# FreelanceMatch

**Project Title:** Freelancer–Client Recommendation Platform
**Type:** B.Tech CSE Capstone Project 2

## Overview

FreelanceMatch is a full-stack web platform connecting clients and
freelancers using intelligent, skill-based recommendation techniques.

## Current Status

**All development phases (1–14) are implemented.** The platform offers: registration / login with roles
(Freelancer, Client, Admin), freelancer and client profiles, project posting and search, freelancer search, a real
53,058-posting Upwork dataset (read-only), a TF-IDF + cosine-similarity text model, two explainable recommendation
engines (client → freelancer, freelancer → project), an application / hiring workflow, an admin analytics dashboard,
recommendation-model evaluation, CSRF protection and other security hardening, and Render deployment files.

**Deployment status:** the deployment files are prepared (see *Render deployment*), but the app has **not** been
deployed or verified on Render by the author of these files. Follow the checklist and verify it yourself.

## Technology Stack

| Layer | Technology |
|---|---|
| Frontend | HTML5, CSS3, Bootstrap 5, JavaScript, Font Awesome |
| Backend | Python, Flask |
| Auth | Flask sessions, Werkzeug password hashing |
| Database | MongoDB (local) or MongoDB Atlas, via PyMongo |
| Machine Learning | Pandas, NumPy, SciPy (sparse matrices), Scikit-learn, TF-IDF, Cosine Similarity |
| Visualization | Chart.js 4 (loaded from the jsDelivr CDN on the admin pages) |
| Production server | Gunicorn on Render |

## Dataset

**Source:** Upwork Job Postings Dataset 2024 (Kaggle)
**File:** `dataset/upwork-jobs.csv` — 53,058 rows, unmodified since Phase 1.
Imported once into `api_jobs` in Phase 2; every phase since has treated it
as **read-only**. `utils/verify_dataset_integrity.py` confirms the count
still matches the CSV whenever you want to check.

## Project Structure

```text
freelance-match/
    dataset/
        upwork-jobs.csv
    ml/
        __init__.py
        demo_similarity.py
        evaluate_tfidf.py
        model_utils.py
        preprocess_dataset.py
        preprocessing.py
        profile_text.py
        README.md
        similarity.py
        skill_extractor.py
        test_similarity.py
        tfidf_vectorizer.py
        train_model.py
    models/
        __init__.py
        schemas.py
    reports/
        tfidf_offline_evaluation.json
        tfidf_offline_evaluation.md
    routes/
        __init__.py
        admin.py
        applications.py
        auth.py
        client.py
        freelancer.py
        freelancers.py
        jobs.py
        projects.py
    services/
        __init__.py
        analytics_service.py
        application_service.py
        auth_service.py
        client_service.py
        evaluation_service.py
        explainability_service.py
        freelancer_recommendation_service.py
        freelancer_service.py
        job_service.py
        project_service.py
        recommendation_service.py
    static/
        css/
            style.css
        images/
        js/
            analytics.js
            auth.js
            script.js
    templates/
        400.html
        403.html
        404.html
        500.html
        _admin_nav.html
        _application_macros.html
        _navbar.html
        _pagination.html
        _project_form_fields.html
        _score_breakdown.html
        admin_analytics.html
        admin_dashboard.html
        admin_evaluation.html
        application_detail.html
        application_form.html
        base.html
        client_dashboard.html
        client_profile.html
        client_recommendations.html
        create_project.html
        edit_project.html
        freelancer_dashboard.html
        freelancer_profile.html
        freelancer_public_profile.html
        freelancer_recommended_projects.html
        freelancers.html
        index.html
        job_detail.html
        jobs.html
        login.html
        my_applications.html
        my_projects.html
        project_detail.html
        projects.html
        received_applications.html
        register.html
    utils/
        __init__.py
        authz.py
        create_admin.py
        csrf.py
        db.py
        import_dataset.py
        init_db.py
        pagination.py
        rate_limit.py
        run_evaluation.py
        security.py
        show_project_recommendations.py
        show_recommendations.py
        verify_dataset_integrity.py
    .env.example
    .gitignore
    app.py
    config.py
    gunicorn.conf.py
    README.md
    render.yaml
    requirements.txt
    run_all_tests.py
    test_phase10.py
    test_phase11.py
    test_phase12.py
    test_phase13_14.py
    test_phase13_offline.py
    test_phase7.py
    test_phase9.py
    test_phases_4_5_6.py
    wsgi.py
```

## Database (MongoDB)

Collections: `users`, `freelancers`, `clients`, `projects`, `applications` (Phase 12), `recommendations` (both
recommendation directions), `evaluation_reports` (Phase 13, append-only), `ml_processed_jobs` (Phase 7),
`saved_projects` / `saved_freelancers` (unused), `api_jobs` (53,058 real records, read-only).

### Running MongoDB
- **Windows (service):** `net start MongoDB`
- **Windows (manual):** `mongod --dbpath "C:\data\db"`
- **macOS:** `brew services start mongodb-community`
- **Linux:** `sudo systemctl start mongod`

### Useful scripts
```bash
python utils/init_db.py                  # create collections + indexes (safe to re-run)
python utils/import_dataset.py           # import CSV into api_jobs (safe to re-run, skips duplicates)
python utils/verify_dataset_integrity.py # confirm api_jobs count == CSV row count
python utils/create_admin.py             # create the one admin account from .env ADMIN_*
```

## Installation

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

Create `.env` from `.env.example` (add `ADMIN_*` if you want an admin account).

## Running the Application

```bash
python app.py
```

Visit `http://127.0.0.1:5000`.

## Phase 7 — ML Data Preprocessing

`ml/` contains the preprocessing pipeline that turns the real Upwork postings in
`api_jobs` into a clean, TF-IDF-ready collection named `ml_processed_jobs`
(original data is read-only and never modified). **No recommendation logic exists yet.**

```text
python ml/preprocess_dataset.py --dry-run     # statistics only, writes nothing
python ml/preprocess_dataset.py               # fills ml_processed_jobs
python -m unittest test_phase7 -v             # tests
```

Details, field list, design decisions and limitations: see `ml/README.md`.

## Phase 8 — TF-IDF & Cosine Similarity

`ml/` can now turn the Phase 7 text into a TF-IDF model and find the most similar jobs
for a job or a piece of text. This measures **text similarity only** - the recommendation
engine is a later phase.

```text
python ml/train_model.py                     # train / refresh the model (reads ml_processed_jobs)
python ml/demo_similarity.py                 # print real similar jobs
python -m unittest ml.test_similarity -v     # tests
```

See `ml/README.md` for the maths, settings and limitations.

## Phase 9 — Client → Freelancer Recommendations

A client can open **Recommended** on any of their projects
(`/client/projects/<project_id>/recommendations`) and see freelancers ranked by a
transparent, weighted score. Only the project owner or an admin can open the page
(others get 403, an unknown/invalid id gets 404). Results are saved in the
`recommendations` collection with `recommendation_type: client_to_freelancer` (one document per
project + freelancer, updated in place; see Phase 10 for how both directions share the collection).

### How a freelancer is scored

| Signal | Weight | How it is calculated |
|---|---|---|
| Skills | **45 %** | matched required skills / required skills (3 of 4 = 0.75). Spellings are normalised with the Phase 7 skill dictionary (`ReactJS` = `React`). If a freelancer lists no skills, skills they *mention in their title/bio* are used and labelled as such. |
| Text similarity | **30 %** | Phase 8 TF-IDF cosine between project text and profile text, scaled so a cosine of 0.5 or more = 1.0 |
| Experience | **15 %** | `experience_years` vs the level asked: Entry 0+, Intermediate 2+, Expert 5+ years (1.0 if met, otherwise years / required) |
| Budget | **10 %** | only for **Hourly** projects: rate within budget = 1.0, falling to 0 at twice the budget |

`overall = Σ(weight × score) / Σ(weight of the signals that are available)`

**Missing data is never a zero.** If a signal cannot be computed it is left out and the
others are re-scaled: experience when the freelancer has not entered it (0 is the
registration default, so it counts as "not provided"), budget for **Fixed** projects (a
total price cannot honestly be compared with an hourly rate) or when no rate is entered,
text similarity when the Phase 8 model is not trained or a text is empty / has no known words.
Each card shows which signals the score is *based on*.

**Relevance gate.** A freelancer with no matching skill *and* text similarity below 0.10 is
not recommended, so a good rate and experience can never make an unrelated person look good.
Profiles with nothing to compare (no skills, no text) and profiles whose user account no
longer exists are skipped.

**Worked example.** Project: Python, Flask, MongoDB, REST API; hourly budget $30; intermediate.
Freelancer lists Python, Flask, MongoDB (3 of 4), has 4 years' experience and a $25/h rate,
and their text has cosine 0.35 with the project:

```
skills 0.75 (x0.45) + text 0.35/0.5 = 0.70 (x0.30) + experience 1.0 (x0.15) + budget 1.0 (x0.10)
= 0.3375 + 0.2100 + 0.1500 + 0.1000 = 0.7975  ->  80 % match
```
If this freelancer had not entered experience or a rate, the score is
(0.3375 + 0.2100) / (0.45 + 0.30) = 0.73 (73 %) instead of being dragged down by two blanks.

### Why these weights
Skills are the most reliable signal because the client names them explicitly (45 %).
TF-IDF only matches shared *words*, and Phase 8 measured low typical similarities, so text is
useful but noisier (30 %). Experience is one coarse number (15 %). Budget is only comparable
for hourly work and is negotiable, so it only nudges the order (10 %). The spec's suggested
40/40/10/10 was adjusted for these reasons. **The weights and thresholds are design choices,
not values learned from data** — there are no hiring outcomes to learn from yet.
They live in `WEIGHTS`, `TEXT_SIM_FULL`, `MIN_TEXT_SIM` and `EXPERIENCE_MIN_YEARS` in
`services/recommendation_service.py`.

### Files
`services/recommendation_service.py` (scoring, ranking, storage), `routes/client.py` (new
route), `templates/client_recommendations.html`, `utils/show_recommendations.py` (CLI),
`test_phase9.py`. The Phase 8 model is **re-used** (loaded from `ml/artifacts/`, never
trained by the web app); if it has not been trained the page still works, with a notice.

### Commands
```text
.\venv\Scripts\activate
python ml/train_model.py                              # once, so text similarity is available
python -m unittest test_phase9 -v                     # tests (MongoDB ones use a temporary test database)
python utils/show_recommendations.py <project_id>     # read-only demo for a real project
python app.py                                         # then: My Projects -> Recommended
```
Recommendations need real freelancer profiles: register freelancer accounts through the
website and fill in their profiles. No fake profiles are ever created by the code.

### Limitations
* **Not evaluated.** There is no ground truth, so the scores are a shortlisting guide, not a
  measured accuracy. Phase 15 (evaluation) is where this should be tested.
* **Ties at 100 %.** Several genuinely perfect fits can all show 100 % (ordering between them
  uses raw text similarity, then name).
* **Lexical text matching.** TF-IDF does not understand meaning ("car" vs "automobile").
* **Skill dictionary.** Only the 142 Phase 7 skills are normalised; other skills must match
  as typed (case-insensitive). Normalised skills are shown by their canonical name
  (e.g. you type `Illustrator`, it shows `Adobe Illustrator`).
* **Assumptions:** Hourly budget and hourly rate are both USD/hour; the level-to-years table.
* There is no "inactive" flag, profile image, or saved-freelancers feature in the schema/app,
  so none is used or shown. Ratings are not displayed (they are 0 by default, not real).
* Viewing the page (a GET) refreshes the stored recommendations; the whole candidate list
  is scored in memory (capped at 5,000 profiles), which is fine at this scale.

## Phase 10 — Freelancer → Project Recommendations

A logged-in freelancer opens **Recommended** (navbar / dashboard, `/freelancer/recommendations`) and sees
projects ranked for *their* profile, on two tabs:

* **Platform projects** – OPEN projects posted by clients (stored in `recommendations`).
* **Real Upwork jobs** (`?source=jobs`) – real postings from the dataset. The Phase 8 model finds the 300
  postings whose wording is closest to the profile, which are then re-scored and the best 50 shown.
  Read-only and computed on the fly (not stored).

There is **no freelancer id in the URL**: the freelancer always comes from the session, so nobody can ask for
someone else's recommendations (ids in the query string are ignored). Clients and admins get 403.
Closed projects and projects the freelancer already applied to are excluded. No client information
(name, e-mail, id) is loaded or shown.

### How a project is scored
| Signal | Weight | How |
|---|---|---|
| Skills | **45 %** | matched required skills / required skills (same code as Phase 9, with spelling normalisation) |
| Text similarity | **30 %** | Phase 8 TF-IDF cosine, profile text vs project title + description (0.5+ = 1.0) |
| Experience | **10 %** | `experience_years` vs the project's level (Entry 0+, Intermediate 2+, Expert 5+) |
| Budget | **10 %** | **Hourly** projects only: rate within budget = 1.0, falling to 0 at twice the budget |
| Category | **5 %** | word overlap (Jaccard) between the two free-text categories |

`overall = Σ(weight × score) / Σ(weight of the available signals)`, shown as 0–100 %.
Missing data is left out and the rest re-scaled, never counted as zero. A project with no matching skill and
negligible text similarity is not recommended, whatever its budget or category.

**Worked example.** Project needs Python, Flask, MongoDB, Django (hourly budget $30, intermediate, category
"Back-End Development"). Freelancer: Python, Flask, MongoDB; 2 years; $25/h; category "Web Development";
text cosine 0.35.
```
skills 0.75 (x0.45) + text 0.35/0.5 = 0.70 (x0.30) + experience 1.0 (x0.10) + budget 1.0 (x0.10)
+ category 1/3 (x0.05) = 0.3375 + 0.2100 + 0.1000 + 0.1000 + 0.0167 = 0.7642  ->  76 % match
```

**Weights.** The spec suggested 40/35/10/10/5. Two points moved from text to skills (45/30) for the same
reason as Phase 9: skills are stated explicitly, while TF-IDF only matches shared words and Phase 8 measured
low typical similarities. They are design choices, not values learned from data.
Real postings have no experience level, so that signal is left out for them, and the "budget" for an hourly
posting is the top of its posted range (USD).

### One collection, two directions (important change to Phase 9 storage)
Phase 9 and Phase 10 would both store a record for the same *(project, freelancer)* pair, which the old unique
index forbids - and Phase 9's cleanup would have deleted Phase 10's records for that project. So every
document now has `recommendation_type` (`client_to_freelancer` or `freelancer_to_project`), the unique index is
`(type, project_id, freelancer_id)`, and each direction only ever replaces/removes its own type.
The first time either feature saves, documents created before Phase 10 are given
`recommendation_type: client_to_freelancer` and the old index is replaced (automatic, idempotent, touches only the
`recommendations` collection).

### Files
`services/freelancer_recommendation_service.py` (new), `routes/freelancer.py` (new route),
`templates/freelancer_recommended_projects.html`, `utils/show_project_recommendations.py` (read-only CLI),
`test_phase10.py`. Small additive edits: navbar, freelancer dashboard, CSS; and in
`services/recommendation_service.py` (Phase 9) the type-scoped storage plus two shared helpers
(`relevance_problem`, `combine_scores`) that both phases now use - Phase 9 behaviour is unchanged.

### Commands
```text
.\venv\Scripts\activate
python ml/train_model.py                                         # once (text similarity + real-jobs tab)
python -m unittest test_phase10 -v                               # tests (MongoDB ones use a temporary test database)
python utils/show_project_recommendations.py --email you@example.com          # read-only demo, platform projects
python utils/show_project_recommendations.py --email you@example.com --jobs   # real Upwork postings
python app.py                                                    # log in as a freelancer -> Recommended
```
Restart the app after retraining the model (it is loaded once per process).

### Limitations
* **Not evaluated** - the score is a shortlisting guide, not a measured accuracy (see Phase 15).
* **Short skill lists score high.** Coverage rewards postings that list few skills: a job listing only `Python` gives
  "1 of 1 skills" = a perfect skill score for any Python freelancer (seen in the demo with an HTML/CSS/JS-titled
  job). The explanation shows this evidence. Same measure as Phase 9.
* **Real-jobs candidates come from wording only**: a posting that matches your skills but shares no words with your
  profile text is never retrieved. Skills listed in postings are as scraped.
* **Categories are free text**, so the overlap score is a rough heuristic ("Web Development" vs "Mobile Development"
  share the word "development"). It carries only 5 %.
* **Currency:** all amounts are USD per hour as labelled in the platform and the dataset; nothing is converted (the
  spec's example used ₹).
* **Apply / Save are not shown**: the application workflow and saved projects do not exist yet (later phases).
  "Already applied" exclusion reads the `applications` collection (it will be empty until then; it assumes
  `freelancer_id` = the freelancer's user id, as in Phase 9).
* Ties at 100 % are possible; the 142-skill dictionary; TF-IDF is lexical - all as in Phase 9.

## Phase 11 — Explainable AI

Every recommendation card (client → freelancer, and freelancer → project / real Upwork job) now explains
**why** it was recommended. Each card shows an "at a glance" summary (strengths, gaps, factors not compared)
and a **How was this score calculated?** panel with one row per factor.

### The approach
| Layer | What it shows |
|---|---|
| At a glance | overall %, a label (Strong ≥ 80, Good ≥ 60, Moderate ≥ 40, Weak), "based on N of M factors", strengths, gaps, what was not compared |
| Score breakdown | per factor: its own 0–100 % score, its weight, and the **points** it adds. The points add up to the overall score |
| Evidence | matching / missing skills; cosine similarity **and the words that drive it**; years vs the level asked; rate vs budget; the two categories |

Three rules keep it honest:
1. **No second formula.** The breakdown feeds the recommendation's own component scores through the engine's real
   `combine_scores` with the engine's real `WEIGHTS`, then **verifies** the result against the stored `match_score`,
   percent, matched-skill counts and `components_used`. If anything disagrees, the breakdown is hidden (and a warning
   logged) instead of showing numbers that do not add up.
2. **Nothing is invented.** Every sentence is built from fields that exist: skill names from the matching/missing
   lists, numbers from the scores, words from the TF-IDF overlap. No ratings, reviews or assumed values.
3. **Missing data is stated.** A factor that could not be computed is listed as *not compared* with the specific reason
   (e.g. "the project's budget is a fixed price ($800); a total price cannot be compared with an hourly rate"), the
   remaining weights are shown re-scaled ("45%, normally 30%"), and the label says "based on 2 of 5 factors".

### Which words explain the text similarity?
Cosine similarity is a sum over words: `cos(A,B) = Σ Aᵢ·Bᵢ`. Each word's term is exactly its contribution, so a word's
**share** = `Aᵢ·Bᵢ / cos(A,B)`. The card lists the top words (e.g. `flask (60%), python flask (23%)`). Words in only one text
contribute nothing and are never listed. (`ml/similarity.py: shared_terms`)

### Worked example (same numbers as Phase 10)
3 of 4 skills, cosine 0.35, experience & budget fit, related category:
```
Skills 75% x 45% = 33.7 pts | Text 70% x 30% = 21.0 | Experience 100% x 10% = 10.0 | Budget 100% x 10% = 10.0
| Category 33% x 5% = 1.7   ->  33.7 + 21.0 + 10.0 + 10.0 + 1.7 = 76.4 pts  ->  76 % overall
```
Points are rounded with the largest-remainder method so the displayed rows always add up exactly to the displayed total.

### Files
`services/explainability_service.py` (new), `templates/_score_breakdown.html` (new, shared by both pages),
`test_phase11.py` (new). Small additive edits: `routes/client.py` and `routes/freelancer.py` (attach explanations),
`templates/client_recommendations.html` and `templates/freelancer_recommended_projects.html` (include the panel),
`static/css/style.css` (appended), `ml/similarity.py` (`shared_terms`), and the Phase 9/10 ranking functions, which
now also return `required_source`, `shared_terms` (and `budget_value` for real jobs). Nothing existing was removed or
changed; the existing "Why this match" sentence is untouched. Explanations are computed when a page is viewed and are
**not stored** (nothing new is written to the database).

### Commands
```text
.\venv\Scripts\activate
python -m unittest test_phase11 -v        # Phase 11 tests (the MongoDB ones use a temporary test database)
python app.py                             # then open any recommendations page and click "How was this score calculated?"
```

### Limitations
* An explanation says **how the score was computed**, not whether the recommendation is **right** - the scores are still
  not evaluated against real hiring outcomes (Phase 15).
* The labels (80 / 60 / 40 %) and the text-strength words (cosine 0.30 / 0.10) are presentation choices, not learned values.
* A score resting on few factors can still be high (e.g. 100 % from skills + text only); that is why the card says
  "based on 2 of 5 factors" and lists what was skipped.
* Word-level text explanations are produced for the 50 best-ranked results per list; later pages show the number and
  evidence for the other factors but no word list. Word shares overlap for one-word and two-word terms
  (`flask` and `python flask`), so they describe contributions, not exclusive slices.
* TF-IDF only matches shared wording, so a word can drive a match without the two texts meaning the same thing.

## Phase 12 — Application & Hiring Workflow

Freelancers apply to open projects with a proposal; clients review, shortlist, accept or reject. Uses the existing
`applications` collection (no new collection, nothing deleted or migrated by hand).

### Pages
| Who | URL | Purpose |
|---|---|---|
| Freelancer | `/applications/apply/<project_id>` | proposal, proposed rate (hourly or fixed, taken from the project), estimated time |
| Freelancer | `/applications/mine` | my applications, status filter, client responses, withdraw |
| Client | `/applications/received`, `/applications/project/<project_id>` | applications on my projects, filter, shortlist / accept / reject |
| Everyone involved | `/applications/<id>` | full proposal, freelancer summary, client message, status history |

### Statuses and transitions
`PENDING → SHORTLISTED | ACCEPTED | REJECTED` (client) and `PENDING | SHORTLISTED → WITHDRAWN` (freelancer).
`SHORTLISTED → ACCEPTED | REJECTED` (client). `ACCEPTED`, `REJECTED` and `WITHDRAWN` are final. Every change is appended
to `status_history`; the client's optional message is shown to the freelancer. Status changes are one conditional update,
so two simultaneous requests cannot both succeed.

### Rules
* One application per freelancer per project (unique index + explicit check). There is no resubmission workflow, so a
  withdrawn application still blocks a new one.
* The freelancer id always comes from the session. Clients only reach applications on projects they own; admins can read
  but not change (matching their read-only role in earlier phases). Unknown ids -> 404, someone else's -> 403.
* Accepting an application does **not** change the project's status. `projects`, `api_jobs` and the CSV are untouched.
* `applications` validator now allows `WITHDRAWN`; it is updated (and the unique index created) automatically the first
  time the workflow runs, or by `python utils/init_db.py`. Both are additive.

### Files
New: `services/application_service.py`, `routes/applications.py`, `templates/application_form.html`,
`my_applications.html`, `received_applications.html`, `application_detail.html`, `_application_macros.html`, `test_phase12.py`.
Changed: `app.py`, `models/schemas.py`, `utils/init_db.py`, `routes/{client,freelancer,projects}.py`, `static/css/style.css`,
and the navbar / project detail / my projects / both dashboards templates.

### Commands
```text
python -m unittest test_phase12 -v     # DB tests use a throw-away database and are skipped if MongoDB is not running
```

### Limitations
* CSRF protection was added in Phase 14 (every form carries a token).
* Deleting a project (Phase 5) leaves its applications in place; they show "project removed" and can still be withdrawn.
* No notifications and no messaging beyond the client's note on a decision.

## Phase 13 & 14 — Analytics, Model Evaluation, Security, Performance and Deployment

### Admin analytics (`/admin/dashboard`, `/admin/analytics`)
Admin-only (login + `ADMIN` role; others get 403). Every number is computed from the live database with MongoDB
aggregations; nothing is invented, and empty data shows an empty state.

* **Overview:** users, freelancers, clients, projects (open / in progress / closed), applications by status, stored
  recommendations per direction, recent activity (names, titles and statuses only - never e-mails or proposals).
  "Completed projects" is shown as *not tracked*: the data model has no COMPLETED status and it is not guessed from CLOSED.
* **Analytics:** user and project distribution, project categories, application statuses, recommendation score
  distribution for both directions (count, average, highest), most required and most matched skills, monthly activity,
  and application outcome statistics. Charts use Chart.js and fall back to an empty state if there is no data or the
  library cannot load.
* "Recommendations generated" means the **stored** latest top results (at most 100 per project / freelancer), not a history of
  everything ever shown; the platform logs no impressions or clicks, so no click-through rate is claimed.

### Model evaluation - methodology
Two complementary evaluations, both reporting Precision@K, Recall@K, F1@K, hit rate, MRR, coverage and score
distributions next to the **expected value of a random ranking** (so no number appears without a reference point).

| | Platform evaluation (`/admin/evaluation`, `utils/run_evaluation.py`) | Offline TF-IDF evaluation (`ml/evaluate_tfidf.py`) |
|---|---|---|
| What is judged | the Phase 9 and Phase 10 engines | only the TF-IDF / cosine text component |
| Data | your real `applications` collection | the original CSV (read-only), via the real Phase 7 preprocessing |
| Relevance labels (proxy) | applied to the project; stronger: shortlisted / accepted | shares >= 2 listed skills; same category |
| Split | queries split by hash: validation 30 % / evaluation 70 % (nothing is trained on labels) | train 70 % / validation 15 % / evaluation 15 %; TF-IDF fitted on train only |
| Leakage control | engines never see applications; "already applied" filter bypassed during evaluation | label trailer removed from the text; queries never in the candidate set |
| Needs | real applications (a fresh install has few or none: the report then says **not reliable**) | nothing but the CSV |

**Why proxies:** there is no explicit feedback (ratings, hires, clicks). Proxy labels are documented in every report and
are not ground truth. **Cosine similarity is never presented as accuracy.** No claim of improvement is made: the
numbers describe one measurement of one version.

#### Actual results of the offline TF-IDF evaluation (calculated on the original CSV, `reports/tfidf_offline_evaluation.md`)
50,473 usable postings after Phase 7 cleaning and exact-duplicate removal; split into train 34,966 / validation 7,606 /
evaluation 7,402 (only postings stating a category and a skill). Evaluation sample: up to 2,000 queries (1,817 had at least one
relevant candidate for the skills label).

| Label | P@1 | P@5 | P@10 | Hit rate@10 | MRR (top 100) | Random MRR |
|---|---|---|---|---|---|---|
| shares >= 2 skills | 0.511 | 0.481 | 0.464 | 0.865 | 0.638 | 0.085 |
| same category | 0.474 | 0.427 | 0.407 | 0.827 | 0.597 | 0.084 |

Random-ranking Precision@K is about 0.026 / 0.024. Recall@K is small by construction (about 900 relevant candidates per
query) and should be read together with precision and MRR. Mean top-1 cosine is 0.397; catalogue coverage@10 is 0.339.
On the validation part, unigrams-only and unigrams + word pairs (the shipped setting) scored within 0.007 MRR of each other
(0.636 vs 0.629); that is too small a difference to change the shipped model, which was left as it is.
**These numbers show that cosine retrieval finds topically related postings far better than chance under these proxy labels.
They do not measure the Phase 9/10 recommenders, hiring outcomes or user satisfaction.**

Regenerate with `python ml/evaluate_tfidf.py` (about 30 seconds). The platform evaluation has **no results in this
repository**: it needs your real applications. Run it from the admin page or `python utils/run_evaluation.py`.

### Security review - what is in place
| Area | Status |
|---|---|
| Password hashing | Werkzeug salted hash (`scrypt` / `pbkdf2` per Werkzeug version); passwords never stored or logged; 8-128 characters |
| Authentication | session created fresh at login (`session.clear()` - prevents session fixation); sessions expire after `SESSION_HOURS` (default 8) |
| Brute force | in-memory login throttle: 5 failures per client address + e-mail per 15 minutes -> HTTP 429 (`utils/rate_limit.py`; per process, see limitations) |
| Authorization | `login_required` + `role_required` on every protected route; ownership checks in routes **and** services; unknown id -> 404, someone else's -> 403 |
| CSRF | token in the session, required on every POST (`utils/csrf.py`, `{{ csrf_input() }}` in every form), constant-time comparison |
| Sessions / cookies | `HttpOnly`, `SameSite=Lax`, `Secure` in production, signed with `SECRET_KEY` |
| Secret key | no usable default in production: the app **refuses to start** without a long random `SECRET_KEY` and with a local `MONGO_URI` |
| Headers | `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, HSTS (production); signed-in pages are `no-store` |
| Query safety | all user text used in regex searches goes through `re.escape`; ids are parsed to `ObjectId`; statuses are whitelisted; no `$where` |
| Output encoding | Jinja auto-escaping everywhere, no `|safe`; user text is covered by tests |
| Error handling | custom 400 / 403 / 404 / 500 pages; no traceback or database detail is shown; the cause goes to the server log |
| Sensitive data | public profiles and admin activity never include e-mail or password hash; MongoDB credentials are redacted in connection error messages |
| Uploads | none exist; request bodies are limited to 1 MB |
| Secrets in the repo | `.env` is git-ignored and never in the ZIP; `.env.example` contains no values |

### Performance review
* **Indexes:** `init_db.py` ensures indexes for every filter and sort the app uses, plus the Phase 12/13 ones (applications
  unique pair, `applied_at`, users `created_at`, recommendations by type/date, evaluation reports). Re-run it safely at any time.
* **Pagination:** every list uses `skip`/`limit` (projects, freelancers, jobs, applications, recommendations).
* **Model loading:** the TF-IDF model is loaded from disk once per process and cached; the web app **never retrains**.
* **Sparse maths:** vectors and the job x term matrix are SciPy CSR `float32`; the offline evaluation ranks in chunks of 200 queries
  to bound memory.
* **Bounded work:** recommendation candidates are capped (5,000 profiles); an evaluation run ranks at most 200 queries per direction.
* **Static assets:** CSS/JS URLs carry the file's modification time and are cached for a week in production.

### Files added or changed in Phases 13 and 14
New: `services/analytics_service.py`, `services/evaluation_service.py`, `ml/evaluate_tfidf.py`, `utils/csrf.py`,
`utils/rate_limit.py`, `utils/run_evaluation.py`, `wsgi.py`, `gunicorn.conf.py`, `render.yaml`, `templates/admin_analytics.html`,
`admin_evaluation.html`, `_admin_nav.html`, `400.html`, `500.html`, `static/js/analytics.js`, `test_phase13_14.py`,
`test_phase13_offline.py`, `run_all_tests.py`, `reports/` (generated reports), `TESTING.md`.
Changed: `app.py`, `config.py`, `requirements.txt`, `.env.example`, `.gitignore`, `routes/admin.py`, `routes/auth.py`,
`utils/db.py`, `utils/init_db.py`, `utils/security.py`, `models/schemas.py`, every template with a form (CSRF field), the navbar, base
template, dashboards, `static/css/style.css`, `static/js/script.js`, and the Phase 9-12 test files (they switch CSRF off in their own
fixtures; CSRF itself is tested in `test_phase13_14.py`).

## Architecture

```text
Browser ──HTTP──> Gunicorn ──> Flask app (app.py: security headers, CSRF, error pages, /healthz)
                                  │
        routes/   auth · client · freelancer · freelancers · projects · jobs · applications · admin
                                  │  (thin: authorization + request parsing)
        services/ auth · client · freelancer · project · job · application · analytics · evaluation
                  recommendation_service (Phase 9) · freelancer_recommendation_service (Phase 10) · explainability_service (Phase 11)
                                  │
        ml/       preprocessing → tfidf_vectorizer → model_utils (artifacts, loaded once) → similarity
                                  │
        MongoDB (local or Atlas): users, freelancers, clients, projects, applications, recommendations,
                                  evaluation_reports, ml_processed_jobs, api_jobs (read-only)
```

## ML workflow
1. `utils/import_dataset.py` loads the CSV once into `api_jobs` (never modified afterwards).
2. `ml/preprocess_dataset.py` cleans text, separates the Category/Skills trailer, extracts skills -> `ml_processed_jobs`.
3. `ml/train_model.py` fits TF-IDF (unigrams + bigrams, sublinear tf, 50,000 features) and saves sparse artifacts in `ml/artifacts/`.
4. The web app loads the artifacts once; recommendations score skills, text cosine, experience, budget (and category) with fixed,
   documented weights and re-scale when a signal is missing (Phases 9 and 10).
5. Explanations re-use the engine's own numbers and verify them (Phase 11); evaluation measures ranking quality (Phase 13).

## Testing
```text
python run_all_tests.py                    # runs every module, writes reports/test_results.md (skips are listed, never counted as passed)
python -m unittest test_phase13_14 -v      # or any single module
```
Database-backed test classes use throw-away databases named `freelance_match_test_*` and skip themselves when MongoDB is
not running. The manual checklist is in `TESTING.md`. The author's last run is recorded in `reports/test_results.md`.

## Render deployment

You need: a GitHub repository containing this project, a **MongoDB Atlas** cluster (the app must not use a local MongoDB in
production), and a Render account.

1. **Atlas:** create a free cluster, a database user, and under *Network Access* allow Render (Render's outbound IPs change on
   the free plan, so `0.0.0.0/0` is commonly used - protect the database with a strong user password). Copy the
   `mongodb+srv://...` connection string and put `/freelance_match` before the `?`.
2. **Load the data once from your own computer** (never from Render): put the Atlas string in a local `.env` as `MONGO_URI`, then run
   `python utils/init_db.py`, `python utils/import_dataset.py`, `python ml/preprocess_dataset.py` and, with `ADMIN_*` set,
   `python utils/create_admin.py`. Remove the `ADMIN_*` values afterwards. `.env` must stay out of Git.
3. **Model artifacts:** `ml/artifacts/` is git-ignored. Either train in the Render shell after the first deploy
   (`python ml/train_model.py`; the files are lost when the free instance is rebuilt) or commit the trained artifacts (remove
   them from `.gitignore`; check file size). Without a model the app still works and says text similarity is off.
4. **Render:** *New -> Blueprint* and pick the repository (`render.yaml`), or create a *Web Service*: build command
   `pip install -r requirements.txt`, start command `gunicorn -c gunicorn.conf.py wsgi:app`, health check path `/healthz`.
   If the repository root is the folder above `freelance-match/`, set *Root Directory* to `freelance-match`.
5. **Environment variables** (Render dashboard -> Environment):

| Variable | Required | Meaning |
|---|---|---|
| `APP_ENV` | yes (`production`) | switches on required `SECRET_KEY`, Secure cookies, HSTS, Atlas-only `MONGO_URI` (Render also sets `RENDER=true`) |
| `SECRET_KEY` | yes | at least 24 random characters (the blueprint generates one) |
| `MONGO_URI` | yes | Atlas connection string; never commit it |
| `MONGO_DB_NAME` | yes | `freelance_match` |
| `PORT` | set by Render | gunicorn binds to it |
| `SESSION_HOURS`, `LOGIN_MAX_FAILURES`, `LOGIN_WINDOW_MINUTES` | no | session length and login throttle |
| `WEB_CONCURRENCY`, `GUNICORN_THREADS`, `GUNICORN_TIMEOUT` | no | gunicorn tuning (default 1 worker x 4 threads) |
| `PYTHON_VERSION` | set in `render.yaml` | 3.11.9 |

6. **Verify after the deploy:** open `/healthz` (expect `{"status":"ok"}`), then `/healthz?deep=1` (pings Atlas; 503 means the
   database cannot be reached), then register, log in and open each dashboard. Nothing in this repository has been run on Render yet.

**Memory:** pandas, scikit-learn and the TF-IDF matrix can exceed the free plan's RAM. If the service is killed, use a larger
instance. `pandas` is only needed by the offline scripts and may be dropped from a lean production image if you do not run
them on Render.

## Known limitations
* **Evaluation labels are proxies.** There is no user feedback; applying is not the same as being a good match. The platform
  evaluation has no numbers until real applications exist, and with few applications it flags results as *not reliable*.
* The offline evaluation measures text retrieval against poster-written labels only, on one scrape of Upwork postings.
* Recommendation weights are design choices, not learned values; score = similarity-based shortlist, not a probability.
* "Recommendations generated" counts stored results, not impressions; no click-through data exists.
* Completed projects are not tracked (no such status). Accepting an application does not change the project status.
* Login throttling is per process (in memory): with several gunicorn workers each counts separately, and a restart clears it.
* Chart.js, Bootstrap, Font Awesome and Google Fonts load from CDNs, so the pages need internet access to look as designed.
* The user interface was reviewed in code and by template-rendering tests; it has not been checked in real browsers or on devices by the author.
* The Render deployment has not been performed or verified by the author. Free-plan instances sleep, and local disk is not persistent.
* No password-reset or e-mail verification flow exists; no file uploads; no real-time notifications.
* TF-IDF is lexical (synonyms are not understood) and the skill dictionary has 142 entries.

## Future enhancements
Log impressions / clicks / hires to enable real offline evaluation and weight learning; semantic embeddings alongside TF-IDF;
e-mail verification and password reset; a COMPLETED project status; shared (Redis) login throttling; saved projects /
freelancers; in-app messaging and notifications; a CI pipeline running `run_all_tests.py` against a MongoDB service.
