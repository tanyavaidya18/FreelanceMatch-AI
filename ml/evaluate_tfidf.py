"""
Offline evaluation of the TF-IDF text-similarity component (Phase 13).

    python ml/evaluate_tfidf.py                    # full run on dataset/upwork-jobs.csv (a few minutes)
    python ml/evaluate_tfidf.py --max-queries 500  # quicker
    python ml/evaluate_tfidf.py --limit-rows 8000  # smoke test on the first rows only

WHY THIS EXISTS
---------------
The admin evaluation page (services/evaluation_service.py) judges the two recommendation engines against
real applications. A new installation has none, so that report says "not reliable". This script measures
something that CAN be measured from the data that ships with the project: how well the TF-IDF +
cosine-similarity component finds *related job postings*.

QUESTION ASKED
--------------
"Given a job posting, do the postings with the highest cosine similarity belong to the same field?"

WHERE THE RIGHT ANSWERS COME FROM (proxy relevance - documented, not ground truth)
----------------------------------------------------------------------------------
Every scraped posting carries its own metadata trailer ("Category: ...", "Skills: ..."). Phase 7 removes
that trailer BEFORE building the text TF-IDF sees, so the labels are not inputs of the model:

  * label "skills"   - candidate shares >= 2 of the posting's listed skills with the query posting
  * label "category" - candidate has the same Category as the query posting

Limits of the labels: the posting text may still mention the same technologies in prose, so some overlap
between text and labels is natural (a topical match is what we want to find); the labels are written by the
job poster, not by a neutral judge; two postings can be good matches without sharing a listed skill.

DATA SPLIT AND LEAKAGE CONTROL
------------------------------
Postings are assigned by a hash of their id (seeded, reproducible) to:
  TRAIN        70 %  - the vectorizer is fitted ONLY on these, and they are the candidates searched
  VALIDATION   15 %  - used to choose between two TF-IDF settings (words only vs words + word pairs)
  EVALUATION   15 %  - queries for the final headline numbers; never used for any choice
Queries come from validation/evaluation, candidates from train, so a query is never its own answer and
the vocabulary / IDF weights never saw an evaluation query. Exact duplicate postings are removed first
(same rule as Phase 7), so a duplicate cannot sit in train while its twin is a query.

BASELINE AND UNCERTAINTY
------------------------
Each metric sits next to the EXPECTED value of a random ranking of the same candidates (analytic, no
sampling). Headline Precision@5 and MRR get a 95 % bootstrap interval over queries.

WHAT IS NOT CLAIMED
-------------------
Cosine similarity is a similarity, not an accuracy; the numbers below say how well similar-wording
retrieval recovers the proxy labels, nothing more. This does NOT evaluate the Phase 9/10 recommendation
engines (those combine skills, experience, budget and category with text) and says nothing about real
hiring outcomes. No result is stored anywhere except the report files this script writes.

SAFETY: reads dataset/upwork-jobs.csv (never modifies it) and writes only reports/tfidf_offline_evaluation.*.
It does not touch MongoDB.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from ml.preprocessing import preprocess_job                       # noqa: E402
from ml.tfidf_vectorizer import DEFAULT_CONFIG, fit_tfidf         # noqa: E402
from services.evaluation_service import f1_score, histogram       # noqa: E402  (pure functions, no database)

CSV_PATH = os.path.join(ROOT, "dataset", "upwork-jobs.csv")
REPORT_DIR = os.path.join(ROOT, "reports")
SEED = 13
SPLIT_SHARES = (0.70, 0.15, 0.15)          # train, validation, evaluation
DEFAULT_KS = (1, 3, 5, 10)
TOP_N = 100                                 # ranked list length kept per query (MRR is measured within it)
MIN_SHARED_SKILLS = 2
CHUNK = 200
LABELS = ("skills", "category")


# ---------------------------------------------------------------------------
# 1. Data preparation
# ---------------------------------------------------------------------------
def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_records(csv_path=CSV_PATH, limit_rows=None):
    """Read the CSV (read-only), run the REAL Phase 7 preprocessing, drop unusable rows and exact duplicates."""
    frame = pd.read_csv(csv_path, encoding="utf-8-sig", low_memory=False, nrows=limit_rows)
    stats = {"csv_rows": int(len(frame)), "empty_or_too_short": 0, "duplicates_removed": 0}
    seen, records = set(), []
    for position, row in enumerate(frame.to_dict("records")):
        doc = {"_id": position, "external_id": row.get("link"), "title": row.get("title"),
               "description": row.get("description"), "location": row.get("country"),
               "budget": row.get("budget"), "is_hourly": row.get("is_hourly"),
               "hourly_low": row.get("hourly_low"), "hourly_high": row.get("hourly_high"),
               "published_date": row.get("published_date")}
        result = preprocess_job(doc)
        if result.status != "ok":
            stats["empty_or_too_short"] += 1
            continue
        if result.dedupe_key in seen:
            stats["duplicates_removed"] += 1
            continue
        seen.add(result.dedupe_key)
        record = result.record
        record["_key"] = position
        records.append(record)
    stats["usable_records"] = len(records)
    return records, stats


def normalise_skill(value):
    return " ".join(str(value).lower().split())


def usable_for_labels(record):
    """A posting is used when it states a category and at least one skill (otherwise it has no label)."""
    return bool(record.get("category")) and bool(record.get("listed_skills"))


def assign_split(key, seed=SEED, shares=SPLIT_SHARES):
    """Deterministic 'train' / 'validation' / 'evaluation' from a hash of the id."""
    bucket = int(hashlib.sha1(f"{seed}:{key}".encode("utf-8")).hexdigest()[:8], 16) % 10_000 / 10_000
    if bucket < shares[0]:
        return "train"
    return "validation" if bucket < shares[0] + shares[1] else "evaluation"


def prepare(records, seed=SEED):
    """Split the label-bearing records. Returns {"train": [...], "validation": [...], "evaluation": [...]}."""
    parts = {"train": [], "validation": [], "evaluation": []}
    for record in records:
        if usable_for_labels(record):
            parts[assign_split(record["_key"], seed)].append(record)
    return parts


# ---------------------------------------------------------------------------
# 2. Labels as matrices (vectorised: no Python loop over candidate pairs)
# ---------------------------------------------------------------------------
class Labels:
    """Skill sets and categories of a list of records, as a sparse binary matrix and an integer code array."""

    def __init__(self, records, skill_index=None, category_index=None):
        grow_skills, grow_categories = skill_index is None, category_index is None
        self.skill_index = {} if grow_skills else skill_index
        self.category_index = {} if grow_categories else category_index
        rows, cols, codes = [], [], []
        for i, record in enumerate(records):
            for skill in {normalise_skill(s) for s in record["listed_skills"]}:
                if skill not in self.skill_index and grow_skills:
                    self.skill_index[skill] = len(self.skill_index)
                if skill in self.skill_index:
                    rows.append(i)
                    cols.append(self.skill_index[skill])
            category = normalise_skill(record["category"])
            if category not in self.category_index and grow_categories:
                self.category_index[category] = len(self.category_index)
            codes.append(self.category_index.get(category, -1))
        width = max(len(self.skill_index), 1)
        self.skills = sp.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(records), width))
        self.categories = np.asarray(codes, dtype=np.int32)


# ---------------------------------------------------------------------------
# 3. Retrieval and metrics
# ---------------------------------------------------------------------------
def retrieve(query_matrix, train_matrix, query_labels, train_labels, top_n=TOP_N, chunk=CHUNK):
    """
    For every query rank the TRAIN postings by cosine similarity (rows are L2-normalised, so the dot product
    is the cosine). Returns per query: top indices, their cosines, relevance flags for each label, and the
    number of relevant train postings per label.
    """
    n_queries, n_train = query_matrix.shape[0], train_matrix.shape[0]
    top_n = min(top_n, n_train)
    top_idx = np.zeros((n_queries, top_n), dtype=np.int32)
    top_cos = np.zeros((n_queries, top_n), dtype=np.float32)
    flags = {label: np.zeros((n_queries, top_n), dtype=bool) for label in LABELS}
    n_relevant = {label: np.zeros(n_queries, dtype=np.int64) for label in LABELS}
    train_t, train_skills_t = train_matrix.T.tocsr(), train_labels.skills.T.tocsr()

    for start in range(0, n_queries, chunk):
        stop = min(start + chunk, n_queries)
        sims = (query_matrix[start:stop] @ train_t).toarray()
        part = np.argpartition(-sims, top_n - 1, axis=1)[:, :top_n]
        order = np.argsort(-np.take_along_axis(sims, part, axis=1), axis=1)
        idx = np.take_along_axis(part, order, axis=1)
        top_idx[start:stop], top_cos[start:stop] = idx, np.take_along_axis(sims, idx, axis=1)

        shared = (query_labels.skills[start:stop] @ train_skills_t).toarray()
        relevant = {"skills": shared >= MIN_SHARED_SKILLS,
                    "category": query_labels.categories[start:stop, None] == train_labels.categories[None, :]}
        for label in LABELS:
            flags[label][start:stop] = np.take_along_axis(relevant[label], idx, axis=1)
            n_relevant[label][start:stop] = relevant[label].sum(axis=1)
    return top_idx, top_cos, flags, n_relevant


def random_mrr(n, r):
    """Expected reciprocal rank of the first relevant item for a random ranking (early stop once negligible)."""
    if n <= 0 or r <= 0 or r > n:
        return None
    total, none_so_far = 0.0, 1.0
    for i in range(1, n - r + 2):
        remaining = n - i + 1
        total += none_so_far * r / remaining / i
        none_so_far *= (remaining - r) / remaining
        if none_so_far < 1e-12:
            break
    return total


def metrics_for_label(flags, n_relevant, n_catalog, ks=DEFAULT_KS):
    """Per-query metric arrays for one label. Queries without any relevant train posting are excluded."""
    keep = n_relevant > 0
    flags, rel = flags[keep], n_relevant[keep]
    out = {"n_queries": int(keep.sum()), "per_query": {}, "keep": keep}
    if not keep.any():
        return out
    for k in ks:
        hits = flags[:, :k].sum(axis=1)
        precision, recall = hits / k, hits / rel
        both = precision + recall
        f1 = np.divide(2 * precision * recall, both, out=np.zeros_like(both, dtype=float), where=both > 0)
        out["per_query"][f"precision@{k}"] = precision
        out["per_query"][f"recall@{k}"] = recall
        out["per_query"][f"f1@{k}"] = f1
        out["per_query"][f"hit@{k}"] = (hits > 0).astype(float)
        out["per_query"][f"random_precision@{k}"] = rel / n_catalog
        out["per_query"][f"random_recall@{k}"] = np.full(len(rel), min(k, n_catalog) / n_catalog)
    first = np.where(flags.any(axis=1), flags.argmax(axis=1) + 1, 0)
    out["per_query"]["rr"] = np.where(first > 0, 1.0 / np.maximum(first, 1), 0.0)
    out["per_query"]["random_rr"] = np.array([random_mrr(n_catalog, int(r)) or 0.0 for r in rel])
    return out


def summarise(per_query, ks=DEFAULT_KS):
    """Mean of each per-query array, arranged as the report table."""
    mean = lambda name: float(np.mean(per_query[name]))                                   # noqa: E731
    at_k = {}
    for k in ks:
        rp, rr = mean(f"random_precision@{k}"), mean(f"random_recall@{k}")
        at_k[str(k)] = {"precision": mean(f"precision@{k}"), "recall": mean(f"recall@{k}"), "f1": mean(f"f1@{k}"),
                        "hit_rate": mean(f"hit@{k}"), "random_precision": rp, "random_recall": rr,
                        "random_f1": f1_score(rp, rr)}
    return {"at_k": at_k, "mrr": mean("rr"), "random_mrr": mean("random_rr")}


def bootstrap_ci(values, repeats=1000, seed=SEED):
    """95 % percentile bootstrap interval of the mean, resampling queries."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = values[rng.integers(0, len(values), size=(repeats, len(values)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def evaluate_split(queries, train_matrix, train_labels, vectorizer, query_cap, ks=DEFAULT_KS, seed=SEED):
    """Run retrieval for up to `query_cap` queries (deterministic sample) and compute every metric."""
    rng = np.random.default_rng(seed)
    if len(queries) > query_cap:
        queries = [queries[i] for i in sorted(rng.choice(len(queries), size=query_cap, replace=False))]
    matrix = vectorizer.transform([q["processed_text"] for q in queries]).tocsr().astype(np.float32)
    labels = Labels(queries, train_labels.skill_index, train_labels.category_index)
    top_idx, top_cos, flags, n_rel = retrieve(matrix, train_matrix, labels, train_labels)
    n_catalog = train_matrix.shape[0]

    result = {"queries_sampled": len(queries), "labels": {}}
    for label in LABELS:
        m = metrics_for_label(flags[label], n_rel[label], n_catalog, ks)
        if not m["n_queries"]:
            result["labels"][label] = {"n_queries": 0}
            continue
        summary = summarise(m["per_query"], ks)
        summary["n_queries"] = m["n_queries"]
        summary["mean_relevant_candidates"] = float(n_rel[label][m["keep"]].mean())
        summary["ci95"] = {"precision@5": bootstrap_ci(m["per_query"]["precision@5"], seed=seed) if 5 in ks else None,
                           "mrr": bootstrap_ci(m["per_query"]["rr"], seed=seed)}
        result["labels"][label] = summary

    # Descriptive score distribution - NOT accuracy.
    top1, top10 = top_cos[:, 0], top_cos[:, :10]
    covered = np.unique(top_idx[:, :10])
    keep = n_rel["skills"] > 0
    rel10, cos10 = flags["skills"][keep][:, :10], top10[keep]
    result["scores"] = {
        "top1_cosine_mean": float(top1.mean()), "top1_cosine_median": float(np.median(top1)),
        "top10_cosine_mean": float(top10.mean()),
        "top1_cosine_histogram": histogram(top1.tolist(), bins=10, low=0.0, high=1.0),
        "mean_cosine_of_relevant_in_top10": float(cos10[rel10].mean()) if rel10.any() else None,
        "mean_cosine_of_non_relevant_in_top10": float(cos10[~rel10].mean()) if (~rel10).any() else None,
        "relevance_label_for_that_comparison": "skills",
        "coverage@10": float(len(covered) / n_catalog),
        "queries_with_top1_cosine_below_0.05": int((top1 < 0.05).sum()),
    }
    return result


# ---------------------------------------------------------------------------
# 4. Whole run
# ---------------------------------------------------------------------------
def run(csv_path=CSV_PATH, limit_rows=None, max_queries=2000, ks=DEFAULT_KS, seed=SEED):
    started = time.time()
    records, prep_stats = load_records(csv_path, limit_rows)
    parts = prepare(records, seed)
    if min(len(v) for v in parts.values()) < 20:
        raise SystemExit("Too few usable postings after splitting - run on the full dataset.")

    train_texts = [r["processed_text"] for r in parts["train"]]
    train_labels = Labels(parts["train"])
    configs = {"unigrams only (1,1)": replace(DEFAULT_CONFIG, ngram_range=(1, 1)),
               "words + word pairs (1,2)  [shipped default]": replace(DEFAULT_CONFIG, ngram_range=(1, 2))}

    validation, fitted = {}, {}
    for name, config in configs.items():
        vectorizer, matrix = fit_tfidf(train_texts, config)                  # fitted on TRAIN only
        fitted[name] = (vectorizer, matrix, config)
        validation[name] = evaluate_split(parts["validation"], matrix, train_labels, vectorizer,
                                          min(max_queries, 1000), ks, seed)
    # choose by validation MRR on the "skills" label (the stricter of the two); ties keep the shipped default
    default_name = "words + word pairs (1,2)  [shipped default]"
    chosen = max(configs, key=lambda n: (validation[n]["labels"]["skills"]["mrr"], n == default_name))
    vectorizer, matrix, config = fitted[chosen]
    final = evaluate_split(parts["evaluation"], matrix, train_labels, vectorizer, max_queries, ks, seed)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - started, 1),
        "source": {"file": "dataset/upwork-jobs.csv", "sha256": sha256_of(csv_path), **prep_stats,
                   "limit_rows": limit_rows},
        "split": {"seed": seed, "shares": list(SPLIT_SHARES), "train": len(parts["train"]),
                  "validation": len(parts["validation"]), "evaluation": len(parts["evaluation"]),
                  "note": "only postings that state a category and at least one skill are used"},
        "labels": {"skills": f"candidate shares >= {MIN_SHARED_SKILLS} listed skills with the query posting",
                   "category": "candidate has the same Category as the query posting"},
        "ks": list(ks), "top_n_ranked": TOP_N, "max_queries": max_queries,
        "catalogue_size": matrix.shape[0], "vocabulary_size": int(matrix.shape[1]),
        "tfidf_settings_compared": {n: c.as_dict() for n, c in configs.items()},
        "validation_results": validation,
        "chosen_setting": chosen,
        "chosen_by": "highest validation MRR (skills label); ties keep the shipped default",
        "evaluation_results": final,
    }


# ---------------------------------------------------------------------------
# 5. Report
# ---------------------------------------------------------------------------
def _f(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _table(label_result, ks):
    if not label_result.get("n_queries"):
        return ["_no queries with relevant candidates_", ""]
    lines = [f"Queries: **{label_result['n_queries']}** - average relevant candidates per query: "
             f"{label_result['mean_relevant_candidates']:.0f}", "",
             "| K | Precision@K | (random) | Recall@K | (random) | F1@K | (random) | Hit rate |",
             "|---|---|---|---|---|---|---|---|"]
    for k in ks:
        r = label_result["at_k"][str(k)]
        lines.append(f"| {k} | {_f(r['precision'])} | {_f(r['random_precision'])} | {_f(r['recall'], 4)} | "
                     f"{_f(r['random_recall'], 4)} | {_f(r['f1'])} | {_f(r['random_f1'])} | {_f(r['hit_rate'])} |")
    ci = label_result["ci95"]
    lines += ["", f"MRR (within the top {TOP_N}): **{_f(label_result['mrr'])}** "
                  f"(95 % CI {_f(ci['mrr'][0])} - {_f(ci['mrr'][1])}; random ranking: {_f(label_result['random_mrr'], 5)})"]
    if ci.get("precision@5"):
        lines.append(f"Precision@5: 95 % CI {_f(ci['precision@5'][0])} - {_f(ci['precision@5'][1])}")
    return lines + [""]


def render_markdown(report):
    ks, src, sp_ = report["ks"], report["source"], report["split"]
    out = ["# FreelanceMatch - TF-IDF text-similarity evaluation (offline, from the original CSV)", "",
           f"Generated: {report['generated_at']} - run time {report['runtime_seconds']} s", "",
           "> This evaluates ONLY the TF-IDF / cosine-similarity retrieval of related job postings against proxy labels.",
           "> It does not evaluate the Phase 9/10 engines, is not an accuracy of recommendations, and says nothing about",
           "> real hiring outcomes. See \"Limitations\".", "",
           "## Data preparation", "",
           f"1. Read `{src['file']}` (SHA-256 `{src['sha256'][:16]}...`, read-only): {src['csv_rows']} rows.",
           f"2. Ran the real Phase 7 preprocessing: {src['empty_or_too_short']} rows empty / too short, "
           f"{src['duplicates_removed']} exact duplicates removed -> {src['usable_records']} usable postings.",
           f"3. Kept postings that state a Category and at least one Skill (the labels). Split by a seeded hash "
           f"(seed {sp_['seed']}): **train {sp_['train']}**, **validation {sp_['validation']}**, **evaluation {sp_['evaluation']}**.",
           "4. TF-IDF fitted on the TRAIN part only; train postings are the candidates. Queries come from the validation "
           "or evaluation part, so no query is its own answer and no evaluation text influenced the vocabulary or IDF weights.",
           "5. The text TF-IDF sees is title + description WITHOUT the Category/Skills trailer, so the labels are not model inputs.",
           f"6. Relevance labels: **skills** - {report['labels']['skills']}; **category** - {report['labels']['category']}.",
           f"7. Two TF-IDF settings were compared on the validation part; the evaluation part was used once, for the chosen setting.", "",
           "## Validation: choosing the TF-IDF setting", "",
           "| Setting | Queries | MRR (skills) | Precision@5 (skills) | MRR (category) | Precision@5 (category) |", "|---|---|---|---|---|---|"]
    for name, res in report["validation_results"].items():
        s, c = res["labels"]["skills"], res["labels"]["category"]
        out.append(f"| {name} | {s['n_queries']} | {_f(s['mrr'])} | {_f(s['at_k']['5']['precision'])} | "
                   f"{_f(c['mrr'])} | {_f(c['at_k']['5']['precision'])} |")
    out += ["", f"Chosen: **{report['chosen_setting']}** ({report['chosen_by']}).", "",
            f"## Final results - evaluation part (candidates: {report['catalogue_size']} train postings, "
            f"vocabulary {report['vocabulary_size']} terms)", ""]
    for label in LABELS:
        out += [f"### Label `{label}` - {report['labels'][label]}", ""] + _table(report["evaluation_results"]["labels"][label], ks)
    s = report["evaluation_results"]["scores"]
    out += ["### Similarity score distribution (descriptive - NOT accuracy)", "",
            f"- Top-1 cosine: mean {_f(s['top1_cosine_mean'])}, median {_f(s['top1_cosine_median'])}; "
            f"mean cosine over the top 10: {_f(s['top10_cosine_mean'])}",
            f"- Histogram of the top-1 cosine (10 bins from 0 to 1): {s['top1_cosine_histogram']}",
            f"- Mean cosine of relevant ({s['relevance_label_for_that_comparison']}) vs non-relevant postings inside the top 10: "
            f"{_f(s['mean_cosine_of_relevant_in_top10'])} vs {_f(s['mean_cosine_of_non_relevant_in_top10'])}",
            f"- Catalogue coverage@10 (share of candidates that appear in at least one top-10 list): {_f(s['coverage@10'])}",
            f"- Queries whose best match has cosine < 0.05 (nothing really similar): {s['queries_with_top1_cosine_below_0.05']}", "",
            "## Limitations", "",
            "- The labels are proxies written by job posters, not human relevance judgements; a posting can be a good match without sharing 2 listed skills.",
            "- Recall@K is tiny by construction when thousands of candidates are relevant; read Precision@K, hit rate and MRR first.",
            "- The description may mention the same technologies as the label, so label and text are related by nature (that topical match is what is measured).",
            "- Only postings that state a category and skills are evaluated; others may behave differently.",
            "- The dataset is one scrape of Upwork postings; results may not carry over to other data.",
            "- This does not measure the Phase 9/10 recommenders, which add skills, experience, budget and category to the text score. "
            "Those can only be judged against real applications / feedback (admin page \"Model evaluation\").",
            "- Cosine similarity is a similarity, not a probability or accuracy.", ""]
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=CSV_PATH)
    parser.add_argument("--limit-rows", type=int, default=None, help="use only the first N CSV rows (smoke test)")
    parser.add_argument("--max-queries", type=int, default=2000)
    parser.add_argument("--k", type=int, nargs="+", default=list(DEFAULT_KS))
    parser.add_argument("--no-save", action="store_true", help="print only; write no report files")
    args = parser.parse_args()

    report = run(args.csv, args.limit_rows, args.max_queries, tuple(args.k))
    markdown = render_markdown(report)
    print(markdown)
    if args.no_save:
        return 0
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "tfidf_offline_evaluation.md"), "w", encoding="utf-8") as handle:
        handle.write(markdown)
    with open(os.path.join(REPORT_DIR, "tfidf_offline_evaluation.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print("Wrote reports/tfidf_offline_evaluation.md and .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
