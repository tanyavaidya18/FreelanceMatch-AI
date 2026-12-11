"""
Offline PROXY evaluation: TF-IDF vs semantic (embeddings) vs hybrid retrieval of related job postings (Phase 16).

    python ml/evaluate_semantic.py                                   # LSA backend (offline), ~1000 queries
    python ml/evaluate_semantic.py --backend sentence-transformers   # on a machine that can download the model
    python ml/evaluate_semantic.py --backend all                     # every backend that is usable here
    python ml/evaluate_semantic.py --max-queries 300 --limit-rows 12000   # quick smoke run

SAME PROTOCOL AS ml/evaluate_tfidf.py (imported, not copied): the same CSV loading with the real Phase 7
preprocessing, the same seeded train / validation / evaluation split, the same proxy labels
(skills: >= 2 shared listed skills; category: same Category), the same random-ranking baselines and the same
Precision/Recall/F1@K and MRR code. Added here: NDCG@K, catalogue coverage, ms/query.

THIS IS A PROXY EVALUATION. The labels come from dataset metadata written by job posters, NOT from human relevance
judgements, and they are not inputs of any model (the Category/Skills trailer is removed before the text is built).
It measures how well each method finds postings from the same field, nothing about real hiring outcomes.

SYSTEMS (all rank the TRAIN postings; the LSA vectorizer / SVD is fitted on TRAIN only, so no evaluation text is seen)
  tfidf     the shipped TF-IDF (1,2)-gram cosine (baseline)
  semantic  cosine between embeddings of the chosen backend ("lsa" = TF-IDF + truncated SVD, or sentence-transformers)
  hybrid    weighted TF-IDF + semantic + skill overlap, the dataset-applicable part of services/hybrid_service.py.
            Skill overlap uses skills the Phase 7 dictionary FINDS IN THE TEXT (never the listed-skills label, which
            would leak the answer). Experience and budget do not exist for a "posting vs posting" query and are left
            out, exactly as the product leaves out a signal it cannot compute (weights re-scaled).
            Hybrid scores EVERY train posting (exact), while the live job recommender re-ranks a candidate pool.
Hybrid weights: the product defaults, plus a small sensitivity grid on the VALIDATION part; the best validation
setting is also reported on the evaluation part as "hybrid_tuned". The evaluation part is never used for any choice.

SAFETY: reads dataset/upwork-jobs.csv (read-only), never touches MongoDB, writes only
reports/semantic_evaluation.json and .md. A backend that cannot run here is recorded as NOT RUN - no numbers are
ever produced for it.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ml import embeddings as emb                                         # noqa: E402
from ml import evaluate_tfidf as base                                    # noqa: E402
from ml.tfidf_vectorizer import DEFAULT_CONFIG, fit_tfidf                # noqa: E402
from services import hybrid_service as hs                                # noqa: E402

REPORT_DIR = os.path.join(ROOT, "reports")
REPORT_BASENAME = "semantic_evaluation"
LAPTOP_COMMAND = "python ml/evaluate_semantic.py --backend sentence-transformers"
CHUNK = 200
KS = base.DEFAULT_KS
TOP_N = base.TOP_N
LABELS = base.LABELS

# hybrid weight sets compared on the validation part (component -> weight). "default" = product weights without
# the signals a posting-vs-posting query does not have.
WEIGHT_GRID = {
    "default": {"tfidf": hs.HYBRID_WEIGHTS["tfidf"], "semantic": hs.HYBRID_WEIGHTS["semantic"], "skills": hs.HYBRID_WEIGHTS["skills"]},
    "text_only": {"tfidf": 0.4, "semantic": 0.6, "skills": 0.0},
    "semantic_heavy": {"tfidf": 0.1, "semantic": 0.5, "skills": 0.4},
    "tfidf_heavy": {"tfidf": 0.5, "semantic": 0.2, "skills": 0.3},
}


# ---------------------------------------------------------------------------
# Metric functions (pure; unit-tested against hand-computed values)
# ---------------------------------------------------------------------------
def dcg_discounts(n):
    return 1.0 / np.log2(np.arange(2, n + 2))


def ndcg_at_k(flags, n_relevant, k):
    """Binary-relevance NDCG@k per query. flags (q, n) bool ranked best first; n_relevant (q,) total relevant items."""
    flags = np.asarray(flags, dtype=float)
    k = min(k, flags.shape[1])
    disc = dcg_discounts(k)
    dcg = (flags[:, :k] * disc).sum(axis=1)
    ideal_len = np.minimum(np.asarray(n_relevant), k).astype(int)
    cum = np.concatenate([[0.0], np.cumsum(disc)])
    idcg = cum[ideal_len]
    return np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0)


def coverage_at_k(top_idx, n_catalogue, k=10):
    """Share of the catalogue that appears in at least one query's top-k list."""
    return float(len(np.unique(top_idx[:, :k])) / max(n_catalogue, 1))


def jaccard_matrix(query_sets, cand_sets_t, query_sizes, cand_sizes):
    """Jaccard of binary sparse rows: shared / (|q| + |c| - shared); 0 when both are empty."""
    shared = (query_sets @ cand_sets_t).toarray().astype(np.float32)
    union = query_sizes[:, None] + cand_sizes[None, :] - shared
    return np.divide(shared, union, out=np.zeros_like(shared), where=union > 0)


def combine_matrix(parts, weights, availability=None):
    """
    Weighted average of component score matrices, re-scaled over the components that are available PER ROW.
    parts: {name: (q, n) array}, weights: {name: w}, availability: {name: (q,) bool} (default: always available).
    """
    num, den = 0.0, 0.0
    for name, w in weights.items():
        if w <= 0 or name not in parts:
            continue
        avail = np.ones(parts[name].shape[0], dtype=np.float32) if availability is None or name not in availability \
            else availability[name].astype(np.float32)
        num = num + w * parts[name] * avail[:, None]
        den = den + w * avail
    den = np.asarray(den)
    den = np.where(den > 0, den, 1.0)
    return num / (den[:, None] if np.ndim(den) else den)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def sample_queries(queries, cap, seed=base.SEED):
    rng = np.random.default_rng(seed)
    if len(queries) > cap:
        queries = [queries[i] for i in sorted(rng.choice(len(queries), size=cap, replace=False))]
    return queries


class SkillIndex:
    """Binary sparse matrix of the skills the Phase 7 dictionary FOUND IN THE TEXT (not the listed-skills labels)."""

    def __init__(self):
        self.index = {}

    def matrix(self, records, grow=False):
        rows, cols = [], []
        for i, record in enumerate(records):
            for skill in {s.lower() for s in (record.get("extracted_skills") or [])}:
                if skill not in self.index and grow:
                    self.index[skill] = len(self.index)
                if skill in self.index:
                    rows.append(i)
                    cols.append(self.index[skill])
        width = max(len(self.index), 1)
        return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(records), width))


def embed_many(embedder, texts, batch=2000):
    out = [embedder.embed(texts[i:i + batch]) for i in range(0, len(texts), batch)]
    return np.vstack(out).astype(np.float32) if out else np.zeros((0, 0), dtype=np.float32)


# ---------------------------------------------------------------------------
# One evaluation pass over a query set, all systems at once
# ---------------------------------------------------------------------------
def evaluate_queries(queries, train, train_labels, tfidf, train_tfidf, embedder, train_emb, skill_index, train_skills,
                     systems, sem_full, ks=KS, seed=base.SEED):
    """
    systems: {name: {"kind": "tfidf"|"semantic"|"hybrid", "weights": {...}}}.
    Returns {name: {"labels": {...}, "coverage@10", "ms_per_query"}}.
    """
    n_q, n_train = len(queries), len(train)
    labels = base.Labels(queries, train_labels.skill_index, train_labels.category_index)

    t0 = time.perf_counter()
    q_tfidf = tfidf.transform([q["processed_text"] for q in queries]).tocsr().astype(np.float32)
    enc_tfidf = time.perf_counter() - t0
    t0 = time.perf_counter()
    q_emb = embed_many(embedder, [q["processed_text"] for q in queries])
    enc_sem = time.perf_counter() - t0
    q_skills = skill_index.matrix(queries)
    q_sizes = np.asarray(q_skills.sum(axis=1)).ravel().astype(np.float32)
    t_sizes = np.asarray(train_skills.sum(axis=1)).ravel().astype(np.float32)
    train_t, train_k_t, train_label_t = train_tfidf.T.tocsr(), train_skills.T.tocsr(), train_labels.skills.T.tocsr()
    train_emb_t = np.ascontiguousarray(train_emb.T)

    top_n = min(TOP_N, n_train)
    top_idx = {s: np.zeros((n_q, top_n), dtype=np.int32) for s in systems}
    flags = {s: {lab: np.zeros((n_q, top_n), dtype=bool) for lab in LABELS} for s in systems}
    n_rel = {lab: np.zeros(n_q, dtype=np.int64) for lab in LABELS}
    spent = {"tfidf": 0.0, "semantic": 0.0, "skills": 0.0}
    own = {s: 0.0 for s in systems}

    def top_of(scores):
        part = np.argpartition(-scores, top_n - 1, axis=1)[:, :top_n]
        order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
        return np.take_along_axis(part, order, axis=1)

    for start in range(0, n_q, CHUNK):
        stop = min(start + CHUNK, n_q)
        t0 = time.perf_counter()
        cos_t = (q_tfidf[start:stop] @ train_t).toarray()
        spent["tfidf"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        cos_s = q_emb[start:stop] @ train_emb_t
        spent["semantic"] += time.perf_counter() - t0
        need_hybrid = any(v["kind"] == "hybrid" for v in systems.values())
        if need_hybrid:
            t0 = time.perf_counter()
            jac = jaccard_matrix(q_skills[start:stop], train_k_t, q_sizes[start:stop], t_sizes)
            spent["skills"] += time.perf_counter() - t0

        shared = (labels.skills[start:stop] @ train_label_t).toarray()
        relevant = {"skills": shared >= base.MIN_SHARED_SKILLS,
                    "category": labels.categories[start:stop, None] == train_labels.categories[None, :]}
        for lab in LABELS:
            n_rel[lab][start:stop] = relevant[lab].sum(axis=1)

        parts = None
        if need_hybrid:
            parts = {"tfidf": np.clip(cos_t / hs.TEXT_SIM_FULL, 0, 1), "semantic": np.clip(cos_s / sem_full, 0, 1), "skills": jac}
            avail = {"skills": q_sizes[start:stop] > 0}
        for name, spec in systems.items():
            t0 = time.perf_counter()
            if spec["kind"] == "tfidf":
                scores = cos_t
            elif spec["kind"] == "semantic":
                scores = cos_s
            else:
                scores = combine_matrix(parts, spec["weights"], avail)
            idx = top_of(scores)
            own[name] += time.perf_counter() - t0
            top_idx[name][start:stop] = idx
            for lab in LABELS:
                flags[name][lab][start:stop] = np.take_along_axis(relevant[lab], idx, axis=1)

    out = {}
    for name, spec in systems.items():
        seconds = own[name]
        if spec["kind"] == "tfidf":
            seconds += enc_tfidf + spent["tfidf"]
        elif spec["kind"] == "semantic":
            seconds += enc_sem + spent["semantic"]
        else:
            seconds += enc_tfidf + enc_sem + spent["tfidf"] + spent["semantic"] + spent["skills"]
        result = {"labels": {}, "coverage@10": coverage_at_k(top_idx[name], n_train, 10),
                  "ms_per_query": 1000.0 * seconds / max(n_q, 1), "queries_sampled": n_q}
        for lab in LABELS:
            m = base.metrics_for_label(flags[name][lab], n_rel[lab], n_train, ks)
            if not m["n_queries"]:
                result["labels"][lab] = {"n_queries": 0}
                continue
            summary = base.summarise(m["per_query"], ks)
            keep = m["keep"]
            summary["n_queries"] = m["n_queries"]
            summary["mean_relevant_candidates"] = float(n_rel[lab][keep].mean())
            summary["ndcg"] = {str(k): float(ndcg_at_k(flags[name][lab][keep], n_rel[lab][keep], k).mean()) for k in ks}
            summary["ci95"] = {"precision@5": base.bootstrap_ci(m["per_query"]["precision@5"], seed=seed) if 5 in ks else None,
                               "mrr": base.bootstrap_ci(m["per_query"]["rr"], seed=seed)}
            result["labels"][lab] = summary
        out[name] = result
    return out


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
def make_backend(backend, train_texts, dim):
    """Returns (embedder, train_embeddings, info) or raises emb.EmbeddingUnavailable. LSA is fitted on TRAIN only."""
    if backend == emb.BACKEND_LSA:
        embedder = emb.LSAEmbedder(n_components=dim)
        t0 = time.time()
        train_emb = embedder.fit(train_texts)
        info = {**embedder.info(), "fit_embed_seconds": round(time.time() - t0, 1)}
        return embedder, train_emb.astype(np.float32), info
    if backend == emb.BACKEND_ST:
        embedder = emb.SentenceTransformerEmbedder()
        embedder._load()                                  # raises EmbeddingUnavailable when not installed / not downloadable
        t0 = time.time()
        train_emb = embed_many(embedder, train_texts, batch=256)
        return embedder, train_emb, {**embedder.info(), "fit_embed_seconds": round(time.time() - t0, 1)}
    raise emb.EmbeddingUnavailable(f"unknown backend {backend}")


def sentence_transformers_status():
    try:
        embedder = emb.SentenceTransformerEmbedder()
        embedder._load()
        return {"run": False, "available": True, "reason": "available but not selected in this run"}
    except emb.EmbeddingUnavailable as exc:
        return {"run": False, "available": False, "reason": str(exc)}


# ---------------------------------------------------------------------------
# Whole run
# ---------------------------------------------------------------------------
def run(backends=(emb.BACKEND_LSA,), csv_path=base.CSV_PATH, limit_rows=None, max_queries=1000, dim=128, ks=KS,
        seed=base.SEED, validation_queries=400):
    started = time.time()
    records, prep = base.load_records(csv_path, limit_rows)
    parts = base.prepare(records, seed)
    if min(len(v) for v in parts.values()) < 20:
        raise SystemExit("Too few usable postings after splitting - run on the full dataset.")
    train = parts["train"]
    train_texts = [r["processed_text"] for r in train]
    train_labels = base.Labels(train)
    tfidf, train_tfidf = fit_tfidf(train_texts, DEFAULT_CONFIG)           # fitted on TRAIN only
    train_tfidf = train_tfidf.tocsr().astype(np.float32)
    skill_index = SkillIndex()
    train_skills = skill_index.matrix(train, grow=True)
    val_q = sample_queries(parts["validation"], validation_queries, seed)
    eval_q = sample_queries(parts["evaluation"], max_queries, seed)

    report = {
        "kind": "semantic", "proxy_evaluation": True,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {"file": "dataset/upwork-jobs.csv", "sha256": base.sha256_of(csv_path), **prep, "limit_rows": limit_rows},
        "split": {"seed": seed, "shares": list(base.SPLIT_SHARES), "train": len(train), "validation": len(parts["validation"]),
                  "evaluation": len(parts["evaluation"]), "validation_queries_used": len(val_q), "evaluation_queries_used": len(eval_q)},
        "labels": {"skills": f"candidate shares >= {base.MIN_SHARED_SKILLS} listed skills with the query posting (PROXY label)",
                   "category": "candidate has the same Category as the query posting (PROXY label)"},
        "ks": list(ks), "top_n_ranked": TOP_N, "max_queries": max_queries, "lsa_dim": dim,
        "catalogue_size": len(train), "tfidf_vocabulary": int(train_tfidf.shape[1]),
        "hybrid_weight_grid": WEIGHT_GRID, "hybrid_default_weights": WEIGHT_GRID["default"],
        "hybrid_note": "skills overlap uses skills found in the TEXT by the Phase 7 dictionary, never the listed-skills label; "
                       "experience and budget are not defined for posting-vs-posting queries and are left out (weights re-scaled).",
        "laptop_command": LAPTOP_COMMAND,
        "backends": {}, "validation": {}, "evaluation": {},
    }
    baseline_done = False
    for backend in backends:
        try:
            embedder, train_emb, info = make_backend(backend, train_texts, dim)
        except emb.EmbeddingUnavailable as exc:
            report["backends"][backend] = {"run": False, "available": False, "reason": str(exc)}
            continue
        sem_full = hs.SEMANTIC_FULL.get(backend, 0.8)
        report["backends"][backend] = {"run": True, "available": True, "semantic_full_cosine": sem_full, **info}
        args = (train, train_labels, tfidf, train_tfidf, embedder, train_emb, skill_index, train_skills)
        grid_systems = {"tfidf": {"kind": "tfidf"}, "semantic": {"kind": "semantic"}}
        grid_systems.update({f"hybrid:{n}": {"kind": "hybrid", "weights": w} for n, w in WEIGHT_GRID.items()})
        val = evaluate_queries(val_q, *args, grid_systems, sem_full, ks, seed)
        report["validation"][backend] = val
        best = max(WEIGHT_GRID, key=lambda n: (val[f"hybrid:{n}"]["labels"]["skills"].get("mrr", 0), n == "default"))
        final_systems = {"tfidf": {"kind": "tfidf"}, "semantic": {"kind": "semantic"},
                         "hybrid": {"kind": "hybrid", "weights": WEIGHT_GRID["default"]}}
        if best != "default":
            final_systems["hybrid_tuned"] = {"kind": "hybrid", "weights": WEIGHT_GRID[best]}
        report["hybrid_best_on_validation"] = {**report.get("hybrid_best_on_validation", {}), backend: best}
        res = evaluate_queries(eval_q, *args, final_systems, sem_full, ks, seed)
        if not baseline_done:
            report["evaluation"]["tfidf"] = {**res.pop("tfidf"), "backend": "tfidf"}
            baseline_done = True
        else:
            res.pop("tfidf")
        for name, value in res.items():
            value["backend"] = backend
        report["evaluation"][backend] = res
    if "sentence-transformers" not in report["backends"]:
        report["backends"]["sentence-transformers"] = sentence_transformers_status()
    report["backends_run"] = [b for b, v in report["backends"].items() if v.get("run")]
    report["runtime_seconds"] = round(time.time() - started, 1)
    return report


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _f(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def _rows(report):
    """[(label_for_table, backend, system_result)] in a stable order."""
    ev = report["evaluation"]
    rows = []
    if "tfidf" in ev:
        rows.append(("tfidf (baseline)", "tfidf", ev["tfidf"]))
    for backend in report["backends_run"]:
        for name, res in ev.get(backend, {}).items():
            rows.append((f"{name} [{backend}]", backend, res))
    return rows


def verdict(report):
    """Plain-language comparison generated from the numbers (never hand-written)."""
    lines = []
    rows = {name: res for name, _, res in _rows(report)}
    base_res = rows.get("tfidf (baseline)")
    if not base_res:
        return lines
    for name, res in rows.items():
        if name.startswith("hybrid") or name.startswith("semantic"):
            for lab in LABELS:
                a, b = res["labels"].get(lab, {}), base_res["labels"].get(lab, {})
                if not a.get("n_queries") or not b.get("n_queries"):
                    continue
                d_mrr, d_p5, d_ndcg = a["mrr"] - b["mrr"], a["at_k"]["5"]["precision"] - b["at_k"]["5"]["precision"], \
                    a["ndcg"]["10"] - b["ndcg"]["10"]
                word = "outperforms" if (d_mrr > 0 and d_p5 > 0 and d_ndcg > 0) else \
                    "underperforms" if (d_mrr < 0 and d_p5 < 0 and d_ndcg < 0) else "is mixed against"
                ca, cb = a["ci95"]["mrr"], b["ci95"]["mrr"]
                overlap = ca[0] <= cb[1] and cb[0] <= ca[1]
                note = " The MRR 95% intervals overlap, so this difference is NOT clearly beyond sampling noise." if overlap else ""
                lines.append(f"- `{name}` {word} TF-IDF on label `{lab}`: MRR {d_mrr:+.3f}, Precision@5 {d_p5:+.3f}, NDCG@10 {d_ndcg:+.3f}.{note}")
    return lines


def render_markdown(report):
    ks = report["ks"]
    out = ["# FreelanceMatch - semantic vs TF-IDF vs hybrid evaluation (PROXY, offline)", "",
           f"Generated: {report['generated_at']} - run time {report['runtime_seconds']} s", "",
           "> **PROXY EVALUATION.** The relevance labels are derived from dataset metadata (Category / listed Skills written by job",
           "> posters). They are not human relevance judgements and are not model inputs. The numbers say how well each method",
           "> finds postings from the same field. They are not an accuracy of recommendations and say nothing about hiring outcomes.", "",
           "## Which backends actually ran", ""]
    for backend, info in report["backends"].items():
        if info.get("run"):
            out.append(f"- **{backend}**: RAN (model `{info.get('model')}`, {info.get('dim')} dimensions, fit+embed {info.get('fit_embed_seconds')} s).")
        else:
            out.append(f"- **{backend}**: NOT RUN in this report - {info.get('reason')}. No numbers are reported for it.")
    out += ["", f"Backends run: **{', '.join(report['backends_run']) or 'none'}**. To produce the sentence-transformers numbers on a machine "
            f"that can download the model (`pip install -r requirements-ml.txt`):", "", f"    {report['laptop_command']}", "",
            "The LSA numbers below must NOT be read as sentence-transformers numbers: LSA is a weaker, corpus-specific model "
            "(TF-IDF + truncated SVD), not a pretrained transformer.", "",
            "## Protocol", "",
            f"Same as `reports/tfidf_offline_evaluation.md` (shared code in `ml/evaluate_tfidf.py`): `{report['source']['file']}` "
            f"(SHA-256 `{report['source']['sha256'][:16]}...`), {report['source']['csv_rows']} rows -> {report['source']['usable_records']} usable "
            f"after Phase 7 preprocessing and de-duplication. Seeded hash split: train {report['split']['train']}, validation "
            f"{report['split']['validation']}, evaluation {report['split']['evaluation']}. Candidates = the {report['catalogue_size']} train postings. "
            f"Queries: {report['split']['evaluation_queries_used']} evaluation postings (validation grid: {report['split']['validation_queries_used']}). "
            "TF-IDF vocabulary and LSA model are fitted on train only.", "",
            f"- Labels: **skills** - {report['labels']['skills']}; **category** - {report['labels']['category']}.",
            f"- Hybrid = weighted TF-IDF + semantic + skill overlap; default weights {report['hybrid_default_weights']}. {report['hybrid_note']}",
            f"- LSA dimensions: {report['lsa_dim']}. Metrics within the top {report['top_n_ranked']} ranked candidates.", "",
            "## Validation: hybrid weight sensitivity (not the headline)", ""]
    for backend, val in report["validation"].items():
        out += [f"Backend `{backend}` - best on validation (MRR, skills label): **{report['hybrid_best_on_validation'][backend]}**", "",
                "| System | MRR skills | P@5 skills | MRR category | P@5 category |", "|---|---|---|---|---|"]
        for name, res in val.items():
            s, c = res["labels"]["skills"], res["labels"]["category"]
            out.append(f"| {name} | {_f(s.get('mrr'))} | {_f(s.get('at_k', {}).get('5', {}).get('precision'))} | "
                       f"{_f(c.get('mrr'))} | {_f(c.get('at_k', {}).get('5', {}).get('precision'))} |")
        out.append("")
    out += ["## Final results (evaluation part)", ""]
    for lab in LABELS:
        out += [f"### Label `{lab}` - {report['labels'][lab]}", "",
                "| System | P@1 | P@3 | P@5 | P@10 | R@10 | F1@10 | MRR (95% CI) | NDCG@5 | NDCG@10 | Coverage@10 | ms/query |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, _, res in _rows(report):
            r = res["labels"].get(lab, {})
            if not r.get("n_queries"):
                continue
            ci = r["ci95"]["mrr"]
            a = r["at_k"]
            out.append(f"| {name} | {_f(a['1']['precision'])} | {_f(a['3']['precision'])} | {_f(a['5']['precision'])} | {_f(a['10']['precision'])} | "
                       f"{_f(a['10']['recall'], 4)} | {_f(a['10']['f1'])} | {_f(r['mrr'])} ({_f(ci[0])}-{_f(ci[1])}) | "
                       f"{_f(r['ndcg']['5'])} | {_f(r['ndcg']['10'])} | {_f(res['coverage@10'])} | {_f(res['ms_per_query'], 2)} |")
        sample = next((res["labels"][lab] for _, _, res in _rows(report) if res["labels"].get(lab, {}).get("n_queries")), None)
        if sample:
            a = sample["at_k"]
            out += ["", f"Queries: {sample['n_queries']}; average relevant candidates per query {sample['mean_relevant_candidates']:.0f}. "
                    f"Random-ranking expectations: P@5 {_f(a['5']['random_precision'])}, P@10 {_f(a['10']['random_precision'])}, MRR {_f(sample['random_mrr'], 5)}.", ""]
    out += ["## Reading the results (generated from the numbers above)", ""] + (verdict(report) or ["- no comparison available"]) + [
        "", "ms/query is wall-clock for query encoding plus scoring ALL train postings on this machine (2 CPU cores, no GPU); "
        "it is a rough relative figure, not a benchmark.", "",
        "## Limitations", "",
        "- Proxy labels (see top): a posting can be a good match without sharing 2 listed skills, and the text may mention the labels' words.",
        "- Only LSA was run here. The pretrained sentence-transformers model could not be downloaded in this environment, so there is NO number for it.",
        "- The hybrid here omits experience and budget (undefined for posting-vs-posting queries) and uses text-derived skills; the live product "
        "also uses those signals plus personalisation, which this protocol cannot measure.",
        "- Hybrid weights are design choices (defaults) plus a small validation grid; they were not learned from hiring outcomes.",
        "- Coverage@10 counts catalogue items that appear in any query's top 10, so it grows with the number of queries.",
        "- One scrape of Upwork postings; results may not carry over to other data. Real recommendation quality needs real applications/feedback "
        "(admin page \"Model evaluation\").", ""]
    return "\n".join(out)


def _merge(old, new):
    """Keep another backend's earlier results when the protocol is identical (same data, seed, query counts)."""
    same = all(old.get(k) == new.get(k) for k in ("max_queries", "lsa_dim")) and \
        old.get("source", {}).get("sha256") == new.get("source", {}).get("sha256") and \
        old.get("split", {}).get("seed") == new.get("split", {}).get("seed") and \
        old.get("source", {}).get("limit_rows") == new.get("source", {}).get("limit_rows")
    if not same:
        return new
    for backend, info in old.get("backends", {}).items():
        if info.get("run") and not new["backends"].get(backend, {}).get("run"):
            new["backends"][backend] = info
            new["evaluation"][backend] = old["evaluation"].get(backend, {})
            new["validation"][backend] = old.get("validation", {}).get(backend, {})
            new.setdefault("hybrid_best_on_validation", {})[backend] = old.get("hybrid_best_on_validation", {}).get(backend)
    new["backends_run"] = [b for b, v in new["backends"].items() if v.get("run")]
    return new


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["lsa", "sentence-transformers", "all"], default="lsa")
    parser.add_argument("--csv", default=base.CSV_PATH)
    parser.add_argument("--limit-rows", type=int, default=None)
    parser.add_argument("--max-queries", type=int, default=1000)
    parser.add_argument("--dim", type=int, default=128, help="LSA dimensions")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--out-dir", default=REPORT_DIR)
    args = parser.parse_args(argv)

    backends = ("lsa", "sentence-transformers") if args.backend == "all" else (args.backend,)
    report = run(backends, args.csv, args.limit_rows, args.max_queries, args.dim)
    if not report["backends_run"]:
        print("None of the requested backends could run:", json.dumps(report["backends"], indent=2))
        return 2
    json_path = os.path.join(args.out_dir, REPORT_BASENAME + ".json")
    if os.path.exists(json_path) and not args.no_save:
        try:
            with open(json_path, encoding="utf-8") as handle:
                report = _merge(json.load(handle), report)
        except Exception:
            pass
    markdown = render_markdown(report)
    print(markdown)
    if args.no_save:
        return 0
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, REPORT_BASENAME + ".md"), "w", encoding="utf-8") as handle:
        handle.write(markdown)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    print(f"Wrote reports/{REPORT_BASENAME}.md and .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
