"""
Budget prediction model (Phase 23A).

Predicts a project's budget from what a client knows BEFORE any price exists:
title, description text, skills, category, country.  Two SEPARATE models are trained because the units differ:
  * "fixed"   -> total fixed-price budget, USD
  * "hourly"  -> hourly rate, USD per hour (midpoint of the posted range, or the single posted rate)
Upwork amounts are USD; nothing here mixes them with INR (utils/currency.py converts for display only).

TARGET-LEAKAGE CONTROL
  The raw description ends with a metadata trailer ("Budget: $500Posted On: ...", "Hourly Range: $10-$50...") and
  clients often write the price in the text ("The project budget is $500"). strip_leakage() removes the trailer and
  masks every money amount / price phrase BEFORE any feature is computed. The target columns (budget, hourly_low,
  hourly_high, is_hourly) are never features. tests/test_budget.py asserts that no digit-amount survives.

EVALUATION
  Fixed random seed; 64 % train / 16 % validation / 20 % test. The model type is chosen on the validation split and then
  refit on train+validation; the reported numbers are on the untouched test split (original USD scale and log scale),
  next to a trivial "always predict the training median" baseline.
  Prediction range: 10th-90th percentile of the test residuals in log space (a split-conformal-style empirical interval),
  applied multiplicatively to the point estimate. It describes the typical spread on this dataset, not a guarantee.
"""

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.preprocessing import parse_trailer, split_description

logger = logging.getLogger(__name__)

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
SEED = 42
KINDS = ("fixed", "hourly")
UNITS = {"fixed": "USD", "hourly": "USD/hour"}
OUTLIER_PERCENTILE = 99.0           # targets above this percentile of the cleaned sample are excluded (documented)
MIN_TARGET = {"fixed": 5.0, "hourly": 3.0}   # the marketplace minimums seen in the data; below = noise

# ---------------------------------------------------------------------------
# Leakage removal
# ---------------------------------------------------------------------------
_MONEY_RE = re.compile(
    r"(?:(?:usd|us\$|inr|rs\.?|₹|\$|€|£)\s*\d[\d,]*(?:\.\d+)?\s*[kKmM]?(?:\s*(?:usd|dollars?|inr|rupees?))?)"
    r"|(?:\d[\d,]*(?:\.\d+)?\s*[kKmM]?\s*(?:usd|dollars?|inr|rupees?|bucks)\b)"
    r"|(?:\d[\d,]*(?:\.\d+)?\s*[kKmM]?\s*[$€£₹])"
    r"|(?:\d[\d,]*(?:\.\d+)?\s*(?:/|per)\s*(?:hr|hour|h)\b)", re.IGNORECASE)
_PRICE_PHRASE_RE = re.compile(
    r"(?:budget|hourly\s*range|hourly\s*rate|rate|pay(?:ment)?|price|fee)\s*(?:is|of|:|-|=|around|about|up\s*to)?\s*\d[\d,]*(?:\.\d+)?",
    re.IGNORECASE)
_TRAILER_LABEL_RE = re.compile(r"(?:Budget|Hourly Range)\s*:", re.IGNORECASE)


def strip_leakage(text):
    """Remove the price-bearing trailer and mask every money amount. Returns plain text safe to featurize."""
    body, _ = split_description(text or "")
    body = _TRAILER_LABEL_RE.sub(" ", body)
    body = _MONEY_RE.sub(" ", body)
    body = _PRICE_PHRASE_RE.sub(" ", body)
    body = re.sub(r"\s+", " ", body)
    body = re.sub(r"(?:\s[.,;:\-]+)+(?=\s|$)", "", body)     # punctuation orphaned by the masking
    return body.strip()


def build_text(title, description, skills=None):
    parts = [title or "", strip_leakage(description or ""), " ".join(skills or [])]
    return re.sub(r"\s+", " ", " ".join(parts)).strip().lower()


# ---------------------------------------------------------------------------
# Dataset -> modelling frames
# ---------------------------------------------------------------------------
def load_frames(csv_path):
    """Return {"fixed": DataFrame, "hourly": DataFrame} with columns text, category, country, n_skills, n_chars, y."""
    df = pd.read_csv(csv_path)
    rows = []
    for title, desc, country, budget, low, high in zip(df["title"], df["description"], df["country"], df["budget"],
                                                       df["hourly_low"], df["hourly_high"]):
        _, trailer = split_description(desc)
        category, skills = parse_trailer(trailer)
        text = build_text(title if isinstance(title, str) else "", desc if isinstance(desc, str) else "", skills)
        base = {"text": text, "category": category or "unknown", "country": country if isinstance(country, str) else "unknown",
                "n_skills": len(skills), "n_chars": len(text)}
        if pd.notna(budget):
            rows.append(("fixed", float(budget), base))
        elif pd.notna(low):
            rate = (float(low) + float(high)) / 2 if pd.notna(high) else float(low)
            rows.append(("hourly", rate, base))
    out = {}
    for kind in KINDS:
        out[kind] = pd.DataFrame([dict(b, y=y) for k, y, b in rows if k == kind])
    return out


def clean_target(frame, kind):
    """Drop impossible/extreme targets. Returns (cleaned, info) where info documents what was excluded."""
    n0 = len(frame)
    frame = frame[frame["y"] >= MIN_TARGET[kind]]
    n_low = n0 - len(frame)
    cap = float(np.percentile(frame["y"], OUTLIER_PERCENTILE))
    frame = frame[frame["y"] <= cap]
    return frame.reset_index(drop=True), {
        "rows_before": int(n0), "excluded_below_minimum": int(n_low), "minimum": MIN_TARGET[kind],
        "excluded_above_cap": int(n0 - n_low - len(frame)), "cap_percentile": OUTLIER_PERCENTILE, "cap_value": round(cap, 2),
        "rows_used": int(len(frame))}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def _pipelines(fast=False):
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    def tfidf():
        return TfidfVectorizer(max_features=3000 if fast else 20000, ngram_range=(1, 2), min_df=2 if fast else 3,
                               sublinear_tf=True, stop_words="english")

    def ohe():
        return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=2 if fast else 30)

    linear_pre = ColumnTransformer([("text", tfidf(), "text"), ("cat", ohe(), ["category", "country"]),
                                    ("num", StandardScaler(), ["n_skills", "n_chars"])])
    n_svd = 20 if fast else 100

    def tree_pre():
        return ColumnTransformer([
            ("text", Pipeline([("tfidf", tfidf()), ("svd", TruncatedSVD(n_svd, random_state=SEED))]), "text"),
            ("cat", ohe(), ["category", "country"]), ("num", "passthrough", ["n_skills", "n_chars"])])

    return {
        "ridge": Pipeline([("pre", linear_pre), ("model", Ridge(alpha=3.0, random_state=SEED))]),
        "random_forest": Pipeline([("pre", tree_pre()), ("model", RandomForestRegressor(
            n_estimators=40 if fast else 150, min_samples_leaf=3, n_jobs=-1, random_state=SEED))]),
        "gradient_boosting": Pipeline([("pre", tree_pre()), ("model", GradientBoostingRegressor(
            n_estimators=60 if fast else 250, max_depth=4, learning_rate=0.06, subsample=0.8, random_state=SEED))]),
    }


FEATURE_COLUMNS = ["text", "category", "country", "n_skills", "n_chars"]


def _metrics(y_true, y_pred_usd):
    y_true, y_pred_usd = np.asarray(y_true, float), np.maximum(np.asarray(y_pred_usd, float), 0.01)
    lt, lp = np.log1p(y_true), np.log1p(y_pred_usd)
    ss_res, ss_tot = ((y_true - y_pred_usd) ** 2).sum(), ((y_true - y_true.mean()) ** 2).sum()
    ls_res, ls_tot = ((lt - lp) ** 2).sum(), ((lt - lt.mean()) ** 2).sum()
    return {"mae_usd": round(float(np.abs(y_true - y_pred_usd).mean()), 3),
            "rmse_usd": round(float(np.sqrt(((y_true - y_pred_usd) ** 2).mean())), 3),
            "r2_usd": round(float(1 - ss_res / ss_tot), 4) if ss_tot else None,
            "mae_log": round(float(np.abs(lt - lp).mean()), 4),
            "rmse_log": round(float(np.sqrt(((lt - lp) ** 2).mean())), 4),
            "r2_log": round(float(1 - ls_res / ls_tot), 4) if ls_tot else None}


def train_kind(frame, kind, fast=False, models=None):
    """Train/evaluate every model for one pricing kind. Returns (fitted_final_pipeline, report_dict)."""
    from sklearn.base import clone
    from sklearn.model_selection import train_test_split

    frame, info = clean_target(frame, kind)
    if len(frame) < 30:
        raise ValueError(f"Not enough {kind} rows to train ({len(frame)}).")
    X, y = frame[FEATURE_COLUMNS], frame["y"].to_numpy()
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.20, random_state=SEED)

    baseline_value = float(np.median(y_tr))
    report = {"kind": kind, "unit": UNITS[kind], "data": info,
              "split": {"train": len(X_tr), "validation": len(X_va), "test": len(X_te), "seed": SEED},
              "baseline_median": {"value": round(baseline_value, 2), "test": _metrics(y_te, np.full(len(y_te), baseline_value))},
              "models": {}}
    pipes = _pipelines(fast)
    if models:
        pipes = {k: v for k, v in pipes.items() if k in models}
    for name, pipe in pipes.items():
        fitted = clone(pipe).fit(X_tr, np.log1p(y_tr))
        report["models"][name] = {
            "validation": _metrics(y_va, np.expm1(fitted.predict(X_va))),
            "test_fit_on_train_only": _metrics(y_te, np.expm1(fitted.predict(X_te)))}
    best = min(report["models"], key=lambda n: report["models"][n]["validation"]["rmse_log"])
    final = clone(pipes[best]).fit(pd.concat([X_tr, X_va]), np.log1p(np.concatenate([y_tr, y_va])))
    pred_te = np.expm1(final.predict(X_te))
    resid = np.log1p(y_te) - np.log1p(pred_te)
    q10, q90 = float(np.percentile(resid, 10)), float(np.percentile(resid, 90))
    inside = float(np.mean((resid >= q10) & (resid <= q90)))
    report["selected_model"] = best
    report["selection_rule"] = "lowest validation RMSE on log1p(target)"
    report["final_test"] = _metrics(y_te, pred_te)
    report["beats_baseline_on_mae"] = bool(report["final_test"]["mae_usd"] < report["baseline_median"]["test"]["mae_usd"])
    report["interval"] = {"method": "empirical 10th-90th percentile of test residuals in log space (multiplicative)",
                          "log_q10": round(q10, 4), "log_q90": round(q90, 4), "nominal_coverage": 0.8,
                          "empirical_coverage_on_test": round(inside, 3)}
    medians = frame.groupby("category")["y"].median().round(2).to_dict()
    report["category_medians"] = {k: v for k, v in medians.items() if (frame["category"] == k).sum() >= 20}
    report["overall_median"] = round(float(np.median(y)), 2)
    return final, report


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def artifact_paths(kind, directory=None):
    d = Path(directory) if directory else ARTIFACT_DIR
    return d / f"budget_{kind}.joblib", d / f"budget_{kind}_meta.json"


def save_kind(pipeline, report, directory=None):
    model_path, meta_path = artifact_paths(report["kind"], directory)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    meta = dict(report, saved_at=datetime.now(timezone.utc).isoformat())
    meta_path.write_text(json.dumps(meta, indent=2))


_CACHE = {}


def load_kind(kind, directory=None):
    """(pipeline, meta) loaded once and cached; (None, None) when not trained."""
    key = (kind, str(directory))
    if key in _CACHE:
        return _CACHE[key]
    model_path, meta_path = artifact_paths(kind, directory)
    result = (None, None)
    meta = None
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            logger.exception("Could not read budget meta %s", kind)
    if meta is not None:
        result = (None, meta)
        if model_path.exists():
            try:
                result = (joblib.load(model_path), meta)
            except Exception:
                logger.exception("Could not load budget model %s", kind)
    _CACHE[key] = result
    return result


def clear_cache():
    _CACHE.clear()


def predict(pipeline, meta, title, description, skills, category, country):
    text = build_text(title, description, skills)
    row = pd.DataFrame([{"text": text, "category": category or "unknown", "country": country or "unknown",
                         "n_skills": len(skills or []), "n_chars": len(text)}])[FEATURE_COLUMNS]
    mid = float(np.expm1(pipeline.predict(row))[0])
    q10, q90 = meta["interval"]["log_q10"], meta["interval"]["log_q90"]
    low, high = max(mid * np.exp(q10), 0.0), mid * np.exp(q90)
    return low, mid, high
